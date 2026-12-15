"""Climate statistics and EPW export from a synthetic ERA5-Land year."""
import datetime as dt

import numpy as np
import polars as pl
import pytest

import hypercadaster_ES as hc
from hypercadaster_ES import weather


# --------------------------------------------------------------------------- #
# Helper: a canonical single-cell ERA5-Land hourly frame (post transformation)
# --------------------------------------------------------------------------- #
def _fake_cell_frame(lat, lon, year=2023, days=3, null=False):
    """A few days of hourly canonical weather for one cell, matching the columns
    join_weather / weather_statistics consume. ``null`` blanks airTemperature to
    emulate an over-sea (no-data) cell."""
    start = dt.datetime(year, 1, 1)
    times = pl.datetime_range(
        start, start + dt.timedelta(hours=24 * days - 1),
        interval="1h", eager=True, time_zone="UTC")
    n = len(times)
    at = [None] * n if null else list(np.linspace(2.0, 12.0, n))
    return pl.DataFrame({
        "latitude": [lat] * n,
        "longitude": [lon] * n,
        "time": times,
        "airTemperature": pl.Series(at, dtype=pl.Float64),
        "relativeHumidity": [65.0] * n,
        "windSpeed": [3.0] * n,
        "GHI": [120.0] * n,
        "totalPrecipitation": [0.2] * n,
    })


# --------------------------------------------------------------------------- #
# Pure helpers: grid bounds, year resolution, ARD config
# --------------------------------------------------------------------------- #
def test_grid_bounds_snaps_outward_to_whole_degrees():
    b = weather._grid_bounds([41.32, 41.47], [1.98, 2.23])
    assert (b["lat_min"], b["lat_max"], b["lon_min"], b["lon_max"]) == (41.0, 42.0, 1.0, 3.0)
    # works for a western (negative-lon) province too, and is clamped to valid range
    b2 = weather._grid_bounds([40.0, 41.2], [-4.6, -3.05])
    assert (b2["lat_min"], b2["lat_max"], b2["lon_min"], b2["lon_max"]) == (40.0, 42.0, -5.0, -3.0)
    assert weather._bounds_str(b) == "42.0_1.0_41.0_3.0"


def test_resolve_weather_years():
    assert weather._resolve_weather_years([2022, 2020, 2020]) == [2020, 2022]
    assert weather._resolve_weather_years(0) == []
    last = dt.date.today().year - 1
    assert weather._resolve_weather_years(3) == [last - 2, last - 1, last]


def test_ard_helpers(monkeypatch):
    url = weather._ard_store_url("sfc-2m-temperature", "007", "geo")
    assert url == ("https://arco.datastores.ecmwf.int/cadl-arco-geo-007/"
                   "arco/reanalysis_era5_land/sfc-2m-temperature/geoChunked.zarr")
    # env override wins over key presence
    monkeypatch.setenv("HC_ERA5_ARD", "0")
    assert weather._ard_enabled() is False
    monkeypatch.setenv("HC_ERA5_ARD", "1")
    assert weather._ard_enabled() is True
    # without the override, it follows key availability
    monkeypatch.delenv("HC_ERA5_ARD", raising=False)
    monkeypatch.setattr(weather, "_ard_cds_key", lambda: None)
    assert weather._ard_enabled() is False


def test_grid_cache_holds_the_whole_degree_box(monkeypatch, tmp_path):
    calls = []

    def fake_ard(lat_range, lon_range, ym_range, mode="averaged"):
        calls.append((list(lat_range), list(lon_range)))
        la = np.round(np.arange(min(lat_range), max(lat_range) + 1e-9, 0.1), 1)
        lo = np.round(np.arange(min(lon_range), max(lon_range) + 1e-9, 0.1), 1)
        g = np.array([(a, b) for a in la for b in lo])
        return pl.DataFrame({"latitude": g[:, 0], "longitude": g[:, 1],
                             "time": [dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)] * len(g),
                             "airTemperature": 10.0, "sunAzimuth": 180.0, "sunElevation": -5.0})
    monkeypatch.setattr(weather, "_ard_enabled", lambda: True)
    monkeypatch.setattr(weather, "_load_ARD", fake_ard)
    ym = [dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 1)]
    kw = dict(ym_range=ym, tz_local="Europe/Madrid", update=False, use_point_location=False)
    # A small area fetches (and caches) its whole-degree box...
    df = weather.load_ERA5Land(str(tmp_path), [41.32, 41.47], [1.98, 2.23], **kw)
    assert calls == [([41.0, 42.0], [1.0, 3.0])]
    assert df["latitude"].max() == pytest.approx(41.5) and df["longitude"].min() == pytest.approx(2.0)
    # ... which a larger area with the same key reads whole, without a fetch.
    df = weather.load_ERA5Land(str(tmp_path), [41.05, 41.95], [1.05, 2.95], **kw)
    assert len(calls) == 1 and df["latitude"].max() == pytest.approx(42.0)
    # An older cache file of the first area only (no .bounds.json) is gathered again.
    f = next(tmp_path.glob("*_grid_averaged.parquet"))
    pl.read_parquet(f).filter(pl.col("latitude") <= 41.5).write_parquet(f)
    (tmp_path / f"{f.name}.bounds.json").unlink()
    df = weather.load_ERA5Land(str(tmp_path), [41.05, 41.95], [1.05, 2.95], **kw)
    assert len(calls) == 2 and df["latitude"].max() == pytest.approx(42.0)


# --------------------------------------------------------------------------- #
# join_weather (network mocked)
# --------------------------------------------------------------------------- #
def test_join_weather_adds_indicator_columns(monkeypatch, building_gdf):
    monkeypatch.setattr(weather, "load_ERA5Land",
                        lambda **kw: _fake_cell_frame(41.6, 0.6))
    out = weather.join_weather(building_gdf, "ignored", years=[2023], verbose=False)
    expected = {f"{weather.WEATHER_PREFIX}{stem}_2023"
                for stem in weather.WEATHER_INDICATORS.values()}
    assert expected.issubset(set(out.columns))
    assert len(expected) == 25  # 9 climate + 16 heat-stress counts
    assert out["we__heatwave_days_2023"].notna().all()
    # every building resolves to the single cell -> all non-null and identical
    assert out["we__hdd_2023"].notna().all()
    assert out["we__hdd_2023"].nunique() == 1
    # original rows/columns preserved
    assert len(out) == len(building_gdf)


def test_join_weather_indicator_subset(monkeypatch, building_gdf):
    monkeypatch.setattr(weather, "load_ERA5Land",
                        lambda **kw: _fake_cell_frame(41.6, 0.6))
    out = weather.join_weather(building_gdf, "ignored", years=[2023],
                               indicators=["HDD", "CDD"], verbose=False)
    assert "we__hdd_2023" in out.columns and "we__cdd_2023" in out.columns
    assert "we__precipitation_2023" not in out.columns
    assert "we__ghi_2023" not in out.columns


def test_join_weather_bbox_forces_grid(monkeypatch, building_gdf):
    calls = []

    def fake(**kw):
        calls.append(kw)
        return _fake_cell_frame(41.6, 0.6)

    monkeypatch.setattr(weather, "load_ERA5Land", fake)
    # bbox given + point flag on: must use the grid and the bbox extent
    weather.join_weather(building_gdf, "ignored", years=[2023],
                         bbox=[1.9, 41.2, 2.6, 41.6], use_point_location=True,
                         search_deg=0.6, verbose=False)
    assert len(calls) == 1
    assert calls[0]["use_point_location"] is False
    assert calls[0]["lat_range"] == pytest.approx([41.2 - 0.6, 41.6 + 0.6])
    assert calls[0]["lon_range"] == pytest.approx([1.9 - 0.6, 2.6 + 0.6])


def test_join_weather_point_mode_sea_fallback(monkeypatch, building_gdf):
    seen = []

    def fake(**kw):
        seen.append(kw["use_point_location"])
        # point request lands on an all-null (sea) cell; grid request has data
        return _fake_cell_frame(41.6, 0.6, null=kw["use_point_location"])

    monkeypatch.setattr(weather, "load_ERA5Land", fake)
    out = weather.join_weather(building_gdf, "ignored", years=[2023],
                               use_point_location=True, verbose=False)
    assert seen == [True, False]           # tried point, fell back to grid
    assert out["we__hdd_2023"].notna().all()


def _grid_frame(cells):
    """A canonical frame with one constant-temperature series per cell
    ``{(lat, lon): t_air}`` (``None``: a sea cell without data)."""
    frames = []
    for (lat, lon), t in cells.items():
        f = _fake_cell_frame(lat, lon, null=t is None)
        if t is not None:
            f = f.with_columns(pl.lit(float(t)).alias("airTemperature"))
        frames.append(f)
    return pl.concat(frames)


def _points(lonlats):
    import geopandas as gpd
    from shapely.geometry import Point
    return gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in lonlats], crs="EPSG:4326")


@pytest.mark.parametrize("lon0", [0.6, -3.7])            # east and west of Greenwich
def test_join_weather_bilinear_between_grid_points(monkeypatch, lon0):
    lon1 = round(lon0 + 0.1, 1)
    cells = {(41.6, lon0): 10.0, (41.6, lon1): 20.0, (41.7, lon0): 30.0, (41.7, lon1): 40.0}
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: _grid_frame(cells))
    pts = _points([(lon0 + 0.025, 41.625), (lon0, 41.6), (lon0 + 0.05, 41.65)])
    col = "we__air_temperature_mean_2023"
    out = weather.join_weather(pts, "ignored", years=[2023], indicators=["t_mean"], verbose=False)
    # 1/4 of the way east and north: 10 + 10/4 + 20/4
    assert out[col].tolist() == pytest.approx([17.5, 10.0, 25.0])
    near = weather.join_weather(_points([(lon0 + 0.02, 41.62), (lon0 + 0.08, 41.68)]), "ignored",
                                years=[2023], indicators=["t_mean"], interpolation="nearest",
                                verbose=False)
    assert near[col].tolist() == pytest.approx([10.0, 40.0])


def test_join_weather_bilinear_skips_sea_corners(monkeypatch):
    cells = {(41.6, 0.6): 10.0, (41.6, 0.7): 20.0, (41.7, 0.6): None, (41.7, 0.7): None,
             (41.4, 0.6): 50.0}
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: _grid_frame(cells))
    # Two land corners re-weighted; a point with no land corner takes the closest.
    pts = _points([(0.65, 41.65), (0.65, 41.45)])
    out = weather.join_weather(pts, "ignored", years=[2023], indicators=["t_mean"], verbose=False)
    assert out["we__air_temperature_mean_2023"].tolist() == pytest.approx([15.0, 50.0])


def test_weather_statistics_degree_days(weather_year_df):
    stats = hc.weather.weather_statistics(weather_year_df, hdd_base=18.0, cdd_base=21.0)
    # constant 10 C -> HDD = (18-10) * 366 days, CDD = 0
    assert stats["CDD"] == 0.0
    assert stats["HDD"] == round(8.0 * stats["n_days"], 1)
    assert stats["t_mean"] == 10.0
    assert stats["n_days"] == 366  # 2020 is a leap year


def test_weather_statistics_monthly(weather_year_df):
    stats = hc.weather.weather_statistics(weather_year_df, by_month=True)
    monthly = stats["monthly"]
    assert monthly.height == 12
    assert {"month", "HDD", "CDD"}.issubset(set(monthly.columns))


def test_write_epw_is_8760(weather_year_df, tmp_path):
    path = tmp_path / "test.epw"
    weather.write_epw(
        weather_year_df, str(path),
        year=2020, latitude=41.4, longitude=2.2, elevation=12.0,
    )
    assert path.exists()
    lines = path.read_text().splitlines()
    # 8 header rows + 8760 hourly data rows (Feb 29 dropped)
    assert len(lines) == 8 + 8760
    assert lines[0].startswith("LOCATION,")
    # data rows begin with the year
    assert lines[8].split(",")[0] == "2020"


def _heat_series(hot_days, n_days=20):
    """Hourly UTC series, July 2025: daylight 38 °C / 40 % and nights 26 °C / 70 %
    on the (local) days in ``hot_days``; 24 °C / 16 °C otherwise."""
    from zoneinfo import ZoneInfo
    import polars as pl
    start = dt.datetime(2025, 7, 1, 0, tzinfo=dt.timezone.utc)
    rows = []
    for hh in range(24 * n_days):
        t = start + dt.timedelta(hours=hh)
        loc = t.astimezone(ZoneInfo("Europe/Madrid"))
        daylight = 9 <= loc.hour <= 20
        hot = loc.day in hot_days
        rows.append((t, (38.0 if daylight else 26.0) if hot else (24.0 if daylight else 16.0),
                     40.0 if daylight else 70.0))
    return pl.DataFrame(rows, schema=["time", "airTemperature", "relativeHumidity"], orient="row")


def test_heat_index_matches_pythermalcomfort():
    pytest.importorskip("pythermalcomfort")
    from pythermalcomfort.models import heat_index_lu
    for t, rh in ((35.0, 60.0), (28.5, 45.0), (20.0, 50.0)):
        assert hc.weather.heat_index([t], [rh])[0] == pytest.approx(
            heat_index_lu(tdb=t, rh=rh, round_output=False).hi, abs=0.15)


def test_heat_stress_statistics_counts():
    pytest.importorskip("pythermalcomfort")
    s = hc.weather.heat_stress_statistics(_heat_series(hot_days=range(6, 11)))
    # A 5-day hot run mid-series: its last 3 days close a 3-day run.
    assert s["heatwave_days"] == 3
    # 38 °C at 40 % is "hazardous" (41-52 °C heat index) by day; 26 °C at 70 % a torrid night.
    assert s["hi_max_hazardous_days"] == 5 and s["tropical_nights"] == 5 and s["torrid_nights"] == 5
    assert s["infernal_nights"] == 0
    assert sum(s[f"hi_max_{b}_days"] for b, _, _ in hc.weather.HEAT_INDEX_CATEGORIES) == 20
    # Two separate 2-day runs are no heatwave.
    assert hc.weather.heat_stress_statistics(_heat_series(hot_days=[4, 5, 9, 10]))["heatwave_days"] == 0


def test_weather_statistics_includes_heat_stress(weather_year_df):
    pytest.importorskip("pythermalcomfort")
    stats = hc.weather.weather_statistics(weather_year_df)
    assert stats["heatwave_days"] == 0 and stats["tropical_nights"] == 0
    assert stats["hi_max_safe_days"] >= 365


def test_shift_to_elevation():
    f = _fake_cell_frame(41.6, 0.6).with_columns(pl.lit(5.0).alias("dewAirTemperature"),
                                                 pl.lit(20.0).alias("airTemperature"),
                                                 pl.lit(37.0).alias("relativeHumidity"))
    up = weather.shift_to_elevation(f, 1000.0)
    assert up["airTemperature"][0] == pytest.approx(13.5)
    assert up["dewAirTemperature"][0] == pytest.approx(3.0)
    es = lambda t: np.exp(17.67 * t / (t + 243.5))  # noqa: E731
    assert up["relativeHumidity"][0] == pytest.approx(37.0 * es(3.0) / es(5.0) / (es(13.5) / es(20.0)))
    assert weather.shift_to_elevation(f, 0.0) is f


def _dem_tile(path, value, bounds=(0.0, 41.0, 1.5, 42.5), res=0.01):
    import rasterio
    from rasterio.transform import from_origin
    w, h = int(round((bounds[2] - bounds[0]) / res)), int(round((bounds[3] - bounds[1]) / res))
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(bounds[0], bounds[3], res, res)) as d:
        d.write(np.full((1, h, w), value, "float32"))


def test_grid_point_elevations(tmp_path):
    (tmp_path / "tiles").mkdir()
    _dem_tile(tmp_path / "tiles" / "a.tif", 250.0)
    z = weather.grid_point_elevations(str(tmp_path), [41.6, 41.6, 41.6, 45.0], [0.6, 1.5, 1.53, 0.6])
    assert z[0] == pytest.approx(250.0)
    assert z[1] == pytest.approx(250.0)           # half its cell on the tile: enough
    assert np.isnan(z[2]) and np.isnan(z[3])      # 20 % / nothing covered: no height


def test_join_weather_corrects_to_building_elevation(monkeypatch, tmp_path):
    cells = {(41.6, 0.6): 10.0, (41.6, 0.7): 10.0, (41.7, 0.6): 10.0, (41.7, 0.7): 10.0}
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: _grid_frame(cells))
    (tmp_path / "tiles").mkdir()
    _dem_tile(tmp_path / "tiles" / "a.tif", 100.0)          # the grid points' terrain
    pts = _points([(0.625, 41.625), (0.65, 41.65)])
    pts["elevation"] = [600.0, 100.0]
    col = "we__air_temperature_mean_2023"
    out = weather.join_weather(pts, "ignored", years=[2023], indicators=["t_mean", "HDD"],
                               dem_dir=str(tmp_path), verbose=False)
    assert out[col].tolist() == pytest.approx([10.0 - 3.25, 10.0])     # 500 m higher: -3.25 K
    flat = weather.join_weather(pts, "ignored", years=[2023], indicators=["t_mean"], verbose=False)
    assert flat[col].tolist() == pytest.approx([10.0, 10.0])          # no DEM: no correction
    # Degree days recomputed from the shifted series, interpolated between 50 m levels.
    assert out["we__hdd_2023"].iloc[0] > out["we__hdd_2023"].iloc[1]


def test_estimate_lapse_rate_recovers_night_inversion(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    (tmp_path / "tiles").mkdir()
    res, x0, y1 = 0.01, 0.3, 41.8
    lon = x0 + res * (np.arange(50) + 0.5)
    lat = y1 - res * (np.arange(50) + 0.5)
    # A bowl (not a plane: a plane in lat/lon is what the regression's own
    # lat/lon terms absorb as a horizontal gradient).
    dem = 20000 * ((lat[:, None] - 41.55) ** 2 + (lon[None, :] - 0.55) ** 2)
    with rasterio.open(tmp_path / "tiles" / "t.tif", "w", driver="GTiff", height=50, width=50,
                       count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(x0, y1, res, res)) as d:
        d.write(dem[None].astype("float32"))
    times = pl.datetime_range(dt.datetime(2023, 1, 1), dt.datetime(2023, 1, 4, 23), "1h",
                              eager=True, time_zone="UTC")
    local_h = times.dt.convert_time_zone("Europe/Madrid").dt.hour().to_numpy()
    gamma = np.where(local_h <= 6, 2.0, -8.0)                                 # K/km
    frames = []
    for la in (41.4, 41.5, 41.6, 41.7):
        for lo in (0.4, 0.5, 0.6, 0.7):
            z = 20000 * ((la - 41.55) ** 2 + (lo - 0.55) ** 2)
            frames.append(pl.DataFrame({"latitude": la, "longitude": lo, "time": times,
                                        "airTemperature": 10 + gamma * z / 1000 + 3.0 * (lo - 0.55)}))
    table, info = weather.estimate_lapse_rate(pl.concat(frames), str(tmp_path))
    assert info["night"] == pytest.approx(2.0, abs=0.05)
    assert info["afternoon"] == pytest.approx(-8.0, abs=0.05)
    assert table.height == len(times)
    # A shift with the table follows each hour's lapse rate.
    st = frames[0].with_columns(pl.lit(5.0).alias("dewAirTemperature"),
                                pl.lit(50.0).alias("relativeHumidity"))
    up = weather.shift_to_elevation(st, 500.0, table)
    diff = (up["airTemperature"] - st["airTemperature"]).to_numpy()
    assert np.allclose(diff, gamma * 0.5, atol=0.03)
    assert "_lapse" not in up.columns
    # Too few points: no estimate.
    assert weather.estimate_lapse_rate(frames[0], str(tmp_path))[0] is None
