"""Local corrections of the ERA5-Land climate: the vectorised indicators, the
coast term from the grid, the coastline, the night LST excess and the daily
heat-island profile (offline, synthetic data)."""
import datetime as dt

import geopandas as gpd
import numpy as np
import polars as pl
import pytest
import shapely

from hypercadaster_ES import microclimate as mc
from hypercadaster_ES import weather


def _year_series(seed=0, year=2023):
    """A realistic-looking hourly year for one grid point (UTC)."""
    rng = np.random.default_rng(seed)
    times = pl.datetime_range(dt.datetime(year, 1, 1), dt.datetime(year, 12, 31, 23), "1h",
                              eager=True, time_zone="UTC")
    n = len(times)
    h = np.arange(n)
    doy = h / 24.0
    t = (15 - 9 * np.cos(2 * np.pi * (doy - 15) / 365) + 6 * np.sin(2 * np.pi * (h % 24 - 9) / 24)
         + rng.normal(0, 1.5, n).cumsum() * 0.05)
    td = t - 6 + rng.normal(0, 1, n)
    rh = np.clip(100 * np.exp(17.67 * td / (td + 243.5)) / np.exp(17.67 * t / (t + 243.5)), 1, 100)
    sun = np.sin(2 * np.pi * (h % 24 - 6) / 24)
    return pl.DataFrame({"time": times, "latitude": 41.4, "longitude": 2.1,
                         "airTemperature": t, "dewAirTemperature": td, "relativeHumidity": rh,
                         "windSpeed": np.abs(rng.normal(3, 1.5, n)),
                         "GHI": np.clip(700 * sun, 0, None), "sunElevation": 50 * sun,
                         "totalPrecipitation": np.full(n, 0.1)})


def test_variant_statistics_match_one_by_one():
    base = _year_series()
    n = base.height
    rng = np.random.default_rng(1)
    dT = np.vstack([np.zeros(n), np.full(n, 1.5), rng.normal(0, 1, n), np.full(n, -2.0)])
    dTd = np.vstack([np.zeros(n), np.full(n, 0.3), np.zeros(n), rng.normal(0, 0.5, n)])
    fast = weather.variant_statistics(base, dT, dTd)
    for k in range(len(dT)):
        ref = weather.weather_statistics(weather.apply_offsets(base, dT[k], dTd[k]))
        for key, v in fast.items():
            assert v[k] == pytest.approx(float(ref[key]), abs=1e-9), (k, key)
    # The zero variant is the series itself, and a gap sends the caller one by one.
    assert fast["t_mean"][0] == weather.weather_statistics(base)["t_mean"]
    gap = base.with_columns(pl.when(pl.int_range(pl.len()) == 5).then(None)
                            .otherwise(pl.col("airTemperature")).alias("airTemperature"))
    assert weather.variant_statistics(gap, dT, dTd) is None


def test_heat_index_bilinear_lookup():
    from scipy.interpolate import RegularGridInterpolator
    tab = weather._heat_index_table()
    rgi = RegularGridInterpolator((np.arange(-20, 61.0), np.arange(0, 101.0)), tab,
                                  bounds_error=False, fill_value=None)
    rng = np.random.default_rng(0)
    t, r = rng.uniform(-30, 70, 5000), rng.uniform(-5, 105, 5000)
    assert np.allclose(weather.heat_index(t, r), rgi(np.column_stack([t, np.clip(r, 0, 100)])))
    assert weather.heat_index(np.ones((3, 4)) * 30, np.ones((3, 4)) * 50).shape == (3, 4)


def _coast_grid(tmp_path, coast_t, coast_td=0.0):
    """A 6 x 6 grid by a north-south coast at lon 1.0 (sea east of it): the
    temperature changes by ``coast_t`` between the shore and inland, on top of
    a west-east gradient, and the DEM is flat."""
    times = pl.datetime_range(dt.datetime(2023, 7, 1), dt.datetime(2023, 7, 3, 23), "1h",
                              eager=True, time_zone="UTC")
    lh = times.dt.convert_time_zone("Europe/Madrid").dt.hour().to_numpy()
    effect = np.where((lh >= 12) & (lh <= 17), coast_t, -coast_t / 2)
    frames = []
    for la in np.round(np.linspace(41.0, 41.5, 6), 1):
        for lo in np.round(np.linspace(0.5, 1.0, 6), 1):
            d = (1.0 - lo) * 83000.0 + 4000.0
            c = mc.coast_index(d, 10.0)
            frames.append(pl.DataFrame({"latitude": la, "longitude": lo, "time": times,
                                        "airTemperature": 25 + effect * c + 2.0 * (lo - 0.8),
                                        "dewAirTemperature": 15 + coast_td * c}))
    df = pl.concat(frames)

    def dist(lats, lons):
        return (1.0 - np.asarray(lons)) * 83000.0 + 4000.0
    return df, dist, lh


def test_estimate_gradients_recovers_coast_effect(tmp_path):
    df, dist, lh = _coast_grid(tmp_path, coast_t=-3.0, coast_td=1.0)
    table, info = weather.estimate_gradients(df, None, coast_distance=dist)
    assert info["coast_length_km"] == 10.0 and not info["lapse"]
    afternoon = (lh >= 12) & (lh <= 17)
    assert np.allclose(table["coast_t"].to_numpy()[afternoon], -3.0, atol=0.05)
    assert np.allclose(table["coast_t"].to_numpy()[~afternoon], 1.5, atol=0.05)
    assert np.allclose(table["coast_td"].to_numpy(), 1.0, atol=0.05)
    assert (table["lapse_rate"] == weather.LAPSE_RATE_K_PER_KM).all()
    # No coast and no DEM: nothing to estimate.
    assert weather.estimate_gradients(df, None)[0] is None


def _census(tmp_path, land, foreign_border=None):
    """A census GPKG whose tracts cover ``land`` (EPSG:25830), split in two."""
    x0, y0, x1, y1 = land.bounds
    xm = (x0 + x1) / 2
    parts = [land.intersection(shapely.box(x0, y0, xm, y1)), land.intersection(shapely.box(xm, y0, x1, y1))]
    gpd.GeoDataFrame({"CUSEC": ["1", "2"]}, geometry=parts, crs="EPSG:25830").to_file(
        tmp_path / "validated_census_2022.gpkg")
    return str(tmp_path)


def test_coastline_keeps_the_shore_and_drops_inland_borders(tmp_path):
    # Land west of lon 1.0 (sea east of it), within a box from lon 0.0 to 1.3.
    # A reservoir near the shore (a hole in the land) is not coast.
    land4326 = shapely.box(-0.5, 40.5, 1.0, 42.0).difference(shapely.box(0.85, 41.2, 0.9, 41.25))
    land = gpd.GeoSeries([land4326], crs="EPSG:4326").to_crs(25830).iloc[0]
    census = _census(tmp_path, land)
    sea_lats, sea_lons = np.repeat(np.linspace(41.0, 41.5, 6), 2), np.tile([1.1, 1.2], 6)
    coast = mc.coastline(census, [0.0, 41.0, 1.3, 41.5], sea_lats, sea_lons, crs="EPSG:25831")
    assert coast is not None
    xy = shapely.get_coordinates(gpd.GeoSeries([coast], crs="EPSG:25831").to_crs(4326).iloc[0])
    assert np.allclose(xy[:, 0], 1.0, atol=1e-6)                  # only the eastern shore
    # Distances: ~0 on the shore, ~41 km half a degree inland.
    p = gpd.GeoSeries(gpd.points_from_xy([1.0, 0.5], [41.25, 41.25]), crs=4326).to_crs(25831)
    d = mc.coast_distance(coast, p.x, p.y)
    assert d[0] < 50 and d[1] == pytest.approx(41800, rel=0.02)
    assert mc.coast_distance(None, [0.0], [0.0])[0] == np.inf
    assert mc.coast_index([0.0, np.inf], 10.0).tolist() == [1.0, 0.0]
    # No sea anywhere near: no coast.
    assert mc.coastline(census, [0.0, 41.0, 1.3, 41.5], [38.0], [5.0], crs="EPSG:25831") is None


def test_sea_points_are_the_missing_lattice_cells():
    rows = [{"latitude": la, "longitude": lo, "airTemperature": 1.0}
            for la in (41.0, 41.1) for lo in (0.5, 0.6, 0.7) if not (la == 41.1 and lo == 0.7)]
    lats, lons = mc.sea_points(pl.DataFrame(rows))
    assert lats.tolist() == [41.1] and lons.tolist() == [0.7]


def _rasters(tmp_path, excess=2.0):
    """Surface (NDVI) and fusion (night LST) rasters, 10 m, EPSG:25831: a city
    block in the middle whose night LST is ``excess`` K warmer per unit of
    footprint share, on a gentle trend."""
    import rasterio
    from rasterio.transform import from_origin
    n = 600
    tr = from_origin(400000, 4600000, 10, 10)
    yy, xx = np.mgrid[0:n, 0:n]
    city = (np.abs(xx - 300) < 100) & (np.abs(yy - 300) < 100)
    rng = np.random.default_rng(0)
    built = city & (rng.random((n, n)) < 0.5)
    ndvi = np.where(city, 0.2, 0.6) + rng.normal(0, 0.02, (n, n))
    # The fusion night LST is smooth (200 m sharpening): the footprint share.
    from scipy import ndimage
    share = ndimage.uniform_filter(built.astype(float), 20)
    lst = 20 + 0.001 * xx + excess * share
    surf, fus = tmp_path / "a_2026_m06-08.tif", tmp_path / "a_2026_m06-08_lstfusion.tif"
    for path, bands, names in ((surf, [ndvi, lst], ["ndvi", "lst"]),
                               (fus, [lst, lst], ["lst_evening_season", "lst_night_season"])):
        with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=2, dtype="float32",
                           crs="EPSG:25831", transform=tr) as d:
            for i, (b, nm) in enumerate(zip(bands, names), start=1):
                d.write(b.astype("float32"), i)
                d.set_band_description(i, nm)
    # Buildings: 10 m squares on the built pixels of the centre and a farm.
    geoms = []
    for (r, c) in [(300, 300), (310, 290), (295, 305), (50, 50)]:
        x, y = tr * (c, r)
        geoms.append(shapely.box(x, y - 10, x + 10, y))
    rows, cols = np.nonzero(built[::7, ::7])
    for r, c in zip(rows * 7, cols * 7):
        x, y = tr * (c, r)
        geoms.append(shapely.box(x, y - 10, x + 10, y))
    return str(fus), gpd.GeoSeries(geoms, crs="EPSG:25831"), share


def test_night_lst_excess_finds_the_city(tmp_path):
    fus, geoms, share = _rasters(tmp_path, excess=4.0)
    exc, info = mc.night_lst_excess(geoms, fus, block=10, min_blocks=50)
    assert info["per_built_share"] > 0
    assert exc[:3].mean() > 1.0                       # the centre is warmer than open land
    assert abs(exc[3]) < 0.3                          # the farm is not
    # No warming with the footprint: no urban signal.
    fus2, geoms2, _ = _rasters(tmp_path / ".." / tmp_path.name, excess=-4.0)
    assert mc.night_lst_excess(geoms2, fus2, block=10, min_blocks=50)[0] is None
    assert mc.night_lst_excess(geoms, str(tmp_path / "missing_lstfusion.tif"))[0] is None


def test_urban_profile_follows_the_weather():
    base = _year_series()
    G, night = mc.urban_profile(base, months=(6, 8))
    assert night.any() and (~night).any()
    lt = base["time"].dt.convert_time_zone("Europe/Madrid")
    summer = np.isin(lt.dt.month().to_numpy(), [6, 7, 8])
    # A mean summer night carries the whole heat island; days a tenth of it.
    assert G[summer & night].mean() == pytest.approx(1.0, abs=0.1)
    assert G[summer & ~night].mean() == pytest.approx(mc.UHI_DAY_SHARE, abs=0.02)
    assert G.max() <= mc.UHI_MAX_RATIO + 1e-9
    # A windy day weighs less than a calm one.
    windy = base.with_columns(pl.lit(12.0).alias("windSpeed"))
    Gw, _ = mc.urban_profile(windy, months=(6, 8))
    calm = base.with_columns(pl.lit(1.0).alias("windSpeed"))
    Gc, _ = mc.urban_profile(calm, months=(6, 8))
    assert np.allclose(Gw, Gc)                        # relative to its own season: same shape
    mixed = base.with_columns(pl.when(pl.col("time").dt.day() == 15).then(12.0)
                              .otherwise(1.0).alias("windSpeed"))
    Gm, nm = mc.urban_profile(mixed, months=(6, 8))
    day15 = (lt.dt.offset_by("-12h").dt.day().to_numpy() == 15) & nm
    assert Gm[day15].mean() < Gm[~day15 & nm].mean()


def test_join_weather_adds_the_urban_heat_island(monkeypatch, tmp_path):
    base = _year_series()
    cells = []
    for la in (41.4, 41.5):
        for lo in (2.1, 2.2):
            cells.append(base.with_columns(pl.lit(la).alias("latitude"), pl.lit(lo).alias("longitude")))
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: pl.concat(cells))
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy([2.15, 2.15], [41.45, 41.45]),
                           crs="EPSG:4326").to_crs(25831)
    pts["geometry"] = pts.buffer(5)
    monkeypatch.setattr(mc, "night_lst_excess",
                        lambda geoms, path, **kw: (np.array([2.0, -1.0]), {
                            "per_built_share": 3.0, "per_ndvi": -1.0, "r2": 0.6, "blocks": 500,
                            "dense_blocks": 2.0}))
    out = weather.join_weather(pts, "ignored", years=[2023], lst_rasters=["x_lstfusion.tif"],
                               indicators=["t_mean", "tropical_nights", "HDD"], verbose=False)
    plain = weather.join_weather(pts, "ignored", years=[2023],
                                 indicators=["t_mean", "tropical_nights", "HDD"], verbose=False)
    hot, cool = out.iloc[0], out.iloc[1]
    assert hot["we__air_temperature_mean_2023"] > plain.iloc[0]["we__air_temperature_mean_2023"] + 0.1
    assert hot["we__hdd_2023"] < plain.iloc[0]["we__hdd_2023"]
    assert hot["we__urban_heat_island_night_2023"] > 0.5
    # Never cooler than the open-land reference.
    assert cool["we__air_temperature_mean_2023"] == pytest.approx(plain.iloc[1]["we__air_temperature_mean_2023"])
    assert cool["we__urban_heat_island_night_2023"] == 0.0
    assert out["rs__lst_night_excess"].tolist() == [2.0, -1.0]
