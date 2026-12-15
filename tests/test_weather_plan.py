"""The weather plan of 1.8: ERA5-Land's averaged hours and its cache keyed by
mode, the monthly station factors (wind, irradiance, rain, humidity), the
corrected hourly weather at points, the coastline from any land polygon and
the LST products' heatwave days (offline, synthetic grid and stations)."""
import datetime as dt

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest
import shapely

from hypercadaster_ES import microclimate as mc
from hypercadaster_ES import station_correction as sc
from hypercadaster_ES import station_factors as sf
from hypercadaster_ES import weather
from test_microclimate import _year_series


def _raw(days=4, lat=41.6, lon=0.6):
    """A few clear June days of one cleaned (not transformed) ERA5-Land point."""
    t = pl.datetime_range(dt.datetime(2025, 6, 19), dt.datetime(2025, 6, 19) + dt.timedelta(hours=24 * days - 1),
                          "1h", eager=True, time_zone="UTC")
    h = np.arange(len(t)) % 24
    import pvlib
    mid = pd.DatetimeIndex(t.to_pandas()) - pd.Timedelta(minutes=30)     # the hour ending at T
    clear = pvlib.location.Location(lat, lon).get_clearsky(mid)["ghi"].to_numpy()
    return pl.DataFrame({
        "time": t, "latitude": lat, "longitude": lon,
        "airTemperature": 273.15 + 22 + 8 * np.sin(2 * np.pi * (h - 9) / 24),
        "dewAirTemperature": 273.15 + 12.0 + 0 * h, "soilTemperature": 273.15 + 20.0 + 0 * h,
        "windSpeedEast": 2.0 + np.sin(h / 3.0), "windSpeedNorth": 1.0 + 0 * h,
        "GHI": 3600 * 0.9 * clear, "totalPrecipitation": 0.0001 + 0 * h,
        "surfacePressure": 98000.0 + 0 * h})


def test_averaged_rows_describe_the_hour_ending_at_the_stamp():
    raw = _raw()
    inst = weather.transformation_pipe(raw, mode="instantaneous").sort("time")
    avg = weather.transformation_pipe(raw, mode="averaged").sort("time")
    T = inst["airTemperature"].to_numpy()
    assert avg["airTemperature"].to_numpy()[1:] == pytest.approx((T[:-1] + T[1:]) / 2)
    # The sun of the GHI split is at the hour's middle: beam in every sunny hour.
    sunny = avg.filter((pl.col("GHI") > 50) & (pl.col("sunElevation") > 5))
    assert sunny.height > 30 and (sunny["DNI"] > 0).all()
    # With the sun at T + 30 min (before 1.8) the evening hours lost their beam.
    late = weather.add_solar_columns(avg.with_columns(pl.col("time") + pl.duration(hours=1)),
                                     "averaged").filter(pl.col("GHI") > 50)
    assert (late["DNI"] == 0).sum() > 0
    # Precipitation in mm, the last hour too.
    assert avg["totalPrecipitation"][-1] == pytest.approx(0.1)


def test_legacy_averaged_cache_is_converted(tmp_path):
    raw = _raw()
    inst = weather.transformation_pipe(raw, mode="instantaneous").sort("time")
    # hypercadaster < 1.8: (x(T) + x(T+1)) / 2 and the sun at T + 30 min.
    v1 = inst.with_columns([((pl.col(v) + pl.col(v).shift(-1)) / 2).fill_null(pl.col(v)).alias(v)
                            for v in weather.AVERAGED_VARIABLES])
    v1 = weather.add_solar_columns(v1.with_columns(pl.col("time") + pl.duration(hours=1)), "averaged")
    v1 = v1.with_columns(pl.col("time") - pl.duration(hours=1))
    assert weather._cache_mode(v1) == "averaged_v1"
    assert weather._cache_mode(inst) == "instantaneous"
    stem = str(tmp_path / "weather_x_grid")
    v1.write_parquet(f"{stem}.parquet")
    out = weather._migrate_legacy_cache(f"{stem}.parquet", stem)
    assert out.endswith("_averaged.parquet") and not (tmp_path / "weather_x_grid.parquet").exists()
    got = pl.read_parquet(out).sort("time")
    want = weather.transformation_pipe(raw, mode="averaged").sort("time")
    for c in ("airTemperature", "relativeHumidity", "windSpeed", "sunElevation", "DNI"):
        assert got[c].to_numpy()[1:] == pytest.approx(want[c].to_numpy()[1:], abs=1e-6), c
    assert weather._cache_mode(got) == "averaged"


def _grid(wind=3.0, ghi_scale=1.0):
    base = _year_series()
    return pl.concat([base.with_columns(pl.lit(la).alias("latitude"), pl.lit(lo).alias("longitude"),
                                        pl.lit(wind).alias("windSpeed"),
                                        (pl.col("GHI") * ghi_scale).alias("GHI"))
                      for la in (41.4, 41.5) for lo in (2.1, 2.2)])


def _obs(df, wind_ratio=0.6, td_offset=1.5, n=6, rain_ratio=2.0, ghi_ratio=0.95):
    """Stations among the grid points measuring the model's daily values times
    ``*_ratio`` (plus ``td_offset``), and the temperature as it is."""
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(2.11, 2.19, n), rng.uniform(41.41, 41.49, n)
    st = gpd.GeoDataFrame({"station": [f"xema:{i}" for i in range(n)], "source": "xema",
                           "nombre": [f"S{i}" for i in range(n)], "altitud": 0.0},
                          geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    model, days = sf.model_daily(df, lat, lon)
    t = df.filter((pl.col("latitude") == 41.4) & (pl.col("longitude") == 2.1)).to_pandas()
    t["fecha"] = t["time"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D")
    day = t.groupby("fecha")["airTemperature"].agg(["max", "min"]).reset_index()
    rows = []
    for i, s in enumerate(st["station"]):
        rows.append(pd.DataFrame({"station": s, "fecha": pd.to_datetime(days), "wind": model["wind"][i] * wind_ratio,
                                  "td": model["td"][i] + td_offset, "prec": model["prec"][i] * rain_ratio,
                                  "ghi": model["ghi"][i] * ghi_ratio}))
    d = pd.concat(rows).merge(pd.concat([day.assign(station=s) for s in st["station"]])
                              .rename(columns={"max": "tmax", "min": "tmin"}), on=["station", "fecha"])
    return sc.StationObservations(st, d)


def test_factors_are_the_stations_ratios_by_month():
    df = _grid()
    obs = _obs(df)
    field = sf.fit_factors(df, obs, [2.1, 41.4, 2.2, 41.5])
    f = field.at([41.45, 43.0], [2.15, 2.15])          # among the stations, and far away
    assert f["wind"] == pytest.approx(np.full((2, 12), 0.6), rel=1e-6)
    assert f["ghi"] == pytest.approx(np.full((2, 12), 0.95), rel=1e-6)
    assert f["dew_point"] == pytest.approx(np.full((2, 12), 1.5), abs=1e-6)
    assert field.info["wind"]["stations"] == 6 and field.info["wind"]["loo_after"] < 1e-6
    assert "wind speed x0.60" in field.note()
    base = weather.station_timeseries(df, 41.4, 2.1)
    out = sf.apply_factors(base, {v: a[0] for v, a in f.items()})
    assert out["windSpeed"].to_numpy() == pytest.approx(0.6 * base["windSpeed"].to_numpy())
    td = out["dewAirTemperature"].to_numpy()
    assert td == pytest.approx(np.minimum(base["dewAirTemperature"].to_numpy() + 1.5,
                                          base["airTemperature"].to_numpy()))
    assert (out["relativeHumidity"].to_numpy() >= base["relativeHumidity"].to_numpy() - 1e-9).all()


def test_a_sensor_far_from_the_network_is_left_out():
    v = np.array([0.0, 0.01, -0.01, 0.02, -0.02, 1.5])
    assert list(sf._qc(v)) == [True] * 5 + [False]


def _buildings():
    pts = gpd.GeoSeries(gpd.points_from_xy([2.15, 2.12, 2.18], [41.45, 41.42, 41.47]),
                        crs="EPSG:4326").to_crs(25831)
    return gpd.GeoDataFrame({"building_reference": ["a", "b", "c"]},
                            geometry=pts.buffer(5.0).envelope, crs=25831)


def test_join_weather_aligns_wind_rain_and_humidity(monkeypatch):
    df = _grid()
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: df)
    obs = _obs(df)
    ind = ["wind_speed_mean", "precipitation", "relative_humidity_mean", "ghi"]
    raw = weather.join_weather(_buildings(), "x", years=[2023], indicators=ind, verbose=False)
    cor = weather.join_weather(_buildings(), "x", years=[2023], indicators=ind, stations=obs,
                               verbose=False)
    k = weather.WEATHER_PREFIX
    assert cor[f"{k}wind_speed_mean_2023"].to_numpy() == pytest.approx(
        0.6 * raw[f"{k}wind_speed_mean_2023"].to_numpy(), rel=1e-4)
    assert cor[f"{k}precipitation_2023"].to_numpy() == pytest.approx(
        2.0 * raw[f"{k}precipitation_2023"].to_numpy(), rel=1e-3)
    assert (cor[f"{k}relative_humidity_mean_2023"] > raw[f"{k}relative_humidity_mean_2023"] + 3).all()
    off = weather.join_weather(_buildings(), "x", years=[2023], indicators=ind, stations=obs,
                               station_factors=False, verbose=False)
    assert off[f"{k}wind_speed_mean_2023"].to_numpy() == pytest.approx(
        raw[f"{k}wind_speed_mean_2023"].to_numpy())


def test_point_weather_is_the_layer_at_the_point(monkeypatch):
    df = _grid()
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: df)
    obs = _obs(df)
    b = _buildings()
    layer = weather.join_weather(b, "x", years=[2023], stations=obs, verbose=False,
                                 indicators=["t_mean", "relative_humidity_mean", "wind_speed_mean",
                                             "ghi", "hdd"])
    c = b.geometry.centroid.to_crs(4326)
    pw = weather.point_weather("x", c.y.to_numpy(), c.x.to_numpy(), years=[2023], stations=obs)
    assert sorted(pw["point"].unique().to_list()) == [0, 1, 2]
    assert {"airTemperature", "relativeHumidity", "windSpeed", "GHI", "DNI", "DHI",
            "sunElevation"} <= set(pw.columns)
    k = weather.WEATHER_PREFIX
    for i in range(3):
        s = weather.weather_statistics(pw.filter(pl.col("point") == i).drop("point"))
        # Linear in the series: equal; the rest within the lattice's step.
        assert s["t_mean"] == pytest.approx(layer[f"{k}air_temperature_mean_2023"].iloc[i], abs=0.02)
        assert s["wind_mean"] == pytest.approx(layer[f"{k}wind_speed_mean_2023"].iloc[i], rel=1e-3)
        assert s["ghi_total_kwh_m2"] == pytest.approx(layer[f"{k}ghi_2023"].iloc[i], rel=1e-3)
        assert s["rh_mean"] == pytest.approx(layer[f"{k}relative_humidity_mean_2023"].iloc[i], abs=0.2)
        assert s["HDD"] == pytest.approx(layer[f"{k}hdd_2023"].iloc[i], rel=0.02)


def test_coastline_from_a_land_polygon():
    land = shapely.box(24.9, 35.0, 25.3, 35.32)              # land up to 35.32 N, sea beyond
    sea_lat = np.array([35.4, 35.45, 35.4])
    sea_lon = np.array([25.0, 25.1, 25.2])
    coast = mc.coastline(None, [24.9, 35.0, 25.3, 35.5], sea_lat, sea_lon, crs="EPSG:32635", land=land)
    assert coast is not None
    y = gpd.GeoSeries(shapely.get_parts(coast), crs="EPSG:32635").centroid.to_crs(4326).y
    assert np.allclose(y, 35.32, atol=0.01)                   # the land's northern edge
    shore = gpd.GeoSeries(gpd.points_from_xy([25.1, 25.1], [35.315, 35.1]), crs=4326).to_crs(32635)
    d = mc.coast_distance(coast, shore.x.to_numpy(), shore.y.to_numpy())
    idx = mc.coast_index(d, 10.0)
    assert idx[0] > 0.9 and idx[1] < 0.15


def test_lst_heatwave_days_follow_the_given_weather():
    from hypercadaster_ES import lst_model as lm
    base = _year_series().with_columns(pl.lit(500.0).alias("GHI"))
    rng = np.random.default_rng(0)
    X = lm.covariates_at(base, base["time"].to_numpy()[::97])
    model = lm.fit_pixel_model(X[:, :1, None] + rng.normal(5, 1, (len(X), 2, 2)), X)
    hot = base.with_columns(pl.when(pl.col("time").dt.month() == 7).then(45.0)
                            .otherwise(pl.col("airTemperature")).alias("airTemperature"))
    bands, info = lm.season_products(model, base, 2023, heatwave_df=hot)
    want = weather.heat_stress_daily(hot)
    want = {str(d) for d, f in zip(want["date"], want["heatwave"]) if f and d.month in (6, 7, 8)}
    assert set(info["heatwave_dates"]) == want and len(want) >= 29
    assert info["heatwave_source"] == lm.HEATWAVE_SOURCE
    assert np.isfinite(bands["lst_model_heatwave"]).all()
    # Without it: ERA5-Land's own days.
    _, info0 = lm.season_products(model, base, 2023)
    assert info0["heatwave_source"] != lm.HEATWAVE_SOURCE
