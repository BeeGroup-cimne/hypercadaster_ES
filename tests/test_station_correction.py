"""Station correction of the ERA5-Land climate: variogram, kriging, the daily
stretch, the local offsets and join_weather aligned to synthetic stations
(offline)."""
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest

from hypercadaster_ES import station_correction as sc
from hypercadaster_ES import weather
from test_microclimate import _year_series


def test_variogram_and_kriging_recover_a_smooth_field():
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 100_000, (80, 2))
    days = 300
    # Daily anomalies with an exponential covariance (range 20 km) + station noise.
    d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(axis=2))
    L = np.linalg.cholesky(np.exp(-d / 20_000) + 1e-9 * np.eye(80))
    field = L @ rng.normal(0, 1, (80, days))
    eps = field + rng.normal(0, 0.4, (80, days))
    xy, t = pts[:60], pts[60:]
    vg = sc.fit_variogram(xy, eps[:60])
    assert vg["psill"] == pytest.approx(1.0, abs=0.3)
    assert vg["nugget"] == pytest.approx(0.16, abs=0.1)
    assert 10_000 < vg["range_m"] < 40_000
    w = sc.kriging_weights(xy, t, vg["nugget"], vg["psill"], vg["range_m"])
    err = w @ eps[:60] - field[60:]
    assert np.sqrt(np.mean(err ** 2)) < 0.8 * np.sqrt(np.mean(field[60:] ** 2))


def test_stretch_moves_the_extremes():
    h = np.arange(72)
    T = 15 + 5 * np.sin(2 * np.pi * (h - 9) / 24)
    days, starts, counts = sc.day_index(pd.date_range("2025-01-01", periods=72, freq="h"))
    cx, cn = np.array([2.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.5])
    T2 = sc.stretch(T, starts, counts, cx, cn)
    tx0, tn0 = sc.daily_extremes(T, starts)
    tx, tn = sc.daily_extremes(T2, starts)
    assert np.allclose(tx - tx0, cx) and np.allclose(tn - tn0, cn)


def test_local_offsets_fade_away_from_the_station():
    xy = np.array([[0.0, 0.0], [20_000.0, 0.0]])
    dx, dn = sc.local_offsets(xy, np.array([1.0, -0.5]), np.array([1.2, 0.0]),
                              np.array([[0.0, 0.0], [500.0, 0.0], [10_000.0, 0.0]]), range_m=1500)
    assert dn[0] == pytest.approx(1.2, abs=0.1) and dx[0] == pytest.approx(1.0, abs=0.1)
    assert 0 < dn[1] < dn[0]
    assert abs(dn[2]) < 0.01 and abs(dx[2]) < 0.01


def test_join_weather_follows_the_stations(monkeypatch):
    base = _year_series()
    cells = [base.with_columns(pl.lit(la).alias("latitude"), pl.lit(lo).alias("longitude"))
             for la in (41.4, 41.5) for lo in (2.1, 2.2)]
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: pl.concat(cells))
    # Stations see a wider day than the grid: maxima 2 K warmer, minima 1 K cooler.
    t = base.select("time", "airTemperature").to_pandas()
    t["fecha"] = t["time"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D")
    day = t.groupby("fecha")["airTemperature"].agg(["max", "min"]).reset_index()
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(2.11, 2.19, 6), rng.uniform(41.41, 41.49, 6)
    st = gpd.GeoDataFrame({"station": [f"x:{i}" for i in range(6)], "source": "xema",
                           "nombre": "s", "altitud": np.nan},
                          geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    daily = pd.concat([pd.DataFrame({"station": s, "fecha": day["fecha"], "tmax": day["max"] + 2.0,
                                     "tmin": day["min"] - 1.0}) for s in st["station"]])
    obs = sc.StationObservations(st, daily)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy([2.15, 2.12], [41.45, 41.42]),
                           crs="EPSG:4326").to_crs(25831)
    ind = ["t_max", "t_min", "tx_mean", "tn_mean", "t_mean"]
    plain = weather.join_weather(pts, "ignored", years=[2023], indicators=ind, verbose=False)
    out = weather.join_weather(pts, "ignored", years=[2023], indicators=ind, stations=obs,
                               verbose=False)
    diff = out.filter(like="we__") - plain.filter(like="we__")
    assert diff["we__air_temperature_daily_max_mean_2023"].to_numpy() == pytest.approx([2.0, 2.0], abs=0.3)
    assert diff["we__air_temperature_daily_min_mean_2023"].to_numpy() == pytest.approx([-1.0, -1.0], abs=0.3)
    assert diff["we__air_temperature_max_2023"].to_numpy() == pytest.approx([2.0, 2.0], abs=0.3)
    # Without stations in the area: no correction.
    far = sc.StationObservations(st.assign(geometry=gpd.points_from_xy(lon + 5, lat)), daily)
    same = weather.join_weather(pts, "ignored", years=[2023], indicators=ind, stations=far,
                                verbose=False)
    assert np.allclose(same.filter(like="we__").to_numpy(), plain.filter(like="we__").to_numpy())


def test_observations_subset():
    st = gpd.GeoDataFrame({"station": ["a", "b"], "source": "xema", "altitud": [1, 2]},
                          geometry=gpd.points_from_xy([0, 1], [0, 1]), crs="EPSG:4326")
    d = pd.DataFrame({"station": ["a", "b", "b"], "fecha": pd.to_datetime(["2025-01-01"] * 3),
                      "tmax": 1.0, "tmin": 0.0})
    sub = sc.StationObservations(st, d).subset(["b"])
    assert len(sub) == 1 and set(sub.daily["station"]) == {"b"}


def test_only_the_stations_of_the_area_are_used(monkeypatch):
    base = _year_series()
    cells = [base.with_columns(pl.lit(round(la, 1)).alias("latitude"), pl.lit(round(lo, 1)).alias("longitude"))
             for la in np.arange(41.0, 41.45, 0.1) for lo in np.arange(2.0, 2.45, 0.1)]
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: pl.concat(cells))
    t = base.select("time", "airTemperature").to_pandas()
    t["fecha"] = t["time"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D")
    day = t.groupby("fecha")["airTemperature"].agg(["max", "min"]).reset_index()
    # Stations ~30 km east of the buildings, still inside the loaded grid.
    lon, lat = np.array([2.38, 2.39, 2.4]), np.array([41.05, 41.1, 41.15])
    st = gpd.GeoDataFrame({"station": ["a", "b", "c"], "source": "xema", "nombre": "s",
                           "altitud": np.nan}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    daily = pd.concat([pd.DataFrame({"station": s, "fecha": day["fecha"], "tmax": day["max"] + 2.0,
                                     "tmin": day["min"] - 1.0}) for s in st["station"]])
    obs = sc.StationObservations(st, daily)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy([2.05, 2.06], [41.05, 41.06]),
                           crs="EPSG:4326").to_crs(25831)
    kw = dict(years=[2023], indicators=["tx_mean"], verbose=False)
    plain = weather.join_weather(pts, "ignored", **kw)["we__air_temperature_daily_max_mean_2023"]
    near = weather.join_weather(pts, "ignored", stations=obs, **kw)["we__air_temperature_daily_max_mean_2023"]
    wide = weather.join_weather(pts, "ignored", stations=obs, station_margin_km=50,
                                **kw)["we__air_temperature_daily_max_mean_2023"]
    assert np.allclose(near, plain)                                  # 30 km away: not the area's
    assert (wide - plain).to_numpy() == pytest.approx([2.0, 2.0], abs=0.3)


def test_a_station_past_the_last_grid_point_is_used(monkeypatch):
    base = _year_series()
    cells = [base.with_columns(pl.lit(round(la, 1)).alias("latitude"), pl.lit(round(lo, 1)).alias("longitude"))
             for la in np.arange(41.0, 41.45, 0.1) for lo in np.arange(2.0, 2.45, 0.1)]
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: pl.concat(cells))
    t = base.select("time", "airTemperature").to_pandas()
    t["fecha"] = t["time"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D")
    day = t.groupby("fecha")["airTemperature"].agg(["max", "min"]).reset_index()
    # A cape 0.12° east of the last land grid point (2.4), and one 0.3° out (no grid there).
    st = gpd.GeoDataFrame({"station": ["cape", "sea"], "source": "aemet", "nombre": "s",
                           "altitud": np.nan},
                          geometry=gpd.points_from_xy([2.52, 2.7], [41.2, 41.2]), crs="EPSG:4326")
    daily = pd.concat([pd.DataFrame({"station": s, "fecha": day["fecha"], "tmax": day["max"] + d,
                                     "tmin": day["min"]}) for s, d in (("cape", 2.0), ("sea", 6.0))])
    obs = sc.StationObservations(st, daily)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy([2.5], [41.2]), crs="EPSG:4326").to_crs(25831)
    kw = dict(years=[2023], indicators=["tx_mean"], verbose=False, station_margin_km=30)
    col = "we__air_temperature_daily_max_mean_2023"
    plain = weather.join_weather(pts, "ignored", **kw)[col]
    out = weather.join_weather(pts, "ignored", stations=obs, **kw)[col]
    assert (out - plain).to_numpy() == pytest.approx([2.0], abs=0.3)
