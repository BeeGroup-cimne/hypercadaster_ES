"""The weather stations the climate was aligned to, as a layer: modelled as
buildings (validation.station_layer), carried through merge's attrs and
written by the aggregation export (offline, synthetic grid and stations)."""
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest

from hypercadaster_ES import aggregation as agg
from hypercadaster_ES import station_correction as sc
from hypercadaster_ES import validation
from hypercadaster_ES import weather
from test_microclimate import _year_series


def _setup(monkeypatch):
    base = _year_series()
    cells = [base.with_columns(pl.lit(la).alias("latitude"), pl.lit(lo).alias("longitude"))
             for la in (41.4, 41.5) for lo in (2.1, 2.2)]
    monkeypatch.setattr(weather, "load_ERA5Land", lambda **kw: pl.concat(cells))
    t = base.select("time", "airTemperature").to_pandas()
    t["fecha"] = t["time"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D")
    day = t.groupby("fecha")["airTemperature"].agg(["max", "min"]).reset_index()
    rng = np.random.default_rng(0)
    # Six stations among the buildings, one 80 km away (not the area's).
    lon = np.r_[rng.uniform(2.11, 2.19, 6), 3.1]
    lat = np.r_[rng.uniform(41.41, 41.49, 6), 41.45]
    st = gpd.GeoDataFrame({"station": [f"xema:{i}" for i in range(7)], "source": "xema",
                           "nombre": [f"S{i}" for i in range(7)], "altitud": 50.0},
                          geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    daily = pd.concat([pd.DataFrame({"station": s, "fecha": day["fecha"], "tmax": day["max"] + 2.0,
                                     "tmin": day["min"] - 1.0}) for s in st["station"]])
    obs = sc.StationObservations(st, daily)
    pts = gpd.GeoSeries(gpd.points_from_xy([2.15, 2.12, 2.18], [41.45, 41.42, 41.47]),
                        crs="EPSG:4326").to_crs(25831)
    gdf = gpd.GeoDataFrame({"building_reference": ["a", "b", "c"]},
                           geometry=pts.buffer(5.0).envelope, crs=25831)
    return gdf, obs, day


def test_join_weather_records_the_stations_used(monkeypatch):
    gdf, obs, _ = _setup(monkeypatch)
    out = weather.join_weather(gdf, "ignored", years=[2023], indicators=["t_mean"],
                               stations=obs, verbose=False)
    used = out.attrs["weather_stations_used"][2023]
    assert sorted(used["station"]) == [f"xema:{i}" for i in range(6)]
    assert len(used["offset_max"]) == len(used["offset_min"]) == 6
    plain = weather.join_weather(gdf, "ignored", years=[2023], indicators=["t_mean"],
                                 verbose=False)
    assert "weather_stations_used" not in plain.attrs


def test_station_layer_models_the_stations_used(monkeypatch):
    gdf, obs, day = _setup(monkeypatch)
    layer = validation.station_layer(gdf, "wd", obs, years=[2023],
                                     indicators=["t_mean", "tropical_nights"])
    assert list(layer["station"]) == [f"xema:{i}" for i in range(6)]   # not the far one
    assert layer.crs.to_epsg() == 25831 and layer.geom_type.eq("Point").all()
    assert (layer["name"] == [f"S{i}" for i in range(6)]).all()
    # Observed: what the stations measured; modelled: aligned to them (in-sample).
    assert layer["obs_tx_mean_2023"].to_numpy() == pytest.approx(day["max"].mean() + 2.0)
    assert layer["obs_n_days_2023"].eq(len(day)).all()
    err = layer["we__air_temperature_daily_max_mean_2023"] - layer["obs_tx_mean_2023"]
    assert np.abs(err).max() < 0.3
    assert {"we__air_temperature_mean_2023", "we__tropical_nights_2023",
            "station_offset_max_2023", "station_offset_min_2023"} <= set(layer.columns)
    # Through the attrs and back.
    back = validation.station_layer_from_attrs(validation.station_layer_to_attrs(layer))
    assert back.crs == layer.crs and back.geom_equals(layer.geometry).all()
    pd.testing.assert_frame_equal(pd.DataFrame(back.drop(columns="geometry")),
                                  pd.DataFrame(layer.drop(columns="geometry")),
                                  check_dtype=False)
    # Without stations in the area: no layer.
    far = obs.subset(["xema:6"])
    assert validation.station_layer(gdf, "wd", far, years=[2023], indicators=["t_mean"]) is None


def _stations(crs):
    st = gpd.GeoDataFrame(
        {"station": ["xema:A", "aemet:B"], "source": ["xema", "aemet"], "name": ["A", "B"],
         "altitude_m": [10.0, 20.0],
         "we__air_temperature_mean_2023": [16.0, 17.0], "we__tropical_nights_2023": [40.0, 55.0],
         "we__air_temperature_daily_max_mean_2023": [21.0, 22.0],
         "we__tropical_nights_air_2023": [30.0, 41.0],
         "obs_n_days_2023": [365, np.nan], "obs_tx_mean_2023": [20.5, np.nan],
         "obs_tropical_nights_air_2023": [33.0, np.nan],
         "station_offset_max_2023": [0.2, -0.4], "station_offset_min_2023": [-0.1, 0.6]},
        geometry=gpd.points_from_xy([430030.0, 430130.0], [4580030.0, 4580030.0]), crs=crs)
    return st


def test_export_writes_the_station_layer(building_gdf, tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    frame = building_gdf.copy()
    frame["we__air_temperature_mean_2023"] = 16.5
    frame["we__tropical_nights_2023"] = 45.0
    frame.attrs["weather_stations"] = validation.station_layer_to_attrs(_stations(frame.crs))
    out = agg.aggregate_and_export(frame, str(tmp_path / "o"), "t", verbose=False)
    import pyogrio
    assert "weather_stations" in {n for n, _ in pyogrio.list_layers(out["gpkg"])}
    s = gpd.read_file(out["gpkg"], layer="weather_stations")
    assert list(s["name"]) == ["A", "B"] and s.geom_type.eq("Point").all()
    # The cells' climate outputs under the same names ...
    assert list(s["t_mean_2023"]) == [16.0, 17.0] and list(s["tropical_nights_2023"]) == [40.0, 55.0]
    # ... and the station's own indicators: model, observed, model - observed.
    assert list(s["model_tx_mean_2023"]) == [21.0, 22.0]
    assert s.loc[0, "err_tx_mean_2023"] == pytest.approx(0.5)
    assert s.loc[0, "err_tropical_nights_air_2023"] == pytest.approx(-3.0)
    assert pd.isna(s.loc[1, "obs_tx_mean_2023"]) and pd.isna(s.loc[1, "err_tx_mean_2023"])
    assert list(s["station_offset_min_2023"]) == [-0.1, 0.6]
    # Off in the config: no layer.
    cfg = agg.load_config()
    cfg["weather_stations"]["enabled"] = False
    out = agg.aggregate_and_export(frame, str(tmp_path / "p"), "t", config=cfg, verbose=False)
    assert "weather_stations" not in {n for n, _ in pyogrio.list_layers(out["gpkg"])}


def test_difference_maps_are_centred_on_zero():
    layer = pd.DataFrame({"err": [-1.0, 0.5, 3.0, 2.0]})
    specs = agg._map_specs(layer, "s", [{"column": "err", "symmetric": True, "classes": 6}],
                           "x.gpkg", {})
    b = specs[0]["params"]["breaks"]
    assert b[0] == pytest.approx(-3.0) and b[-1] == pytest.approx(3.0) and len(b) == 7


@pytest.mark.skipif(agg.find_qgis_python() is None, reason="no PyQGIS interpreter")
def test_qgis_project_has_the_station_points(building_gdf, tmp_path):
    frame = building_gdf.copy()
    frame["we__air_temperature_mean_2023"] = np.linspace(16, 17, len(frame))
    frame["we__tropical_nights_2023"] = np.linspace(40, 50, len(frame))
    frame.attrs["weather_stations"] = validation.station_layer_to_attrs(_stations(frame.crs))
    out = agg.aggregate_and_export(frame, str(tmp_path / "q"), "t", verbose=False)
    import subprocess
    check = (
        "from qgis.core import QgsApplication, QgsProject, QgsVectorLayer, QgsWkbTypes\n"
        "a = QgsApplication([], False); a.initQgis()\n"
        f"p = QgsProject.instance(); p.read({out['qgis']!r})\n"
        "g = [c for c in p.layerTreeRoot().children() if c.name().startswith('Weather stations')]\n"
        "ls = [n.layer() for n in g[0].findLayers()]\n"
        "print(len(ls), all(l.isValid() and l.geometryType() == QgsWkbTypes.PointGeometry\n"
        "                   and l.labelsEnabled() for l in ls),\n"
        "      p.layerTreeRoot().children()[0].name().startswith('Weather stations'))\n")
    r = subprocess.run([agg.find_qgis_python(), "-c", check], capture_output=True, text=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    n, ok, first = r.stdout.split()[-3:]
    assert int(n) >= 3 and ok == "True" and first == "True"


def test_tiles_merged_match_one_export(building_gdf, tmp_path, monkeypatch):
    """Two parts exported apart, then merged (export_tiles): the same cells as
    one export of the whole, the satellite cells on their border included."""
    import rasterio
    from rasterio.transform import from_origin
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    x0, y0 = 430000.0, 4580200.0
    rng = np.random.default_rng(1)
    ndvi = rng.uniform(0, 0.9, (20, 20)).astype("float32")
    lst = (45 - 15 * ndvi + rng.normal(0, 1, (20, 20))).astype("float32")

    def _raster(path, c0, c1):
        with rasterio.open(path, "w", driver="GTiff", height=20, width=c1 - c0, count=2,
                           dtype="float32", crs="EPSG:25831", nodata=np.nan,
                           transform=from_origin(x0 + 10 * c0, y0, 10, 10)) as d:
            d.write(np.stack([ndvi[:, c0:c1], lst[:, c0:c1]]))
            d.set_band_description(1, "ndvi")
            d.set_band_description(2, "lst")
        return str(path)

    cfg = agg.load_config()
    cfg["satellite"]["gap_fill"]["enabled"] = False
    cfg["satellite"]["statistics"] = ["mean", "std", "green_share", "n_pixels"]
    frame = building_gdf.copy()
    frame["we__air_temperature_mean_2023"] = np.linspace(16, 17, len(frame))
    whole = agg.aggregate_and_export(frame, str(tmp_path / "whole"), "whole", config=cfg,
                                     rasters=[_raster(tmp_path / "w.tif", 0, 20)],
                                     aggregations=["buildings", "grid_100m"], verbose=False)
    # Parts split by buildings (7 + 3) and the raster mid-cell (column 15).
    stations = _stations(frame.crs)
    for name, rows, (c0, c1), st in (("t1", slice(0, 7), (0, 15), stations.iloc[[0]]),
                                     ("t2", slice(7, 10), (15, 20), stations)):
        d = tmp_path / "aggregations" / name
        part = frame.iloc[rows].copy()
        part.attrs["weather_stations"] = validation.station_layer_to_attrs(st)
        agg.aggregate_and_export(part, str(d), name, config=cfg,
                                 rasters=[_raster(tmp_path / f"{name}.tif", c0, c1)],
                                 aggregations=["buildings", "grid_100m"], verbose=False)
        part.to_pickle(d / f"{name}_merged.pkl", compression="gzip")
    out = agg.export_tiles(str(tmp_path), ["t1", "t2"], "all", config=cfg,
                           aggregations=["buildings", "grid_100m"])
    a = whole["layers"]["grid_100m"].set_index("cell_id").sort_index()
    b = out["layers"]["grid_100m"].set_index("cell_id").sort_index()
    assert list(a.index) == list(b.index)
    for c in ("n_buildings", "dwellings", "t_mean_2023", "n_pixels", "lst_mean", "ndvi_mean",
              "green_share"):
        assert b[c].to_numpy() == pytest.approx(a[c].to_numpy(), rel=1e-6), c
    assert b["lst_std"].to_numpy() == pytest.approx(a["lst_std"].to_numpy(), rel=0.1)
    # Every building once, every station once (the copy of the part holding it).
    assert len(gpd.read_file(out["gpkg"], layer="buildings")) == len(frame)
    s = gpd.read_file(out["gpkg"], layer="weather_stations")
    assert sorted(s["station"]) == ["aemet:B", "xema:A"]
    assert os.path.exists(tmp_path / "aggregations" / "all" / "all_satellite.vrt")
    with rasterio.open(tmp_path / "aggregations" / "all" / "all_satellite.vrt") as v:
        assert v.width == 20 and v.descriptions[:2] == ("ndvi", "lst")
