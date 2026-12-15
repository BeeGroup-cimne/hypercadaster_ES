"""merge_bounding_box: batches, their cache, and the satellite / climate layers
joined once over the widened box; export_merged finds the rasters (offline)."""
import geopandas as gpd
import pandas as pd
import shapely

import hypercadaster_ES as hc
from hypercadaster_ES import functions, remote_sensing, utils, weather, aggregation


def _patch(monkeypatch, calls):
    codes = ["08900", "08019", "08101", "08169", "08245"]
    monkeypatch.setattr(utils, "get_ine_codes_from_bounding_box", lambda wd, bbox: [f"i{c}" for c in codes])
    monkeypatch.setattr(utils, "ine_to_cadaster_codes", lambda ine: [c[1:] for c in ine])
    monkeypatch.setattr(utils, "municipalities_bbox", lambda wd, ine: [1.0, 41.0, 3.0, 42.0])
    monkeypatch.setattr(functions, "download", lambda **kw: calls["download"].append(kw["cadaster_codes"]))

    def fake_merge(**kw):
        calls["merge"].append(kw)
        return gpd.GeoDataFrame({"cadaster_code": kw["cadaster_codes"]},
                                geometry=[shapely.Point(0, 0)] * len(kw["cadaster_codes"]),
                                crs="EPSG:25831")
    monkeypatch.setattr(functions, "merge", fake_merge)

    def fake_rs(gdf, rs_dir, **kw):
        calls["rs"].append(kw)
        return gdf.assign(rs__ndvi_2026=0.5)
    monkeypatch.setattr(remote_sensing, "join_remote_sensing", fake_rs)

    def fake_we(gdf, era5_dir, **kw):
        calls["we"].append(kw)
        return gdf.assign(we__hdd_2025=1000.0)
    monkeypatch.setattr(weather, "join_weather", fake_we)


def test_merge_bounding_box(monkeypatch, tmp_path):
    calls = {"download": [], "merge": [], "rs": [], "we": []}
    _patch(monkeypatch, calls)
    kw = dict(use_CAT_files=True, social_ES_layer=True, remote_sensing_layer=True,
              remote_sensing_lst_fusion=True, weather_layer=True, weather_years=1)
    gdf = hc.merge_bounding_box(str(tmp_path), [1.9, 41.2, 2.6, 41.6], batch_size=2, **kw)
    assert sorted(gdf["cadaster_code"]) == ["08019", "08101", "08169", "08245", "08900"]
    # Barcelona alone, the rest in pairs; layers joined once, not per batch.
    assert [m["cadaster_codes"] for m in calls["merge"]] == [["08900"], ["08019", "08101"], ["08169", "08245"]]
    for m in calls["merge"]:
        assert not any(k.startswith(("weather_", "remote_sensing_")) for k in m)
        assert m["neighborhood_layer"] is False and m["open_data_layers"] is False
        assert m["use_CAT_files"] is True
    assert len(calls["rs"]) == 1 and calls["rs"][0]["bbox"] == [1.0, 41.0, 3.0, 42.0]
    assert calls["rs"][0]["name"] == "bbox_1p9_41p2_2p6_41p6" and calls["rs"][0]["lst_fusion"]
    assert len(calls["we"]) == 1 and calls["we"][0]["years"] == 1
    fusion = calls["we"][0]["lst_rasters"][0].split("/")[-1]
    assert fusion.startswith("bbox_1p9_41p2_2p6_41p6_") and fusion.endswith("_m06-08_lstfusion.tif")
    assert "rs__ndvi_2026" in gdf and "we__hdd_2025" in gdf

    # A second run reads the cached batches; other merge arguments start new ones.
    calls["merge"].clear()
    hc.merge_bounding_box(str(tmp_path), [1.9, 41.2, 2.6, 41.6], batch_size=2, **kw)
    assert calls["merge"] == []
    hc.merge_bounding_box(str(tmp_path), [1.9, 41.2, 2.6, 41.6], batch_size=2,
                          **{**kw, "social_ES_years": 2})
    assert len(calls["merge"]) == 3


def test_merge_bounding_box_without_layers(monkeypatch, tmp_path):
    calls = {"download": [], "merge": [], "rs": [], "we": []}
    _patch(monkeypatch, calls)
    hc.merge_bounding_box(str(tmp_path), [1.9, 41.2, 2.6, 41.6], weather_layer=True)
    assert calls["rs"] == [] and calls["we"][0]["lst_rasters"] is None   # no fusion: no urban term


def test_export_merged_finds_the_rasters(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(aggregation, "aggregate_and_export", lambda gdf, **kw: seen.update(kw) or kw)
    monkeypatch.setattr(utils, "municipality_area", lambda d, c, crs: shapely.box(0, 0, 1, 1))
    gdf = gpd.GeoDataFrame({"cadaster_code": ["25095", "25900"]},
                           geometry=[shapely.Point(0, 0)] * 2, crs="EPSG:25831")
    aggregation.export_merged(gdf, str(tmp_path), remote_sensing_year=2025)
    assert seen["aggregations"] is None                       # the config's default
    assert seen["name"] == "25095_25900"
    assert seen["out_dir"] == f"{tmp_path}/aggregations/25095_25900"
    assert [r.split("/")[-1] for r in seen["rasters"]] == ["25095_2025_m06-08.tif", "25900_2025_m06-08.tif"]
    assert seen["extra_rasters"][1].endswith("25095_2025_m06-08_lstfusion.tif")
    assert seen["satellite_label"] == "months 6-8 of 2025" and seen["area"] is not None
    aggregation.export_merged(gdf, str(tmp_path), bbox=[1.9, 41.2, 2.6, 41.6], remote_sensing_year=2025)
    assert seen["name"] == "bbox_1p9_41p2_2p6_41p6"
    assert [r.split("/")[-1] for r in seen["rasters"]] == ["bbox_1p9_41p2_2p6_41p6_2025_m06-08.tif"]
