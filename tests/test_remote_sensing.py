"""Satellite NDVI/LST layer: the raster, the building join and the pixel
aggregations to grid, H3 and street network (offline, synthetic raster)."""
import datetime as dt

import numpy as np
import geopandas as gpd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

import hypercadaster_ES as hc
from hypercadaster_ES import remote_sensing as rs

X0, Y0, PX = 430000.0, 4580200.0, 10.0  # top-left corner, 10 m pixels
NROW, NCOL = 20, 20                      # a 200 m x 200 m raster


@pytest.fixture
def raster_path(tmp_path):
    """NDVI 0.8 on the west half (a park), 0.1 on the east half; LST 30 °C west,
    40 °C east; the top-right 2x2 pixels are NaN (no clear observation)."""
    ndvi = np.full((NROW, NCOL), 0.1, dtype="float32")
    ndvi[:, : NCOL // 2] = 0.8
    lst = np.where(ndvi > 0.5, 30.0, 40.0).astype("float32")
    ndvi[:2, -2:] = np.nan
    lst[:2, -2:] = np.nan
    path = tmp_path / "area_2025_m06-08.tif"
    with rasterio.open(path, "w", driver="GTiff", height=NROW, width=NCOL, count=2,
                       dtype="float32", crs="EPSG:25831",
                       transform=from_origin(X0, Y0, PX, PX), nodata=np.nan) as dst:
        dst.write(np.stack([ndvi, lst]))
        dst.set_band_description(1, "ndvi")
        dst.set_band_description(2, "lst")
    return str(path)


def test_season_and_year():
    assert rs.season_dates(2024, (6, 8)) == ("2024-06-01", "2024-08-31")
    assert rs.season_dates(2024, (2, 2)) == ("2024-02-01", "2024-02-29")
    with pytest.raises(ValueError):
        rs.season_dates(2024, (9, 6))
    # The summer is only usable ~a month after it ends.
    assert rs.resolve_year(None, (6, 8), today=dt.date(2026, 9, 10)) == 2025
    assert rs.resolve_year(None, (6, 8), today=dt.date(2026, 10, 15)) == 2026
    assert rs.resolve_year(2019) == 2019


def test_read_raster(raster_path):
    r = rs.read_surface_indicators(raster_path)
    assert list(r["bands"]) == ["ndvi", "lst"]
    assert r["crs"].to_epsg() == 25831


def test_grid_aggregation(raster_path):
    grid = rs.aggregate_to_grid(raster_path, cell_size_m=100)
    # 200 m x 200 m on a 100 m-aligned origin: four cells, west two are park.
    assert len(grid) == 4
    assert grid["n_pixels"].sum() == NROW * NCOL - 4
    west = grid[grid.geometry.centroid.x < X0 + 100]
    east = grid[grid.geometry.centroid.x > X0 + 100]
    assert np.allclose(west["ndvi_mean"], 0.8) and np.allclose(west["lst_mean"], 30.0)
    assert np.allclose(east["lst_mean"], 40.0) and np.allclose(east["green_share"], 0.0)
    assert np.allclose(west["green_share"], 1.0)
    # Cell ids are absolute (same cell, same id, whatever the raster extent).
    assert f"{int(X0 // 100)}_{int((Y0 - 100) // 100)}" in set(grid["cell_id"])
    assert grid.crs.to_epsg() == 25831
    assert np.allclose(grid.geometry.area, 100 * 100)


def test_h3_aggregation(raster_path):
    pytest.importorskip("h3")
    hexes = rs.aggregate_to_h3(raster_path, resolution=10)
    assert hexes["n_pixels"].sum() == NROW * NCOL - 4
    assert hexes.crs.to_epsg() == 4326
    assert hexes["lst_mean"].between(30, 40).all()
    assert (hexes.geometry.geom_type == "Polygon").all()


def test_network_aggregation(raster_path):
    pytest.importorskip("city2graph")
    # A west-east street across the middle and a north-south one in the park.
    ymid = Y0 - 100
    streets = gpd.GeoDataFrame(geometry=[
        LineString([(X0, ymid), (X0 + 200, ymid)]),
        LineString([(X0 + 50, Y0), (X0 + 50, Y0 - 200)]),
    ], crs="EPSG:25831")
    nodes, edges = rs.aggregate_to_network(raster_path, streets, buffer_m=5)
    # Noded at the crossing: 5 nodes, 4 edges.
    assert len(nodes) == 5 and len(edges) == 4
    assert {"ndvi_mean", "lst_mean", "green_share", "n_pixels", "length_m"} <= set(edges.columns)
    park_edges = edges[edges.geometry.centroid.x < X0 + 60]
    assert np.allclose(park_edges["lst_mean"], 30.0)
    # The east edge runs x 50..200: 5 park pixel columns and 10 east ones.
    east_edge = edges[edges.geometry.centroid.x > X0 + 100]
    assert len(east_edge) == 1
    assert east_edge["lst_mean"].iloc[0] == pytest.approx((5 * 30 + 10 * 40) / 15)
    assert east_edge["green_share"].iloc[0] == pytest.approx(1 / 3)
    # 5 m around a node at a pixel corner reaches no pixel centre.
    assert (nodes["n_pixels"] == 0).any() and nodes["lst_mean"].isna().any()
    G = rs.aggregate_to_network(raster_path, streets, buffer_m=5, as_nx=True)
    assert G.number_of_nodes() == 5 and G.number_of_edges() == 4


def test_building_indicators(raster_path):
    geoms = gpd.GeoSeries([
        box(X0 + 20, Y0 - 120, X0 + 60, Y0 - 80),     # in the park
        box(X0 + 140, Y0 - 120, X0 + 180, Y0 - 80),   # in the east
        box(X0 + 152, Y0 - 58, X0 + 154, Y0 - 56),    # smaller than a pixel
        None,
    ], crs="EPSG:25831")
    out = rs.building_surface_indicators(geoms, raster_path, buffers=(30,))
    assert out.loc[0, "ndvi"] == pytest.approx(0.8) and out.loc[0, "lst"] == pytest.approx(30.0)
    assert out.loc[1, "lst"] == pytest.approx(40.0)
    # No pixel centre inside: the pixel under the centroid.
    assert out.loc[2, "lst"] == pytest.approx(40.0)
    assert np.isnan(out.loc[3, "lst"])
    # Within 30 m of the park building's centroid it is all park.
    assert out.loc[0, "green_share_30m"] == pytest.approx(1.0)
    assert out.loc[1, "ndvi_30m"] == pytest.approx(0.1, abs=1e-6)


def test_join_names_and_degrades(raster_path, building_gdf, monkeypatch):
    monkeypatch.setattr(rs, "_greenshadow_satellite", lambda: None)
    monkeypatch.setattr(rs, "municipality_surface_indicators",
                        lambda *a, **k: raster_path)
    gdf = building_gdf.copy()
    gdf["cadaster_code"] = "99999"
    gdf.index = [0] * len(gdf)  # the merged frame's index need not be unique
    out = rs.join_remote_sensing(gdf, "unused", year=2025, buffers=(50,), verbose=False)
    for c in ("rs__ndvi_2025", "rs__lst_2025", "rs__ndvi_50m_2025",
              "rs__lst_50m_2025", "rs__green_share_50m_2025"):
        assert c in out.columns
    assert out["rs__lst_2025"].notna().all()

    def _missing():
        raise ImportError("no greenshadow")
    monkeypatch.setattr(rs, "_greenshadow_satellite", _missing)
    skipped = rs.join_remote_sensing(building_gdf, "unused", year=2025, verbose=False)
    assert not [c for c in skipped.columns if c.startswith("rs__")]


def test_building_aggregations_average_rs_columns(building_gdf):
    gdf = building_gdf.copy()
    gdf["rs__lst_2025"] = np.arange(len(gdf), dtype=float)
    grid = hc.mergers.aggregate_to_grid(gdf, cell_size_m=100)
    # rs__* columns default to the mean (cells of 6 and 4 buildings).
    assert sorted(grid["rs__lst_2025"]) == pytest.approx([2.5, 7.5])


def test_building_network_aggregation(building_gdf):
    pytest.importorskip("city2graph")
    streets = gpd.GeoDataFrame(geometry=[
        LineString([(430000, 4580000), (430200, 4580000)]),
        LineString([(430100, 4579900), (430100, 4580100)]),
    ], crs="EPSG:25831")
    nodes, edges = hc.mergers.aggregate_to_network(building_gdf, streets, max_distance_m=200)
    assert edges["n_buildings"].sum() == len(building_gdf)
    assert edges["n_dwellings"].sum() == building_gdf["n_dwellings"].sum()
    far = hc.mergers.aggregate_to_network(building_gdf, streets, max_distance_m=1)[1]
    assert far["n_buildings"].sum() == 0


def test_greenshadow_api_check(monkeypatch):
    import sys
    import types
    old = types.ModuleType("greenshadow")
    old.__version__ = "1.2.2"
    sat = types.ModuleType("greenshadow.satellite")
    sat.get_vegetation_surface_indices = lambda polygon, ndvi_start_date="", max_cloud_cover=20: None
    old.satellite = sat
    monkeypatch.setitem(sys.modules, "greenshadow", old)
    monkeypatch.setitem(sys.modules, "greenshadow.satellite", sat)
    with pytest.raises(ImportError, match="old satellite API"):
        rs._greenshadow_satellite()


def test_fill_gaps_leaves_no_gap_fill_bands():
    a = np.full((20, 20), 30.0)
    a[5:8, 5:8] = np.nan
    r = {"bands": {"lst": a.copy(), "lst_night_season": a.copy()}, "transform": from_origin(0, 200, 10, 10),
         "crs": "EPSG:25831", "no_gap_fill": ["lst_night_season"]}
    out = rs.fill_gaps(r, max_distance_m=100)
    assert np.isfinite(out["bands"]["lst"]).all()
    assert np.isnan(out["bands"]["lst_night_season"][5:8, 5:8]).all()
    assert "lst_night_season" not in out["interpolated"]


def test_join_whole_area_one_raster(monkeypatch, tmp_path):
    """by_municipality=False / bbox: a single raster over every municipality."""
    from shapely.geometry import box as sbox
    calls = []

    def fake(rs_dir, name, bounds, **kw):
        calls.append((name, tuple(np.round(bounds, 0))))
        p = str(tmp_path / f"{name}.tif")
        a = np.full((40, 40), 0.5, dtype="float32")
        with rasterio.open(p, "w", driver="GTiff", height=40, width=40, count=2, dtype="float32",
                           crs="EPSG:25831", transform=from_origin(430000, 4580400, 10, 10)) as d:
            d.write(np.stack([a, a * 60]))
            d.set_band_description(1, "ndvi")
            d.set_band_description(2, "lst")
        return p

    monkeypatch.setattr(rs, "_greenshadow_satellite", lambda: None)
    monkeypatch.setattr(rs, "municipality_surface_indicators", fake)
    g = gpd.GeoDataFrame({"cadaster_code": ["25001", "25001", "25002"]},
                         geometry=[sbox(430010, 4580010, 430020, 4580020),
                                   sbox(430110, 4580110, 430120, 4580120),
                                   sbox(430210, 4580210, 430220, 4580220)], crs="EPSG:25831")
    per = rs.join_remote_sensing(g, str(tmp_path), year=2025, verbose=False)
    assert [c[0] for c in calls] == ["25001", "25002"]
    calls.clear()
    whole = rs.join_remote_sensing(g, str(tmp_path), year=2025, by_municipality=False, verbose=False)
    assert len(calls) == 1 and calls[0][0].startswith("area_")
    assert whole["rs__lst_2025"].tolist() == per["rs__lst_2025"].tolist()
    calls.clear()
    rs.join_remote_sensing(g, str(tmp_path), year=2025, bbox=[0.1, 41.3, 0.2, 41.4], verbose=False)
    assert calls[0][0] == "bbox_0p1_41p3_0p2_41p4"
    x0, y0, x1, y1 = calls[0][1]                     # the bbox, in the frame's metres
    assert 250000 < x0 < x1 < 280000 and 4570000 < y0 < y1 < 4590000


def test_raster_covers_and_same_grid(tmp_path):
    from hypercadaster_ES import lst_model as lm
    a = np.zeros((1, 10, 10), "float32")
    p = lm.write_stack(a, from_origin(1000, 2000, 10, 10), "EPSG:25831", ["x"], str(tmp_path / "a.tif"))
    assert rs.raster_covers(p, (1000, 1900, 1100, 2000), "EPSG:25831")
    assert rs.raster_covers(p, (1020, 1920, 1080, 1980), "EPSG:25831")
    assert not rs.raster_covers(p, (900, 1900, 1100, 2000), "EPSG:25831")   # 100 m short
    q = lm.write_stack(a, from_origin(1000, 2000, 10, 10), "EPSG:25831", ["x"], str(tmp_path / "b.tif"))
    r = lm.write_stack(a, from_origin(990, 2000, 10, 10), "EPSG:25831", ["x"], str(tmp_path / "c.tif"))
    assert lm.same_grid(p, q) and not lm.same_grid(p, r) and lm.same_grid(p, None)


def _stats_raster(seed=0):
    rng = np.random.default_rng(seed)
    ndvi = rng.uniform(-0.1, 0.9, (60, 70))
    lst = rng.normal(40, 4, (60, 70))
    lst[10:20, 5:15] = np.nan                       # a cloud hole
    ndvi[50:, 60:] = np.nan
    r = {"bands": {"ndvi": ndvi, "lst": lst}, "transform": from_origin(430003, 4580017, 10, 10),
         "crs": rasterio.crs.CRS.from_epsg(25831)}
    return rs.fill_gaps(r, max_distance_m=30)


def _same_stats(a, b, key):
    a, b = a.set_index(key).sort_index(), b.set_index(key).sort_index()
    assert list(a.index) == list(b.index)
    assert set(a.columns) == set(b.columns)
    for c in a.columns.drop("geometry"):
        np.testing.assert_allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-9, atol=1e-9,
                                   equal_nan=True, err_msg=c)


def test_grid_statistics_match_pixel_table():
    r = _stats_raster()
    _same_stats(rs.aggregate_to_grid(r, 100), rs._aggregate_to_grid_table(r, 100, "cell_id"), "cell_id")


def test_h3_statistics_match_per_pixel_lookup():
    h3 = pytest.importorskip("h3")
    import pyproj
    r = _stats_raster(1)
    new = rs.aggregate_to_h3(r, 10)
    px = rs._pixel_table(r)
    lon, lat = pyproj.Transformer.from_crs(r["crs"], "EPSG:4326", always_xy=True).transform(
        px["x"].to_numpy(), px["y"].to_numpy())
    px["__h3"] = [h3.latlng_to_cell(a, b, 10) for a, b in zip(lat, lon)]
    old = rs._summarise(px.drop(columns=["x", "y"]), "__h3").reset_index(names="h3_id")
    old["geometry"] = None
    _same_stats(new, old, "h3_id")
