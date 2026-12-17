"""Config-driven aggregation onto grid / H3 with the satellite raster, and the
GeoPackage + QGIS export (offline, synthetic frame and raster)."""
import os

import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
import rasterio
from rasterio.transform import from_origin

from hypercadaster_ES import aggregation as agg
from hypercadaster_ES import remote_sensing as rs

X0, Y0 = 430000.0, 4580200.0


@pytest.fixture
def frame(building_gdf):
    gdf = building_gdf.copy()
    gdf["building_use"] = ["1_residential"] * 6 + ["3_industrial"] * 4
    gdf["so__net_income_per_household_2021"] = 30000.0
    gdf["so__net_income_per_household_2023"] = np.where(np.arange(10) < 6, 40000.0, 20000.0)
    gdf["ctagg__people_per_dwelling"] = np.nan  # a source that failed
    gdf["postal_code"] = [["25001"]] * 10        # list-valued
    return gdf


@pytest.fixture
def raster(tmp_path):
    """LST 30 west / 40 east of x0+100, NDVI 0.8 / 0.1, with a cloud hole."""
    ndvi = np.full((20, 20), 0.1, dtype="float32")
    ndvi[:, :10] = 0.8
    lst = np.where(ndvi > 0.5, 30.0, 40.0).astype("float32")
    lst[12:14, 12:14] = np.nan
    path = tmp_path / "r.tif"
    with rasterio.open(path, "w", driver="GTiff", height=20, width=20, count=2, dtype="float32",
                       crs="EPSG:25831", transform=from_origin(X0, Y0, 10, 10), nodata=np.nan) as d:
        d.write(np.stack([ndvi, lst]))
        d.set_band_description(1, "ndvi")
        d.set_band_description(2, "lst")
    return str(path)


def test_packaged_config_loads():
    cfg = agg.load_config()
    assert {t["type"] for t in agg.parse_aggregations(cfg["aggregations"])} == {"buildings", "grid", "h3"}
    assert cfg["buildings"]["columns"] and cfg["satellite"]["statistics"]


def test_resolve_specs(frame):
    entries = [
        {"column": "n_dwellings", "agg": "sum", "name": "dwellings"},
        {"column": "so__net_income_per_household_{year}", "agg": "mean",
         "weight": "n_dwellings", "name": "income_{year}"},
        {"column": "so__net_income_per_household_{year}", "agg": "mean", "years": "all"},
        {"column": "building_use", "agg": "share", "values": "1_residential", "name": "res"},
        {"column": "not_there", "agg": "sum"},
        {"column": "postal_code", "agg": "nunique"},
        {"column": "building_area", "agg": "bogus"},
    ]
    specs, skipped = agg.resolve_building_specs(pd.DataFrame(frame), entries)
    names = [s["name"] for s in specs]
    assert names[:2] == ["dwellings", "income_2023"]           # latest year by default
    assert "so__net_income_per_household_2021_mean" in names  # years: all
    assert "res" in names
    reasons = dict(skipped)
    assert "not_there" in reasons and "postal_code" in reasons and "building_area" in reasons


def test_derived_columns(frame):
    df, skipped = agg.add_derived_columns(pd.DataFrame(frame), {
        "area_per_dwelling": "building_area / n_dwellings",
        "missing": "n_dwellings * nope"})
    assert np.allclose(df["area_per_dwelling"], frame["building_area"] / frame["n_dwellings"])
    assert "missing" in skipped


def test_aggregate_buildings_ops(frame):
    df = pd.DataFrame(frame)
    keys = np.array(["a"] * 6 + ["b"] * 4)
    specs, _ = agg.resolve_building_specs(df, [
        {"column": "n_dwellings", "agg": "sum", "name": "dw"},
        {"column": "year_of_construction", "agg": "mean", "weight": "building_area", "name": "y"},
        {"column": "building_use", "agg": "share", "values": "3_industrial", "name": "ind"},
    ])
    out = agg.aggregate_buildings(df, keys, specs)
    assert out.loc["a", "n_buildings"] == 6 and out.loc["b", "dw"] == 5 + 2 + 1 + 3
    w = df["building_area"][:6]
    assert out.loc["a", "y"] == pytest.approx((df["year_of_construction"][:6] * w).sum() / w.sum())
    assert out.loc["a", "ind"] == 0 and out.loc["b", "ind"] == 1


def test_grid_ids_absolute():
    ids = agg.grid_cell_ids([430050.0, 430150.0], [4580050.0, 4580050.0], 100)
    assert list(ids) == ["4300_45800", "4301_45800"]
    g = agg.grid_cell_geometries(ids, 100)
    assert g[0].bounds == (430000.0, 4580000.0, 430100.0, 4580100.0)


def test_fill_gaps_marks_interpolated(raster):
    filled = rs.fill_gaps(raster, max_distance_m=100)
    assert np.isfinite(filled["bands"]["lst"]).all()
    assert filled["interpolated"]["lst"].sum() == 4
    assert filled["bands"]["lst"][12, 12] == pytest.approx(40.0)  # surrounded by 40 °C
    assert not filled["interpolated"]["ndvi"].any()


def test_aggregate_and_export(frame, raster, tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    cfg = agg.load_config()
    out = agg.aggregate_and_export(frame, str(tmp_path / "out"), "t", config=cfg,
                                   rasters=[raster], verbose=False)
    assert out["qgis"] is None and os.path.exists(out["raster"])
    d = str(tmp_path / "out")
    names = set(agg.output_files(d, "t"))
    try:
        import h3  # noqa: F401
        expected = {"grid_100m", "h3_100m", "buildings"}
    except ImportError:                       # without the aggregation extra: no H3 layer
        expected = {"grid_100m", "buildings"}
        assert "h3_100m" not in names
    assert expected <= names
    b = agg.read_output(d, "t", "buildings")
    assert len(b) == len(frame) and b.geom_type.eq("Polygon").all()
    assert {"building_reference", "n_dwellings", "so__net_income_per_household_2023"} <= set(b.columns)
    assert "so__net_income_per_household_2021" in b.columns         # every year (years: all)
    grid = agg.read_output(d, "t", "grid_100m")
    # Every raster cell is kept (cells: all), the buildings fall in two of them.
    assert len(grid) == 4 and grid["n_buildings"].sum() == len(frame)
    assert (grid.loc[grid["n_buildings"] == 0, "dwellings"] == 0).all()
    assert grid["lst_mean"].notna().all() and "lst_interpolated_share" in grid
    assert grid["lst_interpolated_share"].max() == pytest.approx(4 / 100)
    # Income of the latest year, weighted by dwellings.
    a = grid.set_index("cell_id").loc["4300_45800"]
    assert a["net_income_per_household_2023"] == pytest.approx(40000.0)
    # Configured but unavailable: not stored, listed as skipped.
    assert "people_per_dwelling" not in grid.columns
    assert "residents_est" not in grid.columns
    assert "roof_area_m2" not in grid.columns
    prov = agg.output_columns(d, "t")
    assert prov["status"].str.startswith("skipped").any()
    assert set(prov.loc[prov["status"] == "aggregated", "output"]) >= {"dwellings", "built_area_m2"}


def test_with_buildings_only_and_no_raster(frame, tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    cfg = agg.load_config()
    cfg["cells"] = "with_buildings"
    out = agg.aggregate_and_export(frame, str(tmp_path / "o"), "t", config=cfg,
                                   rasters=[str(tmp_path / "missing.tif")], verbose=False)
    grid = out["layers"]["grid_100m"]
    assert len(grid) == 2 and "lst_mean" not in grid.columns and out["raster"] is None


@pytest.mark.skipif(agg.find_qgis_python() is None, reason="no PyQGIS interpreter")
def test_qgis_project_written_and_valid(frame, raster, tmp_path):
    out = agg.aggregate_and_export(frame, str(tmp_path / "q"), "t", rasters=[raster],
                                   verbose=False)
    assert out["qgis"] and os.path.exists(out["qgis"])
    import subprocess
    check = (
        "import sys; from qgis.core import QgsApplication, QgsProject\n"
        "a = QgsApplication([], False); a.initQgis()\n"
        f"p = QgsProject.instance(); p.read({out['qgis']!r})\n"
        "ls = list(p.mapLayers().values())\n"
        "print(len(ls), sum(l.isValid() for l in ls))\n")
    r = subprocess.run([agg.find_qgis_python(), "-c", check], capture_output=True, text=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    n, valid = map(int, r.stdout.split()[-2:])
    assert n == valid and n >= 5
    # Every graduated map has classes, the second GeoPackage table's too (a
    # filtered layer there used to lose them; two distinct values = one class).
    check = check.replace("print(len(ls), sum(l.isValid() for l in ls))\n", (
        "from qgis.core import QgsVectorLayer\n"
        "print(min(len(l.renderer().ranges()) for l in ls if isinstance(l, QgsVectorLayer)))\n"))
    r = subprocess.run([agg.find_qgis_python(), "-c", check], capture_output=True, text=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert int(r.stdout.split()[-1]) >= 1
    # Legends: at most 9 classes (fewer only when the values have fewer), and
    # the rasters drawn in discrete classes too.
    check = check.replace(
        "print(min(len(l.renderer().ranges()) for l in ls if isinstance(l, QgsVectorLayer)))\n", (
            "from qgis.core import QgsRasterLayer, QgsColorRampShader\n"
            "v = [len(l.renderer().ranges()) for l in ls if isinstance(l, QgsVectorLayer)]\n"
            "sh = [l.renderer().shader().rasterShaderFunction() for l in ls\n"
            "      if isinstance(l, QgsRasterLayer) and hasattr(l.renderer(), 'shader')]\n"
            "print(max(v), all(f.colorRampType() == QgsColorRampShader.Discrete for f in sh), len(sh))\n"))
    r = subprocess.run([agg.find_qgis_python(), "-c", check], capture_output=True, text=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    most, discrete, n_rasters = r.stdout.split()[-3:]
    assert int(most) <= 9 and discrete == "True" and int(n_rasters) >= 1


def test_class_breaks():
    v = np.r_[np.zeros(80), np.linspace(1, 50, 60), [np.nan] * 5]
    for method in ("quantile", "equal", "jenks", "pretty"):
        b = agg.class_breaks(v, method, 5)
        assert b == sorted(b) and len(set(b)) == len(b) and 2 <= len(b) <= 7
        assert b[0] <= 0 and b[-1] >= 50
    # NaN is not a 0: an all-NaN column has no breaks, a constant one a single class.
    assert agg.class_breaks([np.nan] * 3) == [] and agg.class_breaks([2, 2]) == [2.0, 2.0]
    # Quantiles of a mostly-zero share collapse: equal intervals instead.
    assert len(agg.class_breaks([0] * 100 + [0.5, 1.0], "quantile", 7)) == 8
    # Jenks separates well-split groups.
    j = agg.class_breaks([1, 1.1, 1.2, 10, 10.1, 10.2, 30, 30.5], "jenks", 3)
    assert j[1] in (1.2, 10.0) and j[2] in (10.2, 30.0)


def test_empty_cell_rules(frame, raster, tmp_path, monkeypatch):
    from shapely.geometry import box
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    frame["ctagg__people_per_dwelling"] = 2.0
    frame["so__pct_foreign_nationality_2025"] = 25.0
    west = frame.geometry.centroid.x < X0 + 100
    frame["we__heatwave_days_2025"] = np.where(west, 40.0, 50.0)
    area = box(X0, Y0 - 200, X0 + 100, Y0)                 # the west half
    inside_empty, outside_empty = "4300_45801", "4301_45801"
    # Clipped to the area (default): the empty cell beyond it is not kept, and
    # the satellite statistics come from the pixels inside only.
    clipped = agg.aggregate_and_export(frame, str(tmp_path / "c"), "t", rasters=[raster],
                                       area=area, verbose=False)["layers"]["grid_100m"]
    assert outside_empty not in set(clipped["cell_id"]) and inside_empty in set(clipped["cell_id"])
    with rasterio.open(str(tmp_path / "c" / "t_satellite.tif")) as r:
        assert np.isnan(r.read(1)[:, 10:]).all() and np.isfinite(r.read(1)[:, :10]).all()
    cfg = agg.load_config()
    cfg["satellite"]["clip_to_area"] = False
    out = agg.aggregate_and_export(frame, str(tmp_path / "e"), "t", config=cfg, rasters=[raster],
                                   area=area, verbose=False)
    g = out["layers"]["grid_100m"].set_index("cell_id")
    # Amounts: 0 inside the municipality, NULL beyond it.
    assert g.loc[inside_empty, "dwellings"] == 0 and np.isnan(g.loc[outside_empty, "dwellings"])
    assert g.loc[inside_empty, "residents_est_per_ha"] == 0
    # Means of nothing stay NULL.
    assert np.isnan(g.loc[inside_empty, "year_built_median"])
    # Foreign residents: residents x the tract's share (13 dwellings x 2 x 25 %).
    assert g.loc["4300_45800", "foreign_residents_est_2025"] == pytest.approx(6.5)
    # The climate everywhere (two known cells: the nearest one).
    assert g.loc[inside_empty, "heatwave_days_2025"] == 40
    assert g.loc[outside_empty, "heatwave_days_2025"] == 50
    prov = agg.output_columns(str(tmp_path / "e"), "t").set_index("output")
    assert "linear interpolation" in prov.loc["heatwave_days_2025", "aggregation"]


def test_interpolate_cells_is_linear_inside_and_nearest_beyond():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 100, 60), rng.uniform(0, 100, 60)
    plane = 2 * x - y + 5
    known = np.zeros(60, bool)
    known[:40] = True
    v = agg._interpolate_cells(x, y, np.where(known, plane, np.nan), known)
    from scipy.spatial import Delaunay
    hull = Delaunay(np.column_stack([x[known], y[known]])).find_simplex(np.column_stack([x, y])) >= 0
    assert np.allclose(v[hull], plane[hull])
    assert np.isfinite(v).all()
    assert np.allclose(v[known], plane[known])


def test_footprint_overlaps_split_buildings():
    from shapely.geometry import box
    # A: 60 % in cell 0_0 and 40 % in 1_0; B: inside 0_0; C: a 20x20 m square on
    # the corner of four cells.
    g = np.array([box(40, 10, 140, 20), box(10, 30, 30, 50), box(190, 90, 210, 110)], dtype=object)
    ov = agg.building_cell_overlaps(g, "grid", 100.0, "EPSG:25831")
    a = ov[ov.row == 0].set_index("cell")
    assert a.loc["0_0", "frac"] == pytest.approx(0.6) and a.loc["1_0", "frac"] == pytest.approx(0.4)
    assert sorted(ov.loc[ov.row == 2, "cell"]) == ["1_0", "1_1", "2_0", "2_1"]
    assert ov.groupby("row")["frac"].sum().tolist() == pytest.approx([1, 1, 1])
    frame = pd.DataFrame({"n_dwellings": [10.0, 4.0, 8.0], "year": [2000.0, 1900.0, 1950.0],
                          "use": ["1_residential", "3_industrial", "1_residential"]})
    specs, _ = agg.resolve_building_specs(frame, [
        {"column": "n_dwellings", "agg": "sum", "name": "dw"},
        {"column": "year", "agg": "mean", "name": "y"},
        {"column": "year", "agg": "mean", "weight": "n_dwellings", "name": "yw"},
        {"column": "year", "agg": "median", "name": "ymed"},
        {"column": "use", "agg": "share", "values": "1_residential", "name": "res"}])
    out = agg.aggregate_buildings(frame, ov, specs)
    assert out.loc["0_0", "dw"] == pytest.approx(6 + 4) and out.loc["1_0", "dw"] == pytest.approx(4 + 2)
    assert out["dw"].sum() == pytest.approx(22)                    # nothing lost or doubled
    assert out.loc["0_0", "n_buildings"] == 2
    # Means weighted by the footprint in the cell: A 600 m², B 400 m².
    assert out.loc["0_0", "y"] == pytest.approx((2000 * 600 + 1900 * 400) / 1000)
    assert out.loc["0_0", "yw"] == pytest.approx((2000 * 6 + 1900 * 4) / 10)
    assert out.loc["0_0", "ymed"] == 2000                          # 600 of 1000 m²
    assert out.loc["0_0", "res"] == pytest.approx(0.6)
    # H3: the same building split over hexagons, nothing lost.
    pytest.importorskip("h3")
    big = np.array([box(430000, 4580000, 430400, 4580300)], dtype=object)
    h = agg.building_cell_overlaps(big, "h3", 10, "EPSG:25831")
    assert len(h) > 3 and h["area"].sum() == pytest.approx(120000, rel=1e-6)



def test_invalid_footprints_are_repaired_before_the_overlap():
    import shapely
    from shapely.geometry import Polygon
    # A bow tie (self-intersecting ring) across two cells and a ring that folds
    # back on itself: GEOS refuses to intersect them as they come.
    bow = Polygon([(80, 10), (120, 50), (120, 10), (80, 50)])
    fold = Polygon([(10, 10), (60, 10), (60, 60), (30, 60), (30, 0), (10, 0)])
    g = np.array([bow, fold], dtype=object)
    assert not shapely.is_valid(g).any()
    ov = agg.building_cell_overlaps(g, "grid", 100.0, "EPSG:25831")
    assert ov.groupby("row")["frac"].sum().tolist() == pytest.approx([1, 1])
    assert set(ov.loc[ov.row == 0, "cell"]) == {"0_0", "1_0"}
    assert ov["area"].sum() == pytest.approx(shapely.area(shapely.make_valid(g)).sum())
    assert not shapely.is_valid(g).any()                           # the input is left alone

def test_jenks_keeps_its_classes_with_outliers():
    rng = np.random.default_rng(0)
    years = np.r_[1000, 1100, rng.normal(1965, 25, 5000).round()]
    assert len(agg.class_breaks(years, "jenks", 9)) == 10
    ndvi = np.r_[-0.6, rng.uniform(0, 0.9, 3000)]
    assert len(agg.class_breaks(ndvi, "jenks", 9)) == 10


def test_parse_aggregations():
    h3 = pytest.importorskip("h3")  # noqa: F841
    a = agg.parse_aggregations(["buildings", "grid_500m", "grid_1km", "h3_50m", "h3_r9",
                                {"type": "grid", "cell_size_m": 250}])
    assert [t["name"] for t in a] == ["buildings", "grid_500m", "grid_1km", "h3_50m", "h3_r9", "grid_250m"]
    assert a[1]["cell_size_m"] == 500 and a[2]["cell_size_m"] == 1000 and a[4]["resolution"] == 9
    assert [agg.h3_resolution_for(s) for s in (50, 100, 500, 1000)] == [11, 10, 9, 8]
    with pytest.raises(ValueError, match="unknown aggregation"):
        agg.parse_aggregations(["hexagons"])


def test_aggregations_as_input(frame, raster, tmp_path, monkeypatch):
    pytest.importorskip("h3")
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    out = agg.aggregate_and_export(frame, str(tmp_path / "out"), "t", rasters=[raster], verbose=False,
                                   aggregations=["grid_50m", "h3_50m"])
    names = set(out["files"])
    assert {"grid_50m", "h3_50m"} <= names and "buildings" not in names and "grid_100m" not in names
    grid = agg.read_output(str(tmp_path / "out"), "t", "grid_50m")
    assert grid["cell_area_ha"].round(3).eq(0.25).all()          # 50 m squares
    assert grid["n_buildings"].sum() >= len(frame)


def test_municipality_outline_survives_a_self_crossing_zone(tmp_path):
    import geopandas as gpd
    from shapely.geometry import Polygon, box
    from hypercadaster_ES import utils
    d = tmp_path / "parcels" / "unzip"
    d.mkdir(parents=True)
    bow = Polygon([(0, 0), (100, 100), (100, 0), (0, 100)])          # crosses itself
    z = gpd.GeoDataFrame({"label": ["a", "b"]}, geometry=[bow, box(100, 0, 200, 100)], crs="EPSG:25831")
    z.to_file(d / "A.ES.SDGC.CP.99999.cadastralzoning.gml", layer="CadastralZoning", driver="GML")
    a = utils.municipality_area(str(tmp_path), "99999", "EPSG:25831", closing_m=1.0)
    assert a.is_valid and a.area > 10000



def test_geopackages_split_by_layer_and_group(frame, raster, tmp_path, monkeypatch):
    import pyogrio
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    frame["we__heatwave_days_2024"] = 30.0
    frame["we__heatwave_days_2025"] = 40.0
    d = str(tmp_path / "out")
    out = agg.aggregate_and_export(frame, d, "t", rasters=[raster], verbose=False,
                                   aggregations=["buildings", "grid_100m"])
    assert out["gpkg"] is None and not os.path.exists(os.path.join(d, "t.gpkg"))
    grid = out["files"]["grid_100m"]
    assert {"Heat stress", "Building stock", "Surface temperature (satellite)"} <= set(grid)
    # A file per group, holding the ids and its maps' columns of every year.
    hs = pyogrio.read_info(grid["Heat stress"], layer="grid_100m")["fields"].tolist()
    assert os.path.basename(grid["Heat stress"]) == "t_grid_100m_heat_stress.gpkg"
    assert {"cell_id", "n_buildings", "heatwave_days_2024", "heatwave_days_2025"} <= set(hs)
    assert "dwellings" not in hs and "lst_mean" not in hs
    # Every column of the layer in exactly one group (or the ids).
    layer = out["layers"]["grid_100m"]
    cols = [c for f in grid.values()
            for c in pyogrio.read_info(f, layer="grid_100m")["fields"].tolist()
            if c not in ("cell_id", "n_buildings", "cell_area_ha")]
    assert sorted(cols) == sorted(c for c in layer.columns
                                  if c not in ("cell_id", "n_buildings", "cell_area_ha", "geometry"))
    # Joined back: the layer as computed.
    back = agg.read_output(d, "t", "grid_100m").set_index("cell_id").sort_index()
    ref = layer.set_index("cell_id").sort_index()
    assert list(back.index) == list(ref.index)
    for c in ref.columns.drop("geometry"):
        assert back[c].to_numpy() == pytest.approx(ref[c].to_numpy(), nan_ok=True), c
    assert back.geometry.equals(gpd.GeoSeries(ref.geometry))
    assert "building_reference" in agg.read_output(d, "t", "buildings", columns=["n_dwellings"])
    # The project's maps read the file of their group.
    specs = agg._map_specs(layer, "grid_100m", agg.load_config()["qgis"]["maps"], grid, {})
    hw = next(s for s in specs if s["name"].startswith("Heatwave days"))
    assert hw["source"] == grid["Heat stress"]
    # Exported again: the previous files are replaced, not left behind.
    cfg = agg.load_config()
    cfg["geopackage"]["split"] = False
    one = agg.aggregate_and_export(frame, d, "t", config=cfg, rasters=[raster], verbose=False,
                                   aggregations=["buildings", "grid_100m"])
    assert sorted(f for f in os.listdir(d) if f.endswith(".gpkg")) == ["t.gpkg"]
    assert {n for n, _ in pyogrio.list_layers(one["gpkg"])} >= {"grid_100m", "buildings",
                                                                  "aggregation_columns"}
    assert len(agg.read_output(d, "t", "grid_100m")) == len(layer)


def test_overview_cells_are_the_mean_of_the_cells_they_hold():
    from shapely.geometry import box
    # 20 x 10 cells of 100 m: two blocks of 1 km.
    ix, iy = np.meshgrid(np.arange(4300, 4320), np.arange(45800, 45810))
    ix, iy = ix.ravel(), iy.ravel()
    layer = gpd.GeoDataFrame({
        "cell_id": [f"{a}_{b}" for a, b in zip(ix, iy)],
        "n_buildings": np.where(ix == 4300, 2, 0),
        "dwellings": np.where(ix == 4300, 10.0, 0.0),              # 0 where no buildings
        "heatwave_days_2025": np.where(ix < 4310, 40.0, 50.0),
        "year_built_median": np.where(ix == 4300, 1970.0, np.nan),  # NULL where no buildings
        "use": "x"},
        geometry=[box(a * 100, b * 100, a * 100 + 100, b * 100 + 100) for a, b in zip(ix, iy)],
        crs="EPSG:25831")
    ov = agg.overview_layer(layer, "grid", 100.0, 1000, "EPSG:25831").set_index("cell_id")
    assert list(ov.index) == ["430_4580", "431_4580"] and ov.attrs["label"] == "1000 m"
    assert ov.loc["430_4580", "dwellings"] == pytest.approx(1.0)   # the mean cell: 10 of 100 with 10
    assert ov.loc["430_4580", "heatwave_days_2025"] == 40 and ov.loc["431_4580", "heatwave_days_2025"] == 50
    assert ov.loc["430_4580", "year_built_median"] == 1970          # NULLs left out
    assert np.isnan(ov.loc["431_4580", "year_built_median"])
    assert ov.loc["430_4580", "n_buildings"] > 0 and ov.loc["431_4580", "n_buildings"] == 0
    assert "use" not in ov.columns
    assert ov.geometry.area.round().eq(1e6).all()
    assert ov.loc["430_4580"].geometry.bounds == (430000.0, 4580000.0, 431000.0, 4581000.0)
    # Not finer than the overview: none.
    assert agg.overview_layer(layer, "grid", 1000.0, 1000, "EPSG:25831") is None


def test_maps_draw_the_overview_zoomed_out(frame, raster, tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    seen = {}
    monkeypatch.setattr(agg, "write_qgis_project",
                        lambda *a, **k: seen.update(k) or None)
    frame["we__heatwave_days_2025"] = np.where(frame.geometry.centroid.x < X0 + 100, 40.0, 50.0)
    out = agg.aggregate_and_export(frame, str(tmp_path / "o"), "t", rasters=[raster],
                                   verbose=False, aggregations=["grid_100m"])
    assert "grid_100m_overview" in out["files"] and "grid_100m" in out["overviews"]
    ov, scale = seen["overviews"]["grid_100m"]
    assert scale == 150000 and seen["cell_labels"]["grid_100m"] == "100 m"
    # Through the project writer: each map carries its overview's file of the same group.
    monkeypatch.undo()
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: "python")
    manifest = {}
    def fake_run(cmd, **kw):
        import json
        manifest.update(json.load(open(cmd[-1])))
        class R: returncode, stderr = 1, ""
        return R()
    monkeypatch.setattr(agg.subprocess, "run", fake_run)
    agg.aggregate_and_export(frame, str(tmp_path / "o"), "t", rasters=[raster], verbose=False,
                             aggregations=["grid_100m"])
    grid = next(g for g in manifest["groups"] if g["name"] == "grid_100m")
    hw = next(s for s in grid["layers"] if s["name"].startswith("Heatwave days"))
    assert hw["source"].endswith("t_grid_100m_heat_stress.gpkg")
    assert hw["overview"]["source"].endswith("t_grid_100m_overview_heat_stress.gpkg")
    assert hw["overview"]["layer"] == "grid_100m_overview" and hw["overview"]["label"] == "1000 m"
