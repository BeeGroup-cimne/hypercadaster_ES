"""LiDAR tiles whose buildings are labelled vegetation (offline, a synthetic
terrain): found by their footprints and by their edges, not a forest."""
import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
import shapely  # noqa: E402

from hypercadaster_ES import lidar_check as lc  # noqa: E402

X0, Y0, T, PX = 400080.0, 4600080.0, 240, 1.0      # 3 x 3 tiles of 240 m (on their grid), 1 m pixels


def _city(tmp_path, bad=(1, 1), forest=(0, 0)):
    """A city of blocks (30 m, 10 m streets, 10-25 m high, class 6) on a
    gentle slope; tile ``bad`` (column, row from the south) has them as
    "high vegetation" and missing from the DSM with no vegetation; tile
    ``forest`` is 5-7 m crowns, no blocks. Returns the folder, with
    greenshadow's ``tiles.geojson``, and the blocks' footprints."""
    n = 3 * T
    rng = np.random.default_rng(0)
    x = X0 + (np.arange(n) + 0.5) * PX
    dem = np.broadcast_to(100 + 0.01 * (x - X0), (n, n)).astype("float32").copy()
    dsm, cls = dem.copy(), np.full((n, n), 2, "uint8")
    nv = dem.copy()
    rows, cols = np.indices((n, n))
    col_t, row_t = cols // T, 2 - rows // T                   # tile column, row from the south
    in_bad = (col_t == bad[0]) & (row_t == bad[1])
    in_forest = (col_t == forest[0]) & (row_t == forest[1])
    footprints = []
    for r0 in range(-20, n, 40):             # the tiles' edges cut the blocks
        for c0 in range(-20, n, 40):
            block = (slice(max(r0 + 5, 0), r0 + 35), slice(max(c0 + 5, 0), c0 + 35))
            if in_forest[block].any():
                continue
            h = rng.uniform(10, 25)
            dsm[block] = dem[block] + h
            cls[block] = np.where(in_bad[block], 5, 6)
            nv[block] = np.where(in_bad[block], dem[block], dsm[block])
            footprints.append(shapely.box(X0 + max(c0 + 5, 0), Y0 + n - min(r0 + 35, n),
                                          X0 + min(c0 + 35, n), Y0 + n - max(r0 + 5, 0)))
    for _ in range(900):                                      # the forest's crowns
        cy, cx = rng.integers(0, T, 2)
        cx += forest[0] * T
        cy += (2 - forest[1]) * T
        crown = (rows - cy) ** 2 + (cols - cx) ** 2 < 16
        dsm[crown & in_forest] = dem[crown & in_forest] + rng.uniform(5, 7)
        cls[crown & in_forest] = 5
    tr = rasterio.Affine(PX, 0, X0, 0, -PX, Y0 + n)
    for name, a in (("dsm", dsm), ("dem", dem), ("dsm_no_vegetation", nv), ("dsm_class", cls)):
        with rasterio.open(tmp_path / f"{name}.tif", "w", driver="GTiff", width=n, height=n, count=1,
                           dtype=a.dtype, crs="EPSG:25831", transform=tr,
                           nodata=255 if a.dtype == np.uint8 else -9999.0) as dst:
            dst.write(a, 1)
    tiles = gpd.GeoDataFrame({"ID1K": [f"t{c}{r}" for c in range(3) for r in range(3)]},
                             geometry=[shapely.box(X0 + c * T, Y0 + r * T, X0 + (c + 1) * T, Y0 + (r + 1) * T)
                                       for c in range(3) for r in range(3)], crs=25831)
    tiles.to_file(tmp_path / "tiles.geojson")
    return str(tmp_path), gpd.GeoSeries(footprints, crs=25831)


def test_tile_with_its_buildings_labelled_vegetation(tmp_path):
    d, fp = _city(tmp_path)
    for footprints in (fp, None):
        r = lc.check_terrain(d, footprints=footprints, workers=1).set_index("tile")
        assert list(r.index[r["defective"]]) == ["t11"], footprints is None
        assert r.loc["t11", "edges_broken"] == r.loc["t11", "edges_judged"] == 4
        assert r.loc["t00", "edges_broken"] == 0                # crowns lower than the roofs beside them
    assert r.loc["t11", "reason"].startswith("4 of its 4 edges")
    r = lc.check_terrain(d, footprints=fp.to_crs(4326), workers=1).set_index("tile")
    assert r.loc["t11", "footprint_built"] == 0 and r.loc["t10", "footprint_built"] > 0.95
    assert np.isnan(r.loc["t00", "footprint_m2"]) or r.loc["t00", "footprint_m2"] == 0
    assert "of building footprints" in r.loc["t11", "reason"]


def test_a_correct_city_has_none(tmp_path):
    d, fp = _city(tmp_path, bad=(9, 9))
    r = lc.check_terrain(d, footprints=fp, workers=2)
    assert not r["defective"].any()
    assert (r["footprint_built"].dropna() > 0.95).all()


def test_lidar_tiles_default_to_a_grid(tmp_path):
    d, _ = _city(tmp_path)
    (tmp_path / "tiles.geojson").unlink()
    g = lc.lidar_tiles(d, tile_size_m=240)
    assert len(g) == 9 and g.crs.to_epsg() == 25831
    assert sorted(g["tile"])[0] == f"{int(X0)}_{int(Y0)}"


def test_defective_tiles_left_out_and_only_their_tiles_redone(tmp_path, monkeypatch):
    """outdoor_comfort: the check kept (and reused) next to the results; a
    change of the defective tiles alone redoes the tiles touching them."""
    from hypercadaster_ES import outdoor_comfort as oc
    (tmp_path / "terrain").mkdir()
    d, _ = _city(tmp_path / "terrain")          # no Catastro footprints: by the edges
    terrain = {k: f"{d}/{k}.tif" for k in ("dsm", "dem", "dsm_class", "dsm_no_vegetation")}
    paths = oc.result_paths(str(tmp_path), "08900", 2025)
    import os
    os.makedirs(os.path.dirname(paths["vrt"]), exist_ok=True)
    gml = tmp_path / "cadaster" / "buildings" / "unzip"
    gml.mkdir(parents=True)
    calls = []
    real = lc.check_terrain
    monkeypatch.setattr(lc, "check_terrain", lambda *a, **k: calls.append(1) or real(*a, **{**k, "workers": 1}))
    monkeypatch.setattr(oc.utils, "cadaster_dir_", lambda wd: str(tmp_path / "cadaster"))
    checked = oc._lidar_defects(str(tmp_path), "08900", terrain, paths, verbose=False)
    assert list(checked.loc[checked["defective"], "tile"]) == ["t11"] and len(calls) == 1
    again = oc._lidar_defects(str(tmp_path), "08900", terrain, paths, verbose=False)
    assert len(calls) == 1 and list(again.loc[again["defective"], "tile"]) == ["t11"]
    # Only the defective tiles changed: the 100 m tiles touching t11 are stale.
    tile_dir = tmp_path / "tiles"
    tile_dir.mkdir()
    for x in range(0, 3 * T, 100):
        (tile_dir / f"{int(X0) + x}_{int(Y0) + 300}.tif").write_bytes(b"")
    before = {"height_m": 1.5}
    stale = oc._stale_tiles(before, {"height_m": 1.5, "lidar_defects": ["t11"]}, str(tile_dir), checked, 100.0)
    assert sorted(os.path.basename(p) for p in stale) == [f"{int(X0) + x}_{int(Y0) + 300}.tif"
                                                         for x in (200, 300, 400)]
    assert len(oc._stale_tiles(before, {"height_m": 2.0, "lidar_defects": ["t11"]}, str(tile_dir),
                               checked, 100.0)) == len(list(tile_dir.iterdir()))
    assert oc._stale_tiles({"lidar_defects": ["t11"]}, {"lidar_defects": ["t11"]}, str(tile_dir),
                           checked, 100.0) == []
    with open(os.path.splitext(paths["lidar_check"])[0] + ".json") as f:
        assert json.load(f)["version"] == lc.CHECK_VERSION


def test_terrain_made_again_computes_the_tiles_again(tmp_path):
    """greenshadow's terrain made again (a tile repaired): the stamp in the
    settings changes, so every tile is stale, not only the defective ones'."""
    import os
    from hypercadaster_ES import outdoor_comfort as oc
    d, _ = _city(tmp_path)
    terrain = {k: f"{d}/{k}.tif" for k in oc.TERRAIN_KEYS}
    before = {"height_m": 1.5, "terrain_files": oc._terrain_stamp(terrain), "lidar_defects": ["t11"]}
    os.utime(terrain["dsm"], (1, 1))
    after = {"height_m": 1.5, "terrain_files": oc._terrain_stamp(terrain), "lidar_defects": []}
    tile_dir = tmp_path / "tiles"
    tile_dir.mkdir()
    for x in (0, 1000):
        (tile_dir / f"{x}_0.tif").write_bytes(b"")
    assert before["terrain_files"]["dsm_no_vegetation_class"] is None
    assert len(oc._stale_tiles(before, after, str(tile_dir), None, 1000.0)) == 2
