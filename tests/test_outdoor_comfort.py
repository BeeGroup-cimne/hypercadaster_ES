"""Pedestrian heat stress (outdoor_comfort): the sky directions' weights, the
sun bins, the ray-march against the analytic sky view factor of a street
canyon, shade under a crown, and Tmrt / UTCI on reference cases (offline,
synthetic surfaces)."""
import numpy as np
import pandas as pd
import pytest

from hypercadaster_ES import outdoor_comfort as oc


def test_sky_direction_weights():
    az, alt, wh, wv = oc.sky_directions()
    assert len(az) == len(alt) == len(wh) == len(wv)
    assert wh.sum() == pytest.approx(1.0) and wv.sum() == pytest.approx(1.0)
    # The horizontal plane weighs the high sky most, a vertical side the low one.
    assert wh[alt > 60].sum() > wh[alt < 30].sum()
    assert wv[alt < 30].sum() > wv[alt > 60].sum()


def test_sun_bins():
    b, c = oc.sun_bins([90.0, 91.0, 180.0, 0.0], [10.0, 10.5, 60.0, -5.0], step_deg=3.0)
    assert b[0] == b[1] and b[2] != b[0] and b[3] == -1
    assert c.shape == (2, 2)
    assert np.all(c[:, 1] > 0)


def _canopy(dsm, crown=None):
    """A greenshadow-like canopy model: ``dsm`` opaque, ``crown`` an optional
    ``(mask, base, top)`` of high vegetation."""
    from types import SimpleNamespace
    ctop = np.zeros_like(dsm)
    cbase = np.zeros_like(dsm)
    cidx = np.full(dsm.shape, -1, np.int8)
    if crown is not None:
        m, base, top = crown
        ctop[m], cbase[m], cidx[m] = top, base, 2
    return SimpleNamespace(opaque=dsm.astype(np.float32), crown_top=ctop.astype(np.float32),
                           crown_base=cbase.astype(np.float32), class_index=cidx)


def test_canyon_sky_view_factor():
    pytest.importorskip("numba")
    # A long N-S street 20 m wide between 20 m high blocks (1 m pixels).
    H, W, h = 600, 400, 20.0
    dsm = np.zeros((H, W), np.float32)
    dsm[:, :190] = h
    dsm[:, 210:] = h
    az, alt, wh, wv = oc.sky_directions()
    mu = np.zeros((len(az), 3))
    lit, trans = oc.march_rays((np.array([300]), np.array([200])), np.array([oc.PEDESTRIAN_HEIGHT_M]),
                               _canopy(dsm), az, alt, mu)
    svf = float(trans[0] @ wh)
    # Infinite canyon, centre of the floor: cos(atan((H - z) / (W / 2))).
    expected = np.cos(np.arctan((h - oc.PEDESTRIAN_HEIGHT_M) / 10.0))
    assert svf == pytest.approx(expected, abs=0.05)
    # The sun straight down the street lights it; across it, low, it does not.
    lit, _ = oc.march_rays((np.array([300]), np.array([200])), np.array([oc.PEDESTRIAN_HEIGHT_M]),
                           _canopy(dsm), [180.0, 90.0], [30.0, 30.0], np.zeros((2, 3)))
    assert lit[0].tolist() == [1, 0]


def test_sky_view_at_pedestrian_height():
    """The sky view map (sky_view) agrees with the canyon's and sees the sky
    under a crown's base: more than under a column of the same tree."""
    pytest.importorskip("numba")
    H, W, h = 600, 400, 20.0
    dsm = np.zeros((H, W), np.float32)
    dsm[:, :190] = h
    dsm[:, 210:] = h
    pt = (np.array([300]), np.array([200]))
    z = np.array([oc.PEDESTRIAN_HEIGHT_M])
    svf, svf0 = oc.sky_view(pt, z, _canopy(dsm), np.zeros(3))
    assert svf[0] == pytest.approx(np.cos(np.arctan((h - oc.PEDESTRIAN_HEIGHT_M) / 10.0)), abs=0.03)
    assert svf[0] == pytest.approx(svf0[0])
    # A dense crown 11 m across, 4-10 m up, above the pedestrian; no buildings.
    flat = np.zeros((200, 200), np.float32)
    m = np.zeros_like(flat, bool)
    m[95:106, 95:106] = True
    pt, z = (np.array([100]), np.array([100])), np.array([oc.PEDESTRIAN_HEIGHT_M])
    dense = np.array([5.0, 5.0, 5.0])
    crown, crown0 = oc.sky_view(pt, z, _canopy(flat, (m, 4.0, 10.0)), dense)
    column, _ = oc.sky_view(pt, z, _canopy(flat, (m, 0.0, 10.0)), dense)
    assert crown0[0] == pytest.approx(1.0, abs=1e-6)              # no trees: the open sky
    assert column[0] < 0.01 < crown[0] < crown0[0]                # the sky below the crown counts


def test_gpu_rays_match_the_cpu(monkeypatch):
    """The CUDA kernels give the CPU's sky views and beams (where a GPU is)."""
    pytest.importorskip("numba")
    if oc._cuda_kernels() is None:
        pytest.skip("no usable GPU")
    rng = np.random.default_rng(3)
    dsm = (rng.random((300, 300)) > 0.8).astype(np.float32) * rng.uniform(5, 30, (300, 300)).astype(np.float32)
    m = np.zeros(dsm.shape, bool)
    m[100:140, 100:140] = True
    dsm[m] = 0.0
    canopy = _canopy(dsm, (m, 4.0, 12.0))
    pts = np.nonzero(dsm == 0)
    pts = (pts[0][::7], pts[1][::7])
    z = np.full(len(pts[0]), oc.PEDESTRIAN_HEIGHT_M)
    mu = np.array([0.3, 0.3, 0.4])
    az, alt, _, _ = oc.sky_directions()
    gpu = oc.sky_view(pts, z, canopy, mu, pixel_size=0.5), \
        oc.march_rays(pts, z, canopy, az, alt, np.tile(mu, (len(az), 1)), 0.5)
    monkeypatch.setattr(oc, "_CUDA_KERNELS", False)                 # the CPU
    cpu = oc.sky_view(pts, z, canopy, mu, pixel_size=0.5), \
        oc.march_rays(pts, z, canopy, az, alt, np.tile(mu, (len(az), 1)), 0.5)
    for g, c in zip(gpu[0], cpu[0]):
        assert np.abs(g - c).max() < 0.01 and abs(g.mean() - c.mean()) < 1e-3
    assert (gpu[1][0] != cpu[1][0]).mean() < 0.005                # a ray grazing an edge may differ
    assert abs(gpu[1][1].mean() - cpu[1][1].mean()) < 1e-3


def test_interrupted_tiles_left_out(tmp_path):
    for f in ("0_0.tif", "0_1000.tif", "0_2000.tif.tmp.tif"):
        (tmp_path / f).write_bytes(b"")
    assert [p.rsplit("/", 1)[1] for p in oc._tile_files(str(tmp_path), clean=True)] == ["0_0.tif", "0_1000.tif"]
    assert not (tmp_path / "0_2000.tif.tmp.tif").exists()


def test_crown_shade():
    pytest.importorskip("numba")
    dsm = np.zeros((200, 200), np.float32)
    m = np.zeros_like(dsm, bool)
    m[95:106, 95:106] = True                    # a crown 11 m across, 4-10 m up
    mu = np.tile(oc.extinction(7) if _has_greenshadow() else [0.0, 0.0, 0.4], (1, 1))
    lit, trans = oc.march_rays((np.array([100]), np.array([100])), np.array([1.1]),
                               _canopy(dsm, (m, 4.0, 10.0)), [180.0], [89.0], mu)
    assert lit[0, 0] == 1                       # not opaque
    assert 0.0 < trans[0, 0] < 0.2              # but shaded by the leaves


def _has_greenshadow():
    try:
        import greenshadow.shader  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _tmrt(beam, psi_h, psi_v, ta=30.0, el=70.0, I=850.0, D=110.0, G=910.0, tg=20.0, tw=15.0,
          walls=1.0):
    l_sky = oc.sky_longwave(np.array([ta]), np.array([50.0]), np.array([0.05]))
    return float(oc.mean_radiant_temperature(
        ta=ta, I=I, D=D, G=G, sun_el=el, beam=np.array([beam]), psi_h=psi_h, psi_v=psi_v,
        l_sky=l_sky, tg=tg, tw=tw, sunlit_walls=walls, albedo_g=0.15, emis_g=0.95)[0])


def test_tmrt_reference_cases():
    open_ = (1.0, 0.0, 0.0)
    sun = _tmrt(1.0, open_, open_)
    tree = _tmrt(0.08, (0.2, 0.8, 0.0), (0.3, 0.7, 0.0))
    assert 50 < sun < 70                        # open summer noon
    assert 28 < tree < 38                       # under a dense crown
    assert sun - tree > 15
    night = _tmrt(0.0, open_, open_, el=-10, I=0, D=0, G=0, tg=0, tw=0)
    assert night < 30                           # the open sky cools at night


def test_utci_monotone_in_tmrt():
    pytest.importorskip("pythermalcomfort")
    u = oc.utci(np.array([30.0, 30.0, 30.0]), np.array([30.0, 45.0, 65.0]),
                np.array([1.0, 1.0, 1.0]), np.array([50.0, 50.0, 50.0]))
    assert np.all(np.diff(u) > 0)
    assert 30 < u[0] < 34 and u[2] > 37


@pytest.mark.parametrize("device", ["auto", "cpu"])
def test_utci_is_pythermalcomforts(device, monkeypatch):
    """The fast UTCI (one vapour pressure per hour, the polynomial on the GPU
    when there is one) gives pythermalcomfort's values."""
    pytest.importorskip("pythermalcomfort")
    from pythermalcomfort.models import utci as ref
    if device == "cpu":
        monkeypatch.setattr(oc, "_CUDA_KERNELS", False)
    monkeypatch.setattr(oc, "_UTCI_POLY", None)
    rng = np.random.default_rng(4)
    n = 5000
    tmrt, wind = rng.uniform(5, 90, n), rng.uniform(0, 20, n)
    for ta, rh in ((31.5, 40.0), (18.0, 85.0)):
        got = oc.utci(ta, tmrt, wind, rh)
        exp = ref(tdb=ta, tr=ta + np.clip(tmrt - ta, -30, 70), v=np.clip(wind, 0.5, 17), rh=rh,
                  limit_inputs=False, round_output=False).utci
        assert np.abs(got - exp).max() < 1e-4


def test_tmrt_of_one_point_is_the_arrays():
    """The GPU's per-point Tmrt (_tmrt_point) is mean_radiant_temperature."""
    rng = np.random.default_rng(5)
    n = 200
    psi_h = rng.dirichlet((1, 1, 1), n).T
    psi_v = rng.dirichlet((1, 1, 1), n).T
    kw = dict(ta=31.0, I=820.0, D=120.0, G=900.0, sun_el=55.0, l_sky=390.0, tw=9.0, sunlit_walls=0.4)
    beam, tg = rng.random(n), rng.uniform(0, 15, n)
    alb, em = rng.choice([0.15, 0.16], n), rng.choice([0.95, 0.94], n)
    ref = oc.mean_radiant_temperature(beam=beam, psi_h=psi_h, psi_v=psi_v, tg=tg, albedo_g=alb,
                                      emis_g=em, **kw)
    one = [oc._tmrt_point(kw["ta"], kw["I"], kw["D"], kw["G"], kw["sun_el"], beam[i], *psi_h[:, i],
                          *psi_v[:, i], kw["l_sky"], tg[i], kw["tw"], kw["sunlit_walls"], alb[i], em[i])
           for i in range(n)]
    assert np.allclose(one, ref, atol=1e-9)


def _hourly_scene(rng, n=3000, bins=6, hours=24 * 5):
    sun_bin = np.where(np.arange(hours) % 24 < 6, -1, rng.integers(0, bins, hours))
    el = np.where(sun_bin >= 0, rng.uniform(5, 70, hours), -10.0)
    hod = np.arange(hours) % 24
    w = dict(ta=rng.uniform(22, 36, hours), rh=rng.uniform(30, 80, hours), u10=rng.uniform(0, 6, hours),
             ghi=rng.uniform(0, 900, hours) * (sun_bin >= 0), dni=rng.uniform(0, 850, hours) * (sun_bin >= 0),
             dhi=rng.uniform(0, 150, hours) * (sun_bin >= 0), el=el, bin=sun_bin,
             day=np.arange(hours) // 24, hour_mid=hod, l_sky=rng.uniform(340, 420, hours),
             tg_paved=rng.uniform(0, 15, hours), tg_grass=rng.uniform(0, 10, hours),
             tw=rng.uniform(0, 12, hours))
    ph, pv = rng.dirichlet((2, 1, 1), n).T, rng.dirichlet((2, 1, 1), n).T
    grass = rng.random(n) < 0.2
    scene = dict(beam=rng.random((bins, n)).astype(np.float32),
                 beam0=(rng.random((bins, n)) > 0.3).astype(np.float32),
                 psi_h=tuple(ph), psi_v=tuple(pv), psi_h0=(ph[0] + ph[1], np.zeros(n), ph[2]),
                 psi_v0=(pv[0] + pv[1], np.zeros(n), pv[2]), grass=grass,
                 albedo_g=np.where(grass, 0.16, 0.15), emis_g=np.where(grass, 0.94, 0.95),
                 wind_f=0.4 + 0.6 * ph[0])
    return scene, w


def test_gpu_hourly_loop_is_the_cpus():
    """The hours on the GPU (one thread per point) give the CPU's indicators."""
    pytest.importorskip("pythermalcomfort")
    if oc._hourly_kernel() is None:
        pytest.skip("no usable GPU")
    scene, w = _hourly_scene(np.random.default_rng(6))
    gpu, cpu = oc._hourly_gpu(scene, w), oc._hourly_cpu(scene, w)
    for b in oc.BANDS:
        g, c = np.asarray(gpu[b], float), np.asarray(cpu[b], float)
        if b.endswith("_hours"):                     # a UTCI on a class limit may count apart
            assert np.mean(g != c) < 0.002 and np.abs(g - c).max() <= 1, b
        elif b == "utci_very_strong_days":
            assert np.mean(g != c) < 0.002, b
        else:
            assert np.abs(g - c).max() < 1e-3, b


def test_surface_heating():
    t = pd.date_range("2025-07-01 00:00", periods=24, freq="h", tz="Europe/Madrid")
    el = np.clip(70 * np.sin((np.arange(24) - 7) / 14 * np.pi), -20, None)
    tg = oc.surface_heating(t, el, np.ones(24), **{k: oc.GROUND["paved"][k] for k in ("tgk", "tstart", "tmax")})
    assert tg[:6].max() == 0 and tg[22:].max() == 0
    assert 13 <= int(np.argmax(tg)) <= 16
    assert 15 < tg.max() < 30


def _street_tif(path, values, x0=430000.0, y1=4580200.0, px=2.0, crs="EPSG:25831"):
    import rasterio
    a = np.asarray(values, "float32")
    with rasterio.open(path, "w", driver="GTiff", width=a.shape[2], height=a.shape[1],
                       count=a.shape[0], dtype="float32", crs=crs, nodata=np.nan,
                       transform=rasterio.Affine(px, 0, x0, 0, -px, y1)) as dst:
        dst.write(a)
        for i, b in enumerate(oc.BANDS[:a.shape[0]], start=1):
            dst.set_band_description(i, b)
    return str(path)


def _results(wd, code="08900", year=2025, h=100, w=100):
    """A fake :func:`outdoor_comfort_for_area` output: a 2 m mosaic of 200 m,
    the west half street (band k = k + its row's tenth), the east half
    buildings (NaN)."""
    from osgeo import gdal
    gdal.UseExceptions()
    a = np.full((len(oc.BANDS), h, w), np.nan, "float32")
    for k in range(len(oc.BANDS)):
        a[k, :, : w // 2] = k + (np.arange(h) // 10)[:, None]
    paths = oc.result_paths(wd, code, year)
    import os
    os.makedirs(os.path.dirname(paths["vrt"]), exist_ok=True)
    tif = _street_tif(os.path.join(os.path.dirname(paths["vrt"]), "tile.tif"), a)
    vrt = gdal.BuildVRT(paths["vrt"], [tif])
    for i, b in enumerate(oc.BANDS, start=1):
        vrt.GetRasterBand(i).SetDescription(b)
    vrt = None
    return paths


def test_cell_raster_averages_the_street_pixels(tmp_path):
    pytest.importorskip("osgeo")
    import rasterio
    paths = _results(str(tmp_path))
    year, found = oc.available_results(str(tmp_path), ["08900", "08019"])
    assert year == 2025 and list(found) == ["08900"]          # the 10 m means made on the way
    with rasterio.open(found["08900"]["cells"]) as src:
        assert src.res == (10.0, 10.0) and src.tags()["gap_fill"] == "false"
        assert src.descriptions[0] == "oc_" + oc.BANDS[0]
        b = src.read(oc.BANDS.index("utci_midday") + 1)
    k = oc.BANDS.index("utci_midday")
    # West half: the 5 x 5 street pixels of each 10 m pixel (one row tenth);
    # east half: buildings only.
    assert np.allclose(b[:, :10], k + np.arange(20)[:, None] // 2)
    assert np.isnan(b[:, 10:]).all()
    assert oc.available_results(str(tmp_path), ["08900"], year=2024) == (None, {})
    assert paths["cells"] == found["08900"]["cells"]


def test_buildings_and_cells_get_the_pedestrian_heat_stress(tmp_path, building_gdf):
    pytest.importorskip("osgeo")
    from hypercadaster_ES import aggregation as agg
    _results(str(tmp_path))
    gdf = building_gdf.copy()
    gdf["cadaster_code"] = ["25120"] + ["08900"] * 9   # the first, in the street, another municipality's
    out = oc.join_available(gdf, str(tmp_path), verbose=False)
    col = "oc__utci_midday_2025"
    assert col in out.columns and col not in gdf.columns          # the input is not changed
    assert np.isnan(out[col].iloc[0])                             # its own buildings only
    assert out[col].iloc[1:7].notna().all()                       # street within 20 m
    assert out[col].iloc[7:].isna().all()                         # among the buildings: none of their own
    # The cells: from the 10 m means, NULL where there is no street.
    gdf, street = agg._outdoor_comfort(gdf, str(tmp_path), ["08900"])
    res = agg.aggregate_and_export(gdf, str(tmp_path / "agg"), "t", street_rasters=street,
                                   aggregations=["grid_100m"], config={
                                       **agg.load_config(), "qgis": {"enabled": False}},
                                   verbose=False)
    g = res["layers"]["grid_100m"].set_index("cell_id")
    assert {"oc_utci_midday_mean", "oc_utci_midday_p90"} <= set(g.columns)
    assert "oc_n_pixels" not in g.columns
    # The west 100 m (x 430000-430100) is street, the east one buildings: its
    # cell with buildings has no street space, the one without either is left out.
    assert g.loc["4300_45801", "oc_utci_midday_mean"] > 0 and g.loc["4300_45800", "n_buildings"] > 0
    assert np.isnan(g.loc["4301_45800", "oc_utci_midday_mean"])
    assert "4301_45801" not in g.index


def test_greenshadow_terrain_runs_in_greenshadow_wd(tmp_path, monkeypatch):
    """The terrain is greenshadow's run in its own working directory, under its
    Python: here a fake driver that echoes the request."""
    import json
    import sys
    fake = tmp_path / "driver.py"
    fake.write_text(
        "import json, sys\n"
        "req = json.load(open(sys.argv[1]))\n"
        "print('greenshadow says hi')\n"
        "json.dump({'dsm': 'x', 'out_dir': req['wd'] + '/results/Spain/Barcelona',\n"
        "           'aoi_wkt': 'POINT (2 41)', 'lidar_date': '2022-06-01', 'resolution': 0.5,\n"
        "           'request': req}, open(sys.argv[2], 'w'))\n")
    monkeypatch.setattr(oc, "_DRIVER", str(fake))
    monkeypatch.setenv(oc.GREENSHADOW_WD_ENV, str(tmp_path / "gs"))
    monkeypatch.setenv(oc.GREENSHADOW_PYTHON_ENV, sys.executable)
    t = oc.greenshadow_terrain(str(tmp_path / "hc"), "08900", 2025, verbose=False)
    assert t["request"] == {"cadaster_code": "08900", "wd": str(tmp_path / "gs"), "name": None,
                            "year": 2025, "workers": None}
    assert t["out_dir"].endswith("results/Spain/Barcelona") and t["resolution"] == 0.5
    base = tmp_path / "hc" / "outdoor_comfort" / "08900"
    assert json.loads((base / "greenshadow.json").read_text())["dsm"] == "x"
    assert "greenshadow says hi" in (base / "greenshadow.log").read_text()
    assert not (base / "greenshadow_request.json").exists()
    assert oc.greenshadow_wd_("/w", "/given") == "/given"
    fake.write_text("import sys; print('boom'); sys.exit(3)\n")
    with pytest.raises(RuntimeError, match="exit 3"):
        oc.greenshadow_terrain(str(tmp_path / "hc"), "08900", 2025, verbose=False)


def test_package_keeps_everything_in_the_aggregation_folder(tmp_path, building_gdf):
    """export_merged's package: the 2 m indicators, the 10 m means, the sky
    view factor at 1.5 m, greenshadow's terrain (hard links with overviews,
    not its surface sky view factor), the weather and the settings; and the
    project's raster groups."""
    pytest.importorskip("osgeo")
    import json
    import os
    import subprocess
    from hypercadaster_ES import aggregation as agg
    paths = _results(str(tmp_path))
    gs = tmp_path / "gs" / "results" / "Spain" / "Barcelona"
    gs.mkdir(parents=True)
    terrain = {"out_dir": str(gs), "resolution": 2.0, "lidar_date": "2022-06-01"}
    for key in ("dem", "dsm", "svf"):
        terrain[key] = _street_tif(gs / f"{key}.tif", np.random.default_rng(1).random((1, 100, 100)) * 50)
    with open(paths["terrain"], "w") as f:
        json.dump(terrain, f)
    with open(paths["settings"], "w") as f:
        json.dump({"height_m": 1.5}, f)
    from osgeo import gdal
    sv = _street_tif(tmp_path / "sv.tif", np.random.default_rng(2).random((2, 100, 100)))
    gdal.BuildVRT(paths["sky_view"], [sv]).FlushCache()
    with open(paths["sky_view_settings"], "w") as f:
        json.dump({"height_m": 1.5, "resolution": 2.0}, f)
    pd.DataFrame({"t": [1]}).to_parquet(paths["weather"])
    import geopandas as gpd
    import shapely
    gpd.GeoDataFrame({"tile": ["a", "b"], "defective": [True, False], "reason": ["roofs", ""]},
                     geometry=[shapely.box(0, 0, 100, 100), shapely.box(100, 0, 200, 100)],
                     crs=25831).to_file(paths["lidar_check"])
    out = tmp_path / "agg"
    groups = agg.outdoor_comfort_package(str(tmp_path), ["08900"], str(out))
    d = out / "outdoor_comfort" / "08900"
    for f in ("pedestrian_heat_stress_2025.tif", "pedestrian_heat_stress_2025_10m.tif",
              "sky_view_factor_1.5m_2025.tif", "sky_view_settings_2025.json",
              "weather_2025.parquet", "settings_2025.json", "greenshadow_terrain.json",
              "dem.tif", "dsm.tif", "dem.tif.ovr", "lidar_check.gpkg"):
        assert (d / f).exists(), f
    assert not (d / "svf.tif").exists()                               # the surface's: not the pedestrian's
    assert os.path.samefile(d / "dsm.tif", gs / "dsm.tif")            # a link, not a copy
    ped, svf, ter = groups
    assert ped["name"].startswith("Pedestrian heat stress, 2 m (08900")
    assert len(ped["layers"]) == 11 and all(lyr["legend"].startswith("oc_") for lyr in ped["layers"])
    assert svf["name"] == "Sky view factor at 1.5 m (08900, 2 m)"
    assert [lyr["band"] for lyr in svf["layers"]] == [1, 2]
    assert {lyr["legend"] for lyr in svf["layers"]} == {"oc_sky_view_factor_mean"}
    assert [os.path.basename(lyr["path"]) for lyr in ter["layers"]] == ["lidar_check.gpkg", "dem.tif",
                                                                      "dem.tif", "dsm.tif", "dsm.tif"]
    assert [lyr["style"] for lyr in ter["layers"]] == ["outline"] + ["relief", "elevation"] * 2
    assert ter["layers"][0]["vector"] and ter["layers"][0]["subset"] == '"defective" = 1'
    assert ter["exclusive"] is False                                  # the relief over its elevation
    assert ter["name"] == "LiDAR terrain (08900, greenshadow, 2 m)"
    # In the project, after the cells' maps, with the cells' classes.
    if agg.find_qgis_python() is None:
        return
    gdf = building_gdf.copy()
    gdf["cadaster_code"] = "08900"
    gdf, street = agg._outdoor_comfort(gdf, str(tmp_path), ["08900"])
    res = agg.aggregate_and_export(gdf, str(out), "t", street_rasters=street, raster_groups=groups,
                                   aggregations=["grid_100m"], verbose=False)
    check = f"""
from qgis.core import QgsApplication, QgsProject
a = QgsApplication([], False); a.initQgis()
p = QgsProject.instance(); p.read({res['qgis']!r})
for g in p.layerTreeRoot().children():
    print('GROUP', g.name(), len(g.findLayers()), all(n.layer().isValid() for n in g.findLayers()))
"""
    r = subprocess.run([agg.find_qgis_python(), "-c", check], capture_output=True, text=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    found = {ln.split(" ", 1)[1].rsplit(" ", 2)[0]: ln.rsplit(" ", 2)[1:]
             for ln in r.stdout.splitlines() if ln.startswith("GROUP")}
    assert found[ped["name"]] == ["11", "True"]
    assert found[svf["name"]] == ["2", "True"]
    assert found[ter["name"]] == ["5", "True"]


def test_lidar_date_from_greenshadow():
    """greenshadow gives the flight as a timestamp with nanoseconds."""
    import datetime as dt
    from hypercadaster_ES._greenshadow_terrain import _iso_date
    assert _iso_date(pd.Timestamp("2022-04-09T16:52:42.932844544")) == "2022-04-09"
    assert _iso_date(dt.date(2022, 4, 9)) == "2022-04-09"
    assert _iso_date("2022-04-09T16:52:42.932844544") == "2022-04-09"
    assert _iso_date(None) is None


def test_terrain_made_again_is_linked_again(tmp_path):
    """A greenshadow raster made again (a new file): the package's link and
    its overviews go; the same file is left as it is."""
    import os
    from hypercadaster_ES.aggregation import _link_or_copy
    src, dst = tmp_path / "dsm_src.tif", tmp_path / "dsm.tif"
    src.write_bytes(b"old")
    _link_or_copy(str(src), str(dst))
    (tmp_path / "dsm.tif.ovr").write_bytes(b"ovr")
    _link_or_copy(str(src), str(dst))
    assert (tmp_path / "dsm.tif.ovr").exists() and os.path.samefile(src, dst)
    src.unlink()
    src.write_bytes(b"new!")
    _link_or_copy(str(src), str(dst))
    assert dst.read_bytes() == b"new!" and not (tmp_path / "dsm.tif.ovr").exists()
