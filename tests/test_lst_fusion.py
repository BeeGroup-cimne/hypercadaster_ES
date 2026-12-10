"""MODIS day/night fusion (offline, synthetic fields with a known truth)."""
import datetime as dt

import numpy as np
import polars as pl
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from hypercadaster_ES import lst_fusion as lf
from hypercadaster_ES import lst_model as lm

CRS = "EPSG:25831"
FINE = from_origin(300000, 4600000, 10, 10)      # 10 m
COARSE = from_origin(300000, 4600000, 100, 100)  # 100 m "MODIS" cells (scale-free test)
NY, NX = 300, 400                                # 3 x 4 km -> 30 x 40 coarse cells


def _smooth(rng, sigma=8):
    from scipy import ndimage
    a = ndimage.gaussian_filter(rng.normal(size=(NY, NX)), sigma)
    return (a - a.min()) / (a.max() - a.min())


def _fields(seed=0):
    rng = np.random.default_rng(seed)
    built = _smooth(rng) ** 3                    # a few dense cores
    ndvi = 0.8 * _smooth(rng)
    xs = np.linspace(0, 1, NX)[None, :].repeat(NY, 0)
    truth = 20 + 8 * built - 3 * ndvi + 1.5 * xs   # + a smooth regional trend
    return truth, {"built_fraction": built, "ndvi": ndvi, "noise": _smooth(rng, 3)}


def _coarse(sharpener, fine):
    m, _ = sharpener._cell_means(fine)
    return m.reshape(sharpener.coarse_shape)


def test_sharpening_recovers_fine_field():
    truth, preds = _fields()
    s = lf.Sharpener(preds, FINE, CRS, COARSE, (30, 40))
    coarse = _coarse(s, truth)
    fine, info = s.apply(coarse)
    flat = s._bilinear(coarse)
    rmse = lambda a: np.sqrt(np.nanmean((a - truth) ** 2))  # noqa: E731
    assert set(info["predictors"]) == {"built_fraction", "ndvi"}
    # The regional trend leaks into the slopes where it correlates with them;
    # the residuals put it back, so the field is right even so.
    assert info["coefficients"]["built_fraction"] == pytest.approx(8, abs=1.5)
    assert info["coefficients"]["ndvi"] == pytest.approx(-3, abs=1.5)
    assert info["r2_loo"] > 0.7                 # the trend is not in the predictors
    assert rmse(fine) < 0.3 * rmse(flat)
    # The 1 km values are kept (up to the bilinear spreading of the residuals).
    assert np.nanmean(np.abs(_coarse(s, fine) - coarse)) < 0.1


def test_uninformative_predictors_leave_the_coarse_field():
    rng = np.random.default_rng(1)
    _, preds = _fields()
    coarse = 25 + rng.normal(0, 1, (30, 40))
    s = lf.Sharpener({"noise": preds["noise"]}, FINE, CRS, COARSE, (30, 40))
    fine, info = s.apply(coarse)
    assert info["predictors"] == []
    assert np.allclose(fine, s._bilinear(coarse), equal_nan=True)


def test_area_mask_and_min_cells():
    truth, preds = _fields()
    area = np.zeros((NY, NX), bool)
    area[:, :200] = True                         # west half
    s = lf.Sharpener(preds, FINE, CRS, COARSE, (30, 40), area=area)
    fine, info = s.apply(_coarse(s, truth))
    assert info["cells"] == 30 * 20
    assert np.isnan(fine[:, 200:]).all() and np.isfinite(fine[:, :200]).all()
    tiny = np.zeros((NY, NX), bool)
    tiny[:20, :20] = True                        # 4 cells < min_cells
    s = lf.Sharpener(preds, FINE, CRS, COARSE, (30, 40), area=tiny)
    assert s.apply(_coarse(s, truth))[1]["predictors"] == []


def test_degrade_test_scores_sharpening():
    truth, preds = _fields()
    s = lf.Sharpener({**preds, "lst_overpass": truth}, FINE, CRS, COARSE, (30, 40))
    d = s.degrade_test(truth, ["built_fraction", "ndvi"])
    assert d["rmse_sharpened"] < 0.3 * d["rmse_1km_bilinear"]


def test_built_fraction():
    t = from_origin(0, 1000, 10, 10)
    sq = box(460, 460, 540, 540)                 # 8 x 8 pixels in a 1 km tile
    f = lf.built_fraction([sq], t, (100, 100), radius_m=100)
    assert f[50, 50] == pytest.approx(6400 / (np.pi * 100 ** 2), rel=0.05)
    assert f[0, 0] == pytest.approx(0, abs=1e-9)


def test_modis_stack_needs_greenshadow_1_4(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(lm, "_greenshadow_stack_api", lambda: SimpleNamespace())
    with pytest.raises(ImportError, match="1.4.0"):
        lf.modis_stack(box(300000, 4598000, 304000, 4601000), CRS, [2024], "/tmp", "x")


def test_night_pass_model_ignores_constant_ghi():
    rng = np.random.default_rng(0)
    hours = [dt.datetime(2023, 1, 1) + dt.timedelta(hours=h) for h in range(24 * 730)]
    hh = np.array([h.hour for h in hours])
    doy = np.array([h.timetuple().tm_yday for h in hours])
    ta = 15 - 10 * np.cos(2 * np.pi * doy / 365) + 5 * np.sin(2 * np.pi * (hh - 9) / 24)
    ghi = np.clip(800 * np.sin(np.pi * (hh - 6) / 12), 0, None) + rng.uniform(0, 1e-3, len(hh))
    wx = pl.DataFrame({"time": hours, "airTemperature": ta, "GHI": ghi,
                       "windSpeed": rng.gamma(2, 1.5, len(hh)),
                       "relativeHumidity": np.clip(60 + rng.normal(0, 10, len(hh)), 10, 100)})
    days = np.arange(np.datetime64("2023-01-01"), np.datetime64("2024-12-31"), 3)
    times = days.astype("datetime64[s]") + np.timedelta64(2 * 3600 + 50 * 60, "s")
    X = lm.covariates_at(wx, times)
    assert np.isinf(lm._scale(X)[1][1])          # GHI is ~0 at 02:50: out of the model
    offset = np.array([[-2.0, 0.0], [1.0, 3.0]])  # e.g. a warm city cell at night
    lst = X[:, 0][:, None, None] + offset + rng.normal(0, 0.3, (len(times), 2, 2))
    stack = {"lst": lst.astype("float32"), "times": times,
             "platform": np.array(["aqua"] * len(times)), "pass": np.array(["night"] * len(times))}
    out = lf.pass_models(stack, wx, times={"night": ("aqua", "night")}, validate=False)
    m = out["night"]["model"]
    assert np.isfinite(m["coef"]).all()
    assert out["night"]["overpass"] == dt.timedelta(hours=2, minutes=50)
    pred = lm.predict(m, X)
    assert np.sqrt(np.mean((pred - lst) ** 2)) < 0.4


def test_modis_stack_uses_greenshadow_gatherer(monkeypatch, tmp_path):
    import xarray as xr
    pytest.importorskip("rioxarray")             # the remote_sensing extra (greenshadow)
    from types import SimpleNamespace
    seen = {}

    def gather(geom, years, cache_dir, name=None, **kw):
        seen.update(years=list(years), name=name, crs=kw["crs"], geom=geom.bounds)
        da = xr.DataArray(np.zeros((2, 3, 4), "float32"), dims=("obs", "y", "x"),
                          coords={"y": [4600500.0, 4599500.0, 4598500.0],
                                  "x": [300500.0, 301500.0, 302500.0, 303500.0],
                                  "time": ("obs", np.array(["2024-07-01T13:30", "2024-07-02T03:00"],
                                                           dtype="datetime64[s]")),
                                  "platform": ("obs", ["aqua", "aqua"]),
                                  "pass": ("obs", ["day", "night"])},
                          attrs={"years": [2024], "missing_days": "{}"})
        return da.rio.write_crs(CRS)

    monkeypatch.setattr(lm, "_greenshadow_stack_api", lambda: SimpleNamespace(get_modis_lst_years=gather))
    st = lf.modis_stack(box(300000, 4598000, 304000, 4601000), CRS, [2024], str(tmp_path), "x_modis_lst")
    assert seen["years"] == [2024] and seen["name"] == "x_modis_lst" and seen["crs"] == CRS
    assert 0 < seen["geom"][0] < 5                  # handed over in EPSG:4326
    assert st["lst"].shape == (2, 3, 4) and st["pass"].tolist() == ["day", "night"]
    assert st["transform"].a == 1000 and st["times"].dtype == np.dtype("datetime64[s]")
