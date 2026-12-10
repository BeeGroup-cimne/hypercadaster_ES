"""Per-pixel LST model at the Landsat overpass (offline, synthetic data with a
known truth)."""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from hypercadaster_ES import lst_model as lm

NY, NX, T = 12, 10, 80


def _synthetic(seed=0, noise=0.4, missing=0.3):
    rng = np.random.default_rng(seed)
    days = np.datetime64("2022-01-03") + np.sort(rng.choice(4 * 365, T, replace=False))
    times = days.astype("datetime64[s]") + np.timedelta64(10 * 3600 + 40 * 60, "s")
    doy = (days - days.astype("datetime64[Y]")).astype(int)
    season = -np.cos(2 * np.pi * doy / 365.0)          # -1 winter, +1 summer
    X = np.column_stack([
        17 + 10 * season + rng.normal(0, 3, T),         # air temperature
        620 + 260 * season + rng.normal(0, 60, T),      # GHI
        rng.gamma(2.0, 1.5, T),                         # wind
        np.clip(55 - 15 * season + rng.normal(0, 8, T), 10, 100),   # RH
    ])
    mean, std = X.mean(0), X.std(0)
    D = lm._design(X, mean, std)
    # True per-pixel coefficients: a hot west half (asphalt), a cool east half (park).
    coef = np.zeros((5, NY, NX))
    coef[0] = np.where(np.arange(NX)[None, :] < NX // 2, 12.0, 3.0)
    coef[1] = 0.8
    coef[2] = np.where(np.arange(NX)[None, :] < NX // 2, 4.0, 1.5)
    coef[3] = -1.0
    coef[4] = -0.5
    lst = X[:, :1, None] + np.einsum("tk,kyx->tyx", D, coef) + rng.normal(0, noise, (T, NY, NX))
    lst[rng.random(lst.shape) < missing] = np.nan
    return lst, X, times, coef


def test_fit_recovers_coefficients():
    lst, X, times, coef = _synthetic()
    m = lm.fit_pixel_model(lst, X, shrinkage=0.0)
    assert np.allclose(m["coef"], coef, atol=0.6)
    assert np.nanmedian(m["rmse"]) == pytest.approx(0.4, abs=0.1)
    assert (m["n_obs"] > 40).all()


def test_shrinkage_and_min_obs():
    lst, X, _, _ = _synthetic()
    lst[:, 0, 0] = np.nan
    lst[:5, 0, 0] = 30.0                              # 5 observations < min_obs
    keep = np.flatnonzero(np.isfinite(lst[:, 0, 1]))[:9]
    lst[:, 0, 1] = np.where(np.isin(np.arange(T), keep), lst[:, 0, 1], np.nan)
    free = lm.fit_pixel_model(lst, X, shrinkage=0.0)
    tight = lm.fit_pixel_model(lst, X, shrinkage=1e6)
    assert np.isnan(free["coef"][:, 0, 0]).all()
    # Strong shrinkage pulls the slopes onto the pooled ones; the intercept stays free.
    assert np.allclose(tight["coef"][1:, 0, 1], tight["pooled"][1:], atol=1e-3)
    assert not np.isclose(tight["coef"][0, 0, 1], tight["pooled"][0], atol=0.5)


def test_predict_clips_covariates():
    lst, X, _, _ = _synthetic()
    m = lm.fit_pixel_model(lst, X)
    hot = X[np.argmax(X[:, 0])].copy()
    hotter = hot.copy()
    hotter[0] = m["x_max"][0] + 20
    at_max = hot.copy()
    at_max[0] = m["x_max"][0]
    assert np.allclose(lm.predict(m, hotter[None]), lm.predict(m, at_max[None]))


def test_cross_validation_beats_baselines():
    lst, X, times, _ = _synthetic(noise=0.4)
    cv = lm.cross_validate(lst, X, times, n_pixels=200)
    assert cv["all"]["model"]["rmse"] < 0.7
    assert cv["all"]["model"]["rmse"] < cv["all"]["offset"]["rmse"]
    assert cv["summer"]["model"]["rmse"] < cv["summer"]["composite"]["rmse"]


def test_covariates_at_interpolates():
    t0 = dt.datetime(2024, 7, 1, tzinfo=dt.timezone.utc)
    df = pl.DataFrame({"time": [t0 + dt.timedelta(hours=h) for h in range(3)],
                       "airTemperature": [20.0, 22.0, 26.0], "GHI": [0.0, 100.0, 300.0],
                       "windSpeed": [1.0, 1.0, 1.0], "relativeHumidity": [50.0, 40.0, 30.0]})
    q = np.array(["2024-07-01T00:30:00", "2024-07-01T01:45:00", "2024-07-01T05:00:00"],
                 dtype="datetime64[s]")
    out = lm.covariates_at(df, q)
    assert out[0].tolist() == [21.0, 50.0, 1.0, 45.0]
    assert out[1, 0] == pytest.approx(25.0)
    assert np.isnan(out[2]).all()


def test_season_products():
    pytest.importorskip("pythermalcomfort")
    lst, X, times, _ = _synthetic()
    m = lm.fit_pixel_model(lst, X)
    # Hourly weather for the summer of 2025: 22 °C days, 38 °C on 10-14 July.
    hours = [dt.datetime(2025, 6, 1, tzinfo=dt.timezone.utc) + dt.timedelta(hours=h)
             for h in range(24 * 92)]
    hot = [dt.date(2025, 7, d) for d in range(10, 15)]
    ta = [38.0 if (h.date() in hot and 8 <= h.hour <= 18) else 22.0 for h in hours]
    df = pl.DataFrame({"time": hours, "airTemperature": ta, "GHI": [700.0] * len(hours),
                       "windSpeed": [2.0] * len(hours), "relativeHumidity": [40.0] * len(hours)})
    bands, info = lm.season_products(m, df, 2025, (6, 8))
    assert set(bands) == set(lm.PRODUCT_BANDS)
    assert info["days"] == 92 and info["heatwave_days"] == 3   # days 12-14 close a 3-day run
    assert info["hottest_day"] in {str(d) for d in hot}
    assert (bands["lst_model_heatwave"] > bands["lst_model_season"]).all()
    # The hot (asphalt) half stays hotter than the park half.
    assert bands["lst_model_season"][:, :NX // 2].mean() > bands["lst_model_season"][:, NX // 2:].mean() + 5


def test_overpass_time_of_day():
    t = np.array(["2024-07-01T10:35:00", "2024-07-08T10:45:00"], dtype="datetime64[s]")
    assert lm.overpass_time_of_day(t) == dt.timedelta(hours=10, minutes=40)


def test_training_years():
    assert lm.resolve_training_years(3, last_year=2025) == [2023, 2024, 2025]
    assert lm.resolve_training_years([2024, 2022]) == [2022, 2024]


def test_screen_dates_drops_hazy_scenes():
    lst, X, times, coef = _synthetic(noise=0.4, missing=0.1)
    bad = [5, 17, 40]
    lst[bad] -= 15.0                                    # thin cloud: the whole scene runs cold
    keep, offsets = lm.screen_dates(lst, X)
    assert not keep[bad].any() and keep.sum() == T - len(bad)
    clean = lm.fit_pixel_model(lst[keep], X[keep], shrinkage=0.0)
    assert np.allclose(clean["coef"], coef, atol=0.6)


def test_blockwise_fit_and_screening_match_whole():
    lst, X, _, _ = _synthetic(missing=0.2)
    lst = lst.astype("float32")
    whole = lm.fit_pixel_model(lst, X, chunk=10**6)
    blocks = lm.fit_pixel_model(lst, X, chunk=7)
    for key in ("coef", "rmse", "n_obs", "pooled"):
        assert np.allclose(whole[key], blocks[key], equal_nan=True)
    keep_a, d_a = lm.screen_dates(lst, X, chunk=10**6)
    keep_b, d_b = lm.screen_dates(lst, X, chunk=3)
    assert (keep_a == keep_b).all() and np.allclose(d_a, d_b, equal_nan=True)
