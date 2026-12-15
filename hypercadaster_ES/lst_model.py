"""Per-pixel model of the land surface temperature at the Landsat overpass,
driven by ERA5-Land weather.

The summer LST of :mod:`hypercadaster_ES.remote_sensing` is a median of the few
clear June-August Landsat scenes: its level depends on which days happened to
be clear. Here every clear Landsat observation of several years (all seasons,
~40 a year) is paired with the ERA5-Land weather at its acquisition minute, and
each pixel gets its own linear model of how much warmer than the air its
surface runs::

    LST(t) - T_air(t) = b0 + b1 z_Tair(t) + b2 z_GHI(t) + b3 z_wind(t) + b4 z_RH(t)

(``z_`` are covariates standardised over the training dates.) Dates whose whole
scene departs from the model (thin cloud or haze the QA mask missed) are dropped
first (:func:`screen_dates`). The slopes are
shrunk towards the area-wide fit (a ridge penalty pulling them to the pooled
coefficients), so a pixel with few clear observations borrows strength from
the rest; the intercept stays free.

With the hourly ERA5-Land series the model predicts the LST at the overpass
time of day (~10:40 UTC, ~12:40 local summer time) on **any** day, clear or
not: the season's mean day, its heatwave days, its hottest day
(:func:`season_products`). It cannot predict other hours: every training
observation is from the same overpass, so the daily cycle (the urban surfaces
that stay hot at night) is out of its reach; MODIS day/night LST
(``greenshadow.satellite.get_modis_lst``) is the way to that.

:func:`cross_validate` scores the model leaving one date out at a time against
two baselines: the composite approach (median of the other summer dates) and an
intercept-only model (the pixel's mean offset to the air temperature).

Satellite data come from greenshadow (``get_lst(composition="stack")``,
greenshadow >= 1.3.0); weather from :mod:`hypercadaster_ES.weather`.
"""

import datetime as dt
import json
import os
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling

from hypercadaster_ES import utils

#: ERA5-Land covariates of the model, at the overpass minute.
COVARIATES = ("airTemperature", "GHI", "windSpeed", "relativeHumidity")
#: Covariate spread (std over the training observations) below which a
#: covariate counts as constant and leaves the model: e.g. GHI on a night pass,
#: zero up to ERA5-Land round-off, which standardising would blow up.
MIN_STD = {"airTemperature": 0.05, "GHI": 1.0, "windSpeed": 0.05, "relativeHumidity": 0.5}
#: Bands of the products raster.
PRODUCT_BANDS = ("lst_model_season", "lst_model_heatwave", "lst_model_hottest",
                 "lst_model_rmse", "lst_model_n_obs")


# --------------------------------------------------------------------------- #
# Landsat LST stack (greenshadow)
# --------------------------------------------------------------------------- #
#: greenshadow release with ``get_lst(composition="stack")`` and ``get_modis_lst``.
GREENSHADOW_MIN_VERSION = "1.3.0"


def _greenshadow_stack_api():
    from packaging.version import Version
    from hypercadaster_ES.remote_sensing import _greenshadow_satellite
    sat = _greenshadow_satellite()
    import greenshadow
    if Version(getattr(greenshadow, "__version__", "0")) < Version(GREENSHADOW_MIN_VERSION + ".dev0"):
        raise ImportError(f"The LST model needs greenshadow >= {GREENSHADOW_MIN_VERSION} "
                          "(get_lst(composition='stack')); installed: "
                          f"{getattr(greenshadow, '__version__', '?')}.")
    return sat


def resolve_training_years(years=5, last_year=None):
    """``years`` itself when a sequence, else the ``years`` most recent complete
    calendar years up to ``last_year`` (default: last year)."""
    if not isinstance(years, (int, np.integer)):
        return sorted(int(y) for y in years)
    last = int(last_year or dt.date.today().year - 1)
    return list(range(last - int(years) + 1, last + 1))


def landsat_lst_stack(aoi, path, years, aoi_crs="EPSG:4326", crs="EPSG:25831",
                      resolution=30, max_cloud_cover=60, update=False):
    """Every clear Landsat 8/9 LST observation of ``years`` over ``aoi``, cached
    as a multi-band GeoTIFF (one band per date, band description = UTC
    acquisition time, ISO). Scenes up to ``max_cloud_cover`` % are read: the
    clouds are masked per pixel, so a partly cloudy scene still adds its clear
    pixels. Returns ``path``."""
    if os.path.exists(path) and not update:
        return path
    import geopandas as gpd
    import xarray as xr
    sat = _greenshadow_stack_api()
    geom = gpd.GeoSeries([aoi], crs=aoi_crs).to_crs("EPSG:4326").iloc[0]
    parts = []
    for y in years:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
                parts.append(sat.get_lst(geom, f"{y}-01-01", f"{y}-12-31",
                                         max_cloud_cover=max_cloud_cover, composition="stack",
                                         resolution=resolution, crs=crs))
            utils.log_detail(f"LST model: {y}: {parts[-1].sizes['time']} Landsat dates")
        except ValueError as exc:  # no scene that year
            utils.log_detail(f"LST model: {y}: {exc}")
    if not parts:
        raise ValueError("No Landsat LST observation for the training years.")
    stack = xr.concat(parts, dim="time", join="outer").sortby("time")
    return write_stack(stack.values, stack.rio.transform(), stack.rio.crs,
                       [str(np.datetime64(t, "s")) for t in stack.time.values], path)


def write_stack(arr, transform, crs, descriptions, path):
    """Write a (band, y, x) float32 stack with one description per band
    (written to ``{path}.part`` and moved into place). Returns ``path``."""
    arr = np.asarray(arr, dtype="float32")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.part"
    with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=arr.shape[0], dtype="float32", crs=crs, transform=transform,
                       nodata=np.nan, compress="deflate", tiled=True,
                       BIGTIFF="IF_SAFER") as dst:
        dst.write(arr)
        for i, d in enumerate(descriptions, start=1):
            dst.set_band_description(i, d)
    os.replace(tmp, path)
    return path


def read_lst_stack(path):
    """``{"lst": (t, y, x) float32 array, "times": datetime64[s] UTC, "transform", "crs"}``."""
    with rasterio.open(path) as src:
        return {"lst": src.read(out_dtype="float32"),
                "times": np.array(src.descriptions, dtype="datetime64[s]"),
                "transform": src.transform, "crs": src.crs}


# --------------------------------------------------------------------------- #
# Weather at the overpass
# --------------------------------------------------------------------------- #
def covariates_at(df_station, times):
    """ERA5-Land covariates (:data:`COVARIATES`) at ``times`` (UTC
    datetime64), linearly interpolated between the hourly values. Returns an
    ``(n_times, n_covariates)`` array (NaN outside the series)."""
    d = df_station.select(["time", *COVARIATES]).sort("time")
    t = d["time"]
    if t.dtype.time_zone is not None:
        t = t.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    ts = t.dt.epoch("s").to_numpy().astype(float)
    q = np.asarray(times, dtype="datetime64[s]").astype("int64").astype(float)
    out = np.full((len(q), len(COVARIATES)), np.nan)
    for j, c in enumerate(COVARIATES):
        v = d[c].to_numpy().astype(float)
        ok = np.isfinite(v)
        out[:, j] = np.interp(q, ts[ok], v[ok], left=np.nan, right=np.nan)
    return out


# --------------------------------------------------------------------------- #
# Fit / predict
# --------------------------------------------------------------------------- #
def _design(X, mean, std):
    Z = (X - mean) / std
    return np.column_stack([np.ones(len(X)), Z])


def _scale(X):
    """Mean and std of the covariates; a covariate below :data:`MIN_STD` gets an
    infinite std, so its standardised column is 0 (it drops out of the model)."""
    mean, std = X.mean(axis=0), X.std(axis=0)
    floor = np.array([MIN_STD.get(c, 1e-9) for c in COVARIATES[:X.shape[1]]]
                     + [1e-9] * max(0, X.shape[1] - len(COVARIATES)))
    std = np.where(std < floor, np.inf, std)
    return mean, std


def _penalty(k, shrinkage, std):
    """Ridge penalty on the slopes (free intercept); a covariate that dropped
    out (infinite std) gets a unit weight so the system stays solvable."""
    P = np.eye(k) * shrinkage
    P[0, 0] = 0.0
    off = np.flatnonzero(~np.isfinite(std)) + 1
    P[off, off] = max(float(shrinkage), 1.0)
    return P


def fit_pixel_model(lst, X, min_obs=8, shrinkage=10.0, chunk=100_000):
    """Fit the per-pixel model.

    Parameters
    ----------
    lst : ndarray (t, y, x)
        Clear-sky LST (°C), NaN where not observed.
    X : ndarray (t, k)
        Covariates (:data:`COVARIATES`) at each observation; dates with a missing
        covariate are dropped.
    min_obs : int, default 8
        Pixels with fewer clear observations get no model (NaN).
    shrinkage : float, default 10
        Ridge weight, in observations, pulling each pixel's slopes towards the
        area-wide (pooled) slopes; 0 = independent pixels.
    chunk : int, default 100 000
        Pixels per block: the sufficient statistics are accumulated block by
        block, so memory stays at the stack plus a few (t, chunk) arrays.

    Returns
    -------
    dict
        ``coef`` (k+1, y, x), ``n_obs`` (y, x), ``rmse`` (y, x; in-sample residual),
        ``pooled`` (k+1,), ``x_mean`` / ``x_std`` / ``x_min`` / ``x_max`` (k,),
        ``covariates``.
    """
    ok_t = np.all(np.isfinite(X), axis=1)
    if not ok_t.all():
        lst, X = lst[ok_t], X[ok_t]
    T, ny, nx = lst.shape
    mean, std = _scale(X)
    D = _design(X, mean, std)                         # (T, k)
    k = D.shape[1]
    DD = (D[:, :, None] * D[:, None, :]).reshape(T, k * k)

    # Sufficient statistics per pixel of LST - T_air, block by block.
    flat = lst.reshape(T, -1)
    npx = flat.shape[1]
    A = np.empty((npx, k * k))
    b = np.empty((npx, k))
    yy = np.empty(npx)
    n = np.empty(npx, dtype=np.int64)
    for s in range(0, npx, chunk):
        Y = flat[:, s:s + chunk].astype(float) - X[:, :1]
        M = np.isfinite(Y)
        Y0 = np.where(M, Y, 0.0)
        n[s:s + chunk] = M.sum(axis=0)
        A[s:s + chunk] = M.T.astype(float) @ DD
        b[s:s + chunk] = Y0.T @ D
        yy[s:s + chunk] = (Y0 ** 2).sum(axis=0)
    A = A.reshape(-1, k, k)
    have = n >= max(min_obs, k)
    pooled = np.linalg.lstsq(A[have].sum(axis=0), b[have].sum(axis=0), rcond=None)[0]

    P = _penalty(k, shrinkage, std)                    # free intercept
    coef = np.full((ny * nx, k), np.nan)
    rmse = np.full(ny * nx, np.nan)
    idx = np.flatnonzero(have)
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        Ai = A[ii] + P
        bi = b[ii] + (P @ pooled)
        beta = np.linalg.solve(Ai, bi[..., None])[..., 0]
        coef[ii] = beta
        sse = yy[ii] - 2 * np.einsum("pk,pk->p", beta, b[ii]) \
            + np.einsum("pk,pkl,pl->p", beta, A[ii], beta)
        rmse[ii] = np.sqrt(np.maximum(sse, 0) / n[ii])
    return {"coef": coef.T.reshape(k, ny, nx), "n_obs": n.reshape(ny, nx),
            "rmse": rmse.reshape(ny, nx), "pooled": pooled,
            "x_mean": mean, "x_std": std, "x_min": X.min(axis=0), "x_max": X.max(axis=0),
            "covariates": list(COVARIATES), "min_obs": min_obs, "shrinkage": shrinkage}


def predict(model, X):
    """LST (°C) of every pixel for each row of ``X`` (t, k): (t, y, x). The
    covariates are clipped to their training range, so a day outside the
    weather the model was fitted on is not extrapolated linearly."""
    Xc = np.clip(np.asarray(X, dtype=float), model["x_min"], model["x_max"])
    D = _design(Xc, model["x_mean"], model["x_std"])
    k, ny, nx = model["coef"].shape
    pred = D @ model["coef"].reshape(k, -1)
    return (pred + Xc[:, :1]).reshape(len(Xc), ny, nx)


def screen_dates(lst, X, z=3.0, chunk=16, **fit_kwargs):
    """Flag the Landsat dates whose whole scene departs from the model.

    Thin cloud, haze or smoke the QA mask misses cool (or a wrong ERA5-Land
    hour shifts) the whole scene at once, so it shows as a date-wide offset, not
    as scattered pixels. The model is fitted on every date, each date's median
    residual over the area is taken, and dates more than ``z`` robust standard
    deviations (1.4826 x MAD) from the median of those offsets are dropped.

    Returns ``(keep, offsets)``: boolean mask of the dates kept and each date's
    median residual (°C). The residuals are computed ``chunk`` dates at a time.
    """
    m = fit_pixel_model(lst, X, **fit_kwargs)
    d = np.full(len(X), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for s in range(0, len(X), chunk):
            d[s:s + chunk] = np.nanmedian(lst[s:s + chunk] - predict(m, X[s:s + chunk]),
                                          axis=(1, 2))
    finite = np.isfinite(d)
    med = np.median(d[finite]) if finite.any() else 0.0
    mad = 1.4826 * np.median(np.abs(d[finite] - med)) if finite.any() else 0.0
    keep = finite & (np.abs(d - med) <= z * max(mad, 1e-6))
    return keep, d


def cross_validate(lst, X, times, min_obs=8, shrinkage=10.0, n_pixels=20000,
                   summer_months=(6, 7, 8), seed=0):
    """Leave-one-date-out validation on a random sample of pixels.

    Each clear observation is predicted by the model fitted without its date and
    compared with two baselines: ``composite`` (median LST of the other dates of
    the same ``summer_months``, the remote_sensing layer's approach; summer dates
    only) and ``offset`` (the air temperature plus the pixel's mean LST - T_air
    of the other dates). Returns ``{"all": {...}, "summer": {...}}`` with
    ``n``, ``rmse``, ``mae`` and ``bias`` (°C) per method.
    """
    ok_t = np.all(np.isfinite(X), axis=1)
    lst, X, times = lst[ok_t], X[ok_t], np.asarray(times)[ok_t]
    T = lst.shape[0]
    flat = lst.reshape(T, -1)
    n_all = np.isfinite(flat).sum(axis=0)
    cand = np.flatnonzero(n_all >= min_obs + 1)
    rng = np.random.default_rng(seed)
    sel = rng.choice(cand, size=min(n_pixels, len(cand)), replace=False) if len(cand) else cand
    L = flat[:, sel].astype(float)                     # (T, S)
    mean, std = _scale(X)
    D = _design(X, mean, std)
    k = D.shape[1]
    Y = L - X[:, :1]
    M = np.isfinite(Y)
    Y0 = np.where(M, Y, 0.0)
    A = np.einsum("ts,tk,tl->skl", M.astype(float), D, D)
    b = np.einsum("ts,tk->sk", Y0, D)
    pooled = np.linalg.lstsq(A.sum(axis=0), b.sum(axis=0), rcond=None)[0]
    P = _penalty(k, shrinkage, std)
    months = (times.astype("datetime64[M]").astype(int) % 12) + 1
    summer = np.isin(months, summer_months)

    errs = {"model": [], "offset": [], "composite": []}
    flags = []
    for t in range(T):
        m = M[t]
        if not m.any():
            continue
        At = A[m] - np.einsum("k,l->kl", D[t], D[t])[None]
        bt = b[m] - Y0[t, m][:, None] * D[t][None]
        nt = M[:, m].sum(axis=0) - 1
        good = nt >= min_obs
        if not good.any():
            continue
        beta = np.linalg.solve(At[good] + P, (bt[good] + P @ pooled)[..., None])[..., 0]
        truth = L[t, m][good]
        errs["model"].append(D[t] @ beta.T + X[t, 0] - truth)
        offset = (bt[good][:, 0]) / nt[good]           # mean (LST - T_air) of the other dates
        errs["offset"].append(offset + X[t, 0] - truth)
        others = np.delete(L[:, m][:, good], t, axis=0)
        same_season = np.delete(summer, t)
        if summer[t]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                comp = np.nanmedian(others[same_season], axis=0)
            errs["composite"].append(comp - truth)
        else:
            errs["composite"].append(np.full(good.sum(), np.nan))
        flags.append(np.full(good.sum(), summer[t]))

    flags = np.concatenate(flags) if flags else np.array([], dtype=bool)
    out = {}
    for scope, mask in (("all", np.ones_like(flags, dtype=bool)), ("summer", flags)):
        out[scope] = {}
        for name, e in errs.items():
            e = np.concatenate(e)[mask] if e else np.array([])
            e = e[np.isfinite(e)]
            if name == "composite" and scope == "all":
                continue
            out[scope][name] = ({"n": int(len(e)), "rmse": float(np.sqrt(np.mean(e ** 2))),
                                 "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e))}
                                if len(e) else {"n": 0})
    out["n_pixels"] = int(len(sel))
    out["n_dates"] = int(T)
    return out


# --------------------------------------------------------------------------- #
# Season products
# --------------------------------------------------------------------------- #
def overpass_time_of_day(times):
    """Mean UTC time of day of ``times`` (a ``datetime.timedelta``)."""
    t = np.asarray(times, dtype="datetime64[s]")
    secs = (t - t.astype("datetime64[D]")).astype(int)
    return dt.timedelta(seconds=int(round(float(np.mean(secs)))))


#: Where the heatwave days of the products come from (raster tag
#: ``heatwave_source``): the corrected weather at the area's centre
#: (:func:`heatwave_weather`), as the weather layer's heatwave days.
HEATWAVE_SOURCE = "corrected weather at the area's centre"


def season_products(model, df_station, year, months=(6, 8), overpass=dt.timedelta(hours=10, minutes=40),
                    tz_local="Europe/Madrid", heatwave_df=None):
    """Predicted overpass-time LST maps of a season.

    For every day of ``months`` (first, last) of ``year`` the ERA5-Land weather
    at the overpass time of day (UTC) feeds :func:`predict`:

    - ``lst_model_season``: mean over all the days of the season.
    - ``lst_model_heatwave``: mean over its heatwave days
      (:func:`hypercadaster_ES.weather.heat_stress_daily` of ``heatwave_df``,
      the corrected weather of :func:`heatwave_weather`, else of
      ``df_station``); NaN when there are none.
    - ``lst_model_hottest``: the day with the warmest air at the overpass.
    - ``lst_model_rmse`` / ``lst_model_n_obs``: the pixel's in-sample residual
      error and number of training observations.

    Returns ``(bands, info)``: ``{name: 2-D array}`` and a dict with the dates.
    """
    from hypercadaster_ES import weather
    m0, m1 = int(months[0]), int(months[1])
    days = pd.date_range(f"{year}-{m0:02d}-01", (pd.Timestamp(f"{year}-{m1:02d}-01")
                         + pd.offsets.MonthEnd(0)), freq="D")
    times = (days.values.astype("datetime64[s]") + np.timedelta64(int(overpass.total_seconds()), "s"))
    X = covariates_at(df_station, times)
    ok = np.all(np.isfinite(X), axis=1)
    if not ok.any():
        raise ValueError(f"No ERA5-Land weather for {year}.")
    times, X, days = times[ok], X[ok], days[ok]
    pred = predict(model, X)                           # (d, y, x)
    hw = weather.heat_stress_daily(df_station if heatwave_df is None else heatwave_df,
                                   tz_local=tz_local)
    hw_days = {pd.Timestamp(d).date() for d, f in zip(hw["date"], hw["heatwave"]) if f}
    is_hw = np.array([d.date() in hw_days for d in days])
    hottest = int(np.nanargmax(X[:, 0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bands = {
            "lst_model_season": np.nanmean(pred, axis=0),
            "lst_model_heatwave": (np.nanmean(pred[is_hw], axis=0) if is_hw.any()
                                   else np.full(pred.shape[1:], np.nan)),
            "lst_model_hottest": pred[hottest],
            "lst_model_rmse": model["rmse"],
            "lst_model_n_obs": model["n_obs"].astype(float),
        }
    info = {"year": int(year), "months": [m0, m1], "days": int(len(days)),
            "heatwave_days": int(is_hw.sum()),
            "heatwave_dates": [str(d.date()) for d in days[is_hw]],
            "heatwave_source": HEATWAVE_SOURCE if heatwave_df is not None
            else "ERA5-Land at the area's centre",
            "hottest_day": str(days[hottest].date()),
            "hottest_air_temperature": round(float(X[hottest, 0]), 1),
            "overpass_utc": str(overpass)}
    return bands, info


def write_products(bands, src_transform, src_crs, path, like=None, info=None):
    """Write the product bands as a GeoTIFF; with ``like`` (a raster path), on
    that raster's grid (bilinear), e.g. the 10 m surface-indicators raster."""
    names = list(bands)
    arr = np.stack([bands[n].astype("float32") for n in names])
    if like is not None:
        with rasterio.open(like) as ref:
            dst_t, dst_crs, shape = ref.transform, ref.crs, (ref.height, ref.width)
        out = np.full((len(names), *shape), np.nan, dtype="float32")
        for i in range(len(names)):
            reproject(arr[i], out[i], src_transform=src_transform, src_crs=src_crs,
                      dst_transform=dst_t, dst_crs=dst_crs, src_nodata=np.nan,
                      dst_nodata=np.nan,
                      resampling=Resampling.nearest if names[i] == "lst_model_n_obs"
                      else Resampling.bilinear)
        arr, transform, crs = out, dst_t, dst_crs
    else:
        transform, crs = src_transform, src_crs
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.part"
    with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=len(names), dtype="float32", crs=crs, transform=transform,
                       nodata=np.nan, compress="deflate", tiled=True) as dst:
        dst.write(arr)
        for i, n in enumerate(names, start=1):
            dst.set_band_description(i, n)
        if info:
            dst.update_tags(**{k: json.dumps(v) if isinstance(v, (dict, list)) else str(v)
                               for k, v in info.items()})
    os.replace(tmp, path)
    return path


def same_grid(path, like):
    """Whether the raster at ``path`` is on the grid of ``like`` (a path; ``None``
    matches anything): a product cached on an older grid must be rebuilt."""
    if like is None:
        return True
    with rasterio.open(path) as a, rasterio.open(like) as b:
        return a.shape == b.shape and a.transform.almost_equals(b.transform) and a.crs == b.crs


def area_weather(era5_dir, aoi, crs, years, tz_local="Europe/Madrid"):
    """Hourly ERA5-Land :data:`COVARIATES` (``time`` in UTC) of ``years`` at the
    land cell closest to the centre of ``aoi`` (a shapely geometry in ``crs``).
    A year that cannot be had is skipped with a log line.

    Each row is the hour ending at ERA5-Land's stamp (averaged mode), so
    ``time`` is put at its middle (the stamp - 30 min): interpolated at an
    acquisition minute, the air, humidity, wind and irradiance all describe
    that minute. The open-land series is the models' reference on purpose
    (docs/lst-model.md): fitted on corrected air, the city's warmth would
    feed back into the urban heat island the fusion gives."""
    import geopandas as gpd
    import polars as pl
    from hypercadaster_ES import weather
    c = gpd.GeoSeries([aoi.centroid], crs=crs).to_crs("EPSG:4326").iloc[0]
    frames = []
    for y in years:
        try:
            df, _, _ = weather.get_municipality_weather(era5_dir, c.y, c.x, y, tz_local=tz_local)
            frames.append(df.select(["time", *COVARIATES]))
        except Exception as exc:  # noqa: BLE001 - a missing year only thins the training set
            utils.log_detail(f"LST model: no ERA5-Land weather for {y} ({exc})")
    if not frames:
        raise ValueError("No ERA5-Land weather for the LST model.")
    return (pl.concat(frames, how="vertical_relaxed").unique("time").sort("time")
            .with_columns(pl.col("time") - pl.duration(minutes=30)))


def heatwave_weather(aoi, crs, year, point_kwargs, tz_local="Europe/Madrid"):
    """The corrected hourly weather of ``year`` at the area's centre:
    :func:`hypercadaster_ES.weather.point_weather` with ``point_kwargs``
    (``era5_dir``, and the corrections: ``dem_dir``, ``census_dir``,
    ``stations``...; no city), whose heatwave days are those of the weather
    layer there. The centre is ``point_kwargs["at"]`` (``(x, y)`` in ``crs``,
    e.g. the buildings' median position: a coastal box's own centre may be at
    sea), else the centre of ``aoi`` (a shapely geometry in ``crs``). ``None``
    (logged) when it cannot be had."""
    import geopandas as gpd
    from shapely.geometry import Point
    from hypercadaster_ES import weather
    if not point_kwargs:
        return None
    kw = dict(point_kwargs)
    at = kw.pop("at", None)
    c = gpd.GeoSeries([Point(*at) if at is not None else aoi.centroid], crs=crs).to_crs("EPSG:4326").iloc[0]
    era5_dir = kw.pop("era5_dir")
    try:
        df = weather.point_weather(era5_dir, c.y, c.x, years=[int(year)], tz_local=tz_local, **kw)
    except Exception as exc:  # noqa: BLE001 - then ERA5-Land's own days
        utils.log_detail(f"LST: no corrected weather for the heatwave days ({type(exc).__name__}: {exc})")
        return None
    if df.is_empty():
        return None
    return df.select("time", "airTemperature", "relativeHumidity")


def _heatwave_current(path, heatwave):
    """Whether a cached product's heatwave days came from where they should
    (the corrected weather when ``heatwave`` is given)."""
    if not heatwave:
        return True
    with rasterio.open(path) as src:
        return src.tags().get("heatwave_source") == HEATWAVE_SOURCE


def lst_model_for_area(rs_dir, name, bounds, crs, era5_dir, year, months=(6, 8),
                       training_years=5, like=None, buffer_m=300, update=False,
                       tz_local="Europe/Madrid", validate=True, heatwave=None):
    """End to end for one area (e.g. a municipality): cached Landsat stack of
    the training years, ERA5-Land at the overpass minutes (the cell closest to
    the area's centre), per-pixel fit, optional cross-validation and the season
    products of ``year`` on the grid of ``like``.

    ``heatwave``: :func:`heatwave_weather`'s ``point_kwargs``, so the
    heatwave days are the corrected weather's (a cached product of ERA5-Land's
    own days is made again).

    Returns the products raster path, ``{rs_dir}/{name}_{year}_m{..}_lstmodel.tif``;
    its tags hold the fit summary and the cross-validation scores.
    """
    from shapely.geometry import box
    from hypercadaster_ES.remote_sensing import raster_covers
    m0, m1 = int(months[0]), int(months[1])
    out = f"{rs_dir}/{name}_{year}_m{m0:02d}-{m1:02d}_lstmodel.tif"
    if os.path.exists(out) and not update and same_grid(out, like) and _heatwave_current(out, heatwave):
        return out
    years = resolve_training_years(training_years, last_year=max(int(year), dt.date.today().year - 1)
                                   if isinstance(training_years, int) else None)
    minx, miny, maxx, maxy = bounds
    aoi = box(minx - buffer_m, miny - buffer_m, maxx + buffer_m, maxy + buffer_m)
    stack_path = f"{rs_dir}/{name}_landsat_lst_{years[0]}-{years[-1]}.tif"
    stale = os.path.exists(stack_path) and not raster_covers(stack_path, bounds, crs)
    landsat_lst_stack(aoi, stack_path, years, aoi_crs=crs, crs=crs, update=update or stale)
    st = read_lst_stack(stack_path)
    wx = area_weather(era5_dir, aoi, crs, sorted(set(years) | {int(year)}), tz_local=tz_local)

    X = covariates_at(wx, st["times"])
    ok = np.all(np.isfinite(X), axis=1)
    lst, X, times = st.pop("lst")[ok], X[ok], st["times"][ok]
    keep, offsets = screen_dates(lst, X)
    dropped = [str(t)[:16] for t in times[~keep]]
    lst, X, times = lst[keep], X[keep], times[keep]
    model = fit_pixel_model(lst, X)
    info = {"training_years": years, "training_dates": int(len(times)),
            "dropped_dates": dropped,
            "pooled_coefficients": dict(zip(["intercept", *COVARIATES],
                                            [round(float(v), 3) for v in model["pooled"]])),
            "pixels_modelled": int(np.isfinite(model["coef"][0]).sum())}
    if validate:
        info["cross_validation"] = cross_validate(lst, X, times)
    overpass = overpass_time_of_day(times)
    hw = heatwave_weather(aoi, crs, year, heatwave, tz_local=tz_local)
    bands, pinfo = season_products(model, wx, year, months, overpass=overpass, tz_local=tz_local,
                                   heatwave_df=hw)
    info.update(pinfo)
    write_products(bands, st["transform"], st["crs"], out, like=like, info=info)
    utils.log_detail(
        f"LST model {name}: {info['training_dates']} dates {years[0]}-{years[-1]} "
        f"({len(dropped)} hazy/cloudy dates dropped), "
        f"{info['heatwave_days']} heatwave days in {year}"
        + (f", LODO RMSE {info['cross_validation']['summer']['model'].get('rmse', float('nan')):.2f} °C "
           f"(composite {info['cross_validation']['summer']['composite'].get('rmse', float('nan')):.2f})"
           if validate else ""))
    return out
