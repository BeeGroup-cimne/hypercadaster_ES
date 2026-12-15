"""Afternoon, evening and night land surface temperature: MODIS day/night LST
fused with the Landsat / Sentinel-2 surface pattern.

Landsat sees a place once a day, at ~10:40 UTC (:mod:`hypercadaster_ES.lst_model`).
MODIS (Terra and Aqua, ``greenshadow.satellite.get_modis_lst``) sees it up to
four times a day, but at 1 km. The two are fused in two steps.

1. **Time, at 1 km.** For every MODIS cell and pass, the per-pixel model of
   :mod:`hypercadaster_ES.lst_model` (``LST - T_air`` on the ERA5-Land air
   temperature, GHI, wind and humidity at the observation minute, slopes shrunk
   towards the area-wide fit, whole-scene outlier dates screened out) is fitted
   on several years of observations, and predicts the season mean, the
   heatwave-day mean and the hottest day at the pass time of day
   (:data:`TIMES`):

   - ``afternoon``: Aqua day pass, ~13:30-14:00 local solar time (~15:45 CEST);
   - ``evening``:   Terra night pass, ~21:00-21:30 (~23:15 CEST);
   - ``night``:     Aqua night pass, ~02:30-03:00 (~04:50 CEST), near the
     daily minimum.

   The orbits drift, so each observation keeps its own time (the median view
   time of its pixels); the products are at the mean time of day of the
   training observations.

2. **Space, 1 km to 10 m.** Each 1 km product is sharpened onto the 10 m grid
   of the surface indicators (:func:`sharpen`), TsHARP / DisTrad style: a
   linear regression across the 1 km cells inside the municipality on
   fine-scale predictors averaged to 1 km (:data:`PREDICTORS`):

   - ``lst_overpass``: the Landsat-model season-mean LST at the overpass (what
     the surface is made of, as the day sees it);
   - ``ndvi``: the Sentinel-2 summer NDVI, averaged within ``smoothing_m``
     (200 m) of each pixel;
   - ``built_fraction``: the share of cadastral footprint within
     ``smoothing_m`` of each pixel (what keeps a city warm at night).

   NDVI and the built fraction are smoothed because a slope fitted between
   1 km cells does not hold for their 10 m detail, which thermal data
   (Landsat's is 100 m) do not have: in the degrade test below, 10 m NDVI made
   the sharpened field worse than the plain 1 km field (Lleida 3.5 vs 2.0 °C),
   200 m NDVI better (1.7 vs 2.0 °C; Cubells 1.0 vs 1.3 °C).

   The subset of predictors is chosen per product by leave-one-cell-out error
   (no predictor at all when none helps), the regression is applied to the
   10 m predictors, and each cell's residual is added back (bilinear), so the
   1 km values are kept. In Lleida the afternoon pattern follows the overpass
   LST (79 % of the 1 km variance) and the night one the built fraction (53 %,
   +8-9 °C per unit of built fraction).

Validation, stored in the raster tags: the leave-one-date-out score of the
1 km temporal model per pass (:func:`hypercadaster_ES.lst_model.cross_validate`),
the leave-one-cell-out score of each sharpening regression, and a degrade test
by day: the overpass LST is averaged to 1 km and sharpened back with NDVI and
the built fraction, against its own 10 m values. No 10 m truth exists at night;
the night sharpening rests on the 1 km regression holding at finer scale.

The products are masked to the municipality (cadastral zoning) when it is
known: beyond it the built fraction misses the neighbours' buildings.

Satellite data come from greenshadow >= 1.4.0; weather from
:mod:`hypercadaster_ES.weather`.
"""

import datetime as dt
import itertools
import json
import os
import warnings

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

from hypercadaster_ES import lst_model as lm
from hypercadaster_ES import utils

#: Product time of day -> (MODIS platform, pass).
TIMES = {"afternoon": ("aqua", "day"), "evening": ("terra", "night"), "night": ("aqua", "night")}
#: Products per time of day (as in :func:`hypercadaster_ES.lst_model.season_products`).
PRODUCTS = ("season", "heatwave", "hottest")
#: Bands of the fusion raster.
PRODUCT_BANDS = tuple(f"lst_{t}_{p}" for t in TIMES for p in PRODUCTS)
#: Fine-scale predictors of the sharpening.
PREDICTORS = ("lst_overpass", "ndvi", "built_fraction")
#: MODIS grid (m).
MODIS_RESOLUTION = 1000
#: greenshadow release with ``satellite.get_modis_lst_years`` (cached MODIS years).
MODIS_GREENSHADOW_MIN_VERSION = "1.4.0"
#: Radius (m) over which NDVI and the built fraction are averaged.
SMOOTHING_M = 200.0


# --------------------------------------------------------------------------- #
# MODIS observations (greenshadow), cached per year
# --------------------------------------------------------------------------- #
def modis_stack(aoi, crs, years, cache_dir, name, update=False):
    """Every quality-filtered MODIS LST observation (Terra and Aqua, day and
    night) of ``years`` over ``aoi`` (a geometry in ``crs``) on a 1 km grid,
    gathered and cached per year by greenshadow (``satellite.get_modis_lst_years``,
    files ``{cache_dir}/{name}_{year}.tif``).

    Returns ``{"lst": (t, y, x) float32, "times": datetime64[s] UTC,
    "platform", "pass" (arrays), "transform", "crs"}``.
    """
    import geopandas as gpd
    sat = lm._greenshadow_stack_api()
    if not hasattr(sat, "get_modis_lst_years"):
        try:
            import greenshadow
            installed = getattr(greenshadow, "__version__", "?")
        except ImportError:
            installed = "none"
        raise ImportError("The MODIS day/night fusion needs greenshadow >= "
                          f"{MODIS_GREENSHADOW_MIN_VERSION} (satellite.get_modis_lst_years); "
                          f"installed: {installed}.")
    geom = gpd.GeoSeries([aoi], crs=crs).to_crs("EPSG:4326").iloc[0]
    da = sat.get_modis_lst_years(geom, years, cache_dir, name=name,
                                 resolution=MODIS_RESOLUTION, crs=str(crs), update=update)
    utils.log_detail(f"LST fusion: MODIS {da.attrs.get('years')}: {da.sizes['obs']} "
                     f"observations (days without data: {da.attrs.get('missing_days')})")
    return {"lst": np.asarray(da.values, dtype="float32"),
            "times": np.asarray(da.time.values, dtype="datetime64[s]"),
            "platform": np.asarray(da.platform.values).astype(str),
            "pass": np.asarray(da["pass"].values).astype(str),
            "transform": da.rio.transform(), "crs": da.rio.crs}


# --------------------------------------------------------------------------- #
# Step 1: per-cell model of each pass
# --------------------------------------------------------------------------- #
def pass_models(stack, wx, times=TIMES, validate=True, **fit_kwargs):
    """Fit the :mod:`~hypercadaster_ES.lst_model` per-pixel model on the 1 km
    MODIS observations of each pass in ``times``.

    Returns ``{time_name: {"model", "overpass" (UTC timedelta), "dates",
    "dropped", "cv"}}``; a pass without enough observations is left out.
    """
    out = {}
    for name, (platform, ps) in times.items():
        sel = (stack["platform"] == platform) & (stack["pass"] == ps)
        if sel.sum() < 10:
            utils.log_detail(f"LST fusion: {name} ({platform} {ps}): {int(sel.sum())} observations, skipped")
            continue
        lst, t = stack["lst"][sel], stack["times"][sel]
        X = lm.covariates_at(wx, t)
        ok = np.all(np.isfinite(X), axis=1)
        lst, X, t = lst[ok], X[ok], t[ok]
        keep, _ = lm.screen_dates(lst, X, **fit_kwargs)
        dropped = int((~keep).sum())
        lst, X, t = lst[keep], X[keep], t[keep]
        model = lm.fit_pixel_model(lst, X, **fit_kwargs)
        out[name] = {"model": model, "overpass": lm.overpass_time_of_day(t),
                     "dates": int(len(t)), "dropped": dropped,
                     "cv": lm.cross_validate(lst, X, t) if validate else None}
    return out


# --------------------------------------------------------------------------- #
# Step 2: sharpening 1 km -> 10 m
# --------------------------------------------------------------------------- #
def built_fraction(geoms, transform, shape, radius_m=SMOOTHING_M):
    """Share of cadastral footprint within ``radius_m`` of each pixel centre
    (footprints rasterised on the grid, GDAL's pixel-centre rule)."""
    from rasterio import features
    from hypercadaster_ES.remote_sensing import _disk_means
    g = [x for x in geoms if x is not None and not x.is_empty]
    mask = (features.rasterize(((x, 1) for x in g), out_shape=shape, transform=transform,
                               fill=0, dtype="uint8") if g else np.zeros(shape, "uint8"))
    return _disk_means({"bands": {"b": mask.astype("float64")}, "transform": transform},
                       radius_m)["b"]


def _pad_edge(a, transform):
    """``a`` with one edge-replicated cell around it, and its transform."""
    return np.pad(a, 1, mode="edge"), transform * rasterio.Affine.translation(-1, -1)


def _fill_nearest(a):
    """NaN cells take the value of the nearest finite cell (all NaN: zeros)."""
    from scipy import ndimage
    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    if bad.all():
        return np.zeros_like(a)
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


class Sharpener:
    """Sharpen 1 km fields onto a fine grid with fine-scale predictors.

    Parameters
    ----------
    predictors : dict[str, ndarray]
        Fine-grid predictors (2-D, NaN where unknown).
    fine_transform, crs
        Fine grid.
    coarse_transform, coarse_shape
        1 km grid (same ``crs``).
    area : ndarray[bool], optional
        Fine-grid mask of the area the regression is fitted on (and the output
        kept to); ``None``: everywhere.
    coverage : float, default 0.8
        Share of a coarse cell that must have every predictor, and lie in
        ``area``, for the cell to enter the regression.
    min_cells : int, default 12
        Fewer fitting cells: no sharpening (the 1 km field, bilinear).
    tolerance : float, default 0.02
        The smallest predictor subset within this relative margin of the best
        leave-one-cell-out RMSE is chosen.
    """

    def __init__(self, predictors, fine_transform, crs, coarse_transform, coarse_shape,
                 area=None, coverage=0.8, min_cells=12, tolerance=0.02):
        self.names = list(predictors)
        self.fine = predictors
        self.shape = next(iter(predictors.values())).shape
        self.fine_transform, self.crs = fine_transform, crs
        self.coarse_transform, self.coarse_shape = coarse_transform, coarse_shape
        self.area = area
        self.min_cells, self.tolerance = min_cells, tolerance
        ny, nx = coarse_shape
        rows, cols = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        xs, ys = fine_transform * (cols + 0.5, rows + 0.5)
        c, r = ~coarse_transform * (xs, ys)
        c, r = np.floor(c).astype(np.int64), np.floor(r).astype(np.int64)
        inside = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
        self.cid = np.where(inside, r * nx + c, -1)
        per_cell = abs(coarse_transform.a * coarse_transform.e) / abs(fine_transform.a * fine_transform.e)
        self.means, cov = {}, []
        for k, a in predictors.items():
            m, n = self._cell_means(a)
            self.means[k] = m
            cov.append(n / per_cell)
        self.coverage = np.minimum.reduce(cov) if cov else np.ones(ny * nx)
        if area is not None:
            ins, _ = self._cell_means(area.astype("float64"))
            self.coverage = np.minimum(self.coverage, np.nan_to_num(ins))
        self.fit_cells = self.coverage >= coverage

    def _cell_means(self, a):
        """Mean of the finite fine pixels of each coarse cell, and their count."""
        size = self.coarse_shape[0] * self.coarse_shape[1]
        ok = np.isfinite(a) & (self.cid >= 0)
        n = np.bincount(self.cid[ok], minlength=size)
        s = np.bincount(self.cid[ok], weights=a[ok], minlength=size)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan), n

    def _bilinear(self, coarse2d):
        a, t = _pad_edge(_fill_nearest(coarse2d.astype("float64")), self.coarse_transform)
        out = np.full(self.shape, np.nan)
        reproject(a, out, src_transform=t, src_crs=self.crs, dst_transform=self.fine_transform,
                  dst_crs=self.crs, resampling=Resampling.bilinear)
        return out

    @staticmethod
    def _loo_rmse(X, y):
        H = X @ np.linalg.pinv(X)
        h = np.clip(np.diag(H), 0, 1 - 1e-9)
        return float(np.sqrt(np.mean(((y - H @ y) / (1 - h)) ** 2)))

    def apply(self, coarse):
        """Sharpen ``coarse`` (2-D, on the 1 km grid). Returns ``(fine, info)``."""
        y_all = np.asarray(coarse, dtype="float64").ravel()
        fit = self.fit_cells & np.isfinite(y_all)
        for k in self.names:
            fit &= np.isfinite(self.means[k])
        n = int(fit.sum())
        info = {"cells": n, "predictors": [], "coefficients": {}}
        chosen = ()
        if n >= self.min_cells:
            y = y_all[fit]
            scores = {}
            for r in range(len(self.names) + 1):
                for combo in itertools.combinations(self.names, r):
                    X = np.column_stack([np.ones(n)] + [self.means[k][fit] for k in combo])
                    scores[combo] = self._loo_rmse(X, y)
            best = min(scores.values())
            chosen = min((c for c, s in scores.items() if s <= best * (1 + self.tolerance)),
                         key=lambda c: (len(c), scores[c]))
            base = scores[()]
            info.update({"loo_rmse": round(scores[chosen], 3),
                         "loo_rmse_no_predictors": round(base, 3),
                         "r2_loo": round(1 - (scores[chosen] / base) ** 2, 3) if base > 0 else 0.0})
        if chosen:
            X = np.column_stack([np.ones(n)] + [self.means[k][fit] for k in chosen])
            beta = np.linalg.lstsq(X, y_all[fit], rcond=None)[0]
            trend_c = beta[0] + sum(b * self.means[k] for b, k in zip(beta[1:], chosen))
            resid = (y_all - trend_c).reshape(self.coarse_shape)
            trend_f = beta[0] + sum(b * self.fine[k] for b, k in zip(beta[1:], chosen))
            fine = trend_f + self._bilinear(resid)
            # Pixels missing a chosen predictor keep the 1 km field.
            fine = np.where(np.isfinite(fine), fine, self._bilinear(y_all.reshape(self.coarse_shape)))
            info.update({"predictors": list(chosen), "intercept": round(float(beta[0]), 3),
                         "coefficients": {k: round(float(b), 4) for k, b in zip(chosen, beta[1:])}})
        else:
            fine = self._bilinear(y_all.reshape(self.coarse_shape))
        if self.area is not None:
            fine = np.where(self.area, fine, np.nan)
        return fine, info

    def degrade_test(self, truth, predictors):
        """Average ``truth`` (a fine field) to 1 km, sharpen it back with
        ``predictors`` only, and score both that and the plain bilinear 1 km
        field against ``truth`` (inside the area). Returns a dict of RMSEs."""
        sub = Sharpener({k: self.fine[k] for k in predictors}, self.fine_transform, self.crs,
                        self.coarse_transform, self.coarse_shape, area=self.area,
                        min_cells=self.min_cells, tolerance=self.tolerance)
        coarse, _ = sub._cell_means(truth)
        coarse = coarse.reshape(self.coarse_shape)
        sharp, info = sub.apply(coarse)
        flat = self._bilinear(coarse)
        ok = np.isfinite(truth) & np.isfinite(sharp) & np.isfinite(flat)
        if self.area is not None:
            ok &= self.area
        rm = lambda e: round(float(np.sqrt(np.mean(e[ok] ** 2))), 3) if ok.any() else None  # noqa: E731
        return {"predictors": info["predictors"], "rmse_sharpened": rm(sharp - truth),
                "rmse_1km_bilinear": rm(flat - truth), "pixels": int(ok.sum())}


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
def _local_clock(overpass_utc, year, months, tz_local):
    """``"HH:MM"`` local clock time of a UTC time of day mid-season."""
    import pandas as pd
    mid = pd.Timestamp(f"{year}-{int(months[0]):02d}-15") + pd.Timedelta(days=30)
    t = (mid + pd.Timedelta(overpass_utc)).tz_localize("UTC").tz_convert(tz_local)
    return t.strftime("%H:%M")


def lst_fusion_for_area(rs_dir, name, bounds, crs, era5_dir, year, months=(6, 8),
                        training_years=5, like=None, model_raster=None, geoms=None, area=None,
                        smoothing_m=SMOOTHING_M, update=False, tz_local="Europe/Madrid",
                        validate=True, heatwave=None):
    """End to end for one area (e.g. a municipality): cached MODIS years, a
    1 km model per pass (:func:`pass_models`), its season products of ``year``
    and their sharpening onto the grid of ``like`` (the surface-indicators
    raster), with ``model_raster`` (the :mod:`~hypercadaster_ES.lst_model`
    products on that grid), ``geoms`` (the area's building footprints, in
    ``crs``) and ``area`` (its polygon, in ``crs``; see
    :func:`hypercadaster_ES.utils.municipality_area`). ``heatwave``: as
    :func:`hypercadaster_ES.lst_model.lst_model_for_area`'s.

    Returns ``{rs_dir}/{name}_{year}_m{..}_lstfusion.tif`` (bands
    :data:`PRODUCT_BANDS`, °C); its tags hold, per time of day, the pass time,
    the 1 km model's validation and each product's sharpening regression.
    """
    from shapely.geometry import box
    from rasterio import features
    from hypercadaster_ES import remote_sensing as rs
    m0, m1 = int(months[0]), int(months[1])
    out = f"{rs_dir}/{name}_{year}_m{m0:02d}-{m1:02d}_lstfusion.tif"
    if (os.path.exists(out) and not update and lm.same_grid(out, like)
            and lm._heatwave_current(out, heatwave)):
        return out
    years = lm.resolve_training_years(training_years, last_year=max(int(year), dt.date.today().year - 1)
                                      if isinstance(training_years, int) else None)
    fine = rs.read_surface_indicators(like)
    shape, ftr = fine["bands"]["ndvi"].shape, fine["transform"]
    # The fine grid's extent plus one MODIS cell, so its edge cells are whole.
    left, bottom, right, top = rasterio.transform.array_bounds(*shape, ftr)
    aoi = box(left - MODIS_RESOLUTION, bottom - MODIS_RESOLUTION,
              right + MODIS_RESOLUTION, top + MODIS_RESOLUTION)

    stack = modis_stack(aoi, crs, sorted(set(years) | {int(year)}), rs_dir, f"{name}_modis_lst",
                        update=update)
    wx = lm.area_weather(era5_dir, aoi, crs, sorted(set(years) | {int(year)}), tz_local=tz_local)
    models = pass_models(stack, wx, validate=validate)
    hw = lm.heatwave_weather(aoi, crs, year, heatwave, tz_local=tz_local)
    if not models:
        raise ValueError("Not enough MODIS observations for any pass.")

    # Fine predictors on the surface-indicators grid.
    predictors = {}
    if model_raster is not None and os.path.exists(model_raster):
        mr = rs.read_surface_indicators(model_raster)
        if "lst_model_season" in mr["bands"] and mr["bands"]["lst_model_season"].shape == shape:
            predictors["lst_overpass"] = mr["bands"]["lst_model_season"]
    predictors["ndvi"] = rs._disk_means({"bands": {"ndvi": fine["bands"]["ndvi"]},
                                         "transform": ftr}, smoothing_m)["ndvi"]
    if geoms is not None:
        predictors["built_fraction"] = built_fraction(geoms, ftr, shape, smoothing_m)
    mask = None
    if area is not None and not area.is_empty:
        mask = features.rasterize([(area, 1)], out_shape=shape, transform=ftr,
                                  fill=0, dtype="uint8").astype(bool)
    sharpener = Sharpener(predictors, ftr, fine["crs"], stack["transform"],
                          stack["lst"].shape[1:], area=mask)

    bands, info = {}, {"training_years": years, "modis_cells": int(np.prod(stack["lst"].shape[1:])),
                       "fit_cells": int(sharpener.fit_cells.sum()),
                       "smoothing_m": smoothing_m, "times": {}}
    if validate and "lst_overpass" in predictors:
        info["daytime_degrade_test"] = sharpener.degrade_test(
            predictors["lst_overpass"], [k for k in predictors if k != "lst_overpass"])
    for tname, pm in models.items():
        coarse, pinfo = lm.season_products(pm["model"], wx, year, months,
                                           overpass=pm["overpass"], tz_local=tz_local,
                                           heatwave_df=hw)
        info["heatwave_source"] = pinfo["heatwave_source"]
        tinfo = {"pass": " ".join(TIMES[tname]), "overpass_utc": str(pm["overpass"]),
                 "local_time": _local_clock(pm["overpass"], year, months, tz_local),
                 "dates": pm["dates"], "dropped_dates": pm["dropped"],
                 "heatwave_days": pinfo["heatwave_days"], "hottest_day": pinfo["hottest_day"],
                 "hottest_air_temperature": pinfo["hottest_air_temperature"], "sharpening": {}}
        if pm["cv"] is not None:
            tinfo["cross_validation_1km"] = {k: v for k, v in pm["cv"].items()
                                             if k in ("summer", "n_pixels", "n_dates")}
        for p in PRODUCTS:
            bands[f"lst_{tname}_{p}"], tinfo["sharpening"][p] = sharpener.apply(coarse[f"lst_model_{p}"])
        info["times"][tname] = tinfo
        cv = tinfo.get("cross_validation_1km", {}).get("summer", {})
        sh = tinfo["sharpening"]["season"]
        utils.log_detail(
            f"LST fusion {name}: {tname} ({tinfo['local_time']} local, {pm['dates']} dates): "
            + (f"1 km LODO RMSE {cv['model']['rmse']:.2f} °C (composite "
               f"{cv['composite'].get('rmse', float('nan')):.2f}); " if cv.get("model", {}).get("n") else "")
            + (f"sharpened with {'+'.join(sh['predictors'])}, R² {sh['r2_loo']:.2f}"
               if sh["predictors"] else "not sharpened (no predictor helps)"))

    names = list(bands)
    arr = np.stack([bands[n].astype("float32") for n in names])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = f"{out}.part"
    with rasterio.open(tmp, "w", driver="GTiff", height=shape[0], width=shape[1], count=len(names),
                       dtype="float32", crs=fine["crs"], transform=ftr, nodata=np.nan,
                       compress="deflate", tiled=True) as dst:
        dst.write(arr)
        for i, n in enumerate(names, start=1):
            dst.set_band_description(i, n)
        dst.update_tags(**{k: json.dumps(v) if isinstance(v, (dict, list)) else str(v)
                           for k, v in info.items()},
                        # NaN outside the municipality on purpose: not to be gap-filled.
                        gap_fill="false" if mask is not None else "true")
    os.replace(tmp, out)
    return out
