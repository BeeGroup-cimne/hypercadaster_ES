# -*- coding: utf-8 -*-
"""ERA5-Land aligned to weather stations: residual kriging of the daily
maximum and minimum temperature.

ERA5-Land's day is too flat (afternoons too cool, nights too warm: ~±1.5 K in
Catalonia) and its 9 km cells miss what a station sees. Where stations exist,
:func:`hypercadaster_ES.weather.join_weather` uses them in two layers
(docs/microclimate.md §6):

Only the stations of the area of analysis are used (the bbox, or the
buildings' extent, widened by :data:`AREA_MARGIN_KM`), not the whole network.

1. **Regional, day by day** (:func:`fit_daily`, :func:`daily_at`). Each day, the
   error of the modelled daily max / min at every station (the model with its
   elevation, sea and city corrections, at the station's position and height)
   is split into the network's mean error of that day and each station's
   anomaly from it. The anomalies are kriged (simple kriging, exponential
   variogram fitted on the year, :func:`fit_variogram`; its nugget, the part a
   single station does not share with its neighbours, smooths them) to the
   ERA5-Land grid points, and each point's day is stretched so that its
   minimum moves by the minimum's correction and its maximum by the maximum's
   (:func:`stretch`). Far from the stations the correction is the day's
   network mean: the flat-day bias is removed everywhere.
2. **Local, near each station** (:func:`local_offsets`). What the station still
   differs by after (1), on average over the year (a dense street canyon, a
   valley floor), is added to the buildings around it, fading over
   :data:`LOCAL_RANGE_M`.

Networks: the Servei Meteorològic de Catalunya's XEMA (no key) and AEMET
OpenData (``AEMET_API_KEY``), via :mod:`hypercadaster_ES.validation`
(:func:`load_observations`).
"""
import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hypercadaster_ES import utils

#: Exponential-variogram ranges tried (km).
VARIOGRAM_RANGES_KM = tuple(np.geomspace(2.0, 300.0, 40))
#: Margin around the area of analysis (bbox or buildings' extent) whose
#: stations are used (km): the area's own stations, and those just outside so
#: its edges are not extrapolated.
AREA_MARGIN_KM = 10.0
#: Distance over which a station's remaining local offset fades (m).
LOCAL_RANGE_M = 1500.0
#: Share of a station's local offset that is noise (keeps the kriging stable
#: when two stations nearly coincide).
LOCAL_NUGGET_SHARE = 0.05
#: A station-day error beyond this (K) is a sensor or data problem, not weather.
MAX_DAILY_ERROR_K = 10.0
#: Stations a day needs for its own network mean (else the month's median).
MIN_STATIONS_PER_DAY = 5
#: Days of the year a station needs to take part.
MIN_STATION_DAYS = 180
#: Catalonia (XEMA's coverage), WGS84 [min_lon, min_lat, max_lon, max_lat].
CATALONIA_BOUNDS = (0.1, 40.5, 3.4, 42.9)


#: Daily columns kept from the networks: max / min air temperature (°C), and
#: the means of :mod:`hypercadaster_ES.station_factors` where measured.
DAILY_COLUMNS = ("tmax", "tmin", "wind", "td", "rh", "prec", "ghi")


@dataclass
class StationObservations:
    """Stations and their daily max / min air temperature.

    ``stations``: GeoDataFrame (EPSG:4326) with ``station`` (unique id),
    ``source``, ``altitud`` (m). ``daily``: DataFrame with ``station``,
    ``fecha`` (UTC day), ``tmax``, ``tmin`` (°C) and, when loaded with
    ``means``, ``wind`` (m/s), ``td`` (°C), ``rh`` (%), ``prec`` (mm), ``ghi``
    (kWh/m²)."""
    stations: "object"
    daily: pd.DataFrame

    def subset(self, ids):
        """The same observations restricted to the stations ``ids``."""
        ids = set(ids)
        st = self.stations[self.stations["station"].isin(ids)].reset_index(drop=True)
        return StationObservations(st, self.daily[self.daily["station"].isin(ids)])

    def __len__(self):
        return len(self.stations)


def area_stations(stations, area, margin_km=None):
    """Mask of the ``stations`` (EPSG:4326 points) within ``margin_km`` (default
    :data:`AREA_MARGIN_KM`) of the area of analysis ``area`` (WGS84
    ``[min_lon, min_lat, max_lon, max_lat]``)."""
    margin_km = AREA_MARGIN_KM if margin_km is None else float(margin_km)
    lon_lo, lat_lo, lon_hi, lat_hi = (float(v) for v in area)
    dlat = margin_km / 111.0
    dlon = margin_km / (111.0 * max(np.cos(np.radians(0.5 * (lat_lo + lat_hi))), 0.1))
    y, x = stations.geometry.y, stations.geometry.x
    return ((y >= lat_lo - dlat) & (y <= lat_hi + dlat)
            & (x >= lon_lo - dlon) & (x <= lon_hi + dlon)).to_numpy()


def _intersects(bounds, other):
    return not (bounds[2] < other[0] or bounds[0] > other[2]
                or bounds[3] < other[1] or bounds[1] > other[3])


def load_observations(wd, years, bounds=None, source="auto", key=None, means=True):
    """The station observations of ``years`` for an area.

    Parameters
    ----------
    wd : str
        Working directory (station caches under ``{wd}/weather/{source}``).
    years : sequence[int]
        Calendar years.
    bounds : sequence[float], optional
        WGS84 ``[min_lon, min_lat, max_lon, max_lat]`` of the area, to decide
        which networks apply (XEMA only covers Catalonia).
    source : {"auto", "xema", "aemet"} or a sequence of them, default "auto"
        ``"auto"``: XEMA where the area touches Catalonia, plus AEMET when
        ``AEMET_API_KEY`` is set.
    means : bool, default True
        Also the daily means of wind, humidity (dew point), precipitation and
        irradiance (:mod:`hypercadaster_ES.station_factors`).

    Returns
    -------
    StationObservations or None
        ``None`` (logged) when no network could be read.
    """
    import geopandas as gpd
    from hypercadaster_ES import validation
    if source == "auto":
        sources = []
        if bounds is None or _intersects(list(bounds), CATALONIA_BOUNDS):
            sources.append("xema")
        if key or os.environ.get("AEMET_API_KEY", "").strip():
            sources.append("aemet")
    else:
        sources = [source] if isinstance(source, str) else list(source)
    stations, daily = [], []
    for src in sources:
        try:
            st = validation.station_inventory(wd, src, key=key)
            d = pd.concat([validation.station_daily(wd, src, int(y), key=key, means=means)
                       for y in years], ignore_index=True)
        except Exception as e:  # noqa: BLE001 - a network is an extra
            utils.log_detail(f"station correction: {src} unavailable ({type(e).__name__}: {e})")
            continue
        st = st.assign(station=src + ":" + st["indicativo"].astype(str), source=src)
        d = d.assign(station=src + ":" + d["indicativo"].astype(str))
        stations.append(st[["station", "source", "nombre", "altitud", "geometry"]])
        daily.append(d[["station", "fecha"] + [c for c in DAILY_COLUMNS if c in d.columns]])
    if not stations:
        return None
    st = gpd.GeoDataFrame(pd.concat(stations, ignore_index=True), crs="EPSG:4326")
    return StationObservations(st, pd.concat(daily, ignore_index=True))


# --------------------------------------------------------------------------- #
# Kriging
# --------------------------------------------------------------------------- #
def _distances(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))


def fit_variogram(xy, eps, ranges_km=VARIOGRAM_RANGES_KM, n_bins=15):
    """Exponential variogram ``nugget + psill·(1 − exp(−h / range))`` of daily
    anomalies ``eps`` (stations × days, NaN where missing) at ``xy`` (m),
    pooled over the days.

    Returns ``{"nugget", "psill", "range_m", "pairs"}`` (``psill`` 0: no
    spatial structure)."""
    from scipy.optimize import nnls
    s = len(xy)
    var = float(np.nanmean(eps ** 2)) if np.isfinite(eps).any() else 0.0
    if s < 3:
        return {"nugget": var, "psill": 0.0, "range_m": 1.0, "pairs": 0}
    i, j = np.triu_indices(s, 1)
    h = np.sqrt(((xy[i] - xy[j]) ** 2).sum(axis=1))
    with np.errstate(invalid="ignore"):
        g = 0.5 * np.nanmean((eps[i] - eps[j]) ** 2, axis=1)
    ok = np.isfinite(g) & (h > 0)
    h, g = h[ok], g[ok]
    if len(h) < n_bins:
        return {"nugget": var, "psill": 0.0, "range_m": 1.0, "pairs": int(len(h))}
    edges = np.unique(np.quantile(h, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, len(edges) - 2)
    cnt = np.bincount(b, minlength=len(edges) - 1)
    keep = cnt > 0
    hb = np.bincount(b, weights=h, minlength=len(cnt))[keep] / cnt[keep]
    gb = np.bincount(b, weights=g, minlength=len(cnt))[keep] / cnt[keep]
    w = np.sqrt(cnt[keep])
    best = None
    for a in np.asarray(ranges_km, float) * 1000.0:
        A = np.column_stack([np.ones_like(hb), 1.0 - np.exp(-hb / a)]) * w[:, None]
        coef, res = nnls(A, gb * w)
        if best is None or res < best[0]:
            best = (res, coef, a)
    _, (c0, c1), a = best
    return {"nugget": float(c0), "psill": float(c1), "range_m": float(a), "pairs": int(len(h))}


def kriging_weights(xy_st, xy_t, nugget, psill, range_m):
    """Simple-kriging weights (targets × stations) of a zero-mean field with an
    exponential covariance; the nugget is treated as noise (no jump at the
    stations)."""
    if psill <= 0 or len(xy_st) == 0:
        return np.zeros((len(xy_t), len(xy_st)))
    C = psill * np.exp(-_distances(xy_st, xy_st) / range_m)
    C[np.diag_indices_from(C)] += nugget + 1e-9 * (psill + nugget)
    c = psill * np.exp(-_distances(xy_t, xy_st) / range_m)
    return np.linalg.solve(C, c.T).T


@dataclass
class DailyFit:
    """The fitted daily correction of a year (:func:`fit_daily`)."""
    xy: np.ndarray            # stations (m)
    mu_x: np.ndarray          # network mean error of the daily max, per day
    mu_n: np.ndarray          # ... of the daily min
    eps_x: np.ndarray         # stations × days anomalies (0 where missing)
    eps_n: np.ndarray
    vg_x: dict
    vg_n: dict


def _network_mean(r, months, min_stations):
    # A small network: half its stations make a day's own mean.
    min_stations = max(1, min(int(min_stations), int(np.ceil(len(r) / 2))))
    n = np.isfinite(r).sum(axis=0)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmedian(r, axis=0)
        for m in np.unique(months):
            sel = months == m
            fill = np.nanmedian(r[:, sel]) if np.isfinite(r[:, sel]).any() else 0.0
            mu[sel & (n < min_stations)] = fill
    return np.nan_to_num(mu)


def fit_daily(xy, rx, rn, months, min_stations=MIN_STATIONS_PER_DAY,
              max_error=MAX_DAILY_ERROR_K):
    """The daily correction from the stations' errors (observed − modelled)
    of the daily max ``rx`` and min ``rn`` (stations × days, NaN where
    missing): the network's mean error of each day (median; the month's when
    fewer than ``min_stations``, or half the stations, report) plus the stations' anomalies from it,
    with their variograms. Errors beyond ``max_error`` K are dropped."""
    rx = np.where(np.abs(rx) <= max_error, rx, np.nan)
    rn = np.where(np.abs(rn) <= max_error, rn, np.nan)
    mu_x, mu_n = _network_mean(rx, months, min_stations), _network_mean(rn, months, min_stations)
    ex, en = rx - mu_x, rn - mu_n
    vg_x, vg_n = fit_variogram(xy, ex), fit_variogram(xy, en)
    return DailyFit(xy, mu_x, mu_n, np.nan_to_num(ex), np.nan_to_num(en), vg_x, vg_n)


def daily_at(fit, xy_t):
    """The corrections of the daily max and min (targets × days, K) at
    ``xy_t`` (m)."""
    wx = kriging_weights(fit.xy, xy_t, fit.vg_x["nugget"], fit.vg_x["psill"], fit.vg_x["range_m"])
    wn = kriging_weights(fit.xy, xy_t, fit.vg_n["nugget"], fit.vg_n["psill"], fit.vg_n["range_m"])
    return fit.mu_x + wx @ fit.eps_x, fit.mu_n + wn @ fit.eps_n


def local_offsets(xy_st, dx, dn, xy_t, range_m=LOCAL_RANGE_M, nugget_share=LOCAL_NUGGET_SHARE):
    """The stations' remaining offsets of the daily max ``dx`` and min ``dn``
    (K, one per station) at ``xy_t`` (m): simple kriging of a zero-mean field
    with an exponential covariance of ``range_m``, so a target on a station
    gets (almost) its offset and one a few ranges away none."""
    ok = np.isfinite(dx) & np.isfinite(dn)
    if not ok.any() or range_m <= 0:
        return np.zeros(len(xy_t)), np.zeros(len(xy_t))
    out_x, out_n = np.zeros(len(xy_t)), np.zeros(len(xy_t))
    for a in range(0, len(xy_t), 50_000):
        w = kriging_weights(xy_st[ok], xy_t[a:a + 50_000], nugget_share, 1.0 - nugget_share, range_m)
        out_x[a:a + 50_000], out_n[a:a + 50_000] = w @ dx[ok], w @ dn[ok]
    return out_x, out_n


# --------------------------------------------------------------------------- #
# Days of a series
# --------------------------------------------------------------------------- #
def day_index(times):
    """UTC days of a sorted hourly series: ``(days, starts, counts)``."""
    t = pd.DatetimeIndex(times)
    if t.tz is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    d = t.values.astype("datetime64[D]")
    return np.unique(d, return_index=True, return_counts=True)


def daily_extremes(T, starts):
    """Daily max and min of ``T`` (``(..., hours)``, days starting at ``starts``)."""
    return np.maximum.reduceat(T, starts, axis=-1), np.minimum.reduceat(T, starts, axis=-1)


def day_position(T, starts, counts, min_range=0.5):
    """Where each hour sits in its day's range: 0 at the minimum, 1 at the
    maximum (0.5 on days flatter than ``min_range`` K)."""
    tx, tn = daily_extremes(T, starts)
    R = np.repeat(tx - tn, counts)
    lo = np.repeat(tn, counts)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(R >= min_range, (T - lo) / R, 0.5)
    return np.clip(np.nan_to_num(w, nan=0.5), 0.0, 1.0)


def stretch(T, starts, counts, cx, cn):
    """``T`` with each day's maximum moved by ``cx`` and minimum by ``cn``
    (one per day), the hours in between in proportion
    (:func:`day_position`)."""
    w = day_position(T, starts, counts)
    return T + np.repeat(cn, counts) + np.repeat(cx - cn, counts) * w
