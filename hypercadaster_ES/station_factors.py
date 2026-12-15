# -*- coding: utf-8 -*-
"""ERA5-Land wind, humidity, precipitation and irradiance aligned to weather
stations, month by month.

:mod:`hypercadaster_ES.station_correction` aligns the air temperature day by
day. The other variables a station measures are aligned by month, as a field
over the area (docs/microclimate.md §6):

- **wind speed** (10 m), **global irradiance** (GHI) and **precipitation**: a
  multiplicative factor, ``obs / model`` of the month's sums at each station;
- **humidity**: an offset of the dew point, ``obs - model`` of the month's
  daily dew points (each from the day's mean temperature and relative
  humidity, the station's and the model's alike), the relative humidity
  following.

At each station and month with enough paired days (:data:`MIN_COVERAGE`) the
factor (as its logarithm) or offset is split into the network's median of that
month and the station's anomaly from it; sensors farther than
:data:`QC_ROBUST_SD` robust deviations from the network are left out. At any
point the month's value is the median plus the stations' anomalies weighted by
``exp(-d / SCALE_KM)``, beside a weight :data:`MEDIAN_WEIGHT` for the median
itself, so it fades to the network's median away from the stations
(:class:`FactorField`). The hours keep ERA5-Land's timing: clouds, rain and
gusts stay where ERA5-Land has them, at the stations' level.

Only the stations of the area of analysis are used, as for the temperature.
The irradiance comes from XEMA's pyranometers (Catalonia; AEMET publishes no
irradiation history); wind, humidity and precipitation from XEMA and AEMET.
"""
import datetime as dt

import numpy as np
import pandas as pd

#: Variable -> how it is aligned: ``column`` of the ERA5-Land frame, ``kind``
#: (``ratio`` multiplies it, ``offset`` adds to it), the station column
#: (``obs``) and the reasonable range of a station's month (outside: a sensor
#: problem, or a month too dry to compare).
VARIABLES = {
    "wind": {"column": "windSpeed", "kind": "ratio", "obs": "wind", "limits": (0.2, 5.0),
             "min_model": 0.5, "label": "wind speed"},
    "ghi": {"column": "GHI", "kind": "ratio", "obs": "ghi", "limits": (0.6, 1.6),
            "min_model": 0.5, "label": "irradiance"},
    "precipitation": {"column": "totalPrecipitation", "kind": "ratio", "obs": "prec",
                      "limits": (0.1, 10.0), "min_model": 0.2, "min_sum": 10.0,
                      "label": "precipitation"},
    "dew_point": {"column": "dewAirTemperature", "kind": "offset", "obs": "td",
                  "limits": (-10.0, 10.0), "label": "dew point"},
}
#: Distance over which a station's anomaly fades (km).
SCALE_KM = 10.0
#: Weight of the network's median beside the stations' (a station at
#: SCALE_KM counts as much as the median).
MEDIAN_WEIGHT = float(np.exp(-1.0))
#: Share of a month's days a station needs (paired with the model).
MIN_COVERAGE = 0.85
#: Stations a month needs for a correction.
MIN_STATIONS = 3
#: A station-month farther than this from the network (robust SDs) is left out.
QC_ROBUST_SD = 4.0
#: Change of the dew point with height (K per km), as the weather layer's.
DEW_POINT_LAPSE_RATE_K_PER_KM = -2.0


def _km(lat0, lon0, lat, lon):
    lat0, lon0 = np.radians(np.asarray(lat0, float)), np.radians(np.asarray(lon0, float))
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    a = (np.sin((lat - lat0[..., None]) / 2) ** 2
         + np.cos(lat0[..., None]) * np.cos(lat) * np.sin((lon - lon0[..., None]) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class FactorField:
    """The monthly factors (``ratio``) or offsets (``offset``) of the
    variables at any point (:meth:`at`). ``months[var]``: per month (1-12),
    ``None`` (no correction) or ``(median, lats, lons, anomalies)``."""

    def __init__(self, months, info):
        self.months = months
        self.info = info

    def __bool__(self):
        return any(v is not None for m in self.months.values() for v in m.values())

    def at(self, lats, lons):
        """``{variable: (n, 12) array}`` at the points: the factor (1 where no
        correction) or offset (0)."""
        lats, lons = np.atleast_1d(np.asarray(lats, float)), np.atleast_1d(np.asarray(lons, float))
        out = {}
        for var, months in self.months.items():
            kind = VARIABLES[var]["kind"]
            arr = np.zeros((len(lats), 12))
            for m, f in months.items():
                if f is None:
                    continue
                med, sl, so, an = f
                w = np.exp(-_km(lats, lons, sl, so) / SCALE_KM)
                arr[:, m - 1] = med + (w * an).sum(axis=1) / (MEDIAN_WEIGHT + w.sum(axis=1))
            out[var] = np.exp(arr) if kind == "ratio" else arr
        return out

    def note(self):
        """One line for the weather log."""
        parts = []
        for var, i in self.info.items():
            if not i.get("stations"):
                continue
            unit = "" if VARIABLES[var]["kind"] == "ratio" else " K"
            med = (f"x{i['median']:.2f}" if VARIABLES[var]["kind"] == "ratio"
                   else f"{i['median']:+.1f}{unit}")
            parts.append(f"{VARIABLES[var]['label']} {med} ({i['stations']} stations; monthly "
                         f"error at the stations, left out, {i['loo_before']:.1f} -> "
                         f"{i['loo_after']:.1f}{' %' if not unit else unit})")
        return "monthly " + ", ".join(parts) if parts else ""


def model_daily(df, lats, lons, z_station=None, z_cells=None, tz=None):
    """The model's daily values at the stations (``lats``/``lons``), bilinear
    between the grid points of ``df`` (a transformed ERA5-Land frame):
    ``{column: (n_stations, n_days)}`` for ``wind`` (mean, m/s), ``ghi``
    (kWh/m²), ``prec`` (mm), ``td`` (dew point of the day's mean temperature
    and humidity, °C, brought to the station's height with
    ``z_station`` / ``z_cells``), and the days (UTC, of the hour ending at
    each stamp)."""
    import polars as pl
    d = (df.select(pl.col("latitude").round(1).alias("la"), pl.col("longitude").round(1).alias("lo"),
                   (pl.col("time") - pl.duration(minutes=30)).dt.date().alias("day"),
                   "windSpeed", "GHI", "totalPrecipitation", "airTemperature", "relativeHumidity")
           .group_by("la", "lo", "day")
           .agg(pl.col("windSpeed").mean().alias("wind"),
                (pl.col("GHI").sum() / 1000.0).alias("ghi"),
                pl.col("totalPrecipitation").sum().alias("prec"),
                pl.col("airTemperature").mean().alias("t"),
                pl.col("relativeHumidity").mean().alias("rh"),
                pl.len().alias("n"))
           .filter(pl.col("n") >= 20)
           .to_pandas())
    days = np.array(sorted(d["day"].unique()), dtype="datetime64[D]")
    cells = d[["la", "lo"]].drop_duplicates().reset_index(drop=True)
    key = {(round(a, 1), round(b, 1)): i for i, (a, b) in enumerate(zip(cells["la"], cells["lo"]))}
    from hypercadaster_ES.validation import dew_point
    d["td"] = dew_point(d["t"], d["rh"])
    cube = {}
    di = np.searchsorted(days, d["day"].to_numpy(dtype="datetime64[D]"))
    ci = np.array([key[(round(a, 1), round(b, 1))] for a, b in zip(d["la"], d["lo"])])
    for c in ("wind", "ghi", "prec", "td"):
        a = np.full((len(cells), len(days)), np.nan)
        a[ci, di] = d[c].to_numpy(float)
        cube[c] = a
    out = {c: np.full((len(lats), len(days)), np.nan) for c in cube}
    zc = np.full(len(lats), np.nan)
    cla, clo = cells["la"].to_numpy(float), cells["lo"].to_numpy(float)
    for s, (la, lo) in enumerate(zip(lats, lons)):
        i0, j0 = int(np.floor(round(la * 10, 6))), int(np.floor(round(lo * 10, 6)))
        fy, fx = la * 10 - i0, lo * 10 - j0
        ks, ws = [], []
        for di_, dj, w in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                           (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
            k = key.get((round((i0 + di_) / 10, 1), round((j0 + dj) / 10, 1)))
            if k is not None and w > 0:
                ks.append(k)
                ws.append(w)
        if not ks:
            dist = _km(np.array([la]), np.array([lo]), cla, clo)[0]
            ks, ws = [int(np.argmin(dist))], [1.0]
        ws = np.asarray(ws) / np.sum(ws)
        for c in cube:
            out[c][s] = np.einsum("k,kd->d", ws, cube[c][ks])
        if z_cells is not None:
            zc[s] = float(np.sum(ws * np.array([z_cells.get((round(cla[k], 1), round(clo[k], 1)),
                                                            np.nan) for k in ks])))
    if z_station is not None and z_cells is not None:
        dz = np.nan_to_num(np.asarray(z_station, float) - zc)
        out["td"] = out["td"] + DEW_POINT_LAPSE_RATE_K_PER_KM * dz[:, None] / 1000.0
    return out, days


def station_months(obs_daily, model, days, var):
    """Per station (rows) and month (12 columns) the factor (``ratio``, as
    ``log(obs / model)`` of the month's sums) or offset (``offset``, mean
    ``obs - model``) of ``var``, NaN without :data:`MIN_COVERAGE` of the
    month's days paired or outside the variable's limits."""
    spec = VARIABLES[var]
    obs, mod = obs_daily, model
    ok = np.isfinite(obs) & np.isfinite(mod)
    month = (days.astype("datetime64[M]").astype(int) % 12) + 1
    n_days = np.array([np.sum(month == m) for m in range(1, 13)])
    out = np.full((obs.shape[0], 12), np.nan)
    for m in range(1, 13):
        cols = month == m
        if not cols.any():
            continue
        okm = ok[:, cols]
        # A month of the series not yet complete (the current year) counts
        # by the days it has.
        full_month = pd.Timestamp(str(days[cols][0])).days_in_month
        cover = okm.sum(axis=1) / max(min(full_month, n_days[m - 1]), 1)
        o = np.where(okm, obs[:, cols], 0.0)
        p = np.where(okm, mod[:, cols], 0.0)
        if spec["kind"] == "ratio":
            so, sp = o.sum(axis=1), p.sum(axis=1)
            n = np.maximum(okm.sum(axis=1), 1)
            good = (cover >= MIN_COVERAGE) & (sp / n >= spec.get("min_model", 0.0)) \
                & (sp >= spec.get("min_sum", 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                r = so / sp
            lo, hi = spec["limits"]
            good &= (r >= lo) & (r <= hi)
            out[good, m - 1] = np.log(r[good])
        else:
            n = np.maximum(okm.sum(axis=1), 1)
            off = (o - p).sum(axis=1) / n
            lo, hi = spec["limits"]
            good = (cover >= MIN_COVERAGE) & (off >= lo) & (off <= hi)
            out[good, m - 1] = off[good]
    return out


def _qc(v):
    """``v`` (stations) without the ones beyond :data:`QC_ROBUST_SD` robust
    deviations from the median."""
    ok = np.isfinite(v)
    if ok.sum() < MIN_STATIONS:
        return ok
    med = np.median(v[ok])
    sd = 1.4826 * np.median(np.abs(v[ok] - med))
    if sd > 0:
        ok &= np.abs(v - med) <= QC_ROBUST_SD * sd
    return ok


def _month_field(v, lats, lons):
    ok = _qc(v)
    if ok.sum() < MIN_STATIONS:
        return None
    med = float(np.median(v[ok]))
    return med, lats[ok], lons[ok], v[ok] - med


def _loo(values, lats, lons, kind):
    """Median absolute error of the stations' months predicted without them:
    by nothing (the raw model) and by the field of the others (% of the
    month's sum for a ratio, K for an offset)."""
    before, after = [], []
    for m in range(12):
        v = values[:, m]
        ok = _qc(v)
        idx = np.flatnonzero(ok)
        if len(idx) < MIN_STATIONS + 1:
            continue
        for i in idx:
            rest = idx[idx != i]
            med = np.median(v[rest])
            w = np.exp(-_km(np.array([lats[i]]), np.array([lons[i]]), lats[rest], lons[rest])[0]
                       / SCALE_KM)
            pred = med + (w * (v[rest] - med)).sum() / (MEDIAN_WEIGHT + w.sum())
            if kind == "ratio":
                before.append(abs(np.exp(v[i]) - 1) * 100)
                after.append(abs(np.exp(v[i] - pred) - 1) * 100)
            else:
                before.append(abs(v[i]))
                after.append(abs(v[i] - pred))
    if not before:
        return np.nan, np.nan
    return float(np.median(before)), float(np.median(after))


def fit_factors(df, obs, area, *, margin_km=None, dem_dir=None, variables=None):
    """The :class:`FactorField` of a year from ``df`` (the transformed
    ERA5-Land frame of the year, the grid) and ``obs``
    (:class:`hypercadaster_ES.station_correction.StationObservations` with
    the daily means) of the stations of ``area`` (WGS84 bbox, widened by
    ``margin_km``). ``None`` when no variable has enough stations."""
    from hypercadaster_ES import station_correction as sc
    variables = list(variables or VARIABLES)
    st = obs.stations[sc.area_stations(obs.stations, area, margin_km)].reset_index(drop=True)
    if st.empty:
        return None
    lats, lons = st.geometry.y.to_numpy(), st.geometry.x.to_numpy()
    z_cells = None
    if dem_dir:
        from hypercadaster_ES import weather
        import polars as pl
        cells = df.select(pl.col("latitude").round(1), pl.col("longitude").round(1)).unique()
        zs = weather.grid_point_elevations(dem_dir, cells["latitude"].to_numpy(),
                                           cells["longitude"].to_numpy())
        z_cells = {(round(a, 1), round(b, 1)): float(z)
                   for a, b, z in zip(cells["latitude"], cells["longitude"], zs)}
    model, days = model_daily(df, lats, lons, z_station=st["altitud"].to_numpy(float),
                              z_cells=z_cells)
    d = obs.daily[obs.daily["station"].isin(st["station"])].copy()
    d["fecha"] = pd.to_datetime(d["fecha"]).values.astype("datetime64[D]")
    months, info = {}, {}
    for var in variables:
        spec = VARIABLES[var]
        col = spec["obs"]
        if col not in d.columns or d[col].notna().sum() == 0:
            continue
        o = d.pivot_table(index="station", columns="fecha", values=col).reindex(
            index=st["station"], columns=days).to_numpy(float)
        vals = station_months(o, model[col], days, var)
        fields = {m: _month_field(vals[:, m - 1], lats, lons) for m in range(1, 13)}
        if all(f is None for f in fields.values()):
            continue
        months[var] = fields
        used = np.isfinite(vals).any(axis=1)
        meds = [f[0] for f in fields.values() if f is not None]
        b, a = _loo(vals, lats, lons, spec["kind"])
        info[var] = {"stations": int(used.sum()),
                     "median": float(np.exp(np.median(meds)) if spec["kind"] == "ratio"
                                     else np.median(meds)),
                     "loo_before": b, "loo_after": a}
    if not months:
        return None
    return FactorField(months, info)


def apply_factors(base, factors):
    """``base`` (one grid point's hourly series, polars, sorted by time) with
    ``factors`` (``{variable: (12,) array}``, :meth:`FactorField.at` of that
    point) applied by the month of the hour ending at each stamp: wind, GHI
    (and its beam / diffuse parts) and precipitation multiplied, the dew point
    moved (kept at or below the air) and the relative humidity following."""
    import polars as pl
    from hypercadaster_ES.weather import offset_humidity
    if not factors:
        return base
    m = (base["time"] - dt.timedelta(minutes=30)).dt.month().to_numpy() - 1
    cols = []
    for var, f in factors.items():
        spec = VARIABLES[var]
        col = spec["column"]
        if col not in base.columns:
            continue
        v = np.asarray(f, float)[m]
        if spec["kind"] == "ratio":
            cols.append((pl.col(col) * pl.Series(v)).alias(col))
            if var == "ghi":
                cols += [(pl.col(c) * pl.Series(v)).alias(c) for c in ("DNI", "DHI")
                         if c in base.columns]
        elif var == "dew_point" and "airTemperature" in base.columns:
            t = base["airTemperature"].cast(pl.Float64).to_numpy()
            td0 = base[col].cast(pl.Float64).to_numpy()
            td = np.minimum(td0 + v, t)
            cols.append(pl.Series(col, td).fill_nan(None))
            if "relativeHumidity" in base.columns:
                rh0 = base["relativeHumidity"].cast(pl.Float64).to_numpy()
                with np.errstate(invalid="ignore"):
                    rh = offset_humidity(t, td0, rh0, np.zeros_like(t), td - td0)
                cols.append(pl.Series("relativeHumidity", rh).fill_nan(None))
    return base.with_columns(cols) if cols else base


