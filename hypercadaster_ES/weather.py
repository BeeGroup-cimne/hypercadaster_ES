# -*- coding: utf-8 -*-
import polars as pl
import sys
import pandas as pd
import numpy as np
import warnings
import pvlib
import os
import json
from tqdm import tqdm
import random
import functools as ft
import cdsapi
import xarray as xr
import datetime as dt
import zipfile
import shutil

from hypercadaster_ES import utils


def cleaning_pipe(df, lat=None, lon=None):
    """Clean a raw ERA5-Land frame: drop nulls, optionally filter to one cell,
    and rename CDS/GRIB variable codes to the library's canonical names.

    Parameters
    ----------
    df : polars.DataFrame
        Raw ERA5-Land records (CDS or GRIB column names).
    lat, lon : float, optional
        When given, keep only the cell whose rounded (0.1°) coordinates match.

    Returns
    -------
    polars.DataFrame
        Cleaned frame with ``valid_time`` renamed to ``time`` and variables
        renamed per :func:`ERA5Land_variables`.
    """
    df = df.drop_nulls()

    if lat is not None or lon is not None:
        df = df.filter(
            (pl.col("latitude").round(1) == round(lat, 1)) &
            (pl.col("longitude").round(1) == round(lon, 1))
        )
    elif lon is not None:
        df = df.filter(pl.col("longitude").round(1) == round(lon, 1))
    elif lat is not None:
        df = df.filter(pl.col("latitude").round(1) == round(lat, 1))

    df = df.drop(["time", "step", "number", "surface"], strict=False)  # Ignore errors

    renamed_columns = {**{'valid_time': 'time'},
                       **{x['CDSShortName']: x['name'] for x in ERA5Land_variables()},
                       **{x['CDSGribShortName']: x['name'] for x in ERA5Land_variables()}}
    renamed_columns_filtered = {k: v for k, v in renamed_columns.items() if k in df.columns}

    df = df.rename(renamed_columns_filtered)

    return df


def transformation_pipe(df, mode="averaged"):
    """Convert cleaned ERA5-Land variables to physical/engineering units.

    Derives wind speed/direction from the u/v components, converts temperatures
    from kelvin to Celsius, computes relative humidity from air and dew-point
    temperature, localises ``time`` to UTC, and (when ``mode == "averaged"``)
    applies temporal averaging to the instantaneous variables. Backfills
    ``surfacePressure`` with the ICAO standard sea-level value for older caches
    that predate that download field.

    ERA5-Land's radiation and precipitation stamped T are the hour **ending**
    at T. ``averaged`` makes every row describe that hour: the instantaneous
    variables (temperatures, humidity, wind speed) become ``(x(T-1h) + x(T)) /
    2`` and the sun (``sunElevation``, ``sunAzimuth`` and the DISC beam / sky
    split of the GHI) is taken at T - 30 min. ``instantaneous`` keeps them at T
    (the sun too).

    Parameters
    ----------
    df : polars.DataFrame
        Output of :func:`cleaning_pipe`.
    mode : {"averaged", "instantaneous"}, default "averaged"
        Whether to temporally average the instantaneous variables.

    Returns
    -------
    polars.DataFrame
        Transformed frame with ``windSpeed``, ``windDirection``,
        ``relativeHumidity`` and Celsius temperatures.
    """
    df = df.sort(["latitude", "longitude", "time"])

    # Surface pressure was added to the download list after some early caches
    # were created; if it is absent fall back to the ICAO standard-atmosphere
    # sea-level pressure so the solar-position/irradiance step still runs.
    if "surfacePressure" not in df.columns:
        df = df.with_columns(pl.lit(101325.0).alias("surfacePressure"))

    # Transform time
    df = df.with_columns(pl.col("time").dt.replace_time_zone("UTC"))  # Localize to UTC

    # Transform temperature, wind variables and humidity
    df = df.with_columns([
        np.sqrt(pl.col("windSpeedEast") ** 2 + pl.col("windSpeedNorth") ** 2)
        .alias("windSpeed"),
        ((np.degrees(np.arctan2(pl.col("windSpeedEast"), pl.col("windSpeedNorth")))) % 360)
        .alias("windDirection"),
        (pl.col("soilTemperature") - 273.15).alias("soilTemperature"),
        (pl.col("dewAirTemperature") - 273.15).alias("dewAirTemperature"),
        (pl.col("airTemperature") - 273.15).alias("airTemperature")
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = df.with_columns(
            pl.when(pl.col("airTemperature").is_null() | pl.col("dewAirTemperature").is_null())
            .then(None)
            .otherwise(
                (100 * (np.exp(17.67 * pl.col("dewAirTemperature") / (pl.col("dewAirTemperature") + 243.5)) /
                        np.exp(17.67 * pl.col("airTemperature") / (pl.col("airTemperature") + 243.5))))
            ).alias("relativeHumidity")
        )

    # Apply temporal averaging only if mode is "averaged": the hour ending at
    # the stamp, per grid point (its first hour keeps its own value).
    for var in AVERAGED_VARIABLES:
        if var in df.columns:
            if mode == "averaged":
                df = df.with_columns(
                    ((pl.col(var).shift(1) + pl.col(var)) / 2).over(["latitude", "longitude"])
                    .fill_null(pl.col(var))
                    .alias(f"{var}_avg")
                )
            else:
                df = df.with_columns(
                    pl.col(f"{var}").alias(f"{var}_avg")
                )

    # Transform GHI and total precipitation based on mode
    df = df.with_columns(
        pl.when(pl.col("time") == df.select(pl.col("time").min()).item())
        .then(0)
        .when(pl.col("time") == df.select(pl.col("time").max()).item())
        .then(0)
        .otherwise(pl.col("GHI") / 3600)
        .alias("GHI_avg")
    )
    df = df.with_columns(
        pl.when(pl.col("time") == df.select(pl.col("time").min()).item())
        .then(0)
        .otherwise(pl.col("totalPrecipitation") * 1000)
        .alias("totalPrecipitation_avg")
    )
    df = df.with_columns(
        pl.when(pl.col("GHI_avg") > 0.0)
        .then(pl.col("GHI_avg"))
        .otherwise(0.0)
        .alias("GHI_avg")
    )
    df = df.with_columns(
        pl.when(pl.col("totalPrecipitation_avg") > 0.0)
        .then(pl.col("totalPrecipitation_avg"))
        .otherwise(0.0)
        .alias("totalPrecipitation_avg")
    )

    # Add the weatherStation column
    df = df.with_columns(
        pl.format("{},{}", pl.col("latitude").round(1), pl.col("longitude").round(1)).alias("weatherStation")
    )

    # Drop and rename columns
    df = df.drop(["windSpeed", "soilTemperature", "dewAirTemperature", "airTemperature", "relativeHumidity", "GHI",
                  "totalPrecipitation"])
    rename_map = {col: col.replace("_avg", "") for col in df.columns if col.endswith("_avg")}
    df = df.rename(rename_map)

    return add_solar_columns(df, mode)


#: Instantaneous ERA5-Land variables that ``averaged`` mode averages over the
#: hour ending at the stamp.
AVERAGED_VARIABLES = ("windSpeed", "soilTemperature", "dewAirTemperature", "airTemperature",
                      "relativeHumidity")
#: Columns :func:`add_solar_columns` (re)computes.
SOLAR_COLUMNS = ("sunElevation", "sunAzimuth", "DNI", "DHI")


def add_solar_columns(df, mode="averaged"):
    """``sunElevation`` / ``sunAzimuth`` (°) and the DISC beam / sky split of
    ``GHI`` (``DNI``, ``DHI``, W/m²) of a transformed ERA5-Land frame, per grid
    point; the existing ones are replaced. ``averaged``: the sun at T - 30 min,
    the middle of the hour ending at T (as ERA5-Land's GHI); ``instantaneous``:
    at T."""
    shift = pd.Timedelta(minutes=-30 if mode == "averaged" else 0)
    df = df.drop([c for c in SOLAR_COLUMNS if c in df.columns])
    out = []
    for (la, lo), g in df.group_by(["latitude", "longitude"], maintain_order=True):
        g = g.sort("time")
        dfp = g.select("time", "GHI", "surfacePressure", "airTemperature").to_pandas()
        t = pd.DatetimeIndex(dfp["time"]) + shift
        sol = pvlib.location.Location(latitude=la, longitude=lo).get_solarposition(
            t, pressure=dfp["surfacePressure"].to_numpy(),
            temperature=dfp["airTemperature"].fillna(12.0).to_numpy())
        zen = sol["apparent_zenith"].to_numpy()
        ghi = dfp["GHI"].to_numpy(dtype=float)
        dni = pvlib.irradiance.disc(ghi=ghi, solar_zenith=zen, datetime_or_doy=t.dayofyear.to_numpy(),
                                    pressure=dfp["surfacePressure"].to_numpy())["dni"]
        rad = pvlib.irradiance.complete_irradiance(solar_zenith=zen, ghi=ghi,
                                                   dni=np.asarray(dni, float), dhi=None)
        out.append(g.with_columns(
            pl.Series("sunElevation", sol["elevation"].to_numpy(dtype=float)),
            pl.Series("sunAzimuth", sol["azimuth"].to_numpy(dtype=float)),
            pl.Series("DNI", np.asarray(rad["dni"], float)),
            pl.Series("DHI", np.asarray(rad["dhi"], float))))
    return pl.concat(out) if out else df


def _grid_bounds(lat_range, lon_range, pad_deg=0.0):
    """Province-scale bounding box for the ERA5-Land grid download/cache.

    Snaps the requested area OUTWARD to whole degrees (after an optional
    ``pad_deg``) so that (a) the download covers the whole area of interest with
    margin, and (b) the cache key is stable across municipalities that fall in
    the same degree tiles — a province-wide run resolves to a single shared file
    instead of re-downloading per municipality. Replaces the previous
    hard-coded Catalan region, so any Spanish province adapts automatically."""
    import math
    lat_lo = min(lat_range) - pad_deg
    lat_hi = max(lat_range) + pad_deg
    lon_lo = min(lon_range) - pad_deg
    lon_hi = max(lon_range) + pad_deg
    return {
        'lat_min': float(max(-90.0, math.floor(lat_lo))),
        'lat_max': float(min(90.0, math.ceil(lat_hi))),
        'lon_min': float(max(-180.0, math.floor(lon_lo))),
        'lon_max': float(min(180.0, math.ceil(lon_hi))),
    }


def _write_grid_bounds(file, bounds):
    """Record the whole-degree box a cached grid file holds (``.bounds.json``)."""
    with open(f"{file}.bounds.json", "w") as f:
        json.dump(bounds, f)


def _grid_cache_covers(file, lat_range, lon_range, tol=0.15):
    """Whether a cached grid file can serve the area: it records its
    whole-degree box (written since the ARD path fetched only the first
    area asked for), or its grid points reach the requested area's edges
    within ``tol`` degrees (an older file; a shore with no land point beyond
    it may make one gathered again once)."""
    if os.path.exists(f"{file}.bounds.json"):
        return True
    ext = pl.scan_parquet(file).select(
        pl.col("latitude").min().alias("la0"), pl.col("latitude").max().alias("la1"),
        pl.col("longitude").min().alias("lo0"), pl.col("longitude").max().alias("lo1")).collect().row(0)
    return (ext[0] <= min(lat_range) + tol and ext[1] >= max(lat_range) - tol
            and ext[2] <= min(lon_range) + tol and ext[3] >= max(lon_range) - tol)


def _cache_mode(df, n=400):
    """How a transformed ERA5-Land frame was made, from the sun position it
    stores: ``"instantaneous"`` (the sun at T), ``"averaged"`` (at T - 30 min,
    the hour ending at T) or ``"averaged_v1"`` (at T + 30 min: hypercadaster
    < 1.8's averaged mode, whose temperatures are ``(x(T) + x(T+1h)) / 2``)."""
    day = df.filter(pl.col("sunElevation") > 15)
    if day.is_empty():
        return None
    day = day.sample(min(n, day.height), seed=0)
    t = pd.DatetimeIndex(day["time"].to_pandas())
    errs = {}
    for name, minutes in (("instantaneous", 0), ("averaged", -30), ("averaged_v1", 30)):
        el = np.array([pvlib.solarposition.get_solarposition(
            pd.DatetimeIndex([ti + pd.Timedelta(minutes=minutes)]), la, lo)["elevation"].iloc[0]
            for ti, la, lo in zip(t, day["latitude"].to_list(), day["longitude"].to_list())])
        errs[name] = float(np.nanmean(np.abs(el - day["sunElevation"].to_numpy())))
    return min(errs, key=errs.get)


def _migrate_legacy_cache(legacy, stem):
    """Convert a cached frame of an older version (``legacy``, no mode in its
    name) to ``{stem}_{mode}.parquet``: an instantaneous one is renamed; one of
    the older averaged mode (``averaged_v1``, the hour starting at T) is
    shifted an hour later per grid point (``(x(T-1h) + x(T)) / 2`` is the old
    value of T - 1h) and its sun recomputed at T - 30 min. The bounds sidecar
    follows. Returns the new path (``None`` when the mode could not be told)."""
    df = pl.read_parquet(legacy)
    kind = _cache_mode(df)
    if kind is None:
        return None
    if kind == "averaged_v1":
        df = df.sort(["latitude", "longitude", "time"]).with_columns(
            [pl.col(v).shift(1).over(["latitude", "longitude"]).fill_null(pl.col(v)).alias(v)
             for v in AVERAGED_VARIABLES if v in df.columns])
        df = add_solar_columns(df, "averaged").sort(["latitude", "longitude", "time"])
        kind = "averaged"
    out = f"{stem}_{kind}.parquet"
    df.write_parquet(out)
    if os.path.exists(f"{legacy}.bounds.json"):
        os.replace(f"{legacy}.bounds.json", f"{out}.bounds.json")
    os.remove(legacy)
    utils.log_detail(f"ERA5-Land: {os.path.basename(legacy)} kept as {kind} "
                     f"({os.path.basename(out)})")
    return out


def _bounds_str(bounds):
    """Filename-safe bounds key (``lat_max_lon_min_lat_min_lon_max``), matching
    the order used in the GRIB filenames written by :func:`download_ERA5Land`."""
    return (f"{bounds['lat_max']}_{bounds['lon_min']}_"
            f"{bounds['lat_min']}_{bounds['lon_max']}")


# --------------------------------------------------------------------------- #
# ERA5-Land ARCO analysis-ready Zarr gatherer (PRIORITY over the cdsapi retrieve)
# --------------------------------------------------------------------------- #
# The CDS now publishes ERA5-Land as Analysis-Ready Cloud-Optimised (ARCO) Zarr
# stores served over HTTPS with a ``Bearer <CDS-API-KEY>`` header. Reading a
# small bbox/point slice avoids the slow queue-based ``retrieve`` workflow
# entirely, so :func:`load_ERA5Land` tries this FIRST and only falls back to
# :func:`download_ERA5Land` (GRIB grid / CSV timeseries) on any failure.
# Ref: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=analysis_ready_data
_ARD_BASE = "https://arco.datastores.ecmwf.int"

# The canonical pipeline needs these ERA5-Land short names; grouped by the ARCO
# store that carries them: ``store group -> (numeric store id, [short names])``.
_ARD_STORES = {
    "sfc-2m-temperature": ("007", ["t2m", "d2m"]),
    "sfc-wind": ("008", ["u10", "v10"]),
    "sfc-pressure-precipitation": ("009", ["sp", "tp"]),
    "sfc-radiation-heat": ("010", ["ssrd"]),
    "sfc-soil-temperature": ("006", ["stl4"]),
}


def _ard_cds_key():
    """CDS API key for the ARCO Zarr Bearer auth (env ``CDSAPI_KEY`` or the
    ``key:`` line of ``~/.cdsapirc``); ``None`` if not configured."""
    key = os.getenv("CDSAPI_KEY")
    if key:
        return key.strip()
    rc = os.path.expanduser("~/.cdsapirc")
    if os.path.exists(rc):
        with open(rc) as fh:
            for line in fh:
                if line.strip().startswith("key:"):
                    return line.split(":", 1)[1].strip()
    return None


def _ard_enabled():
    """Whether to attempt the ARCO ARD path. On by default when a CDS key is
    available; force off with ``HC_ERA5_ARD=0`` or on with ``HC_ERA5_ARD=1``."""
    flag = os.getenv("HC_ERA5_ARD")
    if flag is not None:
        return flag.strip().lower() not in ("0", "false", "no", "off", "")
    return _ard_cds_key() is not None


def _ard_store_url(group, num, chunks):
    return (f"{_ARD_BASE}/cadl-arco-{chunks}-{num}/arco/reanalysis_era5_land/"
            f"{group}/{chunks}Chunked.zarr")


def _load_ARD(lat_range, lon_range, ym_range, mode="averaged", chunks="geo"):
    """Gather ERA5-Land for the bbox/period from the ARCO Zarr stores and return
    the SAME canonical hourly polars frame as the cdsapi path.

    Opens each needed ARCO store lazily, selects the bounding box and time range,
    then reuses :func:`cleaning_pipe` (short names -> library names) and
    :func:`transformation_pipe`. Unlike the GRIB path, the ARCO ``ssrd``/``tp``
    flux fields are ALREADY per-hour (verified: the daily curve peaks at midday
    and returns to zero rather than accumulating), so ``_deaccumulate_grib`` is
    NOT applied — this matches the CSV-timeseries path. ``chunks='geo'`` is
    optimised for time-series over a small area (our use). Raises on any
    access/dependency problem so the caller can fall back to the CDS retrieve."""
    import xarray as xr  # zarr/fsspec/aiohttp pulled in lazily; ImportError -> fallback

    key = _ard_cds_key()
    if not key:
        raise RuntimeError("no CDS API key for ARCO Zarr auth")
    storage_options = {"headers": {"Authorization": f"Bearer {key}"}}

    lat_lo, lat_hi = round(min(lat_range), 1), round(max(lat_range), 1)
    lon_lo, lon_hi = round(min(lon_range), 1), round(max(lon_range), 1)
    t0 = pd.Timestamp(min(ym_range))
    t1 = pd.Timestamp(max(ym_range)) + pd.Timedelta(hours=23)

    merged = None
    for group, (num, varnames) in _ARD_STORES.items():
        url = _ard_store_url(group, num, chunks)
        ds = xr.open_zarr(url, consolidated=True, storage_options=storage_options)
        ds = ds[varnames]
        # Robust to ascending/descending coordinate order AND float-imprecise grid
        # nodes (e.g. 41.60000000000116): boolean-select the box widened by half a
        # 0.1 grid step, so a tight/point request still captures its cell(s). The
        # caller filters to the exact rounded range afterwards.
        eps = 0.05
        latm = (ds.latitude >= lat_lo - eps) & (ds.latitude <= lat_hi + eps)
        lonm = (ds.longitude >= lon_lo - eps) & (ds.longitude <= lon_hi + eps)
        ds = ds.sel(latitude=ds.latitude[latm], longitude=ds.longitude[lonm])
        ds = ds.sel(time=slice(t0, t1))
        # The stores can end at different times: keep the union (the null rows
        # are dropped by cleaning_pipe below).
        merged = ds if merged is None else xr.merge([merged, ds], join="outer")

    pdf = merged.to_dataframe().reset_index()
    # Rename the ARCO time coordinate so cleaning_pipe maps it exactly like the
    # CDS 'valid_time' field, and keep only pipeline-understood columns.
    pdf = pdf.rename(columns={"time": "valid_time"})
    shortnames = [c for grp in _ARD_STORES.values() for c in grp[1]]
    keep = ["latitude", "longitude", "valid_time"] + shortnames
    pdf = pdf[[c for c in keep if c in pdf.columns]]

    df = pl.from_pandas(pdf)
    df = df.pipe(cleaning_pipe)          # valid_time->time, short->canonical, drop nulls (sea)
    if df.is_empty():
        raise RuntimeError("ARCO returned no land cells for the requested bbox/period")
    df = df.with_columns(
        pl.col("time").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))
    # NB: no _deaccumulate_grib here — ARCO ssrd/tp are already per-hour fluxes.
    df = df.pipe(transformation_pipe, mode=mode)
    return df


def load_ERA5Land(data_dir, lat_range, lon_range, ym_range, tz_local, update=True, use_point_location=True,
                  mode="averaged"):
    """Gather (if needed), clean, transform and cache ERA5-Land weather.

    On a cache miss (or ``update``) the data is gathered with a two-tier
    strategy: **first** the ARCO analysis-ready Zarr stores (:func:`_load_ARD` —
    no CDS queue, used whenever a CDS key is available and ``HC_ERA5_ARD`` is not
    ``0``), and **only if that fails** the classic cdsapi ``retrieve`` via
    :func:`download_ERA5Land` (GRIB grid / CSV timeseries). Either way the result
    is run through :func:`cleaning_pipe` / :func:`transformation_pipe` and cached
    as a Parquet keyed by the (province-scale, whole-degree) grid bounds and time
    range; a grid file holds that whole-degree box (a ``.bounds.json`` sidecar
    records it). Returns the cached frame on repeat calls unless ``update`` is
    set; an older grid file without the sidecar that falls short of the
    requested area is gathered again.

    Parameters
    ----------
    data_dir : str
        Directory for the raw ERA5-Land files and the derived Parquet cache.
    lat_range, lon_range : sequence[float]
        Bounding coordinates of the area of interest.
    ym_range : sequence
        Year-month range to cover.
    tz_local : str
        Local timezone applied during transformation.
    update : bool, default True
        Force a re-download/rebuild even if the cache exists.
    use_point_location : bool, default True
        Use closest-point (CSV) extraction rather than the full GRIB grid.
    mode : {"averaged", "instantaneous"}, default "averaged"
        Temporal-averaging mode passed to :func:`transformation_pipe`.

    Returns
    -------
    polars.DataFrame
        Cleaned, transformed ERA5-Land weather for the area/period.
    """
    os.makedirs(data_dir, exist_ok=True)

    # Grid download/cache bounds adapt to the requested area, snapped outward to
    # whole degrees so a whole province resolves to one shared cache tile (same
    # bounds used by download_ERA5Land below, since it receives lat/lon_range).
    grid_bounds = _grid_bounds(lat_range, lon_range)
    bounds_str = _bounds_str(grid_bounds)
    if mode not in ("averaged", "instantaneous"):
        raise ValueError(f"mode must be 'averaged' or 'instantaneous', not {mode!r}")
    stem = f"{data_dir}/weather_{'~'.join([str(i) for i in ym_range])}_{bounds_str}_{"ts" if use_point_location else "grid"}"
    # The mode is part of the key: a frame transformed one way never serves
    # the other. A file of an older version (no mode in the name) is converted.
    file = f"{stem}_{mode}.parquet"
    if not os.path.exists(file) and os.path.exists(f"{stem}.parquet") and not update:
        _migrate_legacy_cache(f"{stem}.parquet", stem)
    if not use_point_location and os.path.exists(file) and not update \
            and not _grid_cache_covers(file, lat_range, lon_range):
        utils.log_detail(f"ERA5-Land: cached {os.path.basename(file)} covers less than its "
                         "whole-degree box; gathering it again")
        update = True

    ard_df = None
    if ((not os.path.exists(file)) or update) and _ard_enabled():
        # PRIORITY PATH: ARCO analysis-ready Zarr (no CDS queue). Any failure
        # (missing deps, no access, beta outage, out-of-memory) falls back to
        # the classic cdsapi retrieve below.
        try:
            # The whole-degree box of the cache key (as download_ERA5Land's
            # grid), so the file serves any later area with the same key.
            ard_df = (_load_ARD(lat_range, lon_range, ym_range, mode=mode) if use_point_location
                      else _load_ARD([grid_bounds["lat_min"], grid_bounds["lat_max"]],
                                     [grid_bounds["lon_min"], grid_bounds["lon_max"]],
                                     ym_range, mode=mode))
            utils.log_detail(
                "ERA5-Land: gathered via ARCO analysis-ready Zarr "
                "(priority path, no queue)")
        except Exception as e:
            utils.log_detail(
                f"ERA5-Land: ARCO ARD path unavailable ({e}); "
                f"falling back to CDS retrieve")
            ard_df = None

    if ard_df is not None:
        df = ard_df.unique(subset=["latitude", "longitude", "time"]).sort(
            ["latitude", "longitude", "time"])
        df.write_parquet(file)
        if not use_point_location:
            _write_grid_bounds(file, grid_bounds)

    elif (not os.path.exists(file)) or update:

        download_ERA5Land(
            data_dir=data_dir,
            ym_range=ym_range,
            lat_range=lat_range,
            lon_range=lon_range,
            use_point_location=use_point_location)

        # Filter GRIB files using Catalan bounds and time range
        # Convert datetime objects to YYYYMM integers for comparison
        min_ym = min(ym_range).year * 100 + min(ym_range).month
        max_ym = max(ym_range).year * 100 + max(ym_range).month

        # Filter GRIB, or CSV files
        list_data_files = []
        for fn in os.listdir(data_dir):
            if (fn.endswith(".csv") and use_point_location):
                # For NetCDF/CSV files from point location, check if date range overlaps
                try:
                    date_part = '_'.join(fn.split('_')[:2])  # Get YYYY-MM-DD_YYYY-MM-DD part
                    file_start, file_end = date_part.split('_')
                    file_start_dt = dt.datetime.strptime(file_start, '%Y-%m-%d')
                    file_end_dt = dt.datetime.strptime(file_end, '%Y-%m-%d')

                    # Check if file date range overlaps with requested range
                    if (file_start_dt <= max(ym_range) and file_end_dt >= min(ym_range)):
                        list_data_files.append(f'{data_dir}/{fn}')
                except:
                    continue
            elif (fn.endswith(".grib") and not use_point_location):
                # For GRIB files, use the original logic (fallback when no point location files exist)
                try:
                    file_ym = int(os.path.splitext(fn)[0].split('_')[0])
                    if file_ym >= min_ym and file_ym <= max_ym and bounds_str in fn:
                        list_data_files.append(f'{data_dir}/{fn}')
                except:
                    continue

        list_data_files = sorted(list_data_files)
        df = None
        l = len(list_data_files)

        if l == 0:
            raise FileNotFoundError(f"No data files found for the requested time range {ym_range} and area. "
                                    f"Available files: {[fn for fn in os.listdir(data_dir) if fn.endswith(('.grib', '.csv'))]}")

        for i in tqdm(range(l), desc=utils.log_desc("Loading...")):

            fn = list_data_files[i]

            hash = random.getrandbits(128)

            # Step 1: Convert data to Polars DataFrame
            if fn.endswith('.csv'):
                # Process CSV files (from timeseries API)
                try:
                    df_csv = pl.read_csv(fn)  # Skip header row
                    df_csv = df_csv.pipe(cleaning_pipe)
                    df_csv = df_csv.with_columns([
                        pl.col('time').str.strptime(pl.Datetime("us"), "%Y-%m-%d %H:%M:%S").dt.replace_time_zone("UTC")
                        # tz_local,non_existent='null')
                    ])
                    df_csv = df_csv.pipe(transformation_pipe, mode=mode)

                    # Add weather station ID based on location
                    lat = df_csv.select("latitude").unique().item()
                    lon = df_csv.select("longitude").unique().item()
                    weather_station_id = f"{lat:.1f}_{lon:.1f}"
                    df_csv = df_csv.with_columns([
                        pl.lit(weather_station_id).alias("weatherStation")
                    ])

                    df_ = df_csv

                except Exception as e:
                    utils.log(f'Warning: Error processing CSV {fn}: {e}', extra=2)
                    continue

            else:
                # Process GRIB files
                try:
                    # Most robust approach: open each variable separately
                    datasets = []
                    for var_info in ERA5Land_variables():
                        try:
                            # Try to open specific variable
                            ds = xr.open_dataset(
                                fn,
                                engine='cfgrib',
                                backend_kwargs={'filter_by_keys': {'shortName': var_info['CDSGribShortName']}}
                            )
                            if ds:
                                datasets.append(ds)
                        except Exception:
                            # Skip this variable if it fails
                            continue

                    if not datasets:
                        # Fallback: try opening entire file
                        ds = xr.open_dataset(fn, engine='cfgrib')
                        datasets = [ds]

                    # Convert each dataset to DataFrame and combine
                    df_list = []
                    for ds in datasets:
                        try:
                            df_pandas = ds.to_dataframe()
                            if not df_pandas.empty:
                                df_pandas = df_pandas.reset_index()
                                df_list.append(pl.from_pandas(df_pandas))
                            ds.close()
                        except Exception:
                            ds.close()
                            continue

                    if df_list:
                        df_ = df_list
                    else:
                        continue

                except Exception as e:
                    utils.log(f'Warning: Error processing GRIB {fn}: {e}', extra=2)
                    continue

                # Step 2: Apply cleaning and transformation pipelines
                df_ = [dfi.pipe(cleaning_pipe) for dfi in df_]
                df_ = ft.reduce(lambda x, y: x.join(y, on=["latitude", "longitude", "time"], how="left"), df_)
                df_ = df_.with_columns([
                    pl.col('time').dt.cast_time_unit("us").dt.replace_time_zone("UTC")
                    # "#tz_local,non_existent='null')
                ])
                # GRIB accumulated fields (ssrd→GHI, tp→precip) accumulate since
                # 00 UTC and reset each day; de-accumulate to per-hour values
                # BEFORE the transformation (so pvlib gets the real hourly GHI).
                # The timeseries-CSV path already returns per-hour values.
                df_ = _deaccumulate_grib(df_)
                df_ = df_.pipe(transformation_pipe, mode=mode)

            if df is not None:
                df = pl.concat([df, df_])
            else:
                df = df_

        # Only write parquet if we have data
        if df is not None:
            df = df.unique(subset=["latitude", "longitude", "time"]).sort(["latitude", "longitude", "time"])
            df.write_parquet(file)
            if not use_point_location:
                _write_grid_bounds(file, grid_bounds)
        else:
            raise RuntimeError("No data was loaded from GRIB/CSV files")

    else:
        df = pl.read_parquet(file)

    # Filter for requested geographical area and time range
    requested_lat_min = round(min(lat_range), 1)
    requested_lat_max = round(max(lat_range), 1)
    requested_lon_min = round(min(lon_range), 1)
    requested_lon_max = round(max(lon_range), 1)

    df = df.filter(
        (pl.col("latitude").round(1) >= requested_lat_min) &
        (pl.col("latitude").round(1) <= requested_lat_max) &
        (pl.col("longitude").round(1) >= requested_lon_min) &
        (pl.col("longitude").round(1) <= requested_lon_max) &
        (pl.col("time") >= pl.lit(min(ym_range)).dt.replace_time_zone("UTC")) &
        (pl.col("time") <= pl.lit(max(ym_range)).dt.replace_time_zone("UTC").dt.offset_by("23h"))
    )

    # Discretise sun position
    df = df.with_columns(
        ((((pl.col("sunAzimuth") + 2) / 4).floor() * 4).cast(pl.Int64).cast(str)).alias("sunAzimuthDiscrete"),
        ((((pl.col("sunElevation") + 1) / 2).floor() * 2).cast(pl.Int64).cast(str)).alias("sunElevationDiscrete")
    )
    df = df.with_columns(
        pl.when(pl.col("sunElevation") > 1)
        .then(
            pl.format("{},{}",
                      pl.col("sunAzimuthDiscrete").str.zfill(3),
                      pl.col("sunElevationDiscrete").str.zfill(2))
        )
        .otherwise(None)
        .alias("sunPosition")
    )

    return df


# Define the variables that should be obtained from the ERA5-Land dataset.
# Check the units and description: https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-land?tab=overview
# Check the long and short names used in CDS API: https://confluence.ecmwf.int/display/CKB/ERA5-Land%3A+data+documentation (table 2)
def ERA5Land_variables():
    """Return the ERA5-Land variable catalogue used by the download/clean steps.

    Returns
    -------
    list[dict]
        One entry per variable with its CDS long name, CDS short name, GRIB
        short name and the library's canonical ``name`` (e.g. ``windSpeedEast``,
        ``airTemperature``, ``GHI``, ``totalPrecipitation``).
    """
    return [
        {
            'CDSLongName': '10m_u_component_of_wind',
            'CDSShortName': 'u10',
            'CDSGribShortName': '10u',
            'name': 'windSpeedEast'
        },
        {
            'CDSLongName': '10m_v_component_of_wind',
            'CDSShortName': 'v10',
            'CDSGribShortName': '10v',
            'name': 'windSpeedNorth'
        },
        {
            'CDSLongName': '2m_dewpoint_temperature',
            'CDSShortName': 'd2m',
            'CDSGribShortName': '2d',
            'name': 'dewAirTemperature'
        },
        {
            'CDSLongName': '2m_temperature',
            'CDSShortName': 't2m',
            'CDSGribShortName': '2t',
            'name': 'airTemperature'
        },
        {
            'CDSLongName': 'leaf_area_index_high_vegetation',
            'CDSShortName': 'lai_hv',
            'CDSGribShortName': 'lai_hv',
            'name': 'highVegetationRatio'
        },
        {
            'CDSLongName': 'leaf_area_index_low_vegetation',
            'CDSShortName': 'lai_lv',
            'CDSGribShortName': 'lai_lv',
            'name': 'lowVegetationRatio'
        },
        {
            'CDSLongName': 'total_precipitation',
            'CDSShortName': 'tp',
            'CDSGribShortName': 'tp',
            'name': 'totalPrecipitation'
        },
        {
            'CDSLongName': 'surface_solar_radiation_downwards',
            'CDSShortName': 'ssrd',
            'CDSGribShortName': 'ssrd',
            'name': 'GHI'
        },
        {
            'CDSLongName': 'forecast_albedo',
            'CDSShortName': 'fal',
            'CDSGribShortName': 'fal',
            'name': 'albedo'
        },
        {
            'CDSLongName': 'soil_temperature_level_4',
            'CDSShortName': 'stl4',
            'CDSGribShortName': 'stl4',
            'name': 'soilTemperature'
        },
        {
            'CDSLongName': 'volumetric_soil_water_layer_4',
            'CDSShortName': 'swvl4',
            'CDSGribShortName': 'swvl4',
            'name': 'soilWaterRatio'
        },
        {
            'CDSLongName': 'surface_pressure',
            'CDSShortName': 'sp',
            'CDSGribShortName': 'sp',
            'name': 'surfacePressure'
        }
    ]


def _parse_grib_filename(filename):
    """Parse GRIB filename to extract bounding box info."""
    basename = os.path.basename(filename)
    if not basename.endswith('.grib'):
        return None

    try:
        # Format: YYYYMM_lat_max_lon_min_lat_min_lon_max.grib
        parts = basename.replace('.grib', '').split('_')
        if len(parts) == 5:
            ym, lat_max, lon_min, lat_min, lon_max = parts
            return {
                'ym': int(ym),
                'lat_range': [float(lat_min), float(lat_max)],
                'lon_range': [float(lon_min), float(lon_max)]
            }
    except (ValueError, IndexError):
        pass

    return None


def _parse_csv_filename(filename):
    """Parse CSV filename to extract date range and location info."""
    basename = os.path.basename(filename)
    if not basename.endswith('.csv'):
        return None

    try:
        # Format: YYYY-MM-DD_YYYY-MM-DD_lat_lon.csv
        parts = basename.replace('.csv', '').split('_')
        if len(parts) == 4:
            start_date, end_date, lat, lon = parts
            return {
                'start_date': dt.datetime.strptime(start_date, '%Y-%m-%d').date(),
                'end_date': dt.datetime.strptime(end_date, '%Y-%m-%d').date(),
                'lat': float(lat),
                'lon': float(lon)
            }
    except (ValueError, IndexError):
        pass

    return None


def _check_existing_coverage(data_dir, ym_range, requested_lat_range, requested_lon_range, use_point_location):
    """Check if existing GRIB files cover the requested area and time range."""
    if not os.path.exists(data_dir):
        return False

    # Round requested ranges to 1 decimal for consistency
    req_lat_min = round(min(requested_lat_range), 1)
    req_lat_max = round(max(requested_lat_range), 1)
    req_lon_min = round(min(requested_lon_range), 1)
    req_lon_max = round(max(requested_lon_range), 1)

    if use_point_location == True:
        # Get all CSV files
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

        # Convert requested date range
        req_start_date = min(ym_range).date() if hasattr(min(ym_range), 'date') else min(ym_range)
        req_end_date = max(ym_range).date() if hasattr(max(ym_range), 'date') else max(ym_range)

        # Parse existing CSV files
        for csv_file in csv_files:
            parsed = _parse_csv_filename(csv_file)
            if parsed:
                # Check if existing file covers requested date range and location
                existing_lat = round(parsed['lat'], 1)
                existing_lon = round(parsed['lon'], 1)

                # Check location coverage (point location should match center of requested area)
                center_lat = round((req_lat_min + req_lat_max) / 2, 1)
                center_lon = round((req_lon_min + req_lon_max) / 2, 1)

                if (existing_lat == center_lat and existing_lon == center_lon and
                        parsed['start_date'] <= req_start_date and parsed['end_date'] >= req_end_date):
                    return True

        return False

    else:
        # Get all GRIB files
        grib_files = [f for f in os.listdir(data_dir) if f.endswith('.grib')]

        # Parse existing files
        existing_files = {}
        for grib_file in grib_files:
            parsed = _parse_grib_filename(grib_file)
            if parsed:
                existing_files[parsed['ym']] = parsed

        # Check coverage for each required year-month
        # Convert datetime objects to YYYYMM integers
        min_ym = min(ym_range).year * 100 + min(ym_range).month
        max_ym = max(ym_range).year * 100 + max(ym_range).month

        ym = min_ym
        while ym <= max_ym:
            if ym not in existing_files:
                return False

            existing = existing_files[ym]
            existing_lat_min = round(min(existing['lat_range']), 1)
            existing_lat_max = round(max(existing['lat_range']), 1)
            existing_lon_min = round(min(existing['lon_range']), 1)
            existing_lon_max = round(max(existing['lon_range']), 1)

            # Check if existing file covers requested area
            if not (existing_lat_min <= req_lat_min and
                    existing_lat_max >= req_lat_max and
                    existing_lon_min <= req_lon_min and
                    existing_lon_max >= req_lon_max):
                return False

            # Move to next month
            year = int(str(ym)[0:4])
            month = int(str(ym)[4:6]) + 1
            if month > 12:
                year += 1
                month = 1
            ym = int(f'{year}{month:02}')

            return True


def _deaccumulate_grib(df_, accumulated=("GHI", "totalPrecipitation")):
    """De-accumulate ERA5-Land GRIB flux fields to per-hour values.

    ERA5-Land accumulated variables (``ssrd``→GHI, ``tp``→precipitation) build
    up since 00 UTC and reset each day. For each cell sorted by time the hourly
    value is the forward difference; a negative difference marks the daily reset
    (use the raw value), and the leading hour of each cell has no predecessor
    (set 0). Leaves non-accumulated columns untouched."""
    present = [c for c in accumulated if c in df_.columns]
    if not present:
        return df_
    df_ = df_.sort(["latitude", "longitude", "time"])
    exprs = []
    for c in present:
        diff = pl.col(c) - pl.col(c).shift(1).over(["latitude", "longitude"])
        exprs.append(
            pl.when(diff.is_null()).then(0.0)
              .when(diff < 0).then(pl.col(c))
              .otherwise(diff)
              .alias(c)
        )
    return df_.with_columns(exprs)


# Function to gather weather data from ERA5-Land
def download_ERA5Land(data_dir, ym_range, lat_range=[90, -90], lon_range=[-180, 180], use_point_location=True):
    """Download ERA5-Land reanalysis from the Copernicus Climate Data Store.

    Skips the download when existing files already cover the requested area and
    period (see ``_check_existing_coverage``). Requires a configured CDS API key
    (``~/.cdsapirc``). With ``use_point_location`` the closest cell is retrieved
    as CSV; otherwise the full GRIB grid for the bounding box is fetched.

    Parameters
    ----------
    data_dir : str
        Destination directory for the downloaded files.
    ym_range : sequence
        Year-month range to download.
    lat_range, lon_range : sequence[float]
        Bounding coordinates (rounded to 0.1° for cell coverage).
    use_point_location : bool, default True
        Retrieve the closest point (CSV) instead of the full GRIB grid.

    Returns
    -------
    None
    """
    # Round lat/lon ranges to 1 decimal to ensure weather station coverage
    lat_range_rounded = [round(min(lat_range), 1), round(max(lat_range), 1)]
    lon_range_rounded = [round(min(lon_range), 1), round(max(lon_range), 1)]

    # Check if existing files already cover the requested area and time
    if _check_existing_coverage(data_dir, ym_range, lat_range_rounded, lon_range_rounded, use_point_location):
        utils.log_detail(
            f"Existing {"CSV" if use_point_location else "GRIB"} "
            f"files cover requested area and time range. Skipping download.")
        return

    utils.log_detail("Downloading the ERA5Land from Climate Data Store")

    if use_point_location:
        # Use the center point of the requested area for more efficient download
        center_lat = round((lat_range_rounded[0] + lat_range_rounded[1]) / 2, 1)
        center_lon = round((lon_range_rounded[0] + lon_range_rounded[1]) / 2, 1)
        download_lat_range = [center_lat, center_lat]
        download_lon_range = [center_lon, center_lon]
        utils.log_detail(f"Using point location: lat {center_lat}, lon {center_lon}")
    else:
        # Province-scale bounding box derived from the requested area, snapped
        # outward to whole degrees (matches the cache key in load_ERA5Land). Any
        # Spanish province adapts automatically; municipalities in the same tiles
        # share one download instead of forcing the whole Catalan region.
        grid_bounds = _grid_bounds(lat_range, lon_range)
        download_lat_range = [grid_bounds['lat_min'], grid_bounds['lat_max']]
        download_lon_range = [grid_bounds['lon_min'], grid_bounds['lon_max']]

        utils.log_detail(
            f"Using province bounds: lat {download_lat_range[0]} to {download_lat_range[1]}, "
            f"lon {download_lon_range[0]} to {download_lon_range[1]}")

    # Connect to the Copernicus Climate Date Store
    c = None

    def load_copernicus():
        try:
            c = cdsapi.Client()  # You'll need a CDS credentials file in ~/.cdsapirc
        except:
            raise RuntimeError(
                "Obtain credentials to Climate Data Store and set them in ~/.cdsapirc file. "
                "Please, follow instructions in: "
                "https://cds.climate.copernicus.eu/how-to-api")
        return c

    os.makedirs(data_dir, exist_ok=True)

    if use_point_location:
        # For point locations, download entire date range in one request
        start_date = '2020-01-01' if (min(ym_range).strftime("%Y-%m-%d")) >= '2020-01-01' else \
            (min(ym_range).strftime("%Y-%m-%d"))
        end_date = (dt.date.today() - dt.timedelta(days=5)).strftime("%Y-%m-%d")

        # Create filename based on full date range
        filename_csv = (f'{data_dir}/'
                        f'{start_date}_'
                        f'{end_date}_'
                        f'{download_lat_range[0]}_{download_lon_range[0]}.csv')
        filename_zip = filename_csv.replace('.csv', '.zip')

        utils.log(f'--> Checking point location data for {start_date} to {end_date}', extra=2)

        if not os.path.exists(filename_csv):
            utils.log(f'--> Downloading point data for {start_date} to {end_date}...', extra=2)
            if c is None:
                c = load_copernicus()

            dataset = "reanalysis-era5-land-timeseries"
            request = {
                'variable': [x['CDSLongName'] for x in ERA5Land_variables()],
                'location': {
                    'longitude': download_lon_range[0],
                    'latitude': download_lat_range[0]
                },
                'date': [f'{start_date}/{end_date}'],
                'data_format': 'csv'
            }
            c.retrieve(dataset, request).download(filename_zip)
            utils.log(f'--> Downloaded {filename_zip}', extra=2)

            # Extract the ZIP file
            utils.log(f'--> Extracting {filename_zip}', extra=2)
            tmp_dir = f"{data_dir}/tmp"
            os.makedirs(tmp_dir, exist_ok=True)

            with zipfile.ZipFile(filename_zip, 'r') as zip_ref:
                extracted_files = zip_ref.namelist()
                zip_ref.extractall(tmp_dir)

                # Find the CSV files inside the ZIP
                csv_files = [f for f in extracted_files if f.endswith('.csv')]
                if csv_files:
                    # Join all CSV files by columns into one file
                    combined_df = None

                    for csv_file in csv_files:
                        csv_path = os.path.join(tmp_dir, csv_file)
                        if os.path.exists(csv_path):
                            df_temp = pl.read_csv(csv_path)

                            if combined_df is None:
                                combined_df = df_temp
                            else:
                                # Join by common columns (time, lat, lon)
                                common_cols = ['valid_time'] if 'valid_time' in df_temp.columns else []
                                if 'latitude' in df_temp.columns: common_cols.append('latitude')
                                if 'longitude' in df_temp.columns: common_cols.append('longitude')

                                if common_cols:
                                    combined_df = combined_df.join(df_temp, on=common_cols, how='left')

                    # Save the combined CSV
                    if combined_df is not None:
                        combined_df.write_csv(filename_csv)
                        utils.log(f'--> Combined {len(csv_files)} CSV files into {filename_csv}', extra=2)

            # Clean up temporary directory
            if os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir)

            # Clean up the ZIP file
            if os.path.exists(filename_zip):
                os.remove(filename_zip)

        else:
            utils.log(f'--> File already exists: {filename_csv}', extra=2)
    else:
        # For area downloads, keep month-by-month approach (GRIB format)
        # Convert datetime objects to YYYYMM integers
        min_ym = min(ym_range).year * 100 + min(ym_range).month
        max_ym = max(ym_range).year * 100 + max(ym_range).month

        ym = min_ym
        while ym <= max_ym:
            year = int(str(ym)[0:4])
            month = int(str(ym)[4:6])

            # Encode the (province-scale) grid bounds in the filename
            filename = f'{data_dir}/{year}{month:02}_{download_lat_range[1]}_{download_lon_range[0]}_{download_lat_range[0]}_{download_lon_range[1]}.grib'

            utils.log(f'--> Checking {year}{month:02} in province grid bounds', extra=2)

            if not os.path.exists(filename):
                utils.log(f'--> Downloading {year}{month:02}...', extra=2)
                if c is None:
                    c = load_copernicus()
                # Use regular grid API for area downloads
                dataset = "reanalysis-era5-land"
                request = {
                    'variable': [x['CDSLongName'] for x in ERA5Land_variables()],
                    'year': f'{year}',
                    'month': f'{month:02}',
                    'day': [
                        '01', '02', '03',
                        '04', '05', '06',
                        '07', '08', '09',
                        '10', '11', '12',
                        '13', '14', '15',
                        '16', '17', '18',
                        '19', '20', '21',
                        '22', '23', '24',
                        '25', '26', '27',
                        '28', '29', '30',
                        '31',
                    ],
                    'time': [
                        '00:00', '01:00', '02:00',
                        '03:00', '04:00', '05:00',
                        '06:00', '07:00', '08:00',
                        '09:00', '10:00', '11:00',
                        '12:00', '13:00', '14:00',
                        '15:00', '16:00', '17:00',
                        '18:00', '19:00', '20:00',
                        '21:00', '22:00', '23:00',
                    ],
                    'area': [  # Catalan region bounding box
                        download_lat_range[1], download_lon_range[0],  # Upper left point (Lat-lon)
                        download_lat_range[0], download_lon_range[1]  # Lower right point (Lat-lon)
                    ],
                    'data_format': 'grib',
                    'download_format': "unarchived"
                }
                c.retrieve(dataset, request).download(filename)
                utils.log(f'--> Downloaded {filename}', extra=2)
            else:
                utils.log(f'--> File already exists: {filename}', extra=2)

            month += 1
            if month > 12:
                year += 1
                month = 1
            ym = int(f'{year}{month:02}')

    utils.log('Success! All data has been downloaded.', extra=2)


# =========================================================================== #
# Municipality weather: closest ERA5-Land cell, aggregated statistics and EPW
# =========================================================================== #
# ERA5-Land has NO data over the sea, so the grid cell nearest a coastal
# municipality centroid (e.g. Barcelona) is often empty. The helpers below load
# the surrounding grid and pick the CLOSEST cell that actually carries data,
# compute heating/cooling degree days and other annual statistics, and export
# an EnergyPlus EPW cached per natural year + cell (so neighbouring
# municipalities that resolve to the same cell reuse the same weather file).

def _haversine_km(lat0, lon0, lat, lon):
    """Great-circle distance (km) from a scalar point to array(s) of points."""
    R = 6371.0088
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    p0, p = np.radians(lat0), np.radians(lat)
    dphi = np.radians(lat - lat0)
    dl = np.radians(lon - lon0)
    a = np.sin(dphi / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def gdf_centroid_lonlat(gdf, geom_col=None):
    """Return the (lon, lat) WGS84 centroid of a buildings (Geo)DataFrame.

    Uses the bounding-box centre (cheap, and accurate enough to pick a 0.1°
    ERA5-Land cell even for a city the size of Barcelona)."""
    import geopandas as gpd
    if geom_col is None:
        geom_col = gdf.geometry.name if hasattr(gdf, "geometry") else "geometry"
    geom = gdf[geom_col]
    crs = getattr(gdf, "crs", None) or getattr(geom, "crs", None)
    minx, miny, maxx, maxy = geom.total_bounds
    from shapely.geometry import Point
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    pt = gpd.GeoSeries([Point(cx, cy)], crs=crs).to_crs(4326).iloc[0]
    return float(pt.x), float(pt.y)


def closest_station_with_data(df, lat, lon, value_col="airTemperature"):
    """Pick the ERA5-Land cell nearest (lat, lon) that carries valid data.

    Returns ``(station_lat, station_lon, distance_km)``. Cells over the sea
    (all-null ``value_col``) are skipped, so coastal municipalities resolve to
    the closest inland/coastline cell with data."""
    stations = (
        df.filter(pl.col(value_col).is_not_null())
          .group_by(["latitude", "longitude"])
          .agg(pl.len().alias("n"))
          .filter(pl.col("n") > 0)
    )
    if stations.is_empty():
        raise ValueError("no ERA5-Land cell with valid data in the loaded area; "
                         "widen `search_deg` or check the download")
    lats = stations["latitude"].to_numpy()
    lons = stations["longitude"].to_numpy()
    d = _haversine_km(lat, lon, lats, lons)
    i = int(np.argmin(d))
    return float(lats[i]), float(lons[i]), float(d[i])


def station_timeseries(df, station_lat, station_lon):
    """Filter a loaded ERA5-Land frame to a single cell, sorted by time."""
    return (
        df.filter(
            (pl.col("latitude").round(1) == round(station_lat, 1)) &
            (pl.col("longitude").round(1) == round(station_lon, 1))
        ).sort("time")
    )


# --------------------------------------------------------------------------- #
# Heat stress (heat index day/night counts, as in CR_BCN_meteo)
# --------------------------------------------------------------------------- #
#: Heat-index (°C) above which a day's daylight maximum counts towards a heatwave.
HEATWAVE_THRESHOLD = 33.0
#: Daylight heat-index bands (°C) of the US NWS: (name, lower, upper).
HEAT_INDEX_CATEGORIES = (
    ("safe", -np.inf, 27.0),
    ("caution", 27.0, 33.0),
    ("extreme_caution", 33.0, 41.0),
    ("hazardous", 41.0, 52.0),
    ("extreme_hazardous", 52.0, 92.0),
    ("beyond_human_limit", 92.0, np.inf),
)
#: Night-time minimum heat index (°C) above which a night is tropical / torrid / infernal.
NIGHT_THRESHOLDS = (("tropical_nights", 20.0), ("torrid_nights", 25.0), ("infernal_nights", 30.0))
_NIGHT_HOURS = set(range(0, 9)) | {21, 22, 23}   # local hours
_DAY_HOURS = set(range(9, 21))
_HEAT_INDEX_INTERPOLATOR = None


def _heat_index_table():
    """Lu & Romps (2022) heat index on a 1 °C x 1 % grid (-20..60 °C, 0..100 %)."""
    global _HEAT_INDEX_INTERPOLATOR
    if _HEAT_INDEX_INTERPOLATOR is None:
        from pythermalcomfort.models import heat_index_lu
        t_grid, rh_grid = np.arange(-20, 61, dtype=float), np.arange(0, 101, dtype=float)
        T, R = np.meshgrid(t_grid, rh_grid, indexing="ij")
        _HEAT_INDEX_INTERPOLATOR = np.asarray(
            heat_index_lu(tdb=T.ravel(), rh=R.ravel(), round_output=False).hi,
            dtype=float).reshape(T.shape)
    return _HEAT_INDEX_INTERPOLATOR


def heat_index(tdb, rh):
    """Heat index (°C) of air temperature ``tdb`` (°C) and relative humidity
    ``rh`` (%), vectorised (any shape).

    Lu & Romps (2022) extended heat index (``pythermalcomfort.models.heat_index_lu``),
    tabulated once per process on a 1 °C x 1 % grid (-20..60 °C, 0..100 %) and
    interpolated bilinearly, as CR_BCN_meteo does; values outside the grid are
    extrapolated linearly from its edge cells.
    """
    tab = _heat_index_table()
    tdb = np.asarray(tdb, dtype=float)
    rh = np.clip(np.asarray(rh, dtype=float), 0.0, 100.0)
    out = np.full(tdb.shape, np.nan)
    ok = np.isfinite(tdb) & np.isfinite(rh)
    if ok.any():
        t, r = tdb[ok] + 20.0, rh[ok]
        i = np.clip(np.floor(t), 0, tab.shape[0] - 2).astype(np.int64)
        j = np.clip(np.floor(r), 0, tab.shape[1] - 2).astype(np.int64)
        ft, fr = t - i, r - j
        out[ok] = ((tab[i, j] * (1 - fr) + tab[i, j + 1] * fr) * (1 - ft)
                   + (tab[i + 1, j] * (1 - fr) + tab[i + 1, j + 1] * fr) * ft)
    return out


def heat_stress_daily(df_station, tz_local="Europe/Madrid",
                      heatwave_threshold=HEATWAVE_THRESHOLD):
    """Daily heat-index table of one cell's hourly series (local calendar days).

    The hourly heat index (:func:`heat_index`) is split by local calendar day into
    **night** hours (0-8 h and 21-23 h) and **daylight** hours (9-20 h). ``time``
    is taken as UTC when it carries no time zone.

    Returns
    -------
    polars.DataFrame
        One row per local date: ``day_max`` / ``day_mean`` (daylight heat index),
        ``night_min`` (night heat index), and ``heatwave`` (True on the days whose
        daylight maximum and those of the two days before all exceed
        ``heatwave_threshold``, i.e. the days closing a run of >= 3 hot days).
    """
    d = df_station.select("time", "airTemperature", "relativeHumidity").drop_nulls().sort("time")
    t = d["time"]
    if t.dtype.time_zone is None:
        t = t.dt.replace_time_zone("UTC")
    t = t.dt.convert_time_zone(tz_local)
    hi = heat_index(d["airTemperature"].to_numpy(), d["relativeHumidity"].to_numpy())
    h = pl.DataFrame({"date": t.dt.date(), "hour": t.dt.hour(), "hi": hi})
    night = (h.filter(pl.col("hour").is_in(list(_NIGHT_HOURS)))
              .group_by("date").agg(pl.col("hi").min().alias("night_min")))
    day = (h.filter(pl.col("hour").is_in(list(_DAY_HOURS)))
            .group_by("date").agg(pl.col("hi").max().alias("day_max"),
                                  pl.col("hi").mean().alias("day_mean")))
    days = day.join(night, on="date", how="full", coalesce=True).sort("date")
    return days.with_columns(
        (pl.col("day_max").rolling_min(window_size=3, min_samples=1)
         > heatwave_threshold).fill_null(False).alias("heatwave"))


def heat_stress_statistics(df_station, tz_local="Europe/Madrid",
                           heatwave_threshold=HEATWAVE_THRESHOLD):
    """Heat-stress day and night counts of one cell's hourly series, following
    CR_BCN_meteo's ``calculator_heat_kpis`` (from :func:`heat_stress_daily`):

    - ``heatwave_days``: days whose daylight maximum and those of the two days
      before all exceed ``heatwave_threshold`` (33 °C), i.e. the days closing a
      run of at least three hot days.
    - ``tropical_nights`` / ``torrid_nights`` / ``infernal_nights``: days whose
      night minimum exceeds 20 / 25 / 30 °C.
    - ``hi_max_{band}_days`` / ``hi_mean_{band}_days``: days whose daylight
      maximum / mean heat index falls in each band of
      :data:`HEAT_INDEX_CATEGORIES` (NWS: safe < 27, caution 27-33, extreme caution
      33-41, hazardous 41-52, extreme hazardous 52-92, beyond the human limit
      >= 92 °C).

    Returns a dict of integer counts.
    """
    days = heat_stress_daily(df_station, tz_local, heatwave_threshold)
    out = {"heatwave_days": int(days["heatwave"].sum())}
    for name, thr in NIGHT_THRESHOLDS:
        out[name] = int((days["night_min"] > thr).sum())
    for stat in ("max", "mean"):
        col = days[f"day_{stat}"]
        for band, lo, hi_ in HEAT_INDEX_CATEGORIES:
            out[f"hi_{stat}_{band}_days"] = int(((col >= lo) & (col < hi_)).sum())
    return out


#: Thresholds (°C) of the station-style day counts (AEMET's definitions, on the
#: daily maximum / minimum air temperature).
STATION_DAY_COUNTS = (("tropical_nights_air", "tn", ">=", 20.0), ("frost_days", "tn", "<", 0.0),
                      ("hot_days", "tx", ">=", 30.0))


def _station_statistics(tx, tn):
    """Statistics a weather station reports, from the daily maxima ``tx`` and
    minima ``tn`` of the whole local days (arrays, last axis = days)."""
    tx, tn = np.asarray(tx, float), np.asarray(tn, float)
    out = {"tx_mean": np.round(tx.mean(axis=-1), 2), "tn_mean": np.round(tn.mean(axis=-1), 2)}
    for name, col, op, thr in STATION_DAY_COUNTS:
        v = tx if col == "tx" else tn
        out[name] = (v >= thr if op == ">=" else v < thr).sum(axis=-1)
    if np.ndim(out["tx_mean"]) == 0:
        out = {k: (int(v) if k not in ("tx_mean", "tn_mean") else float(v)) for k, v in out.items()}
    return out


def weather_statistics(df_station, hdd_base=18.0, cdd_base=21.0, by_month=False,
                       tz_local="Europe/Madrid"):
    """Aggregated annual (and optionally monthly) climate statistics for one
    cell: heating/cooling degree days plus temperature, humidity, wind, solar
    and precipitation summaries, and the heat-stress day/night counts of
    :func:`heat_stress_statistics` (local days in ``tz_local``).

    Degree days use the daily-mean-temperature method:
    ``HDD = Σ max(0, hdd_base − T_day)``, ``CDD = Σ max(0, T_day − cdd_base)``.
    Radiation is summed as kWh/m² (hourly W/m² ≈ Wh/m²); precipitation as mm."""
    d = df_station.sort("time")
    # Local calendar days, as the heat-stress counts (``time`` is UTC when naive).
    t = d["time"]
    if t.dtype.time_zone is None:
        t = t.dt.replace_time_zone("UTC")
    local_date = t.dt.convert_time_zone(tz_local).dt.date().alias("date")

    # A UTC year spills an hour or two into a local day of the next year: only
    # the (nearly) whole local days count.
    daily = (
        d.group_by(local_date)
         .agg(pl.col("airTemperature").mean().alias("tmean"),
              pl.col("airTemperature").max().alias("tx"),
              pl.col("airTemperature").min().alias("tn"), pl.len().alias("_hours"))
         .filter(pl.col("_hours") >= 20)
         .drop("_hours")
         .sort("date")
    )

    def _hdd(col):
        return pl.when(hdd_base - col > 0).then(hdd_base - col).otherwise(0.0)

    def _cdd(col):
        return pl.when(col - cdd_base > 0).then(col - cdd_base).otherwise(0.0)

    dd = daily.select(
        _hdd(pl.col("tmean")).sum().alias("HDD"),
        _cdd(pl.col("tmean")).sum().alias("CDD"),
    ).row(0, named=True)

    agg = d.select(
        pl.len().alias("n_hours"),
        pl.col("airTemperature").mean().alias("t_mean"),
        pl.col("airTemperature").min().alias("t_min"),
        pl.col("airTemperature").max().alias("t_max"),
        pl.col("relativeHumidity").mean().alias("rh_mean"),
        pl.col("windSpeed").mean().alias("wind_mean"),
        (pl.col("GHI").sum() / 1000.0).alias("ghi_total_kwh_m2"),
        pl.col("totalPrecipitation").sum().alias("precip_total_mm"),
    ).row(0, named=True)

    stats = {
        "hdd_base": float(hdd_base),
        "cdd_base": float(cdd_base),
        "HDD": round(float(dd["HDD"]), 1),
        "CDD": round(float(dd["CDD"]), 1),
        "n_days": int(daily.height),
        "n_hours": int(agg["n_hours"]),
        "t_mean": round(float(agg["t_mean"]), 2),
        "t_min": round(float(agg["t_min"]), 2),
        "t_max": round(float(agg["t_max"]), 2),
        "rh_mean": round(float(agg["rh_mean"]), 1),
        "wind_mean": round(float(agg["wind_mean"]), 2),
        "ghi_total_kwh_m2": round(float(agg["ghi_total_kwh_m2"]), 1),
        "precip_total_mm": round(float(agg["precip_total_mm"]), 1),
    }
    stats.update(_station_statistics(daily["tx"].to_numpy().astype(float),
                                     daily["tn"].to_numpy().astype(float)))
    stats.update(heat_stress_statistics(d, tz_local=tz_local))

    if by_month:
        monthly = (
            d.group_by(pl.col("time").dt.month().alias("month"))
             .agg(
                 pl.col("airTemperature").mean().alias("t_mean"),
                 pl.col("relativeHumidity").mean().alias("rh_mean"),
                 (pl.col("GHI").sum() / 1000.0).alias("ghi_kwh_m2"),
                 pl.col("totalPrecipitation").sum().alias("precip_mm"),
             ).sort("month")
        )
        dmonth = (
            daily.with_columns(pl.col("date").dt.month().alias("month"))
                 .group_by("month")
                 .agg(_hdd(pl.col("tmean")).sum().alias("HDD"),
                      _cdd(pl.col("tmean")).sum().alias("CDD"))
        )
        stats["monthly"] = monthly.join(dmonth, on="month", how="left").sort("month")

    return stats


#: Statistics of :func:`weather_statistics` that move with the air temperature
#: and humidity (the others - wind, radiation, precipitation - do not).
_THERMAL_STATS = ("HDD", "CDD", "t_mean", "t_min", "t_max", "rh_mean", "heatwave_days",
                  "tx_mean", "tn_mean", *(name for name, _, _, _ in STATION_DAY_COUNTS),
                  *(name for name, _ in NIGHT_THRESHOLDS),
                  *(f"hi_{s}_{band}_days" for s in ("max", "mean") for band, _, _ in HEAT_INDEX_CATEGORIES))


def _magnus(t):
    return np.exp(17.67 * t / (t + 243.5))


def offset_humidity(t0, td0, rh0, dt, dtd):
    """Relative humidity (%) after the air temperature moves by ``dt`` and the
    dew point by ``dtd`` (Magnus saturation ratios, as the pipeline derives
    it), clipped to 0-100 where it changed."""
    ratio = (_magnus(td0 + dtd) / _magnus(td0)) / (_magnus(t0 + dt) / _magnus(t0))
    return np.where(ratio == 1.0, rh0, np.clip(rh0 * ratio, 0.0, 100.0))


def variant_statistics(df_station, dT, dTd, hdd_base=18.0, cdd_base=21.0,
                       tz_local="Europe/Madrid", heatwave_threshold=HEATWAVE_THRESHOLD,
                       chunk=256):
    """:func:`weather_statistics` of many variants of one grid point's series
    at once: variant ``k`` has its air temperature moved by ``dT[k]`` and its
    dew point by ``dTd[k]`` (K, one value per row of ``df_station`` sorted by
    ``time``), its relative humidity following (:func:`offset_humidity`).

    Returns ``{stat: array(k)}`` for every statistic (the non-thermal ones
    repeated), identical to calling :func:`weather_statistics` on each shifted
    series; ``None`` when the series has gaps in temperature, dew point or
    humidity (then shift and call it one by one).
    """
    d = df_station.sort("time")
    T0 = d["airTemperature"].cast(pl.Float64).to_numpy()
    Td0 = d["dewAirTemperature"].cast(pl.Float64).to_numpy() if "dewAirTemperature" in d.columns else None
    RH0 = d["relativeHumidity"].cast(pl.Float64).to_numpy()
    if Td0 is None or not (np.isfinite(T0).all() and np.isfinite(Td0).all() and np.isfinite(RH0).all()):
        return None
    dT, dTd = np.atleast_2d(np.asarray(dT, float)), np.atleast_2d(np.asarray(dTd, float))
    base = weather_statistics(d, hdd_base=hdd_base, cdd_base=cdd_base, tz_local=tz_local)
    t = d["time"]
    if t.dtype.time_zone is None:
        t = t.dt.replace_time_zone("UTC")
    lt = t.dt.convert_time_zone(tz_local)
    date = np.array(lt.dt.date().to_list(), dtype="datetime64[D]")
    hour = lt.dt.hour().to_numpy()
    # Local days (contiguous: the series is sorted).
    days, start, count = np.unique(date, return_index=True, return_counts=True)
    whole = count >= 20
    day_rows = np.isin(hour, sorted(_DAY_HOURS))
    night_rows = np.isin(hour, sorted(_NIGHT_HOURS))
    dd, ds, dc = np.unique(date[day_rows], return_index=True, return_counts=True)
    nd, ns = np.unique(date[night_rows], return_index=True)
    table = np.union1d(dd, nd)                      # the full join of heat_stress_daily
    at_d, at_n = np.searchsorted(table, dd), np.searchsorted(table, nd)

    k = dT.shape[0]
    out = {key: np.empty(k) for key in _THERMAL_STATS}
    for a in range(0, k, chunk):
        b = min(a + chunk, k)
        T = T0 + dT[a:b]
        RH = offset_humidity(T0, Td0, RH0, dT[a:b], dTd[a:b])
        tmean = np.add.reduceat(T, start, axis=1)[:, whole] / count[whole]
        for key, v in _station_statistics(np.maximum.reduceat(T, start, axis=1)[:, whole],
                                          np.minimum.reduceat(T, start, axis=1)[:, whole]).items():
            out[key][a:b] = v
        out["HDD"][a:b] = np.round(np.maximum(hdd_base - tmean, 0.0).sum(axis=1), 1)
        out["CDD"][a:b] = np.round(np.maximum(tmean - cdd_base, 0.0).sum(axis=1), 1)
        out["t_mean"][a:b] = np.round(T.mean(axis=1), 2)
        out["t_min"][a:b] = np.round(T.min(axis=1), 2)
        out["t_max"][a:b] = np.round(T.max(axis=1), 2)
        out["rh_mean"][a:b] = np.round(RH.mean(axis=1), 1)
        HI = heat_index(T, RH)
        day_max = np.full((b - a, len(table)), np.nan)
        day_mean = np.full((b - a, len(table)), np.nan)
        night_min = np.full((b - a, len(table)), np.nan)
        if len(dd):
            Hd = HI[:, day_rows]
            day_max[:, at_d] = np.maximum.reduceat(Hd, ds, axis=1)
            day_mean[:, at_d] = np.add.reduceat(Hd, ds, axis=1) / dc
        if len(nd):
            night_min[:, at_n] = np.minimum.reduceat(HI[:, night_rows], ns, axis=1)
        # rolling_min(3, min_samples=1) over the days, nulls skipped.
        pad = np.concatenate([np.full((b - a, 2), np.nan), day_max], axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            roll = np.nanmin(np.stack([pad[:, 2:], pad[:, 1:-1], pad[:, :-2]]), axis=0)
        with np.errstate(invalid="ignore"):
            out["heatwave_days"][a:b] = (roll > heatwave_threshold).sum(axis=1)
            for name, thr in NIGHT_THRESHOLDS:
                out[name][a:b] = (night_min > thr).sum(axis=1)
            for stat, col in (("max", day_max), ("mean", day_mean)):
                for band, lo, hi_ in HEAT_INDEX_CATEGORIES:
                    out[f"hi_{stat}_{band}_days"][a:b] = ((col >= lo) & (col < hi_)).sum(axis=1)
    for key, v in base.items():
        if key not in out and isinstance(v, (int, float)):
            out[key] = np.full(k, float(v))
    return out


# --------------------------------------------------------------------------- #
# EPW export
# --------------------------------------------------------------------------- #
_EPW_FLAGS = "?9?9?9?9E0?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9*9*9?9?9"
_DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
              "Saturday", "Sunday"]


def _f(x, default, nd=1):
    """Format a value for an EPW field, substituting a missing-value default."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return default
    return f"{float(x):.{nd}f}"


def write_epw(df_station, path, *, year, latitude, longitude, elevation=0.0,
              tz_offset=1.0, city="ERA5Land", region="-", country="ESP",
              wmo="999999", source="ERA5-Land", comments=""):
    """Write an EnergyPlus EPW (actual-meteorological-year) for one ERA5-Land
    cell and natural ``year``.

    ERA5-Land timestamps are UTC; they are shifted by ``tz_offset`` hours to
    local standard time. Hour *h* (local, 0-23) maps to EPW hour *h+1* (1-24)
    so each calendar day holds its 24 records. Feb 29 is dropped so the file is
    always 8760 records. Dry-bulb/dew-point/RH/pressure/GHI/DNI/DHI/wind and
    liquid precipitation come from the data; other fields are EPW missing
    codes (EnergyPlus derives horizontal IR / sky from these)."""
    d = df_station.sort("time").with_columns(
        pl.col("time").dt.offset_by(f"{int(tz_offset)}h").alias("ltime")
    )
    d = d.with_columns(
        pl.col("ltime").dt.year().alias("ly"),
        pl.col("ltime").dt.month().alias("lm"),
        pl.col("ltime").dt.day().alias("ld"),
        pl.col("ltime").dt.hour().alias("lh"),
    ).filter(pl.col("ly") == int(year))

    # Lookup keyed by (month, day, epw_hour 1..24).
    lut = {}
    first = None
    for r in d.iter_rows(named=True):
        if first is None:
            first = r
        lut[(r["lm"], r["ld"], r["lh"] + 1)] = r

    lines = []
    start_dow = _DAY_NAMES[dt.date(int(year), 1, 1).weekday()]
    lines.append(
        f"LOCATION,{city},{region},{country},{source},{wmo},"
        f"{latitude:.3f},{longitude:.3f},{tz_offset:.1f},{elevation:.1f}")
    lines.append("DESIGN CONDITIONS,0")
    lines.append("TYPICAL/EXTREME PERIODS,0")
    lines.append("GROUND TEMPERATURES,0")
    lines.append("HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0")
    lines.append(f"COMMENTS 1,{comments or ('Generated by hypercadaster_ES from ERA5-Land')}")
    lines.append("COMMENTS 2,Actual meteorological year; EnergyPlus EPW")
    lines.append(f"DATA PERIODS,1,1,Data,{start_dow},1/1,12/31")

    last = first   # back-fill any leading gap (e.g. local 00:00 Jan 1)
    for m in range(1, 13):
        for day in range(1, 32):
            try:
                dt.date(int(year), m, day)
            except ValueError:
                continue
            if m == 2 and day == 29:      # always emit a 8760 calendar
                continue
            for h in range(1, 25):
                r = lut.get((m, day, h), last)
                last = r if r is not None else last
                rr = r or {}
                fields = [
                    str(year), str(m), str(day), str(h), "0", _EPW_FLAGS,
                    _f(rr.get("airTemperature"), "99.9", 1),       # 7 dry bulb
                    _f(rr.get("dewAirTemperature"), "99.9", 1),    # 8 dew point
                    _f(rr.get("relativeHumidity"), "999", 0),      # 9 RH
                    _f(rr.get("surfacePressure"), "999999", 0),    # 10 pressure Pa
                    "9999", "9999", "9999",                        # 11-13 ext/IR
                    _f(rr.get("GHI"), "9999", 0),                  # 14 GHI
                    _f(rr.get("DNI"), "9999", 0),                  # 15 DNI
                    _f(rr.get("DHI"), "9999", 0),                  # 16 DHI
                    "999999", "999999", "999999", "9999",          # 17-20 illum
                    _f(rr.get("windDirection"), "999", 0),         # 21 wind dir
                    _f(rr.get("windSpeed"), "999", 1),             # 22 wind spd
                    "99", "99", "9999", "99999", "9", "999999999", # 23-28
                    "999", "0.999", "999", "99", "999",            # 29-33
                    _f(rr.get("totalPrecipitation"), "0", 1),      # 34 liq precip mm
                    "99",                                          # 35 liq precip qty
                ]
                lines.append(",".join(fields))

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# High-level orchestrators
# --------------------------------------------------------------------------- #
def get_municipality_weather(era5_dir, lat, lon, year, *, search_deg=0.6,
                             tz_local="Europe/Madrid", update=False,
                             mode="averaged", hdd_base=18.0, cdd_base=21.0,
                             by_month=False):
    """Load ERA5-Land around (lat, lon), resolve the closest cell with data and
    return ``(df_station, stats, (station_lat, station_lon, distance_km))``."""
    ym_range = [dt.datetime(int(year), 1, 1), dt.datetime(int(year), 12, 31)]
    df = load_ERA5Land(
        data_dir=era5_dir,
        lat_range=[lat - search_deg, lat + search_deg],
        lon_range=[lon - search_deg, lon + search_deg],
        ym_range=ym_range, tz_local=tz_local, update=update,
        use_point_location=False, mode=mode)
    slat, slon, dist = closest_station_with_data(df, lat, lon)
    dst = station_timeseries(df, slat, slon)
    stats = weather_statistics(dst, hdd_base=hdd_base, cdd_base=cdd_base,
                               by_month=by_month, tz_local=tz_local)
    stats["station_latitude"] = round(slat, 3)
    stats["station_longitude"] = round(slon, 3)
    stats["distance_km"] = round(dist, 2)
    stats["year"] = int(year)
    return dst, stats, (slat, slon, dist)


def municipality_epw(era5_dir, epw_dir, lat, lon, year, *, elevation=0.0,
                     tz_offset=1.0, city="ERA5Land", search_deg=0.6,
                     tz_local="Europe/Madrid", update=False, mode="averaged",
                     return_stats=False):
    """Return the path to an EPW for the natural ``year`` at the ERA5-Land cell
    closest to (lat, lon), building and caching it on first use.

    The EPW is cached as ``ERA5Land_{cellLat}_{cellLon}_{year}.epw`` keyed by
    the RESOLVED cell, so different municipalities sharing the nearest cell
    reuse the same file. Returns ``path`` (or ``(path, stats)``)."""
    os.makedirs(epw_dir, exist_ok=True)
    dst, stats, (slat, slon, _dist) = get_municipality_weather(
        era5_dir, lat, lon, year, search_deg=search_deg, tz_local=tz_local,
        update=update, mode=mode)
    epw_path = os.path.join(epw_dir, f"ERA5Land_{slat:.1f}_{slon:.1f}_{int(year)}.epw")
    if (not os.path.exists(epw_path)) or update:
        write_epw(dst, epw_path, year=int(year), latitude=slat, longitude=slon,
                  elevation=elevation, tz_offset=tz_offset, city=city)
    return (epw_path, stats) if return_stats else epw_path


# --------------------------------------------------------------------------- #
# Building-level weather layer (annual indicators per ERA5-Land cell)
# --------------------------------------------------------------------------- #
# Maps the statistic keys returned by ``weather_statistics`` to the friendly
# output-column stems used by the merge weather layer. Output columns are named
# ``we__{stem}_{year}`` (mirroring the social_ES ``so__{indicator}_{year}``
# convention). Stems are snake_case (never CamelCase).
WEATHER_PREFIX = "we__"
WEATHER_INDICATORS = {
    "HDD": "hdd",                              # heating degree days
    "CDD": "cdd",                              # cooling degree days
    "precip_total_mm": "precipitation",        # total precipitation (mm)
    "ghi_total_kwh_m2": "ghi",                 # global horizontal irradiation (kWh/m2)
    "t_mean": "air_temperature_mean",          # mean 2 m air temperature (C)
    "t_min": "air_temperature_min",            # min 2 m air temperature (C)
    "t_max": "air_temperature_max",            # max 2 m air temperature (C)
    "rh_mean": "relative_humidity_mean",       # mean relative humidity (%)
    "wind_mean": "wind_speed_mean",            # mean wind speed (m/s)
    # Heat stress from the hourly heat index (heat_stress_statistics), days per year
    "heatwave_days": "heatwave_days",          # days closing a run of >= 3 days with max HI > 33 C
    "tropical_nights": "tropical_nights",      # night min HI > 20 C
    "torrid_nights": "torrid_nights",          # night min HI > 25 C
    "infernal_nights": "infernal_nights",      # night min HI > 30 C
    **{f"hi_{s}_{band}_days": f"hi_{s}_{band}_days"   # days per NWS band of the
       for s in ("max", "mean")                       # daylight max / mean HI
       for band, _, _ in HEAT_INDEX_CATEGORIES},
}


#: More indicators, on request (``join_weather(indicators=[...])``): what a
#: weather station reports (AEMET's definitions, on the daily maximum and
#: minimum air temperature), e.g. to validate the layer against stations.
STATION_INDICATORS = {
    "tx_mean": "air_temperature_daily_max_mean",    # mean daily maximum (C)
    "tn_mean": "air_temperature_daily_min_mean",    # mean daily minimum (C)
    "tropical_nights_air": "tropical_nights_air",   # days with a minimum >= 20 C
    "frost_days": "frost_days",                     # days with a minimum < 0 C
    "hot_days": "hot_days",                         # days with a maximum >= 30 C
}


def _resolve_weather_years(years):
    """Normalise the ``years`` selector to a sorted list of calendar years.

    An int ``N`` selects the ``N`` most-recent COMPLETE calendar years (the last
    complete year is the previous one relative to today, since ERA5-Land trails
    real time). A list/tuple/set of years is used verbatim (cast to int)."""
    if isinstance(years, (list, tuple, set)):
        return sorted({int(y) for y in years})
    n = int(years)
    if n <= 0:
        return []
    last = dt.date.today().year - 1
    return list(range(last - n + 1, last + 1))


#: Change of the air temperature with height (K per km): the standard
#: atmosphere's, used to bring a grid point's series to a building's elevation.
LAPSE_RATE_K_PER_KM = -6.5
#: Change of the dew point with height (K per km; moisture thins more slowly).
DEW_POINT_LAPSE_RATE_K_PER_KM = -2.0


def grid_point_elevations(dem_dir, lats, lons, half_deg=0.05, min_coverage=0.5):
    """Mean terrain height (m) of the 0.1° cell around each ERA5-Land grid point,
    from the DEM tiles in ``dem_dir`` (``tiles/*.tif``, else ``DEM.tif``; EPSG:4326).

    ERA5-Land's own orography is such a cell mean, and the buildings' ``elevation``
    comes from the same DEM, so their difference is what the temperature has to
    be corrected for. A cell less than ``min_coverage`` covered by the tiles gets
    NaN (no correction for that point).
    """
    import glob
    paths = sorted(glob.glob(os.path.join(dem_dir, "tiles", "*.tif")))
    if not paths and os.path.exists(os.path.join(dem_dir, "DEM.tif")):
        paths = [os.path.join(dem_dir, "DEM.tif")]
    out = np.full(len(lats), np.nan)
    if not paths:
        return out
    import rasterio
    from rasterio.windows import from_bounds
    sources = []
    for p in paths:
        ds = rasterio.open(p)
        if ds.crs is None or ds.crs.to_epsg() != 4326:
            ds.close()
            continue
        sources.append(ds)
    try:
        for i, (la, lo) in enumerate(zip(np.asarray(lats, float), np.asarray(lons, float))):
            x0, y0, x1, y1 = lo - half_deg, la - half_deg, lo + half_deg, la + half_deg
            total, count, expected = 0.0, 0, None
            for ds in sources:
                b = ds.bounds
                ix0, iy0, ix1, iy1 = max(x0, b.left), max(y0, b.bottom), min(x1, b.right), min(y1, b.top)
                if expected is None:
                    expected = (2 * half_deg / abs(ds.res[0])) * (2 * half_deg / abs(ds.res[1]))
                if ix0 >= ix1 or iy0 >= iy1:
                    continue
                a = ds.read(1, window=from_bounds(ix0, iy0, ix1, iy1, ds.transform), masked=True)
                v = np.asarray(a.filled(np.nan), dtype=float)
                v = v[np.isfinite(v)]
                total, count = total + v.sum(), count + v.size
            if expected and count >= min_coverage * expected:
                out[i] = total / count
    finally:
        for ds in sources:
            ds.close()
    return out


def estimate_gradients(df, dem_dir=None, coast_distance=None, tz_local="Europe/Madrid",
                       min_points=8, min_spread_m=100.0, clip=(-10.0, 10.0),
                       coast_lengths_km=None, coast_clip=(-5.0, 5.0)):
    """The air temperature's change with height (K/km) and with the distance to
    the sea in a loaded ERA5-Land grid, by month and local hour.

    Every hour, the temperature of the grid points is regressed on their
    terrain height (:func:`grid_point_elevations`, with ``dem_dir``), their
    coast index ``exp(-d / L)`` (with ``coast_distance``, a function of
    ``(lats, lons)`` giving each point's distance to the coast in metres;
    :mod:`hypercadaster_ES.microclimate`) and latitude and longitude (so a
    large-scale gradient is not read as either). ``L`` is the one of
    ``coast_lengths_km`` that fits best. The slopes are the hour's lapse rate
    and coast effect (K between the shore and far inland); the dew point is
    regressed the same way for its coast effect. The median per (month, local
    hour) smooths them while keeping their daily cycle: a steep lapse rate in
    the afternoon, weak or inverted on clear nights when cold air settles in
    the valleys; cooler afternoons (sea breeze) and milder nights by the sea.

    Returns ``(table, info)``: ``table`` a polars frame ``time`` (as ``df``) ->
    ``lapse_rate`` (K/km, clipped to ``clip``; :data:`LAPSE_RATE_K_PER_KM` without
    usable heights), ``coast_t`` and ``coast_td`` (K, clipped to
    ``coast_clip``; 0 without a coast), and ``info`` a summary dict; or
    ``(None, reason)`` when neither term can be estimated (fewer than
    ``min_points`` points, heights spanning less than ``min_spread_m``, and no
    coast nearby).
    """
    from hypercadaster_ES import microclimate as mc
    pts = (df.filter(pl.col("airTemperature").is_not_null())
             .select(pl.col("latitude").round(1).alias("lat"), pl.col("longitude").round(1).alias("lon"))
             .unique().sort(["lat", "lon"]))
    if pts.height < min_points:
        return None, f"{pts.height} grid points"
    lats, lons = pts["lat"].to_numpy(), pts["lon"].to_numpy()
    z = (grid_point_elevations(dem_dir, lats, lons) if dem_dir else np.full(len(lats), np.nan))
    use_z = np.isfinite(z).sum() >= min_points and np.ptp(z[np.isfinite(z)]) >= min_spread_m
    dist = (np.asarray(coast_distance(lats, lons), float) if coast_distance is not None
            else np.full(len(lats), np.inf))
    lengths = tuple(coast_lengths_km or mc.COAST_LENGTHS_KM)
    use_c = any(np.ptp(mc.coast_index(dist, L)) >= 0.05 for L in lengths)
    if not (use_z or use_c):
        return None, (f"{int(np.isfinite(z).sum())} grid points with a height, spanning "
                      f"{np.ptp(z[np.isfinite(z)]) if np.isfinite(z).any() else 0:.0f} m; no coast")
    keep = np.isfinite(z) if use_z else np.ones(len(lats), bool)
    keys = [f"{a}_{b}" for a, b in zip(lats.tolist(), lons.tolist())]

    def _wide(col):
        return (df.select(pl.col("time"), pl.col("latitude").round(1).alias("lat"),
                          pl.col("longitude").round(1).alias("lon"), col)
                  .with_columns((pl.col("lat").cast(pl.Utf8) + "_" + pl.col("lon").cast(pl.Utf8)).alias("k"))
                  .filter(pl.col("k").is_in([k for k, ok in zip(keys, keep) if ok]))
                  .pivot(on="k", index="time", values=col).sort("time"))
    wide = _wide("airTemperature")
    cols = [k for k, ok in zip(keys, keep) if ok and k in wide.columns]
    pos = {k: i for i, k in enumerate(keys)}
    sel = np.array([pos[k] for k in cols])
    T = wide.select(cols).to_numpy().astype(float)
    good = np.isfinite(T).all(axis=0)
    sel, T = sel[good], T[:, good]
    rows = np.isfinite(T).all(axis=1)

    def _design(L):
        X = [np.ones(len(sel))]
        if use_z:
            X.append(z[sel] / 1000.0)
        if L is not None:
            X.append(mc.coast_index(dist[sel], L))
        return np.column_stack(X + [lats[sel] - lats[sel].mean(), lons[sel] - lons[sel].mean()])

    best = None
    for L in (lengths if use_c else (None,)):
        X = _design(L)
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        beta = np.linalg.lstsq(X, T[rows].T, rcond=None)[0]
        sse = float(((T[rows].T - X @ beta) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, L, X, beta)
    if best is None:
        return None, "collinear grid"
    _, L, X, beta = best
    n = len(T)

    def _slopes(b, j):
        v = np.full(n, np.nan)
        v[rows] = b[j]
        return v
    lapse = _slopes(beta, 1) if use_z else np.full(n, np.nan)
    jc = 2 if use_z else 1
    coast_t = _slopes(beta, jc) if L is not None else np.full(n, np.nan)
    coast_td = np.full(n, np.nan)
    if L is not None and "dewAirTemperature" in df.columns:
        Dw = _wide("dewAirTemperature")
        D = Dw.select([keys[i] for i in sel]).to_numpy().astype(float)
        drows = np.isfinite(D).all(axis=1)
        bd = np.linalg.lstsq(X, D[drows].T, rcond=None)[0]
        td = np.full(len(D), np.nan)
        td[drows] = bd[jc]
        coast_td = (pl.DataFrame({"time": Dw["time"], "v": td})
                      .join(wide.select("time"), on="time", how="right")["v"].to_numpy())
    t = wide["time"]
    if t.dtype.time_zone is None:
        t = t.dt.replace_time_zone("UTC")
    lt = t.dt.convert_time_zone(tz_local)
    hourly = pl.DataFrame({"time": wide["time"], "month": lt.dt.month(), "hour": lt.dt.hour(),
                           "lapse": lapse, "ct": coast_t, "ctd": coast_td}).fill_nan(None)
    clim = hourly.group_by(["month", "hour"]).agg(
        pl.col("lapse").median().alias("lapse_rate"), pl.col("ct").median().alias("coast_t"),
        pl.col("ctd").median().alias("coast_td"))
    table = (hourly.select("time", "month", "hour").join(clim, on=["month", "hour"], how="left")
                   .with_columns(pl.col("lapse_rate").fill_null(LAPSE_RATE_K_PER_KM).clip(clip[0], clip[1]),
                                 pl.col("coast_t").fill_null(0.0).clip(coast_clip[0], coast_clip[1]),
                                 pl.col("coast_td").fill_null(0.0).clip(coast_clip[0], coast_clip[1]))
                   .select("time", "lapse_rate", "coast_t", "coast_td"))

    def _part(col, hours, months=None):
        q = clim.filter(pl.col("hour").is_in(hours))
        if months:
            q = q.filter(pl.col("month").is_in(months))
        v = q[col].drop_nulls()
        return float(v.median()) if v.len() else float("nan")
    night, noon = [0, 1, 2, 3, 4, 5, 6], [12, 13, 14, 15, 16, 17]
    info = {"points": int(len(sel)), "lapse": use_z, "coast_length_km": L,
            "z_min": float(z[sel].min()) if use_z else float("nan"),
            "z_max": float(z[sel].max()) if use_z else float("nan"),
            "night": _part("lapse_rate", night), "afternoon": _part("lapse_rate", noon),
            "mean": float(np.nanmean(lapse)) if use_z else float("nan"),
            "coast_summer_afternoon": _part("coast_t", noon, [6, 7, 8]),
            "coast_winter_night": _part("coast_t", night, [12, 1, 2])}
    return table, info


def estimate_lapse_rate(df, dem_dir, tz_local="Europe/Madrid", min_points=8, min_spread_m=100.0,
                        clip=(-10.0, 10.0)):
    """The air temperature's change with height (K/km) in a loaded ERA5-Land
    grid, by month and local hour (:func:`estimate_gradients` without the
    coast): ``(table, info)`` with ``table`` ``time`` -> ``lapse_rate``, or
    ``(None, reason)`` when fewer than ``min_points`` points have a height or
    their heights span less than ``min_spread_m``."""
    pts = (df.filter(pl.col("airTemperature").is_not_null())
             .select(pl.col("latitude").round(1), pl.col("longitude").round(1)).unique())
    if pts.height < min_points:
        return None, f"{pts.height} grid points"
    z = grid_point_elevations(dem_dir, pts["latitude"].to_numpy(), pts["longitude"].to_numpy())
    ok = np.isfinite(z)
    if ok.sum() < min_points or np.ptp(z[ok]) < min_spread_m:
        return None, f"{int(ok.sum())} grid points with a height, spanning {np.ptp(z[ok]) if ok.any() else 0:.0f} m"
    table, info = estimate_gradients(df, dem_dir, tz_local=tz_local, min_points=min_points,
                                     min_spread_m=min_spread_m, clip=clip)
    if table is None:
        return None, info
    return table.select("time", "lapse_rate"), info


def shift_to_elevation(df_station, dz_m, lapse_rate=LAPSE_RATE_K_PER_KM,
                       dew_point_lapse_rate=DEW_POINT_LAPSE_RATE_K_PER_KM):
    """A grid point's hourly series as at ``dz_m`` metres above it: air
    temperature shifted by ``lapse_rate`` (K/km; a number, or a frame
    ``time`` -> ``lapse_rate`` as :func:`estimate_lapse_rate` gives, matched
    hour by hour) and dew point by ``dew_point_lapse_rate`` (K/km), relative
    humidity rescaled by the change of saturation (Magnus, as the pipeline
    derives it). Other variables as they are."""
    if not dz_m or not np.isfinite(dz_m):
        return df_station
    dtd = dew_point_lapse_rate * dz_m / 1000.0
    if isinstance(lapse_rate, pl.DataFrame):
        df_station = df_station.join(lapse_rate.rename({"lapse_rate": "_lapse"}), on="time",
                                     how="left").with_columns(
            pl.col("_lapse").fill_null(LAPSE_RATE_K_PER_KM))
        dt = pl.col("_lapse") * (dz_m / 1000.0)
    else:
        dt = pl.lit(float(lapse_rate) * dz_m / 1000.0)

    def _es(t):
        return np.exp(17.67 * t / (t + 243.5))
    t0 = pl.col("airTemperature")
    cols = [(t0 + dt).alias("airTemperature")]
    if "dewAirTemperature" in df_station.columns:
        td0 = pl.col("dewAirTemperature")
        cols.append((td0 + dtd).alias("dewAirTemperature"))
        if "relativeHumidity" in df_station.columns:
            ratio = (_es(td0 + dtd) / _es(td0)) / (_es(t0 + dt) / _es(t0))
            cols.append((pl.col("relativeHumidity") * ratio).clip(0.0, 100.0).alias("relativeHumidity"))
    out = df_station.with_columns(cols)
    return out.drop("_lapse") if "_lapse" in out.columns else out


def apply_offsets(df_station, dT, dTd):
    """A grid point's hourly series (sorted by ``time``) with its air
    temperature moved by ``dT`` and its dew point by ``dTd`` (K, one value per
    row), relative humidity following (:func:`offset_humidity`; unchanged
    without a dew point)."""
    d = df_station.sort("time")
    dT = np.asarray(dT, float)
    if not np.any(dT) and not np.any(dTd):
        return d
    t0 = d["airTemperature"].cast(pl.Float64).to_numpy()
    cols = [pl.Series("airTemperature", t0 + dT).fill_nan(None)]
    if "dewAirTemperature" in d.columns:
        td0 = d["dewAirTemperature"].cast(pl.Float64).to_numpy()
        cols.append(pl.Series("dewAirTemperature", td0 + np.asarray(dTd, float)).fill_nan(None))
        if "relativeHumidity" in d.columns:
            rh0 = d["relativeHumidity"].cast(pl.Float64).to_numpy()
            with np.errstate(invalid="ignore"):
                rh = offset_humidity(t0, td0, rh0, dT, np.asarray(dTd, float))
            cols.append(pl.Series("relativeHumidity", rh).fill_nan(None))
    return d.with_columns(cols)


def _node_offsets_profiles(times, gradients, lapse_const):
    """Hourly lapse rate (K/km), coast effect on T and Td aligned with ``times``."""
    hours = pl.DataFrame({"time": times}) if not isinstance(times, pl.Series) else times.to_frame("time")
    if gradients is None:
        z = np.zeros(len(times))
        return np.full(len(times), lapse_const), z, z
    g = hours.join(gradients, on="time", how="left")
    return (g["lapse_rate"].fill_null(lapse_const).to_numpy(),
            g["coast_t"].fill_null(0.0).to_numpy(), g["coast_td"].fill_null(0.0).to_numpy())


def _station_stretch(base, scorr, j):
    """Grid point ``j``'s series (sorted by time) with each UTC day stretched
    by its station correction (dew point kept at or below the air,
    humidity following); also where each hour sits in its new day's range."""
    from hypercadaster_ES import station_correction as sc
    T0 = base["airTemperature"].cast(pl.Float64).to_numpy()
    days, starts, counts = sc.day_index(base["time"].to_numpy())
    at = np.clip(np.searchsorted(scorr["days"], days), 0, len(scorr["days"]) - 1)
    known = scorr["days"][at] == days
    cx = np.where(known, scorr["cx"][j][at], 0.0)
    cn = np.where(known, scorr["cn"][j][at], 0.0)
    filled = np.where(np.isfinite(T0), T0, np.nanmean(T0))
    T = np.where(np.isfinite(T0), sc.stretch(filled, starts, counts, cx, cn), np.nan)
    pos = sc.day_position(np.nan_to_num(T, nan=np.nanmean(T)), starts, counts)
    cols = [pl.Series("airTemperature", T).fill_nan(None)]
    if "dewAirTemperature" in base.columns:
        td0 = base["dewAirTemperature"].cast(pl.Float64).to_numpy()
        td = np.minimum(td0, T)
        cols.append(pl.Series("dewAirTemperature", td).fill_nan(None))
        if "relativeHumidity" in base.columns:
            rh0 = base["relativeHumidity"].cast(pl.Float64).to_numpy()
            with np.errstate(invalid="ignore"):
                rh = offset_humidity(T0, td0, rh0, T - T0, td - td0)
            cols.append(pl.Series("relativeHumidity", rh).fill_nan(None))
    return base.with_columns(cols), pos


def _station_correction(df, obs, year, node_lat, node_lon, bxy, proj_crs, area, *,
                        margin_km=None, dem_dir=None,
                        gradients=None, lapse_const=LAPSE_RATE_K_PER_KM, coast=None,
                        coast_len=None, lst_rasters=(), lst_footprints=None, uhi_alpha=0.5,
                        uhi_day_share=0.1, uhi_months=(6, 8), tz_local="Europe/Madrid",
                        local_range_m=None, neighbourhood_m=300.0, excess_cache=None):
    """The station correction of one year (:mod:`hypercadaster_ES.station_correction`).

    The stations of ``obs`` within ``margin_km`` of the area of analysis
    ``area`` (WGS84 ``[min_lon, min_lat, max_lon, max_lat]``; default
    :data:`~hypercadaster_ES.station_correction.AREA_MARGIN_KM`) with a grid
    point of ``df`` within 1.5 grid steps are modelled as the buildings are
    (bilinear between their grid points, each brought to the station's
    height, coast index and heat island); their daily max / min
    errors give the daily correction kriged to the grid points
    ``node_lat`` / ``node_lon``, and what is left at each station, on average,
    the local offsets at the buildings ``bxy`` (m, ``proj_crs``).

    Returns ``(result, note)``: ``result`` is ``None`` when there are no usable
    stations, else a dict with ``days`` (UTC), ``cx`` / ``cn`` (nodes x days)
    and ``dx`` / ``dn`` (per building).
    """
    import geopandas as gpd
    from hypercadaster_ES import microclimate as mc
    from hypercadaster_ES import station_correction as sc
    local_range_m = sc.LOCAL_RANGE_M if local_range_m is None else float(local_range_m)
    # The stations of the area of analysis (and a margin), within the grid.
    margin_km = sc.AREA_MARGIN_KM if margin_km is None else float(margin_km)
    st = obs.stations
    st = st[sc.area_stations(st, area, margin_km)].reset_index(drop=True)
    if st.empty:
        return None, f"no station within {margin_km:g} km of the area"

    # The grid on a common time axis: one row per data cell.
    times_pl = df["time"].unique().sort()
    times = times_pl.to_numpy()
    days, starts, counts = sc.day_index(times)
    whole = counts >= 20
    cells = (df.filter(pl.col("airTemperature").is_not_null())
               .select(pl.col("latitude").round(1).alias("la"),
                       pl.col("longitude").round(1).alias("lo")).unique())
    cla, clo = cells["la"].to_numpy(), cells["lo"].to_numpy()
    # Stations with a grid point with data within 1.5 grid steps (a cape or a
    # shore past the last land point is modelled from the points it has, as a
    # building there is).
    near = np.array([np.min(np.maximum(np.abs(cla - la), np.abs(clo - lo))) <= 0.15
                     for la, lo in zip(st.geometry.y.to_numpy(), st.geometry.x.to_numpy())]) \
        if len(cla) else np.zeros(len(st), bool)
    st = st[near].reset_index(drop=True)
    if st.empty:
        return None, "no station on the loaded grid"
    cell_key = {(round(a, 1), round(b, 1)): i for i, (a, b) in enumerate(zip(cla, clo))}
    series = {}

    def _series(i):
        if i not in series:
            d = station_timeseries(df, cla[i], clo[i])
            t = pd.DataFrame({"time": d["time"].to_numpy(),
                              "T": d["airTemperature"].cast(pl.Float64).to_numpy()})
            T = t.set_index("time")["T"].reindex(times).to_numpy()
            series[i] = (T, d)
        return series[i]

    # Observations of the year on the same days.
    d = obs.daily[obs.daily["station"].isin(st["station"])].copy()
    d["fecha"] = pd.to_datetime(d["fecha"]).values.astype("datetime64[D]")
    d = d[(d["fecha"] >= days[0]) & (d["fecha"] <= days[-1])]
    ox = d.pivot_table(index="station", columns="fecha", values="tmax").reindex(
        index=st["station"], columns=days).to_numpy(float)
    on = d.pivot_table(index="station", columns="fecha", values="tmin").reindex(
        index=st["station"], columns=days).to_numpy(float)
    ox[:, ~whole] = np.nan
    on[:, ~whole] = np.nan
    enough = (np.isfinite(ox).sum(axis=1) >= sc.MIN_STATION_DAYS) & \
             (np.isfinite(on).sum(axis=1) >= sc.MIN_STATION_DAYS)
    st, ox, on = st[enough].reset_index(drop=True), ox[enough], on[enough]
    if st.empty:
        return None, "no station with enough days"

    # Each station's grid points and weights (as a building's).
    slat, slon = st.geometry.y.to_numpy(), st.geometry.x.to_numpy()
    corners, cw = [], []
    for la, lo in zip(slat, slon):
        i0, j0 = int(np.floor(round(la * 10, 6))), int(np.floor(round(lo * 10, 6)))
        fy, fx = la * 10 - i0, lo * 10 - j0
        ks, ws = [], []
        for di, dj, w in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                          (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
            k = cell_key.get((round((i0 + di) / 10, 1), round((j0 + dj) / 10, 1)))
            if k is not None and w > 0:
                ks.append(k)
                ws.append(w)
        if not ks:
            k = int(np.argmin(_haversine_km(la, lo, cla, clo)))
            ks, ws = [k], [1.0]
        ws = np.asarray(ws) / np.sum(ws)
        corners.append(np.asarray(ks))
        cw.append(ws)
    used = np.unique(np.concatenate(corners))

    # Offsets of each station from each of its grid points.
    pts = gpd.GeoSeries(gpd.points_from_xy(slon, slat), crs="EPSG:4326").to_crs(proj_crs)
    sxy = np.column_stack([pts.x.to_numpy(), pts.y.to_numpy()])
    z_cell = np.full(len(cla), np.nan)
    if dem_dir:
        z_cell[used] = grid_point_elevations(dem_dir, cla[used], clo[used])
    alt = pd.to_numeric(st["altitud"], errors="coerce").to_numpy(float)
    c_cell = np.zeros(len(cla))
    c_st = np.zeros(len(st))
    if coast is not None and coast_len:
        cp = gpd.GeoSeries(gpd.points_from_xy(clo[used], cla[used]), crs="EPSG:4326").to_crs(proj_crs)
        c_cell[used] = mc.coast_index(mc.coast_distance(coast, cp.x.to_numpy(), cp.y.to_numpy()),
                                      coast_len)
        c_st = mc.coast_index(mc.coast_distance(coast, sxy[:, 0], sxy[:, 1]), coast_len)
    u_st = np.zeros(len(st))
    if lst_rasters:
        cache = excess_cache if excess_cache is not None else {}
        todo = [s for s in st["station"] if s not in cache]
        if todo:
            sub = st.set_index("station").loc[todo]
            buf = gpd.GeoSeries(gpd.points_from_xy(sub.geometry.x, sub.geometry.y),
                                crs="EPSG:4326").to_crs(proj_crs).buffer(neighbourhood_m)
            exc = np.full(len(todo), np.nan)
            for path in lst_rasters:
                e, _ = mc.night_lst_excess(buf, path, dem_dir=dem_dir, coast=coast,
                                           coast_length_km=coast_len or 10.0,
                                           elevation=pd.to_numeric(sub["altitud"], errors="coerce").to_numpy(float),
                                           footprints=lst_footprints)
                if e is not None:
                    take = ~np.isfinite(exc) & np.isfinite(e)
                    exc[take] = e[take]
            cache.update(dict(zip(todo, exc)))
        u_st = uhi_alpha * np.clip(np.nan_to_num(np.array([cache[s] for s in st["station"]])), 0, None)
    lap, ct, _ = _node_offsets_profiles(times_pl, gradients, lapse_const)
    G = {}
    for k in used:
        T, dser = _series(k)
        if np.any(u_st > 0):
            g, _ = mc.urban_profile(dser, tz_local, months=uhi_months, day_share=uhi_day_share)
            G[k] = pd.Series(g, index=dser["time"].to_numpy()).reindex(times).fillna(0.0).to_numpy()
        else:
            G[k] = np.zeros(len(times))

    def _model(shifted):
        out = np.zeros((len(st), len(times)))
        for s, (ks, ws) in enumerate(zip(corners, cw)):
            for k, w in zip(ks, ws):
                dz = alt[s] - z_cell[k] if np.isfinite(alt[s]) and np.isfinite(z_cell[k]) else 0.0
                out[s] += w * (shifted[k] + dz / 1000.0 * lap + (c_st[s] - c_cell[k]) * ct + u_st[s] * G[k])
        return out

    raw = {k: _series(k)[0] for k in used}
    mx, mn = sc.daily_extremes(_model(raw), starts)
    rx, rn = ox - mx, on - mn
    months = pd.DatetimeIndex(days).month.to_numpy()
    fit = sc.fit_daily(sxy, rx, rn, months)

    # The daily corrections at the grid points (the buildings' and the stations').
    def _xy(la, lo):
        p = gpd.GeoSeries(gpd.points_from_xy(lo, la), crs="EPSG:4326").to_crs(proj_crs)
        return np.column_stack([p.x.to_numpy(), p.y.to_numpy()])
    cx_used, cn_used = sc.daily_at(fit, _xy(cla[used], clo[used]))
    fixed = {}
    for j, k in enumerate(used):
        T = raw[k]
        fixed[k] = sc.stretch(np.nan_to_num(T, nan=np.nanmean(T)), starts, counts, cx_used[j], cn_used[j])
    fx_, fn_ = sc.daily_extremes(_model(fixed), starts)
    ax, an = ox - fx_, on - fn_
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dx_st = np.nanmean(np.where(np.abs(ax) <= sc.MAX_DAILY_ERROR_K, ax, np.nan), axis=1)
        dn_st = np.nanmean(np.where(np.abs(an) <= sc.MAX_DAILY_ERROR_K, an, np.nan), axis=1)
    dx_b, dn_b = sc.local_offsets(sxy, dx_st, dn_st, bxy, range_m=local_range_m)
    cx, cn = sc.daily_at(fit, _xy(np.asarray(node_lat), np.asarray(node_lon)))

    def _rmse(e):
        e = e[np.isfinite(e) & (np.abs(e) <= sc.MAX_DAILY_ERROR_K)]
        return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan
    srcs = ", ".join(f"{n} {s}" for s, n in st["source"].value_counts().items())
    note = (f"stations: {len(st)} ({srcs}); daily max {np.mean(fit.mu_x):+.1f} K, min "
            f"{np.mean(fit.mu_n):+.1f} K on average; anomalies kriged over "
            f"{fit.vg_x['range_m'] / 1000:.0f} / {fit.vg_n['range_m'] / 1000:.0f} km (max / min); "
            f"daily error at the stations {_rmse(rx):.1f} -> {_rmse(ax):.1f} K (max), "
            f"{_rmse(rn):.1f} -> {_rmse(an):.1f} K (min); local offsets within "
            f"{local_range_m / 1000:g} km up to {np.nanmax(np.abs(np.r_[dx_st, dn_st])):.1f} K")
    return {"days": days, "cx": cx, "cn": cn, "dx": dx_b, "dn": dn_b, "fit": fit,
            "stations": st["station"].to_numpy(), "local_x": dx_st, "local_n": dn_st}, note


#: Columns :func:`point_weather` mixes between the grid points (the wind
#: direction and the sun are derived again afterwards).
_SERIES_BLEND = ("airTemperature", "dewAirTemperature", "relativeHumidity", "windSpeed",
                 "windSpeedEast", "windSpeedNorth", "GHI", "totalPrecipitation", "surfacePressure")


def _finish_series(acc, times, lats, lons, mode):
    """The hourly frames of :func:`point_weather` from ``join_weather``'s
    accumulators: weighted sums divided by the weights, the wind direction
    from the mixed components, and the sun and the GHI's beam / sky split at
    the point."""
    w = acc["w"]
    frames = []
    for i in range(w.shape[0]):
        ok = w[i] > 0
        if not ok.any():
            frames.append(None)
            continue
        cols = {c: acc[c][i, ok] / w[i, ok] for c in acc if c != "w"}
        f = pl.DataFrame({"time": times[ok], **cols}).with_columns(
            pl.col("time").dt.cast_time_unit("us"),
            pl.lit(float(lats[i])).alias("latitude"), pl.lit(float(lons[i])).alias("longitude"))
        if f["time"].dtype.time_zone is None:
            f = f.with_columns(pl.col("time").dt.replace_time_zone("UTC"))
        if "windSpeedEast" in f.columns and "windSpeedNorth" in f.columns:
            f = f.with_columns((np.degrees(np.arctan2(pl.col("windSpeedEast"), pl.col("windSpeedNorth")))
                                % 360).alias("windDirection"))
        if "GHI" in f.columns:
            if "surfacePressure" not in f.columns:
                f = f.with_columns(pl.lit(101325.0).alias("surfacePressure"))
            f = add_solar_columns(f, mode)
        frames.append(f.sort("time"))
    return frames


def _dem_at(dem_dir, lats, lons):
    """Ground elevation (m) at the points from the DEM in ``dem_dir`` (its
    ``tiles/*.tif``, else ``DEM.tif``; EPSG:4326); NaN where none covers."""
    import glob
    import rasterio
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    paths = sorted(glob.glob(os.path.join(dem_dir, "tiles", "*.tif"))) or \
        [p for p in [os.path.join(dem_dir, "DEM.tif")] if os.path.exists(p)]
    out = np.full(len(lats), np.nan)
    for p in paths:
        with rasterio.open(p) as src:
            b = src.bounds
            inside = np.flatnonzero(~np.isfinite(out) & (lons >= b.left) & (lons < b.right)
                                    & (lats > b.bottom) & (lats <= b.top))
            if not len(inside):
                continue
            v = np.array([x[0] for x in src.sample(zip(lons[inside], lats[inside]))], float)
            if src.nodata is not None:
                v[v == src.nodata] = np.nan
            out[inside] = v
    return out


def point_weather(era5_dir, lat, lon, years=1, elevation=None, *, dem_dir=None, census_dir=None,
                  land=None, stations=None, station_factors=True, lst_rasters=None,
                  lst_footprints=None, mode="averaged", tz_local="Europe/Madrid", update=False,
                  bbox=None, **join_kwargs):
    """The corrected hourly weather at given points: :func:`join_weather`'s
    per-building path without the indicators.

    The four ERA5-Land grid points around each point are brought to it (its
    height against theirs with the grid's lapse rate, its distance to the sea,
    the stations' daily stretch and local offset, and the monthly wind,
    irradiance, rain and humidity factors) and mixed bilinearly hour by hour
    (the relative humidity too, as the layer's statistics use it); the sun and
    the GHI's beam / sky split are taken at the point. The
    city correction is off unless ``lst_rasters`` is given (it is a night-time
    term of the buildings).

    Parameters
    ----------
    era5_dir : str
        ERA5-Land cache directory.
    lat, lon : float or sequence of float
        WGS84 points (e.g. an area's centre, or its elevation bands).
    years : int or sequence of int, default 1
        As :func:`join_weather`.
    elevation : float or sequence of float, optional
        The points' heights (m); with ``dem_dir`` and none given, read from
        its ``DEM.tif``. Without ``dem_dir`` no height correction.
    dem_dir, census_dir, land, stations, station_factors, lst_rasters, lst_footprints, mode, tz_local, update, bbox
        As :func:`join_weather` (``census_dir`` or ``land``: the sea
        correction; ``stations``: the station correction).

    Returns
    -------
    polars.DataFrame
        ``point`` (0-based, in the order given), ``time`` (UTC), ``latitude``,
        ``longitude``, ``airTemperature``, ``dewAirTemperature``,
        ``relativeHumidity``, ``windSpeed``, ``windDirection``, ``GHI``,
        ``DNI``, ``DHI``, ``totalPrecipitation``, ``surfacePressure``,
        ``sunElevation``, ``sunAzimuth`` (those ERA5-Land has).
    """
    import geopandas as gpd
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    if dem_dir:
        z = (np.broadcast_to(np.asarray(elevation, float), lat.shape).copy()
             if elevation is not None else _dem_at(dem_dir, lat, lon))
        pts["elevation"] = z
    pts = pts.to_crs(pts.estimate_utm_crs())
    out = {}
    join_weather(pts, era5_dir, years=years, indicators=["t_mean"], tz_local=tz_local,
                 update=update, mode=mode, bbox=bbox, dem_dir=dem_dir, census_dir=census_dir,
                 land=land, lst_rasters=lst_rasters, lst_footprints=lst_footprints,
                 stations=stations, station_factors=station_factors, verbose=False,
                 _series_out=out, **join_kwargs)
    frames = [f.with_columns(pl.lit(i).alias("point")) for y in sorted(out)
              for i, f in enumerate(out[y]) if f is not None]
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed").sort(["point", "time"])
    return df.select("point", "time", *[c for c in df.columns if c not in ("point", "time")])


def join_weather(gdf, era5_dir, years=5, indicators=None, hdd_base=18.0,
                 cdd_base=21.0, search_deg=0.6, tz_local="Europe/Madrid",
                 update=False, mode="averaged", bbox=None,
                 use_point_location=False, interpolation="bilinear", dem_dir=None,
                 elevation_column="elevation", lapse_rate="grid",
                 elevation_step_m=50.0, census_dir=None, sea=True, lst_rasters=None,
                 uhi_alpha=None, uhi_day_share=None, uhi_months=(6, 8), lst_footprints=None,
                 coast_step=0.1, uhi_step_k=0.25, stations=None, station_margin_km=None,
                 station_local_range_m=None, station_step_k=0.25, station_factors=True,
                 land=None, verbose=True, _series_out=None):
    """Join annually-aggregated ERA5-Land climate indicators onto every building.

    For each requested calendar year the ERA5-Land grid covering the buildings'
    bounding box is loaded (see :func:`load_ERA5Land`), the annual statistics of
    :func:`weather_statistics` (HDD/CDD, precipitation, GHI, temperature,
    humidity, wind, heat stress) are computed at the grid points (0.1° apart),
    and each building gets them as ``we__{indicator}_{year}`` columns
    (snake_case indicator stems):

    - ``interpolation="bilinear"`` (default): interpolated between the four
      grid points around its centroid, weighted by its position between them,
      so the values change smoothly across a municipality instead of jumping
      at the cell edges (counts such as heatwave days become fractional). A
      corner without data (sea) drops out and the others are re-weighted; with
      none, the closest point with data is used.
    - ``interpolation="nearest"``: the values of the grid point nearest its
      centroid that carries data (sea/empty cells fall back to the closest
      inland one).

    **Elevation.** With the buildings' ``elevation`` (``elevation_column``, from
    the DEM layer) and the DEM tiles in ``dem_dir``, each grid point is first
    brought to the building's height before the interpolation: its hourly
    series is shifted by the lapse rate (``lapse_rate``: by default estimated
    hour by hour from the loaded ERA5-Land grid itself, by month and local hour,
    :func:`estimate_lapse_rate`, so nights with cold air in the valleys get
    their weak or inverted lapse rate; -6.5 K/km where the grid is too flat or
    small) per km of difference between the building and the point's terrain (the mean of its 0.1° cell, as ERA5-Land's
    own orography; :func:`grid_point_elevations`), dew point and humidity
    accordingly (:func:`shift_to_elevation`), and the indicators recomputed from
    it — not shifted afterwards, as counts above a threshold do not move
    linearly. Without elevations or DEM, no correction.

    **Sea.** With ``census_dir`` (and ``sea``), the coastline of the area
    (:func:`hypercadaster_ES.microclimate.coastline`) gives every point and
    building a coast index ``exp(-d / L)``; the coast effect on the air
    temperature and the dew point, by month and local hour, is estimated from
    the grid in the same regression as the lapse rate
    (:func:`estimate_gradients`), and each point is shifted by it times the
    building's coast index minus its own.

    **City.** With ``lst_rasters`` (the MODIS fusion rasters,
    ``*_lstfusion.tif``), each building's night LST excess over the same place
    without buildings (:func:`hypercadaster_ES.microclimate.night_lst_excess`,
    added as ``rs__lst_night_excess``) times ``uhi_alpha`` is the night urban
    heat island of its air (never negative), scaled day by day with the
    Theeuwes et al. (2017) weather factor and kept at ``uhi_day_share`` by day
    (:func:`hypercadaster_ES.microclimate.urban_profile`); its mean over the
    nights is added as ``we__urban_heat_island_night_{year}``.

    **Stations.** With ``stations`` (weather stations and their daily max / min,
    :func:`hypercadaster_ES.station_correction.load_observations`), the model is
    aligned to them (:mod:`hypercadaster_ES.station_correction`): the stations of
    the area of analysis (and ``station_margin_km`` around it); each day, their
    errors in the daily max and min (modelled at each station as a
    building there would be) give a correction kriged to the grid points — the
    day's network mean plus the kriged anomalies — that stretches each point's
    day (its minimum moved by one, its maximum by the other); then what each
    station still differs by on average is added to the buildings around it,
    fading over ``station_local_range_m`` (default 1.5 km).

    The three offsets move each point's hourly series before its indicators
    are computed; to keep it cheap they are computed on a lattice of
    ``elevation_step_m`` x ``coast_step`` x ``uhi_step_k`` over the
    combinations the point's buildings need, all at once
    (:func:`variant_statistics`), and interpolated multilinearly in between.

    The statistics are computed once per grid point, so the cost does not
    depend on the number of buildings and this scales to city-sized frames.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Building frame with geometry (any CRS; centroids are reprojected to
        WGS84 to pick ERA5-Land cells).
    era5_dir : str
        Directory for the ERA5-Land raw files and derived Parquet cache (a
        one-off download on first use; requires a configured ``~/.cdsapirc``).
    years : int | sequence[int], default 5
        Number of most-recent complete calendar years, or an explicit list of
        years. See :func:`_resolve_weather_years`.
    indicators : sequence[str], optional
        Subset of the indicator stems to keep (see :data:`WEATHER_INDICATORS`,
        and :data:`STATION_INDICATORS` for the station-style ones, only on request;
        both stems and statistic keys are accepted). Default: all.
    hdd_base, cdd_base : float, default 18.0 / 21.0
        Base temperatures (C) for the heating/cooling degree-day sums.
    search_deg : float, default 0.6
        Padding (degrees) added around the buildings' bounding box when loading
        the grid, so coastal buildings still find an inland cell with data.
    tz_local : str, default "Europe/Madrid"
        Local timezone passed to :func:`load_ERA5Land`.
    update : bool, default False
        Force a re-download/rebuild of the ERA5-Land cache.
    mode : {"averaged", "instantaneous"}, default "averaged"
        Temporal-averaging mode passed to :func:`load_ERA5Land`.
    bbox : sequence[float], optional
        Predefined WGS84 bounding box ``[min_lon, min_lat, max_lon, max_lat]``
        (the same order as :func:`hypercadaster_ES.utils.get_ine_codes_from_bounding_box`)
        over which to download/cache the ERA5-Land grid, instead of deriving the
        extent from the buildings. Buildings are still snapped to the nearest
        cell **within** this box. Forces grid mode (``use_point_location`` is
        ignored when a box is given).
    interpolation : {"bilinear", "nearest"}, default "bilinear"
        How a building's values follow from the grid points (above). With a
        single point (``use_point_location`` served by the CDS time-series
        endpoint) every building gets that point's values, corrected to its
        elevation.
    dem_dir : str, optional
        DEM directory (``utils.DEM_raster_dir_(wd)``); ``None``: no elevation
        correction.
    elevation_column : str, default "elevation"
        The buildings' ground elevation (m).
    lapse_rate : "grid" | float, default "grid"
        Air-temperature change with height (K/km): ``"grid"`` estimates it from
        the ERA5-Land grid, by month and local hour (fallback
        :data:`LAPSE_RATE_K_PER_KM`); a number uses it for every hour. The dew
        point changes by :data:`DEW_POINT_LAPSE_RATE_K_PER_KM`.
    elevation_step_m : float, default 50
        Height step of the per-point indicator lattice (50 m ~ 0.2-0.3 K).
    census_dir : str, optional
        Census tracts directory (``utils.census_tracts_dir_(wd)``), for the
        coastline; ``None``: no sea correction.
    sea : bool, default True
        Apply the sea correction (with ``census_dir`` and a grid).
    lst_rasters : str | sequence[str], optional
        MODIS fusion rasters (``remote_sensing.lst_fusion_paths``) for the urban
        heat island; a building takes the first one that covers it. ``None``:
        no urban correction.
    uhi_alpha : float, optional
        Air heat island per kelvin of night LST excess
        (default :data:`hypercadaster_ES.microclimate.UHI_ALPHA`, 0.5).
    uhi_day_share : float, optional
        Share of it while the sun is up (default ``UHI_DAY_SHARE``, 0.1).
    uhi_months : (int, int), default (6, 8)
        Months of the night LST (the season the weather factor is relative to).
    lst_footprints : geopandas.GeoSeries, optional
        Building footprints of the urban regression when ``gdf`` is not the
        buildings themselves (e.g. weather stations' surroundings).
    coast_step, uhi_step_k : float, default 0.1 / 0.25
        Lattice steps of the coast index and the heat island (K).
    stations : station_correction.StationObservations, optional
        Weather stations to align the model to (above); only those of the area
        of analysis are used (``bbox``, else the buildings' extent, widened by
        ``station_margin_km``). ``None``: no station correction.
    station_margin_km : float, optional
        Margin around the area of analysis for its stations (default
        :data:`hypercadaster_ES.station_correction.AREA_MARGIN_KM`, 10 km).
    station_local_range_m : float, optional
        Distance over which a station's remaining offset fades
        (default :data:`hypercadaster_ES.station_correction.LOCAL_RANGE_M`); 0:
        no local offsets.
    station_step_k : float, default 0.25
        Lattice step of the local offsets (K).
    land : shapely geometry or geopandas.GeoSeries, optional
        The land (WGS84 unless a GeoSeries with its CRS) for the coastline of
        the sea correction, instead of the INE census tracts of ``census_dir``
        (e.g. outside Spain: GISCO's or OpenStreetMap's land polygons).
    station_factors : bool or sequence of str, default True
        With ``stations`` (loaded with their daily means), also align the wind
        speed, irradiance, precipitation and dew point (humidity) to them, by
        month (:mod:`hypercadaster_ES.station_factors`); a sequence picks the
        variables (``wind``, ``ghi``, ``precipitation``, ``dew_point``).
    use_point_location : bool, default False
        When ``True`` (recommended for a **single municipality**) download only
        the single ERA5-Land point nearest the municipality centroid via the
        ``reanalysis-era5-land-timeseries`` endpoint, instead of the whole
        province grid — far cheaper, and every building gets that point's
        indicators. Falls back to the province grid for any year whose nearest
        point returns no data (e.g. an offshore centroid resolving to a sea
        cell, which a lone point cannot escape).
    verbose : bool, default True
        Emit per-year progress to stderr.

    Returns
    -------
    geopandas.GeoDataFrame
        ``gdf`` with the ``we__{indicator}_{year}`` columns added. Degrades
        gracefully: a year (or the whole layer) that cannot be loaded is skipped
        with a warning and the frame is returned with whatever joined.
    """
    import geopandas as gpd

    def log(msg):
        if verbose:
            utils.log_detail(f"weather: {msg}")

    if gdf is None or len(gdf) == 0:
        return gdf

    year_list = _resolve_weather_years(years)
    if year_list:
        utils.log_step(
            f"Joining the Weather data of last {len(year_list)} years "
            f"({year_list[0]}-{year_list[-1]})")
    if not year_list:
        log("no years resolved; skipping weather layer")
        return gdf

    if indicators is None:
        keep = list(WEATHER_INDICATORS.items())
    else:
        wanted = set(indicators)
        keep = [(k, v) for k, v in {**WEATHER_INDICATORS, **STATION_INDICATORS}.items()
                if v in wanted or k in wanted]
        if not keep:
            log(f"none of the requested indicators {sorted(wanted)} are known; "
                f"available: {sorted(WEATHER_INDICATORS.values())}; skipping")
            return gdf

    # Per-building WGS84 centroids (used only to pick a 0.1 ERA5-Land cell).
    try:
        cent = gpd.GeoSeries(gdf.geometry.centroid, crs=gdf.crs).to_crs(4326)
        blon = cent.x.to_numpy()
        blat = cent.y.to_numpy()
    except Exception as e:
        log(f"could not compute building centroids ({e}); skipping weather layer")
        return gdf

    finite = np.isfinite(blon) & np.isfinite(blat)
    if not finite.any():
        log("no valid building coordinates; skipping weather layer")
        return gdf

    rlat = np.round(blat, 1)
    rlon = np.round(blon, 1)

    # Extent over which the ERA5-Land grid is downloaded/cached: a predefined
    # bbox (WGS84 [min_lon, min_lat, max_lon, max_lat]) takes precedence over the
    # buildings' own extent and forces grid mode; otherwise use the buildings.
    if bbox is not None:
        lon_lo, lat_lo, lon_hi, lat_hi = (float(v) for v in bbox)
        load_lat = [min(lat_lo, lat_hi) - search_deg, max(lat_lo, lat_hi) + search_deg]
        load_lon = [min(lon_lo, lon_hi) - search_deg, max(lon_lo, lon_hi) + search_deg]
        point_mode = False
        if use_point_location:
            log("bbox given; ignoring use_point_location and using the grid")
    else:
        load_lat = [float(np.nanmin(blat)) - search_deg, float(np.nanmax(blat)) + search_deg]
        load_lon = [float(np.nanmin(blon)) - search_deg, float(np.nanmax(blon)) + search_deg]
        point_mode = use_point_location
    # The area of analysis (WGS84), for its weather stations.
    if bbox is not None:
        area = [min(lon_lo, lon_hi), min(lat_lo, lat_hi), max(lon_lo, lon_hi), max(lat_lo, lat_hi)]
    else:
        area = [float(np.nanmin(blon)), float(np.nanmin(blat)),
                float(np.nanmax(blon)), float(np.nanmax(blat))]

    from hypercadaster_ES import microclimate as mc
    uhi_alpha = mc.UHI_ALPHA if uhi_alpha is None else float(uhi_alpha)
    uhi_day_share = mc.UHI_DAY_SHARE if uhi_day_share is None else float(uhi_day_share)
    gdf = gdf.copy(deep=False)
    # Products of an earlier run, recomputed here (or no longer applicable).
    gdf = gdf.drop(columns=[c for c in gdf.columns if c == "rs__lst_night_excess"
                            or str(c).startswith(f"{WEATHER_PREFIX}urban_heat_island_night_")])
    # The buildings' ground elevation (m), for the lapse-rate correction.
    b_elev = None
    if dem_dir and elevation_column in gdf.columns:
        b_elev = pd.to_numeric(gdf[elevation_column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(b_elev).any():
            b_elev = None
    # Projected centroids, for the distance to the coast.
    proj_crs = gdf.crs if (gdf.crs is not None and gdf.crs.is_projected) else cent.estimate_utm_crs()
    pc = cent.to_crs(proj_crs)
    bx, by = pc.x.to_numpy(), pc.y.to_numpy()
    lst_rasters = [lst_rasters] if isinstance(lst_rasters, (str, os.PathLike)) else list(lst_rasters or [])
    lst_rasters = [p for p in lst_rasters if p]
    coast_cache, urban_excess, rs_prefix = {}, None, "rs__"
    station_excess = {}

    used_stations = {}
    for year in year_list:
        ym_range = [dt.datetime(int(year), 1, 1), dt.datetime(int(year), 12, 31)]

        # load_ERA5Land's point mode downloads the single ERA5-Land point nearest
        # the CENTRE of the passed range (= the municipality centroid here), so
        # passing the padded building bbox picks the closest point automatically.
        def _load_era5(point):
            return load_ERA5Land(
                data_dir=era5_dir,
                lat_range=load_lat,
                lon_range=load_lon,
                ym_range=ym_range, tz_local=tz_local, update=update,
                use_point_location=point, mode=mode)

        df = None
        if point_mode:
            try:
                cand = _load_era5(point=True)
                if not cand.filter(pl.col("airTemperature").is_not_null()).is_empty():
                    df = cand
                else:
                    log(f"{year}: nearest point has no data (likely a sea cell); "
                        f"falling back to the province grid")
            except Exception as e:
                log(f"{year}: point download failed ({e}); "
                    f"falling back to the province grid")
        if df is None:
            try:
                df = _load_era5(point=False)
            except Exception as e:
                log(f"{year}: could not load ERA5-Land ({e}); skipping this year")
                continue

        # ERA5-Land cells that actually carry data (drop all-null sea cells).
        cells = (
            df.filter(pl.col("airTemperature").is_not_null())
              .group_by([pl.col("latitude").round(1).alias("clat"),
                         pl.col("longitude").round(1).alias("clon")])
              .agg(pl.len())
        )
        if cells.is_empty():
            log(f"{year}: no ERA5-Land cell with data in the area; skipping")
            continue
        clat = cells["clat"].to_numpy()
        clon = cells["clon"].to_numpy()

        stat_cache = {}

        def _stats_for(slat, slon):
            k = (slat, slon)
            if k not in stat_cache:
                dst = station_timeseries(df, slat, slon)
                stat_cache[k] = weather_statistics(
                    dst, hdd_base=hdd_base, cdd_base=cdd_base, tz_local=tz_local)
            return stat_cache[k]

        # Grid points as non-negative integer codes of their tenths of a degree,
        # so the lookups below are vectorised and free of float round-off.
        def _icode(ila, ilo):
            return (np.asarray(ila, dtype=np.int64) + 1000) * 10000 \
                + (np.asarray(ilo, dtype=np.int64) + 2000)

        def _code(la, lo):
            return _icode(np.rint(np.asarray(la) * 10), np.rint(np.asarray(lo) * 10))

        def _decode(c):
            return round((c // 10000 - 1000) / 10, 1), round((c % 10000 - 2000) / 10, 1)

        data_codes = np.unique(_code(clat, clon))

        def _nearest_data_code(la, lo):
            i = int(np.argmin(_haversine_km(la, lo, clat, clon)))
            return int(_code(clat[i], clon[i]))

        # Per building: up to four grid points and their weights.
        n = len(gdf)
        if interpolation == "bilinear":
            ilat0 = np.floor(np.round(np.nan_to_num(blat) * 10, 6)).astype(np.int64)
            ilon0 = np.floor(np.round(np.nan_to_num(blon) * 10, 6)).astype(np.int64)
            fy = np.clip(np.nan_to_num(blat) * 10 - ilat0, 0, 1)
            fx = np.clip(np.nan_to_num(blon) * 10 - ilon0, 0, 1)
            codes = np.column_stack([_icode(ilat0, ilon0), _icode(ilat0, ilon0 + 1),
                                     _icode(ilat0 + 1, ilon0), _icode(ilat0 + 1, ilon0 + 1)])
            weights = np.column_stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx])
            weights = np.where(np.isin(codes, data_codes), weights, 0.0)
        elif interpolation == "nearest":
            codes = np.repeat(_code(rlat, rlon)[:, None], 4, axis=1)
            weights = np.zeros((n, 4))
            weights[:, 0] = np.isin(codes[:, 0], data_codes)
        else:
            raise ValueError(f"interpolation must be 'bilinear' or 'nearest', not {interpolation!r}")
        weights[~finite] = 0.0
        # No point with data around (offshore, or a lone point): the closest one.
        alone = np.flatnonzero(finite & (weights.sum(axis=1) <= 1e-12))
        if len(alone):
            keys = pd.DataFrame({"a": rlat[alone], "b": rlon[alone]}).drop_duplicates()
            snap = {(a, b): _nearest_data_code(a, b) for a, b in zip(keys["a"], keys["b"])}
            codes[alone, 0] = [snap[(a, b)] for a, b in zip(rlat[alone], rlon[alone])]
            weights[alone] = [1.0, 0.0, 0.0, 0.0]
        tot = weights.sum(axis=1, keepdims=True)
        weights = np.divide(weights, tot, out=np.zeros_like(weights), where=tot > 0)

        # Grid points in use; each one brought to each of its buildings.
        used = weights > 0
        nodes = np.unique(codes[used])
        idx = np.searchsorted(nodes, codes)
        idx[~used] = 0
        nlat, nlon = (zip(*[_decode(c) for c in nodes.tolist()]) if len(nodes) else ((), ()))
        nlat, nlon = np.asarray(nlat, float), np.asarray(nlon, float)
        grid = df.select(pl.col("latitude").round(1), pl.col("longitude").round(1)).unique().height > 1

        # Elevation: building minus the point's cell-mean terrain.
        dz = np.zeros(codes.shape)
        if dem_dir and b_elev is not None and len(nodes):
            z_node = grid_point_elevations(dem_dir, nlat, nlon)
            dz = b_elev[:, None] - z_node[idx]
            dz[~used | ~np.isfinite(dz)] = 0.0

        # Sea: the coastline of the loaded grid's extent.
        coast = None
        if sea and (census_dir or land is not None) and grid:
            bounds = [float(df["longitude"].min()), float(df["latitude"].min()),
                      float(df["longitude"].max()), float(df["latitude"].max())]
            key = tuple(round(v, 1) for v in bounds)
            if key not in coast_cache:
                try:
                    coast_cache[key] = mc.coastline(census_dir, bounds, *mc.sea_points(df), crs=proj_crs,
                                                    land=land)
                except Exception as e:  # noqa: BLE001 - the sea term is an extra
                    log(f"{year}: no coastline ({type(e).__name__}: {e})")
                    coast_cache[key] = None
            coast = coast_cache[key]

        def _node_distance(la, lo):
            p = gpd.GeoSeries(gpd.points_from_xy(lo, la), crs="EPSG:4326").to_crs(proj_crs)
            return mc.coast_distance(coast, p.x.to_numpy(), p.y.to_numpy())

        # Hourly gradients from the grid: lapse rate and coast effect.
        gradients, info, lapse_note, sea_note = None, None, "", ""
        want_lapse = bool(np.any(dz != 0))
        if grid and (want_lapse or coast is not None):
            gradients, info = estimate_gradients(
                df, dem_dir if want_lapse else None,
                coast_distance=_node_distance if coast is not None else None, tz_local=tz_local)
            if gradients is None:
                lapse_note = f"lapse rate {LAPSE_RATE_K_PER_KM} K/km (grid: {info})" if want_lapse else ""
            else:
                if want_lapse and info["lapse"]:
                    lapse_note = (f"lapse rate from {info['points']} ERA5-Land grid points "
                                  f"({info['z_min']:.0f}-{info['z_max']:.0f} m): night "
                                  f"{info['night']:+.1f}, afternoon {info['afternoon']:+.1f} K/km")
                elif want_lapse:
                    lapse_note = f"lapse rate {LAPSE_RATE_K_PER_KM} K/km (grid too flat)"
                if info["coast_length_km"] is not None:
                    sea_note = (f"sea effect decaying over {info['coast_length_km']:g} km, on the shore: "
                                f"summer afternoons {info['coast_summer_afternoon']:+.1f} K, "
                                f"winter nights {info['coast_winter_night']:+.1f} K")
        elif want_lapse:
            lapse_note = f"lapse rate {LAPSE_RATE_K_PER_KM} K/km"
        lapse_const = LAPSE_RATE_K_PER_KM
        if not (isinstance(lapse_rate, str) and lapse_rate == "grid"):
            lapse_const = float(lapse_rate)
            if gradients is not None:
                gradients = gradients.with_columns(pl.lit(lapse_const).alias("lapse_rate"))
            lapse_note = f"lapse rate {lapse_const:+.1f} K/km" if want_lapse else ""
        coast_len = info["coast_length_km"] if gradients is not None else None
        dc = np.zeros(codes.shape)
        if coast_len is not None and len(nodes):
            c_node = mc.coast_index(_node_distance(nlat, nlon), coast_len)
            c_bldg = mc.coast_index(mc.coast_distance(coast, bx, by), coast_len)
            dc = c_bldg[:, None] - c_node[idx]
            dc[~used] = 0.0
            if not np.any(np.abs(dc) >= 0.01):
                sea_note = ""         # too far from the sea to matter here
        notes = [lapse_note, sea_note]

        # City: each building's night surface excess, once (all years).
        if lst_rasters and urban_excess is None:
            urban_excess = np.full(n, np.nan)
            for path in lst_rasters:
                exc, info_u = mc.night_lst_excess(
                    gdf.geometry, path, dem_dir=dem_dir, coast=coast,
                    coast_length_km=coast_len or 10.0, elevation=b_elev,
                    footprints=lst_footprints)
                if exc is None:
                    log(f"urban heat island: {os.path.basename(path)} skipped ({info_u})")
                    continue
                take = ~np.isfinite(urban_excess) & np.isfinite(exc)
                urban_excess[take] = exc[take]
                log(f"urban heat island: {os.path.basename(path)}: night LST "
                    f"{info_u['per_built_share']:+.1f} K per unit of footprint share, "
                    f"{info_u['per_ndvi']:+.1f} K per unit of NDVI (R² {info_u['r2']:.2f}, "
                    f"{info_u['blocks']} blocks of 100 m); dense blocks "
                    f"{info_u['dense_blocks']:+.1f} K over open land")
            if np.isfinite(urban_excess).any():
                gdf[f"{rs_prefix}lst_night_excess"] = urban_excess
        # ERA5-Land is the open-land reference: no building is cooler than it.
        u_b = (uhi_alpha * np.clip(np.nan_to_num(urban_excess), 0.0, None)
               if urban_excess is not None else np.zeros(n))
        urban = bool(np.any(u_b != 0))
        if urban:
            notes.append(f"urban heat island {uhi_alpha:g} x the night LST excess "
                         f"(buildings {np.percentile(u_b[finite], 50):.1f} K median, "
                         f"{np.percentile(u_b[finite], 95):.1f} K at the 95th percentile)")

        # Stations: a daily correction per point, local offsets per building;
        # wind, irradiance, rain and humidity by month per point.
        scorr, node_factors = None, None
        if stations is not None and len(stations) and len(nodes):
            try:
                scorr, s_note = _station_correction(
                    df, stations, int(year), nlat, nlon, np.column_stack([bx, by]), proj_crs,
                    area, margin_km=station_margin_km, dem_dir=dem_dir, gradients=gradients, lapse_const=lapse_const, coast=coast,
                    coast_len=coast_len, lst_rasters=lst_rasters,
                    lst_footprints=lst_footprints if lst_footprints is not None else gdf.geometry,
                    uhi_alpha=uhi_alpha, uhi_day_share=uhi_day_share, uhi_months=uhi_months,
                    tz_local=tz_local, local_range_m=station_local_range_m,
                    excess_cache=station_excess)
            except Exception as e:  # noqa: BLE001 - the station correction is an extra
                scorr, s_note = None, f"failed ({type(e).__name__}: {e})"
            notes.append(s_note if scorr is not None else f"no station correction ({s_note})")
            if station_factors:
                from hypercadaster_ES import station_factors as sf
                try:
                    field = sf.fit_factors(
                        df, stations, area, margin_km=station_margin_km, dem_dir=dem_dir,
                        variables=None if station_factors is True else station_factors)
                except Exception as e:  # noqa: BLE001 - an extra, as the temperature's
                    field = None
                    notes.append(f"no monthly station factors ({type(e).__name__}: {e})")
                if field:
                    node_factors = field.at(nlat, nlon)
                    notes.append(field.note())
            if scorr is not None:
                used_stations[int(year)] = {
                    "station": [str(v) for v in scorr["stations"]],
                    "offset_max": [float(v) for v in scorr["local_x"]],
                    "offset_min": [float(v) for v in scorr["local_n"]]}
        local = scorr is not None and bool(np.any(scorr["dx"] != 0) or np.any(scorr["dn"] != 0))

        # Per point: the indicators of its buildings' (height, coast, city,
        # station) offsets on a lattice, multilinear in between.
        steps = np.array([elevation_step_m, coast_step, uhi_step_k]
                         + ([station_step_k] * 2 if local else []), float)
        per_node = {stat_key: np.full(codes.shape, np.nan) for stat_key, _ in keep}
        uhi_night = np.zeros(codes.shape)
        n_variants = 0
        acc = None
        if _series_out is not None:
            # point_weather: each point's hourly series, its grid points
            # brought to it exactly and mixed hour by hour.
            ytimes = np.unique(df["time"].to_numpy())
            acc = {"w": np.zeros((n, len(ytimes)))}
            acc.update({c: np.zeros((n, len(ytimes))) for c in _SERIES_BLEND if c in df.columns})
        for j, c in enumerate(nodes.tolist()):
            at = (idx == j) & used
            if not at.any():
                continue
            rows_at = np.nonzero(at)[0]
            P = np.column_stack([dz[at], dc[at], u_b[rows_at]]
                                + ([scorr["dx"][rows_at], scorr["dn"][rows_at]] if local else []))
            q = P / steps
            i0 = np.floor(np.round(q, 9))
            f = q - i0
            corners, wts = [], []
            for bits in np.ndindex(*([2] * len(steps))):
                bit = np.array(bits)
                corners.append(i0 + bit)
                wts.append(np.prod(np.where(bit == 1, f, 1.0 - f), axis=1))
            corners, wts = np.concatenate(corners), np.concatenate(wts)
            m = len(P)
            live = wts > 1e-12
            lattice, inv = np.unique(corners[live], axis=0, return_inverse=True)
            K = lattice * steps
            base = station_timeseries(df, *_decode(c)).sort("time")
            if node_factors is not None:
                from hypercadaster_ES import station_factors as sf
                base = sf.apply_factors(base, {v: a[j] for v, a in node_factors.items()})
            hours = base.select("time")
            if urban:
                G, night = mc.urban_profile(base, tz_local, months=uhi_months, day_share=uhi_day_share)
            else:
                G, night = np.zeros(base.height), np.zeros(base.height, bool)
            pos = None
            if scorr is not None:
                base, pos = _station_stretch(base, scorr, j)
            if gradients is not None:
                g = hours.join(gradients, on="time", how="left")
                lap = g["lapse_rate"].fill_null(lapse_const).to_numpy()
                ct = g["coast_t"].fill_null(0.0).to_numpy()
                ctd = g["coast_td"].fill_null(0.0).to_numpy()
            else:
                lap = np.full(base.height, lapse_const)
                ct = ctd = np.zeros(base.height)
            if acc is not None:
                slot = np.nonzero(at)[1]
                ti = np.searchsorted(ytimes, base["time"].to_numpy())
                for r, row in enumerate(rows_at):
                    dT = dz[row, slot[r]] / 1000.0 * lap + dc[row, slot[r]] * ct + u_b[row] * G
                    if local:
                        dT = dT + scorr["dx"][row] * pos + scorr["dn"][row] * (1.0 - pos)
                    dTd = dz[row, slot[r]] / 1000.0 * DEW_POINT_LAPSE_RATE_K_PER_KM + dc[row, slot[r]] * ctd
                    sh = apply_offsets(base, dT, dTd)
                    w = weights[row, slot[r]]
                    for col in acc:
                        if col == "w":
                            continue
                        v = sh[col].cast(pl.Float64).to_numpy()
                        ok = np.isfinite(v)
                        acc[col][row, ti[ok]] += w * v[ok]
                    acc["w"][row, ti[np.isfinite(sh["airTemperature"].cast(pl.Float64).to_numpy())]] += w
                continue
            stats = {}
            for a in range(0, len(K), 1024):
                Kc = K[a:a + 1024]
                dT = Kc[:, :1] / 1000.0 * lap + Kc[:, 1:2] * ct + Kc[:, 2:3] * G
                if local:
                    dT = dT + Kc[:, 3:4] * pos + Kc[:, 4:5] * (1.0 - pos)
                dTd = Kc[:, :1] / 1000.0 * DEW_POINT_LAPSE_RATE_K_PER_KM + Kc[:, 1:2] * ctd
                part = variant_statistics(base, dT, dTd, hdd_base=hdd_base, cdd_base=cdd_base,
                                          tz_local=tz_local)
                if part is None:      # gaps in the series: one variant at a time
                    tabs = [weather_statistics(apply_offsets(base, dT[i], dTd[i]), hdd_base=hdd_base,
                                               cdd_base=cdd_base, tz_local=tz_local)
                            for i in range(len(Kc))]
                    part = {stat_key: np.array([np.nan if t.get(stat_key) is None
                                                else float(t.get(stat_key)) for t in tabs])
                            for stat_key, _ in keep}
                for stat_key, _ in keep:
                    stats.setdefault(stat_key, []).append(
                        np.asarray(part.get(stat_key, np.full(len(Kc), np.nan)), float))
            n_variants += len(K)
            for stat_key, _ in keep:
                v = np.concatenate(stats[stat_key])
                vals = np.zeros(len(corners))
                vals[live] = v[inv.ravel()]
                w8 = np.where(live, wts, 0.0)
                per_node[stat_key][at] = (vals * w8).reshape(-1, m).sum(axis=0)
            if urban and night.any():
                uhi_night[at] = u_b[rows_at] * float(G[night].mean())

        if acc is not None:
            _series_out[int(year)] = _finish_series(acc, ytimes, blat, blon, mode)
            log(f"{year}: hourly series at {n} points ({len(nodes)} grid points"
                + "".join(f"; {x}" for x in notes if x) + ")")
            continue

        def _blend(vals):
            w = np.where(used & np.isfinite(vals), weights, 0.0)
            wsum = w.sum(axis=1)
            out = np.full(n, np.nan)
            ok = wsum > 0
            out[ok] = (np.nan_to_num(vals[ok]) * w[ok]).sum(axis=1) / wsum[ok]
            return out
        added = {f"{WEATHER_PREFIX}{stem}_{year}": _blend(per_node[stat_key])
                 for stat_key, stem in keep}
        if urban:
            added[f"{WEATHER_PREFIX}urban_heat_island_night_{year}"] = _blend(uhi_night)
        gdf = utils.add_columns(gdf, added)
        moved = used & (dz != 0)
        log(f"{year}: added {len(keep)} indicators ({len(nodes)} grid points, {interpolation}"
            + (f"; height differences {np.min(dz[moved]):.0f} to {np.max(dz[moved]):.0f} m"
               if moved.any() else "")
            + "".join(f"; {x}" for x in notes if x)
            + f"; {n_variants} series)")

    if used_stations:
        # The stations each year was aligned to and what each still differs by
        # (``station_layer``; plain lists, so frames compare and concatenate).
        gdf.attrs["weather_stations_used"] = used_stations
    return gdf
