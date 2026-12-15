# -*- coding: utf-8 -*-
"""Validation of the climate layer against weather stations.

The daily maximum and minimum air temperature of a network of stations is
compared with what :func:`hypercadaster_ES.weather.join_weather` gives at each
station's position, for the same year, with the corrections added one at a
time (ERA5-Land alone, + elevation, + sea, + city), so each one's contribution
is measured. Two networks:

- ``"aemet"``: AEMET OpenData (https://opendata.aemet.es), all of Spain;
  :func:`aemet_stations` / :func:`aemet_daily` (cached under
  ``{wd}/weather/aemet``). Needs an API key (free:
  https://opendata.aemet.es/centrodedescargas/altaUsuario) in the
  ``AEMET_API_KEY`` environment variable.
- ``"xema"``: the automatic stations of the Servei Meteorològic de Catalunya
  (XEMA), from the Generalitat's open data portal (no key): its half-hourly
  maxima and minima are reduced to daily values; :func:`xema_stations` /
  :func:`xema_daily` (cached under ``{wd}/weather/xema``).

Then :func:`station_indicators`: per station, the indicators a station reports
(mean daily max / min, annual extremes, tropical nights, frost and hot days);
:func:`validate_weather`: the same indicators modelled at the stations, and
:func:`validation_summary`: bias, centred RMSE and correlation per variant.
"""
import json
import os
import time

import numpy as np
import pandas as pd

from hypercadaster_ES import utils

AEMET_BASE = "https://opendata.aemet.es/opendata"
#: Daily values per request of the all-stations endpoint (AEMET caps the range).
AEMET_WINDOW_DAYS = 15
#: Indicators compared: station column -> join_weather statistic key.
COMPARED = {"tx_mean": "tx_mean", "tn_mean": "tn_mean", "txx": "t_max", "tnn": "t_min",
            "tropical_nights_air": "tropical_nights_air", "frost_days": "frost_days",
            "hot_days": "hot_days"}


#: Socrata resources of the SMC's XEMA network on analisi.transparenciacatalunya.cat.
XEMA_BASE = "https://analisi.transparenciacatalunya.cat/resource"
XEMA_DATA = "nzvn-apee"         # half-hourly readings since 2009
XEMA_STATIONS = "yqwd-vj5e"     # station metadata
#: XEMA variable codes: maximum / minimum air temperature of each half hour.
XEMA_TX, XEMA_TN = "40", "42"
#: Half-hour readings a day needs (of 48) to give a daily max / min.
XEMA_MIN_READINGS = 40
#: XEMA variables of the daily means (:func:`xema_daily_means`): code ->
#: (column, reduction). Wind speed at 10 m (m/s), air temperature (°C),
#: relative humidity (%), precipitation (mm), global irradiance (W/m²).
XEMA_MEANS = {"30": ("wind", "avg"), "32": ("tmean", "avg"), "33": ("rh", "avg"),
              "35": ("prec", "sum"), "36": ("ghi", "avg")}
#: Days after which a cached year still in progress is downloaded again.
PARTIAL_YEAR_REFRESH_DAYS = 3


def _fresh(path, year):
    """Whether a cached year of station data can be used: a past year always,
    the current one (still filling) for :data:`PARTIAL_YEAR_REFRESH_DAYS`."""
    if not os.path.exists(path):
        return False
    if int(year) < pd.Timestamp.today().year:
        return True
    return (time.time() - os.path.getmtime(path)) < PARTIAL_YEAR_REFRESH_DAYS * 86400


def dew_point(t, rh):
    """Dew point (°C) of air temperature ``t`` (°C) and relative humidity
    ``rh`` (%), Magnus (the coefficients of the ERA5-Land transformation)."""
    t = np.asarray(t, float)
    rh = np.clip(np.asarray(rh, float), 0.1, 100.0)
    g = np.log(rh / 100.0) + 17.67 * t / (243.5 + t)
    return 243.5 * g / (17.67 - g)


def aemet_dir_(wd):
    """Cache directory of the AEMET downloads."""
    return f"{wd}/weather/aemet"


def xema_dir_(wd):
    """Cache directory of the XEMA (Servei Meteorològic de Catalunya) downloads."""
    return f"{wd}/weather/xema"


def stations_dir_(wd, source):
    """Cache directory of a station network (``"aemet"`` or ``"xema"``)."""
    return {"aemet": aemet_dir_, "xema": xema_dir_}[source](wd)


def aemet_api_key():
    """The AEMET OpenData API key, from the ``AEMET_API_KEY`` environment
    variable; a clear error when it is not set."""
    key = os.environ.get("AEMET_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "AEMET OpenData API key not found. Request one (free) at "
            "https://opendata.aemet.es/centrodedescargas/altaUsuario and store it in the "
            "AEMET_API_KEY environment variable, e.g. `export AEMET_API_KEY=...` in "
            "~/.bashrc or your secrets manager, then restart the session.")
    return key


def _aemet_get(path, key, retries=8, pause=2.0):
    """GET an AEMET OpenData endpoint (two steps: metadata, then the ``datos``
    URL). ``[]`` when AEMET has no data for it; retries when rate-limited."""
    import requests
    headers = {"api_key": key, "cache-control": "no-cache"}
    wait = 10.0
    for _ in range(retries):
        r = requests.get(AEMET_BASE + path, headers=headers, timeout=60)
        if r.status_code == 429:
            time.sleep(wait)
            wait = min(wait * 2, 120)
            continue
        meta = r.json()
        estado = int(meta.get("estado", r.status_code))
        if estado == 404:
            return []
        if estado == 429:
            time.sleep(wait)
            wait = min(wait * 2, 120)
            continue
        if estado == 401:
            raise RuntimeError(
                f"AEMET rejected the API key: {meta.get('descripcion', '')} Renew it (or "
                "request a new one) at https://opendata.aemet.es/centrodedescargas/altaUsuario "
                "and update AEMET_API_KEY.")
        if estado != 200:
            raise RuntimeError(f"AEMET {path}: {estado} {meta.get('descripcion', '')}")
        d = requests.get(meta["datos"], timeout=120)
        if d.status_code == 429:
            time.sleep(wait)
            wait = min(wait * 2, 120)
            continue
        time.sleep(pause)
        return json.loads(d.content.decode("latin-1"))
    raise RuntimeError(f"AEMET {path}: still rate-limited after {retries} attempts")


def _dms(v):
    """``"412342N"`` -> 41.395 (degrees, minutes, seconds and hemisphere)."""
    v = str(v).strip()
    hemi, digits = v[-1], v[:-1]
    deg, mins, secs = int(digits[:-4]), int(digits[-4:-2]), int(digits[-2:])
    out = deg + mins / 60 + secs / 3600
    return -out if hemi in "SW" else out


def _num(s):
    """AEMET numbers (``"12,3"``; ``"Ip"`` = trace) as floats (NaN when absent)."""
    if s is None:
        return np.nan
    s = str(s).strip().replace(",", ".")
    if s in ("", "Ip", "Acum", "Varias"):
        return 0.0 if s == "Ip" else np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def aemet_stations(cache_dir, update=False, key=None):
    """The AEMET climatological stations: a GeoDataFrame (EPSG:4326) with
    ``indicativo``, ``nombre``, ``provincia``, ``altitud`` (m)."""
    import geopandas as gpd
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "aemet_stations.json")
    if update or not os.path.exists(path):
        rows = _aemet_get("/api/valores/climatologicos/inventarioestaciones/todasestaciones",
                          key or aemet_api_key())
        with open(path, "w") as f:
            json.dump(rows, f)
    with open(path) as f:
        st = pd.DataFrame(json.load(f))
    st["lat"] = st["latitud"].map(_dms)
    st["lon"] = st["longitud"].map(_dms)
    st["altitud"] = pd.to_numeric(st["altitud"], errors="coerce")
    return gpd.GeoDataFrame(st[["indicativo", "nombre", "provincia", "altitud", "lat", "lon"]],
                            geometry=gpd.points_from_xy(st["lon"], st["lat"]), crs="EPSG:4326")


def aemet_daily(cache_dir, year, update=False, key=None, window_days=AEMET_WINDOW_DAYS):
    """A calendar year of AEMET daily values of every station (cached as
    ``aemet_daily_{year}.parquet``): ``indicativo``, ``fecha``, ``tmed``,
    ``tmax``, ``tmin`` (°C), ``prec`` (mm), ``hrMedia`` (%), ``velmedia``
    (mean wind speed, m/s). A cache without ``velmedia`` (an older version)
    is downloaded again."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"aemet_daily_{int(year)}.parquet")
    if _fresh(path, year) and not update:
        df = pd.read_parquet(path)
        if "velmedia" in df.columns:
            return df
    key = key or aemet_api_key()
    start, end = pd.Timestamp(int(year), 1, 1), pd.Timestamp(int(year), 12, 31)
    frames, t = [], start
    while t <= end:
        t1 = min(t + pd.Timedelta(days=window_days - 1), end)
        utils.log_detail(f"AEMET daily values {t:%Y-%m-%d} to {t1:%Y-%m-%d}")
        rows = _aemet_get(f"/api/valores/climatologicos/diarios/datos/fechaini/"
                          f"{t:%Y-%m-%d}T00:00:00UTC/fechafin/{t1:%Y-%m-%d}T23:59:59UTC/"
                          f"todasestaciones", key)
        if rows:
            frames.append(pd.DataFrame(rows))
        t = t1 + pd.Timedelta(days=1)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    cols = ["tmed", "tmax", "tmin", "prec", "hrMedia", "velmedia"]
    for c in cols:
        df[c] = df[c].map(_num) if c in df.columns else np.nan
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df[["indicativo", "fecha"] + cols].drop_duplicates(["indicativo", "fecha"])
    df.to_parquet(path)
    return df


def _xema_get(resource, params, retries=5):
    """GET a Socrata query of the Generalitat's open data portal (JSON rows)."""
    import requests
    wait = 10.0
    for i in range(retries):
        try:
            r = requests.get(f"{XEMA_BASE}/{resource}.json", params=params, timeout=600)
            if r.status_code == 200:
                return r.json()
            err = f"{r.status_code} {r.text[:200]}"
        except requests.RequestException as e:
            err = str(e)
        if i < retries - 1:
            time.sleep(wait)
            wait = min(wait * 2, 120)
    raise RuntimeError(f"XEMA {resource}: {err}")


def xema_stations(cache_dir, update=False):
    """The XEMA automatic weather stations (operational and dismantled): a
    GeoDataFrame (EPSG:4326) with ``indicativo`` (the XEMA code), ``nombre``,
    ``provincia`` (upper case, as AEMET's), ``altitud`` (m)."""
    import geopandas as gpd
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "xema_stations.json")
    if update or not os.path.exists(path):
        rows = _xema_get(XEMA_STATIONS, {"$limit": 5000})
        with open(path, "w") as f:
            json.dump(rows, f)
    with open(path) as f:
        st = pd.DataFrame(json.load(f))
    st = pd.DataFrame({
        "indicativo": st["codi_estacio"], "nombre": st["nom_estacio"],
        "provincia": st["nom_provincia"].str.upper(),
        "altitud": pd.to_numeric(st["altitud"], errors="coerce"),
        "lat": pd.to_numeric(st["latitud"], errors="coerce"),
        "lon": pd.to_numeric(st["longitud"], errors="coerce")}).dropna(subset=["lat", "lon"])
    return gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st["lon"], st["lat"]),
                            crs="EPSG:4326")


def xema_daily(cache_dir, year, update=False, min_readings=XEMA_MIN_READINGS):
    """A calendar year of XEMA daily maximum / minimum air temperature of every
    station (cached as ``xema_daily_{year}.parquet``): ``indicativo``,
    ``fecha``, ``tmax``, ``tmin`` (°C). The daily values are the maximum of the
    half-hourly maxima and the minimum of the half-hourly minima of the UTC day
    (the network's time), reduced on the portal (one query a month); a day with
    fewer than ``min_readings`` half hours is left out."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"xema_daily_{int(year)}.parquet")
    if _fresh(path, year) and not update:
        return pd.read_parquet(path)
    frames = []
    for m in range(1, 13):
        t0 = pd.Timestamp(int(year), m, 1)
        t1 = t0 + pd.offsets.MonthEnd(0)
        utils.log_detail(f"XEMA daily values {t0:%Y-%m}")
        rows = _xema_get(XEMA_DATA, {
            "$select": "codi_estacio, codi_variable, date_trunc_ymd(data_lectura) as dia, "
                       "max(valor_lectura) as vmax, min(valor_lectura) as vmin, count(*) as n",
            "$where": f"codi_variable in ('{XEMA_TX}', '{XEMA_TN}') AND data_lectura between "
                      f"'{t0:%Y-%m-%d}T00:00:00' and '{t1:%Y-%m-%d}T23:59:59'",
            "$group": "codi_estacio, codi_variable, dia",
            "$limit": 50000})
        if rows:
            frames.append(pd.DataFrame(rows))
    d = pd.concat(frames, ignore_index=True)
    for c in ("vmax", "vmin", "n"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["n"] >= min_readings]
    d["fecha"] = pd.to_datetime(d["dia"])
    tx = d[d["codi_variable"] == XEMA_TX].set_index(["codi_estacio", "fecha"])["vmax"]
    tn = d[d["codi_variable"] == XEMA_TN].set_index(["codi_estacio", "fecha"])["vmin"]
    df = pd.concat({"tmax": tx, "tmin": tn}, axis=1).reset_index()
    df = df.rename(columns={"codi_estacio": "indicativo"}).sort_values(["indicativo", "fecha"])
    df = df.reset_index(drop=True)
    df.to_parquet(path)
    return df


def xema_daily_means(cache_dir, year, update=False, min_readings=XEMA_MIN_READINGS):
    """A calendar year of XEMA daily means of every station (cached as
    ``xema_daily_means_{year}.parquet``): ``indicativo``, ``fecha`` (UTC day),
    ``wind`` (mean wind speed at 10 m, m/s), ``tmean`` (°C), ``rh`` (%),
    ``prec`` (mm) and ``ghi`` (global irradiation, kWh/m²: the mean
    irradiance x 24 h), reduced on the portal (one query a month); a day with
    fewer than ``min_readings`` half hours of a variable leaves it NaN."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"xema_daily_means_{int(year)}.parquet")
    if _fresh(path, year) and not update:
        return pd.read_parquet(path)
    from concurrent.futures import ThreadPoolExecutor

    def _month_var(job):
        t0, code = job
        t1 = t0 + pd.offsets.MonthEnd(0)
        rows = _xema_get(XEMA_DATA, {
            "$select": "codi_estacio, codi_variable, date_trunc_ymd(data_lectura) as dia, "
                       "avg(valor_lectura) as vavg, sum(valor_lectura) as vsum, count(*) as n",
            "$where": f"codi_variable = '{code}' AND data_lectura between "
                      f"'{t0:%Y-%m-%d}T00:00:00' and '{t1:%Y-%m-%d}T23:59:59'",
            "$group": "codi_estacio, codi_variable, dia",
            "$limit": 50000})
        return pd.DataFrame(rows) if rows else None

    # A month and variable per query (~30 s each on the portal), a few at once.
    jobs = [(pd.Timestamp(int(year), m, 1), code) for m in range(1, 13) for code in XEMA_MEANS
            if pd.Timestamp(int(year), m, 1) <= pd.Timestamp.today()]
    utils.log_detail(f"XEMA daily means {year}: {len(jobs)} queries")
    with ThreadPoolExecutor(max_workers=6) as ex:
        frames = [f for f in ex.map(_month_var, jobs) if f is not None]
    cols = [c for c, _ in XEMA_MEANS.values()]
    if not frames:
        return pd.DataFrame(columns=["indicativo", "fecha", *cols])
    d = pd.concat(frames, ignore_index=True)
    for c in ("vavg", "vsum", "n"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["n"] >= min_readings]
    d["fecha"] = pd.to_datetime(d["dia"])
    parts = {}
    for code, (col, how) in XEMA_MEANS.items():
        v = d[d["codi_variable"] == code].set_index(["codi_estacio", "fecha"])
        v = v["vsum"] * 48.0 / v["n"] if how == "sum" else v["vavg"]   # a sum over the whole day
        parts[col] = v * 24.0 / 1000.0 if col == "ghi" else v
    df = pd.concat(parts, axis=1).reset_index()
    df = df.rename(columns={"codi_estacio": "indicativo"}).sort_values(["indicativo", "fecha"])
    df = df.reset_index(drop=True)
    df.to_parquet(path)
    return df


def station_daily(wd, source, year, key=None, means=False):
    """A year of daily max / min of a station network (``"aemet"`` or
    ``"xema"``). ``means=True`` adds, where the network has them, the daily
    means the other corrections use: ``wind`` (m/s), ``tmean`` (°C), ``rh``
    (%), ``td`` (dew point of the daily means, °C), ``prec`` (mm) and ``ghi``
    (kWh/m², XEMA only)."""
    if source == "aemet":
        d = aemet_daily(aemet_dir_(wd), year, key=key)
        if means:
            d = d.assign(wind=d.get("velmedia", np.nan), tmean=d["tmed"], rh=d["hrMedia"],
                         ghi=np.nan)
    elif source == "xema":
        d = xema_daily(xema_dir_(wd), year)
        if means:
            m = xema_daily_means(xema_dir_(wd), year)
            d = d.merge(m, on=["indicativo", "fecha"], how="outer")
    else:
        raise ValueError(f"unknown station source {source!r} (aemet or xema)")
    if means:
        d["td"] = dew_point(d["tmean"], d["rh"])
    return d


def _sources(source):
    return [source] if isinstance(source, str) else list(dict.fromkeys(source))


def station_inventory(wd, source, key=None):
    """The stations of a network (``"aemet"`` or ``"xema"``), or of several
    (a sequence of them), as :func:`aemet_stations` plus a ``source``
    column."""
    import geopandas as gpd
    parts = []
    for src in _sources(source):
        if src == "aemet":
            st = aemet_stations(aemet_dir_(wd), key=key)
        elif src == "xema":
            st = xema_stations(xema_dir_(wd))
        else:
            raise ValueError(f"unknown station source {src!r} (aemet or xema)")
        parts.append(st.assign(source=src))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:4326")


def station_indicators(daily, min_days=350):
    """Per station, from its daily values: ``n_days``, ``tx_mean`` / ``tn_mean``
    (mean daily max / min), ``txx`` / ``tnn`` (annual extremes),
    ``tropical_nights_air`` (min >= 20 °C), ``frost_days`` (min < 0 °C),
    ``hot_days`` (max >= 30 °C). Stations with fewer than ``min_days`` days
    with both max and min are left out (a count would be short). With the
    daily means (:func:`station_daily` ``means=True``), also ``wind_mean``
    (m/s), ``rh_mean`` (%), ``precipitation`` (mm) and ``ghi`` (kWh/m²), each
    from a station with ``min_days`` days of it."""
    d = daily.dropna(subset=["tmax", "tmin"])
    g = d.groupby("indicativo")
    out = pd.DataFrame({
        "n_days": g.size(), "tx_mean": g["tmax"].mean(), "tn_mean": g["tmin"].mean(),
        "txx": g["tmax"].max(), "tnn": g["tmin"].min(),
        "tropical_nights_air": g["tmin"].apply(lambda v: int((v >= 20).sum())),
        "frost_days": g["tmin"].apply(lambda v: int((v < 0).sum())),
        "hot_days": g["tmax"].apply(lambda v: int((v >= 30).sum()))})
    out = out[out["n_days"] >= min_days]
    extra = {}
    for k, (col, how) in STATION_MEANS.items():
        if col in daily.columns:
            gg = daily.dropna(subset=[col]).groupby("indicativo")[col]
            v = gg.mean() if how == "mean" else gg.sum()
            extra[k] = v[gg.size() >= min_days]
    if extra:
        out = out.join(pd.DataFrame(extra), how="outer")
    out.index.name = "indicativo"
    return out.reset_index()


#: The model variants: each adds a correction (``join_weather`` arguments built
#: by :func:`validate_weather`). ``stations_cv``: + the station correction
#: fitted without the station scored (k-fold); ``stations``: fitted with it
#: (how close the model gets where a station exists).
VARIANTS = ("era5_land", "elevation", "elevation_sea", "elevation_sea_city", "stations_cv",
            "stations")


def validate_weather(wd, year, stations, lst_rasters=None, lst_footprints=None,
                     neighbourhood_m=300.0, min_days=350, search_deg=0.1, key=None, verbose=True,
                     source="aemet", station_correction=True, cv_folds=5, seed=0,
                     cv_exclusion_m=1000.0):
    """Station indicators of ``year`` against the climate layer at the
    stations, with the corrections added one at a time.

    Parameters
    ----------
    wd : str
        Working directory (ERA5-Land, DEM, census tracts and AEMET caches).
    year : int
        Calendar year (complete, and in ERA5-Land).
    stations : geopandas.GeoDataFrame
        Subset of :func:`station_inventory` (e.g. a province, or those in a
        box) of the ``source`` network(s).
    lst_rasters, lst_footprints
        MODIS fusion rasters and the cadastral footprints, for the urban heat
        island (``join_weather``); without them the last variant equals the
        previous one.
    neighbourhood_m : float, default 300
        Radius around each station whose night LST gives its heat island.
    search_deg : float, default 0.1
        Margin of the ERA5-Land grid around each province's stations (each
        province is modelled on its own grid, as a merge of its area would be).
    source : {"aemet", "xema"} or a sequence of them, default "aemet"
        The station network(s) (:func:`station_daily`). With both, every
        station of either is scored and the correction uses both.
    station_correction : bool, default True
        Also score the station correction (``join_weather(stations=)``) on the
        same network(s): ``stations_cv``, each station modelled by a correction
        fitted without it (``cv_folds`` folds of the stations scored, random
        with ``seed``), and ``stations``, fitted with all.
    cv_exclusion_m : float, default 1000
        In ``stations_cv``, the stations this close to a held-out one are left
        out of its training too (the other network's station in the same
        weather park would otherwise give it away).

    Returns
    -------
    pandas.DataFrame
        One row per station with ``obs_{indicator}`` and
        ``{variant}_{indicator}`` columns (:data:`COMPARED`, :data:`VARIANTS`).
    """
    from hypercadaster_ES import weather
    sources = _sources(source)
    if "source" not in stations:
        if len(sources) > 1:
            raise ValueError("stations of several networks need a 'source' column "
                             "(station_inventory adds it)")
        stations = stations.assign(source=sources[0])
    obs = pd.concat([station_indicators(station_daily(wd, s, year, key=key), min_days=min_days)
                     .assign(source=s) for s in sources if (stations["source"] == s).any()],
                    ignore_index=True)
    st = stations.merge(obs, on=["source", "indicativo"], how="inner")
    if st.empty:
        raise ValueError("no station with a whole year of daily values")
    dem, census = utils.DEM_raster_dir_(wd), utils.census_tracts_dir_(wd)
    kwargs = {"era5_land": {}, "elevation": dict(dem_dir=dem),
              "elevation_sea": dict(dem_dir=dem, census_dir=census),
              "elevation_sea_city": dict(dem_dir=dem, census_dir=census, lst_rasters=lst_rasters,
                                         lst_footprints=lst_footprints)}
    stems = {**weather.WEATHER_INDICATORS, **weather.STATION_INDICATORS}
    variants = VARIANTS if station_correction else VARIANTS[:4]
    obs_all = None
    if station_correction:
        from hypercadaster_ES import station_correction as sc
        obs_all = sc.load_observations(wd, [int(year)], source=sources, key=key)
        if obs_all is not None:
            xy_all = obs_all.stations.to_crs(25831).geometry
            xy_all = np.c_[xy_all.x.to_numpy(), xy_all.y.to_numpy()]
        if obs_all is None:
            variants = VARIANTS[:4]
    rng = np.random.default_rng(seed)
    parts = []
    for _, grp in st.groupby("provincia"):
        grp = grp.reset_index(drop=True)
        pts = grp.to_crs(25831)
        pts["elevation"] = pts["altitud"]
        pts = pts.set_geometry(pts.buffer(neighbourhood_m))
        lon, lat = grp["lon"].astype(float), grp["lat"].astype(float)
        box = [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())]
        common = dict(years=[int(year)], use_point_location=False, bbox=box, search_deg=search_deg,
                      indicators=list(dict.fromkeys(COMPARED.values())), verbose=verbose)
        out = grp.drop(columns="geometry").rename(columns={c: f"obs_{c}" for c in COMPARED})
        last = kwargs["elevation_sea_city"]

        def _columns(r, v, rows):
            for c, key_ in COMPARED.items():
                out.loc[rows, f"{v}_{c}"] = r[f"{weather.WEATHER_PREFIX}{stems[key_]}_{int(year)}"].to_numpy()

        for v in variants:
            if v == "stations":
                r = weather.join_weather(pts, utils.weather_era5_dir_(wd), **common, **last,
                                         stations=obs_all)
                _columns(r, v, out.index)
                continue
            if v == "stations_cv":
                ids = (grp["source"] + ":" + grp["indicativo"].astype(str)).to_numpy()
                gxy = grp.to_crs(25831).geometry
                gxy = np.c_[gxy.x.to_numpy(), gxy.y.to_numpy()]
                fold = rng.permutation(len(grp)) % max(1, int(cv_folds))
                for f in np.unique(fold):
                    held = fold == f
                    near = (sc._distances(xy_all, gxy[held]) <= cv_exclusion_m).any(axis=1)
                    near = set(obs_all.stations["station"].to_numpy()[near])
                    train = obs_all.subset(set(obs_all.stations["station"]) - set(ids[held]) - near)
                    r = weather.join_weather(pts[held].reset_index(drop=True),
                                             utils.weather_era5_dir_(wd), **common, **last,
                                             stations=train)
                    _columns(r, v, out.index[held])
                continue
            r = weather.join_weather(pts, utils.weather_era5_dir_(wd), **common, **kwargs[v])
            _columns(r, v, out.index)
            col = f"{weather.WEATHER_PREFIX}urban_heat_island_night_{int(year)}"
            if col in r:
                out["urban_heat_island_night"] = r[col].to_numpy()
        parts.append(out)
    out = pd.concat(parts, ignore_index=True)
    return out


def validation_summary(table, outlier_mads=4.0):
    """Per indicator and variant: ``n``, ``bias`` (model − station),
    ``crmse`` (RMSE after removing the bias: the error in the spatial pattern)
    and ``r`` (Pearson), leaving out the stations more than ``outlier_mads``
    robust deviations from the median error of the first variant (siting or
    sensor problems)."""
    rows = []
    for c in COMPARED:
        if f"obs_{c}" not in table:
            continue
        obs = table[f"obs_{c}"].to_numpy(float)
        e0 = table[f"{VARIANTS[0]}_{c}"].to_numpy(float) - obs
        ok = np.isfinite(e0)
        med = np.nanmedian(e0)
        mad = 1.4826 * np.nanmedian(np.abs(e0 - med))
        if mad > 0:
            ok &= np.abs(e0 - med) <= outlier_mads * mad
        for v in VARIANTS:
            if f"{v}_{c}" not in table:
                continue
            m = table[f"{v}_{c}"].to_numpy(float)
            k = ok & np.isfinite(m)
            e = m[k] - obs[k]
            r = np.corrcoef(m[k], obs[k])[0, 1] if k.sum() > 2 and np.std(m[k]) > 0 else np.nan
            rows.append({"indicator": c, "variant": v, "n": int(k.sum()), "bias": e.mean(),
                         "crmse": np.sqrt(((e - e.mean()) ** 2).mean()), "r": r})
    return pd.DataFrame(rows)


#: The indicators a station reports and their climate-layer stems
#: (``we__{stem}_{year}``): :func:`station_indicators` key -> weather stem.
STATION_STEMS = {"tx_mean": "air_temperature_daily_max_mean",
                 "tn_mean": "air_temperature_daily_min_mean",
                 "txx": "air_temperature_max", "tnn": "air_temperature_min",
                 "tropical_nights_air": "tropical_nights_air", "frost_days": "frost_days",
                 "hot_days": "hot_days", "wind_mean": "wind_speed_mean",
                 "rh_mean": "relative_humidity_mean", "precipitation": "precipitation",
                 "ghi": "ghi"}
#: Annual values of the stations' daily means (:func:`station_indicators`):
#: name -> (daily column, reduction).
STATION_MEANS = {"wind_mean": ("wind", "mean"), "rh_mean": ("rh", "mean"),
                 "precipitation": ("prec", "sum"), "ghi": ("ghi", "sum")}


def station_layer(gdf, wd, stations, years, bbox=None, indicators=None,
                  neighbourhood_m=300.0, **join_kwargs):
    """The weather stations a climate layer was aligned to, with the layer's
    indicators at each of them and what each station measured.

    Each station of ``stations`` (:func:`station_correction.load_observations`)
    within the area of analysis (``bbox``, WGS84, else the extent of ``gdf``,
    widened as the correction does) is modelled as a building there:
    :func:`hypercadaster_ES.weather.join_weather` with the same arguments as the
    buildings' join (``years``, ``indicators``, ``join_kwargs``: ``dem_dir``,
    ``census_dir``, ``lst_rasters``, ``hdd_base``...), at the station's own
    height, with the night LST excess of the buildings of ``gdf`` within
    ``neighbourhood_m`` and the same station correction, so its values are what
    the layer gives where the station stands. Only the stations the correction
    used (in any of the years) are kept.

    Returns a GeoDataFrame of points (``gdf``'s CRS) with ``station``,
    ``source``, ``name``, ``altitude_m``, the ``we__{indicator}_{year}`` columns
    (the requested indicators plus those a station reports,
    :data:`STATION_STEMS`), ``station_offset_max_{year}`` /
    ``station_offset_min_{year}`` (K: what the station still differs by after
    the daily correction, applied to the buildings around it) and, per year
    with at least 350 days, the observed ``obs_{indicator}_{year}``
    (:func:`station_indicators`); ``None`` without stations used.
    """
    import geopandas as gpd
    from hypercadaster_ES import station_correction as sc
    from hypercadaster_ES import weather
    if stations is None or not len(stations) or gdf is None or not len(gdf):
        return None
    crs = gdf.crs if (gdf.crs is not None and gdf.crs.is_projected) else "EPSG:25831"
    if bbox is None:
        c = gpd.GeoSeries(gdf.geometry.centroid, crs=gdf.crs).to_crs(4326)
        bbox = [float(c.x.min()), float(c.y.min()), float(c.x.max()), float(c.y.max())]
    st = stations.stations
    st = st[sc.area_stations(st, bbox, join_kwargs.get("station_margin_km"))].reset_index(drop=True)
    if st.empty:
        return None
    pts = st.to_crs(crs)
    points = pts.geometry.copy()
    pts["elevation"] = pd.to_numeric(pts["altitud"], errors="coerce")
    pts = pts.set_geometry(pts.buffer(neighbourhood_m))
    stems = list(weather.WEATHER_INDICATORS.values()) if indicators is None else list(indicators)
    stems = list(dict.fromkeys(stems + list(STATION_STEMS.values())))
    kw = {k: v for k, v in join_kwargs.items() if k not in ("use_point_location", "verbose")}
    r = weather.join_weather(pts, utils.weather_era5_dir_(wd), years=years, bbox=list(bbox),
                             indicators=stems, lst_footprints=gdf.geometry, stations=stations,
                             verbose=False, **kw)
    used = r.attrs.get("weather_stations_used") or {}
    if not used:
        return None
    out = pd.DataFrame({"station": st["station"].to_numpy(), "source": st["source"].to_numpy(),
                        "name": st["nombre"].to_numpy(),
                        "altitude_m": pd.to_numeric(st["altitud"], errors="coerce").to_numpy()})
    we = [c for c in r.columns if str(c).startswith(weather.WEATHER_PREFIX)]
    out[we] = r[we].to_numpy()
    for year, u in sorted(used.items()):
        off = pd.DataFrame(u).set_index("station")
        out[f"station_offset_max_{year}"] = out["station"].map(off["offset_max"])
        out[f"station_offset_min_{year}"] = out["station"].map(off["offset_min"])
        d = stations.daily
        d = d[pd.to_datetime(d["fecha"]).dt.year == int(year)]
        ind = station_indicators(d.rename(columns={"station": "indicativo"})).set_index("indicativo")
        for k in ["n_days"] + list(STATION_STEMS):
            out[f"obs_{k}_{year}"] = out["station"].map(ind[k]) if k in ind else np.nan
    keep = out["station"].isin({s for u in used.values() for s in u["station"]}).to_numpy()
    return gpd.GeoDataFrame(out[keep].reset_index(drop=True),
                            geometry=points[keep].reset_index(drop=True), crs=crs)


def station_layer_to_attrs(layer):
    """:func:`station_layer` as plain lists (``GeoDataFrame.attrs`` must
    compare and deep-copy cheaply)."""
    if layer is None or not len(layer):
        return None
    cols = [c for c in layer.columns if c != layer.geometry.name]
    return {"crs": layer.crs.to_string(), "wkb": layer.geometry.to_wkb(hex=True).tolist(),
            "columns": {c: [None if (isinstance(v, float) and np.isnan(v)) else
                            (v.item() if hasattr(v, "item") else v) for v in layer[c].tolist()]
                        for c in cols}}


def station_layer_from_attrs(obj):
    """The GeoDataFrame of :func:`station_layer_to_attrs` (``None`` passes)."""
    import geopandas as gpd
    if not obj:
        return None
    return gpd.GeoDataFrame(pd.DataFrame(obj["columns"]),
                            geometry=gpd.GeoSeries.from_wkb(obj["wkb"]), crs=obj["crs"])
