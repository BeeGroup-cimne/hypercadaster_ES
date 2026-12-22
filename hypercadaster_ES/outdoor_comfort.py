# -*- coding: utf-8 -*-
"""Heat stress of a pedestrian in the street: mean radiant temperature and UTCI.

The climate layer (:mod:`hypercadaster_ES.weather`) brings the air temperature
and humidity to each building, but a person in the street also feels the sun,
the shade of buildings and trees, and the heat the walls and pavement give off.
That radiant load is what street trees cut most, and it holds even when drought
stops them cooling the air (Segura-Barrero et al., 2026, Urban Climate 68,
103086). This module computes it from the LiDAR of the area, in the spirit of
SOLWEIG (Lindberg et al., 2008, Int. J. Biometeorol. 52: 697-713), with the
equations written out here:

1. **Terrain** (:func:`lidar_terrain`): DSM, DSM without vegetation, DEM and
   the LiDAR classes of a Catalan municipality from the ICGC territorial
   LiDAR, built by greenshadow (cadastral footprints correcting the building
   class), and its trees resolved into semi-transparent crowns.
2. **Views** (:func:`sky_views`): for every pedestrian (1.1 m above the
   ground outside buildings), rays to a set of sky directions marched through
   that surface (greenshadow's canopy ray-march): the share of the sky it sees,
   of tree crowns and of walls / terrain, for the ground below it and for a
   standing body's sides.
3. **Sun** (:func:`sun_bins`, :func:`beam_fractions`): the sun positions of the
   hours analysed, binned (``sun_step_deg``), and for each bin the share of the
   direct beam reaching each pedestrian (opaque shadows of buildings and
   terrain, Beer-Lambert extinction through crowns, by month).
4. **Radiation and comfort** (:func:`mean_radiant_temperature`, :func:`utci`):
   the short- and long-wave fluxes from six directions on a standing person
   (absorptivities 0.7 / 0.97, angular factors 0.22 sides / 0.06 up and down),
   walls and pavement warmed by the sun as in SOLWEIG, then UTCI from the
   air temperature, humidity, wind at the street and Tmrt.
5. **Indicators** (:func:`outdoor_comfort_for_area`): per pedestrian point
   (a ``point_step_m`` grid), statistics over the hours: mean Tmrt and UTCI of
   the afternoon, hours and days of strong / very strong / extreme heat
   stress, share of the day in shade; written as a GeoTIFF and summarised
   per building surroundings, grid cell or street.

The weather is :func:`hypercadaster_ES.weather.point_weather` at the centre of
each LiDAR tile (ERA5-Land with the elevation, sea and station corrections).
"""
import os

import numpy as np

from hypercadaster_ES import utils

#: Pedestrian eye-level height (m) of the views and shadows (the UTCI and Tmrt
#: reference height of a standing person's centre of gravity).
PEDESTRIAN_HEIGHT_M = 1.1
#: ICGC LiDAR classes counted as buildings (ASPRS 6, bridge decks 17, the
#: ICGC's other constructions 77) - no pedestrian on them.
BUILDING_CLASSES = (6, 17, 77)
#: ICGC LiDAR water class.
WATER_CLASS = 9


def _log(verbose, msg):
    if verbose:
        utils.log_step(msg)


# --------------------------------------------------------------------------- #
# 1. Terrain
# --------------------------------------------------------------------------- #
def _shim_icgc_tile_index():
    """The ICGC LiDAR tile index is now plain RFC 7946 GeoJSON (WGS84, no
    ``crs`` member), but greenshadow <= 1.4.0 reads a missing ``crs`` as
    EPSG:25831 and so matches no tile. Bring such an index to EPSG:25831,
    where greenshadow buffers and plots it in metres."""
    import shapely
    from pyproj import Transformer
    from greenshadow import lidar, utils as gs_utils
    if getattr(lidar, "_hc_tile_index_shim", False):
        return

    def _load(url):
        s = gs_utils._session()
        r = s.get(url, timeout=60)
        r.raise_for_status()
        fc = r.json()
        if fc.get("type") != "FeatureCollection":
            raise RuntimeError("JSON is not a FeatureCollection")
        features = fc.get("features", [])
        if fc.get("crs"):
            return features, gs_utils._extract_epsg(fc["crs"])
        geoms = shapely.from_geojson([__import__("json").dumps(f["geometry"]) for f in features])
        tr = Transformer.from_crs(4326, 25831, always_xy=True)
        geoms = shapely.transform(geoms, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        out = [dict(f, geometry=shapely.geometry.mapping(g)) for f, g in zip(features, geoms)]
        return out, 25831

    lidar._load_featurecollection = _load
    lidar._hc_tile_index_shim = True


def lidar_terrain(wd, cadaster_code, *, resolution=1.0, aoi_buffer_m=250.0, laz_dir=None,
                  year=None, verbose=True):
    """The LiDAR surface models of a Catalan municipality (greenshadow).

    Builds, once, under ``{wd}/outdoor_comfort/{cadaster_code}/``: ``dsm.tif``,
    ``dsm_no_vegetation.tif``, ``dem.tif`` and their class rasters, at
    ``resolution`` m over the municipality and ``aoi_buffer_m`` around it
    (shadows cast from beyond its border), from the ICGC territorial LiDAR
    tiles (downloaded to ``laz_dir``, default ``{wd}/outdoor_comfort/icgc``;
    point it at an existing greenshadow ``icgc`` folder to reuse its tiles).

    Returns ``(terrain, aoi)``: greenshadow's ``TerrainModels`` (paths) and the
    municipality outline (shapely, EPSG:4326).
    """
    from greenshadow.pipelines.catalonia import CataloniaConfig, CataloniaMunicipalityPipeline
    _shim_icgc_tile_index()
    base = utils.outdoor_comfort_dir_(wd)
    cfg = CataloniaConfig(wd=base, year=year or 2025, resolution=float(resolution),
                          aoi_buffer_m=float(aoi_buffer_m), hypercadaster_dir=wd,
                          laz_dir=laz_dir or os.path.join(base, "icgc"),
                          qgis_project=False, grid=False, parcels=False, roofs=False)
    pipe = CataloniaMunicipalityPipeline(str(cadaster_code), cfg, name=str(cadaster_code))
    aoi = pipe.area()
    os.makedirs(pipe.out_dir, exist_ok=True)
    _log(verbose, f"outdoor_comfort: LiDAR terrain of {cadaster_code} at {resolution} m")
    terrain = pipe.build_terrain(aoi)
    return terrain, aoi


# --------------------------------------------------------------------------- #
# 2-3. Views and sun: rays from each pedestrian through the LiDAR surface
# --------------------------------------------------------------------------- #
#: Altitude bands (deg) of the sky directions; each band is sampled at its
#: middle altitude and ``SKY_AZIMUTHS`` azimuths, the zenith cap once.
SKY_ALTITUDE_BANDS = (0.0, 12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0, 90.0)
SKY_AZIMUTHS = 16


def sky_directions(altitude_bands=SKY_ALTITUDE_BANDS, n_azimuths=SKY_AZIMUTHS):
    """Sky directions and their weights: ``(azimuth, altitude, w_h, w_v)``
    arrays (deg). ``w_h`` weighs a horizontal surface facing up (cosine law,
    sums to 1: the sky view factor), ``w_v`` a vertical one averaged over its
    orientations (sums to 1 over the upper hemisphere)."""
    az, alt, wh, wv = [], [], [], []
    bands = np.deg2rad(np.asarray(altitude_bands, float))
    for a0, a1 in zip(bands[:-1], bands[1:]):
        n = 1 if a1 >= np.pi / 2 - 1e-9 and a0 >= np.deg2rad(80) else n_azimuths
        h = np.sin(a1) ** 2 - np.sin(a0) ** 2
        v = (a1 - a0) / 2 + (np.sin(2 * a1) - np.sin(2 * a0)) / 4
        for k in range(n):
            az.append(360.0 * k / n)
            alt.append(np.rad2deg((a0 + a1) / 2))
            wh.append(h / n)
            wv.append(v / n)
    wh, wv = np.array(wh), np.array(wv)
    return np.array(az), np.array(alt), wh / wh.sum(), wv / wv.sum()


def _march_kernel():
    from numba import njit, prange

    @njit(parallel=True, fastmath=True, cache=True)
    def march(px, py, z0, opaque, ctop, cbase, cidx, dx, dy, dzp, dsp, mu, zmax, lit, trans):
        """From each point (pixel coords ``px``/``py``, height ``z0``) and for
        each direction (horizontal step ``dx``/``dy`` in pixels, rise ``dzp``
        and slant length ``dsp`` per step, extinction ``mu`` per vegetation
        class), march step by step until the ray clears
        ``zmax`` or leaves the window: ``lit`` 0 when an opaque surface stops
        it, ``trans`` the beam left after the crowns it crossed."""
        n = px.size
        m = dx.size
        H, W = opaque.shape
        for i in prange(n):
            for d in range(m):
                x = px[i] + 0.5
                y = py[i] + 0.5
                z = z0[i]
                tau = 0.0
                hit = 0
                while True:
                    x += dx[d]
                    y += dy[d]
                    z += dzp[d]
                    if z > zmax:
                        break
                    c = int(x)
                    r = int(y)
                    if x < 0.0 or y < 0.0 or c >= W or r >= H:
                        break
                    if opaque[r, c] >= z:
                        hit = 1
                        break
                    k = cidx[r, c]
                    if k >= 0 and cbase[r, c] <= z and z <= ctop[r, c]:
                        tau += mu[d, k] * dsp[d]
                lit[i, d] = 1 - hit
                trans[i, d] = 0.0 if hit else np.exp(-tau)
    return march


_MARCH = None


def march_rays(points_rc, z0, canopy, azimuth, altitude, mu, pixel_size=1.0, max_rise_m=0.5):
    """Rays from pedestrian points through a greenshadow canopy model.

    ``points_rc``: ``(rows, cols)`` of the points in the canopy grid; ``z0``
    their heights (m); ``azimuth`` / ``altitude`` the directions (deg,
    azimuth clockwise from north); ``mu`` ``(n_directions, 3)`` extinction
    coefficients (1/m) of the low / medium / high vegetation. A step is one
    pixel across, or less for a steep ray, so that it never rises more than
    ``max_rise_m`` (a crown straight above the pedestrian is not jumped over).

    Returns ``(lit, trans)``, ``(n_points, n_directions)``: ``lit`` 1 where
    no building or terrain stops the ray, ``trans`` the share of the beam
    that also gets through the crowns.
    """
    global _MARCH
    if _MARCH is None:
        _MARCH = _march_kernel()
    rows, cols = points_rc
    az, alt = np.deg2rad(np.asarray(azimuth, float)), np.deg2rad(np.asarray(altitude, float))
    f = np.minimum(1.0, max_rise_m / np.maximum(np.tan(alt) * pixel_size, 1e-9))
    dx = np.sin(az) * f
    dy = -np.cos(az) * f
    dzp = np.tan(alt) * pixel_size * f
    dsp = pixel_size * f / np.maximum(np.cos(alt), 1e-3)
    zmax = float(max(np.nanmax(canopy.opaque), np.nanmax(canopy.crown_top)))
    n, m = len(rows), len(az)
    lit = np.zeros((n, m), np.uint8)
    trans = np.zeros((n, m), np.float32)
    _MARCH(np.asarray(cols, np.float64), np.asarray(rows, np.float64), np.asarray(z0, np.float64),
           canopy.opaque, canopy.crown_top, canopy.crown_base, canopy.class_index,
           dx, dy, dzp, dsp, np.ascontiguousarray(mu, np.float64), zmax, lit, trans)
    return lit, trans


def extinction(month, leaf_type=0):
    """greenshadow's Beer-Lambert extinction (1/m) of the low, medium and high
    vegetation in ``month`` (leaf on / off; 0 deciduous, 1 evergreen)."""
    from greenshadow.shader import vegetation_extinction
    return vegetation_extinction(int(month), leaf_type=int(leaf_type)).astype(np.float64)


def sun_bins(sun_azimuth, sun_elevation, step_deg=3.0):
    """The sun positions binned to ``step_deg``: ``(bin, centres)``, ``bin``
    the index of each position's bin (-1 with the sun below the horizon) and
    ``centres`` the ``(azimuth, altitude)`` of each bin (deg)."""
    az = np.asarray(sun_azimuth, float)
    el = np.asarray(sun_elevation, float)
    up = np.isfinite(az) & np.isfinite(el) & (el > 0)
    ka = np.round(az / step_deg).astype(np.int64) % int(round(360 / step_deg))
    ke = np.floor(el / step_deg).astype(np.int64)
    key = np.where(up, ka * 1000 + ke, -1)
    uniq, inv = np.unique(key[up], return_inverse=True)
    out = np.full(len(az), -1, np.int64)
    out[up] = inv
    centres = np.column_stack([(uniq // 1000) * step_deg, ((uniq % 1000) + 0.5) * step_deg])
    return out, centres


# --------------------------------------------------------------------------- #
# 4. Radiation on a standing person and UTCI
# --------------------------------------------------------------------------- #
SIGMA = 5.67e-8
#: Short- and long-wave absorptivity of the body, its emissivity.
ABS_K, ABS_L, EMIS_BODY = 0.70, 0.97, 0.97
#: Angular factors of a standing person (SOLWEIG): up / down, each of the four
#: sides, and the vertical cylinder the direct beam falls on.
F_UP, F_SIDE, F_CYL = 0.06, 0.22, 0.28
#: Surfaces: albedo and emissivity of walls, paving and grass (UMEP defaults).
ALBEDO_WALL, EMIS_WALL = 0.20, 0.90
GROUND = {"paved": dict(albedo=0.15, emis=0.95, tgk=0.37, tstart=-3.41, tmax=15.0),
          "grass": dict(albedo=0.16, emis=0.94, tgk=0.21, tstart=-3.38, tmax=14.0)}
WALL = dict(tgk=0.37, tstart=-3.41, tmax=15.0)
#: Street wind: the rural 10 m wind times ``a + b * (sky view factor of the
#: buildings)``, at least 0.5 m/s (UTCI's lower limit).
WIND_STREET = (0.4, 0.6)
#: UTCI heat-stress classes (deg C).
UTCI_STRONG, UTCI_VERY_STRONG, UTCI_EXTREME = 32.0, 38.0, 46.0


def _vapour_pressure_hpa(ta, rh):
    return 6.112 * np.exp(17.67 * ta / (ta + 243.5)) * rh / 100.0


def sky_longwave(ta, rh, cloud):
    """Downward long-wave of the sky (W/m2): Prata (1996) clear-sky emissivity
    with the cloud fraction ``cloud`` as Crawford & Duchon (1999)."""
    tk = ta + 273.15
    w = 46.5 * _vapour_pressure_hpa(ta, rh) / tk
    eps = 1.0 - (1.0 + w) * np.exp(-np.sqrt(1.2 + 3.0 * w))
    eps = cloud + (1.0 - cloud) * eps
    return eps * SIGMA * tk ** 4


def surface_heating(times_local, sun_elevation, clearness, tgk, tstart, tmax):
    """Excess temperature (K) of a sunlit surface over the air, as SOLWEIG
    (Lindberg et al., 2008): a sine from sunrise to its maximum at local
    ``tmax`` h, its amplitude ``tgk`` x the day's highest sun (deg) +
    ``tstart``, times the hour's clearness; 0 at night."""
    import pandas as pd
    t = pd.DatetimeIndex(times_local)
    el = np.asarray(sun_elevation, float)
    day = t.normalize()
    dec = (t.hour + t.minute / 60.0).to_numpy().astype(float) - 0.5      # middle of the hour
    df = pd.DataFrame({"day": day, "el": el, "dec": dec})
    altmax = df.groupby("day")["el"].transform("max").to_numpy()
    snup = df[df["el"] > 0].groupby("day")["dec"].min().reindex(day).to_numpy() - 0.5
    amp = np.clip(tgk * altmax + tstart, 0.0, None)
    phase = (dec - snup) / np.maximum(tmax - snup, 1.0)
    out = amp * np.sin(np.clip(phase, 0.0, 2.0) * np.pi / 2)
    out = np.where((el > 0) & np.isfinite(out), np.clip(out, 0.0, None), 0.0)
    return out * np.clip(np.nan_to_num(clearness, nan=1.0), 0.0, 1.0)


def clearness_and_cloud(ghi, sun_elevation, times_local):
    """Clearness index (GHI over the Haurwitz clear-sky GHI) of the hours with
    the sun above 10 deg, and the cloud fraction ``1 - clearness`` filled into
    the other hours from the nearest such hour (as SOLWEIG holds it)."""
    import pandas as pd
    el = np.asarray(sun_elevation, float)
    cz = np.sin(np.deg2rad(np.clip(el, 0, 90)))
    cs = np.where(cz > 0, 1098.0 * cz * np.exp(-0.057 / np.maximum(cz, 1e-3)), 0.0)
    ci = np.where(el > 10, np.clip(np.asarray(ghi, float) / np.maximum(cs, 1.0), 0.0, 1.0), np.nan)
    cloud = pd.Series(1.0 - ci).ffill().bfill().fillna(0.3).to_numpy()
    return np.where(np.isfinite(ci), ci, 1.0 - cloud), np.clip(cloud, 0.0, 1.0)


def mean_radiant_temperature(*, ta, I, D, G, sun_el, beam, psi_h, psi_v, l_sky, tg, tw,
                             sunlit_walls, albedo_g, emis_g):
    """Mean radiant temperature (deg C) of a standing person, SOLWEIG's
    six-direction sum (Lindberg et al., 2008), for points (arrays) in one hour.

    ``ta``: air temperature; ``I``/``D``/``G``: direct normal, diffuse and
    global horizontal irradiance; ``beam``: share of the direct beam reaching
    the point; ``psi_h``/``psi_v``: ``(sky, vegetation, walls)`` view factors
    of the ground plane / a vertical side (sum 1); ``l_sky``: sky long-wave;
    ``tg``/``tw``: sunlit ground / wall excess temperature (K);
    ``sunlit_walls``: share of the walls in the sun; ``albedo_g``/``emis_g``
    of the ground.
    """
    s_h, v_h, w_h = psi_h
    s_v, v_v, w_v = psi_v
    beta = np.deg2rad(np.clip(sun_el, 0, 90))
    tk = ta + 273.15
    e_wall = G * sunlit_walls + D * (1.0 - sunlit_walls)      # on the walls
    k_down = I * np.sin(beta) * beam + D * s_h + ALBEDO_WALL * w_h * e_wall
    k_up = albedo_g * k_down
    k_side = 0.5 * (D * s_v + ALBEDO_WALL * w_v * e_wall) + 0.5 * k_up
    k_dir = I * np.cos(beta) * beam
    l_wall = EMIS_WALL * SIGMA * (tk + tw * sunlit_walls) ** 4
    l_veg = 0.98 * SIGMA * tk ** 4
    l_down = s_h * l_sky + w_h * l_wall + v_h * l_veg
    l_up = emis_g * SIGMA * (tk + tg * beam) ** 4 + (1.0 - emis_g) * l_down
    l_side = 0.5 * (s_v * l_sky + w_v * l_wall + v_v * l_veg) + 0.5 * l_up
    s_str = (ABS_K * (F_CYL * k_dir + F_UP * (k_down + k_up) + 4 * F_SIDE * k_side)
             + ABS_L * (F_UP * (l_down + l_up) + 4 * F_SIDE * l_side))
    return (s_str / (EMIS_BODY * SIGMA)) ** 0.25 - 273.15


def utci(ta, tmrt, wind10, rh):
    """UTCI (deg C), pythermalcomfort's polynomial with its inputs clipped to
    the range it was fitted on (Tmrt - Ta -30..70 K, wind 0.5..17 m/s)."""
    from pythermalcomfort.models import utci as _utci
    tr = ta + np.clip(tmrt - ta, -30.0, 70.0)
    v = np.clip(wind10, 0.5, 17.0)
    return np.asarray(_utci(tdb=ta, tr=tr, v=v, rh=np.clip(rh, 0, 100), limit_inputs=False,
                            round_output=False).utci, dtype=np.float32)


# --------------------------------------------------------------------------- #
# 5. Indicators of a tile, of an area
# --------------------------------------------------------------------------- #
#: Bands of the indicators raster (per pedestrian point, over the hours analysed).
#: ``midday`` is 11-17 h local (9-15 UTC in summer, the window of
#: Segura-Barrero et al., 2026).
BANDS = ("sky_view_factor", "tree_view_factor", "shade_share", "tmrt_midday", "utci_midday",
         "utci_daily_max", "utci_strong_hours", "utci_very_strong_hours", "utci_extreme_hours",
         "utci_very_strong_days", "tree_tmrt_reduction", "tree_utci_reduction")
MIDDAY_HOURS = (11, 17)
#: Local hours over which the shade share is averaged (sun above 10 deg).
SHADE_HOURS = (9, 19)


def _read_window(path, window, fill=np.nan, dtype="float32"):
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(1, window=window, boundless=True, fill_value=fill).astype(dtype)
        if src.nodata is not None and np.issubdtype(np.dtype(dtype), np.floating):
            a[a == src.nodata] = np.nan
    return a


def _tile_points(core, step, transform, window, aoi, dem, cls_noveg, cls_top, dsm_noveg):
    """Pedestrian points of a tile core: every ``step`` pixels, inside the
    area, on the ground (no building, bridge deck or water under them)."""
    import shapely
    r0, c0 = int(window.row_off), int(window.col_off)
    px = abs(transform.a)
    k = max(1, int(round(step / px)))
    x0, y0, x1, y1 = core
    cols = np.arange(int(round((x0 - transform.c) / px)) + k // 2, int(round((x1 - transform.c) / px)), k)
    rows = np.arange(int(round((transform.f - y1) / px)) + k // 2, int(round((transform.f - y0) / px)), k)
    R, C = np.meshgrid(rows - r0, cols - c0, indexing="ij")
    R, C = R.ravel(), C.ravel()
    x = transform.c + (C + c0 + 0.5) * px
    y = transform.f - (R + r0 + 0.5) * px
    ok = shapely.contains_xy(aoi, x, y)
    z, cn, ct = dem[R, C], cls_noveg[R, C], cls_top[R, C]
    ok &= np.isfinite(z) & ~np.isin(cn, BUILDING_CLASSES) & (cn != WATER_CLASS) & (ct != WATER_CLASS)
    ok &= ~((dsm_noveg[R, C] - z) > 2.5)
    shape = (len(rows), len(cols))
    return R[ok], C[ok], np.flatnonzero(ok), shape


def process_tile(task):
    """Indicators of one tile (see :data:`BANDS`), written to
    ``task["out_path"]`` (GeoTIFF at the point step); returns a short log."""
    import time
    import rasterio
    from rasterio.windows import Window
    from greenshadow.shader import build_canopy_model
    t_start = time.time()
    if task.get("threads"):
        import numba
        numba.set_num_threads(int(task["threads"]))
    terrain, core, step, buf = task["terrain"], task["core"], task["step"], task["buffer_m"]
    with rasterio.open(terrain["dsm"]) as src:
        transform, crs = src.transform, src.crs
    px = abs(transform.a)
    x0, y0, x1, y1 = core
    col0 = int(np.floor((x0 - buf - transform.c) / px))
    row0 = int(np.floor((transform.f - (y1 + buf)) / px))
    ncol = int(np.ceil((x1 - x0 + 2 * buf) / px))
    nrow = int(np.ceil((y1 - y0 + 2 * buf) / px))
    win = Window(col0, row0, ncol, nrow)
    dsm = _read_window(terrain["dsm"], win)
    dsm_nv = _read_window(terrain["dsm_no_vegetation"], win)
    dem = _read_window(terrain["dem"], win)
    cls_top = _read_window(terrain["dsm_class"], win, fill=0, dtype="uint8")
    cls_nv = _read_window(terrain["dsm_no_vegetation_class"], win, fill=0, dtype="uint8")
    rr, cc, flat, shape = _tile_points(core, step, transform, win, task["aoi"], dem, cls_nv, cls_top, dsm_nv)
    out = {b: np.full(shape[0] * shape[1], np.nan, np.float32) for b in BANDS}
    if len(rr):
        low = np.float32(-1.0e4)              # nothing: sea, outside the LiDAR
        dem_f = np.where(np.isfinite(dem), dem, low).astype(np.float32)
        dsm_f = np.where(np.isfinite(dsm), dsm, dem_f).astype(np.float32)
        nv_f = np.where(np.isfinite(dsm_nv), dsm_nv, dem_f).astype(np.float32)
        canopy = build_canopy_model(dsm_f, dem_f, cls_top, pixel_size=px, under_canopy=nv_f)
        z0 = dem[rr, cc].astype(np.float64) + PEDESTRIAN_HEIGHT_M
        w = task["weather"]
        sky_az, sky_alt, wh, wv = sky_directions()
        mu_sky = np.tile(extinction(task["mid_month"], task["leaf_type"]), (len(sky_az), 1))
        bins = task["sun_bins"]
        mu_sun = np.array([extinction(m, task["leaf_type"]) for m in task["bin_month"]]).reshape(-1, 3)
        lit, trans = march_rays((rr, cc), z0, canopy,
                                np.r_[sky_az, bins[:, 0]], np.r_[sky_alt, bins[:, 1]],
                                np.vstack([mu_sky, mu_sun]), px)
        ns = len(sky_az)
        ls, ts = lit[:, :ns].astype(np.float32), trans[:, :ns]
        psi_h = (ts @ wh, (ls - ts) @ wh, (1 - ls) @ wh)
        psi_v = (ts @ wv, (ls - ts) @ wv, (1 - ls) @ wv)
        psi_h0 = (ls @ wh, np.zeros(len(rr)), (1 - ls) @ wh)
        psi_v0 = (ls @ wv, np.zeros(len(rr)), (1 - ls) @ wv)
        beam = np.ascontiguousarray(trans[:, ns:].T)            # (bins, points)
        beam0 = np.ascontiguousarray(lit[:, ns:].T.astype(np.float32))
        del lit, trans
        grass = np.isin(cls_top[rr, cc], (3, 4))
        albedo_g = np.where(grass, GROUND["grass"]["albedo"], GROUND["paved"]["albedo"])
        emis_g = np.where(grass, GROUND["grass"]["emis"], GROUND["paved"]["emis"])
        wind_f = WIND_STREET[0] + WIND_STREET[1] * psi_h0[0]

        n = len(rr)
        hb, day, hour = w["bin"], w["day"], w["hour_mid"]
        n_days = int(day.max()) + 1
        dmax = np.full((n_days, n), -np.inf, np.float32)
        acc = {k: np.zeros(n) for k in ("tmrt_mid", "utci_mid", "tmrt_mid0", "utci_mid0",
                                        "strong", "very_strong", "extreme", "shade")}
        n_mid = n_shade = 0
        for h in range(len(hb)):
            b = hb[h]
            mid = MIDDAY_HOURS[0] <= hour[h] < MIDDAY_HOURS[1]
            scen = [(beam, psi_h, psi_v, "")] + ([(beam0, psi_h0, psi_v0, "0")] if mid else [])
            for bm, ph, pv, sfx in scen:
                bh = bm[b] if b >= 0 else np.zeros(n, np.float32)
                walls = float(bh.mean()) if b >= 0 else 0.0
                tg = np.where(grass, w["tg_grass"][h], w["tg_paved"][h])
                tmrt = mean_radiant_temperature(
                    ta=w["ta"][h], I=w["dni"][h], D=w["dhi"][h], G=w["ghi"][h], sun_el=w["el"][h],
                    beam=bh, psi_h=ph, psi_v=pv, l_sky=w["l_sky"][h], tg=tg, tw=w["tw"][h],
                    sunlit_walls=walls, albedo_g=albedo_g, emis_g=emis_g)
                u = utci(np.full(n, w["ta"][h]), tmrt, w["u10"][h] * wind_f, np.full(n, w["rh"][h]))
                if sfx == "":
                    np.maximum(dmax[day[h]], u, out=dmax[day[h]])
                    acc["strong"] += u > UTCI_STRONG
                    acc["very_strong"] += u > UTCI_VERY_STRONG
                    acc["extreme"] += u > UTCI_EXTREME
                    if b >= 0 and w["el"][h] > 10 and SHADE_HOURS[0] <= hour[h] < SHADE_HOURS[1]:
                        acc["shade"] += 1.0 - bh
                        n_shade += 1
                if mid:
                    acc["tmrt_mid" + sfx] += tmrt
                    acc["utci_mid" + sfx] += u
            n_mid += mid
        dmax[~np.isfinite(dmax)] = np.nan
        vals = {
            "sky_view_factor": psi_h[0], "tree_view_factor": psi_h[1],
            "shade_share": acc["shade"] / max(n_shade, 1),
            "tmrt_midday": acc["tmrt_mid"] / max(n_mid, 1),
            "utci_midday": acc["utci_mid"] / max(n_mid, 1),
            "utci_daily_max": np.nanmean(dmax, axis=0),
            "utci_strong_hours": acc["strong"], "utci_very_strong_hours": acc["very_strong"],
            "utci_extreme_hours": acc["extreme"],
            "utci_very_strong_days": (dmax > UTCI_VERY_STRONG).sum(axis=0),
            "tree_tmrt_reduction": (acc["tmrt_mid0"] - acc["tmrt_mid"]) / max(n_mid, 1),
            "tree_utci_reduction": (acc["utci_mid0"] - acc["utci_mid"]) / max(n_mid, 1),
        }
        for b_ in BANDS:
            out[b_][flat] = vals[b_]
    k = max(1, int(round(step / px)))
    tr = rasterio.Affine(px * k, 0, x0, 0, -px * k, y1)
    tmp = task["out_path"] + ".tmp.tif"
    with rasterio.open(tmp, "w", driver="GTiff", width=shape[1], height=shape[0], count=len(BANDS),
                       dtype="float32", crs=crs, transform=tr, nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True) as dst:
        for i, b_ in enumerate(BANDS, start=1):
            dst.write(out[b_].reshape(shape), i)
            dst.set_band_description(i, b_)
    os.replace(tmp, task["out_path"])
    return f"{os.path.basename(task['out_path'])}: {len(rr)} points, {time.time() - t_start:.0f} s"


def tile_grid(aoi_proj, size_m=1000.0):
    """The ``size_m`` tiles (aligned to multiples of it) that the projected
    area touches: list of ``(x0, y0, x1, y1)``."""
    import shapely
    x0, y0, x1, y1 = aoi_proj.bounds
    xs = np.arange(np.floor(x0 / size_m) * size_m, x1, size_m)
    ys = np.arange(np.floor(y0 / size_m) * size_m, y1, size_m)
    prep = shapely.prepared.prep(aoi_proj)
    return [(x, y, x + size_m, y + size_m) for y in ys for x in xs
            if prep.intersects(shapely.box(x, y, x + size_m, y + size_m))]


def _tile_weather(df, tz_local, sun):
    """Per-hour arrays of one tile's series (``point_weather`` rows of one
    point, sorted by time) for :func:`process_tile`."""
    import pandas as pd
    t = pd.DatetimeIndex(df["time"].to_numpy()).tz_localize("UTC").tz_convert(tz_local)
    mid = t - pd.Timedelta(minutes=30)                      # averaged: the hour ending at t
    ta = df["airTemperature"].to_numpy().astype(float)
    rh = df["relativeHumidity"].to_numpy().astype(float)
    ghi = np.nan_to_num(df["GHI"].to_numpy().astype(float))
    el = sun["el"]
    ci, cloud = clearness_and_cloud(ghi, el, mid)
    tg = {k: surface_heating(mid, el, ci, v["tgk"], v["tstart"], v["tmax"]) for k, v in GROUND.items()}
    days = mid.normalize()
    _, day_idx = np.unique(days, return_inverse=True)
    return dict(ta=ta, rh=rh, u10=df["windSpeed"].to_numpy().astype(float), ghi=ghi,
                dni=np.nan_to_num(df["DNI"].to_numpy().astype(float)), dhi=np.nan_to_num(df["DHI"].to_numpy().astype(float)),
                el=el, bin=sun["bin"], day=day_idx, hour_mid=mid.hour.to_numpy(),
                l_sky=sky_longwave(ta, rh, cloud), tg_paved=tg["paved"], tg_grass=tg["grass"],
                tw=surface_heating(mid, el, ci, WALL["tgk"], WALL["tstart"], WALL["tmax"]))


def area_weather(wd, centres_lonlat, year, months=(6, 8), *, stations=True, cache_path=None,
                 tz_local="Europe/Madrid", verbose=True):
    """The corrected hourly weather (:func:`hypercadaster_ES.weather.point_weather`:
    elevation, sea and, with ``stations``, the weather stations) at the tile
    centres for ``months`` of ``year``; cached to ``cache_path`` (Parquet)."""
    import polars as pl
    from hypercadaster_ES import station_correction, weather
    if cache_path and os.path.exists(cache_path):
        df = pl.read_parquet(cache_path)
        if df["point"].n_unique() == len(centres_lonlat):
            return df
    lon, lat = np.asarray(centres_lonlat, float).T
    bbox = [lon.min() - 0.05, lat.min() - 0.05, lon.max() + 0.05, lat.max() + 0.05]
    obs = (station_correction.load_observations(wd, [int(year)], bounds=bbox, source="auto")
           if stations else None)
    _log(verbose, f"outdoor_comfort: weather of {len(lat)} tile centres, {year}")
    df = weather.point_weather(utils.weather_era5_dir_(wd), lat, lon, years=[int(year)],
                               dem_dir=utils.DEM_raster_dir_(wd), census_dir=utils.census_tracts_dir_(wd),
                               stations=obs, tz_local=tz_local, bbox=bbox)
    t = df["time"]
    if t.dtype.time_zone is not None:
        t = t.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    df = df.with_columns(t.alias("time"))
    m = (df["time"].dt.replace_time_zone("UTC").dt.convert_time_zone(tz_local)
         - pl.duration(minutes=30)).dt.month()
    df = df.filter((m >= months[0]) & (m <= months[1])).sort(["point", "time"])
    if cache_path:
        df.write_parquet(cache_path)
    return df


def outdoor_comfort_for_area(wd, cadaster_code, year, months=(6, 8), *, point_step_m=2.0,
                             tile_size_m=1000.0, buffer_m=250.0, resolution=1.0, sun_step_deg=3.0,
                             leaf_type=0, laz_dir=None, stations=True, workers=6, tiles=None,
                             tz_local="Europe/Madrid", verbose=True):
    """Pedestrian heat-stress indicators of a Catalan municipality.

    The LiDAR terrain (:func:`lidar_terrain`) is cut into ``tile_size_m``
    tiles (with ``buffer_m`` around for the shadows and views); in each,
    pedestrians every ``point_step_m`` m outside buildings get the
    :data:`BANDS` over ``months`` of ``year`` (the weather of the tile's centre,
    :func:`area_weather`). Tiles run in ``workers`` processes; a finished tile
    (its GeoTIFF) is kept, so an interrupted run resumes. ``tiles``: only the
    tiles whose lower-left corner ``(x0, y0)`` is listed (a trial).

    Returns the path of the mosaic (a VRT of the tiles' GeoTIFFs) under
    ``{wd}/outdoor_comfort/{cadaster_code}/``.
    """
    import concurrent.futures as cf
    import multiprocessing as mp
    import geopandas as gpd
    import pandas as pd
    terrain, aoi = lidar_terrain(wd, cadaster_code, resolution=resolution, aoi_buffer_m=buffer_m,
                                 laz_dir=laz_dir, year=year, verbose=verbose)
    base = os.path.join(utils.outdoor_comfort_dir_(wd), str(cadaster_code))
    tag = f"{year}_m{months[0]:02d}-{months[1]:02d}"
    tile_dir = os.path.join(base, f"comfort_{tag}")
    os.makedirs(tile_dir, exist_ok=True)
    import rasterio
    with rasterio.open(terrain.dsm) as src:
        crs = src.crs
    aoi_proj = gpd.GeoSeries([aoi], crs=4326).to_crs(crs).iloc[0]
    grid = tile_grid(aoi_proj, tile_size_m)
    if tiles is not None:
        keep = {(float(a), float(b)) for a, b in tiles}
        grid = [g for g in grid if (g[0], g[1]) in keep]
    centres = gpd.GeoSeries(gpd.points_from_xy([(g[0] + g[2]) / 2 for g in grid],
                                               [(g[1] + g[3]) / 2 for g in grid]), crs=crs).to_crs(4326)
    allgrid = tile_grid(aoi_proj, tile_size_m)
    allc = gpd.GeoSeries(gpd.points_from_xy([(g[0] + g[2]) / 2 for g in allgrid],
                                            [(g[1] + g[3]) / 2 for g in allgrid]), crs=crs).to_crs(4326)
    wx = area_weather(wd, np.column_stack([allc.x, allc.y]), year, months, stations=stations,
                      cache_path=os.path.join(base, f"weather_{tag}.parquet"), tz_local=tz_local,
                      verbose=verbose)
    # The sun: the same for the whole municipality (its first tile's).
    first = wx.filter(wx["point"] == 0).sort("time")
    el, az = first["sunElevation"].to_numpy().astype(float), first["sunAzimuth"].to_numpy().astype(float)
    hb, centres_sun = sun_bins(az, el, sun_step_deg)
    t_mid = (pd.DatetimeIndex(first["time"].to_numpy()).tz_localize("UTC").tz_convert(tz_local)
             - pd.Timedelta(minutes=30))
    bin_month = (pd.Series(t_mid.month[hb >= 0]).groupby(hb[hb >= 0]).agg(lambda s: s.mode().iloc[0])
                 .reindex(range(len(centres_sun))).to_numpy())
    mid_month = int(round((months[0] + months[1]) / 2))
    _log(verbose, f"outdoor_comfort: {len(grid)} tiles, {len(hb)} hours, "
                  f"{len(centres_sun)} sun positions ({sun_step_deg} deg)")
    sun = {"el": el, "bin": hb}
    index = {tuple(g): i for i, g in enumerate(allgrid)}
    tasks = []
    for g in grid:
        out_path = os.path.join(tile_dir, f"{int(g[0])}_{int(g[1])}.tif")
        if os.path.exists(out_path):
            continue
        df = wx.filter(wx["point"] == index[tuple(g)]).sort("time")
        tasks.append(dict(terrain={k: getattr(terrain, k) for k in
                                   ("dsm", "dsm_no_vegetation", "dem", "dsm_class",
                                    "dsm_no_vegetation_class")},
                          core=g, step=point_step_m, buffer_m=buffer_m, aoi=aoi_proj,
                          weather=_tile_weather(df, tz_local, sun), sun_bins=centres_sun,
                          bin_month=bin_month, mid_month=mid_month, leaf_type=leaf_type,
                          out_path=out_path,
                          threads=max(1, (os.cpu_count() or 4) // max(int(workers), 1))))
    _log(verbose, f"outdoor_comfort: {len(tasks)} tiles to compute ({len(grid) - len(tasks)} done)")
    if tasks:
        if int(workers) <= 1:
            for t in tasks:
                _log(verbose, process_tile(t))
        else:
            with cf.ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn")) as ex:
                for msg in ex.map(process_tile, tasks):
                    _log(verbose, msg)
    return build_mosaic(tile_dir, os.path.join(base, f"outdoor_comfort_{tag}.vrt"))


def build_mosaic(tile_dir, vrt_path):
    """A VRT of the tile GeoTIFFs of ``tile_dir``, band names kept."""
    import glob
    from osgeo import gdal
    paths = sorted(glob.glob(os.path.join(tile_dir, "*.tif")))
    vrt = gdal.BuildVRT(vrt_path, paths)
    for i, b in enumerate(BANDS, start=1):
        vrt.GetRasterBand(i).SetDescription(b)
    vrt = None
    return vrt_path


def join_outdoor_comfort(gdf, raster_path, year, distance_m=20.0, geometry_column=None,
                         bands=BANDS, prefix="oc__"):
    """Each building's pedestrian heat stress: the mean of the indicators
    raster (:func:`outdoor_comfort_for_area`) over the pedestrian points within
    ``distance_m`` of its footprint that are nearer to it than to any other
    building (its share of the street in front of it), as
    ``{prefix}{band}_{year}`` columns; NaN where there is none."""
    import rasterio
    from rasterio import features
    from scipy import ndimage
    g = gdf.geometry if geometry_column is None else gdf[geometry_column]
    with rasterio.open(raster_path) as src:
        g = g.to_crs(src.crs)
        shape, transform = (src.height, src.width), src.transform
        names = list(src.descriptions)
        valid = g.notna().to_numpy() & ~g.is_empty.to_numpy()
        labels = features.rasterize(((geom, i + 1) for i, geom in zip(np.flatnonzero(valid), g.values[valid])),
                                    out_shape=shape, transform=transform, fill=0, dtype="int32",
                                    all_touched=True)
        dist, (iy, ix) = ndimage.distance_transform_edt(labels == 0, sampling=abs(transform.a),
                                                        return_indices=True)
        nearest = labels[iy, ix]
        del iy, ix
        near = (dist <= distance_m) & (labels == 0) & (nearest > 0)
        del dist
        lab = nearest[near]
        out = gdf.copy()
        for b in bands:
            v = src.read(names.index(b) + 1)[near]
            ok = np.isfinite(v)
            s = np.bincount(lab[ok], weights=v[ok], minlength=len(gdf) + 1)
            c = np.bincount(lab[ok], minlength=len(gdf) + 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{prefix}{b}_{year}"] = np.where(c > 0, s / np.maximum(c, 1), np.nan)[1:]
    return out
