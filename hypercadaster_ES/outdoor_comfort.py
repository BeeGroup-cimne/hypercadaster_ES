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

1. **Terrain** (:func:`greenshadow_terrain`): greenshadow's own run of the
   municipality, in greenshadow's working directory and under its Python
   (``{greenshadow_wd}/results/Spain/{name}``: reused when a greenshadow run
   already made it): DSM, DSM without vegetation, DEM and the LiDAR classes,
   from the ICGC territorial LiDAR
   (cadastral footprints correcting the building class). Its trees are
   resolved into semi-transparent crowns (greenshadow's canopy model), grown
   from the LiDAR flight to the summer analysed.
2. **Views** (:func:`march_rays`): for every pedestrian (``height_m``, 1.5 m
   above the DEM, greenshadow's elevated height, outside buildings), rays to a
   set of sky directions marched through that surface: the share of the sky
   it sees (its sky view factor at that height), of tree crowns and of walls /
   terrain, for the ground below it and for a standing body's sides. The same
   rays from every pixel outside buildings (:func:`sky_view_tile`) map the sky
   view factor at that height (greenshadow's own is that of the surface: a
   crown's top, a roof).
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
import math  # noqa: F401 - in the GPU kernels
import os
import warnings

import numpy as np

from hypercadaster_ES import utils

#: Height (m) over the DEM of the pedestrian's views, sun and Tmrt: greenshadow's
#: elevated height (its shadows "at a person"), the usual pedestrian level.
PEDESTRIAN_HEIGHT_M = 1.5
#: ICGC LiDAR classes counted as buildings (ASPRS 6, bridge decks 17, the
#: ICGC's other constructions 77) - no pedestrian on them.
BUILDING_CLASSES = (6, 17, 76, 77)
#: ICGC LiDAR water class.
WATER_CLASS = 9


def _log(verbose, msg):
    if verbose:
        utils.log_step(msg)


# --------------------------------------------------------------------------- #
# 1. Terrain
# --------------------------------------------------------------------------- #
#: Environment variables: greenshadow's working directory (its ``results``,
#: LiDAR tiles and caches) and the Python that runs it (e.g. a venv with CUDA).
GREENSHADOW_WD_ENV = "HC_GREENSHADOW_WD"
GREENSHADOW_PYTHON_ENV = "HC_GREENSHADOW_PYTHON"
_DRIVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_greenshadow_terrain.py")


def greenshadow_wd_(wd, greenshadow_wd=None):
    """greenshadow's working directory: ``greenshadow_wd``, else
    ``$HC_GREENSHADOW_WD``, else ``{wd}/greenshadow``."""
    return greenshadow_wd or os.environ.get(GREENSHADOW_WD_ENV) or os.path.join(wd, "greenshadow")


def greenshadow_terrain(wd, cadaster_code, year, *, greenshadow_wd=None, greenshadow_python=None,
                        name=None, workers=None, verbose=True):
    """The LiDAR terrain of a Catalan municipality, from greenshadow's own run.

    Runs greenshadow's terrain stage (``_greenshadow_terrain.py``) under ``greenshadow_python`` (default
    ``$HC_GREENSHADOW_PYTHON``, else this Python) in greenshadow's working
    directory (:func:`greenshadow_wd_`) with greenshadow's own settings, so the
    rasters are those of ``{greenshadow_wd}/results/Spain/{name}`` (``name``:
    greenshadow's, the municipality's census name): made there once, reused by
    either. ``workers`` caps greenshadow's tiled DSM / DEM processes (~3.5 GB
    each; default greenshadow's choice from the memory free). Its log goes to ``{wd}/outdoor_comfort/{cadaster_code}/greenshadow.log``.

    Returns the dict of ``_greenshadow_terrain.py`` (the rasters' paths,
    ``out_dir``, ``aoi_wkt``, ``lidar_date``, ``resolution``), also kept in
    ``greenshadow.json`` there.
    """
    import json
    import subprocess
    import sys
    gs_wd = greenshadow_wd_(wd, greenshadow_wd)
    python = greenshadow_python or os.environ.get(GREENSHADOW_PYTHON_ENV) or sys.executable
    base = os.path.join(utils.outdoor_comfort_dir_(wd), str(cadaster_code))
    os.makedirs(base, exist_ok=True)
    req, res, log = (os.path.join(base, f) for f in
                     ("greenshadow_request.json", "greenshadow.json", "greenshadow.log"))
    with open(req, "w", encoding="utf-8") as f:
        json.dump({"cadaster_code": str(cadaster_code), "wd": gs_wd, "name": name,
                   "year": int(year), "workers": workers}, f)
    _log(verbose, f"outdoor_comfort: greenshadow terrain of {cadaster_code} in {gs_wd} "
                  f"({python}; log {log})")
    with open(log, "a", encoding="utf-8") as fh:
        r = subprocess.run([python, _DRIVER, req, res], stdout=fh, stderr=subprocess.STDOUT,
                           env={**os.environ, "PYTHONUNBUFFERED": "1"})
    os.remove(req)
    if r.returncode != 0 or not os.path.exists(res):
        with open(log, encoding="utf-8", errors="replace") as fh:
            tail = "".join(fh.readlines()[-20:])
        raise RuntimeError(f"greenshadow terrain of {cadaster_code} failed (exit {r.returncode}):\n{tail}")
    with open(res, encoding="utf-8") as f:
        terrain = json.load(f)
    _log(verbose, f"outdoor_comfort: greenshadow terrain {terrain['out_dir']} "
                  f"({terrain['resolution']} m, LiDAR {terrain.get('lidar_date')})")
    return terrain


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


def _kernels():
    """The numba kernels: :func:`march_rays`' (each ray's outcome) and
    :func:`sky_view`'s (the weighted sums only, for every pixel of a tile)."""
    from numba import njit, prange

    @njit(fastmath=True, cache=True)
    def ray(x, y, z, opaque, ctop, cbase, cidx, dx, dy, dzp, dsp, mu, zmax):
        """March one ray from ``(x, y, z)`` (pixels, m) step by step (``dx`` /
        ``dy`` pixels, ``dzp`` m up, ``dsp`` m long) until it clears ``zmax``
        or leaves the window: ``(hit, tau)``, 1 when an opaque surface stops
        it, and the optical depth of the crowns it crossed (``mu`` per
        vegetation class)."""
        H, W = opaque.shape
        tau = 0.0
        while True:
            x += dx
            y += dy
            z += dzp
            if z > zmax:
                return 0, tau
            c = int(x)
            r = int(y)
            if x < 0.0 or y < 0.0 or c >= W or r >= H:
                return 0, tau
            if opaque[r, c] >= z:
                return 1, tau
            k = cidx[r, c]
            if k >= 0 and cbase[r, c] <= z and z <= ctop[r, c]:
                tau += mu[k] * dsp

    @njit(parallel=True, fastmath=True, cache=True)
    def march(px, py, z0, opaque, ctop, cbase, cidx, dx, dy, dzp, dsp, mu, zmax, lit, trans):
        """From each point (pixel coords ``px``/``py``, height ``z0``) and for
        each direction: ``lit`` 0 when an opaque surface stops it, ``trans``
        the beam left after the crowns it crossed."""
        for i in prange(px.size):
            for d in range(dx.size):
                hit, tau = ray(px[i] + 0.5, py[i] + 0.5, z0[i], opaque, ctop, cbase, cidx,
                               dx[d], dy[d], dzp[d], dsp[d], mu[d], zmax)
                lit[i, d] = 1 - hit
                trans[i, d] = 0.0 if hit else np.exp(-tau)

    @njit(parallel=True, fastmath=True, cache=True)
    def sky(px, py, z0, opaque, ctop, cbase, cidx, dx, dy, dzp, dsp, mu, zmax, w, svf, svf0):
        """Per point, the ``w``-weighted sums over the directions of the sky
        seen through the crowns (``svf``) and with no crowns (``svf0``)."""
        for i in prange(px.size):
            a = 0.0
            b = 0.0
            for d in range(dx.size):
                hit, tau = ray(px[i] + 0.5, py[i] + 0.5, z0[i], opaque, ctop, cbase, cidx,
                               dx[d], dy[d], dzp[d], dsp[d], mu[d], zmax)
                if hit == 0:
                    a += w[d] * np.exp(-tau)
                    b += w[d]
            svf[i] = a
            svf0[i] = b

    return march, sky


_KERNELS = None
_CUDA_KERNELS = None
#: Environment variable: ``0`` keeps the rays on the CPU even with a GPU.
CUDA_ENV = "HC_CUDA"


def _cuda_kernels():
    """The GPU twins of :func:`_kernels` (numba-cuda), or None without a
    usable GPU (or with ``$HC_CUDA=0``). One thread per point; a ray's
    position is its start plus the step times the direction (float32 summed
    step after step would drift over thousands of steps)."""
    global _CUDA_KERNELS
    if _CUDA_KERNELS is not None:
        return _CUDA_KERNELS or None
    _CUDA_KERNELS = False
    if os.environ.get(CUDA_ENV, "1") == "0":
        return None
    try:
        from numba import cuda, float32
        if not cuda.is_available():
            return None
    except Exception:  # noqa: BLE001 - no numba-cuda, no driver: the CPU
        return None

    @cuda.jit(device=True, fastmath=True)
    def ray(x0, y0, z0, opaque, ctop, cbase, cidx, dx, dy, dzp, dsp, mu, d, zmax):
        H, W = opaque.shape
        tau = float32(0.0)
        s = 0
        while True:
            s += 1
            sf = float32(s)
            z = z0 + sf * dzp
            if z > zmax:
                return 0, tau
            x = x0 + sf * dx
            y = y0 + sf * dy
            if x < float32(0.0) or y < float32(0.0):
                return 0, tau
            c = int(x)
            r = int(y)
            if c >= W or r >= H:
                return 0, tau
            if opaque[r, c] >= z:
                return 1, tau
            k = cidx[r, c]
            if k >= 0 and cbase[r, c] <= z and z <= ctop[r, c]:
                tau += mu[d, k] * dsp

    @cuda.jit(fastmath=True)
    def march(px, py, z0, opaque, ctop, cbase, cidx, dx, dy, dzp, dsp, mu, zmax, lit, trans):
        i = cuda.grid(1)
        if i >= px.size:
            return
        for d in range(dx.size):
            hit, tau = ray(px[i] + float32(0.5), py[i] + float32(0.5), z0[i], opaque, ctop, cbase,
                           cidx, dx[d], dy[d], dzp[d], dsp[d], mu, d, zmax)
            lit[i, d] = 1 - hit
            trans[i, d] = float32(0.0) if hit else math.exp(-tau)

    @cuda.jit(fastmath=True)
    def sky(px, py, z0, opaque, ctop, cbase, cidx, dx, dy, dzp, dsp, mu, zmax, w, svf, svf0):
        i = cuda.grid(1)
        if i >= px.size:
            return
        a = float32(0.0)
        b = float32(0.0)
        for d in range(dx.size):
            hit, tau = ray(px[i] + float32(0.5), py[i] + float32(0.5), z0[i], opaque, ctop, cbase,
                           cidx, dx[d], dy[d], dzp[d], dsp[d], mu, d, zmax)
            if hit == 0:
                a += w[d] * math.exp(-tau)
                b += w[d]
        svf[i] = a
        svf0[i] = b

    _CUDA_KERNELS = (march, sky)
    return _CUDA_KERNELS


def _run_cuda(kernel, n, args, outs):
    """Launch ``kernel`` over ``n`` points: ``args`` copied to the GPU as
    float32 (the int8 classes as they are), ``outs`` filled from it."""
    from numba import cuda
    dev = [a if np.isscalar(a) else
           cuda.to_device(np.ascontiguousarray(a if a.dtype == np.int8 else a.astype(np.float32)))
           for a in args]
    dout = [cuda.to_device(o) for o in outs]
    threads = 128
    kernel[(n + threads - 1) // threads, threads](*dev, *dout)
    for o, d in zip(outs, dout):
        d.copy_to_host(o)


def _ray_steps(azimuth, altitude, pixel_size, max_rise_m):
    """Per direction (deg), the step of :func:`march_rays`: ``(dx, dy, dzp,
    dsp)``, one pixel across or less so it never rises over ``max_rise_m``."""
    az, alt = np.deg2rad(np.asarray(azimuth, float)), np.deg2rad(np.asarray(altitude, float))
    f = np.minimum(1.0, max_rise_m / np.maximum(np.tan(alt) * pixel_size, 1e-9))
    return (np.sin(az) * f, -np.cos(az) * f, np.tan(alt) * pixel_size * f,
            pixel_size * f / np.maximum(np.cos(alt), 1e-3))


def _kernel(i):
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _kernels()
    return _KERNELS[i]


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
    rows, cols = points_rc
    dx, dy, dzp, dsp = _ray_steps(azimuth, altitude, pixel_size, max_rise_m)
    zmax = float(max(np.nanmax(canopy.opaque), np.nanmax(canopy.crown_top)))
    n, m = len(rows), len(dx)
    lit = np.zeros((n, m), np.uint8)
    trans = np.zeros((n, m), np.float32)
    gpu = _cuda_kernels()
    if gpu is not None and n:
        _run_cuda(gpu[0], n, [np.asarray(cols), np.asarray(rows), np.asarray(z0), canopy.opaque,
                              canopy.crown_top, canopy.crown_base, canopy.class_index.astype(np.int8),
                              dx, dy, dzp, dsp, np.asarray(mu), np.float32(zmax)], [lit, trans])
        return lit, trans
    _kernel(0)(np.asarray(cols, np.float64), np.asarray(rows, np.float64), np.asarray(z0, np.float64),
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


_UTCI_POLY = None
#: pythermalcomfort's saturation vapour pressure (ITS-90, Pa): ``exp(2.7150305
#: ln T + sum g_i T^(i-2))``, T in K.
_UTCI_ES = (-2836.5744, -6028.076559, 19.54263612, -0.02737830188, 0.000016261698,
            7.0229056e-10, -1.8680009e-13)


def _utci_polynomial():
    """pythermalcomfort's UTCI polynomial ``f(ta, v, tmrt - ta, pa)``:
    compiled for the GPU when :func:`_cuda_kernels` finds one (the same
    Python function, numba-cuda), else its own CPU ufunc; None if
    pythermalcomfort no longer exposes it."""
    global _UTCI_POLY
    if _UTCI_POLY is None:
        try:
            from pythermalcomfort.models.utci import _utci_optimized
            _UTCI_POLY = _utci_optimized
        except ImportError:
            _UTCI_POLY = False
            return None
        py = getattr(getattr(_utci_optimized, "_dispatcher", None), "py_func", None)
        if py is not None and _cuda_kernels() is not None:
            try:
                from numba import vectorize
                _UTCI_POLY = vectorize(["float64(float64, float64, float64, float64)"],
                                       target="cuda")(py)
            except Exception:  # noqa: BLE001 - the CPU's then
                pass
    return _UTCI_POLY or None


def utci(ta, tmrt, wind10, rh):
    """UTCI (deg C), pythermalcomfort's polynomial with its inputs clipped to
    the range it was fitted on (Tmrt - Ta -30..70 K, wind 0.5..17 m/s).
    ``ta`` and ``rh`` may be one value for all the points (an hour's): the
    vapour pressure is then computed once."""
    ta = np.asarray(ta, dtype=float)
    rh = np.clip(np.asarray(rh, dtype=float), 0, 100)
    d_tr = np.clip(np.asarray(tmrt, dtype=float) - ta, -30.0, 70.0)
    v = np.clip(np.asarray(wind10, dtype=float), 0.5, 17.0)
    poly = _utci_polynomial()
    if poly is None:
        from pythermalcomfort.models import utci as _utci
        return np.asarray(_utci(tdb=ta, tr=ta + d_tr, v=v, rh=rh, limit_inputs=False,
                                round_output=False).utci, dtype=np.float32)
    tk = ta + 273.15
    es = 2.7150305 * np.log(tk)
    for i, g in enumerate(_UTCI_ES):
        es = es + g * tk ** (i - 2)
    pa = np.exp(es) * 0.01 * (rh / 100.0) / 10.0      # hPa -> kPa
    ta, v, d_tr, pa = np.broadcast_arrays(ta, v, d_tr, pa)
    return np.asarray(poly(np.ascontiguousarray(ta), np.ascontiguousarray(v),
                           np.ascontiguousarray(d_tr), np.ascontiguousarray(pa)), dtype=np.float32)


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


def _tile_scene(task, step):
    """What a tile's rays need: its pedestrian points every ``step`` m
    (:func:`_tile_points`: ``rows, cols, flat index, shape``), greenshadow's
    canopy model of the tile and its buffer (the trees grown by
    ``task["growth"]``), the points' heights (``task["height_m"]`` over the
    DEM), the surface classes, the pixel size and the CRS."""
    import rasterio
    from rasterio.windows import Window
    from greenshadow.shader import build_canopy_model
    terrain, core, buf = task["terrain"], task["core"], task["buffer_m"]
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
    canopy = z0 = None
    if len(rr):
        low = np.float32(-1.0e4)              # nothing: sea, outside the LiDAR
        dem_f = np.where(np.isfinite(dem), dem, low).astype(np.float32)
        dsm_f = np.where(np.isfinite(dsm), dsm, dem_f).astype(np.float32)
        nv_f = np.where(np.isfinite(dsm_nv), dsm_nv, dem_f).astype(np.float32)
        grow = {"growth": task["growth"]} if task.get("growth") is not None else {}
        canopy = build_canopy_model(dsm_f, dem_f, cls_top, pixel_size=px, under_canopy=nv_f, **grow)
        z0 = dem[rr, cc].astype(np.float64) + float(task.get("height_m", PEDESTRIAN_HEIGHT_M))
    return rr, cc, flat, shape, canopy, z0, cls_top, px, crs


def _hour_flags(w):
    """Per hour: midday (:data:`MIDDAY_HOURS`) and counted in the shade
    share (sun in a bin, above 10 deg, within :data:`SHADE_HOURS`)."""
    hour = np.asarray(w["hour_mid"])
    mid = (MIDDAY_HOURS[0] <= hour) & (hour < MIDDAY_HOURS[1])
    shade = (np.asarray(w["bin"]) >= 0) & (np.asarray(w["el"]) > 10) \
        & (SHADE_HOURS[0] <= hour) & (hour < SHADE_HOURS[1])
    return mid, shade


def _indicators(acc, n_mid, n_shade, dmax_sum, n_days, very_strong_days, psi_h):
    """:data:`BANDS` from the hourly sums."""
    return {
        "sky_view_factor": psi_h[0], "tree_view_factor": psi_h[1],
        "shade_share": acc["shade"] / max(n_shade, 1),
        "tmrt_midday": acc["tmrt_mid"] / max(n_mid, 1),
        "utci_midday": acc["utci_mid"] / max(n_mid, 1),
        "utci_daily_max": dmax_sum / np.maximum(n_days, 1),
        "utci_strong_hours": acc["strong"], "utci_very_strong_hours": acc["very_strong"],
        "utci_extreme_hours": acc["extreme"],
        "utci_very_strong_days": very_strong_days,
        "tree_tmrt_reduction": (acc["tmrt_mid0"] - acc["tmrt_mid"]) / max(n_mid, 1),
        "tree_utci_reduction": (acc["utci_mid0"] - acc["utci_mid"]) / max(n_mid, 1),
    }


def _hourly_indicators(scene, w):
    """The hours of a tile's points (``scene``: their beams per sun bin, view
    factors, ground and street wind; ``w``: :func:`_tile_weather`) summed
    into :data:`BANDS`: on the GPU when :func:`_cuda_kernels` finds one
    (:func:`_hourly_gpu`), else :func:`_hourly_cpu`."""
    if _hourly_kernel() is not None:
        return _hourly_gpu(scene, w)
    return _hourly_cpu(scene, w)


def _hourly_cpu(scene, w):
    """:func:`_hourly_indicators` hour by hour, each over all the points."""
    beam, beam0 = scene["beam"], scene["beam0"]
    psi_h, psi_v, psi_h0, psi_v0 = scene["psi_h"], scene["psi_v"], scene["psi_h0"], scene["psi_v0"]
    grass, albedo_g, emis_g, wind_f = scene["grass"], scene["albedo_g"], scene["emis_g"], scene["wind_f"]
    n = len(grass)
    hb, day = w["bin"], w["day"]
    mids, shades = _hour_flags(w)
    n_days = int(day.max()) + 1
    dmax = np.full((n_days, n), -np.inf, np.float32)
    acc = {k: np.zeros(n) for k in ("tmrt_mid", "utci_mid", "tmrt_mid0", "utci_mid0",
                                    "strong", "very_strong", "extreme", "shade")}
    for h in range(len(hb)):
        b = hb[h]
        mid = bool(mids[h])
        scen = [(beam, psi_h, psi_v, "")] + ([(beam0, psi_h0, psi_v0, "0")] if mid else [])
        for bm, ph, pv, sfx in scen:
            bh = bm[b] if b >= 0 else np.zeros(n, np.float32)
            walls = float(bh.mean()) if b >= 0 else 0.0
            tg = np.where(grass, w["tg_grass"][h], w["tg_paved"][h])
            tmrt = mean_radiant_temperature(
                ta=w["ta"][h], I=w["dni"][h], D=w["dhi"][h], G=w["ghi"][h], sun_el=w["el"][h],
                beam=bh, psi_h=ph, psi_v=pv, l_sky=w["l_sky"][h], tg=tg, tw=w["tw"][h],
                sunlit_walls=walls, albedo_g=albedo_g, emis_g=emis_g)
            u = utci(w["ta"][h], tmrt, w["u10"][h] * wind_f, w["rh"][h])
            if sfx == "":
                np.maximum(dmax[day[h]], u, out=dmax[day[h]])
                acc["strong"] += u > UTCI_STRONG
                acc["very_strong"] += u > UTCI_VERY_STRONG
                acc["extreme"] += u > UTCI_EXTREME
                if shades[h]:
                    acc["shade"] += 1.0 - bh
            if mid:
                acc["tmrt_mid" + sfx] += tmrt
                acc["utci_mid" + sfx] += u
    seen = np.isfinite(dmax)
    return _indicators(acc, int(mids.sum()), int(shades.sum()), np.where(seen, dmax, 0).sum(axis=0),
                       seen.sum(axis=0), (dmax > UTCI_VERY_STRONG).sum(axis=0), psi_h)


def _tmrt_point(ta, I, D, G, sun_el, beam, s_h, v_h, w_h, s_v, v_v, w_v, l_sky, tg, tw,
                sunlit_walls, albedo_g, emis_g):
    """:func:`mean_radiant_temperature` of one point (scalars), for the GPU
    kernel (the tests keep the two equal)."""
    beta = math.radians(min(max(sun_el, 0.0), 90.0))
    tk = ta + 273.15
    e_wall = G * sunlit_walls + D * (1.0 - sunlit_walls)
    k_down = I * math.sin(beta) * beam + D * s_h + ALBEDO_WALL * w_h * e_wall
    k_up = albedo_g * k_down
    k_side = 0.5 * (D * s_v + ALBEDO_WALL * w_v * e_wall) + 0.5 * k_up
    k_dir = I * math.cos(beta) * beam
    l_wall = EMIS_WALL * SIGMA * (tk + tw * sunlit_walls) ** 4
    l_veg = 0.98 * SIGMA * tk ** 4
    l_down = s_h * l_sky + w_h * l_wall + v_h * l_veg
    l_up = emis_g * SIGMA * (tk + tg * beam) ** 4 + (1.0 - emis_g) * l_down
    l_side = 0.5 * (s_v * l_sky + w_v * l_wall + v_v * l_veg) + 0.5 * l_up
    s_str = (ABS_K * (F_CYL * k_dir + F_UP * (k_down + k_up) + 4 * F_SIDE * k_side)
             + ABS_L * (F_UP * (l_down + l_up) + 4 * F_SIDE * l_side))
    return (s_str / (EMIS_BODY * SIGMA)) ** 0.25 - 273.15


_HOURLY_KERNEL = None
#: Columns of the hour table :func:`_hourly_gpu` gives the kernel.
_HOUR_COLUMNS = ("ta", "dni", "dhi", "ghi", "el", "l_sky", "tg_paved", "tg_grass", "tw", "u10", "pa")


def _hourly_kernel():
    """The CUDA kernel of :func:`_hourly_gpu` (one thread per point, all the
    hours in it), or None without a GPU or pythermalcomfort's polynomial."""
    global _HOURLY_KERNEL
    if _HOURLY_KERNEL is not None:
        return _HOURLY_KERNEL or None
    _HOURLY_KERNEL = False
    if _cuda_kernels() is None:
        return None
    try:
        from numba import cuda, float32, float64
        from pythermalcomfort.models.utci import _utci_optimized
        poly = cuda.jit(device=True)(_utci_optimized._dispatcher.py_func)
    except Exception:  # noqa: BLE001 - the CPU's then
        return None
    tmrt_point = cuda.jit(device=True)(_tmrt_point)
    strong, very_strong, extreme = UTCI_STRONG, UTCI_VERY_STRONG, UTCI_EXTREME

    @cuda.jit(device=True)
    def utci_point(ta, tmrt, v10, pa):
        d_tr = min(max(tmrt - ta, -30.0), 70.0)
        v = min(max(v10, 0.5), 17.0)
        return float32(poly(ta, v, d_tr, pa))          # float32, as the CPU's

    @cuda.jit
    def hourly(psi, beam, beam0, walls, walls0, ground, wx, hb, day, flags, out):
        i = cuda.grid(1)
        if i >= psi.shape[0]:
            return
        albedo, emis, grass, windf = ground[i, 0], ground[i, 1], ground[i, 2], ground[i, 3]
        s_h, v_h, w_h, s_v, v_v, w_v = psi[i, 0], psi[i, 1], psi[i, 2], psi[i, 3], psi[i, 4], psi[i, 5]
        s_h0, w_h0, s_v0, w_v0 = psi[i, 6], psi[i, 7], psi[i, 8], psi[i, 9]
        t_mid = u_mid = t_mid0 = u_mid0 = 0.0
        n_strong = n_very = n_extreme = shade = 0.0
        dsum = ndays = nvdays = 0.0
        cur = -1
        cmax = -1.0e30
        for h in range(wx.shape[0]):
            b = hb[h]
            ta, dni, dhi, ghi, el = wx[h, 0], wx[h, 1], wx[h, 2], wx[h, 3], wx[h, 4]
            l_sky, tw, v10, pa = wx[h, 5], wx[h, 8], wx[h, 9] * windf, wx[h, 10]
            tg = wx[h, 7] if grass > 0.5 else wx[h, 6]
            bh = float64(beam[b, i]) if b >= 0 else 0.0
            sw = walls[b] if b >= 0 else 0.0
            tmrt = tmrt_point(ta, dni, dhi, ghi, el, bh, s_h, v_h, w_h, s_v, v_v, w_v,
                              l_sky, tg, tw, sw, albedo, emis)
            u = utci_point(ta, tmrt, v10, pa)
            d = day[h]
            if d != cur:
                if cur >= 0:
                    dsum += cmax
                    ndays += 1.0
                    if cmax > very_strong:
                        nvdays += 1.0
                cur = d
                cmax = -1.0e30
            if u > cmax:
                cmax = u
            if u > strong:
                n_strong += 1.0
            if u > very_strong:
                n_very += 1.0
            if u > extreme:
                n_extreme += 1.0
            if flags[h] & 2:
                shade += 1.0 - bh
            if flags[h] & 1:
                t_mid += tmrt
                u_mid += u
                bh0 = float64(beam0[b, i]) if b >= 0 else 0.0
                sw0 = walls0[b] if b >= 0 else 0.0
                tmrt0 = tmrt_point(ta, dni, dhi, ghi, el, bh0, s_h0, 0.0, w_h0, s_v0, 0.0, w_v0,
                                   l_sky, tg, tw, sw0, albedo, emis)
                t_mid0 += tmrt0
                u_mid0 += utci_point(ta, tmrt0, v10, pa)
        if cur >= 0:
            dsum += cmax
            ndays += 1.0
            if cmax > very_strong:
                nvdays += 1.0
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = t_mid, u_mid, t_mid0, u_mid0
        out[i, 4], out[i, 5], out[i, 6], out[i, 7] = n_strong, n_very, n_extreme, shade
        out[i, 8], out[i, 9], out[i, 10] = dsum, ndays, nvdays

    _HOURLY_KERNEL = hourly
    return hourly


def _hourly_gpu(scene, w):
    """:func:`_hourly_indicators` on the GPU: one thread per point loops over
    the hours; only the sums come back. The share of sunlit walls of an hour
    (the mean beam over the points) is taken per sun bin before."""
    from numba import cuda
    beam = np.ascontiguousarray(scene["beam"], np.float32)
    beam0 = np.ascontiguousarray(scene["beam0"], np.float32)
    n = beam.shape[1]
    ph, pv, ph0, pv0 = scene["psi_h"], scene["psi_v"], scene["psi_h0"], scene["psi_v0"]
    psi = np.column_stack([ph[0], ph[1], ph[2], pv[0], pv[1], pv[2], ph0[0], ph0[2], pv0[0], pv0[2]])
    ground = np.column_stack([scene["albedo_g"], scene["emis_g"], scene["grass"].astype(float),
                              scene["wind_f"]])
    walls = beam.astype(np.float64).mean(axis=1)
    walls0 = beam0.astype(np.float64).mean(axis=1)
    ta, rh = np.asarray(w["ta"], float), np.clip(np.asarray(w["rh"], float), 0, 100)
    tk = ta + 273.15
    es = 2.7150305 * np.log(tk)
    for i, g in enumerate(_UTCI_ES):
        es = es + g * tk ** (i - 2)
    cols = dict(w, pa=np.exp(es) * 0.01 * (rh / 100.0) / 10.0)
    wx = np.column_stack([np.asarray(cols[c], float) for c in _HOUR_COLUMNS])
    mids, shades = _hour_flags(w)
    flags = (mids.astype(np.int8) | (shades.astype(np.int8) << 1)).astype(np.int8)
    out = np.zeros((n, 11), np.float64)
    d_out = cuda.to_device(out)
    args = [cuda.to_device(np.ascontiguousarray(a)) for a in
            (psi.astype(np.float64), beam, beam0, walls, walls0, ground.astype(np.float64), wx,
             np.asarray(w["bin"], np.int32), np.asarray(w["day"], np.int32), flags)]
    threads = 128
    _hourly_kernel()[(n + threads - 1) // threads, threads](*args, d_out)
    d_out.copy_to_host(out)
    acc = dict(zip(("tmrt_mid", "utci_mid", "tmrt_mid0", "utci_mid0", "strong", "very_strong",
                    "extreme", "shade"), out[:, :8].T))
    return _indicators(acc, int(mids.sum()), int(shades.sum()), out[:, 8], out[:, 9], out[:, 10], ph)


def process_tile(task):
    """Indicators of one tile (see :data:`BANDS`), written to
    ``task["out_path"]`` (GeoTIFF at the point step); returns a short log."""
    import time
    import rasterio
    t_start = time.time()
    if task.get("threads"):
        import numba
        numba.set_num_threads(int(task["threads"]))
    rr, cc, flat, shape, canopy, z0, cls_top, px, crs = _tile_scene(task, task["step"])
    out = {b: np.full(shape[0] * shape[1], np.nan, np.float32) for b in BANDS}
    x0, y0, x1, y1 = core = task["core"]
    step = task["step"]
    if len(rr):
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

        scene = dict(beam=beam, beam0=beam0, psi_h=psi_h, psi_v=psi_v, psi_h0=psi_h0, psi_v0=psi_v0,
                     grass=grass, albedo_g=albedo_g, emis_g=emis_g, wind_f=wind_f)
        vals = _hourly_indicators(scene, w)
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


#: Bands of :func:`sky_view_tile`: the sky seen from ``height_m`` over the
#: DEM through the crowns (their transmittance), and with no trees.
SKY_VIEW_BANDS = ("sky_view_factor", "sky_view_factor_no_vegetation")
#: Sky directions of :func:`sky_view_tile` (finer than :data:`SKY_AZIMUTHS`
#: for a map at the LiDAR's resolution).
SKY_VIEW_ALTITUDE_BANDS = tuple(float(a) for a in range(0, 90, 6)) + (90.0,)
SKY_VIEW_AZIMUTHS = 32


def sky_view(points_rc, z0, canopy, mu, pixel_size=1.0, max_rise_m=0.5,
             altitude_bands=SKY_VIEW_ALTITUDE_BANDS, n_azimuths=SKY_VIEW_AZIMUTHS):
    """Sky view factor of a horizontal surface at each point (heights ``z0``)
    through greenshadow's canopy model, as :func:`march_rays` sees the sky
    (``mu``: the 3 extinction coefficients of the crowns): ``(svf, svf0)``,
    through the crowns and with no trees (buildings and terrain only)."""
    rows, cols = points_rc
    az, alt, wh, _ = sky_directions(altitude_bands, n_azimuths)
    dx, dy, dzp, dsp = _ray_steps(az, alt, pixel_size, max_rise_m)
    zmax = float(max(np.nanmax(canopy.opaque), np.nanmax(canopy.crown_top)))
    svf = np.zeros(len(rows), np.float64)
    svf0 = np.zeros(len(rows), np.float64)
    gpu = _cuda_kernels()
    if gpu is not None and len(rows):
        out = [np.zeros(len(rows), np.float32), np.zeros(len(rows), np.float32)]
        _run_cuda(gpu[1], len(rows), [np.asarray(cols), np.asarray(rows), np.asarray(z0), canopy.opaque,
                                      canopy.crown_top, canopy.crown_base,
                                      canopy.class_index.astype(np.int8), dx, dy, dzp, dsp,
                                      np.tile(mu, (len(az), 1)), np.float32(zmax),
                                      np.asarray(wh)], out)
        return out[0], out[1]
    _kernel(1)(np.asarray(cols, np.float64), np.asarray(rows, np.float64), np.asarray(z0, np.float64),
               canopy.opaque, canopy.crown_top, canopy.crown_base, canopy.class_index,
               dx, dy, dzp, dsp, np.ascontiguousarray(np.tile(mu, (len(az), 1)), np.float64),
               zmax, np.asarray(wh, np.float64), svf, svf0)
    return svf.astype(np.float32), svf0.astype(np.float32)


def sky_view_tile(task):
    """:data:`SKY_VIEW_BANDS` at every pixel of the terrain in a tile core
    (``task`` as :func:`process_tile`'s, at the terrain's resolution, no
    weather), NaN on buildings, bridges and other structures, water and
    outside the area (where :func:`_tile_points` puts no pedestrian); written
    to ``task["out_path"]``; returns a short log."""
    import time
    import rasterio
    t_start = time.time()
    if task.get("threads"):
        import numba
        numba.set_num_threads(int(task["threads"]))
    with rasterio.open(task["terrain"]["dsm"]) as src:
        step = abs(src.transform.a)
    rr, cc, flat, shape, canopy, z0, _, px, crs = _tile_scene(task, step)
    out = {b: np.full(shape[0] * shape[1], np.nan, np.float32) for b in SKY_VIEW_BANDS}
    if len(rr):
        svf, svf0 = sky_view((rr, cc), z0, canopy, extinction(task["mid_month"], task["leaf_type"]), px)
        out["sky_view_factor"][flat], out["sky_view_factor_no_vegetation"][flat] = svf, svf0
    x0, _, _, y1 = task["core"]
    tmp = task["out_path"] + ".tmp.tif"
    with rasterio.open(tmp, "w", driver="GTiff", width=shape[1], height=shape[0],
                       count=len(SKY_VIEW_BANDS), dtype="float32", crs=crs,
                       transform=rasterio.Affine(px, 0, x0, 0, -px, y1), nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True) as dst:
        for i, b_ in enumerate(SKY_VIEW_BANDS, start=1):
            dst.write(out[b_].reshape(shape), i)
            dst.set_band_description(i, b_)
    os.replace(tmp, task["out_path"])
    return f"{os.path.basename(task['out_path'])}: {len(rr)} pixels, {time.time() - t_start:.0f} s"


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


def outdoor_comfort_for_area(wd, cadaster_code, year, months=(6, 8), *, greenshadow_wd=None,
                             greenshadow_python=None, greenshadow_name=None, greenshadow_workers=None,
                             height_m=PEDESTRIAN_HEIGHT_M, point_step_m=2.0, tile_size_m=1000.0,
                             buffer_m=250.0, sun_step_deg=3.0, leaf_type=0, grow_trees=True,
                             stations=True, sky_view=True, lidar_check=True, workers=6, tiles=None,
                             tz_local="Europe/Madrid", verbose=True):
    """Pedestrian heat-stress indicators of a Catalan municipality.

    greenshadow's LiDAR terrain of the municipality (:func:`greenshadow_terrain`:
    ``greenshadow_wd``, ``greenshadow_python``, ``greenshadow_name``,
    ``greenshadow_workers``) is cut into
    ``tile_size_m`` tiles (with ``buffer_m`` around for the shadows and
    views); in each, pedestrians every ``point_step_m`` m outside buildings, at
    ``height_m`` over the DEM, get the :data:`BANDS` over ``months`` of ``year``
    (the weather of the tile's centre, :func:`area_weather`), the trees grown
    from the LiDAR flight to the middle of the season (``grow_trees``,
    greenshadow's rates). Tiles run in ``workers`` processes; a finished tile
    (its GeoTIFF) is kept, so an interrupted run resumes, unless the settings
    changed (``settings_{year}_m..json``). ``tiles``: only the tiles whose
    lower-left corner ``(x0, y0)`` is listed (a trial).

    ``sky_view``: also the sky view factor at every pixel of the terrain
    (:data:`SKY_VIEW_BANDS`, :func:`sky_view_tile`) at ``height_m`` over the
    DEM, the same trees, NaN where no pedestrian stands (buildings and other
    structures, water): ``sky_view_{year}_m..vrt``, its tiles and settings
    kept apart from the indicators' (each resumes on its own).

    ``lidar_check``: the LiDAR tiles whose buildings are not buildings
    (:func:`hypercadaster_ES.lidar_check.check_terrain`, with the Catastro
    footprints of the municipality when downloaded) are found and left out:
    no pedestrian, no sky view factor there (NaN), rather than streets on
    roofs and buildings taken for crowns. The check is kept in
    ``lidar_check.gpkg`` (every tile, its statistics, ``defective``,
    ``reason``); when only the defective tiles change, only the tiles
    touching them are computed again.

    Returns the path of the mosaic (a VRT of the tiles' GeoTIFFs) under
    ``{wd}/outdoor_comfort/{cadaster_code}/``; next to it, the 10 m means the
    aggregation's cells are drawn from (:func:`cell_raster`).
    """
    import concurrent.futures as cf
    import datetime as dt
    import json
    import multiprocessing as mp
    import geopandas as gpd
    import pandas as pd
    import shapely
    terrain = greenshadow_terrain(wd, cadaster_code, year, greenshadow_wd=greenshadow_wd,
                                  greenshadow_python=greenshadow_python, name=greenshadow_name,
                                  workers=greenshadow_workers, verbose=verbose)
    aoi = shapely.from_wkt(terrain["aoi_wkt"])
    paths = result_paths(wd, cadaster_code, year, months)
    base = os.path.dirname(paths["vrt"])
    tag = f"{year}_m{months[0]:02d}-{months[1]:02d}"
    tile_dir = os.path.join(base, f"comfort_{tag}")
    os.makedirs(tile_dir, exist_ok=True)
    mid_month = int(round((months[0] + months[1]) / 2))
    growth = None
    if grow_trees and terrain.get("lidar_date"):
        from greenshadow.shader import vegetation_growth
        growth = vegetation_growth(dt.date.fromisoformat(str(terrain["lidar_date"])[:10]),
                                   dt.date(int(year), mid_month, 15))
    settings = {"terrain": terrain["out_dir"], "resolution": terrain["resolution"],
                "lidar_date": terrain.get("lidar_date"), "height_m": float(height_m),
                "point_step_m": float(point_step_m), "tile_size_m": float(tile_size_m),
                "buffer_m": float(buffer_m), "sun_step_deg": float(sun_step_deg),
                "leaf_type": int(leaf_type),
                "tree_growth_years": None if growth is None else round(float(growth.years), 2),
                "stations": bool(stations), "terrain_files": _terrain_stamp(terrain)}
    checked = _lidar_defects(wd, cadaster_code, terrain, paths, verbose) if lidar_check else None
    defective = checked[checked["defective"]] if checked is not None else None
    settings["lidar_defects"] = [] if defective is None else sorted(defective["tile"])
    if os.path.exists(paths["settings"]):
        with open(paths["settings"], encoding="utf-8") as f:
            before = json.load(f)
        if before != settings and tiles is None:
            old = _stale_tiles(before, settings, tile_dir, checked, tile_size_m)
            _log(verbose, f"outdoor_comfort: settings changed ({before} -> {settings}); "
                          f"{len(old)} tiles computed again")
            for p in old + [paths["vrt"], paths["cells"]]:
                if os.path.exists(p):
                    os.remove(p)
    with open(paths["settings"], "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=1)
    _tile_files(tile_dir, clean=True)
    import rasterio
    with rasterio.open(terrain["dsm"]) as src:
        crs = src.crs
    aoi_proj = gpd.GeoSeries([aoi], crs=4326).to_crs(crs).iloc[0]
    grid = tile_grid(aoi_proj, tile_size_m)
    # Pedestrians only where the LiDAR's buildings are buildings.
    aoi_ok = aoi_proj
    if defective is not None and len(defective):
        aoi_ok = aoi_proj.difference(shapely.union_all(defective.to_crs(crs).geometry.values))
    if tiles is not None:
        keep = {(float(a), float(b)) for a, b in tiles}
        grid = [g for g in grid if (g[0], g[1]) in keep]
    centres = gpd.GeoSeries(gpd.points_from_xy([(g[0] + g[2]) / 2 for g in grid],
                                               [(g[1] + g[3]) / 2 for g in grid]), crs=crs).to_crs(4326)
    allgrid = tile_grid(aoi_proj, tile_size_m)
    allc = gpd.GeoSeries(gpd.points_from_xy([(g[0] + g[2]) / 2 for g in allgrid],
                                            [(g[1] + g[3]) / 2 for g in allgrid]), crs=crs).to_crs(4326)
    wx = area_weather(wd, np.column_stack([allc.x, allc.y]), year, months, stations=stations,
                      cache_path=paths["weather"], tz_local=tz_local, verbose=verbose)
    # The sun: the same for the whole municipality (its first tile's).
    first = wx.filter(wx["point"] == 0).sort("time")
    el, az = first["sunElevation"].to_numpy().astype(float), first["sunAzimuth"].to_numpy().astype(float)
    hb, centres_sun = sun_bins(az, el, sun_step_deg)
    t_mid = (pd.DatetimeIndex(first["time"].to_numpy()).tz_localize("UTC").tz_convert(tz_local)
             - pd.Timedelta(minutes=30))
    bin_month = (pd.Series(t_mid.month[hb >= 0]).groupby(hb[hb >= 0]).agg(lambda s: s.mode().iloc[0])
                 .reindex(range(len(centres_sun))).to_numpy())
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
        tasks.append(dict(terrain={k: terrain[k] for k in TERRAIN_KEYS},
                          height_m=float(height_m), growth=growth,
                          core=g, step=point_step_m, buffer_m=buffer_m, aoi=aoi_ok,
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
    build_mosaic(tile_dir, paths["vrt"])
    if tiles is None:
        cell_raster(paths["vrt"], paths["cells"])
    if sky_view:
        _sky_view_for_area(paths, grid, terrain, aoi_proj, dict(
            terrain=terrain["out_dir"], resolution=terrain["resolution"],
            lidar_date=terrain.get("lidar_date"), height_m=float(height_m),
            tile_size_m=float(tile_size_m), buffer_m=float(buffer_m), leaf_type=int(leaf_type),
            mid_month=mid_month, tree_growth_years=settings["tree_growth_years"],
            altitude_bands=list(SKY_VIEW_ALTITUDE_BANDS), azimuths=SKY_VIEW_AZIMUTHS,
            terrain_files=settings["terrain_files"], lidar_defects=settings["lidar_defects"]),
            growth=growth, workers=workers, partial=tiles is not None, verbose=verbose,
            aoi_ok=aoi_ok, checked=checked, tile_size_m=tile_size_m)
    return paths["vrt"]


def _sky_view_for_area(paths, grid, terrain, aoi_proj, settings, *, growth, workers, partial, verbose,
                       aoi_ok=None, checked=None, tile_size_m=1000.0):
    """The :func:`sky_view_tile` tiles of ``grid`` and their VRT
    (``paths["sky_view"]``), computed again when ``settings`` changed (only
    those touching the LiDAR tiles that turned defective or stopped being so,
    ``checked``, when only they did); pixels only within ``aoi_ok``."""
    import concurrent.futures as cf
    import json
    import multiprocessing as mp
    from osgeo import gdal
    gdal.UseExceptions()
    tile_dir = os.path.splitext(paths["sky_view"])[0]
    os.makedirs(tile_dir, exist_ok=True)
    if os.path.exists(paths["sky_view_settings"]):
        with open(paths["sky_view_settings"], encoding="utf-8") as f:
            before = json.load(f)
        if before != settings and not partial:
            old = _stale_tiles(before, settings, tile_dir, checked, tile_size_m)
            _log(verbose, f"outdoor_comfort: sky view settings changed; {len(old)} tiles computed again")
            for p in old + [paths["sky_view"]]:
                if os.path.exists(p):
                    os.remove(p)
    with open(paths["sky_view_settings"], "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=1)
    _tile_files(tile_dir, clean=True)
    tasks = []
    for g in grid:
        out_path = os.path.join(tile_dir, f"{int(g[0])}_{int(g[1])}.tif")
        if not os.path.exists(out_path):
            tasks.append(dict(terrain={k: terrain[k] for k in TERRAIN_KEYS},
                              height_m=settings["height_m"], growth=growth, core=g,
                              buffer_m=settings["buffer_m"], aoi=aoi_proj if aoi_ok is None else aoi_ok,
                              mid_month=settings["mid_month"], leaf_type=settings["leaf_type"],
                              out_path=out_path,
                              threads=max(1, (os.cpu_count() or 4) // max(int(workers), 1))))
    _log(verbose, f"outdoor_comfort: sky view at {settings['height_m']:g} m, {len(tasks)} tiles to "
                  f"compute ({len(grid) - len(tasks)} done)")
    if tasks:
        if int(workers) <= 1:
            for t in tasks:
                _log(verbose, sky_view_tile(t))
        else:
            with cf.ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn")) as ex:
                for msg in ex.map(sky_view_tile, tasks):
                    _log(verbose, msg)
    vrt = gdal.BuildVRT(paths["sky_view"], _tile_files(tile_dir))
    for i, b in enumerate(SKY_VIEW_BANDS, start=1):
        vrt.GetRasterBand(i).SetDescription(b)
    vrt = None
    return paths["sky_view"]


#: The rasters of greenshadow's terrain the tiles are computed from.
TERRAIN_KEYS = ("dsm", "dsm_no_vegetation", "dem", "dsm_class", "dsm_no_vegetation_class")


def _terrain_stamp(terrain):
    """``{raster: [mtime, size]}`` of the :data:`TERRAIN_KEYS` rasters: in the
    settings, so a terrain greenshadow made again (a LiDAR tile repaired)
    computes the tiles again."""
    return {k: [os.path.getmtime(terrain[k]), os.path.getsize(terrain[k])]
            if os.path.exists(terrain[k]) else None for k in TERRAIN_KEYS}


def _lidar_defects(wd, cadaster_code, terrain, paths, verbose):
    """:func:`hypercadaster_ES.lidar_check.check_terrain` of the municipality's
    terrain with its Catastro footprints (when downloaded), kept in
    ``paths["lidar_check"]`` and done again when the terrain, the footprints
    or the check change."""
    import json
    import geopandas as gpd
    from hypercadaster_ES import lidar_check
    gml = os.path.join(utils.cadaster_dir_(wd), "buildings", "unzip",
                       f"A.ES.SDGC.BU.{cadaster_code}.building.gml")
    stamp = lambda p: [p, os.path.getmtime(p), os.path.getsize(p)] if os.path.exists(p) else None
    key = {"version": lidar_check.CHECK_VERSION, "dsm": stamp(terrain["dsm"]),
           "dsm_class": stamp(terrain["dsm_class"]), "footprints": stamp(gml)}
    out, meta = paths["lidar_check"], os.path.splitext(paths["lidar_check"])[0] + ".json"
    if os.path.exists(out) and os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            if json.load(f) == key:
                return gpd.read_file(out)
    fp = gpd.read_file(gml, layer="Building", columns=[]) if os.path.exists(gml) else None
    checked = lidar_check.check_terrain(terrain, footprints=fp, workers=4)
    bad = checked[checked["defective"]]
    _log(verbose, f"outdoor_comfort: LiDAR check of {len(checked)} tiles"
                  + ("" if fp is not None else " (no Catastro footprints: edges only)")
                  + f", {len(bad)} defective" + "".join(f"\n  {r.tile}: {r.reason}" for r in bad.itertuples()))
    if len(bad):
        warnings.warn(f"outdoor_comfort {cadaster_code}: LiDAR tiles {list(bad['tile'])} have no buildings "
                      f"(left out, NaN): {'; '.join(bad['reason'])}")
    checked.to_file(out + ".tmp.gpkg", driver="GPKG")
    os.replace(out + ".tmp.gpkg", out)
    with open(meta, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    return checked


def _stale_tiles(before, settings, tile_dir, checked, tile_size_m):
    """The tiles of ``tile_dir`` to compute again when the ``settings``
    changed from ``before``: all of them, or, when only ``lidar_defects``
    changed, those whose core touches the LiDAR tiles (``checked``) that
    turned defective or stopped being so."""
    import shapely
    files = _tile_files(tile_dir)
    if {k: v for k, v in before.items() if k != "lidar_defects"} != \
            {k: v for k, v in settings.items() if k != "lidar_defects"}:
        return files
    changed = set(before.get("lidar_defects") or []) ^ set(settings.get("lidar_defects") or [])
    known = set() if checked is None else set(checked["tile"])
    if not changed <= known:
        return files
    area = shapely.union_all(checked.loc[checked["tile"].isin(changed)].geometry.values)
    stale = []
    for p in files:
        x0, y0 = (float(v) for v in os.path.basename(p)[:-len(".tif")].split("_"))
        if shapely.box(x0, y0, x0 + tile_size_m, y0 + tile_size_m).intersects(area):
            stale.append(p)
    return stale


#: Pixel size (m) of :func:`cell_raster`, the satellite layer's.
CELL_RESOLUTION_M = 10.0
#: Prefix of :func:`cell_raster`'s band names (``oc_utci_midday``...): the
#: aggregation's cell statistics are ``oc_{band}_mean`` / ``_p90``.
CELL_BAND_PREFIX = "oc_"
#: Municipalities with ICGC LiDAR: Catalonia's provinces (cadastral and INE
#: codes start with them).
CATALAN_PROVINCES = ("08", "17", "25", "43")


def result_paths(wd, cadaster_code, year, months=(6, 8)):
    """The outputs of :func:`outdoor_comfort_for_area`: ``{"vrt": the 2 m
    mosaic, "cells": its 10 m means, "settings": what it was computed with,
    "weather": the tiles' hourly weather, "terrain": greenshadow's terrain
    (:func:`greenshadow_terrain`), "sky_view": the sky view factor at the
    pedestrian's height (a VRT of its tiles), "sky_view_settings",
    "lidar_check": the LiDAR tiles checked (:func:`_lidar_defects`)}``."""
    base = os.path.join(utils.outdoor_comfort_dir_(wd), str(cadaster_code))
    tag = f"{int(year)}_m{int(months[0]):02d}-{int(months[1]):02d}"
    return {"vrt": os.path.join(base, f"outdoor_comfort_{tag}.vrt"),
            "cells": os.path.join(base, f"outdoor_comfort_{tag}_10m.tif"),
            "settings": os.path.join(base, f"settings_{tag}.json"),
            "weather": os.path.join(base, f"weather_{tag}.parquet"),
            "terrain": os.path.join(base, "greenshadow.json"),
            "sky_view": os.path.join(base, f"sky_view_{tag}.vrt"),
            "sky_view_settings": os.path.join(base, f"sky_view_settings_{tag}.json"),
            "lidar_check": os.path.join(base, "lidar_check.gpkg")}


def available_results(wd, cadaster_codes, year=None, months=(6, 8)):
    """The municipalities of ``cadaster_codes`` whose pedestrian heat stress
    has been computed for ``months`` of ``year`` (default: the latest year
    any of them has): ``(year, {cadaster_code: result_paths})``; ``(None, {})``
    without any. The 10 m means missing next to a mosaic are made."""
    import glob
    import re
    m0, m1 = int(months[0]), int(months[1])
    found = {}
    for code in sorted({str(c) for c in cadaster_codes}):
        base = os.path.join(utils.outdoor_comfort_dir_(wd), code)
        for p in glob.glob(os.path.join(base, f"outdoor_comfort_*_m{m0:02d}-{m1:02d}.vrt")):
            m = re.search(r"outdoor_comfort_(\d{4})_m", os.path.basename(p))
            if m:
                found.setdefault(int(m.group(1)), []).append(code)
    if not found:
        return None, {}
    year = int(year) if year is not None else max(found)
    out = {}
    for code in found.get(year, []):
        paths = result_paths(wd, code, year, months)
        if not os.path.exists(paths["cells"]):
            cell_raster(paths["vrt"], paths["cells"])
        out[code] = paths
    return (year if out else None), out


def cell_raster(vrt_path, out_path, resolution=CELL_RESOLUTION_M):
    """The mean of the pedestrian points in each ``resolution`` m pixel of
    the mosaic (NaN where none: buildings, water, outside), bands
    ``oc_{band}``, tagged ``gap_fill=false``: what the aggregation's cells are
    drawn from (the street space of a cell, not its buildings)."""
    from osgeo import gdal
    gdal.UseExceptions()
    tmp = out_path + ".tmp.tif"
    gdal.Warp(tmp, vrt_path, xRes=resolution, yRes=resolution, targetAlignedPixels=True,
              resampleAlg="average", srcNodata="nan", dstNodata="nan", outputType=gdal.GDT_Float32,
              creationOptions=["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"])
    ds = gdal.Open(tmp, gdal.GA_Update)
    src = gdal.Open(vrt_path)
    for i in range(1, ds.RasterCount + 1):
        ds.GetRasterBand(i).SetDescription(CELL_BAND_PREFIX + src.GetRasterBand(i).GetDescription())
    ds.SetMetadata({"gap_fill": "false", "source": os.path.basename(vrt_path)})
    ds = src = None
    os.replace(tmp, out_path)
    return out_path


def join_available(gdf, wd, year=None, months=(6, 8), distance_m=20.0, verbose=True):
    """:func:`join_outdoor_comfort` of every municipality of ``gdf``
    (``cadaster_code``) with results (:func:`available_results`): the
    ``oc__{band}_{year}`` columns on its buildings, NaN on the others; ``gdf``
    unchanged without any. Each municipality's street space is shared among
    all the buildings near it, its neighbours' included, but only its own
    take the values."""
    import shapely
    if "cadaster_code" not in gdf.columns:
        return gdf
    codes = gdf["cadaster_code"].dropna().astype(str)
    year, found = available_results(wd, codes.unique(), year, months)
    if not found:
        return gdf
    import rasterio
    out = gdf.copy(deep=False)          # new columns only: the frame is not copied
    cols = [f"oc__{b}_{year}" for b in BANDS]
    for c in cols:
        out[c] = np.nan
    for code, paths in found.items():
        with rasterio.open(paths["vrt"]) as src:
            crs, b = src.crs, src.bounds
        g = gdf.geometry.to_crs(crs)
        near = shapely.intersects(g.values, shapely.box(b.left - distance_m, b.bottom - distance_m,
                                                        b.right + distance_m, b.top + distance_m))
        near &= g.notna().to_numpy()
        if not near.any():
            continue
        part = join_outdoor_comfort(gdf.loc[near], paths["vrt"], year, distance_m=distance_m)
        own = (codes.reindex(part.index) == code).to_numpy()
        out.loc[part.index[own], cols] = part.loc[own, cols].to_numpy()
        _log(verbose, f"outdoor_comfort: {code}: {int(np.isfinite(part.loc[own, cols[0]]).sum())} "
                      f"of {int(own.sum())} buildings with pedestrian heat stress ({year})")
    return out


def _tile_files(tile_dir, clean=False):
    """The finished tiles of ``tile_dir`` (not the ``.tmp.tif`` a tile is
    written to first); ``clean``: remove those an interrupted run left."""
    import glob
    paths = sorted(glob.glob(os.path.join(tile_dir, "*.tif")))
    if clean:
        for p in paths:
            if p.endswith(".tmp.tif"):
                os.remove(p)
    return [p for p in paths if not p.endswith(".tmp.tif")]


def build_mosaic(tile_dir, vrt_path):
    """A VRT of the tile GeoTIFFs of ``tile_dir``, band names kept."""
    from osgeo import gdal
    gdal.UseExceptions()
    vrt = gdal.BuildVRT(vrt_path, _tile_files(tile_dir))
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
        out = gdf.copy(deep=False)
        for b in bands:
            v = src.read(names.index(b) + 1)[near]
            ok = np.isfinite(v)
            s = np.bincount(lab[ok], weights=v[ok], minlength=len(gdf) + 1)
            c = np.bincount(lab[ok], minlength=len(gdf) + 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"{prefix}{b}_{year}"] = np.where(c > 0, s / np.maximum(c, 1), np.nan)[1:]
    return out
