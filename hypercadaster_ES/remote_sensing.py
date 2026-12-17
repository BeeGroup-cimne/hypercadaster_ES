"""Remote-sensing surface indicators: vegetation (NDVI) and land surface
temperature (LST), as one co-registered raster per municipality.

The satellite products come from `greenshadow <https://github.com/BeeGroup-cimne/greenshadow>`_
(``greenshadow.satellite``, an optional dependency):

- **NDVI** from Sentinel-2 L2A at 10 m: per-pixel median of the clear
  observations (Scene Classification mask) of the season.
- **LST** from the Landsat 8/9 Collection 2 Level-2 surface-temperature product
  (band 10): per-pixel median of the clear observations (QA_PIXEL mask), in °C.
  Sentinel-2 has no thermal band and Sentinel-3 SLSTR is 1 km, so Landsat is the
  finest open thermal source; TIRS samples at 100 m, so LST is a block-scale
  signal even on the 10 m grid.

Both are put on the same 10 m grid in the frame's metric CRS and written as one
two-band GeoTIFF (``ndvi``, ``lst``) cached under ``{wd}/remote_sensing``. That
raster is the single piece of information everything else reads:

- :func:`join_remote_sensing` adds ``rs__*`` columns to the building frame
  (``hc.merge(remote_sensing_layer=True)``).
- :func:`aggregate_to_grid`, :func:`aggregate_to_h3` and
  :func:`aggregate_to_network` summarise the PIXELS onto square cells, H3
  hexagons and street-network edges/nodes (city2graph), so parks, squares and
  streets with no building still get their values. The building-level
  equivalents (aggregating the ``rs__*`` columns of buildings) are
  :func:`hypercadaster_ES.mergers.aggregate_to_grid`,
  :func:`~hypercadaster_ES.mergers.aggregate_to_h3` and
  :func:`~hypercadaster_ES.mergers.aggregate_to_network`.
"""

import datetime as dt
import calendar
import os
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import shapely
from shapely.geometry import box, Polygon

from hypercadaster_ES import utils

# Namespace prefix of the building-level remote-sensing columns.
RS_PREFIX = "rs__"
# Bands of the surface-indicators raster, in band order.
RS_BANDS = ("ndvi", "lst")
# NDVI at or above which a pixel counts as vegetated (``green_share``).
GREEN_NDVI_THRESHOLD = 0.3
# Default season: June-August, when vegetation peaks and urban heat matters.
DEFAULT_MONTHS = (6, 8)
# Days after the season's end before its Landsat L2 / Sentinel-2 L2A scenes are
# all published (L2 processing trails acquisition by up to ~3 weeks).
_PUBLICATION_LAG_DAYS = 30
# Percentiles reported by the pixel aggregations.
_PERCENTILES = (10, 90)


# --------------------------------------------------------------------------- #
# greenshadow access
# --------------------------------------------------------------------------- #
def _greenshadow_satellite():
    """``greenshadow.satellite``, checked for the API this module relies on
    (NDVI and LST on a common grid, returned as an ``xarray.Dataset``)."""
    hint = ("The remote-sensing layer needs greenshadow's satellite module: "
            "pip install 'hypercadaster_ES[remote_sensing]' "
            "(i.e. greenshadow[satellite] >= 1.4.0; greenshadow itself needs GDAL).")
    try:
        from greenshadow import satellite
    except ImportError as exc:
        raise ImportError(hint) from exc
    except AttributeError as exc:
        # greenshadow <= 1.2.2 annotates with rioxarray.DataArray, which does
        # not exist, so the module fails to import once its deps are installed.
        raise ImportError(f"{hint} The installed greenshadow's satellite module "
                          f"cannot be imported ({exc}); upgrade to greenshadow >= 1.2.3.") from exc
    import inspect
    params = inspect.signature(satellite.get_vegetation_surface_indices).parameters
    if not {"crs", "resolution"} <= set(params):
        import greenshadow
        raise ImportError(
            f"greenshadow {getattr(greenshadow, '__version__', '?')} has the old satellite API "
            "(LST through Level-1 band 10, no common grid); a version whose "
            "get_vegetation_surface_indices takes crs/resolution and returns an "
            "xarray.Dataset is required: upgrade to greenshadow >= 1.2.3.")
    return satellite


# --------------------------------------------------------------------------- #
# Season / paths
# --------------------------------------------------------------------------- #
def resolve_year(year=None, months=DEFAULT_MONTHS, today=None):
    """The year to use: ``year`` itself, or the latest year whose season
    (``months``) ended at least ~30 days ago so all its scenes are published."""
    if year is not None:
        return int(year)
    today = today or dt.date.today()
    m1 = int(months[1])
    for y in (today.year, today.year - 1):
        end = dt.date(y, m1, calendar.monthrange(y, m1)[1])
        if (today - end).days >= _PUBLICATION_LAG_DAYS:
            return y
    return today.year - 2


def season_dates(year, months=DEFAULT_MONTHS):
    """``(start, end)`` ISO dates covering ``months`` (inclusive) of ``year``."""
    m0, m1 = int(months[0]), int(months[1])
    if not (1 <= m0 <= m1 <= 12):
        raise ValueError(f"months must be (first, last) within one year, got {months}")
    return (f"{year}-{m0:02d}-01",
            f"{year}-{m1:02d}-{calendar.monthrange(year, m1)[1]:02d}")


def surface_indicators_path(rs_dir, name, year, months=DEFAULT_MONTHS):
    """Cache path of the surface-indicators raster of area ``name``."""
    return f"{rs_dir}/{name}_{year}_m{int(months[0]):02d}-{int(months[1]):02d}.tif"


def bbox_name(bbox, name=None):
    """Cache name of the single raster of a bounding box (``bbox_{bbox}``)."""
    return name or "bbox_" + "_".join(f"{float(v):g}" for v in bbox).replace(".", "p")


def lst_fusion_paths(rs_dir, cadaster_codes=(), year=None, months=DEFAULT_MONTHS, bbox=None,
                     name=None):
    """The ``*_lstfusion.tif`` rasters :func:`join_remote_sensing` writes for
    these municipalities (one each), or for the box ``bbox`` / area ``name``
    (one), whether they exist yet or not."""
    year = resolve_year(year, months)
    names = ([bbox_name(bbox, name)] if bbox is not None else [name] if name
             else [str(c) for c in cadaster_codes])
    return [surface_indicators_path(rs_dir, n, year, months).replace(".tif", "_lstfusion.tif")
            for n in names]


# --------------------------------------------------------------------------- #
# The raster
# --------------------------------------------------------------------------- #
def _aoi_wgs84(aoi, aoi_crs):
    if isinstance(aoi, (gpd.GeoDataFrame, gpd.GeoSeries)):
        geoms = aoi.geometry if isinstance(aoi, gpd.GeoDataFrame) else aoi
        return shapely.union_all(utils.valid_geometries(geoms.to_crs("EPSG:4326")))
    return gpd.GeoSeries([aoi], crs=aoi_crs).to_crs("EPSG:4326").iloc[0]


def download_surface_indicators(aoi, path, year=None, months=DEFAULT_MONTHS,
                                aoi_crs="EPSG:4326", crs="EPSG:25831",
                                resolution=10, max_cloud_cover=20,
                                composition="median", update=False):
    """Fetch NDVI and LST over ``aoi`` and write them as one two-band GeoTIFF.

    Parameters
    ----------
    aoi : shapely geometry | geopandas.GeoSeries | geopandas.GeoDataFrame
        Area of interest (a bare geometry is in ``aoi_crs``).
    path : str
        Output GeoTIFF; reused as is when it exists and ``update`` is False.
    year : int, optional
        Season year (default: :func:`resolve_year`).
    months : (int, int), default (6, 8)
        First and last month of the season, for both NDVI and LST.
    aoi_crs : default "EPSG:4326"
        CRS of a bare-geometry ``aoi``.
    crs : default "EPSG:25831"
        CRS of the output grid (metric).
    resolution : float, default 10
        Pixel size in metres (Sentinel-2's native 10 m; LST is resampled
        bilinearly from the 30 m Landsat product).
    max_cloud_cover : int, default 20
        Maximum scene cloud cover (%); clouds within kept scenes are masked
        per pixel.
    composition : {"median", "best_scene"}, default "median"
        Per-pixel median of the season's clear observations, or the single
        clearest date.
    update : bool, default False
        Re-download even when ``path`` exists.

    Returns
    -------
    str
        ``path``. Band 1 is ``ndvi`` (-1..1), band 2 ``lst`` (°C); NaN where no
        clear observation. Tags record the season, scene ids and source.
    """
    if os.path.exists(path) and not update:
        return path
    sat = _greenshadow_satellite()
    year = resolve_year(year, months)
    start, end = season_dates(year, months)
    geom = _aoi_wgs84(aoi, aoi_crs)

    try:
        from greenshadow import logging_utils
        logging_utils.set_verbose(utils.is_verbose())
    except Exception:
        pass
    with warnings.catch_warnings():
        # odc-loader reprojects through an in-memory dataset without a
        # geotransform; rasterio warns although the result is georeferenced.
        warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
        ds = sat.get_vegetation_surface_indices(
            geom,
            ndvi_start_date=start, ndvi_end_date=end,
            lst_start_date=start, lst_end_date=end,
            max_cloud_cover=max_cloud_cover, composition=composition,
            resolution=resolution, crs=crs,
        )

    arr = np.stack([ds[b].values.astype("float32") for b in RS_BANDS])
    transform = ds.rio.transform()
    import greenshadow
    tags = {str(k): str(v) for k, v in ds.attrs.items()}
    tags.update(year=str(year), months=f"{int(months[0])}-{int(months[1])}",
                source=f"greenshadow {getattr(greenshadow, '__version__', '?')}: "
                       "NDVI Sentinel-2 L2A, LST Landsat 8/9 C2 L2 ST_B10")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.part"
    with rasterio.open(tmp, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=len(RS_BANDS), dtype="float32", crs=ds.rio.crs,
                       transform=transform, nodata=np.nan, compress="deflate",
                       tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(arr)
        for i, b in enumerate(RS_BANDS, start=1):
            dst.set_band_description(i, b)
        dst.update_tags(**tags)
    os.replace(tmp, path)
    return path


def municipality_surface_indicators(rs_dir, name, bounds, crs="EPSG:25831", year=None,
                                    months=DEFAULT_MONTHS, buffer_m=300, update=False,
                                    **kwargs):
    """Cached surface-indicators raster of one area (e.g. a municipality).

    ``bounds`` ``(minx, miny, maxx, maxy)`` in ``crs`` (e.g. the buildings'
    total bounds) is widened by ``buffer_m`` so the buffers around edge
    buildings stay inside the raster. ``kwargs`` go to
    :func:`download_surface_indicators`. Returns the raster path.
    """
    year = resolve_year(year, months)
    path = surface_indicators_path(rs_dir, name, year, months)
    minx, miny, maxx, maxy = bounds
    aoi = box(minx - buffer_m, miny - buffer_m, maxx + buffer_m, maxy + buffer_m)
    if os.path.exists(path) and not update and not raster_covers(path, bounds, crs):
        utils.log_detail(f"remote sensing: {os.path.basename(path)} does not cover the "
                         "area; rebuilding it")
        update = True
    return download_surface_indicators(aoi, path, year=year, months=months, aoi_crs=crs,
                                       crs=crs, update=update, **kwargs)


def raster_covers(path, bounds, crs, tolerance_m=50.0):
    """Whether the raster at ``path`` covers ``bounds`` ``(minx, miny, maxx,
    maxy)`` in ``crs`` (to ``tolerance_m``): a cache built for a smaller extent
    (e.g. the buildings' only) must be rebuilt."""
    with rasterio.open(path) as src:
        b = src.bounds
        if str(src.crs) != str(gpd.GeoSeries([], crs=crs).crs):
            b = gpd.GeoSeries([box(*b)], crs=src.crs).to_crs(crs).total_bounds
            b = rasterio.coords.BoundingBox(*b)
    minx, miny, maxx, maxy = bounds
    t = tolerance_m
    return b.left <= minx + t and b.bottom <= miny + t and b.right >= maxx - t and b.top >= maxy - t


def read_surface_indicators(path):
    """Read a surface-indicators raster.

    Returns
    -------
    dict
        ``{"bands": {name: 2-D float array}, "transform", "crs", "tags"}``.
    """
    with rasterio.open(path) as src:
        names = [d or RS_BANDS[i] for i, d in enumerate(src.descriptions)]
        return {"bands": {n: src.read(i + 1).astype("float64") for i, n in enumerate(names)},
                "transform": src.transform, "crs": src.crs, "tags": src.tags()}


def _as_raster(raster):
    return read_surface_indicators(raster) if isinstance(raster, (str, os.PathLike)) else raster


def mosaic_surface_indicators(paths):
    """Read one or several surface-indicators rasters (e.g. one per
    municipality) as one, in the dict form of :func:`read_surface_indicators`.
    Where they overlap the first path wins, so no pixel is counted twice."""
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    if len(paths) == 1:
        return read_surface_indicators(paths[0])
    from rasterio.merge import merge
    srcs = [rasterio.open(p) for p in paths]
    try:
        arr, transform = merge(srcs, nodata=np.nan)
        names = [d or RS_BANDS[i] for i, d in enumerate(srcs[0].descriptions)]
        return {"bands": {n: arr[i].astype("float64") for i, n in enumerate(names)},
                "transform": transform, "crs": srcs[0].crs, "tags": srcs[0].tags()}
    finally:
        for src in srcs:
            src.close()


def fill_gaps(raster, max_distance_m=300.0, smoothing_iterations=0):
    """Interpolate the pixels without a clear observation from the valid ones.

    Clouds, cloud shadows and unreadable tiles leave holes in the season
    composite. Each hole pixel within ``max_distance_m`` of valid data gets the
    inverse-distance-weighted value of the valid pixels around it (GDAL
    ``FillNodata``, through :func:`rasterio.fill.fillnodata`); farther ones stay
    NaN. The returned dict also carries ``"interpolated"``: ``{band: bool
    array}`` marking the filled pixels, which the aggregations report as
    ``{band}_interpolated_share``. Bands listed in the raster's
    ``"no_gap_fill"`` (e.g. products masked to the municipality on purpose)
    are left as they are.

    Parameters
    ----------
    raster : str | dict
        Raster path or :func:`read_surface_indicators` dict.
    max_distance_m : float, default 300
        Search distance for valid pixels, in metres.
    smoothing_iterations : int, default 0
        3x3 smoothing passes over the filled pixels.

    Returns
    -------
    dict
        Same form as :func:`read_surface_indicators`, plus ``"interpolated"``.
    """
    from rasterio.fill import fillnodata
    rs = _as_raster(raster)
    pixel = abs(rs["transform"].a)
    bands, filled = {}, {}
    skip = set(rs.get("no_gap_fill", ()))
    for name, a in rs["bands"].items():
        if name in skip:                      # no interpolated share either
            bands[name] = a.copy()
            continue
        valid = np.isfinite(a)
        if valid.all() or not valid.any():
            bands[name], filled[name] = a.copy(), np.zeros(a.shape, dtype=bool)
            continue
        out = fillnodata(np.where(valid, a, 0.0).astype("float32"),
                         mask=valid.astype("uint8"),
                         max_search_distance=max(1.0, max_distance_m / pixel),
                         smoothing_iterations=int(smoothing_iterations)).astype(
                             a.dtype if a.dtype.kind == "f" else "float64")
        # fillnodata leaves out-of-reach holes at the 0 placeholder.
        reached = valid.copy()
        if max_distance_m > 0:
            from scipy.ndimage import distance_transform_edt
            reached = distance_transform_edt(~valid) * pixel <= max_distance_m
        out[~reached] = np.nan
        bands[name], filled[name] = out, reached & ~valid
    return {**rs, "bands": bands, "interpolated": filled}


# --------------------------------------------------------------------------- #
# Pixel tables and summaries
# --------------------------------------------------------------------------- #
def _pixel_table(rs):
    """Pixel centres with at least one valid band: DataFrame of x, y + bands."""
    bands = rs["bands"]
    first = next(iter(bands.values()))
    valid = np.zeros(first.shape, dtype=bool)
    for a in bands.values():
        valid |= np.isfinite(a)
    rows, cols = np.nonzero(valid)
    t = rs["transform"]
    xs = t.c + (cols + 0.5) * t.a + (rows + 0.5) * t.b
    ys = t.f + (cols + 0.5) * t.d + (rows + 0.5) * t.e
    df = pd.DataFrame({"x": xs, "y": ys})
    for name, a in bands.items():
        df[name] = a[rows, cols]
    for name, m in rs.get("interpolated", {}).items():
        df[f"{name}_interpolated"] = m[rows, cols]
    return df


def _summarise(df, key):
    """Per-``key`` pixel statistics: ``{band}_mean/_std/_p10/_p90``,
    ``green_share`` (share of valid NDVI pixels >= 0.3), ``n_pixels`` and, for
    a gap-filled raster (:func:`fill_gaps`), ``{band}_interpolated_share``."""
    bands = [b for b in df.columns
             if b != key and b not in ("x", "y") and not str(b).endswith("_interpolated")]
    g = df.groupby(key, sort=False)
    out = g.size().rename("n_pixels").to_frame()
    for b in bands:
        out[f"{b}_mean"] = g[b].mean()
        out[f"{b}_std"] = g[b].std(ddof=0)
        qs = [p / 100 for p in _PERCENTILES]
        # reindex: no pixel at all (empty frame) leaves no quantile columns.
        q = g[b].quantile(qs).unstack().reindex(columns=qs) if len(df) else None
        for p in _PERCENTILES:
            out[f"{b}_p{p}"] = q[p / 100] if q is not None else np.nan
    if "ndvi" in bands:
        green = (df["ndvi"] >= GREEN_NDVI_THRESHOLD).where(df["ndvi"].notna())
        out["green_share"] = green.groupby(df[key], sort=False).mean()
    for b in bands:
        if f"{b}_interpolated" in df.columns:
            share = df[f"{b}_interpolated"].astype(float).where(df[b].notna())
            out[f"{b}_interpolated_share"] = share.groupby(df[key], sort=False).mean()
    return out


def _check_metric(crs, what):
    if crs is None or not gpd.GeoSeries([], crs=crs).crs.is_projected:
        raise ValueError(f"{what} needs a projected (metric) CRS, got {crs}.")


# --------------------------------------------------------------------------- #
# Aggregations of the raster: grid, H3, street network
# --------------------------------------------------------------------------- #
def _cell_statistics(rs, codes):
    """:func:`_summarise` from a cell code per pixel instead of a pixel table.

    ``codes`` (2-D, the raster's shape) holds each pixel's cell number, -1 for
    none. Each band is reduced on its own with a sort and ``np.add.reduceat``
    (a few arrays the size of its valid pixels), instead of one pandas table of
    every pixel and band, which took tens of GB on a metropolitan raster. Same
    columns and values: ``n_pixels``, ``{band}_mean/_std/_p10/_p90`` (std with
    ddof 0, percentiles linearly interpolated as pandas), ``green_share``,
    ``{band}_interpolated_share``. Returns a DataFrame indexed by cell number.
    """
    bands = rs["bands"]
    codes = np.asarray(codes)
    inside = codes >= 0
    anyv = np.zeros(codes.shape, dtype=bool)
    for a in bands.values():
        anyv |= np.isfinite(a)
    cells = np.unique(codes[inside & anyv])
    out = pd.DataFrame(index=pd.Index(cells, name="__cell"))
    out["n_pixels"] = pd.Series(np.bincount(np.searchsorted(cells, codes[inside & anyv]),
                                            minlength=len(cells)), index=out.index)

    def _reduce(values, cell_of):
        order = np.lexsort((values, cell_of))
        v, c = values[order], cell_of[order]
        del order
        start = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
        n = np.diff(np.r_[start, len(v)])
        mean = np.add.reduceat(v, start) / n
        dev = v - np.repeat(mean, n)
        std = np.sqrt(np.add.reduceat(dev * dev, start) / n)
        res = {"mean": mean, "std": std}
        for p in _PERCENTILES:
            pos = (n - 1) * (p / 100.0)
            lo = np.floor(pos).astype(np.int64)
            hi = np.ceil(pos).astype(np.int64)
            a, b = v[start + lo], v[start + hi]
            res[f"p{p}"] = a + (b - a) * (pos - lo)
        return c[start], res

    for name, a in bands.items():
        m = inside & np.isfinite(a)
        cols = {f"{name}_{k}": np.full(len(cells), np.nan) for k in ("mean", "std")}
        cols.update({f"{name}_p{p}": np.full(len(cells), np.nan) for p in _PERCENTILES})
        if m.any():
            which, res = _reduce(a[m].astype("float64"), codes[m])
            at = np.searchsorted(cells, which)
            for k, v in res.items():
                cols[f"{name}_{k}"][at] = v
        for k, v in cols.items():
            out[k] = v
    if "ndvi" in bands:
        a = bands["ndvi"]
        m = inside & np.isfinite(a)
        at = np.searchsorted(cells, codes[m])
        n = np.bincount(at, minlength=len(cells))
        g = np.bincount(at, weights=(a[m] >= GREEN_NDVI_THRESHOLD).astype(float), minlength=len(cells))
        out["green_share"] = np.where(n > 0, g / np.maximum(n, 1), np.nan)
    for name, flag in rs.get("interpolated", {}).items():
        if name not in bands:
            continue
        m = inside & np.isfinite(bands[name])
        at = np.searchsorted(cells, codes[m])
        n = np.bincount(at, minlength=len(cells))
        f = np.bincount(at, weights=flag[m].astype(float), minlength=len(cells))
        out[f"{name}_interpolated_share"] = np.where(n > 0, f / np.maximum(n, 1), np.nan)
    return out


def _pixel_centres(rs):
    """Pixel-centre x of each column and y of each row (north-up rasters)."""
    t = rs["transform"]
    h, w = next(iter(rs["bands"].values())).shape
    return t.c + (np.arange(w) + 0.5) * t.a, t.f + (np.arange(h) + 0.5) * t.e


def aggregate_to_grid(raster, cell_size_m=100, cell_id_col="cell_id"):
    """Summarise the surface-indicators pixels onto a square grid.

    Cells are aligned to multiples of ``cell_size_m`` in the raster CRS, so the
    same cell has the same ``cell_id`` (``"{floor(x/size)}_{floor(y/size)}"``)
    in every run and area. Each pixel goes to the cell holding its centre.

    Parameters
    ----------
    raster : str | dict
        Path to a raster written by :func:`download_surface_indicators`, or the
        dict returned by :func:`read_surface_indicators`.
    cell_size_m : float, default 100
        Cell side in metres.
    cell_id_col : str, default "cell_id"

    Returns
    -------
    geopandas.GeoDataFrame
        One row per cell with data, in the raster CRS: ``n_pixels``,
        ``ndvi_mean/_std/_p10/_p90``, ``lst_mean/_std/_p10/_p90`` (°C) and
        ``green_share``.
    """
    rs = _as_raster(raster)
    _check_metric(rs["crs"], "aggregate_to_grid")
    t = rs["transform"]
    if t.b != 0 or t.d != 0:                      # rotated raster: pixel table path
        return _aggregate_to_grid_table(rs, cell_size_m, cell_id_col)
    # The cell of each pixel from its row and column alone.
    xs, ys = _pixel_centres(rs)
    ux, col_cell = np.unique(np.floor(xs / cell_size_m).astype(np.int64), return_inverse=True)
    uy, row_cell = np.unique(np.floor(ys / cell_size_m).astype(np.int64), return_inverse=True)
    codes = row_cell.astype(np.int64)[:, None] * len(ux) + col_cell.astype(np.int64)[None, :]
    out = _cell_statistics(rs, codes)
    del codes
    keys = out.index.to_numpy()
    cix, ciy = ux[keys % len(ux)], uy[keys // len(ux)]
    geom = shapely.box(cix * cell_size_m, ciy * cell_size_m,
                       (cix + 1) * cell_size_m, (ciy + 1) * cell_size_m)
    out = out.reset_index(drop=True)
    out.insert(0, cell_id_col, [f"{i}_{j}" for i, j in zip(cix, ciy)])
    return gpd.GeoDataFrame(out, geometry=geom, crs=rs["crs"])


def _aggregate_to_grid_table(rs, cell_size_m, cell_id_col):
    px = _pixel_table(rs)
    ix = np.floor(px["x"].to_numpy() / cell_size_m).astype(np.int64)
    iy = np.floor(px["y"].to_numpy() / cell_size_m).astype(np.int64)
    # One integer key per cell (ix, iy fit in 32 bits for any metric CRS).
    px["__cell"] = (ix << 32) + (iy - iy.min())
    out = _summarise(px.drop(columns=["x", "y"]), "__cell")
    keys = out.index.to_numpy()
    cix = keys >> 32
    ciy = (keys & 0xFFFFFFFF) + iy.min()
    geom = shapely.box(cix * cell_size_m, ciy * cell_size_m,
                       (cix + 1) * cell_size_m, (ciy + 1) * cell_size_m)
    out = out.reset_index(drop=True)
    out.insert(0, cell_id_col, [f"{i}_{j}" for i, j in zip(cix, ciy)])
    return gpd.GeoDataFrame(out, geometry=geom, crs=rs["crs"])


def aggregate_to_h3(raster, resolution=10, cell_id_col="h3_id"):
    """Summarise the surface-indicators pixels onto H3 hexagons.

    Each pixel goes to the hexagon holding its centre. Resolution 10 (~15 000 m²,
    ~150 pixels of 10 m) or 11 (~2 100 m²) suit the 10 m grid; at 12 and finer a
    hexagon holds only a few pixels.

    Parameters
    ----------
    raster : str | dict
        Raster path or :func:`read_surface_indicators` dict.
    resolution : int, default 10
        H3 resolution.
    cell_id_col : str, default "h3_id"

    Returns
    -------
    geopandas.GeoDataFrame
        One row per hexagon with data, in EPSG:4326, with the same statistics as
        :func:`aggregate_to_grid`.
    """
    try:
        import h3
    except ImportError as exc:
        raise ImportError("aggregate_to_h3 requires the h3 package: "
                          "pip install 'hypercadaster_ES[aggregation]'") from exc
    import pyproj
    rs = _as_raster(raster)
    if resolution >= 12:
        utils.log_detail(f"remote_sensing.aggregate_to_h3: resolution {resolution} hexagons "
                         "hold only a few 10 m pixels each")
    t = rs["transform"]
    h_, w_ = next(iter(rs["bands"].values())).shape
    # The hexagons over the raster (its footprint widened by two edges), drawn
    # onto the pixel grid: each pixel gets the hexagon holding its centre, with
    # no per-pixel H3 call.
    from rasterio import features
    to_ll = pyproj.Transformer.from_crs(rs["crs"], "EPSG:4326", always_xy=True)
    to_xy = pyproj.Transformer.from_crs("EPSG:4326", rs["crs"], always_xy=True)
    x0, y0, x1, y1 = rasterio.transform.array_bounds(h_, w_, t)
    pad = 2 * h3.average_hexagon_edge_length(resolution, unit="m")
    ring = shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad).exterior.coords
    lon, lat = to_ll.transform(*np.asarray(ring).T)
    hexes = sorted(h3.geo_to_cells(h3.LatLngPoly(list(zip(lat, lon))), resolution))
    shapes = []
    for i, hx in enumerate(hexes):
        b = np.asarray(h3.cell_to_boundary(hx))
        bx, by = to_xy.transform(b[:, 1], b[:, 0])
        shapes.append((Polygon(zip(bx, by)), i))
    codes = features.rasterize(shapes, out_shape=(h_, w_), transform=t, fill=-1, dtype="int32")
    out = _cell_statistics(rs, codes)
    del codes
    ids = np.asarray(hexes, dtype=object)[out.index.to_numpy()]
    out = out.reset_index(drop=True)
    out.insert(0, cell_id_col, ids)
    geom = [Polygon([(x, y) for y, x in h3.cell_to_boundary(h)]) for h in out[cell_id_col]]
    return gpd.GeoDataFrame(out, geometry=geom, crs="EPSG:4326")


def aggregate_to_network(raster, streets, buffer_m=20.0, node_buffer_m=None, as_nx=False):
    """Summarise the surface-indicators pixels onto a street network.

    The streets are noded into a graph with city2graph (see
    :func:`hypercadaster_ES.mergers.street_graph`); every edge gets the
    statistics of the pixels whose centre lies within ``buffer_m`` of it (the
    street corridor: carriageway, pavements, street trees) and every node those
    within ``node_buffer_m`` of the intersection.

    Parameters
    ----------
    raster : str | dict
        Raster path or :func:`read_surface_indicators` dict.
    streets : geopandas.GeoDataFrame
        Street centrelines (e.g.
        :func:`hypercadaster_ES.utils.get_streets_open_street_maps`); reprojected
        to the raster CRS.
    buffer_m : float, default 20
        Corridor half-width around each edge, in metres.
    node_buffer_m : float, optional
        Radius around each node (default ``buffer_m``).
    as_nx : bool, default False
        Return a networkx MultiGraph (city2graph ``gdf_to_nx``) instead of the
        GeoDataFrames.

    Returns
    -------
    (geopandas.GeoDataFrame, geopandas.GeoDataFrame) | networkx.MultiGraph
        ``(nodes, edges)`` as built by :func:`~hypercadaster_ES.mergers.street_graph`
        (``length_m`` on edges) plus ``n_pixels``, ``ndvi_*``, ``lst_*`` and
        ``green_share`` on both; or the graph carrying them as attributes.
    """
    from hypercadaster_ES import mergers
    rs = _as_raster(raster)
    _check_metric(rs["crs"], "aggregate_to_network")
    nodes, edges = mergers.street_graph(streets.to_crs(rs["crs"]))
    px = _pixel_table(rs)
    tree = shapely.STRtree(shapely.points(px["x"].to_numpy(), px["y"].to_numpy()))
    values = px.drop(columns=["x", "y"])

    def _attach(gdf, distance):
        if len(gdf) == 0:
            return gdf
        i_geom, i_px = tree.query(gdf.geometry.values, predicate="dwithin", distance=distance)
        pairs = values.iloc[i_px].reset_index(drop=True)
        pairs["__k"] = i_geom
        stats = _summarise(pairs, "__k").reindex(np.arange(len(gdf)))
        stats["n_pixels"] = stats["n_pixels"].fillna(0).astype(int)
        stats.index = gdf.index
        return gdf.join(stats)

    edges = _attach(edges, buffer_m)
    nodes = _attach(nodes, buffer_m if node_buffer_m is None else node_buffer_m)
    if as_nx:
        import city2graph as c2g
        return c2g.gdf_to_nx(nodes, edges, multigraph=True)
    return nodes, edges


# --------------------------------------------------------------------------- #
# Building-level join (hc.merge(remote_sensing_layer=True))
# --------------------------------------------------------------------------- #
def _disk_means(rs, radius_m):
    """Per band, the mean of the valid pixels within ``radius_m`` of each pixel
    centre (FFT convolution with a disk), plus the green share."""
    from scipy.signal import fftconvolve
    t = rs["transform"]
    r = int(np.floor(radius_m / abs(t.a)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = ((xx * abs(t.a)) ** 2 + (yy * abs(t.e)) ** 2 <= radius_m ** 2).astype("float64")

    def _mean(values, valid):
        num = fftconvolve(np.where(valid, values, 0.0), disk, mode="same")
        den = fftconvolve(valid.astype("float64"), disk, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
        # FFT round-off can step a hair outside the values' range.
        finite = values[valid]
        return np.clip(mean, finite.min(), finite.max()) if finite.size else mean

    out = {}
    for name, a in rs["bands"].items():
        out[name] = _mean(a, np.isfinite(a))
    if "ndvi" in rs["bands"]:
        a = rs["bands"]["ndvi"]
        out["green_share"] = _mean((a >= GREEN_NDVI_THRESHOLD).astype("float64"), np.isfinite(a))
    return out


def _sample(arrays, transform, xs, ys):
    """Values of each array at the pixels holding points (NaN outside)."""
    inv = ~transform
    cols, rows = inv * (np.asarray(xs), np.asarray(ys))
    rows, cols = np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)
    out = {}
    for name, a in arrays.items():
        ok = (rows >= 0) & (rows < a.shape[0]) & (cols >= 0) & (cols < a.shape[1])
        v = np.full(len(rows), np.nan)
        v[ok] = a[rows[ok], cols[ok]]
        out[name] = v
    return out


def building_surface_indicators(geoms, raster, buffers=(100,)):
    """Surface indicators of each building.

    - ``{band}``: mean of the pixels whose centre lies inside the footprint; a
      footprint smaller than a pixel (no centre inside) takes the pixel under
      its centroid.
    - ``{band}_{b}m`` and ``green_share_{b}m``: mean of the pixels within
      ``b`` metres of the footprint centroid, for each ``b`` in ``buffers``.

    Parameters
    ----------
    geoms : geopandas.GeoSeries
        Footprints, in the raster CRS.
    raster : str | dict
        Raster path or :func:`read_surface_indicators` dict.
    buffers : sequence[float], default (100,)
        Radii (m) of the neighbourhood statistics.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``geoms``.
    """
    rs = _as_raster(raster)
    out = pd.DataFrame(index=geoms.index)
    valid = geoms.notna().to_numpy() & ~geoms.is_empty.to_numpy()
    g = geoms.values[valid]
    cent = shapely.centroid(g)
    cx, cy = shapely.get_x(cent), shapely.get_y(cent)

    # Footprint means: the pixels whose centre lies inside each footprint
    # (GDAL's rasterize rule; where footprints overlap, a pixel goes to one).
    from rasterio import features
    shape = next(iter(rs["bands"].values())).shape
    owner = features.rasterize(((geom, i + 1) for i, geom in enumerate(g)),
                               out_shape=shape, transform=rs["transform"],
                               fill=0, dtype="int32")
    at_centroid = _sample(rs["bands"], rs["transform"], cx, cy)
    for name, a in rs["bands"].items():
        m = (owner > 0) & np.isfinite(a)
        sums = np.bincount(owner[m], weights=a[m], minlength=len(g) + 1)[1:]
        cnt = np.bincount(owner[m], minlength=len(g) + 1)[1:]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = sums / cnt
        col = np.full(len(geoms), np.nan)
        col[valid] = np.where(cnt > 0, mean, at_centroid[name])
        out[name] = col

    # Neighbourhood means: disk around the centroid.
    for b in buffers:
        b = float(b)
        sampled = _sample(_disk_means(rs, b), rs["transform"], cx, cy)
        tag = f"{int(b)}m" if b.is_integer() else f"{b:g}m"
        for name, v in sampled.items():
            col = np.full(len(geoms), np.nan)
            col[valid] = v
            out[f"{name}_{tag}"] = col
    return out


def join_remote_sensing(gdf, rs_dir, year=None, months=DEFAULT_MONTHS, buffers=(100,),
                        max_cloud_cover=20, resolution=10, composition="median",
                        update=False, lst_model=False, lst_model_years=5, era5_dir=None,
                        lst_fusion=False, cadaster_dir=None, by_municipality=True, bbox=None,
                        name=None, heatwave=None, verbose=True):
    """Join the NDVI and LST surface indicators onto every building.

    One raster per municipality (``cadaster_code``; the whole frame when the
    column is absent, or with ``by_municipality=False`` / a ``bbox``) is fetched
    through greenshadow and cached under ``rs_dir`` (see
    :func:`municipality_surface_indicators`), then each building
    gets (see :func:`building_surface_indicators`):

    - ``rs__ndvi_{year}`` / ``rs__lst_{year}``: mean over the footprint (the
      roof, for NDVI; LST is ~100 m effective, so this is the block's surface
      temperature).
    - ``rs__ndvi_{b}m_{year}``, ``rs__lst_{b}m_{year}``,
      ``rs__green_share_{b}m_{year}``: within ``b`` m of the building, for each
      ``b`` in ``buffers`` (the vegetation and heat of its surroundings).

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Building frame (active geometry = footprint). A geographic CRS is
        handled in EPSG:25831.
    rs_dir : str
        Cache directory of the rasters (``utils.remote_sensing_dir_(wd)``).
    year : int, optional
        Season year (default: latest complete season, :func:`resolve_year`).
    months : (int, int), default (6, 8)
        Season months (June-August).
    buffers : sequence[float], default (100,)
        Neighbourhood radii in metres.
    max_cloud_cover, resolution, composition, update
        See :func:`download_surface_indicators`.
    lst_model : bool, default False
        Also fit the per-pixel LST model at the Landsat overpass
        (:mod:`hypercadaster_ES.lst_model`) on ``lst_model_years`` years of clear
        Landsat dates and the ERA5-Land weather in ``era5_dir``, and add
        ``rs__lst_model_{season,heatwave,hottest}[_{b}m]_{year}``: the predicted
        overpass-time LST averaged over the season, over its heatwave days, and on
        its hottest day. The products raster is written next to the surface
        indicators (``*_lstmodel.tif``, same grid).
    lst_model_years : int | sequence[int], default 5
        Training years (most recent complete ones, up to ``year``).
    era5_dir : str, optional
        ERA5-Land cache (``utils.weather_era5_dir_(wd)``); required with ``lst_model``.
    lst_fusion : bool, default False
        Also predict the afternoon, evening and night LST from MODIS
        (:mod:`hypercadaster_ES.lst_fusion`; implies ``lst_model``, whose
        overpass LST is one of the sharpening predictors), and add
        ``rs__lst_{afternoon,evening,night}_{season,heatwave,hottest}[_{b}m]_{year}``.
        The fusion raster is written next to the surface indicators
        (``*_lstfusion.tif``, same grid), masked to the municipality.
    cadaster_dir : str, optional
        Cadastre directory (``utils.cadaster_dir_(wd)``): the municipality
        polygon of ``lst_fusion`` comes from its cadastral zoning; without it the
        fusion is fitted and kept over the whole raster.
    by_municipality : bool, default True
        One raster (and LST model / fusion) per municipality. ``False``: one for
        the whole frame, e.g. the buildings of every municipality of a bounding
        box gathered after their ``hc.merge`` runs, so the satellite products are
        continuous across municipal borders and the models are fitted once.
    bbox : sequence[float], optional
        WGS84 ``[min_lon, min_lat, max_lon, max_lat]`` (as
        :func:`hypercadaster_ES.utils.get_ine_codes_from_bounding_box`): the
        extent of that single raster, widened to the whole outline of the
        municipalities it touches (implies ``by_municipality=False``; default
        extent: the buildings' and the municipalities').
    name : str, optional
        Cache name of that single raster (default ``bbox_{bbox}`` or
        ``area_{bounds}``).
    heatwave : dict, optional
        :func:`hypercadaster_ES.weather.point_weather` arguments (``era5_dir``,
        ``dem_dir``, ``census_dir``, ``stations``...): the LST model's and the
        fusion's heatwave days come from the corrected weather at each area's
        centre, as the weather layer's (else ERA5-Land's own there).
    verbose : bool, default True
        Per-municipality progress.

    Returns
    -------
    geopandas.GeoDataFrame
        ``gdf`` with the ``rs__*`` columns. Degrades gracefully: a municipality
        whose raster cannot be obtained keeps NaN, and a missing greenshadow
        skips the layer with a warning.
    """
    def log(msg):
        if verbose:
            utils.log_detail(f"remote sensing: {msg}")

    if gdf is None or len(gdf) == 0:
        return gdf
    lst_model = lst_model or lst_fusion
    year = resolve_year(year, months)
    utils.log_step(f"Joining the satellite NDVI and land surface temperature "
                   f"(months {int(months[0])}-{int(months[1])} of {year})")
    try:
        _greenshadow_satellite()
    except ImportError as exc:
        utils.log_detail(f"remote sensing skipped: {exc}")
        return gdf

    geoms = gdf.geometry
    work_crs = gdf.crs if (gdf.crs is not None and gdf.crs.is_projected) else "EPSG:25831"
    if geoms.crs != work_crs:
        geoms = geoms.to_crs(work_crs)
    whole = bbox is not None or not by_municipality
    keys = (gdf["cadaster_code"].astype(str) if ("cadaster_code" in gdf.columns and not whole)
            else pd.Series("area", index=gdf.index))
    codes_all = (sorted(gdf["cadaster_code"].dropna().astype(str).unique())
                 if "cadaster_code" in gdf.columns else [])

    # Positional throughout: the merged frame's index need not be unique.
    key_arr = keys.to_numpy()
    out = {}
    for code in sorted(pd.unique(key_arr)):
        mask = (key_arr == code) & geoms.notna().to_numpy() & ~geoms.is_empty.to_numpy()
        if not mask.any():
            continue
        sub = geoms[mask].reset_index(drop=True)
        bounds = sub.total_bounds
        if code != "area":
            area_name, area_codes = code, [code]
        else:
            area_codes = codes_all
            if bbox is not None:
                bounds = gpd.GeoSeries([shapely.box(*map(float, bbox))], crs="EPSG:4326") \
                    .to_crs(work_crs).total_bounds
                area_name = bbox_name(bbox, name)
            else:
                area_name = name or "area_" + "_".join(f"{v:.0f}" for v in bounds)
        # The municipalities' outline (cadastral zoning): the raster covers all
        # of it, not only the buildings' extent, and the fusion is masked to it.
        parts = ([utils.municipality_area(cadaster_dir, c, work_crs) for c in area_codes]
                 if cadaster_dir else [])
        parts = [a for a in parts if a is not None]
        area = shapely.union_all(parts) if parts else None
        if area is not None:
            ab = area.bounds
            bounds = np.array([min(bounds[0], ab[0]), min(bounds[1], ab[1]),
                               max(bounds[2], ab[2]), max(bounds[3], ab[3])])
        try:
            path = municipality_surface_indicators(
                rs_dir, area_name, bounds, crs=work_crs, year=year, months=months,
                buffer_m=max([300.0] + [float(b) + 50 for b in buffers]),
                update=update, max_cloud_cover=max_cloud_cover,
                resolution=resolution, composition=composition)
            stats = building_surface_indicators(sub, path, buffers=buffers)
        except Exception as exc:  # noqa: BLE001 - one area must not sink the merge
            utils.log_detail(f"remote sensing: {area_name} skipped ({type(exc).__name__}: {exc})")
            continue
        mpath = None
        # The heatwave days at the buildings' median position.
        hw = None
        if heatwave and (lst_model or lst_fusion):
            cen = shapely.centroid(np.asarray(sub.values))
            hw = dict(heatwave, at=(float(np.median(shapely.get_x(cen))),
                                    float(np.median(shapely.get_y(cen)))))
        if lst_model:
            try:
                from hypercadaster_ES import lst_model as lm
                mpath = lm.lst_model_for_area(
                    rs_dir, area_name, bounds, work_crs, era5_dir, year, months,
                    training_years=lst_model_years, like=path,
                    buffer_m=max([300.0] + [float(b) + 50 for b in buffers]), update=update,
                    heatwave=hw)
                mr = read_surface_indicators(mpath)
                mr["bands"] = {k: v for k, v in mr["bands"].items()
                               if k in ("lst_model_season", "lst_model_heatwave", "lst_model_hottest")}
                stats = stats.join(building_surface_indicators(sub, mr, buffers=buffers))
            except Exception as exc:  # noqa: BLE001 - the model is an extra
                utils.log_detail(f"remote sensing: {area_name} LST model skipped "
                                 f"({type(exc).__name__}: {exc})")
        if lst_fusion:
            try:
                from hypercadaster_ES import lst_fusion as lf
                fpath = lf.lst_fusion_for_area(
                    rs_dir, area_name, bounds, work_crs, era5_dir, year, months,
                    training_years=lst_model_years, like=path, model_raster=mpath,
                    geoms=sub.values, area=area, update=update, heatwave=hw)
                fr = read_surface_indicators(fpath)
                stats = stats.join(building_surface_indicators(sub, fr, buffers=buffers))
            except Exception as exc:  # noqa: BLE001 - the fusion is an extra
                utils.log_detail(f"remote sensing: {area_name} MODIS day/night fusion skipped "
                                 f"({type(exc).__name__}: {exc})")
        log(f"{area_name}: {mask.sum()} buildings, NDVI {np.nanmean(stats['ndvi']):.2f}, "
            f"LST {np.nanmean(stats['lst']):.1f} °C")
        for c in stats.columns:
            col = out.setdefault(f"{RS_PREFIX}{c}_{year}", np.full(len(gdf), np.nan))
            col[mask] = stats[c].to_numpy()

    if not out:
        return gdf
    return utils.add_columns(gdf, out)
