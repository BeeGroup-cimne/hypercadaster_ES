"""Aggregate a merged building frame, and the satellite NDVI / LST, onto a
square grid and H3 cells; export a GeoPackage and a styled QGIS project.

What is aggregated is set in a YAML file (default: the packaged
``aggregation_config.yaml``; see :func:`load_config`):

- **buildings**: per-building columns and how each is aggregated per cell
  (``sum``, ``mean``, ``median``, ``min``, ``max``, ``std``, ``count``,
  ``nunique``, ``mode``, ``sum_per_ha``, an area-``weight``-ed mean, or the
  ``share`` of buildings with some ``values``). Columns may carry a ``{year}``
  placeholder (``so__net_income_per_household_{year}``) and ``derived`` columns
  can be computed first from a pandas expression. **An entry whose column is
  not in the frame is skipped** (and listed in the provenance table,
  ``{name}_columns.csv``), so one file serves frames with and without the
  optional layers.
- **satellite**: which statistics of the NDVI / LST raster
  (:mod:`hypercadaster_ES.remote_sensing`) to keep. Cell values come from the
  **pixels**, not from the buildings, after interpolating the pixels with no
  clear observation (:func:`hypercadaster_ES.remote_sensing.fill_gaps`), so
  every cell gets a value, with or without buildings.
- **aggregations**, **cells** and **qgis**: the geographical aggregations
  (``buildings``, square grids ``grid_{size}m``, H3 hexagons ``h3_{size}m`` /
  ``h3_r{resolution}``; :func:`parse_aggregations`), which cells to keep, and
  the maps of the QGIS project.

Cell ids are absolute: ``"{floor(x/size)}_{floor(y/size)}"`` in the frame's
metric CRS for the grid and the H3 index for hexagons, so the building and
satellite aggregations of a cell join, and the same cell keeps its id across
runs and municipalities.

Entry point: :func:`aggregate_and_export`.
"""

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import yaml
from shapely.geometry import Polygon

from hypercadaster_ES import utils

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "aggregation_config.yaml")
"""The packaged default aggregation config."""

_BUILDER = os.path.join(os.path.dirname(__file__), "_qgis_builder.py")
_NUMERIC_OPS = {"sum", "mean", "median", "min", "max", "std", "sum_per_ha"}
_ALL_OPS = _NUMERIC_OPS | {"count", "nunique", "mode", "share"}
#: What a cell without buildings gets, per entry (``empty``): ``zero`` (it has
#: no dwellings, no residents...: amounts), ``null`` (a mean of nothing: income,
#: floors, year of construction, shares) or ``interpolate`` (a field that exists
#: everywhere, e.g. the climate: linear between the cells with buildings).
_EMPTY = {"zero", "null", "interpolate"}
_EMPTY_DEFAULT = {"sum": "zero", "sum_per_ha": "zero", "count": "zero"}
_YEAR = re.compile(r"(19|20)\d{2}")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path=None):
    """Read an aggregation config (YAML); ``None`` reads the packaged
    ``aggregation_config.yaml``. A dict is returned as is."""
    if isinstance(path, dict):
        return path
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _year_columns(columns, pattern):
    """``{year: column}`` for the columns matching ``pattern`` with ``{year}``
    standing for a 4-digit year (and ``*`` / ``?`` as shell wildcards)."""
    rx = re.compile("^" + re.escape(pattern).replace(r"\{year\}", r"(?P<year>\d{4})")
                    .replace(r"\*", ".*").replace(r"\?", ".") + "$")
    out = {}
    for c in columns:
        m = rx.match(str(c))
        if m:
            out[int(m.group("year"))] = c
    return out


def _is_listlike(series):
    sample = series.dropna().head(200)
    return bool(len(sample)) and sample.map(
        lambda v: isinstance(v, (list, tuple, dict, set, np.ndarray, bytes, bytearray))).any()


_YEAR_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\{year\}[A-Za-z0-9_]*")


def _common_years(expr, columns):
    """The years all the ``{year}`` columns of ``expr`` have (``None`` when it
    has none)."""
    tokens = set(_YEAR_TOKEN.findall(str(expr)))
    if not tokens:
        return None
    common = None
    for t in tokens:
        ys = set(_year_columns(columns, t))
        common = ys if common is None else common & ys
    return sorted(common)


def _expand_year(expr, columns):
    """``expr`` with its ``{year}`` columns set to the latest year all of them
    have (``None`` when there is none)."""
    years = _common_years(expr, columns)
    if years is None:
        return str(expr)
    if not years:
        return None
    return str(expr).replace("{year}", str(max(years)))


def add_derived_columns(frame, derived):
    """Evaluate the ``derived`` ``{name: pandas expression}`` entries on
    ``frame``. ``{year}`` in the expression's columns: the latest year they
    share, or, with ``{year}`` in the name too, every year they share (one
    column per year). Returns ``(frame, skipped)``, ``skipped`` mapping each
    name that could not be computed (e.g. a referenced column is absent) to the
    reason."""
    skipped = {}
    for name, expr in (derived or {}).items():
        years = _common_years(expr, frame.columns)
        if years is not None and not years:
            skipped[name] = f"derived '{expr}': no year with all its columns"
            continue
        if years is None or "{year}" not in str(name):
            todo = [(str(name).replace("{year}", ""), _expand_year(expr, frame.columns))]
        else:
            todo = [(str(name).replace("{year}", str(y)), str(expr).replace("{year}", str(y)))
                    for y in years]
        for col, ex in todo:
            try:
                frame[col] = pd.to_numeric(frame.eval(ex, engine="python"), errors="coerce")
            except Exception as exc:  # noqa: BLE001 - a missing input skips the entry
                skipped[col] = f"derived '{ex}': {type(exc).__name__}: {exc}"
    return frame, skipped


def resolve_building_specs(frame, entries, years="latest"):
    """Match the config's ``buildings`` entries to the frame's columns.

    Returns ``(specs, skipped)``: ``specs`` is a list of dicts ``{name, column,
    agg, weight, values, empty}`` ready for :func:`aggregate_buildings`;
    ``skipped`` lists ``(entry, reason)`` for the entries with no usable column.
    """
    specs, skipped = [], []
    cols = list(frame.columns)
    for entry in entries or []:
        entry = {"column": entry} if isinstance(entry, str) else dict(entry)
        pattern = str(entry.get("column", ""))
        agg = str(entry.get("agg", "mean"))
        if agg not in _ALL_OPS:
            skipped.append((pattern, f"unknown agg '{agg}'"))
            continue
        empty = str(entry.get("empty", _EMPTY_DEFAULT.get(agg, "null")))
        if empty not in _EMPTY:
            skipped.append((pattern, f"unknown empty '{empty}' (zero, null or interpolate)"))
            continue
        if "{year}" in pattern:
            found = _year_columns(cols, pattern)
            if not found:
                skipped.append((pattern, "no column in the frame"))
                continue
            matches = [found[y] for y in _pick_years(found, entry.get("years", years))]
        elif any(ch in pattern for ch in "*?"):
            matches = [c for c in cols if fnmatch.fnmatchcase(str(c), pattern)]
        else:
            matches = [pattern] if pattern in frame.columns else []
        if not matches:
            skipped.append((pattern, "no column in the frame"))
            continue
        weight = entry.get("weight")
        if weight and weight not in frame.columns:
            skipped.append((pattern, f"weight column '{weight}' not in the frame"))
            continue
        for col in matches:
            if _is_listlike(frame[col]):
                skipped.append((col, "list/dict-valued column"))
                continue
            if agg in _NUMERIC_OPS and pd.to_numeric(frame[col], errors="coerce").notna().sum() == 0 \
                    and frame[col].notna().any():
                skipped.append((col, f"not numeric, cannot '{agg}'"))
                continue
            if agg == "share":
                values = entry.get("values")
                if values is None:
                    skipped.append((col, "'share' needs 'values'"))
                    continue
                values = values if isinstance(values, list) else [values]
                default = f"share_{_slug(col)}_{'_'.join(_slug(v) for v in values)}"
                name = entry.get("name", default)
                specs.append({"name": name, "column": col, "agg": agg, "values": values,
                              "empty": empty})
                continue
            suffix = "wmean" if (agg == "mean" and weight) else agg
            name = entry.get("name")
            if len(matches) > 1 and "{year}" not in str(name):
                name = None                       # one output per column
            if name and "{year}" in name:
                y = _YEAR.search(str(col))
                name = name.replace("{year}", y.group(0) if y else "")
            specs.append({"name": name or f"{col}_{suffix}", "column": col, "agg": agg,
                          "weight": weight, "empty": empty})
    return specs, skipped


def _pick_years(found, years):
    """The years of ``found`` (``{year: column}``) that ``years`` selects:
    ``latest``, ``all`` or a list of years."""
    if not found:
        return []
    if years == "all":
        return sorted(found)
    if years in (None, "latest"):
        return [max(found)]
    return [y for y in sorted(found) if y in set(map(int, years))]


def _slug(v):
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(v)).strip("_").lower()


# --------------------------------------------------------------------------- #
# Cells
# --------------------------------------------------------------------------- #
def grid_cell_ids(xs, ys, cell_size_m):
    """Absolute square-grid ids ``"{floor(x/size)}_{floor(y/size)}"``."""
    ix = np.floor(np.asarray(xs) / cell_size_m).astype(np.int64)
    iy = np.floor(np.asarray(ys) / cell_size_m).astype(np.int64)
    return np.char.add(np.char.add(ix.astype(str), "_"), iy.astype(str))


def grid_cell_geometries(ids, cell_size_m):
    """Square polygons of :func:`grid_cell_ids` ids (in their metric CRS)."""
    ij = np.array([s.split("_") for s in ids], dtype=np.int64).reshape(-1, 2)
    x0, y0 = ij[:, 0] * cell_size_m, ij[:, 1] * cell_size_m
    return shapely.box(x0, y0, x0 + cell_size_m, y0 + cell_size_m)


def h3_cell_ids(xs, ys, crs, resolution):
    """H3 indexes of points given in ``crs``."""
    import h3
    import pyproj
    lon, lat = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
        np.asarray(xs), np.asarray(ys))
    return np.array([h3.latlng_to_cell(a, b, resolution) for a, b in zip(lat.tolist(), lon.tolist())],
                    dtype=object)


def h3_cell_geometries(ids, crs):
    """Hexagon polygons of H3 ids, in ``crs``."""
    import h3
    geoms = [Polygon([(x, y) for y, x in h3.cell_to_boundary(h)]) for h in ids]
    return gpd.GeoSeries(geoms, crs="EPSG:4326").to_crs(crs).values


# --------------------------------------------------------------------------- #
# Building aggregation
# --------------------------------------------------------------------------- #
def building_cell_overlaps(geoms, kind, arg, crs):
    """Every (building, cell) pair whose footprint and cell overlap.

    Parameters
    ----------
    geoms : array of shapely geometries
        Footprints, in ``crs`` (metric).
    kind, arg : "grid" and the cell size (m), or "h3" and the resolution.

    Returns
    -------
    pandas.DataFrame
        ``row`` (position in ``geoms``), ``cell`` (:func:`grid_cell_ids` /
        :func:`h3_cell_ids` id), ``area`` (m² of the footprint in the cell) and
        ``frac`` (that area over the footprint's; 1 over a building's cells). A
        footprint without area (a point, a line) goes whole to the cell of its
        centroid, with ``area`` 0.
    """
    geoms = utils.valid_geometries(geoms)
    n = len(geoms)
    full = shapely.area(geoms)
    b = shapely.bounds(geoms)
    if kind == "grid":
        size = float(arg)
        ix0 = np.floor(b[:, 0] / size).astype(np.int64)
        iy0 = np.floor(b[:, 1] / size).astype(np.int64)
        ix1 = np.maximum(np.ceil(b[:, 2] / size).astype(np.int64) - 1, ix0)
        iy1 = np.maximum(np.ceil(b[:, 3] / size).astype(np.int64) - 1, iy0)
        nx, ny = ix1 - ix0 + 1, iy1 - iy0 + 1
        cnt = nx * ny
        rows = np.repeat(np.arange(n), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = np.repeat(ix0, cnt) + off % np.repeat(nx, cnt)
        cy = np.repeat(iy0, cnt) + off // np.repeat(nx, cnt)
        cells = shapely.box(cx * size, cy * size, (cx + 1) * size, (cy + 1) * size)
        ids = np.char.add(np.char.add(cx.astype(str), "_"), cy.astype(str))
    else:
        import h3
        res = int(arg)
        centre = shapely.centroid(geoms)
        home = h3_cell_ids(shapely.get_x(centre), shapely.get_y(centre), crs, res)
        # Rings enough to reach the farthest bounding-box corner from the centre.
        edge = h3.average_hexagon_edge_length(res, unit="m")
        reach = np.hypot(np.maximum(b[:, 2] - shapely.get_x(centre), shapely.get_x(centre) - b[:, 0]),
                         np.maximum(b[:, 3] - shapely.get_y(centre), shapely.get_y(centre) - b[:, 1]))
        k = np.ceil(reach / (np.sqrt(3) * edge)).astype(int) + 1
        disks = [h3.grid_disk(h, int(kk)) for h, kk in zip(home, k)]
        cnt = np.array([len(d) for d in disks])
        rows = np.repeat(np.arange(n), cnt)
        ids = np.array([h for d in disks for h in d], dtype=object)
        uniq, inv = np.unique(ids, return_inverse=True)
        cells = np.asarray(h3_cell_geometries(uniq, crs), dtype=object)[inv]
    area = shapely.area(shapely.intersection(geoms[rows], cells))
    keep = area > 1e-6
    out = pd.DataFrame({"row": rows[keep], "cell": ids[keep], "area": area[keep]})
    # Footprints without area: whole, to the cell of their centroid.
    flat = np.flatnonzero(~(full > 0))
    if len(flat):
        c = shapely.centroid(geoms[flat])
        cid = (grid_cell_ids(shapely.get_x(c), shapely.get_y(c), float(arg)) if kind == "grid"
               else h3_cell_ids(shapely.get_x(c), shapely.get_y(c), crs, int(arg)))
        out = pd.concat([out[~out["row"].isin(flat)],
                         pd.DataFrame({"row": flat, "cell": cid, "area": 0.0})], ignore_index=True)
    tot = out.groupby("row")["area"].transform("sum")
    out["frac"] = np.where(tot > 0, out["area"] / tot.where(tot > 0, 1.0), 1.0)
    return out


def _cell_layer(tables, id_col, outer, kind, arg, crs):
    """The cells of ``tables`` (the buildings' :func:`aggregate_buildings`
    first, then the satellite's and the street's statistics, indexed by the
    cell id) side by side, as their ``join``: every cell of any of them
    (``outer``) or the first's, in the joined order. Built one column at a
    time: a region's millions of cells x hundreds of columns are not copied
    whole on each step. With ``id_col``, ``n_buildings`` (0 where none),
    the cells' geometry and ``cell_area_ha``."""
    idx = tables[0].index
    if outer:
        for t in tables[1:]:
            idx = idx.join(t.index, how="outer")
    cols = {id_col: idx.to_numpy()}
    for t in tables:
        # Where each cell is in this table (-1: not there), found once.
        at = None if t.index.equals(idx) else t.index.get_indexer(idx)
        for c in t.columns:
            v = t[c]._values
            # reindex's own take: the dtype promoted only where a cell is missing.
            cols[c] = v if at is None else pd.api.extensions.take(v, at, allow_fill=True)
    cols["n_buildings"] = np.nan_to_num(cols["n_buildings"].astype(float), nan=0.0).astype(int)
    ids = idx.to_numpy()
    geom = grid_cell_geometries(ids, arg) if kind == "grid" else h3_cell_geometries(ids, crs)
    cols["geometry"] = gpd.array.from_shapely(np.asarray(geom, dtype=object), crs=crs)
    # copy=False: GeoDataFrame would gather the columns into one block, a copy.
    layer = gpd.GeoDataFrame(pd.DataFrame(cols, copy=False), geometry="geometry", copy=False)
    layer["cell_area_ha"] = layer.geometry.area / 1e4
    return layer


def _weighted_median(key, x, w):
    d = pd.DataFrame({"k": key, "x": x, "w": w}).dropna()
    d = d[d["w"] > 0].sort_values(["k", "x"])
    cw = d.groupby("k")["w"].cumsum()
    half = d.groupby("k")["w"].transform("sum") / 2
    return d[cw >= half].groupby("k")["x"].first()


def aggregate_buildings(frame, overlaps, specs):
    """Aggregate ``frame`` rows per cell with the resolved ``specs``.

    ``overlaps`` is :func:`building_cell_overlaps`'s table, so a building whose
    footprint spans several cells counts in each **by the share of its footprint
    there**: amounts (``sum``, ``sum_per_ha``, ``count``) are split by that share,
    means and ``share`` are weighted by the footprint area in the cell (times the
    entry's ``weight`` share, e.g. its dwellings there), ``median`` / ``std`` /
    ``mode`` are area-weighted, ``min`` / ``max`` / ``nunique`` take every
    building touching the cell. An array of one cell id per row instead assigns
    each building whole, with equal weights.

    Returns a DataFrame indexed by cell id with ``n_buildings`` (buildings
    touching the cell) and one column per spec (``sum_per_ha`` holds the plain
    sum here; :func:`aggregate_and_export` divides by the cell area).
    """
    if not isinstance(overlaps, pd.DataFrame):
        keys = np.asarray(overlaps)
        overlaps = pd.DataFrame({"row": np.arange(len(keys)), "cell": keys,
                                 "area": 1.0, "frac": 1.0})
    r = overlaps["row"].to_numpy()
    keys = pd.Series(overlaps["cell"].to_numpy(), name="__cell")
    a = pd.Series(overlaps["area"].to_numpy(dtype=float))
    a = a.where(a > 0, 1e-9)                      # footprints without area: tiny weight
    f = pd.Series(overlaps["frac"].to_numpy(dtype=float))
    n = keys.groupby(keys).size()
    # One column at a time, the frame made once at the end (no copy of the
    # cells x outputs table per column inserted).
    out = {"n_buildings": n}
    for spec in specs:
        raw = frame[spec["column"]].to_numpy()[r]
        agg = spec["agg"]
        if agg in _NUMERIC_OPS:
            x = pd.to_numeric(pd.Series(raw), errors="coerce")
            ok = x.notna()
            if agg in ("sum", "sum_per_ha"):
                res = (x * f).groupby(keys).sum(min_count=1)
            elif agg == "mean":
                if spec.get("weight"):
                    w = pd.to_numeric(pd.Series(frame[spec["weight"]].to_numpy()[r]),
                                      errors="coerce") * f
                else:
                    w = a.copy()
                w = w.where(ok)
                num = (x * w).groupby(keys).sum(min_count=1)
                den = w.groupby(keys).sum(min_count=1)
                res = num / den.where(den > 0)
            elif agg == "median":
                res = _weighted_median(keys, x, a.where(ok))
            elif agg == "std":
                w = a.where(ok)
                den = w.groupby(keys).sum(min_count=1)
                m = (x * w).groupby(keys).sum(min_count=1) / den.where(den > 0)
                dev = (x - keys.map(m)) ** 2 * w
                res = np.sqrt(dev.groupby(keys).sum(min_count=1) / den.where(den > 0))
            else:                                   # min, max
                res = x.groupby(keys).agg(agg)
        elif agg == "count":
            res = (pd.Series(raw).notna().astype(float) * f).groupby(keys).sum()
        elif agg == "nunique":
            res = pd.Series(raw).groupby(keys).nunique()
        elif agg == "mode":
            d = pd.DataFrame({"k": keys, "v": raw, "w": a}).dropna(subset=["v"])
            tot = d.groupby(["k", "v"])["w"].sum().reset_index()
            res = tot.sort_values("w").groupby("k")["v"].last()
        elif agg == "share":
            v = pd.Series(raw)
            hit = v.astype(str).isin([str(val) for val in spec["values"]]).astype(float)
            w = a.where(v.notna())
            res = (hit * w).groupby(keys).sum(min_count=1) / w.groupby(keys).sum(min_count=1)
        res = pd.Series(res)
        out[spec["name"]] = (res.to_numpy() if res.index.equals(n.index)
                             else res.reindex(n.index).to_numpy())
    return pd.DataFrame(out, index=n.index, copy=False)


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def _satellite_stats(raster, kind, size_or_res, keep, crs):
    from hypercadaster_ES import remote_sensing as rs
    if kind == "grid":
        sat = rs.aggregate_to_grid(raster, cell_size_m=size_or_res)
        key = "cell_id"
    else:
        sat = rs.aggregate_to_h3(raster, resolution=size_or_res)
        key = "h3_id"
    sat = pd.DataFrame(sat.drop(columns="geometry")).set_index(key)
    stats = keep or list(sat.columns)
    # A statistic matches a column by its name (n_pixels, green_share) or as
    # the suffix of a band's statistic (lst_mean, lst_model_heatwave_p90, ...).
    cols = [c for c in sat.columns if c in stats or any(c.endswith(f"_{s}") for s in stats)]
    return sat[cols]


def _street_raster(paths, crs):
    """The rasters of ``paths`` (:func:`aggregate_and_export`'s
    ``street_rasters``) as one, in ``crs`` (averaged onto a grid of the same
    pixel size there when they are in another)."""
    from hypercadaster_ES import remote_sensing as rs
    raster = rs.mosaic_surface_indicators(paths)
    target = gpd.GeoSeries([], crs=crs).crs
    if raster["crs"] is not None and target is not None and raster["crs"] != target:
        from rasterio.warp import Resampling, calculate_default_transform, reproject
        h, w = next(iter(raster["bands"].values())).shape
        res = abs(raster["transform"].a)
        tr, w2, h2 = calculate_default_transform(raster["crs"], target, w, h,
                                                 *rasterio_bounds(raster["transform"], w, h),
                                                 resolution=res)
        bands = {}
        for k, a in raster["bands"].items():
            out = np.full((h2, w2), np.nan)
            reproject(a, out, src_transform=raster["transform"], src_crs=raster["crs"],
                      dst_transform=tr, dst_crs=target, src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.average)
            bands[k] = out
        raster = {**raster, "bands": bands, "transform": tr, "crs": target}
    raster["bands"] = {k: v.astype("float32", copy=False) for k, v in raster["bands"].items()}
    return raster


def rasterio_bounds(transform, width, height):
    """``(left, bottom, right, top)`` of a north-up raster."""
    from rasterio.transform import array_bounds
    bottom, left, top, right = array_bounds(height, width, transform)
    return left, bottom, right, top


def _add_bands(raster, paths):
    """Add the bands of the rasters at ``paths`` to ``raster`` (a
    read_surface_indicators dict), reprojected onto its grid when needed. A
    raster tagged ``gap_fill=false`` adds its bands to ``raster["no_gap_fill"]``."""
    from hypercadaster_ES import remote_sensing as rs
    from rasterio.warp import reproject, Resampling
    for p in paths:
        extra = rs.read_surface_indicators(p)
        shape = next(iter(raster["bands"].values())).shape
        if str(extra["tags"].get("gap_fill", "true")).lower() == "false":
            raster.setdefault("no_gap_fill", []).extend(extra["bands"])
        for name, a in extra["bands"].items():
            if a.shape == shape and extra["transform"] == raster["transform"] \
                    and extra["crs"] == raster["crs"]:
                raster["bands"][name] = a
                continue
            out = np.full(shape, np.nan)
            reproject(a, out, src_transform=extra["transform"], src_crs=extra["crs"],
                      dst_transform=raster["transform"], dst_crs=raster["crs"],
                      src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
            raster["bands"][name] = out
    return raster


def _interpolate_cells(x, y, values, known):
    """``values`` with every cell but the ``known`` ones replaced by a linear
    interpolation (Delaunay triangles) between the known cells' centres; beyond
    their hull, or with fewer than three of them, the nearest known value."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    v = np.asarray(values, dtype=float).copy()
    k = np.asarray(known, dtype=bool) & np.isfinite(v)
    tgt = ~k
    if not k.any() or not tgt.any():
        return v
    pts = np.column_stack([x[k], y[k]])
    out = np.full(int(tgt.sum()), np.nan)
    if k.sum() >= 3:
        try:
            out = LinearNDInterpolator(pts, v[k])(x[tgt], y[tgt])
        except Exception:  # noqa: BLE001 - collinear points: nearest below
            pass
    miss = ~np.isfinite(out)
    if miss.any():
        out[miss] = NearestNDInterpolator(pts, v[k])(x[tgt][miss], y[tgt][miss])
    v[tgt] = out
    return v


#: The geographical aggregations when neither the call nor the config sets them.
DEFAULT_AGGREGATIONS = ("buildings", "grid_100m", "h3_100m")


def h3_resolution_for(size_m):
    """The H3 resolution whose average hexagon is closest (in ratio) to a square
    of side ``size_m``: 50 m -> 11 (~46 m), 100 m -> 10 (~123 m), 500 m -> 9
    (~325 m), 1 km -> 8 (~859 m)."""
    import h3
    sides = {r: h3.average_hexagon_area(r, unit="m^2") ** 0.5 for r in range(0, 16)}
    return min(sides, key=lambda r: abs(np.log(sides[r] / float(size_m))))


def parse_aggregations(aggregations):
    """Normalise the geographical aggregations to
    ``[{"type": "buildings" | "grid" | "h3", "name", "cell_size_m" | "resolution"}]``.

    Each item is a string or a dict:

    - ``"buildings"``: the footprints themselves (the config's ``building_layer``);
    - ``"grid_100m"``, ``"grid_500m"``, ``"grid_1km"``: square cells of that side;
    - ``"h3_100m"``, ``"h3_50m"``: H3 hexagons of the resolution closest to that
      size (:func:`h3_resolution_for`); ``"h3_r10"``: an explicit resolution;
    - ``{"type": "grid", "cell_size_m": 250, "name": ...}`` /
      ``{"type": "h3", "resolution": 9}``: as the config's entries.
    """
    out = []
    for a in aggregations:
        if isinstance(a, dict):
            t = dict(a)
            t.setdefault("type", "grid")
            if t["type"] == "grid":
                t.setdefault("name", f"grid_{float(t.get('cell_size_m', 100)):g}m")
            elif t["type"] == "h3":
                if "resolution" not in t and "size_m" in t:
                    t["resolution"] = h3_resolution_for(t["size_m"])
                t.setdefault("name", f"h3_r{int(t.get('resolution', 10))}")
            else:
                t.setdefault("name", t["type"])
            out.append(t)
            continue
        a = str(a).strip().lower()
        if a == "buildings":
            out.append({"type": "buildings", "name": "buildings"})
            continue
        m = re.fullmatch(r"(grid|h3)_(\d+(?:\.\d+)?)(m|km)", a)
        if m:
            size = float(m.group(2)) * (1000.0 if m.group(3) == "km" else 1.0)
            if m.group(1) == "grid":
                out.append({"type": "grid", "name": a, "cell_size_m": size})
            else:
                out.append({"type": "h3", "name": a, "size_m": size})
            continue
        m = re.fullmatch(r"h3_r(\d+)", a)
        if m:
            out.append({"type": "h3", "name": a, "resolution": int(m.group(1))})
            continue
        raise ValueError(f"unknown aggregation {a!r}: use 'buildings', 'grid_<size>m', "
                         f"'h3_<size>m' or 'h3_r<resolution>'")
    return out


def _cell_label(kind, arg):
    return f"{float(arg):g} m" if kind == "grid" else f"H3 r{int(arg)}"


def overview_layer(layer, kind, arg, size_m, crs, columns=None):
    """The cells of ``layer`` gathered into coarser ones of about ``size_m``
    for the maps zoomed out (a region's millions of 100 m cells are under a
    pixel each and slow to draw): square blocks of ``round(size_m / side)``
    cells of a grid (``kind="grid"``, ``arg`` its side), the parent hexagons
    of the resolution closest to ``size_m`` of H3 (``arg`` its resolution).
    Each holds the mean of its cells' values (the ``columns``, numeric; NaN
    left out), so it is on the cells' scale and legend, and ``n_buildings``
    their mean too (> 0 where any has buildings). ``None`` when the cells are
    not finer than ``size_m``. ``.attrs["label"]``: ``"1000 m"`` / ``"H3 r8"``."""
    cols = [c for c in (layer.columns if columns is None else columns)
            if c in layer.columns and c != layer.geometry.name
            and pd.api.types.is_numeric_dtype(layer[c])]
    cols = ["n_buildings"] + [c for c in cols if c != "n_buildings"]
    if kind == "grid":
        k = int(round(float(size_m) / float(arg)))
        if k < 2:
            return None
        ij = layer["cell_id"].str.split("_", expand=True).astype(np.int64).to_numpy()
        pi, pj = np.floor_divide(ij[:, 0], k), np.floor_divide(ij[:, 1], k)
        parent = np.char.add(np.char.add(pi.astype(str), "_"), pj.astype(str))
        key, side = "cell_id", float(arg) * k
        label = f"{side:g} m"
    else:
        import h3
        res = h3_resolution_for(size_m)
        if res >= int(arg):
            return None
        parent = np.array([h3.cell_to_parent(h, res) for h in layer["h3_id"]], dtype=object)
        key, label = "h3_id", f"H3 r{res}"
    # The columns as they are (numeric already): no copy of the whole table.
    out = pd.DataFrame({c: layer[c] for c in cols}, copy=False).groupby(parent).mean()
    out.index.name = key
    out = out.reset_index()
    geoms = (grid_cell_geometries(out[key].to_numpy(), side) if kind == "grid"
             else h3_cell_geometries(out[key].to_numpy(), crs))
    out = gpd.GeoDataFrame(out, geometry=geoms, crs=crs)
    out.attrs["label"] = label
    return out


#: The file of the columns no map draws, when the layers are split.
OTHER_GROUP = "Other"


def group_columns(columns, maps, base=()):
    """``{group: columns}`` of a layer split by its maps' ``group``: each
    group gets the columns its maps draw (every year of a ``{year}`` map),
    :data:`OTHER_GROUP` the ones no map draws; ``base`` columns (ids) in none."""
    base = set(base)
    out = {}
    for m in maps:
        col = m.get("column")
        if not col:
            continue
        cols = (list(_year_columns(columns, col).values()) if "{year}" in col
                else [col] if col in columns else [])
        g = out.setdefault(m.get("group") or "Maps", [])
        g += [c for c in cols if c not in g and c not in base]
    out = {g: c for g, c in out.items() if c}
    used = {c for v in out.values() for c in v}
    rest = [c for c in columns if c not in used and c not in base]
    if rest:
        out[OTHER_GROUP] = rest
    return out


def _write_layer(layer, layer_name, maps, out_dir, name, base, split, whole=False):
    """Write ``layer``: in ``{name}.gpkg`` (not ``split``), whole in
    ``{name}_{layer}.gpkg`` (``whole``) or one ``{name}_{layer}_{group}.gpkg``
    per :func:`group_columns` group, holding ``base`` + the group's columns,
    without the rows where they are all empty (QGIS reads a narrow table much
    faster than one with every column). Returns ``{group: path}`` (``None``
    for the group of a whole layer)."""
    import pyogrio
    if not split:
        path = os.path.join(out_dir, f"{name}.gpkg")
        pyogrio.write_dataframe(layer, path, layer=layer_name, driver="GPKG")
        return {None: path}
    if whole:
        path = os.path.join(out_dir, f"{name}_{layer_name}.gpkg")
        pyogrio.write_dataframe(layer, path, layer=layer_name, driver="GPKG")
        return {None: path}
    geom = layer.geometry.name
    cols = [c for c in layer.columns if c != geom]
    base = [c for c in base if c in layer.columns]
    out = {}
    for g, gc in group_columns(cols, maps, base).items():
        # Column by column: a region's layer is not copied whole per group.
        keep = np.zeros(len(layer), dtype=bool)
        for c in gc:
            keep |= layer[c].notna().to_numpy()
        part = {c: layer[c]._values if keep.all() else layer[c]._values[keep] for c in base + gc}
        part[geom] = layer[geom].values if keep.all() else layer[geom].values[keep]
        path = os.path.join(out_dir, f"{name}_{layer_name}_{_slug(g)}.gpkg")
        pyogrio.write_dataframe(gpd.GeoDataFrame(pd.DataFrame(part, copy=False), geometry=geom,
                                                 copy=False), path, layer=layer_name, driver="GPKG")
        out[g] = path
    return out


def _remove_outputs(out_dir, name):
    """The GeoPackages of a previous export of ``name`` (the one file, or the
    split ones its ``{name}_files.json`` lists)."""
    index = os.path.join(out_dir, f"{name}_files.json")
    paths = [os.path.join(out_dir, f"{name}.gpkg"), os.path.join(out_dir, f"{name}_columns.csv")]
    if os.path.exists(index):
        with open(index, encoding="utf-8") as fh:
            paths += [os.path.join(out_dir, f) for v in json.load(fh).values() for f in v.values()]
        paths.append(index)
    for p in paths:
        if os.path.exists(p):
            os.remove(p)


def output_files(out_dir, name):
    """``{layer: [paths]}`` of an export: its split GeoPackages
    (``{name}_files.json``), else every layer of ``{name}.gpkg``."""
    index = os.path.join(out_dir, f"{name}_files.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as fh:
            return {lyr: list(dict.fromkeys(os.path.join(out_dir, f) for f in v.values()))
                    for lyr, v in json.load(fh).items()}
    import pyogrio
    gpkg = os.path.join(out_dir, f"{name}.gpkg")
    if not os.path.exists(gpkg):
        return {}
    return {str(lyr): [gpkg] for lyr, _ in pyogrio.list_layers(gpkg) if lyr != "aggregation_columns"}


def read_output(out_dir, name, layer, columns=None, read_geometry=True):
    """One layer of an export (``grid_100m``, ``h3_100m``, ``buildings``,
    ``weather_stations``) as one frame, its split files joined back on the
    layer's id (a row a file left out, all its columns empty, is NaN there).
    ``columns``: only these (the ids always)."""
    import pyogrio
    paths = output_files(out_dir, name).get(layer)
    if not paths:
        raise FileNotFoundError(f"no layer {layer!r} in the export {name!r} of {out_dir}")
    parts, key, crs = [], None, None
    for p in paths:
        info = pyogrio.read_info(p, layer=layer)
        fields = info["fields"].tolist()
        crs = crs or info.get("crs")
        if key is None:
            key = next((k for k in ("cell_id", "h3_id", "building_reference", "station")
                        if k in fields), None)
        want = [c for c in fields if columns is None or c in columns or c == key]
        t = pyogrio.read_dataframe(p, layer=layer, columns=want, read_geometry=read_geometry)
        if read_geometry:
            t = pd.DataFrame(t).rename(columns={t.geometry.name: "geometry"})
        parts.append(t)
    if len(parts) == 1 or key is None:
        out = parts[0]
    else:
        order = list(dict.fromkeys(c for t in parts for c in t.columns))
        out = None
        for t in parts:
            t = t.set_index(key)
            out = t if out is None else out.combine_first(t)
        out = out.reset_index()[order]
    if read_geometry:
        out = gpd.GeoDataFrame(out, geometry="geometry", crs=crs)
    return out


def output_columns(out_dir, name):
    """The provenance table of an export (``output``, ``source_column``,
    ``aggregation``, ``status``)."""
    csv = os.path.join(out_dir, f"{name}_columns.csv")
    if os.path.exists(csv):
        return pd.read_csv(csv, keep_default_na=False)
    import pyogrio
    return pyogrio.read_dataframe(os.path.join(out_dir, f"{name}.gpkg"), layer="aggregation_columns")


def aggregate_and_export(gdf, out_dir, name, config=None, rasters=None,
                         satellite_label=None, qgis_python=None, verbose=True,
                         extra_rasters=None, area=None, aggregations=None, stations=None,
                         satellite_cells=None, project_raster=None, temporal=None,
                         street_rasters=None, raster_groups=None):
    """Aggregate ``gdf`` (and the satellite rasters) per the config onto the
    configured grids, write the GeoPackages and, when PyQGIS is available,
    ``{out_dir}/{name}.qgz``. The GeoPackages (config ``geopackage: split``,
    default): one per layer and group of maps, ``{name}_{layer}_{group}.gpkg``
    (``grid_100m``, ``h3_100m``, ``buildings``; the ids and the group's columns
    for every year; the columns no map draws in ``..._other.gpkg``),
    ``{name}_weather_stations.gpkg``, the column provenance
    ``{name}_columns.csv`` and the index ``{name}_files.json``
    (:func:`read_output` joins a layer back); with ``split: false``, all in
    ``{name}.gpkg``.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Merged building frame (``hc.merge``), in a metric CRS (a geographic CRS
        is handled in EPSG:25831). Each building counts in every cell its
        footprint overlaps, by the share of the footprint there
        (:func:`aggregate_buildings`; config ``buildings: assign``).
    out_dir : str
        Output folder (created). The GeoPackage, the gap-filled satellite raster
        and the project sit together, with relative paths, so the folder can be
        moved.
    name : str
        Base name of the outputs.
    config : str | dict, optional
        Aggregation config path or dict (default: the packaged one).
    rasters : str | sequence[str], optional
        Surface-indicators rasters (:mod:`hypercadaster_ES.remote_sensing`) to
        aggregate; ``None`` or missing files leave the satellite columns out.
    extra_rasters : str | sequence[str], optional
        More rasters whose bands are aggregated with them, e.g. the LST model
        products (``*_lstmodel.tif``, :mod:`hypercadaster_ES.lst_model`);
        reprojected onto the surface-indicators grid when needed.
    area : shapely geometry | geopandas.GeoSeries | geopandas.GeoDataFrame, optional
        The municipalities' extent (e.g. :func:`hypercadaster_ES.utils.municipality_area`;
        a geometry is taken in the frame's CRS). Cells without buildings inside it
        get 0 for the ``empty: zero`` entries (no dwellings there); cells outside
        it, whose buildings are not in the frame, get NULL. The satellite pixels
        outside it are dropped (config ``satellite: clip_to_area``), so the
        cells and rasters follow its outline. ``None``: every cell is treated as
        inside and the whole raster is kept.
    satellite_label : str, optional
        Text for the satellite group of the project (e.g. "summer 2025").
    aggregations : sequence, optional
        The geographical aggregations, e.g. ``["buildings", "grid_100m",
        "grid_500m", "h3_50m"]`` (:func:`parse_aggregations`); default the
        config's ``aggregations``, else :data:`DEFAULT_AGGREGATIONS`
        (buildings, a 100 m grid and ~100 m H3 hexagons).
    stations : geopandas.GeoDataFrame, optional
        The weather stations the climate was aligned to
        (:func:`hypercadaster_ES.validation.station_layer`); default the ones
        ``merge`` kept in ``gdf.attrs["weather_stations"]``. Written as the
        config's ``weather_stations`` point layer (:func:`weather_station_layer`).
    satellite_cells : dict, optional
        ``{layer name: DataFrame}`` of satellite cell statistics indexed by the
        cell id, used instead of computing them from ``rasters`` (e.g. combined
        from several exports, :func:`export_tiles`).
    project_raster : str, optional
        Raster shown in the QGIS project when none is computed here (e.g. a
        VRT of several exports' rasters).
    street_rasters : str | sequence[str], optional
        Rasters of the street space, e.g. the pedestrian heat stress's 10 m
        means (:func:`hypercadaster_ES.outdoor_comfort.cell_raster`): each band
        summarised per cell (config ``outdoor_comfort: statistics``, default
        ``oc_{band}_mean`` and ``_p90``) over the pixels it has, without gap
        filling or clipping; cells without street pixels get NULL.
    raster_groups : list of dict, optional
        More groups of raster maps in the QGIS project, after the satellite's:
        ``{"name", "layers": [{"title", "path", "band", "ramp", "legend",
        "decimals", "style"}], "exclusive"}`` (``legend``: the key whose classes
        the map shares, e.g. a cell output; else its own; ``style``:
        ``elevation``, ``relief`` or ``lidar_class`` instead of a ramp in
        classes; ``exclusive``: one layer at a time, the default). E.g.
        :func:`outdoor_comfort_package`'s.
    temporal : dict, optional
        ``{"start": year, "end": year}``: the years QGIS's temporal controller
        steps through; default the ones the merge covered,
        ``gdf.attrs["temporal_range"]`` (:func:`temporal_window` of its
        ``weather_years`` and ``social_ES_years``), else the maps' years
        (:func:`temporal_range`).
    qgis_python : str, optional
        Python interpreter with PyQGIS (default: ``$HC_QGIS_PYTHON`` or
        ``python3``).
    verbose : bool, default True
        Log the skipped config entries.

    Returns
    -------
    dict
        ``{"gpkg": path (one file) or None (split), "files": {layer: {group:
        path}}, "qgis": path or None, "layers": {layer: GeoDataFrame},
        "skipped": [(entry, reason)], "raster": path or None}``.
    """
    from hypercadaster_ES import remote_sensing as rs
    cfg = load_config(config)
    os.makedirs(out_dir, exist_ok=True)
    gpkg = os.path.join(out_dir, f"{name}.gpkg")
    utils.log_step(f"Aggregating {len(gdf)} buildings onto the configured grids")

    # Buildings: points and the frame restricted to the configured columns.
    crs = gdf.crs if (gdf.crs is not None and gdf.crs.is_projected) else "EPSG:25831"
    area_geom = None
    if area is not None:
        if isinstance(area, (gpd.GeoSeries, gpd.GeoDataFrame)):
            area_geom = shapely.union_all(utils.valid_geometries(
                area.to_crs(crs).geometry if area.crs else area.geometry))
        else:
            area_geom = area
        shapely.prepare(area_geom)
    geoms = gdf.geometry.to_crs(crs) if gdf.crs != crs else gdf.geometry
    ok = geoms.notna().to_numpy() & ~geoms.is_empty.to_numpy()
    # One copy (a region's frame is GBs): the rows with a footprint, no geometry.
    frame = pd.DataFrame(gdf.loc[ok, [c for c in gdf.columns
                                      if not isinstance(gdf[c].dtype, gpd.array.GeometryDtype)]])
    frame.index = pd.RangeIndex(len(frame))
    pts = shapely.centroid(geoms.values[ok])
    xs, ys = shapely.get_x(pts), shapely.get_y(pts)
    # Available to the config like any merged column.
    frame["footprint_area_m2"] = shapely.area(geoms.values[ok])

    bcfg = cfg.get("buildings") or {}
    frame, skipped_derived = add_derived_columns(frame, bcfg.get("derived"))
    specs, skipped = resolve_building_specs(frame, bcfg.get("columns"),
                                            years=bcfg.get("years", "latest"))
    skipped = [(k, v) for k, v in skipped_derived.items()] + skipped
    if verbose:
        for entry, reason in skipped:
            utils.log_detail(f"aggregation: skipped {entry} ({reason})")

    # Satellite raster: mosaic, gap-fill, keep a copy next to the project.
    scfg = cfg.get("satellite") or {}
    raster, raster_out = None, None
    paths = [rasters] if isinstance(rasters, (str, os.PathLike)) else list(rasters or [])
    paths = [p for p in paths if p and os.path.exists(p)]
    if scfg.get("enabled", True) and paths:
        raster = rs.mosaic_surface_indicators(paths)
        extra = ([extra_rasters] if isinstance(extra_rasters, (str, os.PathLike))
                 else list(extra_rasters or []))
        raster = _add_bands(raster, [p for p in extra if p and os.path.exists(p)])
        # float32 as on disk: a metropolitan raster with the model and fusion
        # bands is ~16 bands x 26 M pixels (the statistics upcast per band).
        raster["bands"] = {k: v.astype("float32", copy=False) for k, v in raster["bands"].items()}
        gap = scfg.get("gap_fill") or {}
        if gap.get("enabled", True):
            raster = rs.fill_gaps(raster, gap.get("max_distance_m", 300),
                                  gap.get("smoothing_iterations", 0))
        # Only the pixels inside the municipalities: the cell statistics, the
        # cells kept and the project's rasters follow their outline.
        if area_geom is not None and scfg.get("clip_to_area", True):
            raster = _clip_raster(raster, area_geom, crs)
        raster_out = os.path.join(out_dir, f"{name}_satellite.tif")
        _write_raster(raster, raster_out)
    elif scfg.get("enabled", True) and not satellite_cells:
        skipped.append(("satellite", "no surface-indicators raster"))
    if raster_out is None and project_raster and os.path.exists(project_raster):
        raster_out = project_raster

    # The street space (pedestrian heat stress): its pixels as they are.
    pcfg = cfg.get("outdoor_comfort") or {}
    spaths = ([street_rasters] if isinstance(street_rasters, (str, os.PathLike))
              else list(street_rasters or []))
    spaths = [p for p in spaths if p and os.path.exists(p)]
    street = _street_raster(spaths, crs) if pcfg.get("enabled", True) and spaths else None

    layers, cell_kinds = {}, {}
    cells_mode = cfg.get("cells", "all")
    if aggregations is None:
        aggregations = cfg.get("aggregations") or cfg.get("tessellations") or DEFAULT_AGGREGATIONS
    wanted = parse_aggregations(aggregations)
    with_buildings = any(t["type"] == "buildings" for t in wanted)
    for tcfg in wanted:
        if not tcfg.get("enabled", True) or tcfg["type"] == "buildings":
            continue
        kind = tcfg.get("type", "grid")
        if kind == "grid":
            size = float(tcfg.get("cell_size_m", 100))
            layer_name = tcfg.get("name", f"grid_{size:g}m")
            id_col, arg = "cell_id", size
        elif kind == "h3":
            try:
                import h3  # noqa: F401 - the aggregation extra
            except ImportError:
                skipped.append((f"tessellation {tcfg.get('name', 'h3')}",
                                "h3 not installed: pip install 'hypercadaster_ES[aggregation]'"))
                if verbose:
                    utils.log_detail("aggregation: H3 layer skipped (h3 not installed: "
                                     "pip install 'hypercadaster_ES[aggregation]')")
                continue
            res = int(tcfg["resolution"]) if "resolution" in tcfg else h3_resolution_for(tcfg["size_m"])
            layer_name = tcfg.get("name", f"h3_r{res}")
            id_col, arg = "h3_id", res
            if "size_m" in tcfg and verbose:
                import h3
                utils.log_detail(f"{layer_name}: H3 resolution {res} (hexagons of "
                                 f"~{h3.average_hexagon_area(res, unit='m^2'):,.0f} m², "
                                 f"a ~{h3.average_hexagon_area(res, unit='m^2') ** 0.5:.0f} m square)")
        else:
            skipped.append((f"tessellation {kind}", "unknown type"))
            continue

        # Each building in the cells its footprint overlaps, by the share of its
        # footprint in each (``assign: centroid``: whole, in its centroid's cell).
        if bcfg.get("assign", "footprint") == "centroid":
            keys = grid_cell_ids(xs, ys, arg) if kind == "grid" else h3_cell_ids(xs, ys, crs, arg)
            overlaps = pd.DataFrame({"row": np.arange(len(keys)), "cell": keys,
                                     "area": frame["footprint_area_m2"].to_numpy(), "frac": 1.0})
        else:
            overlaps = building_cell_overlaps(geoms.values[ok], kind, arg, crs)
        tables = [aggregate_buildings(frame, overlaps, specs)]
        del overlaps
        sat = None
        if raster is not None:
            sat = _satellite_stats(raster, kind, arg, scfg.get("statistics"), crs)
        elif satellite_cells and satellite_cells.get(layer_name) is not None:
            sat = satellite_cells[layer_name]
        if sat is not None:
            tables.append(sat)
        if street is not None:
            ped = _satellite_stats(street, kind, arg, pcfg.get("statistics") or ["mean", "p90"], crs)
            tables.append(ped.drop(columns=[c for c in ped.columns
                                            if any(c in t.columns for t in tables)]))
        layer = _cell_layer(tables, id_col, cells_mode == "all", kind, arg, crs)
        del tables, sat
        # Cells without buildings, per entry: 0 inside the area (amounts), NULL
        # (means of nothing), or interpolated (fields such as the climate).
        centre = shapely.centroid(layer.geometry.values)
        cx, cy = shapely.get_x(centre), shapely.get_y(centre)
        empty = (layer["n_buildings"] == 0).to_numpy()
        inside = (shapely.contains_xy(area_geom, cx, cy) if area_geom is not None
                  else np.ones(len(layer), dtype=bool))
        for spec in specs:
            col = spec["name"]
            if spec["empty"] == "zero":
                layer.loc[empty & inside, col] = 0.0
                layer.loc[empty & ~inside, col] = np.nan
            elif spec["empty"] == "interpolate":
                layer[col] = _interpolate_cells(cx, cy, layer[col], ~empty)
        for spec in specs:
            if spec["agg"] == "sum_per_ha":
                layer[spec["name"]] = layer[spec["name"]] / layer["cell_area_ha"]
        layers[layer_name] = layer
        cell_kinds[layer_name] = (kind, arg)
        utils.log_detail(f"{layer_name}: {len(layer)} cells, "
                         f"{int(layer['n_buildings'].gt(0).sum())} with buildings"
                         + (f", {int(inside.sum())} inside the area" if area_geom is not None else ""))

    # An output with no value in any layer (e.g. its input column is all NaN
    # because an optional source failed) is not stored either.
    for spec in list(specs):
        # Judged on the cells with buildings: the others hold the 0 fill.
        if all(spec["name"] not in lyr.columns
               or lyr.loc[lyr["n_buildings"] > 0, spec["name"]].isna().all()
               for lyr in layers.values()):
            for lyr in layers.values():
                lyr.drop(columns=[spec["name"]], errors="ignore", inplace=True)
            specs.remove(spec)
            skipped.append((spec["column"], f"no values ({spec['name']})"))
            if verbose:
                utils.log_detail(f"aggregation: skipped {spec['name']} (no values)")

    # Coarser cells for the maps zoomed out (the mean of the cells they hold).
    qcfg = cfg.get("qgis") or {}
    ocfg = qcfg.get("overview") or {}
    overviews = {}
    if ocfg.get("size_m") and qcfg.get("enabled", True):
        for layer_name, layer in layers.items():
            mapped = [c for g, cols in group_columns(layer.columns, qcfg.get("maps") or []).items()
                      if g != OTHER_GROUP for c in cols]
            ov = overview_layer(layer, *cell_kinds[layer_name], float(ocfg["size_m"]), crs,
                                columns=mapped)
            if ov is not None:
                overviews[layer_name] = ov
                utils.log_detail(f"{layer_name}: {len(ov)} overview cells of "
                                 f"{ov.attrs['label']} for the maps zoomed out")

    # GeoPackages: one layer per tessellation (split by the maps' groups, or
    # all in one file) + the column provenance table.
    split = bool((cfg.get("geopackage") or {}).get("split", True))
    _remove_outputs(out_dir, name)
    files = {}
    for layer_name, layer in layers.items():
        key = "cell_id" if "cell_id" in layer.columns else "h3_id"
        files[layer_name] = _write_layer(layer, layer_name, qcfg.get("maps") or [], out_dir, name,
                                         [key, "n_buildings", "cell_area_ha"], split)
        if layer_name in overviews:
            files[f"{layer_name}_overview"] = _write_layer(
                overviews[layer_name], f"{layer_name}_overview", qcfg.get("maps") or [], out_dir,
                name, [key, "n_buildings"], split)
    provenance = pd.DataFrame(
        [{"output": s["name"], "source_column": s["column"], "aggregation": s["agg"]
          + (f" weighted by {s['weight']}" if s.get("weight") else "")
          + (f" in {s['values']}" if s["agg"] == "share" else "")
          + {"zero": "; cells without buildings: 0 (NULL outside the area)",
             "null": "; cells without buildings: NULL",
             "interpolate": "; cells without buildings: linear interpolation"}[s["empty"]],
          "status": "aggregated"}
         for s in specs]
        + [{"output": "", "source_column": str(k), "aggregation": "", "status": f"skipped: {r}"}
           for k, r in skipped])
    if split:
        provenance.to_csv(os.path.join(out_dir, f"{name}_columns.csv"), index=False)
    else:
        import pyogrio
        pyogrio.write_dataframe(provenance, gpkg, layer="aggregation_columns", driver="GPKG")

    # The footprints themselves, with their own indicators.
    lcfg = cfg.get("building_layer") or {}
    building_layer = None
    if with_buildings and lcfg.get("enabled", True) and lcfg.get("columns"):
        bname = lcfg.get("name", "buildings")
        cols = _building_layer_columns(frame, lcfg["columns"],
                                       lcfg.get("years", bcfg.get("years", "latest")))
        blayer = gpd.GeoDataFrame(frame[cols].copy(), geometry=geoms.values[ok], crs=crs, copy=False)
        for c in cols:  # GeoPackage fields must be scalars
            if _is_listlike(blayer[c]):
                blayer[c] = blayer[c].map(lambda v: None if v is None else str(v))
        if area_geom is not None:
            pts = shapely.centroid(blayer.geometry.values)
            blayer = blayer[shapely.contains_xy(area_geom, shapely.get_x(pts), shapely.get_y(pts))]
        files[bname] = _write_layer(blayer, bname, lcfg.get("maps") or [], out_dir, name,
                                    ["building_reference"], split)
        building_layer = (bname, blayer, lcfg.get("maps") or [])
        utils.log_detail(f"{bname}: {len(blayer)} footprints, {len(cols)} columns")

    # The weather stations the climate was aligned to, with the same climate
    # outputs as the cells and what they measured.
    wcfg = cfg.get("weather_stations") or {}
    station_layer = None
    if stations is None:
        from hypercadaster_ES import validation
        stations = validation.station_layer_from_attrs(gdf.attrs.get("weather_stations"))
    if wcfg.get("enabled", True) and stations is not None and len(stations):
        sname = wcfg.get("name", "weather_stations")
        slayer = weather_station_layer(stations.to_crs(crs), specs)
        files[sname] = _write_layer(slayer, sname, [], out_dir, name, [], split, whole=True)
        station_layer = (sname, slayer, wcfg.get("maps") or [])
        utils.log_detail(f"{sname}: {len(slayer)} stations, {slayer.shape[1] - 1} columns")

    with open(os.path.join(out_dir, f"{name}_files.json"), "w", encoding="utf-8") as fh:
        json.dump({lyr: {g: os.path.basename(f) for g, f in v.items()} for lyr, v in files.items()},
                  fh, indent=1)
    qgz = None
    if qcfg.get("enabled", True) and (layers or building_layer is not None):
        qgz = write_qgis_project(out_dir, name, layers, raster_out, crs, qcfg,
                                 satellite_label=satellite_label, qgis_python=qgis_python,
                                 building_columns={s["name"]: s["empty"] for s in specs},
                                 building_layer=building_layer, station_layer=station_layer,
                                 building_aliases=building_aliases(bcfg.get("columns")),
                                 files=files, building_max_scale=lcfg.get("max_scale"),
                                 overviews={k: (v, ocfg.get("scale", 150000))
                                            for k, v in overviews.items()},
                                 cell_labels={k: _cell_label(*v) for k, v in cell_kinds.items()},
                                 temporal=temporal or gdf.attrs.get("temporal_range"),
                                 raster_groups=raster_groups)
    return {"gpkg": None if split else gpkg, "files": files, "qgis": qgz, "layers": layers,
            "overviews": overviews, "skipped": skipped, "raster": raster_out}


def weather_station_layer(stations, specs):
    """The ``weather_stations`` layer from
    :func:`hypercadaster_ES.validation.station_layer`: ``station``,
    ``source``, ``name``, ``altitude_m``; the climate outputs of ``specs``
    (the resolved ``buildings`` entries) under their cell names; per year of
    those outputs (else the latest), ``model_*`` / ``obs_*`` / ``err_*``
    (model − observed) of the indicators a station reports, ``obs_n_days_*``
    and ``station_offset_max_*`` / ``station_offset_min_*``."""
    from hypercadaster_ES import validation, weather
    st = stations
    out = st[[c for c in ("station", "source", "name", "altitude_m") if c in st.columns]].copy()
    years = set()
    for spec in specs:
        col = spec["column"]
        if str(col).startswith(weather.WEATHER_PREFIX) and col in st.columns:
            out[spec["name"]] = st[col].to_numpy()
            m = re.search(r"_(\d{4})$", str(col))
            if m:
                years.add(int(m.group(1)))
    if not years:
        found = [int(m.group(1)) for c in st.columns
                 if (m := re.match(r"station_offset_max_(\d{4})$", str(c)))]
        years = {max(found)} if found else set()
    for y in sorted(years):
        for k, stem in validation.STATION_STEMS.items():
            mc, oc = f"{weather.WEATHER_PREFIX}{stem}_{y}", f"obs_{k}_{y}"
            if mc not in st.columns:
                continue
            out[f"model_{k}_{y}"] = pd.to_numeric(st[mc], errors="coerce").to_numpy()
            if oc in st.columns:
                out[oc] = pd.to_numeric(st[oc], errors="coerce").to_numpy()
                out[f"err_{k}_{y}"] = out[f"model_{k}_{y}"] - out[oc]
        for c in (f"obs_n_days_{y}", f"station_offset_max_{y}", f"station_offset_min_{y}"):
            if c in st.columns:
                out[c] = pd.to_numeric(st[c], errors="coerce").to_numpy()
    return gpd.GeoDataFrame(out, geometry=st.geometry.values, crs=st.crs)


def _building_layer_columns(frame, patterns, years="latest"):
    """The frame's columns matching ``patterns`` (plain names, ``{year}`` = the
    years ``years`` selects: ``latest``, ``all`` or a list, ``*`` / ``?``
    wildcards), in order, without duplicates."""
    out = []
    for pat in patterns:
        pat = str(pat)
        if "{year}" in pat:
            found = _year_columns(frame.columns, pat)
            matches = [found[y] for y in _pick_years(found, years)]
        elif any(ch in pat for ch in "*?"):
            matches = [c for c in frame.columns if fnmatch.fnmatchcase(str(c), pat)]
        else:
            matches = [pat] if pat in frame.columns else []
        out += [c for c in matches if c not in out]
    return out


def _clip_raster(raster, area, crs):
    """``raster`` (read_surface_indicators dict) with NaN outside ``area`` (a
    geometry in ``crs``, reprojected to the raster's CRS when they differ)."""
    from rasterio import features
    if str(raster["crs"]) != str(gpd.GeoSeries([], crs=crs).crs):
        area = gpd.GeoSeries([area], crs=crs).to_crs(raster["crs"]).iloc[0]
    shape = next(iter(raster["bands"].values())).shape
    inside = features.rasterize([(area, 1)], out_shape=shape, transform=raster["transform"],
                                fill=0, dtype="uint8").astype(bool)
    out = dict(raster)
    out["bands"] = {k: np.where(inside, v, np.nan) for k, v in raster["bands"].items()}
    if "interpolated" in raster:
        out["interpolated"] = {k: v & inside for k, v in raster["interpolated"].items()}
    return out


def _write_raster(raster, path):
    import rasterio
    bands = raster["bands"]
    arr = np.stack([b.astype("float32") for b in bands.values()])
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=len(bands), dtype="float32", crs=raster["crs"],
                       transform=raster["transform"], nodata=np.nan, compress="deflate",
                       tiled=True) as dst:
        dst.write(arr)
        for i, n in enumerate(bands, start=1):
            dst.set_band_description(i, n)


# --------------------------------------------------------------------------- #
# QGIS project
# --------------------------------------------------------------------------- #
def _jenks_breaks(values, k, max_sample=1500):
    """Fisher-Jenks natural breaks (exact dynamic programme on the sorted values,
    on an evenly spaced sample of at most ``max_sample`` of them, as QGIS does)."""
    v = np.sort(np.asarray(values, dtype=float))
    if len(v) > max_sample:
        v = v[np.linspace(0, len(v) - 1, max_sample).round().astype(int)]
    n = len(v)
    k = min(k, n)
    c1, c2 = np.concatenate([[0], np.cumsum(v)]), np.concatenate([[0], np.cumsum(v * v)])

    def ssd(i, j):  # sum of squared deviations of v[i:j] (vectorised over i)
        m = j - i
        s = c1[j] - c1[i]
        return (c2[j] - c2[i]) - s * s / m

    cost = ssd(np.zeros(n, dtype=int), np.arange(1, n + 1))  # one class over v[:j]
    back = []
    for _ in range(1, k):
        new = np.full(n, np.inf)
        arg = np.zeros(n, dtype=int)
        for j in range(1, n + 1):
            i = np.arange(1, j)  # last class v[i:j], previous ones v[:i]
            if len(i) == 0:
                continue
            tot = cost[i - 1] + ssd(i, j)
            b = int(np.argmin(tot))
            new[j - 1], arg[j - 1] = tot[b], i[b]
        back.append(arg)
        cost = new
    edges, j = [v[-1]], n
    for arg in reversed(back):
        i = arg[j - 1]
        edges.append(v[i - 1])
        j = i
    return [v[0]] + sorted(edges)[:-1] + [v[-1]]


def _pretty_breaks(lo, hi, k):
    """Round-number breaks covering [lo, hi] (R's ``pretty``)."""
    raw = (hi - lo) / max(k, 1)
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    start = np.floor(lo / step) * step
    return list(np.arange(start, hi + step * 0.999, step))


def class_breaks(values, method="quantile", classes=7):
    """Class edges (``classes + 1`` at most, unique, ascending) of ``values``
    for a graduated map: ``quantile``, ``equal`` interval, ``jenks`` natural
    breaks or ``pretty`` round numbers. NaNs are ignored; computed here rather
    than by QGIS, whose classification counts NULLs as 0."""
    v = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce").dropna(), dtype=float)
    if len(v) == 0:
        return []
    lo, hi = float(v.min()), float(v.max())
    if lo == hi:
        return [lo, hi]
    if method == "equal":
        edges = list(np.linspace(lo, hi, classes + 1))
    elif method == "jenks":
        # An outlier class of a single value has equal edges and vanishes:
        # ask for one class more until the legend has ``classes`` again.
        edges, k = _jenks_breaks(v, classes), classes
        while len(set(edges)) < classes + 1 and k < classes + 3 and len(np.unique(v)) > classes + 1:
            k += 1
            more = _jenks_breaks(v, k)
            if len(set(more)) > classes + 1:
                break
            edges = more
    elif method == "pretty":
        edges = _pretty_breaks(lo, hi, classes)
    else:
        edges = list(np.quantile(v, np.linspace(0, 1, classes + 1)))
        # Mostly-equal values (a share that is 0 in most cells) collapse the
        # quantiles into one or two classes: use equal intervals then.
        if len(set(edges)) < min(classes, 3) + 1:
            edges = list(np.linspace(lo, hi, classes + 1))
    edges = sorted(set(float(e) for e in edges))
    edges[0], edges[-1] = min(edges[0], lo), max(edges[-1], hi)
    return edges

def find_qgis_python(qgis_python=None):
    """A Python interpreter that imports ``qgis.core``: ``qgis_python``,
    ``$HC_QGIS_PYTHON``, or ``python3`` (QGIS's on Linux); ``None`` when none
    does."""
    for cand in (qgis_python, os.environ.get("HC_QGIS_PYTHON"), shutil.which("python3"),
                 "/usr/bin/python3"):
        if not cand or not os.path.exists(cand):
            continue
        try:
            r = subprocess.run([cand, "-c", "import qgis.core"], capture_output=True,
                               timeout=60, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0:
            return cand
    return None


def _resolve_map(layer, m, building_columns, temporal=True):
    """One configured map ``m`` on ``layer``: its title, columns, years (of
    a temporal map), QGIS expression, the values its classes come from and the
    column's ``empty`` rule (``kind``); ``None`` when the layer lacks it."""
    col, title = m.get("column"), m.get("title", m.get("column"))
    years = None
    if col and "{year}" in col:
        found = {y: c for y, c in _year_columns(layer.columns, col).items()
                 if pd.to_numeric(layer[c], errors="coerce").notna().any()}
        if not found:
            return None
        if temporal and len(found) > 1:
            # One map for all the years, drawn for the year of the
            # temporal controller (the latest one while it is off).
            years = sorted(found)
            cols = [found[y] for y in years]
            title = str(title).replace("{year}", f"[{years[0]}–{years[-1]}]")
        else:
            year = max(found)
            cols, title = [found[year]], str(title).replace("{year}", str(year))
    elif col in layer.columns:
        cols = [col]
    else:
        return None
    col = cols[-1]
    if years:
        # The latest year up to the controller's: a variable published
        # every other year keeps its last value in between.
        value = ("CASE WHEN @map_start_time IS NULL THEN " + f'"{col}"'
                 + "".join(f' WHEN year(@map_start_time) >= {y} THEN "{c}"'
                           for y, c in zip(years[::-1], cols[::-1])) + " END")
    else:
        value = f'"{col}"'
    # A building variable describes only the cells with buildings (it
    # is NULL or a 0 fill elsewhere): its map draws those cells alone,
    # through an expression NULL in the others, and its classes come
    # from their values. The breaks are computed here: QGIS's own
    # classification counts NULL as 0, and filtering the layers instead
    # (setSubsetString) breaks the second table of a GeoPackage.
    kind = (building_columns.get(col) if isinstance(building_columns, dict)
            else "null" if col in building_columns else None)
    if kind == "null":
        expression = f'CASE WHEN "n_buildings" > 0 THEN {value} END'
        values = layer.loc[layer["n_buildings"] > 0, cols]
    else:
        expression, values = value, layer[cols]
    # The classes of a map of several years: over all of them, so that
    # one colour means the same value in every year.
    values = pd.to_numeric(pd.Series(values.to_numpy().ravel()), errors="coerce").dropna()
    return {"title": title, "cols": cols, "years": years, "expression": expression,
            "values": values, "kind": kind}


def _legend(values, m, defaults=None, kinds=()):
    """The classes of a map over ``values``: ``{"breaks", "classes",
    "method", "zero_class"}`` (``None`` for a one-colour map). Amounts that
    are 0 in most places (no dwellings in the fields, a ``zero`` rule in
    ``kinds``), or any variable 0 in at least half of them: a class of its own
    for 0, the others over the positive values; ``symmetric``: equal classes
    centred on 0."""
    defaults = defaults or {}
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if values.round(6).nunique() < 2:
        return None
    classes = int(m.get("classes", defaults.get("classes", 9)))
    method = m.get("method", defaults.get("method", "jenks"))
    zero_class = False
    zeros = (values == 0)
    if ("zero" in kinds or zeros.mean() >= 0.5) and zeros.any() and (values > 0).sum() > 1:
        zero_class, values, classes = True, values[values > 0], max(classes - 1, 2)
    if m.get("symmetric"):
        lim = float(np.nanmax(np.abs(values)))
        breaks = [float(b) for b in np.linspace(-lim, lim, classes + 1)] if lim > 0 else []
    else:
        breaks = class_breaks(values, method, classes)
    if len(breaks) < 2:
        return None
    return {"breaks": breaks, "classes": classes, "method": method, "zero_class": zero_class}


def legend_key(m, aliases=None):
    """The indicator a map shows, shared by the maps of it on every layer
    (cells, buildings, stations, rasters), so they share their classes: its
    ``legend`` key, else its column, a building column being named as the
    cell output averaged from it (``aliases``) and a station's observed
    ``obs_X`` as the model's ``X``."""
    if m.get("legend"):
        return str(m["legend"])
    col = str(m.get("column", ""))
    col = col[4:] if col.startswith("obs_") else col
    return (aliases or {}).get(col, col)


#: Values of one layer a shared legend is computed from (a random sample
#: beyond it, so the buildings do not outweigh the cells).
LEGEND_SAMPLE = 200_000


def shared_legends(sources, defaults=None):
    """Classes shared by the maps of one indicator across layers.

    ``sources``: ``(layer, maps, building_columns, aliases)`` per layer, or
    ``(None, {key: values}, None, None)`` for precomputed values (the raster
    pixels). Returns ``{key: legend}`` (:func:`_legend`) for the keys found
    on more than one layer, over all their values (each layer sampled to
    :data:`LEGEND_SAMPLE`), with the settings of the first map of the key."""
    defaults = defaults or {}
    pooled, first, kinds, symmetric, n_layers = {}, {}, {}, {}, {}
    rng = np.random.default_rng(0)
    def items(layer, maps, building_columns, aliases):
        # One map at a time: a region's maps hold millions of values each.
        if layer is None:
            for k, v in maps.items():
                yield k, {"column": k}, pd.Series(v), None
            return
        for m in maps:
            r = _resolve_map(layer, m, building_columns or {}, defaults.get("temporal", True))
            if r is not None:
                yield legend_key(m, aliases), m, r["values"], r["kind"]

    for source in sources:
        for key, m, v, kind in items(*source):
            v = pd.to_numeric(v, errors="coerce").dropna().to_numpy(float)
            if len(v) > LEGEND_SAMPLE:
                v = rng.choice(v, LEGEND_SAMPLE, replace=False)
            pooled.setdefault(key, []).append(v)
            first.setdefault(key, m)
            kinds.setdefault(key, set()).add(kind)
            symmetric[key] = symmetric.get(key, False) or bool(m.get("symmetric"))
            n_layers[key] = n_layers.get(key, 0) + 1
    out = {}
    for key, parts in pooled.items():
        if n_layers[key] < 2:
            continue
        m = dict(first[key], symmetric=symmetric[key])
        leg = _legend(np.concatenate(parts), m, defaults, kinds[key])
        if leg is not None:
            out[key] = leg
    return out


def _map_specs(layer, layer_name, maps, gpkg, building_columns, defaults=None, legends=None,
               aliases=None):
    """The configured ``maps`` of one GeoPackage ``layer`` as builder specs
    (``gpkg``: its file, or ``{group: file}`` of a split layer;
    ``defaults``: the project-wide ``classes`` / ``method``; ``legends``:
    classes shared with other layers, :func:`shared_legends`, by
    :func:`legend_key`)."""
    defaults = defaults or {}
    temporal = defaults.get("temporal", True)
    specs = []
    for m in maps:
        r = _resolve_map(layer, m, building_columns, temporal)
        if r is None or r["values"].round(6).nunique() < 2:
            continue      # a constant (or empty) variable makes a one-colour map
        leg = (legends or {}).get(legend_key(m, aliases)) or _legend(
            r["values"], m, defaults, (r["kind"],))
        if leg is None:
            continue
        source = (gpkg.get(m.get("group") or "Maps", gpkg.get(None)) if isinstance(gpkg, dict)
                  else gpkg)
        if source is None:
            continue
        specs.append({"name": r["title"], "type": "vector", "source": source,
                      "layer": layer_name, "style": "graduated",
                      "visible": False, "group": m.get("group"),
                      "years": r["years"],
                      "params": {"expression": r["expression"], "breaks": leg["breaks"],
                                 "ramp": m.get("ramp", "viridis"),
                                 "classes": leg["classes"],
                                 "method": leg["method"],
                                 "zero_class": leg["zero_class"],
                                 "unit": m.get("unit", ""), "percent": m.get("percent", False),
                                 "decimals": m.get("decimals", 0),
                                 "grouping": m.get("grouping", True),
                                 "alpha": m.get("alpha", 200)}})
    return specs


def export_merged(gdf, wd, bbox=None, name=None, out_dir=None, config=None,
                  remote_sensing_year=None, remote_sensing_months=(6, 8), aggregations=None,
                  temporal=None, outdoor_comfort_year=None, outdoor_comfort_months=(6, 8)):
    """:func:`aggregate_and_export` of a frame from :func:`hypercadaster_ES.merge`
    or :func:`hypercadaster_ES.merge_bounding_box`, with everything else found
    in the working directory ``wd``:

    - the satellite rasters that merge cached: one per municipality
      (``cadaster_code``), or the box's one with ``bbox`` (the same ``bbox``
      given to ``merge_bounding_box``), plus their LST model and MODIS fusion
      products; missing ones just leave those columns out;
    - the municipalities' outline (cadastral zoning,
      :func:`hypercadaster_ES.utils.municipality_area`), so the cells and the
      satellite follow it;
    - by municipality (no ``bbox``), the pedestrian heat stress computed for
      them (:mod:`hypercadaster_ES.outdoor_comfort`, ``outdoor_comfort_months``
      of ``outdoor_comfort_year``, default the latest year there is): its 10 m
      means onto the cells, its ``oc__*`` columns onto the buildings that lack
      them, and all of it in ``{out_dir}/outdoor_comfort/{cadaster_code}/``
      (:func:`outdoor_comfort_package`: the 2 m rasters, greenshadow's LiDAR
      terrain and sky view factor, the weather, the settings), drawn in the
      project;
    - ``name`` (default: the cadaster codes joined by ``_``, or
      ``bbox_{bbox}``) and ``out_dir`` (default ``{wd}/aggregations/{name}``).

    ``remote_sensing_year`` / ``remote_sensing_months`` as given to the merge;
    ``aggregations`` and ``temporal`` as :func:`aggregate_and_export`
    (default: buildings, ``grid_100m`` and ``h3_100m``; the years the merge
    covered). Returns what :func:`aggregate_and_export` returns.
    """
    from hypercadaster_ES import remote_sensing as rs
    codes = (sorted(gdf["cadaster_code"].dropna().astype(str).unique())
             if "cadaster_code" in gdf.columns else [])
    name = name or (rs.bbox_name(bbox) if bbox is not None else "_".join(codes) or "area")
    out_dir = out_dir or os.path.join(wd, "aggregations", name)
    year = rs.resolve_year(remote_sensing_year, remote_sensing_months)
    rs_dir = utils.remote_sensing_dir_(wd)
    rasters = [rs.surface_indicators_path(rs_dir, n, year, remote_sensing_months)
               for n in ([rs.bbox_name(bbox)] if bbox is not None else codes)]
    areas = [utils.municipality_area(utils.cadaster_dir_(wd), c, gdf.crs) for c in codes]
    areas = [a for a in areas if a is not None]
    street, raster_groups = [], []
    if bbox is None:            # the pedestrian heat stress: by municipality only
        gdf, street = _outdoor_comfort(gdf, wd, codes, outdoor_comfort_year, outdoor_comfort_months)
        if street:
            raster_groups = outdoor_comfort_package(wd, codes, out_dir, outdoor_comfort_year,
                                                    outdoor_comfort_months, config=config)
    m0, m1 = int(remote_sensing_months[0]), int(remote_sensing_months[1])
    return aggregate_and_export(
        gdf, out_dir=out_dir, name=name, config=config, rasters=rasters, street_rasters=street,
        raster_groups=raster_groups,
        extra_rasters=[r.replace(".tif", f"_{k}.tif") for r in rasters
                       for k in ("lstmodel", "lstfusion")],
        satellite_label=f"months {m0}-{m1} of {year}",
        area=shapely.union_all(areas) if areas else None, aggregations=aggregations,
        temporal=temporal)


def _outdoor_comfort_found(wd, codes, year=None, months=(6, 8)):
    """:func:`hypercadaster_ES.outdoor_comfort.available_results`, ``(None,
    {})`` (logged) when it fails: an optional layer never stops the export."""
    from hypercadaster_ES import outdoor_comfort as oc
    try:
        return oc.available_results(wd, codes, year, months)
    except Exception as e:  # noqa: BLE001
        utils.log_detail(f"aggregation: pedestrian heat stress unavailable ({type(e).__name__}: {e})")
        return None, {}


def _outdoor_comfort(gdf, wd, codes, year=None, months=(6, 8)):
    """The pedestrian heat stress computed for the municipalities ``codes``:
    ``gdf`` with its ``oc__*`` columns (joined when it lacks them) and the
    paths of its 10 m means (``[]`` without any)."""
    from hypercadaster_ES import outdoor_comfort as oc
    year, found = _outdoor_comfort_found(wd, codes, year, months)
    if not found:
        return gdf, []
    if not any(str(c).startswith("oc__") and str(c).endswith(f"_{year}") for c in gdf.columns):
        gdf = oc.join_available(gdf, wd, year, months)
    utils.log_detail(f"aggregation: pedestrian heat stress {year} of {sorted(found)}")
    return gdf, [p["cells"] for p in found.values()]


#: greenshadow's terrain rasters kept with a municipality's pedestrian heat
#: stress: (key in its result, file, title, style), drawn as in greenshadow's
#: own projects: an elevation in metres on hypsometric colours, stretched, under
#: a relief of it; the LiDAR classes by name. Not its sky view
#: factor, the surface's (a roof's, a crown's top): the pedestrian's is
#: hypercadaster's (:func:`hypercadaster_ES.outdoor_comfort.sky_view_tile`).
TERRAIN_RASTERS = (
    ("dem", "dem.tif", "Ground (DEM, m)", "elevation"),
    ("dsm", "dsm.tif", "Surface (DSM, m)", "elevation"),
    ("dsm_no_vegetation", "dsm_no_vegetation.tif", "Surface without vegetation (m)", "elevation"),
    ("dsm_class", "dsm_class.tif", "LiDAR class of the surface", "lidar_class"),
)


def _link_or_copy(src, dst):
    """``dst`` as a hard link of ``src`` (no copy on one file system), else a
    copy; a ``dst`` of another file (``src`` made again) goes, with its
    overviews and statistics."""
    if os.path.exists(dst):
        a, b = os.stat(src), os.stat(dst)
        if os.path.samefile(src, dst) or (a.st_size, a.st_mtime) == (b.st_size, b.st_mtime):
            return dst                                  # the same file, or a copy of it
        for p in (dst, dst + ".ovr", dst + ".aux.xml"):
            if os.path.exists(p):
                os.remove(p)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def outdoor_comfort_package(wd, codes, out_dir, year=None, months=(6, 8), config=None):
    """Everything the pedestrian heat stress of the municipalities ``codes``
    was computed from and gave, in ``{out_dir}/outdoor_comfort/{code}/``:

    - ``pedestrian_heat_stress_{year}.tif``: the 2 m indicators, one band per
      :data:`hypercadaster_ES.outdoor_comfort.BANDS` (a COG, overviews
      included), and ``..._10m.tif``, the means the cells are drawn from;
    - ``sky_view_factor_{height}m_{year}.tif``: the sky view factor at the
      pedestrians' height over the DEM, at the terrain's resolution, through
      the crowns and with no trees (a COG; NaN on buildings, other structures
      and water);
    - greenshadow's terrain of the municipality (:data:`TERRAIN_RASTERS`:
      DEM, DSM with and without vegetation, the LiDAR classes), hard links of greenshadow's files (copies across file
      systems) with overviews of their own (``.ovr``);
    - ``weather_{year}.parquet`` (the tiles' hourly weather) and
      ``settings_{year}.json`` (how it was computed: greenshadow's run, the
      height, the steps, the trees' growth, the LiDAR tiles left out);
    - ``lidar_check.gpkg``: the LiDAR tiles and whether their buildings are
      buildings (:mod:`hypercadaster_ES.lidar_check`); the defective ones,
      left out, outlined in red in the terrain group.

    Returns the QGIS raster groups (:func:`aggregate_and_export`'s
    ``raster_groups``): the indicators maps of the config's "Pedestrian heat
    stress" group at 2 m, sharing the cells' legends, the sky view factor and
    the terrain."""
    import json
    from osgeo import gdal
    from hypercadaster_ES import outdoor_comfort as oc
    gdal.UseExceptions()
    year, found = _outdoor_comfort_found(wd, codes, year, months)
    cfg = load_config(config)
    maps = [m for m in (cfg.get("qgis") or {}).get("maps") or []
            if m.get("group") == "Pedestrian heat stress"]
    groups = []
    for code, paths in found.items():
        d = os.path.join(out_dir, "outdoor_comfort", code)
        os.makedirs(d, exist_ok=True)
        ped = os.path.join(d, f"pedestrian_heat_stress_{year}.tif")
        if not os.path.exists(ped) or os.path.getmtime(ped) < os.path.getmtime(paths["vrt"]):
            utils.log_detail(f"aggregation: pedestrian heat stress of {code} -> {ped}")
            gdal.Translate(ped + ".tmp", paths["vrt"], format="COG",
                           creationOptions=["COMPRESS=DEFLATE", "PREDICTOR=YES", "BLOCKSIZE=512",
                                            "OVERVIEWS=AUTO", "RESAMPLING=AVERAGE"])
            os.replace(ped + ".tmp", ped)
            if os.path.exists(ped + ".aux.xml"):     # the old one's statistics
                os.remove(ped + ".aux.xml")
        shutil.copy2(paths["cells"], os.path.join(d, f"pedestrian_heat_stress_{year}_10m.tif"))
        for k in ("weather", "settings"):
            if os.path.exists(paths[k]):
                shutil.copy2(paths[k], os.path.join(d, f"{k}_{year}{os.path.splitext(paths[k])[1]}"))
        terrain = {}
        if os.path.exists(paths["terrain"]):
            with open(paths["terrain"], encoding="utf-8") as f:
                terrain = json.load(f)
            with open(os.path.join(d, "greenshadow_terrain.json"), "w", encoding="utf-8") as f:
                json.dump(terrain, f, indent=1)
        layers = []
        for m in maps:
            band = str(m["column"])[len(oc.CELL_BAND_PREFIX):-len("_mean")]
            if band in oc.BANDS:
                layers.append({"title": f"{m['title']} ({code}, 2 m)", "path": ped,
                               "band": oc.BANDS.index(band) + 1, "ramp": m.get("ramp", "viridis"),
                               "legend": m["column"], "decimals": m.get("decimals", 1)})
        groups.append({"name": f"Pedestrian heat stress, 2 m ({code}, summer {year})",
                       "layers": layers})
        if os.path.exists(paths["sky_view"]):
            sv = {}
            if os.path.exists(paths["sky_view_settings"]):
                with open(paths["sky_view_settings"], encoding="utf-8") as f:
                    sv = json.load(f)
            h = f"{sv.get('height_m', oc.PEDESTRIAN_HEIGHT_M):g}"
            svf = os.path.join(d, f"sky_view_factor_{h}m_{year}.tif")
            if not os.path.exists(svf) or os.path.getmtime(svf) < os.path.getmtime(paths["sky_view"]):
                utils.log_detail(f"aggregation: sky view factor of {code} at {h} m -> {svf}")
                gdal.Translate(svf + ".tmp", paths["sky_view"], format="COG",
                               creationOptions=["COMPRESS=DEFLATE", "PREDICTOR=YES", "BLOCKSIZE=512",
                                                "OVERVIEWS=AUTO", "RESAMPLING=AVERAGE",
                                                "BIGTIFF=IF_SAFER"])
                os.replace(svf + ".tmp", svf)
            if os.path.exists(svf + ".aux.xml"):     # the old one's statistics
                os.remove(svf + ".aux.xml")
            shutil.copy2(paths["sky_view_settings"], os.path.join(d, f"sky_view_settings_{year}.json"))
            groups.append({"name": f"Sky view factor at {h} m ({code}"
                                   + (f", {sv['resolution']:g} m" if sv.get("resolution") else "") + ")",
                           # On the scale of the pedestrians' (2 m, cells), trees or not.
                           "layers": [{"title": f"Sky view factor at {h} m ({code})", "path": svf,
                                       "band": 1, "ramp": "blues", "decimals": 2,
                                       "legend": f"{oc.CELL_BAND_PREFIX}sky_view_factor_mean"},
                                      {"title": f"Sky view factor at {h} m with no trees ({code})",
                                       "path": svf, "band": 2, "ramp": "blues", "decimals": 2,
                                       "legend": f"{oc.CELL_BAND_PREFIX}sky_view_factor_mean"}]})
        tlayers = []
        if os.path.exists(paths.get("lidar_check") or ""):
            import geopandas as gpd
            check = os.path.join(d, "lidar_check.gpkg")
            shutil.copy2(paths["lidar_check"], check)
            bad = gpd.read_file(check, columns=["tile", "defective"], ignore_geometry=True)
            if bad["defective"].astype(bool).any():
                tlayers.append({"title": f"LiDAR tiles with no buildings, left out ({code})",
                                "path": check, "vector": True, "subset": '"defective" = 1',
                                "style": "outline", "params": {"label": "tile"}})
        for key, fname, title, style in TERRAIN_RASTERS:
            src = terrain.get(key)
            if not src or not os.path.exists(src):
                continue
            dst = _link_or_copy(src, os.path.join(d, fname))
            if not os.path.exists(dst + ".ovr"):
                utils.log_detail(f"aggregation: overviews of {dst}")
                ds = gdal.Open(dst, gdal.GA_ReadOnly)
                if ds.GetRasterBand(1).GetOverviewCount() == 0:
                    # External (.ovr: greenshadow's file is left as it is), compressed.
                    with gdal.config_options({"COMPRESS_OVERVIEW": "DEFLATE",
                                              "PREDICTOR_OVERVIEW": "2" if key == "dsm_class" else "3",
                                              "BIGTIFF_OVERVIEW": "IF_SAFER"}):
                        ds.BuildOverviews("NEAREST" if key == "dsm_class" else "AVERAGE",
                                          [2, 4, 8, 16, 32, 64])
                ds = None
            if style == "elevation":
                tlayers.append({"title": f"{title}: relief ({code}, greenshadow)", "path": dst,
                                "band": 1, "style": "relief"})
            tlayers.append({"title": f"{title} ({code}, greenshadow)", "path": dst, "band": 1,
                            "style": style})
        if tlayers:
            groups.append({"name": f"LiDAR terrain ({code}, greenshadow"
                                   + (f", {terrain['resolution']:g} m" if terrain.get("resolution") else "")
                                   + ")", "layers": tlayers,
                           # The relief is drawn over its elevation: both on at once.
                           "exclusive": False})
    return groups


def _config_patterns(cfg):
    """The merged columns the config reads (``buildings`` entries and their
    weights, the ``derived`` expressions' inputs, the building layer), as
    regular expressions (``{year}`` = 4 digits, ``*`` / ``?`` wildcards)."""
    bcfg = cfg.get("buildings") or {}
    names = []
    for e in bcfg.get("columns") or []:
        names += [e.get("column"), e.get("weight")]
    for expr in (bcfg.get("derived") or {}).values():
        names += re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\{year\}[A-Za-z0-9_]*)?", str(expr))
    names += list((cfg.get("building_layer") or {}).get("columns") or [])
    names += ["building_reference", "cadaster_code"]
    return [re.compile("^" + re.escape(str(n)).replace(r"\{year\}", r"\d{4}")
                       .replace(r"\*", ".*").replace(r"\?", ".") + "$")
            for n in dict.fromkeys(n for n in names if n)]


def _combine_satellite_cells(parts):
    """Satellite cell statistics of several exports (a list of DataFrames
    indexed by the cell id) as one: a cell in several of them (on the border
    of their areas, each with the pixels of its side) gets ``n_pixels``
    summed, ``*_std`` pooled and the other statistics (means, shares,
    percentiles: these approximate) averaged weighted by ``n_pixels``."""
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return None
    df = pd.concat(parts)
    if not df.index.duplicated().any():
        return df
    once = df[~df.index.duplicated(keep=False)]
    dup = df[df.index.duplicated(keep=False)]
    w = dup["n_pixels"].fillna(0).astype(float) if "n_pixels" in dup else pd.Series(1.0, index=dup.index)
    w = w.where(w > 0, 1e-9)
    g = w.groupby(level=0).sum()
    out = pd.DataFrame(index=g.index)
    for c in dup.columns:
        v = pd.to_numeric(dup[c], errors="coerce")
        if c == "n_pixels":
            out[c] = v.groupby(level=0).sum()
            continue
        ok = v.notna()
        ww = w.where(ok, 0.0)
        mean = (v.fillna(0) * ww).groupby(level=0).sum() / ww.groupby(level=0).sum().replace(0, np.nan)
        if c.endswith("_std") and f"{c[:-4]}_mean" in dup.columns:
            m = pd.to_numeric(dup[f"{c[:-4]}_mean"], errors="coerce")
            mm = (m.fillna(0) * ww).groupby(level=0).sum() / ww.groupby(level=0).sum().replace(0, np.nan)
            second = ((v ** 2 + (m - mm.reindex(m.index).to_numpy()) ** 2).fillna(0) * ww)
            out[c] = np.sqrt(second.groupby(level=0).sum() / ww.groupby(level=0).sum().replace(0, np.nan))
        else:
            out[c] = mean
    return pd.concat([once, out[dup.columns]])


def export_tiles(wd, tiles, name, out_dir=None, config=None, aggregations=None,
                 remote_sensing_year=None, remote_sensing_months=(6, 8), temporal=None):
    """One GeoPackage and QGIS project from areas merged and exported apart
    (an area too large for one run, split with
    :func:`hypercadaster_ES.utils.split_municipalities`, each part through
    :func:`hypercadaster_ES.merge_bounding_box` and :func:`export_merged`).

    ``tiles``: the parts' names (``{wd}/aggregations/{tile}/``, each with its
    ``{tile}_merged.pkl`` merged frame, its GeoPackage and its satellite
    raster). The buildings' columns the config reads are taken from every
    part and aggregated again together, so the cells on the parts' borders
    hold all their buildings; the satellite cell statistics are combined from
    the parts' layers (:func:`_combine_satellite_cells`) and the project shows
    a VRT of their rasters; the weather stations of every part are kept once
    (the copy of the part whose municipalities hold the station, else the
    first). Writes the GeoPackages and ``{name}.qgz`` of
    :func:`aggregate_and_export` in ``out_dir`` (default
    ``{wd}/aggregations/{name}``) and returns what it returns; the parts may
    be in either layout (split or one file).

    ``temporal`` as :func:`aggregate_and_export` (default: the years the
    parts' merges covered, all of them). The pedestrian heat stress is not
    included (it is a municipality's: :func:`export_merged`).

    Each part was modelled on its own: the satellite models, the urban heat
    island fit and the station correction (with the stations within 10 km of
    the part) can differ slightly from one side of a border to the other.
    """
    import pyogrio
    from hypercadaster_ES import validation
    cfg = load_config(config)
    patterns = _config_patterns(cfg)
    out_dir = out_dir or os.path.join(wd, "aggregations", name)
    os.makedirs(out_dir, exist_ok=True)
    frames, stations, sat, rasters, areas, windows = [], [], {}, [], [], []
    for tile in tiles:
        d = os.path.join(wd, "aggregations", tile)
        f = pd.read_pickle(os.path.join(d, f"{tile}_merged.pkl"), compression="gzip")
        keep = [c for c in f.columns if c == f.geometry.name
                or any(p.match(str(c)) for p in patterns)]
        part = f[keep].copy()
        st = validation.station_layer_from_attrs(f.attrs.get("weather_stations"))
        if f.attrs.get("temporal_range"):
            windows.append(f.attrs["temporal_range"])
        part.attrs = {}
        codes = (sorted(f["cadaster_code"].dropna().astype(str).unique())
                 if "cadaster_code" in f.columns else [])
        del f
        a = [utils.municipality_area(utils.cadaster_dir_(wd), c, part.crs) for c in codes]
        a = shapely.union_all([g for g in a if g is not None]) if any(g is not None for g in a) else None
        if a is not None:
            areas.append(a)
        if st is not None and len(st):
            st = st.to_crs(part.crs)
            st["_inside"] = (shapely.contains_xy(a, st.geometry.x, st.geometry.y)
                             if a is not None else False)
            stations.append(st)
        frames.append(part)
        part_files = output_files(d, tile)
        if part_files:
            prov = output_columns(d, tile)
            built = set(prov.loc[prov["status"] == "aggregated", "output"])
            for layer, paths in part_files.items():
                if not (str(layer).startswith("grid_") or str(layer).startswith("h3_")):
                    continue
                cols = list(dict.fromkeys(c for p in paths
                                          for c in pyogrio.read_info(p, layer=layer)["fields"]))
                key = "cell_id" if "cell_id" in cols else "h3_id"
                sc = [c for c in cols if c not in built
                      and c not in (key, "n_buildings", "cell_area_ha")]
                if sc:
                    t = read_output(d, tile, layer, columns=sc, read_geometry=False)
                    sat.setdefault(layer, []).append(t.set_index(key))
        r = os.path.join(d, f"{tile}_satellite.tif")
        if os.path.exists(r):
            rasters.append(r)
        utils.log_detail(f"tiles: {tile}: {len(part)} buildings, {len(codes)} municipalities")
    gdf = pd.concat(frames, ignore_index=True)
    del frames
    if "building_reference" in gdf.columns:
        gdf = gdf.drop_duplicates(subset="building_reference", keep="first").reset_index(drop=True)
    gdf = gpd.GeoDataFrame(gdf, geometry=gdf.geometry.name, crs=gdf.crs, copy=False)
    satellite_cells = {k: _combine_satellite_cells(v) for k, v in sat.items()}
    st = None
    if stations:
        st = pd.concat(stations, ignore_index=True).sort_values("_inside", ascending=False, kind="stable")
        st = gpd.GeoDataFrame(st.drop_duplicates("station").drop(columns="_inside")
                              .sort_values("station").reset_index(drop=True),
                              geometry="geometry", crs=stations[0].crs)
    vrt = None
    if rasters:
        vrt = os.path.join(out_dir, f"{name}_satellite.vrt")
        rel = [os.path.relpath(r, out_dir) for r in rasters]
        res = subprocess.run(["gdalbuildvrt", "-q", os.path.basename(vrt)] + rel,
                             cwd=out_dir, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(vrt):
            utils.log_detail(f"tiles: no satellite VRT ({res.stderr.strip()[:200]})")
            vrt = None
        else:
            # The bands' names, which the project's raster maps look for.
            import rasterio
            with rasterio.open(rasters[0]) as src:
                desc = src.descriptions
            with rasterio.open(vrt, "r+") as dst:
                for i, dsc in enumerate(desc, start=1):
                    if dsc:
                        dst.set_band_description(i, dsc)
    from hypercadaster_ES import remote_sensing as rs
    year = rs.resolve_year(remote_sensing_year, remote_sensing_months)
    m0, m1 = int(remote_sensing_months[0]), int(remote_sensing_months[1])
    utils.log_step(f"Tiles: {len(tiles)} parts, {len(gdf)} buildings"
                   + (f", {len(st)} weather stations" if st is not None else ""))
    return aggregate_and_export(
        gdf, out_dir=out_dir, name=name, config=cfg, rasters=None,
        satellite_label=f"months {m0}-{m1} of {year}",
        area=shapely.union_all(areas) if areas else None, aggregations=aggregations,
        stations=st, satellite_cells=satellite_cells, project_raster=vrt,
        temporal=temporal or ({"start": min(w["start"] for w in windows),
                               "end": max(w["end"] for w in windows)} if windows else None))


def temporal_window(weather_years=None, social_ES_years=None, today=None):
    """The years QGIS's temporal controller steps through for a
    :func:`hypercadaster_ES.merge` with these ``weather_years`` and
    ``social_ES_years`` (``None`` / 0 for a layer that is off): to the last
    complete calendar year (the one before ``today``; or the last of an
    explicit list of weather years, if later), from as many years back as the
    longer of the two (2016-2025 for 10 years in 2026). ``{"start": year,
    "end": year}``, or ``None`` with neither."""
    import datetime as dt
    last = (today or dt.date.today()).year - 1
    spans = []
    if weather_years:
        if isinstance(weather_years, (list, tuple, set)):
            ys = sorted(int(y) for y in weather_years)
            spans.append((ys[0], ys[-1]))
        elif int(weather_years) > 0:
            spans.append((last - int(weather_years) + 1, last))
    if social_ES_years and int(social_ES_years) > 0:
        spans.append((last - int(social_ES_years) + 1, last))
    if not spans:
        return None
    return {"start": int(min(a for a, _ in spans)), "end": int(max(b for _, b in spans))}


def temporal_range(year_lists):
    """The temporal controller's range over the maps' years (``year_lists``:
    each multi-year map's years; ``None`` / empty for the others): from the
    first year every map has data (the latest of their first years; a map
    keeps its last year's value after it) to the last year of any, as
    ``{"start": year, "end": year}`` (1 January to 31 December); ``None``
    without multi-year maps."""
    lists = [sorted(y) for y in year_lists if y]
    if not lists:
        return None
    return {"start": int(max(y[0] for y in lists)), "end": int(max(y[-1] for y in lists))}


#: The satellite raster's bands in the project: (band, title, ramp).
_SATELLITE_BANDS = (
    ("lst", "Land surface temperature (°C)", "inferno"),
    ("ndvi", "NDVI", "rdylgn"),
    ("lst_model_heatwave", "LST model: heatwave days (°C, overpass)", "inferno"),
    ("lst_model_season", "LST model: season mean (°C, overpass)", "inferno"),
    ("lst_model_hottest", "LST model: hottest day (°C, overpass)", "inferno"),
    ("lst_model_rmse", "LST model: residual error (°C)", "reds"),
    ("lst_afternoon_heatwave", "LST afternoon: heatwave days (°C, MODIS fusion)", "inferno"),
    ("lst_evening_heatwave", "LST evening: heatwave days (°C, MODIS fusion)", "inferno"),
    ("lst_night_heatwave", "LST night: heatwave days (°C, MODIS fusion)", "inferno"),
    ("lst_night_season", "LST night: season mean (°C, MODIS fusion)", "inferno"))


def _raster_sample(path, band=1, pixels=4e6, n=200_000):
    """Up to ``n`` finite values of a decimated read (~``pixels``) of a
    raster's band (its overviews when it has them), for its classes."""
    import rasterio
    try:
        with rasterio.open(path) as src:
            k = max(1, int(np.ceil(np.sqrt(src.width * src.height / pixels))))
            a = src.read(int(band), out_shape=(max(1, src.height // k), max(1, src.width // k)),
                         masked=True).astype("float64").filled(np.nan)
    except Exception as e:  # noqa: BLE001 - a map is left out, the project is not
        utils.log_detail(f"aggregation: raster {path} band {band} unreadable ({e})")
        return None
    v = a[np.isfinite(a)]
    if v.size > n:
        v = np.random.default_rng(0).choice(v, n, replace=False)
    return v


def _terrain_params(style, values):
    """What a terrain style of the QGIS builder needs of the raster's sampled
    ``values``: an elevation's range and its 2nd and 98th percentiles, the
    classes present."""
    if style == "elevation":
        lo, p2, p98, hi = np.percentile(values, [0, 2, 98, 100])
        return {"lo": float(p2), "hi": float(p98), "min": float(lo), "max": float(hi)}
    if style == "lidar_class":
        return {"values": [int(c) for c in np.unique(values)]}
    return {}


def building_aliases(entries):
    """``{building column pattern: cell output}`` of the config's
    ``buildings`` entries averaging a column under an explicit name (a
    building's value and a cell's mean are on the same scale; its sums are
    not), so a map of the column on the buildings shares the cells' legend."""
    out = {}
    for e in entries or []:
        if isinstance(e, dict) and e.get("agg", "mean") == "mean" and e.get("name"):
            out.setdefault(str(e["column"]), str(e["name"]))
    return out


def write_qgis_project(out_dir, name, layers, raster_path, crs, qcfg,
                       satellite_label=None, qgis_python=None, building_columns=(),
                       building_layer=None, station_layer=None, building_aliases=None,
                       files=None, building_max_scale=None, overviews=None, cell_labels=None,
                       temporal=None, raster_groups=None):
    """Write ``{out_dir}/{name}.qgz`` with one group per tessellation (a
    layer per configured map, the first one visible, in subgroups by the maps'
    ``group``), the satellite rasters and an OpenStreetMap basemap. A map of a
    ``{year}`` column with several years is one layer drawn for the year of
    QGIS's temporal controller (the project's time range, a year per step:
    ``temporal`` ``{"start", "end"}``, e.g. :func:`temporal_window` of the
    merge's years, else from the first year all the maps have data to the last
    one, :func:`temporal_range`; a map shows its latest year up to the
    controller's, nothing before its first; the latest year while the
    controller is off). ``building_columns`` maps each building output to
    its ``empty`` rule: ``null`` ones are drawn on the cells with buildings
    only, ``zero`` ones everywhere with a class of their own for 0 (a set is
    read as all ``null``). ``building_layer`` = ``(gpkg layer name,
    GeoDataFrame, maps)`` adds a group of maps of the footprints, and
    ``station_layer`` (same tuple) a group of point maps of the weather
    stations, labelled with their names, drawn on top. The maps of one
    indicator share their classes on every layer that has it (the cells, the
    buildings: ``building_aliases`` names each building column as the cell
    output averaged from it, the stations, the satellite bands as their cell
    means ``{band}_mean``; :func:`shared_legends`). ``files``: ``{layer:
    {group: GeoPackage}}`` of split layers (default: all in
    ``{out_dir}/{name}.gpkg``); ``building_max_scale``: the footprints are drawn
    only from this scale in (e.g. 100000 for 1:100 000), as at a region's scale
    their million polygons are a few pixels each. ``overviews``: ``{layer:
    (coarser layer, scale)}`` (:func:`overview_layer`, written as
    ``{layer}_overview`` in ``files``): each map of the layer is drawn from the
    coarser cells when zoomed out beyond 1:``scale`` and from its own from
    there in, one entry of the layer tree for both, with the same classes
    (``cell_labels``: ``{layer: "100 m"}`` names the two). ``raster_groups``:
    more groups of raster maps (:func:`aggregate_and_export`). Returns the
    path, or ``None`` (with a log line) when no PyQGIS interpreter is found."""
    python = find_qgis_python(qgis_python)
    if python is None:
        utils.log_detail("aggregation: no Python with PyQGIS found (set HC_QGIS_PYTHON); "
                         "the GeoPackage opens in QGIS directly, without the styled project")
        return None
    qgz = os.path.join(out_dir, f"{name}.qgz")
    gpkg = os.path.join(out_dir, f"{name}.gpkg")
    maps = qcfg.get("maps") or []
    groups = []
    # The satellite bands: a decimated read (~4 M pixels) of each, sampled.
    bands = []
    if raster_path:
        import rasterio
        with rasterio.open(raster_path) as src:
            names = [d for d in src.descriptions]
            k = max(1, int(np.ceil(np.sqrt(src.width * src.height / 4e6))))
            for band_name, title, ramp in _SATELLITE_BANDS:
                if band_name not in names:
                    continue
                b = names.index(band_name) + 1
                a = src.read(b, out_shape=(max(1, src.height // k), max(1, src.width // k)))
                v = a[np.isfinite(a)]
                if not v.size:
                    continue
                if v.size > 200_000:
                    v = np.random.default_rng(0).choice(v, 200_000, replace=False)
                bands.append((band_name, b, title, ramp, v))
    # One legend per indicator over every layer that maps it.
    sources = [(layer, maps, building_columns, None) for layer in layers.values()]
    if building_layer is not None:
        sources.append((building_layer[1], building_layer[2], {}, building_aliases))
    if station_layer is not None:
        sources.append((station_layer[1], station_layer[2], {}, None))
    if bands:
        sources.append((None, {f"{n}_mean": v for n, _, _, _, v in bands}, None, None))
    # The LiDAR classes from a denser read, whole: a rare one (a bridge) counts.
    dense = {"pixels": 2e7, "n": 20_000_000}
    extra = [(g, lyr, _raster_sample(lyr["path"], lyr.get("band", 1),
                                     **(dense if lyr.get("style") == "lidar_class" else {})))
             for g in (raster_groups or []) for lyr in g.get("layers", []) if not lyr.get("vector")]
    extra = [(g, lyr, v) for g, lyr, v in extra if v is not None and v.size]
    if extra:
        sources.append((None, {lyr["legend"]: v for _, lyr, v in extra if lyr.get("legend")},
                        None, None))
    legends = shared_legends(sources, qcfg)
    if raster_path:
        sat_layers = []
        for band_name, b, title, ramp, v in bands:
            leg = legends.get(f"{band_name}_mean")
            breaks = (leg["breaks"] if leg else
                      class_breaks(v, qcfg.get("method", "jenks"), int(qcfg.get("classes", 9))))
            if len(breaks) < 2:
                continue
            lo, hi = float(breaks[0]), float(breaks[-1])
            sat_layers.append({"name": title, "type": "raster", "source": raster_path,
                               "style": "pseudocolor", "visible": False,
                               "params": {"band": b, "lo": lo, "hi": hi, "ramp": ramp,
                                          "breaks": breaks,
                                          "decimals": 2 if band_name == "ndvi" else 1}})
        groups.append({"name": "Satellite" + (f" ({satellite_label})" if satellite_label else "")
                               + " - interpolated pixels", "expanded": False,
                       "exclusive": True, "layers": sat_layers})
    for g in raster_groups or []:
        specs = []
        for lyr in g.get("layers", []):
            if lyr.get("vector"):         # drawn as it is, over the group's rasters
                specs.append({"name": lyr["title"], "type": "vector", "source": lyr["path"],
                              "subset": lyr.get("subset"), "style": lyr.get("style"),
                              "visible": bool(lyr.get("visible", True)),
                              "params": lyr.get("params") or {}})
        for gg, lyr, v in extra:
            if gg is not g:
                continue
            if lyr.get("style"):
                specs.append({"name": lyr["title"], "type": "raster", "source": lyr["path"],
                              "style": lyr["style"], "visible": False,
                              "params": {"band": int(lyr.get("band", 1)),
                                         **_terrain_params(lyr["style"], v)}})
                continue
            leg = legends.get(lyr.get("legend")) if lyr.get("legend") else None
            breaks = (leg["breaks"] if leg else
                      class_breaks(v, lyr.get("method", qcfg.get("method", "jenks")),
                                   int(lyr.get("classes", qcfg.get("classes", 9)))))
            if len(breaks) < 2:
                continue
            specs.append({"name": lyr["title"], "type": "raster", "source": lyr["path"],
                          "style": "pseudocolor", "visible": False,
                          "params": {"band": int(lyr.get("band", 1)), "lo": float(breaks[0]),
                                     "hi": float(breaks[-1]), "ramp": lyr.get("ramp", "viridis"),
                                     "breaks": breaks, "decimals": int(lyr.get("decimals", 1))}})
        if specs:
            groups.append({"name": g["name"], "expanded": False,
                           "exclusive": bool(g.get("exclusive", True)), "layers": specs})
    first_group = True
    for layer_name, layer in layers.items():
        specs = _map_specs(layer, layer_name, maps, (files or {}).get(layer_name, gpkg),
                           building_columns, qcfg, legends)
        if overviews and layer_name in overviews:
            ov, scale = overviews[layer_name]
            ov_name = f"{layer_name}_overview"
            ov_files = (files or {}).get(ov_name, gpkg)
            for spec in specs:
                grp = spec.get("group") or "Maps"
                src = (ov_files.get(grp, ov_files.get(None)) if isinstance(ov_files, dict)
                       else ov_files)
                if src is not None:
                    spec["overview"] = {"source": src, "layer": ov_name, "scale": float(scale),
                                        "label": ov.attrs.get("label", "overview"),
                                        "cells": (cell_labels or {}).get(layer_name, layer_name)}
        if specs:
            specs[0]["visible"] = True
        groups.append({"name": layer_name, "expanded": first_group, "visible": first_group,
                       "exclusive": True, "layers": specs})
        first_group = False
    if building_layer is not None:
        bname, blayer, bmaps = building_layer
        specs = _map_specs(blayer, bname, bmaps, (files or {}).get(bname, gpkg), {}, qcfg,
                           legends, building_aliases)
        if building_max_scale:
            for spec in specs:
                spec["max_scale"] = float(building_max_scale)
        if specs:
            specs[0]["visible"] = True
            groups.insert(0, {"name": f"Buildings ({len(blayer)})", "expanded": False,
                              "visible": False, "exclusive": True, "layers": specs})
    if station_layer is not None:
        sname, slayer, smaps = station_layer
        specs = _map_specs(slayer, sname, smaps, (files or {}).get(sname, gpkg), {}, qcfg, legends)
        for spec in specs:
            spec["params"]["label"] = "name"
        if specs:
            specs[0]["visible"] = True
            groups.insert(0, {"name": f"Weather stations ({len(slayer)})", "expanded": False,
                              "visible": True, "exclusive": True, "layers": specs})
    groups.append({"name": "Basemap", "expanded": False, "layers": [
        {"name": "OpenStreetMap", "type": "xyz", "visible": True,
         "source": "type=xyz&zmin=0&zmax=19&url=https://tile.openstreetmap.org/{z}/{x}/{y}.png"}]})
    bounds = pd.concat([gpd.GeoSeries(lyr.geometry.values, crs=crs) for lyr in layers.values()]).total_bounds
    manifest = {"project": qgz, "crs": str(gpd.GeoSeries([], crs=crs).crs.to_string()),
                "title": qcfg.get("title", name), "extent": [float(v) for v in bounds],
                "groups": groups}
    # Maps of several years: the temporal controller steps through them, a
    # year at a time.
    from_maps = temporal_range(spec.get("years") for g in groups for spec in g["layers"])
    if from_maps:
        manifest["temporal"] = ({"start": int(temporal["start"]), "end": int(temporal["end"])}
                                if temporal else from_maps)
    man_path = os.path.join(out_dir, f".{name}_qgis_manifest.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    r = subprocess.run([python, _BUILDER, man_path], capture_output=True, text=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, timeout=600)
    for line in (r.stderr or "").splitlines():
        if "warning" in line.lower() or "error" in line.lower():
            utils.log_detail(f"qgis: {line.strip()}")
    if r.returncode != 0 or not os.path.exists(qgz):
        utils.log_detail(f"aggregation: QGIS project not written (exit {r.returncode})")
        return None
    os.remove(man_path)
    utils.log_detail(f"QGIS project: {qgz}")
    return qgz
