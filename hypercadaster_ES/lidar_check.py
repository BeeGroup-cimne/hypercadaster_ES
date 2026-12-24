# -*- coding: utf-8 -*-
"""LiDAR tiles whose buildings are not buildings.

A LiDAR delivery is classified tile by tile, and a tile can come out wrong as
a whole: in Barcelona the ICGC tiles 431582 and 433584 have no building class,
their roofs are "high vegetation" (and the DSM has holes in them); in
Pradamano the FVG tile D4602013295 labels its farm buildings "low
vegetation". A terrain made from them (greenshadow's: DSM, DEM, the DSM with
no vegetation, the classes) has no buildings there, and whatever is computed
on it is wrong: the buildings are crowns light goes through, the pedestrians
stand on roofs.

Two tests, per LiDAR tile, from the terrain rasters alone (any country, any
tiling; nothing here is hypercadaster's):

- **Edges** (no reference needed): a tile's classification stops at its
  edges, the city does not. Along each edge, a strip of
  :data:`EDGE_STRIP_M` m inside and one outside are compared: the share of
  their pixels that stand :data:`HIGH_M` m over the DEM and are not
  vegetation ("built"). An edge **breaks** when the inside's built share is
  under :data:`EDGE_BREAK_RATIO` of the outside's (and the outside is built
  up: over :data:`EDGE_BUILT_MIN`) while the inside still stands about as
  high (its high share at least :data:`EDGE_HIGH_RATIO` of the outside's):
  the same surface, labelled vegetation. Real changes (a park, the port, a
  forest) lose the height too, or do not follow the edge. And the roofs go
  on across it: of the metres along the edge with a building just outside,
  at least :data:`CONTINUITY_MIN` have, just inside, a surface as high
  (within :data:`CONTINUITY_DZ_M`) that is not a building (a port's sheds
  next to open quays: none).
- **Footprints** (when building footprints are given: Catastro, Overture...):
  the share of the tile's footprints (of :data:`FOOTPRINT_AREA_M2`, shrunk
  by :data:`FOOTPRINT_EROSION_M`) where the DSM with no vegetation stands
  over :data:`HIGH_M` m. Correct tiles give 0.7-1 (Barcelona's median 0.94),
  the wrong ones ~0.

With footprints, a tile is **defective** when they stand on less than
:data:`FOOTPRINT_BUILT_MIN` of their area (and cover at least
:data:`FOOTPRINT_MIN_M2`: a tile with fewer has few buildings to lose); the
edges are only reported. With no footprints, when at least two of its edges
break, or every edge it could be compared on (a built-up neighbour) breaks:
a forest exactly as tall as the roofs beside it, its border along a tile's
edge, would pass for one. Checked on Barcelona (172 tiles, Catastro),
Pradamano (160, Overture), Alcórrego e Maranhão (206) and Ervedal (9, DGT,
Overture): the three tiles above and no other; on Barcelona the edges alone
find its two (every edge they have with a built-up neighbour breaks) and no
other.

:func:`check_terrain` runs both tests; :func:`lidar_tiles` reads or makes the
tile outlines.
"""
import os

import numpy as np

#: ASPRS vegetation classes (low, medium, high).
VEGETATION_CLASSES = (3, 4, 5)
#: Height over the DEM (m) a pixel "stands" at (a building, a crown).
HIGH_M = 2.5
#: Width (m) of the strips compared across a tile edge (each side).
EDGE_STRIP_M = 15.0
#: Least area (m²) of terrain in each strip for an edge to be compared.
EDGE_MIN_M2 = 500.0
#: Built share (high, not vegetation) of the outside strip for the edge to count.
EDGE_BUILT_MIN = 0.15
#: An edge breaks when the inside's built share is under this share of the outside's...
EDGE_BREAK_RATIO = 0.15
#: ... while its high share is at least this share of the outside's.
EDGE_HIGH_RATIO = 0.4
#: Strip (m) each side of an edge whose surfaces are matched (:data:`CONTINUITY_MIN`).
CONTINUITY_STRIP_M = 2.0
#: Metres along the edge matched at a time.
CONTINUITY_BIN_M = 1.0
#: The surface across the edge is the same roof within this height (m).
CONTINUITY_DZ_M = 2.0
#: An edge only breaks when at least this share of the buildings just outside
#: it go on just inside, as high: the same roofs, labelled otherwise.
CONTINUITY_MIN = 0.15
#: Footprints considered: buildings of this area (m²; a port's whole terminal
#: or a dock is not a roof).
FOOTPRINT_AREA_M2 = (30.0, 5000.0)
#: Footprints shrunk by this (m) before testing: their edges, the eaves.
FOOTPRINT_EROSION_M = 1.0
#: Least footprint area (m², shrunk) in a tile for the footprint test.
FOOTPRINT_MIN_M2 = 5000.0
#: A tile whose footprints stand over :data:`HIGH_M` m on less than this share is defective.
FOOTPRINT_BUILT_MIN = 0.15
#: Bumped when the tests change (a cached result of an older one is redone).
CHECK_VERSION = 1


def _paths(terrain):
    """``terrain``: a folder with greenshadow's ``dsm.tif``, ``dem.tif``,
    ``dsm_class.tif``, ``dsm_no_vegetation.tif``, or a dict of those paths."""
    keys = ("dsm", "dem", "dsm_class", "dsm_no_vegetation")
    if isinstance(terrain, (str, os.PathLike)):
        return {k: os.path.join(terrain, f"{k}.tif") for k in keys}
    return {k: terrain[k] for k in keys}


def lidar_tiles(terrain, tiles=None, tile_size_m=1000.0):
    """The LiDAR tiles as a GeoDataFrame (``tile``, ``geometry``) in the
    terrain's CRS: ``tiles`` (a GeoDataFrame or a file, its first column the
    tile names), else greenshadow's ``tiles.geojson`` next to the rasters
    (the ICGC's, ``ID1K``), else a grid of ``tile_size_m`` aligned on its
    multiples (most deliveries are cut so) over the DSM."""
    import geopandas as gpd
    import rasterio
    import shapely
    paths = _paths(terrain)
    with rasterio.open(paths["dsm"]) as src:
        crs, b = src.crs, src.bounds
    if tiles is None:
        index = os.path.join(os.path.dirname(paths["dsm"]), "tiles.geojson")
        tiles = index if os.path.exists(index) else None
    if tiles is None:
        s = float(tile_size_m)
        xs = np.arange(np.floor(b.left / s) * s, b.right, s)
        ys = np.arange(np.floor(b.bottom / s) * s, b.top, s)
        boxes = [shapely.box(x, y, x + s, y + s) for x in xs for y in ys]
        names = [f"{int(x)}_{int(y)}" for x in xs for y in ys]
        return gpd.GeoDataFrame({"tile": names}, geometry=boxes, crs=crs)
    g = tiles if isinstance(tiles, gpd.GeoDataFrame) else gpd.read_file(tiles)
    names = g["ID1K"] if "ID1K" in g else g[[c for c in g.columns if c != "geometry"][0]]
    g = gpd.GeoDataFrame({"tile": names.astype(str).values},
                         geometry=shapely.force_2d(g.geometry.values), crs=g.crs)
    g = g.to_crs(crs)
    return g[g.intersects(shapely.box(*b))].reset_index(drop=True)


def _read(path, window, fill):
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(1, window=window, boundless=True,
                     fill_value=src.nodata if src.nodata is not None else fill)
        if a.dtype.kind == "f":
            a = a.astype("float32")
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
    return a


def _tile_stats(task):
    """Edge and footprint statistics of one tile (``task``: paths, the tile's
    polygon, its footprints)."""
    import rasterio
    import shapely
    from rasterio import features
    from rasterio.windows import from_bounds
    paths, poly, fps = task["paths"], task["polygon"], task["footprints"]
    w_m = EDGE_STRIP_M
    with rasterio.open(paths["dsm"]) as src:
        win = from_bounds(*shapely.buffer(poly, w_m + 2 * abs(src.transform.a)).bounds,
                          src.transform).round_offsets().round_lengths()
        tr, px = src.window_transform(win), abs(src.transform.a)
    dsm, dem = _read(paths["dsm"], win, np.nan), _read(paths["dem"], win, np.nan)
    cls = _read(paths["dsm_class"], win, 0)
    valid = np.isfinite(dem) & np.isfinite(dsm)
    high = valid & (dsm - dem > HIGH_M)
    built = high & ~np.isin(cls, VEGETATION_CLASSES)

    def mask(geoms):
        geoms = [g for g in geoms if not g.is_empty]
        if not geoms:
            return np.zeros(dsm.shape, bool)
        return features.rasterize([(g, 1) for g in geoms], out_shape=dsm.shape, transform=tr,
                                  fill=0, dtype="uint8").astype(bool)

    def strip(m):
        n = int((m & valid).sum())
        return n, (high & m).sum() / max(n, 1), (built & m).sum() / max(n, 1)

    rows, cols = np.indices(dsm.shape)
    xs, ys = tr.c + (cols + 0.5) * tr.a, tr.f + (rows + 0.5) * tr.e

    def continuity(core, m_in, m_out):
        """Of the metres along the edge with a building just outside, the
        share where the surface just inside stands as high (within
        :data:`CONTINUITY_DZ_M`) and is not a building: the same roof, cut by
        the tile's edge and labelled otherwise."""
        (ax, ay), (bx, by) = core.coords
        L = core.length
        ux, uy = (bx - ax) / L, (by - ay) / L
        nb = int(np.ceil(L / CONTINUITY_BIN_M))

        def bins(m, keep):
            sel = m & keep
            t = ((xs[sel] - ax) * ux + (ys[sel] - ay) * uy) // CONTINUITY_BIN_M
            ok = (t >= 0) & (t < nb)
            t, z = t[ok].astype(int), dsm[sel][ok]
            n = np.bincount(t, minlength=nb)
            return n, np.bincount(t, weights=z, minlength=nb) / np.maximum(n, 1)

        n_all_out = np.bincount(np.clip(((xs[m_out] - ax) * ux + (ys[m_out] - ay) * uy)
                                        // CONTINUITY_BIN_M, 0, nb - 1).astype(int), minlength=nb)
        n_b, z_b = bins(m_out, built)
        n_h, z_h = bins(m_in, high & ~built)
        cut = n_b > 0.5 * np.maximum(n_all_out, 1)
        if not cut.any():
            return np.nan
        return float((cut & (n_h > 0) & (np.abs(z_h - z_b) < CONTINUITY_DZ_M)).sum() / cut.sum())

    judged = broken = 0
    worst, conts = None, []
    ring = list(poly.exterior.coords)
    for a, b in zip(ring[:-1], ring[1:]):
        seg = shapely.LineString([a[:2], b[:2]])
        if seg.length < 4 * w_m:
            continue
        # The corners left out: there the strips meet the next edge's.
        core = shapely.LineString([seg.interpolate(w_m).coords[0],
                                   seg.interpolate(seg.length - w_m).coords[0]])
        left = core.buffer(w_m, single_sided=True, cap_style="flat")
        right = core.buffer(-w_m, single_sided=True, cap_style="flat")
        inside, outside = (left, right) if poly.contains(left.centroid) else (right, left)
        n_in, high_in, built_in = strip(mask([inside]))
        n_out, high_out, built_out = strip(mask([outside]))
        if min(n_in, n_out) * px * px < EDGE_MIN_M2 or built_out < EDGE_BUILT_MIN:
            continue
        judged += 1
        ratio = built_in / built_out
        if ratio < EDGE_BREAK_RATIO and high_in >= EDGE_HIGH_RATIO * high_out:
            w_c = CONTINUITY_STRIP_M
            near_in = mask([core.buffer(w_c if inside is left else -w_c, single_sided=True,
                                        cap_style="flat")])
            near_out = mask([core.buffer(-w_c if inside is left else w_c, single_sided=True,
                                         cap_style="flat")])
            c = continuity(core, near_in, near_out)
            conts.append(c)
            if c >= CONTINUITY_MIN:
                broken += 1
        worst = ratio if worst is None else min(worst, ratio)
    fp_m2 = fp_built = np.nan
    if fps:
        m = mask([shapely.intersection(g, poly) for g in fps])
        nv = _read(paths["dsm_no_vegetation"], win, np.nan)
        m &= np.isfinite(dem)
        n = int(m.sum())
        fp_m2 = n * px * px
        fp_built = float(((nv - dem)[m] > HIGH_M).sum() / n) if n else np.nan
    v = valid & mask([poly])
    nv_ = max(int(v.sum()), 1)
    return {"terrain_km2": v.sum() * px * px / 1e6,
            "high_share": float((high & v).sum() / nv_), "built_share": float((built & v).sum() / nv_),
            "edges_judged": judged, "edges_broken": broken,
            "edge_built_ratio_min": np.nan if worst is None else float(worst),
            "edge_continuity_max": float(np.nanmax(conts)) if np.isfinite(conts).any() else np.nan,
            "footprint_m2": float(fp_m2), "footprint_built": float(fp_built)}


def _verdict(s, footprints):
    """``(defective, reason)`` of a tile's :func:`_tile_stats`: by its
    footprints when ``footprints`` were given (a tile with few has few
    buildings to lose), by its edges otherwise."""
    k, n = s["edges_broken"], s["edges_judged"]
    edges = f"{k} of its {n} edges with built-up neighbours lose the buildings"
    if footprints:
        bad = s["footprint_m2"] >= FOOTPRINT_MIN_M2 and s["footprint_built"] < FOOTPRINT_BUILT_MIN
        why = (f"{s['footprint_built']:.0%} of its {s['footprint_m2']:,.0f} m² of building footprints "
               f"stand over {HIGH_M:g} m with no vegetation" + (f"; {edges}" if k else ""))
        return bad, why if bad else ""
    bad = k >= 2 or (k >= 1 and k == n)
    return bad, edges if bad else ""


def check_terrain(terrain, tiles=None, footprints=None, *, tile_size_m=1000.0, workers=4,
                  verbose=False):
    """The LiDAR tiles of a terrain and whether their buildings are buildings.

    Parameters
    ----------
    terrain : str or dict
        greenshadow's results folder of the area, or the paths of its
        ``dsm``, ``dem``, ``dsm_class`` and ``dsm_no_vegetation`` rasters.
    tiles : GeoDataFrame or str, optional
        The LiDAR tiles (:func:`lidar_tiles`: greenshadow's ``tiles.geojson``
        or a ``tile_size_m`` grid when not given).
    footprints : GeoSeries or GeoDataFrame, optional
        Building footprints (any CRS) for the footprint test; without them
        only the edges are tested.
    workers : int
        Processes.

    Returns
    -------
    geopandas.GeoDataFrame
        A row per tile: ``tile``, ``geometry``, the statistics
        (``high_share`` and ``built_share`` of its terrain, ``edges_judged`` /
        ``edges_broken``, ``edge_built_ratio_min``, ``footprint_m2`` /
        ``footprint_built``), ``defective`` and ``reason``.
    """
    import concurrent.futures as cf
    import multiprocessing as mp
    import geopandas as gpd
    import pandas as pd
    import shapely
    paths = _paths(terrain)
    grid = lidar_tiles(paths, tiles, tile_size_m)
    fp = None
    if footprints is not None and len(footprints):
        fp = gpd.GeoSeries(getattr(footprints, "geometry", footprints)).to_crs(grid.crs)
        fp = fp[fp.notna() & ~fp.is_empty]
        a = fp.area
        fp = fp[(a >= FOOTPRINT_AREA_M2[0]) & (a <= FOOTPRINT_AREA_M2[1])]
        fp = fp.buffer(-FOOTPRINT_EROSION_M)
        fp = fp[~fp.is_empty].reset_index(drop=True)
    tasks = []
    for poly in grid.geometry:
        hits = [] if fp is None else list(fp.values[fp.sindex.query(poly, predicate="intersects")])
        tasks.append({"paths": paths, "polygon": poly, "footprints": hits})
    if int(workers) <= 1:
        stats = [_tile_stats(t) for t in tasks]
    else:
        with cf.ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn")) as ex:
            stats = list(ex.map(_tile_stats, tasks, chunksize=4))
    out = pd.concat([grid, pd.DataFrame(stats)], axis=1)
    out = out[out["terrain_km2"] > 0].reset_index(drop=True)
    verdicts = [_verdict(s, fp is not None) for s in out.to_dict("records")]
    out["defective"] = [v[0] for v in verdicts]
    out["reason"] = [v[1] for v in verdicts]
    if verbose:
        bad = out[out["defective"]]
        print(f"lidar_check: {len(out)} tiles, {len(bad)} defective"
              + "".join(f"\n  {r.tile}: {r.reason}" for r in bad.itertuples()))
    return gpd.GeoDataFrame(out, geometry="geometry", crs=grid.crs)
