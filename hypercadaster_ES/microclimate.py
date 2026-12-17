# -*- coding: utf-8 -*-
"""Local corrections of the ERA5-Land climate: the sea and the city.

ERA5-Land is a 0.1° (~9 km) land reanalysis without towns: a grid point's
series is what an open, rural surface would see at the mean height of its cell.
:func:`hypercadaster_ES.weather.join_weather` brings it to each building with
three corrections, hour by hour, before the indicators are computed:

- **elevation**: the lapse rate (see ``weather.estimate_gradients``);
- **distance to the sea**: the coastline (:func:`coastline`, from the census
  tracts and ERA5-Land's own sea cells) gives every grid point and building a
  coast index ``exp(-d / L)`` (:func:`coast_index`); its effect on the air
  temperature and the dew point is estimated from the ERA5-Land grid itself, by
  month and local hour (cooler afternoons, milder nights by the sea);
- **the city**: ERA5-Land has no urban surface, so the urban heat island comes
  from the satellite. :func:`night_lst_excess` is each building's night land
  surface temperature (the MODIS day/night fusion, ~04:50 in summer) minus what
  the same place would show without buildings, at its elevation and distance
  to the sea; :func:`urban_profile` turns it into an hourly air-temperature
  offset, scaled day by day with the weather factor of Theeuwes et al. (2017,
  Int. J. Climatol. 37: 443-454): ``(S·DTR³/U)^¼`` (daily mean solar radiation,
  diurnal temperature range and wind), so calm clear nights carry the full
  heat island and windy or cloudy ones little.
"""
import os

import numpy as np
import shapely

#: Candidate decay lengths (km) of the coast index; the one that explains the
#: ERA5-Land grid best is used (``weather.estimate_gradients``).
COAST_LENGTHS_KM = (5.0, 10.0, 20.0)
#: A land boundary within this distance (km) of an ERA5-Land sea cell is coast
#: (international borders inland are not).
COAST_MAX_SEA_KM = 20.0
#: Night canopy-air heat island per kelvin of night surface excess: over 91
#: European cities in summer (MODIS LST vs Netatmo stations, 2019-2021) the
#: night air heat island averaged 0.47 °C against a surface one of 0.90 °C
#: (IEEE J-STARS, 2024, doi via doaj.org/article/da5e90b186df4f7d8d0f96f47e79209c).
UHI_ALPHA = 0.5
#: Share of the night heat island kept while the sun is up (the same study:
#: by day the air heat island is a small fraction of the night one).
UHI_DAY_SHARE = 0.1
#: Cap of a day's weather factor relative to the season's mean.
UHI_MAX_RATIO = 3.0


# --------------------------------------------------------------------------- #
# Sea
# --------------------------------------------------------------------------- #
def sea_points(df):
    """WGS84 ``(lats, lons)`` of the ERA5-Land grid points without data (sea)
    inside the extent of a loaded grid frame ``df``."""
    import polars as pl
    pts = (df.filter(pl.col("airTemperature").is_not_null())
             .select(pl.col("latitude").round(1).alias("lat"), pl.col("longitude").round(1).alias("lon"))
             .unique())
    if pts.height < 4:
        return np.array([]), np.array([])
    i0, i1 = int(round(pts["lat"].min() * 10)), int(round(pts["lat"].max() * 10))
    j0, j1 = int(round(pts["lon"].min() * 10)), int(round(pts["lon"].max() * 10))
    have = set(zip(np.rint(pts["lat"].to_numpy() * 10).astype(int).tolist(),
                   np.rint(pts["lon"].to_numpy() * 10).astype(int).tolist()))
    I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
    sea = np.array([(a, b) not in have for a, b in zip(I.ravel().tolist(), J.ravel().tolist())])
    return I.ravel()[sea] / 10.0, J.ravel()[sea] / 10.0


def coastline(census_dir, bounds_wgs84, sea_lats, sea_lons, crs, year=2022,
              max_sea_km=COAST_MAX_SEA_KM, edge_m=2000.0, land=None):
    """The coastline within ``bounds_wgs84`` (``[min_lon, min_lat, max_lon,
    max_lat]``) as a MultiLineString in ``crs`` (projected), or ``None``.

    The land is ``land`` (a shapely geometry in WGS84, or a GeoSeries /
    GeoDataFrame with its CRS: any land polygons, e.g. GISCO's or
    OpenStreetMap's, so the coast is known outside Spain too) or else the union
    of the census tracts (INE, ``validated_census_{year}.gpkg``
    in ``census_dir``) touching the box, and the sea the parts of the box
    outside it that hold an ERA5-Land sea point (``sea_lats``/``sea_lons``,
    :func:`sea_points`), so reservoirs and gaps between tracts inland are not
    sea. The coast is the land's outline along that sea, within ``max_sea_km``
    of a sea point (so the borders with France, Andorra and Portugal are left
    out, but for their last few km to the shore) and farther than ``edge_m``
    from the box's edges (where the land is only cut by the box).
    """
    import geopandas as gpd
    from scipy.spatial import cKDTree
    if len(sea_lats) == 0:
        return None
    box = shapely.box(*map(float, bounds_wgs84))
    if land is not None:
        if not isinstance(land, (gpd.GeoSeries, gpd.GeoDataFrame)):
            land = gpd.GeoSeries([land], crs="EPSG:4326")
        land = land.geometry if isinstance(land, gpd.GeoDataFrame) else land
        cut = gpd.GeoSeries([box.buffer(0.2)], crs="EPSG:4326").to_crs(land.crs).iloc[0]
        land = land.clip(cut).to_crs(crs)
        land = shapely.union_all(shapely.make_valid(land.geometry.values)) if len(land) else None
        if land is None or land.is_empty:
            return None
    else:
        path = os.path.join(census_dir, f"validated_census_{year}.gpkg") if census_dir else ""
        if not os.path.exists(path):
            return None
        import pyogrio
        src_crs = pyogrio.read_info(path)["crs"]
        src_box = gpd.GeoSeries([box], crs="EPSG:4326").to_crs(src_crs).total_bounds
        tracts = gpd.read_file(path, bbox=tuple(src_box), columns=[])
        if tracts.empty:
            return None
        land = shapely.coverage_union_all(tracts.to_crs(crs).geometry.values)
    sea = gpd.GeoSeries(gpd.points_from_xy(sea_lons, sea_lats), crs="EPSG:4326").to_crs(crs)
    sea_xy = np.column_stack([sea.x, sea.y])
    # The sea: the parts of the box outside the land that hold an ERA5-Land
    # sea point (not the reservoirs, or gaps between tracts, inland).
    frame = gpd.GeoSeries([box.buffer(0.1)], crs="EPSG:4326").to_crs(crs).iloc[0]
    outside = shapely.get_parts(frame.difference(land))
    wet = [p for p in outside if shapely.intersects(p, shapely.points(sea_xy)).any()]
    if not wet:
        return None
    sea_area = shapely.union_all(wet)
    segs = []
    for part in shapely.get_parts(land):
        for r in [part.exterior, *part.interiors]:
            c = shapely.get_coordinates(r)
            if len(c) > 1:
                segs.append(np.stack([c[:-1], c[1:]], axis=1))
    if not segs:
        return None
    segs = np.concatenate(segs)
    mid = segs.mean(axis=1)
    d_sea, _ = cKDTree(sea_xy).query(mid)
    inner = shapely.box(*gpd.GeoSeries([box], crs="EPSG:4326").to_crs(crs).total_bounds).buffer(-edge_m)
    keep = ((d_sea <= max_sea_km * 1000.0) & shapely.contains_xy(inner, mid[:, 0], mid[:, 1])
            & shapely.dwithin(sea_area, shapely.points(mid), 1.0))
    if not keep.any():
        return None
    return shapely.multilinestrings(list(segs[keep]))


def coast_distance(coast, x, y):
    """Distance (m, in the coastline's CRS) from each point to ``coast``
    (``inf`` without one)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.full(len(x), np.inf)
    if coast is None or len(x) == 0:
        return out
    ok = np.isfinite(x) & np.isfinite(y)
    tree = shapely.STRtree(shapely.get_parts(coast))
    _, d = tree.query_nearest(shapely.points(x[ok], y[ok]), return_distance=True, all_matches=False)
    out[ok] = d
    return out


def coast_index(distance_m, length_km):
    """``exp(-d / L)``: 1 on the shore, ~0.37 at ``length_km``, 0 inland."""
    d = np.asarray(distance_m, float)
    return np.where(np.isfinite(d), np.exp(-d / (float(length_km) * 1000.0)), 0.0)


# --------------------------------------------------------------------------- #
# City
# --------------------------------------------------------------------------- #
def _block_means(a, f):
    """Means of the finite values of ``a`` over ``f`` x ``f`` blocks (the
    remainder rows/columns are dropped)."""
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    b = a[:h, :w].reshape(h // f, f, w // f, f)
    ok = np.isfinite(b)
    n = ok.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(ok, b, 0.0).sum(axis=(1, 3)) / n, np.nan)


def _dem_on_grid(dem_dir, transform, shape, crs):
    """Mean terrain height on a grid, from the DEM tiles (else ``DEM.tif``;
    as :func:`hypercadaster_ES.weather.grid_point_elevations`)."""
    import glob
    import rasterio
    from rasterio.warp import reproject, Resampling
    paths = sorted(glob.glob(os.path.join(dem_dir, "tiles", "*.tif")))
    if not paths and os.path.exists(os.path.join(dem_dir, "DEM.tif")):
        paths = [os.path.join(dem_dir, "DEM.tif")]
    out = np.full(shape, np.nan, dtype="float64")
    for p in paths:
        part = np.full(shape, np.nan, dtype="float64")
        with rasterio.open(p) as src:
            reproject(rasterio.band(src, 1), part, dst_transform=transform, dst_crs=crs,
                      resampling=Resampling.average, dst_nodata=np.nan)
        out = np.where(np.isfinite(out), out, part)
    return out


def _design(bf, ndvi, z, c, x, y, with_coast):
    cols = [np.ones_like(bf), bf, ndvi, z / 1000.0]
    if with_coast:
        cols.append(c)
    cols += [x, y, x * x, y * y, x * y]
    return np.column_stack(cols)


def night_lst_excess(geoms, fusion_path, dem_dir=None, coast=None, coast_length_km=10.0,
                     elevation=None, band="lst_night_season", block=10, min_blocks=200,
                     footprints=None):
    """Each building's night land surface temperature minus that of the same
    place without buildings (K): the night surface heat island, at the
    building's elevation and distance to the sea.

    The fusion raster's night band (``*_lstfusion.tif``; :mod:`hypercadaster_ES.lst_fusion`)
    and the NDVI of its surface-indicators raster are averaged over
    ``block`` x ``block`` pixels (100 m), and regressed on the blocks' footprint
    share (``geoms`` rasterised), NDVI, terrain height (``dem_dir``), coast
    index (:func:`coast_index` of ``coast``) and a quadratic trend in x/y. The
    ``footprints`` (default ``geoms``) are the buildings of the footprint
    share, e.g. the cadastre when ``geoms`` are weather stations' surroundings.
    The counterfactual of a building is that fit without footprint and with the
    NDVI of open land (median of the blocks without buildings); its excess is
    its footprint-mean night LST minus it (or, where the raster has no LST,
    the fitted footprint and NDVI terms of its block).

    Returns ``(excess, info)``, ``excess`` aligned with ``geoms`` (NaN outside
    the raster; negative where a building is cooler than its counterfactual),
    or ``(None, reason)``, also when the footprint share does not warm the
    night LST (no urban signal at the MODIS resolution).
    """
    import geopandas as gpd
    import rasterio
    from rasterio import features
    from hypercadaster_ES import remote_sensing as rs
    surface_path = fusion_path.replace("_lstfusion.tif", ".tif")
    if not (os.path.exists(fusion_path) and os.path.exists(surface_path)):
        return None, f"no fusion raster {os.path.basename(fusion_path)}"
    with rasterio.open(fusion_path) as src:
        names = list(src.descriptions)
        if band not in names:
            return None, f"{band} not in {os.path.basename(fusion_path)}"
        lst = src.read(names.index(band) + 1).astype("float64")
        transform, crs, shape = src.transform, src.crs, (src.height, src.width)
    with rasterio.open(surface_path) as src:
        if src.transform != transform or (src.height, src.width) != shape:
            return None, "surface and fusion rasters on different grids"
        snames = list(src.descriptions)
        ndvi = src.read((snames.index("ndvi") if "ndvi" in snames else 0) + 1).astype("float64")
    g = geoms.to_crs(crs) if geoms.crs is not None and geoms.crs != crs else geoms
    valid_g = g.notna().to_numpy() & ~g.is_empty.to_numpy()
    fp = g if footprints is None else (footprints.to_crs(crs) if footprints.crs is not None
                                        and footprints.crs != crs else footprints)
    fp = fp[fp.notna().to_numpy() & ~fp.is_empty.to_numpy()]
    built = features.rasterize(((x, 1) for x in fp.values), out_shape=shape,
                               transform=transform, fill=0, dtype="uint8").astype("float64")
    L, N, B = _block_means(lst, block), _block_means(ndvi, block), _block_means(built, block)
    btr = transform * rasterio.Affine.scale(block)
    Z = (_dem_on_grid(dem_dir, btr, L.shape, crs) if dem_dir else np.zeros(L.shape))
    rows, cols = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    X, Y = btr * (cols + 0.5, rows + 0.5)
    ok = np.isfinite(L) & np.isfinite(N) & np.isfinite(Z) & (N > 0.0)
    if ok.sum() < min_blocks:
        return None, f"{int(ok.sum())} blocks with night LST"
    with_coast = coast is not None
    C = coast_index(coast_distance(coast, X[ok], Y[ok]), coast_length_km) if with_coast else None
    if with_coast and np.ptp(C) < 0.05:
        with_coast, C = False, None
    x0, y0 = X[ok].mean(), Y[ok].mean()
    A = _design(B[ok], N[ok], Z[ok], C, (X[ok] - x0) / 1e4, (Y[ok] - y0) / 1e4, with_coast)
    beta = np.linalg.lstsq(A, L[ok], rcond=None)[0]
    r2 = 1.0 - ((L[ok] - A @ beta) ** 2).sum() / ((L[ok] - L[ok].mean()) ** 2).sum()
    open_land = ok & (B < 0.02)
    ndvi_open = float(np.median(N[open_land])) if open_land.sum() >= 50 else float(np.percentile(N[ok], 75))

    # Buildings: footprint-mean night LST against their counterfactual.
    lst_b = np.full(len(g), np.nan)
    if valid_g.any():
        sub = gpd.GeoSeries(g.values[valid_g], crs=crs).reset_index(drop=True)
        lst_b[valid_g] = rs.building_surface_indicators(
            sub, {"bands": {"lst": lst}, "transform": transform}, buffers=())["lst"].to_numpy()
    cent = shapely.centroid(g.values)
    bx, by = shapely.get_x(cent), shapely.get_y(cent)
    has_xy = np.isfinite(bx) & np.isfinite(by)
    blk = {k: np.full(len(g), np.nan) for k in ("z", "bf", "ndvi")}
    for k, v in rs._sample({"z": Z, "bf": B, "ndvi": N}, btr, bx[has_xy], by[has_xy]).items():
        blk[k][has_xy] = v
    zb = np.asarray(elevation, float) if elevation is not None else blk["z"]
    zb = np.where(np.isfinite(zb), zb, blk["z"])
    cb = coast_index(coast_distance(coast, bx, by), coast_length_km) if with_coast else None
    n = len(g)
    cf = _design(np.zeros(n), np.full(n, ndvi_open), np.nan_to_num(zb), cb,
                 (bx - x0) / 1e4, (by - y0) / 1e4, with_coast) @ beta
    if beta[1] <= 0:
        return None, (f"no urban heat in the night LST ({beta[1]:+.1f} K per unit of footprint "
                      f"share; e.g. a village below the 1 km MODIS resolution)")
    excess = lst_b - cf
    # No LST under the building (outside the fused area): the fitted built and
    # vegetation terms of its block.
    fill = ~np.isfinite(excess) & np.isfinite(blk["bf"]) & np.isfinite(blk["ndvi"])
    excess[fill] = beta[1] * blk["bf"][fill] + beta[2] * (blk["ndvi"][fill] - ndvi_open)
    cf_blocks = _design(np.zeros(int(ok.sum())), np.full(int(ok.sum()), ndvi_open), Z[ok], C,
                        (X[ok] - x0) / 1e4, (Y[ok] - y0) / 1e4, with_coast) @ beta
    dense = B[ok] >= 0.3
    info = {"blocks": int(ok.sum()), "r2": float(r2), "per_built_share": float(beta[1]),
            "per_ndvi": float(beta[2]), "per_km": float(beta[3]),
            "coast": float(beta[4]) if with_coast else float("nan"), "ndvi_open": ndvi_open,
            "dense_blocks": float(np.median(L[ok][dense] - cf_blocks[dense])) if dense.any() else float("nan"),
            "from_blocks": int(fill.sum())}
    return excess, info


def urban_profile(base, tz_local="Europe/Madrid", months=(6, 8), day_share=UHI_DAY_SHARE,
                  max_ratio=UHI_MAX_RATIO):
    """Hourly weight of the night heat island for one grid point's series
    ``base`` (sorted by ``time``): ``(G, night)`` arrays aligned with its rows.

    Each local day gets the weather factor of Theeuwes et al. (2017)
    ``Φ = (S · DTR³ / U)^¼`` (S the day's mean solar radiation, DTR its
    temperature range, U its mean wind speed, at least 1 m/s), relative to its
    mean over the ``months`` the night LST was observed in (so a mean summer
    night carries the heat island the satellite saw), capped at ``max_ratio``.
    A day's factor rules from its noon to the next noon (the heat island builds
    up after sunset); ``G`` is it at night (sun below the horizon) and
    ``day_share`` of it by day.
    """
    import polars as pl
    t = base["time"]
    if t.dtype.time_zone is None:
        t = t.dt.replace_time_zone("UTC")
    lt = t.dt.convert_time_zone(tz_local)
    d = pl.DataFrame({"date": lt.dt.date(), "T": base["airTemperature"],
                      "S": base["GHI"] if "GHI" in base.columns else pl.lit(np.nan),
                      "U": base["windSpeed"] if "windSpeed" in base.columns else pl.lit(np.nan)})
    daily = (d.group_by("date").agg(pl.col("S").mean(), (pl.col("T").max() - pl.col("T").min()).alias("dtr"),
                                    pl.col("U").mean()).sort("date"))
    S = np.clip(daily["S"].to_numpy().astype(float), 0, None)
    dtr = np.clip(daily["dtr"].to_numpy().astype(float), 0, None)
    U = np.maximum(daily["U"].to_numpy().astype(float), 1.0)
    phi = (S * dtr ** 3 / U) ** 0.25
    mon = np.array([x.month for x in daily["date"].to_list()])
    season = (mon >= int(months[0])) & (mon <= int(months[1])) & np.isfinite(phi)
    phibar = float(np.mean(phi[season])) if season.any() else float(np.nanmean(phi))
    ratio = (np.clip(phi / phibar, 0.0, max_ratio) if np.isfinite(phibar) and phibar > 0
             else np.ones_like(phi))
    ratio = np.where(np.isfinite(ratio), ratio, 1.0)
    met = pl.DataFrame({"date": lt.dt.offset_by("-12h").dt.date()})
    r = (met.join(pl.DataFrame({"date": daily["date"], "r": ratio}), on="date", how="left")
            ["r"].fill_null(1.0).to_numpy())
    if "sunElevation" in base.columns:
        night = ~(base["sunElevation"].fill_null(-1.0).to_numpy().astype(float) > 0)
    else:
        night = ~(np.nan_to_num(base["GHI"].to_numpy().astype(float)) > 0)
    return r * np.where(night, 1.0, float(day_share)), night
