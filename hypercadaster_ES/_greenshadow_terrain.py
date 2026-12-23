# -*- coding: utf-8 -*-
"""Run greenshadow's LiDAR terrain stages for a Catalan municipality, in
greenshadow's own working directory and with its own settings, and report the
rasters. :func:`hypercadaster_ES.outdoor_comfort.greenshadow_terrain` runs it
under greenshadow's Python (its CUDA, its version), and imports nothing from
hypercadaster::

    python _greenshadow_terrain.py request.json result.json

Request (JSON)::

    {"cadaster_code": "08900", "wd": "/data/greenshadow", "name": null, "year": 2025,
     "workers": null}

``workers`` caps the processes of greenshadow's tiled DSM / DEM builder (by
default as many as the memory free when it starts allows, ~3.5 GB each).
Zero-byte rasters in the run's folder, left by an interrupted run, are removed
first: greenshadow would take them as made.

The stage is a greenshadow run's own (``build_terrain``), so the rasters land in ``{wd}/results/Spain/{name}`` (``name`` defaults to the
municipality's census name, as greenshadow's) and are reused from there when a
greenshadow run, or an earlier call, already made them. greenshadow's sky
view factor is not made: it is the surface's (a roof's, a crown's top), and
hypercadaster computes the pedestrian's, from 1.5 m over the DEM.

Result (JSON): the ``TerrainModels`` paths (``dsm``, ``dem``,
``dsm_no_vegetation``, the class, slope and aspect rasters; ``svf`` and
``svf_no_vegetation`` only as greenshadow left them), ``out_dir``, ``aoi_wkt`` (the municipality, EPSG:4326),
``lidar_date`` (the flight, ISO, or null), ``resolution`` (m) and
``greenshadow_version``.
"""

import dataclasses
import json
import sys


def _shim_icgc_tile_index():
    """The ICGC LiDAR tile index is now plain RFC 7946 GeoJSON (WGS84, no
    ``crs`` member), but greenshadow (1.4.0) reads a missing ``crs`` as
    EPSG:25831 and so matches no tile. Bring such an index to EPSG:25831,
    where greenshadow buffers and plots it in metres."""
    import numpy as np
    import shapely
    from pyproj import Transformer
    from greenshadow import lidar, utils as gs_utils
    if getattr(lidar, "_hc_tile_index_shim", False):
        return

    def _load(url):
        r = gs_utils._session().get(url, timeout=60)
        r.raise_for_status()
        fc = r.json()
        if fc.get("type") != "FeatureCollection":
            raise RuntimeError("JSON is not a FeatureCollection")
        features = fc.get("features", [])
        if fc.get("crs"):
            return features, gs_utils._extract_epsg(fc["crs"])
        geoms = shapely.from_geojson([json.dumps(f["geometry"]) for f in features])
        tr = Transformer.from_crs(4326, 25831, always_xy=True)
        geoms = shapely.transform(geoms, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        return [dict(f, geometry=shapely.geometry.mapping(g)) for f, g in zip(features, geoms)], 25831

    lidar._load_featurecollection = _load
    lidar._hc_tile_index_shim = True


def _iso_date(value):
    """``YYYY-MM-DD`` of a date, datetime, pandas / numpy timestamp or ISO
    string (greenshadow returns a timestamp with nanoseconds); None if none."""
    if value is None:
        return None
    s = value.isoformat() if hasattr(value, "isoformat") else str(value)
    return s[:10]


def main(request_path, result_path):
    import os

    import rasterio
    import greenshadow
    from greenshadow.pipelines.catalonia import CataloniaConfig, CataloniaMunicipalityPipeline

    with open(request_path, encoding="utf-8") as f:
        req = json.load(f)
    _shim_icgc_tile_index()
    # greenshadow's settings as a run of its own would have them; only the
    # stages after the terrain (its sky view factor included) are not run here.
    cfg = CataloniaConfig(wd=req["wd"], year=int(req.get("year") or 2025),
                          roofs=False, parcels=False, grid=False, include_weather=False,
                          qgis_project=False)
    pipe = CataloniaMunicipalityPipeline(str(req["cadaster_code"]), cfg, name=req.get("name"))
    if req.get("workers"):
        from greenshadow.pipelines import lidar_terrain
        build = lidar_terrain.build_digital_model_from_lidar_tiled

        def capped(*args, **kwargs):
            kwargs["n_workers"] = int(req["workers"])
            return build(*args, **kwargs)

        lidar_terrain.build_digital_model_from_lidar_tiled = capped
    aoi = pipe.area()
    os.makedirs(pipe.out_dir, exist_ok=True)
    for f in os.listdir(pipe.out_dir):
        p = os.path.join(pipe.out_dir, f)
        if f.endswith(".tif") and os.path.isfile(p) and os.path.getsize(p) == 0:
            print(f"removing {p}: empty, left by an interrupted run", file=sys.stderr)
            os.remove(p)
    terrain = pipe.build_terrain(aoi)
    try:
        date = pipe.acquisition_date(aoi)
    except Exception as e:  # noqa: BLE001 - only the tree growth needs it
        print(f"warning: no LiDAR flight date ({type(e).__name__}: {e})", file=sys.stderr)
        date = None
    with rasterio.open(terrain.dsm) as src:
        res = float(abs(src.transform.a))
    out = {**dataclasses.asdict(terrain), "out_dir": pipe.out_dir, "name": pipe.name,
           "aoi_wkt": aoi.wkt, "lidar_date": _iso_date(date),
           "resolution": res, "greenshadow_version": getattr(greenshadow, "__version__", None)}
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
