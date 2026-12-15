#!/usr/bin/env python3
"""
Buildings of every municipality touching a bounding box, without the
(memory-intensive) building-parts inference, saved as one pickle with one row
per building.

``hc.merge_bounding_box`` finds the municipalities touching the box and takes
them whole, downloads and merges them in cached batches (Barcelona on its own;
an interrupted run resumes), and joins the satellite and climate layers once
over the whole area. Default box: the Barcelona metropolitan area (93
municipalities, ~1 h the first time).

Layers: cadastre with the CAT files (uses, dwellings, floor areas), census
tracts, postal codes, elevation, Barcelona's neighbourhoods and open data (where
available), 5 years of ERA5-Land climate (``we__*``, corrected for elevation and
distance to the sea) and the summer NDVI / LST (``rs__*``).

To aggregate the result into grids and a QGIS project, see
``buildings_without_inference_and_satellite_data_aggregated_from_boundary_box.py``.
"""
import hypercadaster_ES as hc

wd = "/home/gmor/Nextcloud2/Beegroup/data/hypercadaster_ES"   # downloads, caches, outputs
bbox = [1.9, 41.2, 2.6, 41.6]       # [min_lon, min_lat, max_lon, max_lat]

gdf = hc.merge_bounding_box(
    wd, bbox,
    neighborhood_layer=True, open_data_layers=True,   # Barcelona's layers, where available
    use_CAT_files=True, CAT_files_rel_dir="CAT_files",
    weather_layer=True, weather_years=5,              # 5 most recent complete years
    remote_sensing_layer=True,                        # summer NDVI + LST (one raster for the box)
)

# One row per building (the merge keeps a row per address).
gdf = gdf[gdf.building_status.notna()].drop_duplicates(subset="building_reference")

out = f"{wd}/{hc.remote_sensing.bbox_name(bbox)}.pkl"
gdf.to_pickle(out, compression="gzip")
hc.utils.log_step(f"{len(gdf)} buildings saved to {out}")
