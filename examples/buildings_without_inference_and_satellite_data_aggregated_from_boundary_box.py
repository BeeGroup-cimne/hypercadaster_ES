#!/usr/bin/env python3
"""
A bounding box: the same as ``buildings_without_inference_and_satellite_data_aggregated.py``
(see it for the layers and outputs) for every municipality touching the box.
Default: the Barcelona metropolitan area, 93 municipalities.

``hc.merge_bounding_box`` does the work a single ``merge`` cannot:

- takes every municipality touching the box **whole** (the box grows to their
  outline);
- merges them in batches of 10 (Barcelona on its own: the memory-hungry one),
  each batch cached, so an interrupted run resumes where it stopped;
- joins the satellite layer once for the whole area (one raster, one LST model,
  one MODIS fusion, continuous across municipal borders), then the climate
  (one ERA5-Land grid; its urban heat island reads the fusion's night LST, and
  it is aligned to the weather stations in and within 10 km of the box).

The project also shows the weather stations the climate was aligned to (layer
``weather_stations``): the layer's values where each one stands, what it
measured and the difference.

The climate and the socioeconomic indicators cover the last 3 years: an output
column per year, and one QGIS map per indicator that the temporal controller
(View > Panels > Temporal Controller) steps through, a year at a time.

Outputs in ``{wd}/aggregations/bbox_1p9_41p2_2p6_41p6/``: a GeoPackage and a
QGIS project. Barcelona's box takes about an hour the first time and ~45 GB of
memory; re-runs reuse the caches.

Needs ``pip install 'hypercadaster_ES[remote_sensing,aggregation]'``, CDS
credentials (``~/.cdsapirc``), the CAT files of the province under
``{wd}/cadaster/CAT_files`` and QGIS (for the ``.qgz``).
"""
import hypercadaster_ES as hc

wd = "/mnt/data2/hypercadaster_ES"   # working directory: downloads, caches, outputs
bbox = [1.9, 41.2, 2.6, 41.6]        # [min_lon, min_lat, max_lon, max_lat]

# 1-2. Download and merge every municipality of the box (same layers as one municipality).
gdf = hc.merge_bounding_box(
    wd, bbox,
    use_CAT_files=True, CAT_files_rel_dir="cadaster/CAT_files",  # dwellings, areas per use
    social_ES_layer=True, social_ES_years=3,       # last 3 years of each INE indicator
    remote_sensing_layer=True,                     # summer NDVI + LST (latest summer)
    remote_sensing_lst_fusion=True,                # + LST models: overpass, afternoon, evening, night
    weather_layer=True, weather_years=3,           # last 3 complete years of climate
)

# 3. Aggregate and export: GeoPackage + QGIS project, one layer per aggregation:
#    "buildings", square grids "grid_<size>m" / "grid_<size>km", H3 hexagons
#    "h3_<size>m" (resolution closest to that size) or "h3_r<resolution>".
hc.aggregation.export_merged(gdf, wd, bbox=bbox,
                             aggregations=["buildings", "grid_100m", "h3_100m"])
