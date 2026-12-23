#!/usr/bin/env python3
"""
One municipality: buildings + socioeconomic, climate and satellite layers,
aggregated to the buildings themselves, a 100 m grid and ~100 m H3 hexagons
(or any other aggregations you list), as a GeoPackage and a ready-to-open QGIS
project.

What you get, per building (and averaged per cell):

- cadastre (CAT files): use, floors, year, dwellings, floor areas, estimated
  residents; census tract, postal code and ground elevation;
- ``so__*``: INE socioeconomic indicators of its census tract (income,
  foreign nationality, education...);
- ``rs__*``: summer NDVI and land surface temperature (Sentinel-2, Landsat), the
  modelled LST at the Landsat overpass and in the afternoon, evening and night
  (MODIS fusion);
- ``we__*``: ERA5-Land climate (degree days, heatwave days, tropical nights...),
  brought to the building's elevation, distance to the sea and urban heat
  island, and aligned to the weather stations of the area (Meteocat's XEMA in
  Catalonia; AEMET with ``AEMET_API_KEY``) (docs/microclimate.md).

Outputs in ``{wd}/aggregations/{code}/``: ``{code}.gpkg`` and ``{code}.qgz``
(open the project in QGIS). The maps and variables come from the packaged
``aggregation_config.yaml``; pass ``config=`` to ``export_merged`` with your own
copy to change them.

Needs ``pip install 'hypercadaster_ES[remote_sensing,aggregation]'``, CDS
credentials (``~/.cdsapirc``), the CAT files of the province under
``{wd}/cadaster/CAT_files`` and QGIS (for the ``.qgz``).
For a whole bounding box, see ``..._from_boundary_box.py``.
"""
import hypercadaster_ES as hc

wd = "/mnt/data2/hypercadaster_ES"   # working directory: downloads, caches, outputs
codes = ["25095"]                    # cadaster code(s) of the municipality(ies)
# Pedestrian heat stress (Catalonia, by municipality only): greenshadow's
# working directory, where its LiDAR terrain of the municipality is made or
# reused, and the Python that runs greenshadow (a venv with CUDA for its SVF).
greenshadow = dict(greenshadow_wd="/mnt/data2/greenshadow",
                   greenshadow_python="/home/gmor/PyVenvs/solarshader/bin/python")

# 1. Download the cadastre and the other sources of the municipality.
hc.download(wd, cadaster_codes=codes,
            neighborhood_layer=False, open_data_layers=False)   # Barcelona-only layers

# 2. Merge everything onto the buildings (each layer is cached in wd).
gdf = hc.merge(
    wd, cadaster_codes=codes,
    neighborhood_layer=False, open_data_layers=False,
    use_CAT_files=True, CAT_files_rel_dir="cadaster/CAT_files",  # dwellings, areas per use
    social_ES_layer=True, social_ES_years=3,       # last 3 years of each INE indicator
    remote_sensing_layer=True,                     # summer NDVI + LST (latest summer)
    remote_sensing_lst_fusion=True,                # + LST models: overpass, afternoon, evening, night
    weather_layer=True, weather_years=3,           # last 3 complete years of climate
    outdoor_comfort_layer=True,                    # pedestrian Tmrt / UTCI (~2 h for Barcelona)
    outdoor_comfort_kwargs=greenshadow,
)

# 3. Aggregate and export: GeoPackage + QGIS project, one layer per aggregation:
#    "buildings", square grids "grid_<size>m" / "grid_<size>km", H3 hexagons
#    "h3_<size>m" (resolution closest to that size) or "h3_r<resolution>".
#    With the pedestrian heat stress, its rasters (2 m), greenshadow's terrain
#    and sky view factor, the weather and the settings go to
#    {wd}/aggregations/{codes}/outdoor_comfort/ and into the project.
hc.aggregation.export_merged(gdf, wd, aggregations=["buildings", "grid_100m", "h3_100m"])
