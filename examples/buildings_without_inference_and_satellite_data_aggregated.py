#!/usr/bin/env python3
"""
Buildings without inference + satellite NDVI / LST, aggregated to a 100 m grid
and H3 hexagons, exported as a GeoPackage and a ready-to-open QGIS project.

Steps:
1. Download and merge the cadastral, census, postal-code, elevation,
   socioeconomic (social_ES), climate (ERA5-Land degree days and heat-stress
   counts: heatwave days, tropical nights, heat-index bands) and satellite
   layers of a municipality, with the
   (memory-intensive) building-parts inference disabled. The satellite layer
   (``remote_sensing_layer=True``) caches one 10 m NDVI + LST raster per
   municipality under ``{wd}/remote_sensing`` (summer median; needs greenshadow:
   ``pip install 'hypercadaster_ES[remote_sensing,aggregation]'``). The LST
   model (``remote_sensing_lst_model``) predicts the overpass-time LST of the
   season, its heatwave days and its hottest day from ERA5-Land, and the MODIS
   fusion (``remote_sensing_lst_fusion``) the afternoon, evening and night LST.
2. Aggregate onto the grids set in ``aggregation_config.yaml`` (default: the
   packaged ``hypercadaster_ES/aggregation_config.yaml``; copy it and point
   ``aggregation_config`` to your copy to tune it). Columns listed there that
   the merged frame lacks are skipped and not stored. NDVI and LST per cell come
   from the raster's pixels, after interpolating the pixels without a clear
   observation, so cells without buildings (fields, parks) get values too.
3. Write ``{out_dir}/{name}.gpkg`` (layers ``grid_100m``, ``h3_r10`` and the
   ``aggregation_columns`` provenance table), the interpolated satellite raster
   and ``{out_dir}/{name}.qgz``, a styled QGIS project (one map per configured
   variable, OpenStreetMap basemap). The project is built with QGIS's own Python
   (``python3`` with PyQGIS, or ``HC_QGIS_PYTHON``); paths are relative, so the
   folder can be moved.

Author: hypercadaster_ES examples
"""

import os

import pandas as pd
import shapely

import hypercadaster_ES as hc
from hypercadaster_ES import aggregation, remote_sensing

# ----------------------------------------------------------------- settings
wd = "/mnt/data2/hypercadaster_ES"          # working directory (downloads + caches)
cadaster_codes = ["25095"]                  # municipality(ies) by cadaster code
name = "_".join(cadaster_codes)             # base name of the outputs
out_dir = f"{wd}/aggregations/{name}"       # GeoPackage + QGIS project folder
aggregation_config = None                   # None = packaged aggregation_config.yaml

# Merge layers (inference disabled)
neighborhood_layer = False         # Barcelona-only; must be False elsewhere
open_data_layers = False           # Barcelona-only; must be False elsewhere
postal_code_layer = True
census_layer = True                # census tracts (needed by the social layer)
elevations_layer = True
use_CAT_files = True               # CAT files: uses per floor area, dwellings
CAT_files_rel_dir = "cadaster/CAT_files"
social_ES_layer = True             # INE socioeconomic indicators (so__*)
social_ES_years = 1                # most recent year of each indicator
weather_layer = True               # ERA5-Land climate + heat stress (we__*; needs ~/.cdsapirc)
weather_years = 1                  # most recent complete year(s)
remote_sensing_layer = True        # satellite NDVI + LST (rs__* + cached raster)
remote_sensing_year = None         # None = latest published summer
remote_sensing_months = (6, 8)     # June-August median
remote_sensing_lst_model = True    # per-pixel LST model at the Landsat overpass, ERA5-Land driven
remote_sensing_lst_model_years = 5 # training years (all clear Landsat dates, all seasons)
remote_sensing_lst_fusion = True   # afternoon / evening / night LST from MODIS, sharpened to 10 m
force_update = False               # re-merge (and re-download the satellite data)

merged_path = f"{out_dir}/{name}_merged.pkl"

# ----------------------------------------------------------------- 1. merge
if not os.path.exists(merged_path) or force_update:
    hc.download(
        wd=wd,
        cadaster_codes=cadaster_codes,
        neighborhood_layer=neighborhood_layer,
        open_data_layers=open_data_layers,
    )
    gdf = hc.merge(
        wd=wd,
        cadaster_codes=cadaster_codes,
        neighborhood_layer=neighborhood_layer,
        open_data_layers=open_data_layers,
        postal_code_layer=postal_code_layer,
        census_layer=census_layer,
        elevations_layer=elevations_layer,
        building_parts_inference=False,
        use_CAT_files=use_CAT_files,
        CAT_files_rel_dir=CAT_files_rel_dir,
        social_ES_layer=social_ES_layer,
        social_ES_years=social_ES_years,
        weather_layer=weather_layer,
        weather_years=weather_years,
        remote_sensing_layer=remote_sensing_layer,
        remote_sensing_year=remote_sensing_year,
        remote_sensing_months=remote_sensing_months,
        remote_sensing_lst_model=remote_sensing_lst_model,
        remote_sensing_lst_model_years=remote_sensing_lst_model_years,
        remote_sensing_lst_fusion=remote_sensing_lst_fusion,
        force_update=force_update,
    )
    os.makedirs(out_dir, exist_ok=True)
    gdf.to_pickle(merged_path, compression="gzip")
else:
    gdf = pd.read_pickle(merged_path, compression="gzip")
    hc.utils.log_step(f"Read {len(gdf)} merged buildings from {merged_path}")

# ----------------------------------------------------------------- 2-3. aggregate + export
# The satellite rasters the merge cached (one per municipality); missing ones
# (e.g. greenshadow not installed) just leave the satellite columns out.
year = remote_sensing.resolve_year(remote_sensing_year, remote_sensing_months)
rasters = [remote_sensing.surface_indicators_path(hc.utils.remote_sensing_dir_(wd), code,
                                                  year, remote_sensing_months)
           for code in cadaster_codes]

# LST model and MODIS fusion products (same grid as the rasters), when they ran.
model_rasters = [r.replace(".tif", f"_{kind}.tif") for r in rasters
                 for kind in ("lstmodel", "lstfusion")]

# The municipalities' extent (cadastral zoning): cells without buildings inside
# it get 0 dwellings / residents..., cells outside it (neighbours' land) NULL.
areas = [hc.utils.municipality_area(hc.utils.cadaster_dir_(wd), code, gdf.crs)
         for code in cadaster_codes]
areas = [a for a in areas if a is not None]
area = shapely.union_all(areas) if areas else None

result = aggregation.aggregate_and_export(
    gdf,
    out_dir=out_dir,
    name=name,
    config=aggregation_config,
    rasters=rasters,
    extra_rasters=model_rasters,
    area=area,
    satellite_label=f"months {remote_sensing_months[0]}-{remote_sensing_months[1]} of {year}",
)

hc.utils.log_step("Outputs")
hc.utils.log_detail(f"GeoPackage:    {result['gpkg']}")
hc.utils.log_detail(f"QGIS project:  {result['qgis'] or 'not written (no PyQGIS found)'}")
hc.utils.log_detail(f"Satellite:     {result['raster'] or 'no raster'}")
for layer_name, layer in result["layers"].items():
    hc.utils.log_detail(f"{layer_name}: {len(layer)} cells, "
                        f"{len(layer.columns) - 2} variables")
hc.utils.log_detail(f"{len(result['skipped'])} config entries skipped "
                    "(see the aggregation_columns table)")
