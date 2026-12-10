#!/usr/bin/env python3
"""
Buildings without inference + satellite NDVI / LST, LST models and climate for
every municipality of a bounding box, aggregated to a 100 m grid, H3 hexagons
and the buildings themselves, exported as a GeoPackage and a QGIS project.

The bounding-box version of
``buildings_without_inference_and_satellite_data_aggregated.py`` (see it for the
layers and the outputs). Default box: the Barcelona metropolitan area,
``[1.9, 41.2, 2.6, 41.6]`` (93 municipalities).

Steps:
1. Discover the municipalities touching the box, widen the box to their whole
   outline (``utils.municipalities_bbox``: the weather and satellite extent),
   and merge them in batches
   (Barcelona alone: it is the memory-hungry one), each batch cached as a
   pickle so an interrupted run resumes where it stopped. The climate uses the
   ERA5-Land grid over the widened box (``weather_bbox``).
2. Gather the batches and join the satellite layer **once**, over the widened box
   (``join_remote_sensing(bbox=...)``): one NDVI / LST raster, one LST model and
   one MODIS day/night fusion, continuous across municipal borders.
3. Aggregate onto the grids of ``aggregation_config.yaml`` and export, clipped
   to the municipalities' outline (cadastral zoning).

Needs ``pip install 'hypercadaster_ES[remote_sensing,aggregation]'``, CDS
credentials (``~/.cdsapirc``) and the CAT files of the province.

Author: hypercadaster_ES examples
"""

import os
import time

import pandas as pd
import shapely

import hypercadaster_ES as hc
from hypercadaster_ES import aggregation, remote_sensing

# ----------------------------------------------------------------- settings
wd = "/mnt/data2/hypercadaster_ES"          # working directory (downloads + caches)
bbox = [1.9, 41.2, 2.6, 41.6]               # [min_lon, min_lat, max_lon, max_lat]
name = "bbox_" + "_".join(f"{v:g}" for v in bbox).replace(".", "p")
out_dir = f"{wd}/aggregations/{name}"       # GeoPackage + QGIS project folder
batch_dir = f"{out_dir}/batches"            # one merged pickle per batch (resume)
aggregation_config = None                   # None = packaged aggregation_config.yaml
BATCH_SIZE = 10                             # municipalities per merge() call
ALONE = {"08900"}                           # merged on their own (Barcelona)

merge_kwargs = dict(
    neighborhood_layer=False,       # Barcelona-only layers: off for a mixed box
    open_data_layers=False,
    postal_code_layer=True,
    census_layer=True,              # census tracts (needed by the social layer)
    elevations_layer=True,
    building_parts_inference=False,
    use_CAT_files=True,             # CAT files: uses per floor area, dwellings
    CAT_files_rel_dir="cadaster/CAT_files",
    social_ES_layer=True,           # INE socioeconomic indicators (so__*)
    social_ES_years=1,
    weather_layer=True,             # ERA5-Land climate + heat stress (we__*)
    weather_years=1,
    remote_sensing_layer=False,     # joined once at the end, over the box
)
remote_sensing_year = None          # None = latest published summer
remote_sensing_months = (6, 8)      # June-August
remote_sensing_lst_model = True     # overpass LST model (ERA5-Land driven)
remote_sensing_lst_fusion = True    # afternoon / evening / night LST from MODIS
remote_sensing_lst_model_years = 5
force_update = False

merged_path = f"{out_dir}/{name}_merged.pkl"
os.makedirs(batch_dir, exist_ok=True)
t0 = time.time()

# ----------------------------------------------------------------- 1. municipalities
ine_codes = hc.utils.get_ine_codes_from_bounding_box(wd, bbox)
cadaster_codes = hc.utils.ine_to_cadaster_codes(ine_codes)
# Every municipality touching the box, whole: the box grows to their outline.
full_bbox = hc.utils.municipalities_bbox(wd, ine_codes)
merge_kwargs["weather_bbox"] = full_bbox        # one ERA5-Land grid for all of them
hc.utils.log_step(f"{len(cadaster_codes)} municipalities touching {bbox}; "
                  f"their outline spans {full_bbox}")

if not os.path.exists(merged_path) or force_update:
    # ------------------------------------------------------------- 2. batched merges
    pairs = list(zip(cadaster_codes, ine_codes))
    batches = [[p] for p in pairs if p[0] in ALONE]
    rest = [p for p in pairs if p[0] not in ALONE]
    batches += [rest[i:i + BATCH_SIZE] for i in range(0, len(rest), BATCH_SIZE)]
    frames = []
    for i, batch in enumerate(batches, start=1):
        codes = [c for c, _ in batch]
        path = f"{batch_dir}/batch_{'_'.join(codes)}.pkl"
        if os.path.exists(path) and not force_update:
            frames.append(pd.read_pickle(path, compression="gzip"))
            hc.utils.log_step(f"Batch {i}/{len(batches)} {codes}: cached ({len(frames[-1])} rows)")
            continue
        hc.utils.log_step(f"Batch {i}/{len(batches)} {codes} ({time.time() - t0:.0f} s)")
        hc.download(wd=wd, cadaster_codes=codes, neighborhood_layer=False, open_data_layers=False)
        gdf = hc.merge(wd=wd, cadaster_codes=codes, ine_codes=[n for _, n in batch],
                       force_update=force_update, **merge_kwargs)
        gdf.to_pickle(path, compression="gzip")
        frames.append(gdf)
    gdf = pd.concat(frames, ignore_index=True)
    del frames

    # ------------------------------------------------------------- 3. satellite, once
    gdf = remote_sensing.join_remote_sensing(
        gdf, hc.utils.remote_sensing_dir_(wd), year=remote_sensing_year,
        months=remote_sensing_months, bbox=full_bbox, name=name,
        lst_model=remote_sensing_lst_model, lst_model_years=remote_sensing_lst_model_years,
        lst_fusion=remote_sensing_lst_fusion, era5_dir=hc.utils.weather_era5_dir_(wd),
        cadaster_dir=hc.utils.cadaster_dir_(wd), update=force_update)
    gdf.to_pickle(merged_path, compression="gzip")
else:
    gdf = pd.read_pickle(merged_path, compression="gzip")
    hc.utils.log_step(f"Read {len(gdf)} merged buildings from {merged_path}")

# ----------------------------------------------------------------- 4. aggregate + export
year = remote_sensing.resolve_year(remote_sensing_year, remote_sensing_months)
raster = remote_sensing.surface_indicators_path(hc.utils.remote_sensing_dir_(wd), name,
                                                year, remote_sensing_months)
areas = [hc.utils.municipality_area(hc.utils.cadaster_dir_(wd), c, gdf.crs) for c in cadaster_codes]
areas = [a for a in areas if a is not None]
result = aggregation.aggregate_and_export(
    gdf, out_dir=out_dir, name=name, config=aggregation_config, rasters=[raster],
    extra_rasters=[raster.replace(".tif", f"_{k}.tif") for k in ("lstmodel", "lstfusion")],
    satellite_label=f"months {remote_sensing_months[0]}-{remote_sensing_months[1]} of {year}",
    area=shapely.union_all(areas) if areas else None)

hc.utils.log_step(f"Outputs ({(time.time() - t0) / 60:.0f} min)")
hc.utils.log_detail(f"GeoPackage:    {result['gpkg']}")
hc.utils.log_detail(f"QGIS project:  {result['qgis'] or 'not written (no PyQGIS found)'}")
for layer_name, layer in result["layers"].items():
    hc.utils.log_detail(f"{layer_name}: {len(layer)} cells, {len(layer.columns) - 2} variables")
