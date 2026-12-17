#!/usr/bin/env python3
"""
An area too large for one run (default: all of Catalonia, ~950 municipalities,
~1.6 M buildings): the same as
``buildings_without_inference_and_satellite_data_aggregated_from_boundary_box.py``
for groups of neighbouring municipalities, then one GeoPackage and QGIS project
for the whole.

1. The municipalities of ``provinces`` are split into groups of neighbours
   that fit in the computer's memory (``utils.split_municipalities``):
   ``max_memory_gb`` (default: 80 % of what the process may use, its systemd
   ``MemoryMax`` or the RAM) against each group's estimated peak, from its
   buildings (counted from the CAT files) and its outline's area (the 10 m
   satellite composite covers it whole; ``utils.MEMORY_MODEL``). A group is at
   least one municipality. The Barcelona box itself (its caches) is the first.
   Each group logs its estimated and measured peak.
2. Each group goes through ``hc.merge_bounding_box`` and ``export_merged``
   (its own GeoPackage, QGIS project and satellite raster in
   ``{wd}/aggregations/{group}/``), and its merged frame is saved there
   (``{group}_merged.pkl``). A finished group is skipped when the script is run
   again, so an interrupted run resumes.
3. ``hc.aggregation.export_tiles`` aggregates the buildings of every group
   together (the cells on the groups' borders hold all their buildings),
   combines their satellite statistics and weather stations, and writes
   ``{wd}/aggregations/{name}/{name}.gpkg`` and ``.qgz``.

The climate and the socioeconomic indicators cover the last 3 years (an
output column per year; the QGIS maps step through them with the temporal
controller).

Each group is modelled on its own (satellite models, urban heat island, station
correction with the stations within 10 km of it), so values can step slightly
across a group border. A group takes up to ~1 h and ~45 GB of memory the first
time; all of Catalonia, ~15-20 h.

Needs what ``..._from_boundary_box.py`` needs, with the CAT files of every
province.
"""
import os

import hypercadaster_ES as hc
from hypercadaster_ES import utils
from hypercadaster_ES.mergers import get_census_gdf

wd = "/mnt/data2/hypercadaster_ES"          # working directory: downloads, caches, outputs
name = "catalonia"                          # the merged output
provinces = ["08", "17", "25", "43"]        # INE province codes: Barcelona, Girona, Lleida, Tarragona
first = [1.9, 41.2, 2.6, 41.6]              # a box run on its own first (its caches are reused)
max_memory_gb = "auto"                      # per group: 80 % of MemoryMax / RAM, or GB
aggregations = ["buildings", "grid_100m", "h3_100m"]
merge_kwargs = dict(
    use_CAT_files=True, CAT_files_rel_dir="cadaster/CAT_files",  # dwellings, areas per use
    social_ES_layer=True, social_ES_years=3,       # last 3 years of each INE indicator
    remote_sensing_layer=True,                     # summer NDVI + LST (latest summer)
    remote_sensing_lst_fusion=True,                # + LST models: overpass, afternoon, evening, night
    weather_layer=True, weather_years=3,           # last 3 complete years of climate
)

# 1. The groups.
census = get_census_gdf(utils.census_tracts_dir_(wd), year=2022, crs="EPSG:4326")
ine = sorted({str(c) for c in census["ine_municipality_code"] if str(c)[:2] in provinces})
cad = dict(zip(ine, utils.ine_to_cadaster_codes(ine)))
counts = utils.cat_building_counts(f"{wd}/cadaster/CAT_files", cad.values())
weights = {k: counts.get(str(cad[k]), 0) for k in ine}
head = [c for c in utils.get_ine_codes_from_bounding_box(wd, first) if c in set(ine)]
groups = [(first, None)] + utils.split_municipalities(
    wd, [c for c in ine if c not in set(head)], weights=weights, max_memory_gb=max_memory_gb)
utils.log_step(f"{len(ine)} municipalities, ~{sum(weights.values())} buildings: "
               f"{len(groups)} groups")

# 2. Each group: merge, export, keep its frame.
tiles = []
for i, (bbox, codes) in enumerate(groups, start=1):
    tile = hc.remote_sensing.bbox_name(bbox)
    tiles.append(tile)
    out_dir = f"{wd}/aggregations/{tile}"
    done = f"{out_dir}/{tile}.done"
    if os.path.exists(done):
        utils.log_step(f"Group {i}/{len(groups)} {tile}: done")
        continue
    n = sum(weights.get(c, 0) for c in (codes or head))
    est = utils.bbox_memory_gb(bbox, n)
    utils.log_step(f"Group {i}/{len(groups)} {tile}: "
                   + (f"{len(codes)} municipalities" if codes else f"the box {bbox}")
                   + f", ~{n} buildings, estimated peak {est:.0f} GB")
    with utils.peak_memory() as pm:
        gdf = hc.merge_bounding_box(wd, bbox, ine_codes=codes, **merge_kwargs)
        hc.aggregation.export_merged(gdf, wd, bbox=bbox, aggregations=aggregations)
        gdf.to_pickle(f"{out_dir}/{tile}_merged.pkl", compression="gzip")
        del gdf
    if pm.gb is not None:
        utils.log_detail(f"Group {i}: peak memory {pm.gb:.1f} GB (estimated {est:.0f} GB)")
    open(done, "w").close()

# 3. One output for the whole.
hc.aggregation.export_tiles(wd, tiles, name, aggregations=aggregations)
