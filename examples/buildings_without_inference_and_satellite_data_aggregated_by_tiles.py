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
   least one municipality. The Barcelona box (``first``) is the first group.
   The groups are kept in ``{wd}/aggregations/{name}_groups.json``.
2. Each group, in that order: when its estimated peak exceeds 80 % of the RAM
   available as it starts (other programs' memory left out), it is split
   again to fit (``utils.fit_group_to_memory``; the part holding ``priority``,
   Barcelona, first) and the parts replace it in the list. It then goes through
   ``hc.merge_bounding_box`` and ``export_merged`` (its own GeoPackage, QGIS
   project and satellite raster in ``{wd}/aggregations/{group}/``), and its
   merged frame is saved there (``{group}_merged.pkl``). A group is done when
   its ``{group}.done`` holds the settings of this run (``merge_kwargs`` and
   ``aggregations``; with its estimated and measured peak memory): it is
   skipped when the script is run again, so an interrupted run resumes, and
   redone when the settings change (e.g. more years).
3. ``hc.aggregation.export_tiles`` aggregates the buildings of every group
   together (the cells on the groups' borders hold all their buildings),
   combines their satellite statistics and weather stations, and writes
   ``{wd}/aggregations/{name}/{name}.gpkg`` and ``.qgz``.

The climate and the socioeconomic indicators cover the last 10 years (an
output column per year; the QGIS maps step through them with the temporal
controller, from 1 January 10 years back to 1 January of the last complete
year: 2016-2025 in 2026).

Each group is modelled on its own (satellite models, urban heat island, station
correction with the stations within 10 km of it), so values can step slightly
across a group border. A group takes up to ~1 h and ~45 GB of memory the first
time; all of Catalonia, ~15-20 h.

Needs what ``..._from_boundary_box.py`` needs, with the CAT files of every
province.
"""
import json
import os

import hypercadaster_ES as hc
from hypercadaster_ES import utils
from hypercadaster_ES.mergers import get_census_gdf

wd = "/mnt/data2/hypercadaster_ES"          # working directory: downloads, caches, outputs
name = "catalonia"                          # the merged output
provinces = ["08", "17", "25", "43"]        # INE province codes: Barcelona, Girona, Lleida, Tarragona
first = [1.9, 41.2, 2.6, 41.6]              # a box run on its own first (its caches are reused)
priority = ["08019"]                        # INE codes whose group runs first (Barcelona)
max_memory_gb = "auto"                      # per group: 80 % of MemoryMax / RAM, or GB
aggregations = ["buildings", "grid_100m", "h3_100m"]
merge_kwargs = dict(
    use_CAT_files=True, CAT_files_rel_dir="cadaster/CAT_files",  # dwellings, areas per use
    social_ES_layer=True, social_ES_years=10,      # last 10 years of each INE indicator
    remote_sensing_layer=True,                     # summer NDVI + LST (latest summer)
    remote_sensing_lst_fusion=True,                # + LST models: overpass, afternoon, evening, night
    weather_layer=True, weather_years=10,          # last 10 complete years of climate
)

# 1. The groups (planned once; the parts of a group split later replace it).
census = get_census_gdf(utils.census_tracts_dir_(wd), year=2022, crs="EPSG:4326")
ine = sorted({str(c) for c in census["ine_municipality_code"] if str(c)[:2] in provinces})
cad = dict(zip(ine, utils.ine_to_cadaster_codes(ine)))
counts = utils.cat_building_counts(f"{wd}/cadaster/CAT_files", cad.values())
weights = {k: counts.get(str(cad[k]), 0) for k in ine}
os.makedirs(f"{wd}/aggregations", exist_ok=True)
plan_path = f"{wd}/aggregations/{name}_groups.json"
if os.path.exists(plan_path):
    with open(plan_path) as f:
        groups = [(g["bbox"], g["codes"]) for g in json.load(f)]
else:
    head = [c for c in utils.get_ine_codes_from_bounding_box(wd, first) if c in set(ine)]
    groups = [(first, head)] + utils.split_municipalities(
        wd, [c for c in ine if c not in set(head)], weights=weights, max_memory_gb=max_memory_gb)
groups.sort(key=lambda g: not set(priority).intersection(g[1]))   # stable: the rest keep their order


def save_plan():
    with open(plan_path, "w") as f:
        json.dump([{"bbox": [float(v) for v in b], "codes": c} for b, c in groups], f, indent=1)


save_plan()
utils.log_step(f"{len(ine)} municipalities, ~{sum(weights.values())} buildings: "
               f"{len(groups)} groups")

# 2. Each group: fit it to the memory free now, merge, export, keep its frame.
settings = {"merge_kwargs": merge_kwargs, "aggregations": aggregations}
i = 0
while i < len(groups):
    bbox, codes = groups[i]
    tile = hc.remote_sensing.bbox_name(bbox)
    out_dir = f"{wd}/aggregations/{tile}"
    done = f"{out_dir}/{tile}.done"
    if utils.run_marker_matches(done, settings):
        utils.log_step(f"Group {i + 1}/{len(groups)} {tile}: done")
        i += 1
        continue
    n = sum(weights.get(c, 0) for c in codes)
    # Over the municipalities' outline, which merge_bounding_box widens the box to.
    est = utils.bbox_memory_gb(utils.municipalities_bbox(wd, codes), n)
    parts = utils.fit_group_to_memory(wd, codes, weights, est, priority=priority)
    if parts:
        groups[i:i + 1] = parts
        save_plan()
        continue
    utils.log_step(f"Group {i + 1}/{len(groups)} {tile}: {len(codes)} municipalities, "
                   f"~{n} buildings, estimated peak {est:.0f} GB "
                   f"({utils.memory_budget_gb(available=True):.0f} GB free)")
    with utils.peak_memory() as pm:
        gdf = hc.merge_bounding_box(wd, bbox, ine_codes=codes, **merge_kwargs)
        hc.aggregation.export_merged(gdf, wd, bbox=bbox, aggregations=aggregations)
        gdf.to_pickle(f"{out_dir}/{tile}_merged.pkl", compression="gzip")
        del gdf
    if pm.gb is not None:
        utils.log_detail(f"Group {i + 1}: peak memory {pm.gb:.1f} GB (estimated {est:.0f} GB)")
    utils.write_run_marker(done, settings, buildings=n, estimated_peak_gb=round(est, 1),
                           peak_gb=None if pm.gb is None else round(pm.gb, 1))
    i += 1

# 3. One output for the whole.
hc.aggregation.export_tiles(wd, [hc.remote_sensing.bbox_name(b) for b, _ in groups], name,
                            aggregations=aggregations)
