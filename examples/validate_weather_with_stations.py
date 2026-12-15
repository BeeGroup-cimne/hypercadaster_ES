#!/usr/bin/env python3
"""
Validate the climate layer against weather stations.

For every station of the provinces below with a whole year of daily maximum and
minimum temperature, the indicators a station reports (mean daily max / min,
annual extremes, tropical nights, frost and hot days) are compared with what the
climate layer gives at its position for the same year, adding the corrections
one at a time: ERA5-Land alone, + elevation, + distance to the sea, + urban heat
island (where the aggregation of ``..._from_boundary_box.py`` has its night LST
and buildings), + the station correction, cross-validated (each station modelled
without itself) and in-sample. See docs/microclimate.md §6-§7.

Two station networks (``source``):

- ``"xema"``: the ~190 automatic stations of the Servei Meteorològic de
  Catalunya, from the Generalitat's open data portal (no key; Catalonia only);
- ``"aemet"``: AEMET OpenData, all of Spain; needs an API key (free,
  https://opendata.aemet.es/centrodedescargas/altaUsuario) in the
  ``AEMET_API_KEY`` environment variable.

Both together (``["xema", "aemet"]``): every station of either is scored and the
station correction uses both; in the cross-validation, a station's twin of the
other network (within 1 km) is left out with it.

Needs the ERA5-Land / DEM / census caches of a previous run in ``wd`` (missing
ERA5-Land tiles are downloaded).
"""
import geopandas as gpd
import hypercadaster_ES as hc
from hypercadaster_ES import validation

wd = "/mnt/data2/hypercadaster_ES"
source = ["xema", "aemet"]                     # "xema" (Catalonia, no key), "aemet" or both
year = 2025                                    # the year of the aggregation's we__* columns
provinces = ["BARCELONA", "GIRONA", "LLEIDA", "TARRAGONA"]
name = "bbox_1p9_41p2_2p6_41p6"               # the aggregation with night LST and buildings

stations = validation.station_inventory(wd, source)
stations = stations[stations["provincia"].isin(provinces)]
buildings = gpd.read_file(f"{wd}/aggregations/{name}/{name}.gpkg", layer="buildings",
                          columns=["building_reference"]).geometry

table = validation.validate_weather(
    wd, year, stations, source=source,
    lst_rasters=hc.remote_sensing.lst_fusion_paths(hc.utils.remote_sensing_dir_(wd), name=name),
    lst_footprints=buildings)
sources = [source] if isinstance(source, str) else source
table.to_csv(f"{wd}/weather/validation_{'_'.join(sources)}_{year}.csv", index=False)
print(validation.validation_summary(table).round(2).to_string(index=False))
for s in sources if len(sources) > 1 else []:
    print(f"\n{s} stations")
    print(validation.validation_summary(table[table["source"] == s]).round(2).to_string(index=False))
