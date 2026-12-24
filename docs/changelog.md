# Changelog & Version History

All notable changes to hypercadaster_ES will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.10.0] - 2026-12-24

### 🧮 All of Catalonia exported within the memory

- `aggregate_and_export` no longer copies a region's cell layers whole: all
  of Catalonia (1.67 M buildings; 3.22 M cells of 100 m and 2.22 M H3
  hexagons with ~340 columns each, most without buildings) went over the
  52 GB of its run while filling and writing its cells. The buildings',
  satellite's and street's statistics are put side by side one column at a
  time (`_cell_layer`: the cells and values of their join), GeoDataFrame no
  longer gathers the columns into one block (`copy=False`), each map group's
  GeoPackage is written from views of its columns (copying only the rows it
  keeps), the zoomed-out cells are averaged from the columns as they are,
  the legends sample each map as it comes, and the buildings' frame is
  copied once. Catalonia now peaks at 44 GB (34 GB held: its buildings and
  both cell layers); a two-group export gives identical GeoPackages and
  class breaks.

### 🔎 LiDAR tiles whose buildings are not buildings, found and left out

- New `hc.lidar_check` (`check_terrain`, `lidar_tiles`): a LiDAR delivery is
  classified tile by tile, and a tile can come out wrong as a whole
  (Barcelona's ICGC 431582 and 433584 have their roofs as "high vegetation",
  so greenshadow's DSM with no vegetation has no buildings there). Each tile
  of a terrain is checked by its building footprints (where they stand over
  2.5 m with no vegetation: under 15 % of their area, defective) or, without
  footprints, by its edges (the neighbour's buildings lost across the edge
  while the surface still stands and the roofs go on, labelled otherwise).
  Any country and tiling: on greenshadow's pilots it finds Pradamano's FVG
  tile D4602013295 (farm buildings as "low vegetation") and nothing in
  Alcórrego e Maranhão or Ervedal (DGT).
- `outdoor_comfort_for_area(lidar_check=True)`: the municipality's tiles are
  checked against its Catastro footprints (`lidar_check.gpkg`, kept and
  redone when the terrain or footprints change); the defective ones are left
  out (no pedestrian, no sky view factor: NaN) with a warning, listed in the
  settings (`lidar_defects`); when only they change, only the heat-stress
  tiles touching them are computed again. The package keeps
  `lidar_check.gpkg` and the project outlines them in red in the "LiDAR
  terrain" group (raster groups take vector layers: `vector`, `subset`,
  style `outline`).
- The heat stress and the sky view factor are computed again, every tile,
  when greenshadow makes its terrain again (the rasters' dates and sizes in
  the settings, `terrain_files`): greenshadow (after 1.4.0) now rebuilds such
  a tile's buildings from the footprints, and Barcelona's two pass the check
  (97 % and 93 % of their footprints standing). The package links a raster
  made again anew, its old overviews and statistics dropped.

### 🏔️ The LiDAR terrain drawn as greenshadow draws it

- The "LiDAR terrain" group of a municipality's QGIS project: the DEM, DSM and
  DSM without vegetation in metres on a continuous hypsometric ramp (their
  2nd–98th percentiles, held at the end colours beyond), each with a
  multidirectional relief to multiply over it, and the LiDAR classes by name
  and colour (the classes present, read densely so a bridge counts); the group
  is no longer one map at a time. Raster groups take `style` (`elevation`,
  `relief`, `lidar_class`) and `exclusive` (`aggregate_and_export(raster_groups=)`).

## [1.9.0] - 2026-12-23

### 🌳 Pedestrian heat stress: greenshadow's terrain, by municipality, in the aggregations

- The LiDAR terrain is **greenshadow's own run** of the municipality, in
  greenshadow's working directory (`outdoor_comfort.greenshadow_terrain`,
  `_greenshadow_terrain.py`): its DSM, DEM and classes of
  `{greenshadow_wd}/results/Spain/{name}`, with its settings (0.5 m) and under
  its Python, made once and reused by
  either (`greenshadow_wd` / `$HC_GREENSHADOW_WD`, `greenshadow_python` /
  `$HC_GREENSHADOW_PYTHON`). Replaces `lidar_terrain`.
- **Sky view factor at the pedestrian's height** (`outdoor_comfort.sky_view`,
  `sky_view_tile`; `outdoor_comfort_for_area(sky_view=True)`): from 1.5 m
  over the DEM at every 0.5 m pixel outside buildings, structures and water
  (NaN there), through the crowns (sky seen under them and through their
  leaves) and with no trees, 449 directions; its own tiles and settings
  (`sky_view_{year}_m..vrt`), resumed apart from the indicators'.
  greenshadow's surface SVF (a roof's, a crown's top) is no longer computed
  nor packaged. The ray-march is one numba function shared by `march_rays`
  and `sky_view`.
- **Rays on the GPU** when numba-cuda finds one (extra `outdoor_comfort_gpu`;
  `HC_CUDA=0` for the CPU): `march_rays` and `sky_view` have CUDA twins giving
  the CPU's values (within 0.003); Barcelona's 0.5 m sky view map in 5 min
  instead of ~3.5 h. The whole summer of a 2 m heat-stress tile runs on the
  GPU too (`_hourly_gpu`: one thread per point loops over the hours, Tmrt
  with and without trees, UTCI from pythermalcomfort's own polynomial
  compiled for it, the counts and daily maxima; only the indicators come
  back): a tile in ~4 s instead of 68 s (+ ~9 s compiling once per process),
  the same indicators. Without a GPU, `_hourly_cpu` (the previous loop,
  bit-identical), the vapour pressure once per hour. Tiles an interrupted run
  was writing (`*.tmp.tif`) are no longer taken into the mosaics.
- Pedestrians at **1.5 m over the DEM** (greenshadow's elevated height; was
  1.1 m); the trees **grown** from the LiDAR flight to the summer
  (greenshadow's `vegetation_growth`); building classes 6, 17, 76, 77. A
  municipality's tiles are computed again when these settings change
  (`settings_{year}_m..json`).
- `merge(outdoor_comfort_layer=True | "available")`: the `oc__{band}_{year}`
  columns on every building, **by municipality only** (`merge_bounding_box`
  leaves it out); `outdoor_comfort_year` (default the last complete year),
  `_months`, `_kwargs`.
- `export_merged` of a municipality finds it on its own: the cells from its
  10 m means (`outdoor_comfort.cell_raster`; `aggregate_and_export(street_rasters=...)`,
  config `outdoor_comfort: statistics`: `oc_{band}_mean`, `_p90`; no gap
  filling, NULL without street space), the buildings joined when they lack it,
  a "Pedestrian heat stress" group of 11 maps on the cells and the buildings
  sharing their legends, and **everything in the aggregation folder**
  (`aggregation.outdoor_comfort_package`, `{out_dir}/outdoor_comfort/{code}/`):
  the 2 m indicators (COG), their 10 m means, the 1.5 m sky view factor
  (COG), greenshadow's DEM, DSM and classes (hard links, with overviews), the
  weather and the settings, drawn
  in the project (`raster_groups=`).
- `outdoor_comfort.available_results`, `result_paths`, `join_available`.

### 🗺️ Buildings and weather stations draw the cells' heat and climate maps

- The Heat stress and Climate groups of the buildings and of the weather
  stations are now the cells' lists, in the same order and with the same
  titles (5 + 8 maps; they had 3 + 4 and 3 + 3): extreme-caution heat-index
  days, torrid nights, wind, humidity, precipitation and irradiation added on
  the buildings, the heat island and those on the stations. A test keeps the
  three lists equal.

### 📖 Aggregation indicators

- New [docs/aggregation-indicators.md](aggregation-indicators.md): every field
  of the aggregation output (grid / H3 cells, overview cells, buildings, weather
  stations, the satellite and pedestrian rasters) with its unit, source column,
  aggregation (the footprint-share weighting written out), what cells without
  buildings get, and the QGIS map that draws it. A test fails when the config
  gains an output the page does not describe.

### 📖 Heat in the city

- New [docs/heat-stress.md](heat-stress.md): the air, surface and pedestrian
  temperatures and which map shows each; the urban heat island (what it is,
  how it is added to the air, how to read its map); the pedestrian heat
  stress (Tmrt, UTCI and its classes, the method, the indicators, the check
  against Aribau and Balmes, how to use it, its limits).

## [1.8.0] - 2026-12-22

### 🌳 Pedestrian heat stress from the LiDAR (Tmrt and UTCI)

- New `hypercadaster_ES.outdoor_comfort`: the mean radiant temperature and
  UTCI a pedestrian feels in the street, at 1.1 m every 2 m, for the summer
  hours of a year. greenshadow builds the 1 m surface, ground and
  semi-transparent tree-crown models from the ICGC LiDAR (Catalonia,
  `lidar_terrain`); rays from each point (113 sky directions, the sun in 3°
  bins; `march_rays`, numba) give its sky, tree and wall view factors and the
  sun that reaches it through the leaves (Beer-Lambert by month). The
  radiation is SOLWEIG's six-direction scheme with its heated ground and walls
  (Lindberg et al. 2008, written here), the weather `weather.point_weather` at
  each 1 km tile's centre, the UTCI pythermalcomfort's.
- `outdoor_comfort_for_area(wd, cadaster_code, year, months=(6, 8))` writes a
  12-band raster per tile (sky and tree view factors, shade share, midday
  Tmrt and UTCI, daily maximum UTCI, hours and days of strong / very strong /
  extreme heat stress, and how much the trees lower Tmrt and UTCI) and a VRT
  of them; resumable, in parallel. `join_outdoor_comfort` gives each building
  `oc__{band}_{year}`: the mean of the street space within 20 m nearer to it
  than to any other building.
- Barcelona (154 tiles): 42 min on 6 workers after ~20 min of terrain. Tree-lined
  Aribau against bare Balmes at midday: −12.8 °C Tmrt and −3.1 °C UTCI at the
  median, in line with Segura-Barrero et al. (2026, Urban Climate 68:103086).
  The air temperature is not yet lowered by the trees or raised by the urban
  heat island in this layer. Extra: `pip install 'hypercadaster_ES[outdoor_comfort]'`.
- The current ICGC LiDAR tile index carries no `crs` and greenshadow ≤ 1.4.0
  then finds no tiles; it is reprojected on load until greenshadow handles it.

### 🧮 Groups fitted to the memory free now; Barcelona first

- `examples/..._aggregated_by_tiles.py`: before each group, its estimated peak
  is checked against 80 % of the RAM available then (other programs' memory
  left out) and the group split again when it does not fit
  (`utils.fit_group_to_memory`), the part holding a `priority` municipality
  (Barcelona) first. The groups are kept in `{wd}/aggregations/{name}_groups.json`,
  so a resumed run finds the parts. The estimate of the first box is over the
  municipalities' outline `merge_bounding_box` widens it to.
- A group is done only when its `{group}.done` holds the run's settings
  (`merge_kwargs`, `aggregations`; `utils.write_run_marker`,
  `run_marker_matches`) with its estimated and measured peak memory: the empty
  markers of a run with other settings (e.g. 3 years instead of 10) no longer
  skip a group.

### 🕰️ Temporal controller over the merge's years

- `merge` and `merge_bounding_box` keep the years their climate and
  socioeconomic layers cover in `gdf.attrs["temporal_range"]`
  (`aggregation.temporal_window`: to the last complete calendar year, as many
  years back as the longer of `weather_years` and `social_ES_years`, e.g.
  2016-2025 in 2026); the QGIS project steps through them (`temporal=` of
  `aggregate_and_export`, `export_merged`, `export_tiles` overrides; without
  them, the maps' years as before).
- The project's range ends on 1 January of the last year, the start of its
  step: ending on 31 December, QGIS added a step for the year after.

## [1.7.2] - 2026-12-17

### 🗂️ GeoPackages by layer and group of maps; maps fast zoomed out

- The aggregation writes one GeoPackage per layer and group of maps,
  `{name}_{layer}_{group}.gpkg` (grid, H3 and buildings x heat stress, climate,
  surface temperature, vegetation, building stock, population and income; the
  columns no map draws in `..._other.gpkg`), the stations in
  `{name}_weather_stations.gpkg`, the provenance in `{name}_columns.csv` and
  an index `{name}_files.json` (`geopackage: split: false`: one `{name}.gpkg`
  as before). Each holds the ids and its maps' columns of every year, so QGIS
  reads a narrow table instead of one with ~190 columns (all of Catalonia's
  100 m grid: 21 → 14 s a full redraw). `aggregation.read_output` joins a
  layer back; `output_files`, `output_columns`; `export_tiles` reads parts in
  either layout.
- Zoomed out beyond 1:150 000, each grid / H3 map is drawn from ~1 km cells
  (`aggregation.overview_layer`: 10 x 10 grid cells, H3's parent at resolution
  8), the mean of the cells they hold, on the same legend and years; from there
  in, from the cells themselves; one entry of the layer tree for both (`qgis:
  overview: {size_m: 1000, scale: 150000}`). All of Catalonia zoomed out: 0.2 s
  a redraw instead of 21 s; zoomed in to 1:100 000, 0.4 s.
- The building footprints are drawn from 1:100 000 in (`building_layer:
  max_scale`).

## [1.7.1] - 2026-12-17

### 🧮 Groups sized by the computer's memory

- `utils.split_municipalities(max_memory_gb="auto")`: groups of neighbouring
  municipalities whose estimated peak memory (`utils.MEMORY_MODEL`: a base, the
  buildings and the outline's area, which the 10 m satellite composite covers
  whole; `estimate_memory_gb`, `bbox_memory_gb`) fits 80 % of what the process
  may use (its cgroup's `MemoryMax`, e.g. a systemd unit's, or the RAM:
  `memory_limit_gb`, `memory_budget_gb`), never smaller than one municipality
  (one over the budget runs alone). The split is the same on every start, so a
  resumed run finds its groups. All of Catalonia: 19 groups for 52 GB, run
  in 15 h 24 min; the model is fitted to their measured peaks (27 - 44 GB,
  at most 4 GB above the estimate).
- `utils.peak_memory()`: the peak resident memory of a block (`VmHWM`, reset
  through `/proc/self/clear_refs`); the tiles example logs it per group with
  its estimate.
- Self-crossing Catastro footprints and zoning polygons are repaired
  (`utils.valid_geometries`) before the building-to-cell overlaps and the
  outlines of the area, the satellite search and the coastline are built; two
  of them stopped the all-Catalonia run.

### 🌬️ Wind, irradiance, rain and humidity aligned to the weather stations

- `station_factors` (new): per station and month, `obs / model` of the wind
  speed, GHI (XEMA's pyranometers) and precipitation, `obs − model` of the dew
  point; a field over the area (network median + the stations' anomalies,
  10 km, fading to the median; sensors beyond 4 robust SD left out), applied to
  each grid point's hours before the height, sea, city and daily station
  corrections (`join_weather(station_factors=True)`, the default with
  stations). Barcelona box 2025 (XEMA + AEMET), leave one station out:
  irradiance 3.7 → 2.0 %, dew point 0.8 → 0.4 K, rain 37 → 23 %, wind 29 → 28 %
  monthly error.
- Station daily means: `validation.xema_daily_means` (wind at 10 m, temperature,
  humidity, rain, irradiance, reduced on the portal), AEMET's `velmedia`; the
  current year's caches are refreshed after 3 days.
- The aggregation adds wind, humidity, rain and irradiation per cell, and the
  weather stations their observed and model − observed values.

### ⏱️ ERA5-Land hours and cache

- `averaged` rows are the hour ending at the stamp: temperatures
  `(x(T−1h)+x(T))/2` per grid point, the sun of the GHI split at T − 30 min
  (it was an hour after the GHI: no beam in the evening's last sunny hour,
  beam with the sun almost down). Precipitation of the last hour in mm.
- The ERA5-Land cache is keyed by mode (`..._{grid|ts}_{mode}.parquet`); a file
  of an older version is converted once (its mode told from the sun it stores).

### 📍 Corrected weather at points, coast anywhere, LST heatwave days

- `weather.point_weather(era5_dir, lat, lon, years, ...)`: the corrected hourly
  series at given points (elevation, sea, stations, monthly factors; city on
  request), the four grid points mixed hour by hour.
- `coastline(land=...)` / `join_weather(land=...)`: the coast from any land
  polygons, not only Spain's census tracts.
- One legend per indicator: the maps of an indicator share their classes on
  every layer that has it (grid, H3, the buildings through the cell output
  averaged from their column, the weather stations with their observed values
  next to the model's, the satellite bands through their cell means), computed
  over all their values (`aggregation.shared_legends`; a map's `legend:` key
  groups maps by hand, as the buildings' heatwave LST with the cells').
- QGIS's animation runs from 1 January of the first year every multi-year map
  has data to 31 December of the last one (`aggregation.temporal_range`; e.g.
  2023–2025 with the income atlas from 2021), not over every year any map has.
- The LST model's and the fusion's heatwave days are those of the corrected
  weather at the buildings' median position (`lst_model.heatwave_weather`,
  `join_remote_sensing(heatwave=...)`), as `we__heatwave_days_{year}`; products
  record `heatwave_source` and `heatwave_dates`, and older ones are made again.
  The covariates are read at the middle of each ERA5-Land hour.

## [1.7.0] - 2026-12-15

### 🕰️ Several years in the aggregation output, in QGIS's temporal controller

- `buildings: years: all` is the default: every year of a `{year}` column
  (`weather_years`, `social_ES_years`) gets its own output column, in the cells,
  the buildings layer (`building_layer: years`) and the weather stations.
- A map of a `{year}` column with several years is one QGIS layer drawn for the
  year of the temporal controller (a "redraw layer only" temporal layer whose
  expression reads `@map_start_time`; the latest year while the controller is
  off), its classes over all the years; the project's time range spans them, a
  year per step. `qgis: temporal: false` keeps the latest year only.
- `derived` columns with `{year}` in the name are computed per year
  (`estimated_foreign_residents_{year}`).
- The examples merge the last 3 years of climate and socioeconomic indicators.

### 🗂️ Maps grouped by type

- A map's `group` puts it in a subgroup of its tessellation in the QGIS project
  (heat stress, climate, surface temperature, vegetation, building stock,
  population and income; the stations: model vs observed, station correction),
  one map of the whole group at a time.
- Heatwave days and hazardous heat-index days are mapped on the buildings and
  the weather stations too (the cells had them); the cells add extreme-caution
  heat-index days and torrid nights.

### 🏔️ DEM without Copernicus dataspace credentials

- `download_DEM_raster` falls back to the same Copernicus GLO-30 DEM on the AWS
  Registry of Open Data (no login) when the dataspace refuses the request (no
  credentials, an exhausted quota: HTTP 401/403); the tiles agree within 1 m.

### 📍 Weather stations in the aggregation output

- The QGIS export has a `weather_stations` point layer (and a labelled
  "Weather stations" group of maps on top of the project): every station the
  climate was aligned to, with the climate outputs of the cells under the same
  names (the layer's values where the station stands, modelled as a building at
  its own height) and, for what a station measures (mean daily max / min,
  annual extremes, tropical nights, frost and hot days), `model_*`, `obs_*` and
  `err_*` (model − observed), plus its remaining offset
  (`station_offset_max/min_{year}`). Config section `weather_stations` (maps of
  the differences centred on 0, `symmetric: true`, diverging `rdbu` ramp).
- `merge` / `merge_bounding_box` model the stations after the climate join
  (`validation.station_layer`, `weather_station_layer=True`) and keep them in
  `gdf.attrs["weather_stations"]`; `join_weather` records the stations each
  year was aligned to (`attrs["weather_stations_used"]`).

### 🗺️ Areas too large for one run

- `merge_bounding_box(..., ine_codes=[...])` takes a given list of
  municipalities instead of those touching the box.
- `utils.split_municipalities`: groups of neighbouring municipalities no larger
  than a building count (`utils.cat_building_counts`, from the CAT files) and
  an outline.
- `aggregation.export_tiles`: one GeoPackage and QGIS project from groups run
  apart: the buildings aggregated again together, the satellite cell statistics
  combined across the groups' borders, each station once, a VRT of the
  satellite rasters.
- New example `buildings_without_inference_and_satellite_data_aggregated_by_tiles.py`:
  all of Catalonia in ~18 groups, resumable.

## [1.6.0] - 2026-12-15

### 🌊🏙️ Weather indicators that see the sea and the city

ERA5-Land is a 0.1° land reanalysis without towns. Besides the elevation, each
grid point is now brought to the building's **distance to the sea** and its
**urban heat island** before the indicators are computed (new module
`hc.microclimate`):

- **Sea**: the coastline is the outline of the census tracts within 20 km of an
  ERA5-Land sea cell (`microclimate.coastline`; inland borders left out), and
  every point and building gets a coast index `exp(-d / L)`. The grid's air
  temperature and dew point are regressed on it hour by hour, together with
  height, latitude and longitude (`weather.estimate_gradients`; `L` of 5, 10 or
  20 km, the best fit), by month and local hour. Around Barcelona: −2.8 K on
  summer afternoons and +2.1 K on winter nights on the shore, decaying over
  20 km. `merge(weather_sea_correction=True)` (default), `join_weather(census_dir=)`.
- **City**: `microclimate.night_lst_excess` regresses the MODIS night LST of the
  fusion (100 m blocks) on footprint share, NDVI, height, coast index and a
  trend; a building's excess is its night LST minus that fit without buildings
  (`rs__lst_night_excess`). The air heat island is half of it (European summer
  night average of air vs surface heat islands, IEEE J-STARS 2024), never
  negative, scaled day by day with the weather factor of Theeuwes et al. (2017),
  `(S·DTR³/U)^¼`, relative to its summer mean (calm clear nights up to 3x, windy
  ones little), a tenth of it by day. Adds `we__urban_heat_island_night_{year}`.
  Villages below MODIS' 1 km get none. `merge(weather_urban_correction=True)`
  with `remote_sensing_lst_fusion=True`; `join_weather(lst_rasters=, uhi_alpha=)`.
  Lleida: +0.65 K on a median building's night (up to 1.8 K), heating degree
  days −5% on average and up to −11% in the centre; Barcelona box: +0.5 K
  median, 1.2 K at the 99th percentile, heating degree days −5%.
- `merge()` now joins the weather **after** the satellite layer; the bounding-box
  example joins it once at the end, over the whole box.
- **Faster**: `weather.variant_statistics` computes the indicators of many
  shifted copies of a series at once (identical to `weather_statistics`, ~50x
  faster); each grid point's indicators are computed on a lattice of (height,
  coast, heat island) offsets and interpolated multilinearly. The heat index
  table is looked up bilinearly without scipy's interpolator (same values).
- Docs: new [How the weather indicators are computed](microclimate.md) (elevation,
  sea and city in detail, with figures), and a section of the LST document on
  how the night LST feeds the weather indicators.
- The coastline only counts water connected to an ERA5-Land sea cell (no
  reservoirs or gaps between census tracts inland).
- Aggregation: `t_mean_{year}` and `urban_heat_island_night_{year}` on the grids,
  the heat island and night LST excess on the buildings layer, with their maps.

### 🧹 Simpler examples: `merge_bounding_box` and `export_merged`

- `hc.merge_bounding_box(wd, bbox, **merge_kwargs)`: every municipality touching
  the box (taken whole), merged in cached batches (Barcelona alone; resumes after
  an interruption; new batches when the merge arguments change), with the
  satellite and climate layers joined once over the whole area. Barcelona's box
  from cached batches: 12 min, 24 GB peak (was 46 GB).
- `hc.aggregation.export_merged(gdf, wd, bbox=None)`: `aggregate_and_export` with
  the satellite rasters, LST products and municipal outline found in `wd`.
- **Geographical aggregations as an input**: `aggregations=["buildings",
  "grid_100m", "grid_500m", "h3_50m", ...]` in `export_merged` /
  `aggregate_and_export` (and `aggregations:` in `aggregation_config.yaml`, which
  replaces `tessellations`, still read). `h3_{size}m` picks the H3 resolution
  closest to that size (50 m → 11, 100 m → 10, 500 m → 9). Default: buildings,
  `grid_100m`, `h3_100m` (the H3 layer is now named `h3_100m`, was `h3_r10`).
- The two aggregation examples shrink to `download` / `merge` (or
  `merge_bounding_box`) + `export_merged`, with the layers explained in their
  docstrings.
- `microclimate.night_lst_excess(footprints=)` / `join_weather(lst_footprints=)`:
  the heat island at points that are not buildings (weather stations).

### 📍 Climate aligned to the weather stations of the area

- New `hc.station_correction`, on by default (`merge(weather_station_correction="auto")`,
  `join_weather(stations=...)`): the weather stations of the area of analysis
  (the bbox or the buildings' extent + 10 km, `station_margin_km`) — Meteocat's
  XEMA in Catalonia (no key), AEMET where `AEMET_API_KEY` is set — are modelled
  as buildings; each day, their daily max / min errors split into the network's
  mean and anomalies kriged to every ERA5-Land grid point (exponential
  variogram fitted on the year, simple kriging with the nugget as noise), and
  each point's day is stretched (min and max moved by their corrections). What
  each station still differs by is added to the buildings within ~1.5 km
  (`station_local_range_m`), two more lattice axes.
- It removes ERA5-Land's flat day: across the 234 XEMA and AEMET stations of
  Catalonia (2025), cross-validated (5 folds, a station never corrects itself)
  the hot-day bias goes from −23 to −2.5 and the tropical-night bias from +16
  to −1, the pattern error of the hot days falls by a fifth and of the tropical
  nights and annual extremes by a quarter; in-sample the mean daily max / min
  are within 0.1 K of the stations. Barcelona box: +2.5 minutes.
- Both networks at once where both apply (`"auto"`: XEMA + AEMET in Catalonia
  with `AEMET_API_KEY`). A station is used when an ERA5-Land grid point with
  data is within 1.5 grid steps (capes and beaches past the last land point,
  such as Cap de Creus, were left out).
- `validate_weather` scores it (`stations_cv`, `stations` variants);
  `weather.join_weather` lattice generalised to any number of offset axes.

### ✅ Validation against weather stations

- New `hc.validation`: two station networks, AEMET OpenData (all of Spain;
  `AEMET_API_KEY`, cached under `{wd}/weather/aemet`) and the Servei Meteorològic
  de Catalunya's XEMA automatic stations from the Generalitat's open data portal
  (no key; half-hourly maxima / minima reduced to daily values on the portal,
  cached under `{wd}/weather/xema`); the station indicators of a year, the same
  indicators modelled at the stations with the corrections added one at a time
  (`validate_weather(source="aemet" | "xema" | ["xema", "aemet"])`) and their
  bias / centred RMSE / correlation (`validation_summary`);
  `examples/validate_weather_with_stations.py` (both networks by default). With
  both, a held-out station's twin of the other network (within 1 km,
  `cv_exclusion_m`) is left out of its training too.
- Against the 234 XEMA and AEMET stations of Catalonia (2025) the elevation
  correction cuts the pattern error of the mean daily max from 1.82 to 1.25 K;
  the sea and city terms improve the urban stations' nights (tropical nights
  cRMSE 17.7 → 16.3). ERA5-Land's narrow daily range (afternoons −1.7 K,
  nights +1.1 K) is left to the station correction. AEMET's stations are
  ~0.8 K warmer at night than XEMA's relative to the model, though co-sited
  pairs agree within 0.3 K (docs/microclimate.md §7).
- **ERA5-Land cache fix**: the analysis-ready (ARCO) path cached only the first
  area asked for under a whole-degree file name, so a later, larger area with
  the same name got a cut grid (Lleida's Pyrenees above 42.4°N, the south of
  the Costa Brava). It now fetches the whole-degree box, as the CDS path
  does, and records it (`.bounds.json`); an older file that falls short of the
  area asked for is gathered again.
- The satellite and weather joins add their columns in one block
  (`utils.add_columns`): no more fragmented-frame PerformanceWarnings.
- `join_weather(indicators=[...])` also accepts the station-style
  `STATION_INDICATORS`: mean daily max / min, tropical nights (min ≥ 20 °C),
  frost days, hot days (AEMET's definitions).

## [1.5.0] - 2026-12-10

### 🛰️ Per-pixel land-surface-temperature model at the Landsat overpass

The summer LST of the satellite layer is a median of the few clear June–August
Landsat dates, so its level depends on which days happened to be clear. New
module `hc.lst_model` pairs every clear Landsat observation of several years
(all seasons, ~40 dates a year; `greenshadow.satellite.get_lst(composition="stack")`)
with the ERA5-Land weather at its acquisition minute and fits each pixel's
`LST − T_air` on the air temperature, GHI, wind and humidity, with the slopes
shrunk towards the area-wide fit. Dates whose whole scene departs from the model
(thin cloud, haze the QA mask misses) are dropped first. With the hourly ERA5-Land
series it predicts the overpass-time (~12:40 local summer time) LST of any day:

- `merge(remote_sensing_lst_model=True, remote_sensing_lst_model_years=5)` adds
  `rs__lst_model_{season,heatwave,hottest}[_{b}m]_{year}`: the mean over the
  season, over its heatwave days, and the hottest day;
- the products raster (`*_lstmodel.tif`, same 10 m grid as NDVI/LST) feeds the
  aggregation (`aggregate_and_export(extra_rasters=...)`) and the QGIS project
  (new maps in `aggregation_config.yaml`);
- leave-one-date-out validation (`lst_model.cross_validate`) against the median
  composite and an air-temperature-offset baseline is stored in the raster tags.
  Cubells (25095), 2022–2026, 226 dates: summer RMSE 4.1 °C vs 5.7 °C for the
  composite approach and 5.9 °C for the offset. Lleida (25900, ~32 × 25 km),
  286 dates (20 dropped): 3.6 °C vs 4.9 °C for the composite.
- the fit and the date screening run block by block on a float32 stack: Lleida's
  model step peaks at ~5 GB.

The model only sees the overpass time of day; afternoons and nights need MODIS
(`hc.lst_fusion`, below). Requires greenshadow >= 1.3.0.
`weather.heat_stress_daily` exposes the daily heat-index table behind the
heat-stress counts.

### ⛰️ Weather indicators corrected to each building's elevation

The bilinear interpolation of the ERA5-Land indicators now accounts for
height, the main driver of temperature over a few kilometres: each of the four
grid points around a building is first brought to the building's ground
elevation — hourly air temperature shifted by the lapse rate and dew point by
−2 K/km times the difference with the point's terrain (the mean DEM height of
its 0.1° cell, `weather.grid_point_elevations`), humidity rescaled
(`weather.shift_to_elevation`) — and the indicators are recomputed from that
series, then interpolated by the building's position.

The lapse rate is **estimated from the loaded ERA5-Land grid itself**
(`weather.estimate_lapse_rate`): every hour the grid points' temperatures are
regressed on their terrain height together with latitude and longitude (so a
coast-to-inland gradient is not read as height), and the hourly slopes are
summarised by month and local hour, so nights keep their weaker lapse rate
(cold air settling in valleys) and afternoons their steeper one. −6.5 K/km
where the grid is too small or flat (`join_weather(lapse_rate=...)` fixes it).
Around Cubells, from 190 grid points (58–2 260 m): −3.4 K/km at night,
−4.4 K/km in the afternoon. ERA5-Land's 9 km cells do not resolve true valley
inversions, so the night lapse rate comes out weaker, not positive. Each point's indicators are tabulated every 50 m over the
height differences its buildings need and interpolated in between, so it stays
cheap (Cubells 4 s). `merge(weather_elevation_correction=True)` (default; needs
`elevations_layer`), `join_weather(dem_dir=, lapse_rate=, elevation_step_m=)`.
Cubells (buildings 276–512 m, −228 to +220 m from their grid points): heatwave
days 22.5–30.9 → 18.8–34.2 and tropical nights 43–64 → 40–65, now following
elevation (correlation −0.95 / −0.98).

### 🎨 QGIS legends: 9 classes, natural breaks

Every map of the project — grid, H3, buildings and the satellite rasters —
now has 9 classes by natural breaks (Jenks), set once in
`aggregation_config.yaml` (`qgis: classes: 9, method: jenks`; a map can still
set its own). The rasters are drawn in the same discrete classes instead of a
continuous 2–98 % ramp. A variable that is 0 in at least half the cells gets 0
as a grey class of its own, within the 9; an outlier that natural breaks puts
in a one-value class no longer costs the legend a class. Fewer than 9 only when
the variable has fewer distinct values (e.g. floors in a village).

### 🧮 Satellite cell statistics without the pixel table

`aggregate_to_grid` / `aggregate_to_h3` (and so the aggregation's satellite
statistics) put every valid pixel of every band in one pandas table and let
`groupby.quantile` sort copies of it; H3 also looked each pixel up in Python
(a 26 M-string list on the Barcelona box). Each pixel now gets a cell number
from its row and column (grid) or from the hexagons rasterised once onto the
pixel grid (H3), and each band is reduced on its own with a sort and
`np.add.reduceat` (`remote_sensing._cell_statistics`); the aggregation keeps the
bands in float32, as on disk. Same columns and values (tests against the table
path; on the Barcelona box 4 of 94 276 hexagons differ by one boundary pixel).
Barcelona box aggregation: ~4 GB on top of the merged frame (19.6 GB) instead
of ~19 GB, 6 min.

### ⚡ CAT aggregation without inference: Barcelona in 81 s instead of hours

`br_attributes_from_CAT` (the no-inference `merge(use_CAT_files=True)` path)
had two steps that grew with the city's size: the per-building
`aggregate_CAT_file_building_spaces` loop (`groupby.apply` per building, floor
and use) and `_br_aggregate_from_agg_CAT`'s `utils.agg_op` calls, whose
`groupby.apply` concatenation grew faster than linearly (~4 min per 5 000
Barcelona buildings). Barcelona (1.48 M space rows, 69 418 buildings) ran over
an hour without finishing; it now takes **81 s** (6 GB peak):

- `aggregate_CAT_building_spaces_all` builds the per-building tables of every
  building in one grouped, vectorised pass (floor names classified once per
  distinct name);
- `_br_aggregate_from_agg_CAT` builds its nested `{building: {use: {floor:
  value}}}` maps in one sorted pass (`_one_row_group_map`), every group being a
  single row (also on the inference path).

Same output as before (tests against the per-building loop and `agg_op`, and on
Cubells, 3 000 Lleida and 1 500 Barcelona buildings), except that a mean landing
exactly on a .xx5 tie may round to the other neighbour (e.g. 200 933.32 vs
.33): grouped and per-building sums add in a different order.

### 🗺️ Satellite products follow the municipality; buildings in the QGIS project; bounding boxes

- **Whole municipality, clipped to it.** The satellite raster (NDVI, LST, LST
  model, MODIS fusion) now covers the municipality's outline (cadastral
  zoning), not only its buildings' extent plus 300 m — Lleida's southern tip and
  north-west corner were missing. Cached rasters, Landsat stacks and MODIS years
  that do not cover the area are rebuilt (`remote_sensing.raster_covers`), and
  the model / fusion products on an older grid too (`lst_model.same_grid`). With
  `aggregate_and_export(area=...)` the pixels outside are dropped
  (`satellite: clip_to_area`), so cells, statistics and rasters follow the
  municipal border (Lleida: 21 737 grid cells instead of 75 884).
- **Buildings split by footprint.** A building counts in every grid / H3 cell
  its footprint overlaps, by the share of its footprint there, instead of whole
  in its centroid's cell (`aggregation.building_cell_overlaps`): dwellings,
  residents and floor area are split by that share, and means, medians and use
  shares are weighted by the footprint area in the cell (a mean's `weight`,
  e.g. dwellings, times that share). `buildings: assign: centroid` keeps the
  previous behaviour.
- **Buildings group.** The GeoPackage gets a `buildings` layer (footprints
  inside the area, with the columns of the new `building_layer` config section:
  use, age, floors, dwellings, residents, tract socioeconomics, climate, roof
  LST / NDVI, LST model and MODIS-fusion values) and the QGIS project a
  "Buildings" group of maps (`building_layer.maps`).
- **Bounding boxes: the satellite layer once, at the end.**
  `join_remote_sensing(by_municipality=False)` or `bbox=[...]` (and
  `merge(remote_sensing_bbox=...)`) builds one raster, one LST model and one
  fusion for all the municipalities instead of one each, so the products are
  continuous across borders. `examples/buildings_batched_processing.py` and
  `buildings_without_inference_from_boundary_box.py` run it once on the gathered
  frame after every `merge`. Every municipality touching the box is taken
  whole: `utils.municipalities_bbox(wd, ine_codes)` widens the box to their
  outline (census tracts, before any download) for `weather_bbox` and the
  satellite layer, and the raster always covers that outline.
  New example `buildings_without_inference_and_satellite_data_aggregated_from_boundary_box.py`:
  batched merges (resumable), one satellite join, aggregation and QGIS.
  Barcelona metropolitan box `[1.9, 41.2, 2.6, 41.6]`: 93 municipalities,
  widened to `[1.7516, 41.2136, 2.6448, 41.6815]`, 469 273 buildings, 4.83 M
  estimated residents; merges ~1 h (cached per batch), satellite + LST model +
  MODIS fusion + aggregation over the widened box 62 min, 46 GB peak (the
  satellite join, with the 19.6 GB merged frame in memory).
- **MODIS gathering in greenshadow.** The per-year MODIS cache moved to
  greenshadow 1.4.0 (`satellite.get_modis_lst_years`), which
  `lst_fusion.modis_stack` calls; the yearly files hypercadaster wrote with
  1.3.0 are reused.
- **Weather.** Degree days are summed over local calendar days (they used UTC
  days), as the heat-stress counts; the output schema explains how every
  weather indicator is computed and why the counts can look high or change
  steeply between ERA5-Land grid points.

### 🌦️ ERA5-Land indicators interpolated bilinearly to each building

`join_weather` (and so `merge(weather_layer=True)`) now interpolates each
building's indicators between the four ERA5-Land grid points around it, by its
position between them, instead of copying the nearest point's: values change
smoothly across a municipality rather than jumping at the 0.1° cell edges
(Lleida heatwave days 2025: 3 values 34 / 43 / 44 → 37.7–44.4 over 19 points;
Cubells 20 / 27 / 32 → 22.5–30.9). Sea points drop out and the rest are
re-weighted. `interpolation="nearest"` keeps the previous behaviour.

### 🌙 Afternoon, evening and night land surface temperature (MODIS fusion)

New module `hc.lst_fusion` and `merge(remote_sensing_lst_fusion=True)`, which add
`rs__lst_{afternoon,evening,night}_{season,heatwave,hottest}[_{b}m]_{year}`: the
LST at the Aqua day pass (~15:40 local summer time), the Terra night pass
(~23:10) and the Aqua night pass (~04:50, near the daily minimum), for the
season's mean day, its heatwave days and the day with the warmest air at that
hour. Two steps:

- **Time, at 1 km**: per MODIS cell and pass, the `hc.lst_model` model is fitted
  on ~1 000 Terra/Aqua observations per pass (5 years,
  `greenshadow.satellite.get_modis_lst`, cached per year) against ERA5-Land at
  each observation's minute. Leave-one-date-out summer RMSE, Lleida: afternoon
  2.9 °C (composite of the other summer passes 3.6), evening 1.3 (2.6), night
  1.3 (2.8); Cubells: 3.4 (4.5), 1.2 (2.8), 1.5 (3.1).
- **Space, 1 km to 10 m**: each product is regressed across the 1 km cells
  inside the municipality on the overpass LST, NDVI and the cadastral built
  fraction (both averaged within 200 m), predictors chosen by leave-one-cell-out
  error, and the residual per cell is added back, so the 1 km values are kept.
  By day the pattern follows the overpass LST; at night the built fraction
  (Lleida: R² 0.81 afternoon, 0.70 evening, 0.52 night across 177 cells; the
  densest 100 m cells, ≥ 40 % footprint, run 2.8 °C warmer at night than
  cells without buildings). 10 m NDVI was tried first and made the result worse
  than the plain 1 km field in a day-time degrade test; 200 m NDVI makes it
  better (Lleida 1.7 vs 2.0 °C, Cubells 1.0 vs 1.3 °C).

The products are masked to the municipality (cadastral zoning) and not
gap-filled by the aggregation (raster tag `gap_fill=false`); new QGIS maps in
`aggregation_config.yaml`. In `hc.lst_model`, a covariate that does not vary
over the training observations (GHI on a night pass) now drops out of the model
instead of blowing up its standardisation.

### 🌡️ Heat-stress counts in the weather layer (as in CR_BCN_meteo)

`weather_statistics` (and so `merge(weather_layer=True)` and the aggregation
config) adds 16 annual heat-stress indicators from the hourly heat index (Lu &
Romps extended heat index via `pythermalcomfort`, MIT, now a dependency),
following CR_BCN_meteo's `calculator_heat_kpis`: `we__heatwave_days_{year}`,
`we__tropical_nights_{year}` / `torrid` / `infernal` (night minimum > 20 / 25 /
30 °C) and the days per NWS heat-index band of the daylight maximum and mean
(`we__hi_max_hazardous_days_{year}`, ...). Night is 21-08 h and daylight
09-20 h local time (`tz_local`). New helpers: `weather.heat_index`,
`weather.heat_stress_statistics`, `weather.HEAT_INDEX_CATEGORIES`. ERA5-Land is
~9 km, so the values vary between municipalities, not within one.

### 🗺️ QGIS project: one map at a time

Each group of the aggregation project is mutually exclusive: checking a map
unchecks the others. Before, the satellite maps (which cover every cell)
started checked and hid the building maps (year of construction, dwellings...)
checked below them.

### 🐛 Dwelling and unit counts without inference counted CAT rows, not spaces

Without `building_parts_inference`, `n_dwellings` and `n_building_units` were
the number of CAT construction records per building, and a dwelling often has
several (living area, terrace, ...): Cubells (25095) had 615 "dwellings" for its
324 residential spaces. Both now come from `br__building_spaces` whenever it is
there (CAT files), as they already did with inference; the raw CAT count is the
fallback. `n_dwellings` now agrees with `ctagg__dwellings`, so
`n_dwellings × ctagg__people_per_dwelling` adds up to the tract population (354.1
vs INE's 354 for Cubells).

### 🗺️ QGIS project: every map keeps its classes

The aggregation project filtered each map layer with a subset string; on the
second table of a GeoPackage that makes QGIS/OGR fail ("unable to open database
file") and the map was saved without classes (the H3 LST map drew nothing). The
class breaks (quantile, equal, Jenks, pretty) are now computed in Python from the
cells the variable describes (`aggregation.class_breaks`; quantiles that collapse
fall back to equal intervals) and building maps draw through an expression that
is NULL in cells without buildings, with no layer filters.

### 📦 Dependencies: social_ES 1.0.6, greenshadow 1.4.0+

- `social_ES>=1.0.6`: the population and education/employment censuses are read
  from the `{wd}/INE` cache without contacting www.ine.es. With 1.0.5 an INE
  outage (HTTP 503 on the INEbase index pages) dropped the population, education
  and essential-characteristics layers even when their data was cached.
- The `remote_sensing` extra needs `greenshadow[satellite]>=1.4.0`: the working
  satellite module (1.2.3: importable, Level-2 surface temperature, per-pixel
  cloud masks, NDVI and LST on one grid), Planetary Computer URLs signed at read
  time so municipality-sized loads outlive the ~1 h SAS token, the Landsat
  LST stack the LST model is fitted on (1.3.0), and the cached MODIS years of
  the day/night fusion (1.4.0); hypercadaster says so when an older one is
  installed.
- Essential characteristics is published by INE for ~150 larger municipalities
  only; social_ES 1.0.6 now names the ones without data (e.g. Cubells), which
  get no `ec__*` columns.

### 🧩 Config-driven aggregation to a 100 m grid and H3, with a ready-to-open QGIS project

New module `hc.aggregation` and example
`examples/buildings_without_inference_and_satellite_data_aggregated.py`:
a merged building frame (no inference needed) and the satellite NDVI / LST
raster are aggregated onto the grids of **`aggregation_config.yaml`** (packaged
default: 100 m grid + H3 resolution 10) and exported as a GeoPackage and a
styled QGIS project (`.qgz`, one map per configured variable over
OpenStreetMap, relative paths).

- The YAML lists each building column and its aggregation (`sum`, `mean`,
  weighted mean, `median`, `min`, `max`, `std`, `count`, `nunique`, `mode`,
  `sum_per_ha`, `share` of values), with `{year}` / wildcard patterns and
  `derived` expressions. Entries whose column is absent or all empty are
  **skipped and not stored**; the GeoPackage's `aggregation_columns` table
  lists what was aggregated and what was skipped, and why.
- The default selection: dwellings, units, estimated residents, built and
  footprint area (totals and per ha), floor area per use, use shares, floors,
  construction year, declined/ruined share, urban-zone share, elevation, the
  tract socioeconomic indicators (dwelling-weighted means, never sums) and the
  roofs' LST / NDVI.
- NDVI / LST per cell come from the raster's pixels, after
  `remote_sensing.fill_gaps` interpolates (inverse distance, GDAL FillNodata)
  the pixels without a clear observation; `{band}_interpolated_share` reports
  the filled share. Cells without buildings get satellite values and, per
  entry (`empty`): **0** for amounts (dwellings, residents, foreign residents,
  residential floor area, totals and per ha; default for `sum`, `sum_per_ha`,
  `count`) inside the municipality and NULL beyond it
  (`aggregate_and_export(area=utils.municipality_area(...))`, the cadastral
  zoning); **NULL** for means (income, floors, construction year, education,
  foreign share; the default otherwise), drawn on the built cells only; or a
  **linear interpolation** between the built cells (Delaunay, nearest beyond
  them) for the climate. Amount maps get a grey class of their own for 0;
  `cells: with_buildings` keeps only built cells.
- Immigration: `foreign_residents_est` / `_per_ha` (estimated residents × the
  tract's foreign-nationality share; `derived` expressions accept `{year}`),
  `pct_foreign_{year}` and `pct_foreign_born_{year}`, with maps for them, for
  the lower-secondary-or-less education share and for residential floor area
  per ha.
- Cell ids are absolute (`"{floor(x/size)}_{floor(y/size)}"`, H3 index), so
  building and satellite statistics of a cell join across runs.
- `remote_sensing.mosaic_surface_indicators` reads several municipalities'
  rasters as one.

### 🛰️ Satellite NDVI and land surface temperature, aggregated to grid, H3 and street network

A new **`remote_sensing_layer`** in `merge()` adds the season's (default
June–August) vegetation and surface temperature to every building, from one
co-registered 10 m raster per municipality built with
[greenshadow](https://github.com/BeeGroup-cimne/greenshadow)'s satellite module:
NDVI from Sentinel-2 L2A and LST (°C) from the Landsat 8/9 Collection 2 Level-2
surface-temperature product, each the per-pixel median of the cloud-free
observations. The raster is cached under `{wd}/remote_sensing`.

- Columns: `rs__ndvi_{year}` / `rs__lst_{year}` over the footprint, and per radius
  `b` of `remote_sensing_buffers` (default 100 m) `rs__ndvi_{b}m_{year}`,
  `rs__lst_{b}m_{year}`, `rs__green_share_{b}m_{year}` (pixels with NDVI ≥ 0.3).
- `merge()` parameters: `remote_sensing_layer`, `remote_sensing_year`,
  `remote_sensing_months`, `remote_sensing_buffers`.
- New module `hc.remote_sensing`: `aggregate_to_grid`, `aggregate_to_h3` and
  `aggregate_to_network` summarise the raster's pixels (mean, std, p10, p90,
  green share) onto square cells with absolute ids, H3 hexagons and the street
  network — edge corridors and intersections of a
  [city2graph](https://city2graph.net) graph, optionally as networkx — so parks,
  squares and streets without buildings count too.
- `hc.mergers.street_graph` nodes street centrelines into that graph, and
  `hc.mergers.aggregate_to_network` aggregates building columns per nearest
  street edge, next to `aggregate_to_grid` / `aggregate_to_h3` (which now average
  `rs__*` columns by default).
- New extras: `remote_sensing` (`greenshadow[satellite]>=1.4.0`, which needs GDAL)
  and `aggregation` (`h3`, `city2graph`; BSD-3). Without greenshadow the layer is
  skipped with a warning; without `h3` the aggregation skips its H3 layer (and
  says so in the `aggregation_columns` table).

## [1.4.12] - 2026-12-09

### 🧾 Console output reads as one indented tree

`download()`, `merge()`, the energy model and the scenario runs no longer mix bare
`print`s and `sys.stderr` writes. Everything goes through new `hc.utils` log helpers
(`log_header`, `log_step`, `log_detail`, `log_section`, `log_capture`, `log_desc`),
so a run reads as one indented tree:

```
━━ Merging municipality 25095 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  • Reading the CartoCiudad addresses (1 municipality)
  • Joining the buildings description (1 municipality)
    • Inferring building KPIs
        Inferring building KPIs: 100%|██████████| 91/91 [00:42<00:00]
  • Joining the census tracts
```

Progress bars and third-party output (social_ES messages and bars) are indented
under the step they belong to. EnergyPlus's own console chatter is silenced: each run
logs its duration instead, and a failure still raises with the `eplusout.err`
contents. matplotlib's "not compatible with tight_layout" warning is silenced on
the shadow plots. The example script logs the same way and prints only the
headline KPIs (the full table stays in the CSV).

### 🐛 Reloaded models keep shading controls over more than 10 windows

Energy+.idd declares ten window fields on a `WindowShadingControl`. eppy widens
the IDD when a longer object is built, but not when it is read from a file, so a
model loaded with `load_energy_model` lost the 11th window and its closing `;` as
soon as it was copied for a scenario, and EnergyPlus rejected the input.
`load_energy_model` now widens the IDD to fit the objects it reads.

### 🐛 Missing CDS credentials raise a readable error

`download_ERA5Land` raised the return value of `sys.stderr.write` when
`~/.cdsapirc` was missing. It now raises a `RuntimeError` with the instructions.

## [1.4.11] - 2026-12-09

### 🏗️ Envelope archetypes follow the effective year

`build_energy_model` picked the thermal-code period (envelope U-values, glazing,
window infiltration) from `year_of_construction`. It now uses
`year_of_effective_construction` — the latest reform or rehabilitation — and
falls back to the construction year when there is none. A reformed building is
modelled with the envelope of the code it was last refitted under. Balconies and
the DB-HS3 ventilation rule still follow the construction year.

## [1.4.10] - 2026-12-09

### 📇 Author contact updated

Jose Manuel Broto Vispe's email is now `jmbroto@cimne.upc.edu` in the README and
the package metadata.

## [1.4.9] - 2026-12-04

### ✨ Effective (last usable) year of every building

The INSPIRE Building layer's `dateOfConstruction/end` was dropped. It is CAT's
*antigüedad efectiva* — the last year the building was made fit for use by a
reform or rehabilitation (on Lleida it matches CAT's newest effective year in 96 %
of the buildings where it differs from the construction year). It is now kept as
`year_of_effective_construction`, which for buildings that are not usable today
(`building_status` `declined` / `ruin`) is their last year of usefulness. A
malformed `beginning` (`"900-"`, `"2-01"`…) now falls back to it instead of leaving
`year_of_construction` empty, and buildings without CAT data take it as the
effective year of their theoretical space. Catastro records no date of decline,
ruin or demolition, and `-` buildings carry no dates at all.

### 🐛 The CTE case no longer dehumidifies out of its cooling season

The normative `cte` case keeps its HVAC available all year and switches the
service that is out of season off by parking its setpoint (−50 / 100 °C). A parked
cooling setpoint does not stop the Ideal Loads coil from *dehumidifying*, so with
the comfort-field humidistat (~47 % RH) it went on drying the dwellings through
winter and the in-between season. Cooling now has its own availability schedule
(`AVAIL_CTE_COOL`, on in `residential_cte.seasons.cooling_months` only), and
dehumidification stops with it. On 1706206CG0110F this removed 0.83 kWh/m² of
"cooling" from the heating season and 1.11 kWh/m² from the in-between one.

### 🐛 Delivered setpoint ignores parked setpoints

`avg_setpoint_c` averaged the setpoint over the hours the coil ran, including
hours whose setpoint was parked out of season — which is how the CTE case
reported a 42.4 °C in-between "setpoint". Hours held at `off_heating` /
`off_cooling` are now left out.

## [1.4.8] - 2026-12-02

### 🛣️ Streets come from the local OSM extract, not Overpass

The building inference fetched each municipality's street network from the
public `overpass-api.de` server (after geocoding the municipality with
Nominatim), and a busy server answering 502 "at capacity" aborted the whole
merge. `utils.get_streets_open_street_maps` now parses every `highway=*` way with
pyrosm from the cached Geofabrik `.osm.pbf` extract the POIs already use, limited
to the municipality's building parts plus a 200 m margin, and joins pyrosm's
2-point segments back into one LineString per way. On Alcarràs every street of
the previous Overpass cache comes back with the same geometry. Existing
per-municipality street caches (`os_maps/<municipality>, Spain.gpkg`) are reused
as they are. The function takes `bounds` instead of `query_location`, and the
unused `osmnx` dependency is dropped.

### 🧱 Terrain-contact walls only on below-ground floors

A wall segment is typed `terrain_contact` only on a negative floor. The
DEM-based test that also typed floor-0 and upper walls as terrain contact when
≥ 75 % of their area sat below the terrain is gone; those walls now go through
the adiabatic / party-wall / main-façade checks. `br__terrain_contact_wall_by_floor`
(above-ground floors) is therefore always 0. Results need a re-merge with
`building_parts_inference=True` to pick this up.

## [1.4.7] - 2026-12-02

### 🔒 INE downloads no longer fail certificate verification

`www.ine.es` only sends its own certificate, without the FNMT-RCM intermediate
"AC Componentes Informáticos" that links it to the AC RAIZ FNMT-RCM root.
Browsers fetch the missing intermediate themselves; Python does not, so every
download from the INE failed with `CERTIFICATE_VERIFY_FAILED` ("unable to get
local issuer certificate") unless its files were already cached. This affected
`municipality_name`, the municipality dictionary, the census-tract cartography
and the 2021 census indicators. The intermediate now ships with the package:
`utils.ca_bundle()` adds it to certifi's bundle, and the INE downloads verify
against it. `municipality_name` downloads the dictionary through `requests`
instead of handing the URL to `pd.read_excel`. The intermediate expires on
2028-06-24.

### ⬆️ social_ES 1.0.5

social_ES ≥ 1.0.5 carries the same fix for its INE downloads.

## [1.4.6] - 2026-12-01

### 🐛 Floor cuts no longer fail on nearly touching parts

`_cut_at_angle` rotated the floor polygon to cut it with an axis-aligned box.
For a floor made of valid parts only centimetres apart, the rotation made them
self-intersect and GEOS raised `TopologyException: Ring edge missing`, so the
thermal-zone partition failed (1304305CG0110E in Lleida). The cutting box is
now rotated onto the floor instead. The floor is never transformed, and the
pieces keep its original vertices.

### 🔒 soupsieve ≥ 4.0

`soupsieve` (pulled in by `beautifulsoup4`) now requires ≥ 4.0, and
`requirements.txt` pins 4.1.4. This closes four advisories against ≤ 2.10:
denial of service through the CSS selector parser and matcher (two high, two
moderate). hypercadaster_ES only uses `find_all`, which does not go through
soupsieve.

## [1.4.5] - 2026-12-01

### ⚙️ Neighbour-shading cap raised to 400 panels

With coplanar panels joined (1.4.4), `shading.neighbours.max_panels` defaults to
400 instead of 200. Tall blocks in dense streets still kept more panels than the
old cap allowed. Across 23 Lleida buildings of 2–12 floors, the filter keeps at
most 349 joined panels (mean 140); 7 of them exceeded 200, and the cap was
dropping obstructions that do shade them. None exceeds 400.

## [1.4.4] - 2026-12-01

### ⚡ Coplanar neighbour-shading panels are joined

`_add_shading` drew one panel per `br__shadows` segment per storey, so a
neighbour's façade became a column of storey-high strips, often cut further
along its length. Panels in one plane (within `merge_angle_tol_deg` = 1° and
`merge_offset_tol` = 0.1 m) are now joined along the line where they touch,
and the same stretch on consecutive storeys is stacked into one rectangle
(`shading.neighbours.merge_coplanar`, on by default).

On 1706206CG0110F:

- 2,510 panels become 613, with the same total area;
- a January EnergyPlus run of the unfiltered model takes 64 s instead of 160 s;
- heating demand moves by 0.002 %;
- with the default filter, 178 joined panels can shade the building, so the
  200-panel cap no longer drops any; before, 587 could and the cap kept 200.
  The model now carries all the relevant shading (15,018 m² against 7,762 m²
  under the cap), and the six annual scenarios took 19 min instead of 17: the
  speed-up shows at equal coverage, while the capped default gains accuracy.

### 📝 Visualisation docs: scenario report of the same building

The scenario-report figures in `docs/visualisation.md` now come from
1706206CG0110F, the building every other figure shows, instead of
3444707BG9034S. The EnergyPlus 3-D figure is redrawn with the joined
neighbour panels.

## [1.4.3] - 2026-12-01

### 🐛 `buildings` upsert failed on DBs written before 1.4.2

1.4.2 writes nullable boolean columns such as `br__detached` as BOOLEAN, but a
`buildings` table created by an earlier release stores them as pickled BLOB, and
DuckDB has no BOOLEAN → BLOB cast (`Conversion Error: Unimplemented type for
cast (BOOLEAN -> BLOB) when casting from source column br__detached`). When the
table column is BLOB and the frame's is not castable to it, `write_gdf` now
pickles the frame column to match; `read_gdf` decodes it either way.

### ✨ `max_shading=-1` keeps every neighbour-shading panel

`build_energy_model(max_shading=-1)` (or `shading.neighbours.max_panels: -1`)
now means "no cap", like `None`.

### ✨ IDF viewer: the envelope is opaque

`plot_idf_geometry` draws exterior, party, adiabatic and ground walls, roofs and
exposed/ground floors at the new `envelope_opacity` (default 1.0), so they hide
the partitions and slabs behind them; `opacity` now applies to the interior
surfaces and the building's own shading. Toggle an envelope category off in the
legend to look inside.

### 🐛 3-D plot: no roof over a top storey without thermal zones

`plot_building_3d_geometry` built the slabs from the thermal zones only, so a
storey with walls but no CAT space (e.g. a setback top floor) was drawn without
a floor or a roof, and the full roof was put on the storey below. Such a storey
now takes its gross footprint, clipped to the floor below.

### ✨ Façade shading: bigger balconies, real balcony doors, nothing in patios

- Balconies project at least 1.5 m (`shading.balcony.by_period` depths 1.5 / 1.5
  / 1.6 / 1.8 m; pre-1980 length fraction 0.35 → 0.5).
- Only the windows opening onto the balcony slab become 2 m balcony doors — at
  most `shading.balcony.max_doors` (default 2) per balcony, nearest its centre.
  The other windows on the wall stay ordinary windows and can take an awning.
- Windows on patio walls (typed `patios` by the inference, or facing an enclosed
  patio) get neither awnings nor persianas.

### ✨ Every unit reaches the communal core, through one door

- The apartment layout now keeps EVERY dwelling in contact with the communal
  core: the bisection that shares the ring only takes cuts that leave each half
  room for one door per unit on a straight wall onto the core, tries every
  grouping of up to 5 units, and rejects sub-0.8 m slivers. When no exactly
  proportional cut does it, the cut may move each piece by ≤ 5 % of its area.
- `build_energy_model` adds ONE entrance door per unit (`doors.unit`, 0.9 × 2.1 m)
  on its longest wall onto the core, as an interzone pair; a duplex gets one, on
  its lowest floor. Interior doors get no reveal shading.

### 🐛 Dwelling↔core walls became exterior walls with windows

Neighbouring zones whose shared edge was nearly but not exactly collinear left a
hair-thin sliver in the cell complex's planar arrangement, which was discarded,
so both sides of the shared wall came out as Outdoors walls — with windows. The
arrangement now snaps neighbours onto each other (2 cm) on a 1 mm grid before
noding, keeps any remaining sliver, and cuts slabs/roofs from the same snapped
plan as the walls (fewer zones reported as not fully enclosed).

### ✨ Missing storeys: synthesized basement, unregistered top storey, ground-floor lobby

- **Basement.** When the CAT file puts spaces below ground (typically a garage on
  floor -1) but the cadastral geometry reports no floors below ground, the
  storey used to be dropped without a word. It now takes the footprint of the
  storey above; its walls are Ground (every wall wholly below z = 0 now is).
- **Storeys no CAT space is on** (a set-back top floor, machine and storage
  rooms) become part of the communal zone — the building's common elements,
  unconditioned — instead of being left out of the model.
- **One continuous core.** Floors without a core of their own take the shaft of
  the nearest floor that has one: a basement when the CAT file gives it
  communal area, and always the ground floor, where it is joined to the
  entrance as the lobby. The main door opens into the lobby.
- **Street doors.** A non-residential unit on the ground floor (a shop) gets its
  one door on its street wall, preferring the main façade; dwellings and offices
  keep their door onto the core. A ground-floor unit with neither gets none.
- The entrance is placed on the lowest storey at or above ground, not on a
  basement; the corridor to it no longer leaves the lobby in two pieces when it
  meets the core at a slant.

### 🐛 Ground-floor façades typed as terrain contact; building elevation = lowest façade ground

The wall typing read the building's floor count from its FIRST building part.
When that part is a one-storey annex (Lleida 1706206CG0110F: parts of 1, 11, 10,
10, 1 and 1 storeys) the building lost its 5 m ground floor (≥ 5 floors rule)
and the terrain test measured the buried fraction over 3 m instead — so street
façades 2–3 m below the coarse DEM's ground came out ≥ 75 % buried and were typed
`terrain_contact` (no windows, no doors, Ground boundary). The tallest part's
count is used now; the shadow eye levels of such buildings move up accordingly.
The DEM sampler also warns when it falls back from bilinear to nearest-pixel
sampling, which on a coarse DEM shifts terrain heights by metres.

The building's ground `elevation` was likewise its first part's DEM sample at the
part's centroid (nearest pixel) — and on a ~30 m DEM a building's parts differed
by metres (178.98 vs 182.99 m on 1706206CG0110F). Each building (a connected group
of one reference's parts) now stands on its LOWEST FAÇADE GROUND: the minimum of
the bilinear DEM along its exterior ring, leaving out stretches within 0.5 m of
another building. All its parts, its neighbours' view of it and the footprints
share that value. On Lleida (25900) elevations move by a median −0.5 m (p5 −3.4,
p95 +0.5), so floor heights, shadow eye levels and the terrain test follow. Needs
a re-merge with `force_update` (the parts table is cached) to take effect.

### ✨ Shopfronts on ground-floor commercial premises

A shop's main-façade wall at street level is now glazed as a shopfront instead of
taking the commercial WWR's few square panes: panes up to 3 m wide across the
whole wall (clear of its door and the wall ends, 0.15 m mullions), 2.5–3 m tall
— the tallest the storey allows — on a 0.3 m sill (`windows.shopfront`). Upper
floors and walls off the main façade keep the ordinary rule.

### 🐛 Shading filter dropped panels that do shade the building

The neighbour-shading filter judged "north of the building" from the building's
centroid with a fixed 67.5° half-sector, and "hidden behind nearer panels" from
the centroid and four bounding-box corners at mid-height only. A neighbour
north-east of the middle of a 35 m building can stand south-east of its east
wall, and at 41.6° N the summer sun rises 57.9° from north. Both tests now look
from the middle of EVERY exterior wall at its own height, and the north sector
is the sun-free one for the site latitude (`acos(sin 23.44° / cos φ)`, capped at
`sun_exclude_halfwidth`). On 1706206CG0110F (Lleida) 587 of its 2,510 neighbour
panels are kept, up from 524; the rest are hidden behind nearer buildings from
every wall (≈ 1,080) or where the sun never is (844).

### 🐛 Ground-floor layout and core access after the terrain fix

- Each floor is laid out against its OWN main façade (the ground floor's street
  front can be a party wall upstairs and vice versa); before, frontage claimed on
  an upper-floor façade left a shop with no street at all.
- Spaces that need the street (shops, garages) are cut side by side along it:
  cuts giving every piece its frontage win over merely connected ones, and the
  ground-floor corridor to the street door is carved after the split.
- When no straight cut placed by angle keeps both halves of a split on the core,
  the cut is turned about a point of a core wall (`_pivot_cuts`), which always
  finds the exact area share.

### 🧊 `plot_building_3d_geometry` draws with three.js, filtered by thermal zone

The 3-D inference plot moves from plotly to the three.js viewer behind
`plot_idf_geometry` (a 1.1 MB page instead of 5.7 MB for 1706206CG0110F). It
returns an `IDFGeometryView` (`.html`, `.show()`, inline in Jupyter) instead of
a plotly figure; without `output_path` it opens in the browser, as before.

- A **View** switch flips between the envelope (walls and slabs), the thermal
  zones, or both — no more hiding every wall type and showing every zone
  category by hand.
- **Interior walls** are drawn too (`Wall: interior`): the edges two zones of a
  storey share, from the same planar arrangement the EnergyPlus cell complex
  uses.
- Every surface lists the thermal zone(s) it bounds: an exterior wall is split
  where the zone behind it changes, an interior wall or slab belongs to the two
  zones on either side. The right-hand pane filters by **zone** — a category
  row toggles all its zones and unfolds into them — and by **storey**, and a
  surface shows while any of its zones is selected: e.g. one dwelling's walls,
  floor and ceiling, or only the shops' main façade and roof on floor 0. The
  left-hand legend toggles each wall/slab type, the terrain and the neighbour
  shades.
- Hovering names the surface type, its zone and storey. Slabs are triangulated
  with constrained Delaunay (shapely ≥ 2.1), so concave slabs and patios are
  filled exactly.

### 🐛 Ground-floor wall against an uphill neighbour typed party wall

The adiabatic test looks for the neighbour storey at the mid-height of ours,
from each building's own ground. On a sloping street a neighbour standing
higher has no storey there — our ground floor's mid-height is below its ground
— so the wall fell through to `party_wall` (an exposed, windowless façade)
while the floors above were adiabatic. Such a wall is now backed by the
neighbour's lowest storey (`_neighbour_footprint_behind`). On 1706206CG0110F
(Lleida) the 25 m north wall of the ground floor, against 1706207CG0110F standing
3.3 m higher, is now adiabatic like the floors above it. Needs a re-merge with
`force_update`.

### 🐛 Walls inside the building and a missing basement in the 3-D plot

`plot_building_3d_geometry` drew its walls on an outline shrunk to the CAT built
area, a step the thermal zones no longer take (they tile the gross footprint).
On 1706206CG0110F the ground-floor street façade was drawn running through the
shops and the entrance lobby, and 8.8 m of the real façade at the entrance had no
wall. The plot now draws the zones' envelope (`energy.envelope_wall_segments`):
the inferred walls minus any stretch inside a storey, plus walls for a storey the
inference has none for — the synthesized basement shows its terrain-contact
walls. `shrunk_wall_segments` remains as an alias.

The same retired shrink still added its setback ring to the EnergyPlus model as
`CatShade_*` shading, which now lay inside the building (a 57 m² panel at the top
of the ground floor). It is no longer added; `geometry.cat_area_shrink` and
`buffer_distance` are ignored.

### 🐛 A space inside a hole of another got exterior walls

The cell complex read only the outer ring of each face, so a space standing in a
hole of another — the communal core inside the basement garage — had its walls
typed exterior (Ground) on both sides instead of one interior wall. Holes are
read now, and a real face no space covers (a patio void) is kept as a void with
exterior walls round it, rather than handed to the nearest space. On
1706206CG0110F every wall facing another zone is now interior, and EnergyPlus
reports 2 zones not fully enclosed (was 3).

### 📝 Energy-model docs: geometry section and 3-D figure

`docs/energy-model.md` §1 now covers everything the geometry builder does: storeys
and terrain, the floorplan, the cell complex, doors, windows and shopfronts, façade
and neighbour shading, and the viewer. It also shows the simulated model of
1706206CG0110F (`docs/figures/3d_energyplus_geometry.png`), linked to the
interactive viewer `docs/figures/3d_energyplus_geometry.html`.

### 🐛 Roof missing over part of a zone

When the part of a zone not covered by the storey above fell apart into several
pieces, for example a ground-floor shop around a narrower upper block, only the
largest piece became roof; the rest of the zone was left open to the sky.
`CellComplex.from_prisms` and `_add_horizontal` now keep every piece of a slab,
roof or exposed floor. On 1706206CG0110F the two shops had 18 and 41 m² of
unroofed ceiling, and unenclosed zones in EnergyPlus dropped from 6 to 3.

### 📝 Visualisation docs with every plot

New `docs/visualisation.md` shows each plot the library draws on 1706206CG0110F,
with the call that makes it and what to read in it:

- the building on the map;
- the terrain;
- wall types and thermal zones by storey;
- the static and interactive shadow analysis;
- the 3-D building geometry, in envelope and thermal-zone views, with its
  interactive page `docs/figures/3d_building_geometry.html`;
- the 3-D EnergyPlus model;
- the scenario report.

The diagnostic plots are listed without figures. The page is linked from the
README.

### 🐛 `plot_building_reference` drew "Access blocked" tiles

OpenStreetMap refuses contextily's anonymous random user agent, so the basemap
came back as a grid of "Access blocked" tiles. The plot now identifies itself as
hypercadaster_ES.

Other fixes to the plot:

- parcel, footprint, centroids and addresses get distinct colours and a legend;
- a plain DataFrame takes `crs=`;
- `output_path=None` no longer raises a `NameError`.

### 🐛 Interactive shadow plot: polar axis was not a compass

`plot_building_shadows_analysis(..., output_path="*.html")` passed the
orientations as text. Plotly treated them as 72 categories counter-clockwise
from east, with a label on every one. They are now numeric bearings, with north
up, clockwise and a label every 45°, as in the static polar page. The terrain
contour panel's colour scale is flipped to match the static DEM: low ground
blue, high ground brown.

## [1.4.2] - 2026-11-25

### 🐛 Buildings lost their CRS with `building_parts_inference=True`

The inference results are joined onto the buildings in DuckDB by a raw
`CREATE TABLE _br_merged AS …` statement, which records no CRS in `_meta`, so
`read_gdf` returned the buildings with `crs=None`. Buildings without a
CartoCiudad address then failed to take theirs from the cadastral Address layer
(`ValueError: Must pass either crs or epsg.` in `join_cadaster_building`; e.g.
0354404CG3305N in Cubells, 25095). The CRS the buildings had before the
round-trip is now set back on the frame read from `_br_merged`.

### 🐛 `buildings` upsert failed after switching to `use_CAT_files=True`

With CAT files, the undeveloped parcels appended to the buildings have no
inference values, so boolean columns such as `br__detached` became `object`
with nulls and `write_gdf` pickled them to BLOB. Upserting into a `buildings`
table created by an earlier run without CAT, where the column is BOOLEAN,
failed with `Conversion Error: Unimplemented type for cast (BLOB -> BOOLEAN)`
(the opposite order failed the same way). Boolean columns with nulls are now
written as nullable BOOLEAN.

### 🐛 EnergyPlus IDD did not match the installed engine

`_default_idd_path` only looked in `/usr/local` and `/opt`, so on macOS and
Windows it fell back to the V9.2 IDD bundled with eppy; the IDF was then
written as version 9.2 and `idf.run()` looked for a non-existent
`EnergyPlus-9-2-0` install. It also picked the "latest" install by string order
(9.6 over 24.1). The IDD now comes, in order, from `HC_ENERGYPLUS_IDD`, the
`energyplus` executable on `PATH`, the highest-version install under
`/Applications`, `/usr/local`, `/opt` or `C:/EnergyPlusV*`, and only then from
eppy.

### 🐛 `build_energy_model` + `idf.run()` started the year on a Sunday

The RunPeriod's *Day of Week for Start Day* was only set by
`run_behavior_scenarios`; a model built with `build_energy_model` and run directly
left it blank, so EnergyPlus took 1 January as a Sunday whatever the weather year
and every weekend schedule ran on the wrong days (2022 weather: Sunday instead of
Saturday). `build_energy_model` now sets it from the attached EPW's year, as
`run_behavior_scenarios` already did.

### 🧊 `plot_idf_geometry` draws with three.js

The IDF viewer is now a standalone three.js page (pinned 0.160.0, loaded from
jsDelivr) instead of a plotly figure. It keeps the per-category colours, the
transparencies and the true 1:1:1 metre scale, frames the camera on the building,
draws a ground grid, shows the category under the cursor and toggles categories
from the legend, which counts the surfaces of each.

- Surfaces are layered so the picture reads correctly: windows and doors are drawn
  first, on top of their own wall, and anything in front of them (walls, shading)
  is blended over them; the roof is blended last, over everything it covers.
- The `Shading` category is split into `Shading: building` (the building's own
  reveals, balconies and awnings, drawn with `opacity`) and
  `Shading: neighbours` (the `Shade_F*` context panels, drawn with
  `shading_opacity`).
- `show=True` serves the page from a one-shot local HTTP server, so it also opens
  from PyCharm's remote-dev console, whose browser hook rejects `file://` links.

**Breaking:** it returns an `IDFGeometryView` (`.html`, `.path`, `.show()`, rendered
inline in Jupyter) instead of a plotly `Figure`. Opening the page needs an internet
connection to load three.js, and a browser with WebGL; a failure to load is shown
in the page's panel.

### ⬆️ social_ES 1.0.4

INE now serves some of the per-province census-tract population tables with an
English `Period` column instead of `Periodo`, which `social_ES` 1.0.3 did not
map. The whole-Spain population download stopped with `KeyError: 'Period'` and
every `ec__*` (Essential Characteristics) column was skipped. `social_ES` 1.0.4
maps it; `install_requires` is now `social_ES>=1.0.4` and `requirements.txt`
pins 1.0.4.

## [1.4.1] - 2026-11-24

### 🐛 CAT spaces collapsed to one theoretical space per building

`parse_CAT_file` stores blank fixed-width fields as null since the CAT parser
started converting `""` to `None`, but `parse_horizontal_division_buildings_CAT_files`
still assumed blank text was `""`: its `distribution_method_for_communal_areas == ""`
filter matched no record, the string concatenations that build space
references produced nulls, and the floor sort compared `None` with `str`. Every
municipality whose CAT file was parsed from scratch after that change lost its
horizontal division, and `add_theoretical_CAT_spaces` then filled each building
with a single space whose reference is the building's own (on Lleida province,
173,967 rows instead of ~415,000 spaces; parquet caches written earlier still
held `""` and were unaffected). Text columns of record types 14 and 15 are now
filled with `""` on entry, so old and new caches parse identically. The street
number and km casts of the address now leave a blank value empty, as they do
for an all-zero one, instead of failing on it (a space with no address, as in
Santa Maria de Palautordera, 08259).

Re-running affected municipalities needs the CAT tables cached in
`building_results.duckdb` cleared first (`hc.utils.clear_cat_cache(wd)`).

### 🐛 DuckDB columns created from all-null data could not be written again

When the first batch written to a table carried a column that was entirely
`None`, DuckDB typed it as `NULL`, and later batches with real values for that
column failed to cast. `write_gdf` now retypes such a column to the incoming
type before inserting.

### 🧹 Log output

The `[FLAT]` progress messages of `flat_gdf_to_building_spaces_resolution` now
end with a newline, so each one prints on its own line.

### ⚙️ Automatic PyPI releases

New GitHub Actions workflow (`.github/workflows/publish.yml`): a push to `main`
that bumps `VERSION` in `setup.py` builds the package, publishes it to PyPI via
trusted publishing, tags the commit as `v<VERSION>` and creates the GitHub
release, with this changelog's section for that version as release notes and the
built wheel and sdist attached. Pushes that don't change the version publish
nothing.

## [1.4.0] - 2026-11-17

### 🦆 DuckDB 2.0 support

The persistence layer (`_db.py`) now runs on duckdb 2.x as well as 1.5;
`install_requires` is `duckdb>=1.5.3,<3` and `requirements.txt` pins 2.0.0.
duckdb 2.0 changed two connection semantics the layer relied on, and both broke
the inference merge:

- **Partially-read results block the connection.** A result read with
  `fetchone()` now counts as unfinished, and a later `register()` / `sql()` on
  the same connection raises `ResourceInUseException`. The merge hit this right
  after `ResultsHandle.br_count()`, when it registers `_building_slim` on the
  same connection. Single-row reads now go through `_db.fetch_first`, which
  consumes the whole result. An abandoned `read_df_safe_chunks` stream releases
  its result as well.
- **A failed statement aborts the transaction.** Phase A ingests each shard
  under `BEGIN TRANSACTION`, and `ingest_shard_table` probed the central table
  with a `DESCRIBE` inside `try`/`except`. On the first shard that table doesn't
  exist yet, so the probe aborted the transaction, every zone rolled back, and
  Phase A aggregated nothing. Table existence (there and in `write_gdf`'s
  upsert) is now a catalog lookup scoped to the current database. The
  column-widening fallbacks re-raise their real error when it has left the
  transaction aborted, instead of continuing into a dead transaction.

Also: `ResultsHandle.sbr_relation()` / `br_relation()` now return real lazy
relations, as their annotations always said, instead of the connection with a
pending result. New offline tests (`tests/test_db_layer.py`) cover these call
sequences on either duckdb major.

### 🐛 Mixed-type columns decoded by whichever row came first

When zones disagree on a column's type, `ingest_shard_table` widens the central
column to BLOB. The column then holds text-encoded values from early shards and
pickles from later ones (e.g. `br__parcel_main_orientation`, a mix of float and
numeric-string orientations). `read_gdf`, `read_df_safe` and
`read_df_safe_chunks` chose a decoding for the *whole* column from its first
non-null value. With `preserve_insertion_order = false` that row is arbitrary,
so on a real Lleida municipality (25011) the merge either returned ~2,000 raw
pickle blobs in the column, or crashed in the `buildings` upsert
(`Failed to cast value: DOUBLE -> BLOB`). Which one happened depended on row
order, on either duckdb major. Decoding is now per value: pickles are always
rehydrated, and `read_gdf` decodes the remaining bytes to `str` when all of them
are UTF-8 text. On the write side (`write_gdf`, `write_df_safe`), a column is
passed through as plain text or binary only when every value is a `str` (or
every value is bytes); any mixed column is pickled whole.

Note: duckdb 1.5 cannot open database files written by duckdb 2.0, so a
`building_results.duckdb` (or shard cache) touched by 2.0 can't be read again
after downgrading to 1.5.

### 🐛 Buildings without a CartoCiudad address were dropped

`join_cadaster_building` left-joined buildings onto CartoCiudad addresses, so any
cadastral building with no CartoCiudad address point disappeared from the merge
(e.g. `0354404CG3305N`, a residential building in Cubells, 25095). Those
buildings are now appended to the merge:

- **With the cadastral address when there is one.** The INSPIRE Address layer
  is downloaded again (`cadaster/address/`), only as this fallback, and read by
  a new, slim `mergers.get_cadaster_address`. It returns the same columns as the
  CartoCiudad reader, with `address_source = "Catastro INSPIRE"`. These
  addresses are often "S-N" (no number) on the cadastral street, e.g.
  `0354404CG3305N` -> CALLE CALVARI S-N, 25737. On Cubells, 41 previously
  dropped buildings get one.
- **Then with the CAT parcel record** (when `use_CAT_files=True`). The new
  `mergers.get_CAT_address` reads record type 11 from the urban **and rural**
  CAT files (`{province}_R_*_CAT`, next to the `_U_` folder). Rural buildings,
  which the INSPIRE Address layer mostly skips, get the cadastre's rural
  address: `25095A00100086` -> PARAJE TRILLA, POLIGONO 1 PARCELA 86, 25737,
  located at the CAT parcel point. `address_source = "Catastro CAT"`. On
  Cubells this covers the 108 buildings the INSPIRE step left address-less,
  so every building there now has an address.
- **Address-less otherwise.** Address columns are null, `cadaster_code` comes
  from the building, and `address_location` falls back to the parcel centroid.

Also:
- `downloaders.parse_CAT_file` takes `cat_kind="U"|"R"` (rural tables are
  cached as `{code}_R_{type}.parquet`; urban cache names are unchanged) and
  `wait_timeout` (0 = don't wait for a missing file to be uploaded).
- CAT type-11 coordinates are parsed as Float64 instead of Float32, which
  rounded the y coordinate to about 0.3 m.
- `street_type_names` gains the Catastro code `DS` -> `DISEMINADO`.

### ⚡ Essential characteristics no longer re-reads the whole-Spain census

`social_ES`'s `EssentialCharacteristicsOfPopulationAndHouseholds` calls
`PopulationCensus(wd=wd)` and `HouseholdIncomeDistributionAtlas(wd=wd)` for all
of Spain internally, then inner-joins them onto the buildings. With the
`essential_characteristics` dataset on, the merge re-scraped the INE
population-census metadata and re-read all 52 provincial files a second time
(the duplicate "Reading the metadata to gather the INE population census"
line), and estimated the income/nationality distributions row by row for every
census tract in Spain. `join_social_ES` now hands its already-fetched
population table to `join_essential_characteristics` (new `population=`
argument), and both internal reads are scoped to the enriched municipalities
for the duration of the call (`social._scoped_ec_sources`). The result is
unchanged, because the inner join kept only those municipalities anyway.

### 🗑️ Removed: `utils.kml_to_geojson`, fiona and fastkml

`utils.kml_to_geojson` was unused and is removed. It was the only user of
`fastkml`. `fiona` was used only to list a GeoPackage's layers, which
`get_streets_open_street_maps` now does with `pyogrio.list_layers`. Both
packages are dropped from `install_requires` and `requirements.txt`.

### 📝 Docs

Address fallback, `address_source` values and the urban + rural CAT folder
layout documented (data sources, output schema, configuration); DuckDB 1.5/2.x
compatibility note in the quick start. README version updated to 1.4.0.

## [1.3.2] - 2026-11-09

### 🔒 Security: vulnerable dependency pins bumped

GitHub Dependabot reported 88 advisories (6 critical, 51 high) against the
pinned `requirements.txt`. Every affected package is now pinned to a patched
release, and the matching `install_requires` floors in `setup.py` were raised so
a fresh `pip install` can no longer resolve to a vulnerable version:

| package | before | after |
|---|---|---|
| pillow | 12.0.0 | 13.0.0 |
| certifi | 2025.11.12 | 2026.10.23 |
| aiohttp | 3.14.1 | 3.14.5 |
| urllib3 | 2.6.2 | 2.8.0 |
| requests | 2.32.5 | 2.34.2 |
| idna | 3.11 | 3.20 |
| soupsieve | 2.8 | 2.9.0 |
| lxml | 6.0.2 | 6.1.3 |
| pyarrow | 22.0.0 | 23.0.1 |
| fsspec | 2025.12.0 | 2026.6.0 |
| geopandas | 1.0.1 | 1.1.2 |

The `geopandas` cap moves from `<1.1` to `>=1.1.2,<1.2`; the old cap excluded
the only patched release line.

### 🐛 Undeclared dependencies broke clean installs

- `contextily` is imported at module level in `utils.py` but was never declared,
  so `import hypercadaster_ES` failed with `ModuleNotFoundError` on a fresh
  environment (affects the published 1.3.1 wheel). Now in `install_requires`.
- `plotly` is used by the energy-scenario HTML reports and interactive plots but
  was never declared. Now in `install_requires`.
- The weather module imports `pvlib`, `cdsapi` and `xarray` at module level, and
  opens ERA5 GRIB files through xarray's `cfgrib` engine; none of the four was
  declared, so `import hypercadaster_ES` also failed on them. All are now in
  `install_requires`.
- `requirements.txt` pinned `social_ES==1.0.0` while `setup.py` requires
  `>=1.0.3`; the pin is aligned to `1.0.3`.

### 📌 duckdb capped below 2.0

`duckdb>=1.5.3` had no upper bound, so a fresh install resolved to duckdb 2.0,
which breaks the persistence layer: the connection object no longer has `.pl()`,
and a connection with an unfinished result (e.g. after `fetchone()`) rejects
further queries. In the CAT cache these errors were swallowed by the fallback
path, so every read silently missed and each municipality was re-parsed.
`install_requires` now pins `duckdb>=1.5.3,<2` until the DuckDB layer is ported;
`cat_cache_read` already uses the version-portable relation API
(`con.sql(..., params=...).pl()`).

### 📝 Docs

README badges and footer updated (Python 3.12+, version 1.3.2).

## [1.3.1] - 2026-09-07

### 🐛 Flattening to building-space resolution no longer scales memory with total spaces

`flat_gdf_to_building_spaces_resolution` materialised one Python dict per
building space — building-level context included — into a single list before
building the DataFrame, so peak RAM grew with the *total* number of building
spaces in the municipality (the Barcelona-scale OOM path). It now counts the
output rows first and then assembles them in chunks, releasing each chunk's
intermediates and forcing a garbage collection between chunks. Progress
(per-space columns, chunk boundaries, total record count) is logged to stderr
so long merges are no longer silent.

### 🧹 Empty and malformed values in the CAT parser

`parse_CAT_file` now skips blank/whitespace-only lines and lines whose first
two characters are not a valid numeric record type instead of feeding them to
the schema splitter, and maps empty strings to nulls when building each
dataset's DataFrame — a single short or truncated line no longer aborts the
whole municipality parse.

### 🔧 Robustness

- `join_cadaster_building` slices `year_of_construction` as an explicit string
  (`astype('string').str[:4]`) and only when the column is present, instead of
  assuming `.str` access on whatever dtype the file produced.
- Removed unused top-level `import psutil` / `import gc` from `mergers.py`.
  `psutil` was never declared in `install_requires`, so a fresh
  `pip install` aborted at `import hypercadaster_ES` with
  `ModuleNotFoundError: No module named 'psutil'`.

## [1.3.0] - 2026-08-07

### 🧹 One occupant engine (breaking: `residential_behavior` config keys removed)

There were **two** behaviour models. `build_energy_model` wrote thermostats, HVAC
availability and `ZoneVentilation` objects from the `behaviors:` block; then
`run_behavior_scenarios` copied that model, **deleted every `ZoneVentilation`
object** and re-authored setpoints, availability, occupancy and ventilation from
scratch. Every key of the first model was overwritten before a single KPI was
computed — editing them changed nothing.

`_apply_residential_behavior` is now `_assign_residential_behavior` and authors
**nothing**: it assigns the archetype and returns the map. Both entry points then
call one `_wire_occupant_model`, so the .idf that is written, plotted and simulated
all carry the same wiring, and `build_energy_model` returns a **complete, simulable
model** rather than a shell the scenarios replaced.

**Removed from `residential_behavior`** (they were read only by the discarded
engine): `behaviors.*.heating` / `.cooling` / `.hvac_availability` /
`.ventilation_ach` / `.ventilation_schedule`, the whole `ventilation_schedules`
block, `occupancy_periods`, and `assignment.household_buckets` /
`.period_weights`. `behaviors:` is now four `description:` entries saying where
each archetype is wired — an archetype is a set of branches in the engine, and the
numbers live in `hvac:`, `residential_cte:` and the airing blocks.

Consequences worth stating:

- **Occupancy is per BUILDING, not per dwelling.** The per-dwelling period draw
  (`nights_workdays` / `days` / `all_day` / `weekends_away` by household size) is
  gone. It has moved no KPI since occupancy moved to the census tract's Time Use
  Survey agenda, with one stylised profile as the fallback.
  `residential_period=` is still accepted and now documented as ignored.
- **`hvac.always_on: {heating: 21, cooling: 24}`** is new. That archetype's
  setpoints used to live in `behaviors`; it now has its own thermostat, so it
  works in the unified engine instead of inheriting whatever ran last.
- **`always_on` and `passive` stay** as extension points — no default scenario
  uses them, but `build_energy_model(residential_behavior=…)` and a custom
  `scenarios=` dict both reach them. The yaml now says so.
- **The EPW is attached BEFORE the systems are built.** The occupant engine and the
  persiana control take their seasons from the weather and fall back to a fixed
  month split without it — and since the schedule writers no-op on an existing
  name, a model wired before the weather was attached kept that fallback through
  every scenario. The conservation-status infiltration factor moved to build time
  for the opposite reason: it scales in place, so a second pass would square it.
- Dead code removed: `_apply_summer_night_purge`, `_apply_random_dwelling_behavior`
  (both superseded and already unreachable).

### 📖 New: `docs/energy-model.md`

A single page explaining how the EnergyPlus model is assembled and **why** — the
geometry and envelope pipeline, weather-derived seasons, the one occupant engine,
the occupancy source, the archetypes, the four ventilation routes, the scenarios
and their invariants, and the KPI definitions. Linked from the README and from the
energy sections of the quick-start, configuration and library-structure pages.

While writing it, three dead keys came out of `_DEFAULT_SCENARIOS`:
`random_ventilation`, `random_hvac_use` and `seasonal_setpoints`. Nothing had read
them since the behaviour model was unified — the stochastic ventilation they named
is now part of the unaware archetype itself — and `period` went with the
per-dwelling occupancy period. A scenario spec is now four keys: `behavior`,
`free_floating`, `mix_aware_unaware`, `residential_only`, pinned by a test so none
can creep back.

### 📐 The occupied hours are one set of hours, not six

Every comfort, CO₂ and air-change KPI (report figures 6.1–7.4 and the raw
psychrometric chart) is taken over the OCCUPIED hours — and each scenario was
taking them over **its own** People output. A percentage of discomfort over one
occupancy is not comparable with the same percentage over another, so every column
of the comparison was answering a slightly different question.

The mask is now imposed from outside the run: the census tract's Time Use Survey
week, the same agenda that drives the setpoints and the airings, for every
scenario. The normative `cte` case is the exception — it carries no occupancy
profile of its own, so its KPIs are taken over **all** hours rather than over an
occupancy the standard never defines. Without a survey agenda for the tract the
KPIs fall back to the run's People output as before, and say so in the log.

New `_time_use_occupied_mask` (agenda → `{day_type: spans}`) and `_hourly_occupied`
(mask + calendar → hourly boolean); `_zone_scenario_kpis` takes `occupied_mask=`.

### 📅 Figure 5 is now an average WEEK

*"Occupancy of people, daily mean"* → **"Occupancy of people, average week"**: 168
points, Monday 00h to Sunday 23h, each hour-of-week averaged across the run.
Occupancy is a weekly rhythm, and a daily mean flattened the one thing worth
seeing — who is home at 03:00, who leaves at nine, how Saturday differs from
Tuesday — into a single number a day, on a year-long axis that hid what was left.
New `reporting._fig_weekly_profile`, with dotted day boundaries and weekday ticks.

### 👥 One occupancy definition, everywhere

The thermostat and the airings were reading **different** occupancies: window
openings and the windows-open HVAC gate followed the census tract's INE Time Use
Survey week where it was available, while the adaptive setpoints followed a
hard-coded stylised profile. In a building with a survey agenda the model was
conditioning for a household that comes home at 14:00 while ventilating for one
that comes home at 18:00.

There is now ONE occupancy source per dwelling, used for everything the occupant
does — setpoints, HVAC availability, and every window opening:

1. the census tract's Time Use Survey week, where it reaches the building;
2. `_AWARE_OCCUPIED_SPANS` otherwise (weekdays home 00–09, 14–16, 19–24; weekends
   all day).

`_apply_occupant_control` records which applies to each zone (`idf._hc_occ_tag`)
along with the masks themselves, and the adaptive thermostat groups its zones by
it — so a building whose survey covers only some behaviours gets one thermostat per
mask (`SP_ADAPT_HEAT_TUS` / `_STY`) rather than one mask imposed on all of them.

`_AVAIL_PRESENT`, the stylised "someone is home" availability, is now **generated**
from `_AWARE_OCCUPIED_SPANS` instead of written out by hand — that duplication is
exactly how a model ends up conditioning for one occupancy and ventilating for
another.

Note the UNAWARE availability is deliberately *not* occupancy: that archetype
leaves the HVAC on through every WAKING hour, at home or not, which is what makes
it the unaware one. Its window openings are gated on occupancy like everyone
else's — you cannot open a window you are not standing next to.

### 🔥 The aware system starts an hour early

`residential_behavior.aware_preconditioning` (`lead_minutes: 60`) pulls the start
of every comfort period of the AWARE/PASSIVE thermostat forward, so the system is
already working when the household walks in — and when it wakes — rather than
starting from a setback dwelling at the moment somebody arrives. That is what a
thermostat with a schedule on it actually does; without it the occupant's first
hour home was always spent recovering.

Heating and cooling alike. With the defaults the weekday heating setpoint arrives
at 06:00 (home 07:00), 13:00 (home 14:00) and 18:00 (home 19:00):

```
For: Weekdays
  Until: 06:00,16    Until: 13:00,16    Until: 18:00,16    Until: 24:00,16
  Until: 09:00,21    Until: 16:00,21    Until: 23:00,21
```

### 🚪 Nobody opens a window in a dwelling they are not in

**Every window opening is now gated on OCCUPANCY** — the aware hygiene, midday and
night-purge airings, and the unaware daytime and night ones alike. Each opening is
intersected, per day type, with the hours somebody is home. Ungated they ran on the
clock alone, so an 08:30 airing (or a random burst at 11:00) happened just the same
on a weekday when the flat was empty from nine to two, ventilating — and in winter
cooling — nobody.

The mask is the census tract's Time Use Survey week where it drives the dwelling
and the stylised presence profile otherwise, so the airing schedules are built once
per source (at most two per building) and picked per zone. The "HVAC off while a
window is open" availability is derived from the *same* gated spans, or it would
idle the system for airings that no longer happen.

**The heating-season hygiene airing moved to the middle of the day**, 15 minutes in
a `heating_window: ["13:00", "14:00"]`. Airing at 08:30 and again at 20:30 in
January opens the dwelling at the two coldest hours it is awake for. It is a BAND
plus a duration, not a fixed time: gated on occupancy, an airing pinned to 13:00
sharp would never fire on a day the household is out until two, so it is placed at
the first quarter-hour of the band the dwelling is actually occupied.

**The unaware occupant airs half as often in the heating season**
(`unaware_day_ventilation.heating_factor: 0.5`) — a cold day is a day you open the
window less; this occupant is careless, not immune to the weather. Randomised
rounding again, so the half is exact across the building.

⚠️ **Interaction to be aware of:** the default 13:00–14:00 band and the *stylised*
presence profile do not overlap on weekdays (that profile has the household out
09:00–14:00), so where the Time Use Survey does not reach the tract the winter
hygiene airing lands at weekends only. Widen the band to `["13:00", "16:00"]` to
have it fall in the comida hours on weekdays too.

### 🐛 The report's daily HVAC series was a flat zero

Figure 3 (*HVAC energy, daily total*) drew nothing for any scenario, while the KPI
table above it showed a real `thermal_demand_kwh_m2`.

ExpandObjects reports the ideal-loads variables under the **system** it built —
`FLAT_F1 IDEAL LOADS AIR SYSTEM:Zone Ideal Loads Supply Air Total Heating Energy` —
not under the zone. `_hourly_building_series` matched the output key against the
kept zone names **exactly**, so every HVAC column was dropped the moment `zones`
was passed, which is always: the report keeps each use apart. With no columns
matched, `_sum_kwh` returns zeros, and the plot was honest about a series that had
been filtered away.

The zone filter now accepts a key that starts with a kept zone name at a space
boundary — the same rule `energy._zone_column` already used to find those columns
for the KPIs, which is exactly why the table and the plot disagreed.

### 🛌 Nobody holds 21 °C in their sleep

**The AWARE/PASSIVE heating setpoint now sets back through the night**
(`residential_behavior.aware_night_setback`, 23:00–07:00 → `hvac.aware_setback.
heating`). The adaptive thermostat sets back when the dwelling is *empty*, which
never happens at night — the household is at its fullest at 03:00, so it read as
occupied and held the full comfort setpoint until morning. Eight sleeping hours at
21 °C is a large share of the winter demand, spent on hours nobody is awake to
feel.

Cooling is deliberately untouched: in the cooling season this occupant is already
purging the night with the windows open and the HVAC off, so a cooling setback
would gate hours that are not conditioned anyway.

**The UNAWARE occupant now FORGETS to switch the HVAC off on some nights**
(`unaware_night_hvac.nights_fraction: 0.25`). It leaves the system on through every
waking hour and it went off overnight, every night, without exception — so the
careless dwelling came out looking better overnight than the careful one, which is
backwards. Forgetting is the archetype's defining failure.

Drawn per dwelling as whole nights of the week, on a random stream independent of
the nights the same occupant sleeps with the windows open: it may well leave both
the heating on and a window open on the same night. They do not coordinate. New
`_split_day_blocks` / `_join_day_blocks` rewrite a single day type of a
`Schedule:Compact` in place, so this works on the survey-driven per-weekday
availability as well as the stylised one, with every day type still named exactly
once (naming one twice is an EnergyPlus error).

### 🪟 The aware occupant does not heat an open dwelling

`aware` and `passive` now have their HVAC switched **off while the windows are
open** — a new `AVAIL_AWARE_WINDOWS` availability schedule built as the complement
of that season's airings (hygiene + midday while heating and in-between, hygiene +
night purge while cooling). Leaving the thermostat live through an airing had the
ideal-loads system paying for the air the occupant had just decided to throw away.

Because it is a schedule rather than an EMS program, the outdoor-gated midday
airing idles the HVAC for its slot even on a day too cold for the window to open.
That is the smaller error; heating with the window open on every mild day was the
larger one. Relatedly, `midday_ventilation.periods` is now `14:00–14:15`: on the
4-per-hour timestep EnergyPlus rounded the old 20 minutes anyway, so the config was
claiming a duration that was never simulated.

**`unaware_night_ventilation.seasons` is now `[cooling]` only.** Sleeping with the
windows open is a hot-night habit; the in-between season is mild precisely because
the night is already cool, so an unattended 8-hour opening there dumps heat the
dwelling wanted.

### 🌙 The night, at the window: three corrections

**The UNAWARE occupant's daytime airings are drawn, not hard-coded.** They were
fixed at exactly three openings of exactly 15 minutes, so every unaware dwelling
in Spain aired for the same 45 minutes a day and only the hours differed. New
`residential_behavior.unaware_day_ventilation` — `openings_per_day: [1, 3]`,
`duration_minutes: [15, 30]`, inside an `hours: ["08:00", "22:00"]` band you can
narrow. Both are drawn per dwelling, they start on the hour (at most one an hour),
and durations are **snapped to the simulation timestep** since EnergyPlus rounds a
sub-timestep `Until:` anyway — the config now says what will actually run.

**The UNAWARE occupant now sleeps with the windows open some of the time.** It was
modelled as sealed from dusk to dawn — three 15-minute daytime bursts and nothing
else — which put its night-time CO₂ above every other archetype's for a reason
that was an artefact of the model, not of the behaviour. New
`residential_behavior.unaware_night_ventilation`:

```yaml
unaware_night_ventilation:
  nights_fraction: 0.30            # share of nights with the windows open
  periods: [["00:00", "08:00"]]
  seasons: [cooling, in_between]   # not January
```

The share is drawn **per dwelling**, seeded by the zone name, and realised as
whole nights of the week — a dwelling gets 2 or 3 nights, randomised so that the
0.30 is exact across the *building* rather than rounded in every dwelling. It
reaches `unaware`, `unaware_ff` and the unaware share of `random_mix`.

**The AWARE night purge is no longer gated on the indoor temperature.** It carried
`min_indoor: 22 °C` + a 1 K indoor–outdoor delta, which made the opening a
*thermostat* rather than a habit — and the household is **asleep**: nothing
reopens or recloses a window when the room crosses a threshold at 04:00. The
decision is made at bedtime and holds until morning (`night_purge.periods`).

That gate was also breaking a scenario invariant. A free-floating dwelling drifts
warmer than a conditioned one, so an indoor-temperature gate opened `aware_ff`'s
windows for **more hours** than `aware`'s — the two must differ *only* by the HVAC
being off. They now do, on the ventilation side.

**No medians on the outdoor-air rates.** An air change rate is a FLOW, and the
median of a series that is 0 for twenty hours and 4 ACH for one is 0 — a reading
that describes a dwelling which never opens a window, which is the one thing the
number is asked. `ach_total_p50_*` is **gone**, replaced by `ach_total_mean_*`;
`_ACH_PERCENTILES` is now `(10, 20, 80, 90)` and the report's spread chart (8.1)
marks the **mean**. The two route columns were already means. Temperatures keep
their median, where it means what it says.

### 🎛️ …and the setpoints follow it (`comfort_zone.setpoints`)

Measuring against the comfort field while steering by the adaptive band left the
model marking hours comfortable on the criterion that produced them and far
outside the field on the same hours. The AWARE/PASSIVE thermostat is now
**confined** to the field:

- **Temperature.** The adaptive tracking is kept and simply bounded — the setpoint
  still follows the running-mean outdoor temperature, but stops at the field's
  edge (20.5 / 25.5 °C with `margin_c: 0.5`, taken off both ends because the
  thermostat holds AIR temperature while the criterion is on OPERATIVE). The
  occupant still adapts to the climate; it just no longer adapts out of comfort.
- **Both ends are confined, with a `min_deadband_c`.** Flooring the heating
  setpoint while only capping the cooling one is not enough: in a hot week the
  adaptive heating setpoint climbs past the ceiling and EnergyPlus dies on the
  inversion (*"Effective heating set-point higher than effective cooling
  set-point"*). Found by simulating, not by reading.
- **Humidity**, via the ideal-loads humidistat — on the TEMPLATE's setpoint
  fields, because ExpandObjects writes the `ZoneControl:Humidistat` itself and a
  second one is a fatal duplicate. Default `dehumidification`: a Spanish dwelling
  has a cooling coil, not a humidifier, so the 30 % floor is reported but not
  conditioned for.
- **`humidity_setpoint: field`.** A humidistat holds a relative humidity, but the
  field's ceiling is the tightest of the RH, absolute-humidity and enthalpy
  bounds — above ~22.3 °C that is the enthalpy line. Held at the bare `rh_max` of
  65 % the dwelling still sits outside the zone the setpoints exist to deliver;
  the field's effective ceiling at the 25.5 °C cooling setpoint is **47.1 % RH**.
- The income-driven offset is applied **after** the confinement, so an energy-poor
  household still underheats — confining the comfort *target* must not quietly
  erase a modelled behaviour.

Simulated on the reference building (`aware`, 2021, occupied hours):

| | in the comfort field | too warm | too humid | heating | cooling |
|---|---|---|---|---|---|
| adaptive band only | 29.7 % | 28.7 % | 25.1 % | 33.1 MWh | 9.6 MWh |
| confined + humidistat | **37.6 %** | 20.1 % | 18.5 % | 34.6 MWh | **26.9 MWh** |

Holding the field nearly triples the cooling demand. That is the honest price of
the criterion, and it is now visible instead of avoided by a setpoint that drifted
with the weather.

### 🎯 Extended thermal comfort — the Mollier h-x comfort field, not a temperature band

Comfort was assessed on temperature alone (the EN 16798-1 adaptive band), which is
a 1-D criterion drawn on a 2-D chart. It now also uses the **extended comfort
zone** — the classic Mollier h-x comfort field of EN ISO 7730 / DIN 1946-2 /
ASHRAE 55 ([source](https://www.andivi.com/comfort-zone-indoor-en-iso773-din-1960-ashrae-standard-55/)) —
configurable under `comfort_zone`:

| bound | default |
|---|---|
| operative temperature | 20–26 °C |
| relative humidity | 30–65 % |
| absolute humidity | ≤ 11.5 g/kg |
| enthalpy | 30–50 kJ/kg |

The field is a **polygon, not a rectangle**: every bound is evaluated at every
temperature and the tightest wins, so the zone re-derives itself from the config
instead of carrying hard-coded vertices. With the defaults the 65 % RH ceiling
governs up to ≈22.3 °C, the 50 kJ/kg enthalpy line takes over above it, and the
11.5 g/kg cap never binds — which is exactly the bent top edge the standard's
diagram shows.

- **`energy.comfort_zone_polygon()`**, `_outside_comfort_zone()`,
  `_comfort_zone_humidity_limits()` and the psychrometrics (`_p_sat`,
  `_humidity_ratio`, `_relative_humidity`, `_moist_air_enthalpy`) now live in
  `energy.py` with the rest of the physics; `reporting.py` draws the model rather
  than defining a second copy of it, so the chart and the table cannot disagree.
- **New KPI columns** `pct_hours_out_of_comfort_zone_day` / `_night`, beside the
  existing adaptive `pct_hours_out_of_comfort_*`, and report figures **6.3/6.4**.
- The psychrometric chart's filled region is now the comfort zone (the criterion
  behind its `% in zone`); the adaptive band is drawn as a **dashed outline**,
  because a temperature-only criterion has nothing to say about the vertical axis.

**Both criteria are kept, because they disagree and the disagreement is the
finding.** On the reference building the aware occupant spends **82 %** of its
occupied hours inside the climate-relative adaptive band but only **28 %** inside
the static comfort field — the field caps at 26 °C, which a Lleida summer simply
exceeds. That gap is the argument for the adaptive model, and it is now visible
rather than assumed.

`_aggregate_scenario_kpis` also stopped indexing records with `[]`, so a KPI added
later can no longer make the aggregator raise on an older record.

### 🌡️ Thermal comfort on a psychrometric chart, by season and by occupant

A temperature cannot say whether a dwelling was comfortable: 26 °C at 8 g/kg and
26 °C at 16 g/kg are different rooms to be in. The report's raw section gains
**2. Thermal comfort, psychrometric** — every OCCUPIED hour as a point in
(operative temperature, humidity ratio), one colour per occupant, over the
EN 16798-1 adaptive band, with buttons for *whole year / heating / in_between /
cooling*.

- **x is OPERATIVE temperature**, not dry-bulb: it is what the adaptive criterion
  is defined on (and what ASHRAE 55's graphical method plots), and it carries the
  radiant half of comfort a dry-bulb chart drops. **y is humidity ratio**, so the
  constant-RH curves are the background nomogram and equal vertical distances mean
  equal water.
- The shaded band is the Category II band at the **season's mean** running-mean
  outdoor temperature; the **"% in band"** beside each occupant in the legend is
  counted **hour by hour** against that hour's own band — the same arithmetic
  behind the discomfort KPIs, so the two never disagree. The EN 16798-1 12 g/kg
  humidity guidance is a dashed reference line, deliberately *not* a side of the
  band, for the same reason.
- Hours are binned onto a 0.2 °C × 0.2 g/kg grid with opacity by hours per cell,
  so the dense core of a year shows through its outliers and the page does not
  carry 50 000 raw points.
- All seasons share one frame, so the clouds can be compared between selections
  and not only within one.

**This needs a re-run.** `Zone Mean Air Humidity Ratio` is now requested from
EnergyPlus; runs made before it simply have no chart (the figure returns `None`
rather than failing).

### 🏢 One report per USE, and a ventilation system for post-CTE dwellings

**The scenario report is now written per use — `scenario_report` returns
`{use: path}`.** It used to collapse every zone into one "building" series, so the
raw hourly section answered nobody's question: in the reference building a 144 m²
parking box (no occupants, 1 ren/h) lifted the dwellings' air-change curve from
0.58 to 0.64 ACH and pulled their CO₂ from 573–627 ppm down to 519–553, towards
the outdoor background. Each use now gets `{stem}_{use}.html` over its own zones,
split by `zone_uses` (`energy.zone_use_categories(idf)`, else the builder's
`.hcmeta.json` sidecar). The non-residential pages show the `normative` run they
were summarised from, since those zones carry the same RITE user in every
scenario. `_hourly_building_series` gained a `zones=` filter (the site weather
survives it); `scenario_report` returns a dict rather than a path, and `{}` when
only a CSV was asked for.

**Post-CTE dwellings carry a DB-HS3 continuous-ventilation system, in every
scenario** (`hs3_ventilation` in the config). CTE DB-HS3 has required continuous
dwelling ventilation since the code came into force (obligatory 29-09-2006), yet
the model gave dwellings nothing but leakage — which left the *normative* `cte`
case the **worst**-ventilated of the set, its only renewal outside the CTE
summer-night airing being infiltration. A ventilation system is a property of the
building, not of the person in it, so it is added on the residential path ahead of
the per-behaviour branch and no occupant can skip it. Sized per DB-HS3 Tabla 2.1
as `max(admission, extraction)` — `occupants × 8 l/s` (5 dormitorios + 3 salas)
against `area × 0.55 l/s·m²` (baños + cocina) — which on the reference dwelling is
62 l/s ≈ **0.66 ACH**, in line with the ~0.6 ren/h rule of thumb for an HS3
system. Gated on `from_year: 2007`; an unknown construction year is treated as
non-compliant, since inventing a system a building may not have would flatter its
air quality on no evidence.

### 🪟 Awnings follow the façade bay, not the individual window

Awning adoption was hashed on the WINDOW NAME (`{wall}_win{i}`), and every floor
has its own walls — so the stack of windows sitting at one façade XY drew
independently on each storey and the awnings looked scattered up the façade. The
draw is now made once per **façade column** (`energy._window_columns`, plan
position clustered with a 0.4 m snap so a float ulp cannot split a stack), and
shared by every floor of that bay — which is how a real façade reads. The
adoption *rate* (income × conservation state) is unchanged, so the building-level
fraction of awninged windows is the same; only their arrangement is.
`shading.awning.adoption_scope` selects `column` (default), `window` (the old
per-window draw) or `building` (all-or-nothing).

### 🌙 Night shutters, a lighter summer hygiene airing, and a numbered report

**The aware occupant closes the persianas at night** in the heating and in-between
seasons — a Spanish household does, and a closed persiana plus its air gap cuts
the loss through the glazing. Heating demand **43.9 → 41.7 kWh/m²** (−5 %) with the
winter solar gain untouched (28.05 → 27.98).

Getting there took two EnergyPlus corrections, both of which failed *silently* in
the sense that the results simply carried on without the feature:

- `OnNightIfLowOuterTempAndOffDay` is not a valid enum (it is `…LowOutdoorTemp…`).
  E+ raised a Severe error, ran anyway, and the shutters never came down — the
  demand was byte-identical to the run before, which is what gave it away.
- Two **dissimilar** `WindowShadingControl` objects on one window are refused
  (`CheckWindowShadingControlSimilarForWindow`, 45 Severe errors). The night rule
  therefore rides on the control TYPE of the single control instead:
  `OnNightAndOnDayIfCoolingAndHighSolarOnWindow` shades at night always and by day
  only when cooling is called for — so the heating season keeps its sun, which is
  exactly the rule set earlier. The normative `cte` case keeps plain
  `OnIfHighSolarOnWindow`.

**The evening hygiene airing is dropped in the cooling season**
(`hygiene_ventilation.cooling_periods`): the night purge already opens the
dwelling from midnight, and a 20:00 opening on a hot evening brings in air warmer
than the room. Aware's cooling-season window ventilation 0.3 → 0.1 ACH.

**The report is numbered and reordered** into a table of contents — 1 thermal
demand … 6.1/6.2 discomfort, 7.1–7.4 outdoor air split by route *and* by day/night,
8.1/8.2 the two spreads, 9.1/9.2 CO₂ mean while occupied. New columns
`co2_mean_day` / `co2_mean_night` back the last pair (the mean, not the median,
which on a lopsided CO₂ distribution is a different number).

The raw section gains **occupancy of people, daily mean** and an **air-hygiene**
figure — CO₂ breathed, the outdoor-air change renewing it, and the excess over the
~420 ppm background that ventilation has to remove — rendered daily, over the 7
worst days, and over each of the extreme cooling and heating weeks.

### 📉 Occupancy from the survey's household SHARES, not its argmax label

`WeeklyScheduleHouseholdOccupancy` reports the *dominant* state each hour — an
argmax. Driving the occupancy from it made every hour a hard 0 or 1, and on the
reference tract that turned a Sunday where **58–84 % of households are home** into
**100 % occupied for all 24 hours**: a far harder profile than the survey
measured, and the source of an implausible weekend CO₂ peak.

The companion `WeeklyScheduleHouseholdOccupancyValue` gives the actual shares, and
`social.time_use_household_occupancy` was already fetching them. They now drive:

- **occupancy** — the fraction of households at home (`Sleeping + WithActivity`);
- **gains** — the share-weighted blend of the three per-state gain fractions;
- **metabolic rate** — that of those *at home*, split between asleep and awake.

The two binary decisions (HVAC availability for `aware` and `unaware`) still come
from a threshold on the share, where a yes/no is what is wanted. Without shares it
falls back to the argmax unchanged.

Weekend CO₂ excess over the weekday baseline, daily mean:

| | before | after |
|---|---|---|
| `aware`, Sunday | +72 ppm | **+26** |
| `unaware`, Sunday | +71 ppm | **+22** |

Still there — Sunday genuinely has 73 % of households home against 33–45 % on a
weekday — but no longer a cliff.

### 🌤️ The aware occupant now airs at midday in winter too

The midday airing was gated at **outdoor > 20 °C**, which in a Lleida January never
fires, so the aware occupant had no midday airing at all in the heating season.
The gate is now 12 °C and the airing runs in the **heating and in-between** seasons
as well as cooling (`residential_behavior.midday_ventilation`). The mild season is
when opening a window is cheapest, and the occupant who cares about air quality is
exactly the one who does it.

### 📊 Hourly CO₂ for the cooling and heating weeks; ACH everywhere

The hourly CO₂-and-air-change figure now also renders over the **worst cooling
week** and the **worst heating week**, beside the temperature/demand panels for
the same days — so the windows opened (or not) for temperature can be read
against what they did for the air. The unit label is **ACH** throughout, replacing
`1/h`.

> The Sunday dip in the building-average air change is **real and correct**: the
> ground-floor shop is shut on Sundays, so its RITE mechanical ventilation stops
> (0.89 → 0.00 ACH), pulling the whole-building mean from 0.55 to 0.39. The
> dwellings' own air change is unchanged; the raw-output charts average every
> zone, commercial included.

### 📅 The weekly schedules were running two days off the calendar

`RunPeriod`'s **Day of Week for Start Day** was left blank, so EnergyPlus assumed
1 January is a **Sunday**. With 2021 weather — 1 January was a **Friday** — every
`For: Saturday` / `For: Sunday` block ran two days early. The Time Use Survey
occupancy agenda is the main casualty: its Saturday (22 occupied hours) and Sunday
(24) landed on the model's Thursday and Friday, so the household's weekend CO₂
peak appeared midweek.

`_set_run_period` now sets the start weekday from the weather year (taken from the
`weather_year` argument, or parsed from the EPW filename). Daily-mean indoor CO₂ by
weekday, before and after:

| | Mon | Tue | Wed | Thu | Fri | **Sat** | **Sun** |
|---|---|---|---|---|---|---|---|
| before | 509 | 489 | 499 | **562** | **572** | 494 | 500 |
| after | 494 | 498 | 509 | 489 | 501 | **562** | **572** |

The peak is unchanged in size — it simply sits on the weekend now, where the
agenda puts the household at home all day. `cte` is flat at 532–534 ppm on every
day of the week, before and after, because its profile is `For: AllDays`; it has
no weekday structure to misalign.

> This affected every weekday-dependent schedule, not only occupancy — so **results
> from before this fix are not comparable** with after.

### 🕐 Hourly indoor CO₂ with the air change that produced it

New report figure: a week of **hourly** CO₂ over the worst 7 days, with the total
outdoor-air change on a shared time axis below it, and the **weekday** on the
ticks (`scenario_report(year=…)`).

A daily mean cannot answer the question CO₂ raises — whether the air recovers
between occupied periods — because an overnight build-up followed by a morning
airing averages to the same number as a flat mediocre day. Reading a spike
straight down onto the ventilation at that hour is the point of the pairing, and
the weekday ticks make the weekly rhythm of the occupancy agenda legible, which is
what surfaced the calendar offset above.

### 🏢 RITE mechanical ventilation for offices, shops and the other non-residential uses

Non-residential zones had **no outdoor air at all** — only 0.5 ren/h of leakage —
because the ideal-loads systems carry `Outdoor Air Method: None`. A full shop in
the mild shoulder season, with its HVAC gated off, therefore reached **1 962 ppm
of CO₂ with every occupied hour above 1 000 ppm**. That was a modelling gap, not a
finding: real premises are mechanically ventilated, and RITE (RD 1027/2007,
IT 1.1.4.2.3) requires it.

Each occupied non-residential zone now gets a `ZoneVentilation:DesignFlowRate` of
type `Intake`, sized per occupant by RITE air-quality category
(`nonresidential_ventilation.litres_per_second_person`): **12.5 l/s·person** for
offices (IDA 2), **8.0** for commercial and other uses (IDA 3).

**It runs on the zone's OCCUPANCY schedule, not on HVAC availability.** That is
the point of the fix — premises are ventilated whenever they are open, including
the shoulder season when heating and cooling are off, which is exactly when the
CO₂ was worst.

On the reference building's ground-floor premises:

| | before | after |
|---|---|---|
| window/mechanical ventilation | 0.0 ren/h | **1.4–1.5** |
| total air change (median) | 0.5 | **1.9–2.0** |
| CO₂ median, in-between | 1 962 ppm | **859** |
| occupied hours above 1 000 ppm | 100 % | **0 %** |

Conditioning that outdoor air costs what it should: commercial heating demand
21.0 → 37.5 kWh/m². Dwellings are deliberately excluded — their renewal is
infiltration plus the windows the occupant opens, which the behaviour model
already carries, and the residential results are unchanged.

### 🧮 Occupancy blends the per-dwelling and per-area census estimates

How the census population is spread over a tract's dwellings had one estimator,
and it was the more fragile of the two. Now it is the average of both, weighted by
``loads.occupancy_area_weight`` (0.5):

```
people = max(1, round((1-w)·(population / tract dwellings)
                    +    w ·(population / tract residential area)·dwelling_area))
```

Each half is wrong alone. **Per dwelling** gives every home the tract's average
household whatever its size — a studio and a 200 m² flat house the same. **Per
area** scales with size but takes it too literally: household size does grow with
dwelling size, far more slowly than floor area does. On a tract of 2 565 people,
1 000 dwellings and 112 000 m²:

| dwelling | per dwelling | per area | blend |
|---|---|---|---|
| 40 m² | 2.57 | 0.92 | **2** |
| 90 m² | 2.57 | 2.06 | **2** |
| 132 m² | 2.57 | 3.02 | **3** |
| 200 m² | 2.57 | 4.58 | **4** |

Either half alone is used when the other is unavailable. `area_weight` 0 is purely
per-dwelling, 1 purely per-m².

> The 0.0054 people/m² that prompted this was **a fault in the test fixture, not
> in the code**: it forced all 2 662 buildings of a municipality (4 245 dwellings,
> 476 976 m²) into one census tract while giving it a single tract's population of
> 2 565. A correctly scoped tract yields ~0.023 people/m². A regression test now
> pins the blended density into 0.015–0.04 people/m² so an order-of-magnitude slip
> fails loudly.

### 👥 Every scenario houses the same people, the normative case included

Occupancy is a property of the building's neighbourhood, not of the occupant
archetype simulated in it. The `cte` case was given the CTE-default density
(`loads.residential.ppl_per_m2`, 0.028) while the behaviour scenarios used the
census — **3.5 people per dwelling against the census's 1** — so its results
differed from theirs for two reasons at once and the comparison no longer isolated
behaviour.

All scenarios now take the same head count, from the census-tract density applied
to each dwelling's own area:

```
people_in_dwelling = max(1, round(tract_population / tract_residential_area × dwelling_area))
```

`loads.residential.ppl_per_m2` becomes the **fallback** for a building whose tract
has no census population, not a per-scenario override. It drives the People
internal gains, the DHW demand and the CO₂ generation alike.

On the reference building every scenario now reports `people_per_dwelling` 1.0 and
the same `dhw_demand_kwh_m2` (0.50 heating / 0.42 cooling). What still separates
`cte` is behaviour and its own normative gain profile — internal gains 10.1
against 11.5 kWh/m², and night CO₂ 483 ppm against 467 because it never opens a
window, where before it read 638 ppm mostly for having 3.5× the occupants.

### 🔧 Infiltration recalibrated, one open-window rate, and a gains bug the CO₂ work exposed

**Infiltration halved to realistic seasonal means.** The per-period values were an
n50/10 reading; they are now n50/20, which is the mean rate a sheltered urban
building actually leaks:

| period | before | now | n50 |
|---|---|---|---|
| pre1980 | 1.4 | **0.80** | 16 |
| 1980–2006 | 1.1 | **0.55** | 11 |
| 2007–2013 | 0.55 | **0.35** | 7 |
| post2013 | 0.35 | **0.25** | 5 |

This was suppressing the whole air-quality question: at 1.1 ren/h the dwelling is
flushed so hard that no occupant behaviour can move the CO₂, so the KPIs were flat
by construction rather than by result. They now discriminate — `cte` reaches
**638 ppm** at night (its CTE-default 3.5 people per dwelling, windows shut) while
`aware` drops to **426 ppm** on a summer night purge. Heating demand falls with the
leakage (`aware` 29.0 → 23.1 kWh/m²), so **results from before this change are not
comparable**.

**One open-window rate.** Hygiene, the midday free-cooling airing, the summer
night purge and the unaware occupant's random bursts all mean "the windows are
open", and now all use `residential_behavior.opening_ach` (4 ren/h). What
distinguishes the behaviours is *when* and *for how long* they open, not how wide
— the night purge was at 10 ren/h and the midday airing at 3, for no reason but
their own history.

**A gains bug this exposed.** Setting `Sleeping: 1.0` (correct: a sleeping
household is fully home) also put the LIGHTS and APPLIANCES at full power all
night, because People, Lights and Equipment shared one schedule. That is what made
the aware/unaware internal gains overtake the normative CTE ones despite having a
third of its occupants — a result that should have looked wrong immediately.

Gains now have their own `state_gain_fractions` (Sleeping 0.10, WithActivity 1.0,
NonOccupied 0.15): they follow what the household is *doing*, while presence
follows how many are *home*. An empty dwelling keeps a small fraction because the
fridge runs. Residential internal gains 18.9 → **11.5 kWh/m²**, and the ordering is
right again: `cte` 13.9 with 3.5 people per dwelling, above the census-driven 11.5
with 1.0.

**`n_dwellings`** is now a KPI column and a tile in the report, beside
`people_per_dwelling`.

### 🪟 An open window now delivers the air change it is configured with

EnergyPlus computes a `ZoneVentilation` rate as
`design_ach × schedule × (constant + velocity × wind_speed)`. The coefficients
were `(0.15 + 0.20·V)`, so a window nominally at 4 ren/h delivered **0.6 ren/h in
calm air** and reached its nominal only at 4.25 m/s of wind. The air change
reported therefore bore no resemblance to the number configured for it — the
ventilation column read 0.1–0.2 where an open window belongs.

The default is now `constant: 1.0, velocity: 0.0`
(`residential_behavior.ventilation_wind`): these `ach` values are open-window
figures already, and a rate you cannot read off the config is worse than one that
ignores the breeze. Set `velocity` above zero, with `constant` reduced to match
your site's mean wind, to bring the modulation back.

Peak air change during airing, occupied day hours:

| | before | after |
|---|---|---|
| `aware` | 1.8 | **3.3** |
| `unaware` | 2.4 | 2.2 |
| `cte` | 1.2 | 1.2 |

(3.3 rather than 5.1 because the output is an hourly mean and the window is open
for half of the reported hour — 1.1 infiltration + 4 × 0.5.) Airing for real costs
heat: `aware` heating demand 26.1 → 29.0 kWh/m².

**The report gains an air-change distribution chart**, drawn like the indoor
temperature one — min–max hairline, p10–p90, p20–p80, median marker. It is the
right form here: the median sits at the infiltration rate because most hours have
the windows shut, and the whisker is the airing. A mean collapses those into one
number that describes neither.

> On infiltration: it reads 1.1 ren/h for every occupant, identically, and that is
> correct — infiltration is fabric, not behaviour, and only the ventilation column
> is the occupant's. Whether **1.1** is the right value for a 1980–2006 envelope is
> a separate calibration question: it is a flat design rate, not a wind-driven one,
> and typical mean infiltration for that period is nearer 0.5–0.7 ren/h. It is in
> `windows.infiltration.<period>.air_changes_per_hour` and dominates the CO₂
> results, so it is worth a decision before publishing.

### 💨 Air-renewal KPIs — and the aware occupant was ventilating LESS than the unaware one

**New `ach_*` columns**, reported like the temperature ones: `ach_total_p{10,50,90}_*`
and `ach_total_{min,max}_*` (percentiles, because an hourly mean hides a dwelling
sealed for twenty hours and flung open for one), plus `ach_infiltration_mean_*`
and `ach_ventilation_mean_*` — the split between the fabric, which is the same for
every occupant, and the windows, which are the only part behaviour controls. Day
and night, over occupied hours. Two charts in the report.

Both `ZoneInfiltration` and `ZoneVentilation` draw **outdoor** air in EnergyPlus
and so enter the contaminant balance at the outdoor concentration — the dilution
was already working, and the new columns show it directly: where ventilation is
highest (aware, cooling night, 3.2 ren/h on top of 1.1 infiltration) CO₂ sits at
426 ppm, barely above the 420 ppm background; where it is zero and the dwelling is
full (`cte`, heating night) it reaches 538 ppm.

**What the columns exposed.** In the HEATING season the aware occupant had
`ach_ventilation_mean_day` = 0.0 against the unaware occupant's 0.1 — the careful
user was getting *less* outdoor air than the careless one, and the CO₂ said so.
Two causes, both in the aware profile:

- the hygiene airing was 15 minutes at 3 ren/h = 0.75 ren·h/day, against the
  unaware occupant's three random bursts at 3 ren·h/day;
- the midday airing that was meant to make up the difference is gated on outdoor
  > 20 °C, which in a Lleida January essentially never fires.

The hygiene airing is an **air-quality** habit, not a thermal strategy, so it is
now sized to do something and is ungated — no season, no outdoor-temperature
condition, because a Spanish household airs the flat daily whatever the weather.
New `residential_behavior.hygiene_ventilation` (4 ren/h, 08:00–08:30 and
20:00–20:30 = 4 ren·h/day). The free-cooling airings keep their gates; those
genuinely are thermal strategies.

After the change, aware overtakes unaware on outdoor air
(`ach_total_p90_day` 2.0 vs 1.6) and pays for it in winter heat: heating demand
24.6 → 26.1 kWh/m². That trade is the point — it is what airing a flat in January
costs.

### 📆 The season split now uses a 7-day moving average

Each day is still classified from its mean outdoor temperature, but the smoothing
window goes from 3 days to a **centred week** (`seasons.smoothing_days`, with the
band as `seasons.in_between_low_c` / `_high_c`).

Three days is short enough that a warm spell still moves the classification: on a
synthetic March with three 26 °C days inside a 12 °C month, the 3-day window
produces a **cooling** day, and the results for that day are then reported under
the cooling season of a heating month. A week absorbs it — no cooling day at all —
while still turning over within a few days of a real change of season.

On the reference building's 2021 weather the year moves from
192/96/77 heating/in-between/cooling days to **194/89/82**, and each season lands
in a handful of contiguous runs rather than being speckled.

This changes which season a given hour's results are reported under, so **KPI rows
from before this change are not directly comparable** with after. The occupant
scenarios' HVAC in-between gate follows the same classification, so their demand
shifts slightly too; the normative `cte` case is unaffected, since it follows its
own calendar.

### ⚖️ The normative CTE case follows the standard's calendar, with no in-between season

**The in-between season does not belong in the normative case.** CTE DB-HE
Apéndice D divides the year by **calendar date** and leaves no hour unassigned:
every hour is either heating-enabled or cooling-enabled. The "in-between season"
this model gates the HVAC off in — mild weather, nobody touches the controls — is
a description of *behaviour*, correct for the occupant scenarios and wrong for a
compliance case. The `cte` zones were inheriting it, so the standard's user simply
stopped conditioning for 44 days of the simulated period.

The CTE case now has its HVAC **available all year**, with the out-of-season
service made unreachable by its setpoint (EnergyPlus offers no way to disable one
side of a `HVACTemplate:Thermostat`). And within each season the standard
prescribes a shape rather than a constant, which the flat 21/26 °C did not carry:

| | months | profile |
|---|---|---|
| heating | Jan–May, Oct–Dec | 17 °C 00–07 h, 20 °C 07–24 h |
| cooling | Jun–Sep | 27 °C 00–16 h, 25 °C 16–24 h |

Effect on the reference building (Jan + Apr + Jul), `cte` only — the occupant
scenarios are untouched:

| scenario | in-between demand | in-between HVAC hours |
|---|---|---|
| `aware` | 0.00 kWh/m² | 0 |
| `cte` | **1.55 kWh/m²** | **154.9** |

All of this lives in `residential_cte.seasons` / `.setpoints`.

> ⚠️ The **structure** above is what the standard prescribes — calendar seasons,
> a heating night setback, a tighter cooling consigna for the occupied evening.
> The **numbers** are the widely-cited 2019 residential profile and are worth
> checking against the current Apéndice D before publishing results; they sit in
> the config so a correction is a one-line edit.

### 🌬️ Indoor CO₂ — how renewed the air is

`ZoneAirContaminantBalance` is switched on, so every zone reports
`Zone Air CO2 Concentration` and the KPI frame carries, per season and over the
**occupied** hours, `co2_p50_*`, `co2_p90_*`, `co2_max_*` and
`co2_pct_above_{1000,1400}_*` — day and night. The report gains a median-CO₂
chart, a "share of occupied night hours above threshold" chart, and the daily CO₂
series in the raw section. Configure under `co2` (outdoor background, generation
rate, thresholds).

CO₂ is the air-**renewal** indicator: occupants raise it, infiltration and open
windows flush it, so one number reads the census occupancy and the occupant's
ventilation behaviour together.

**Day and night generation differ, through the metabolic rate.** EnergyPlus
derives a person's CO₂ output from the ACTIVITY LEVEL —
`People.Carbon_Dioxide_Generation_Rate` is m³/s per *watt* — so a sleeping body
emits less heat and less CO₂ from one schedule. Which hours are asleep comes from
the Time Use Survey agenda where the building has one (its `Sleeping` state
becomes `loads.residential_activity_sleeping`, 72 W ≈ 0.8 met, against 110 W
awake) and from the 23:00–08:00 night band otherwise.

**A double-discount this exposed.** `time_use_occupancy.state_fractions` had
`Sleeping: 0.35`, but `Number_of_People_Schedule_Name` scales the people
**count** — that modelled a third of the household as absent overnight. With the
sleeping metabolism now carried by the activity level, discounting there as well
applied the reduction twice: night CO₂ came out ~3× too low and the night gains
with it. `Sleeping` is now **1.0** — a sleeping household is fully home. On the
reference building, night CO₂ moved 429 → 444 ppm and residential internal gains
12.4 → 18.9 kWh/m².

> Worth reading in context: on this building CO₂ stays near 450 ppm against a
> 420 ppm background, because the 1980–2006 envelope leaks at 1.1 ACH and the
> census puts about one person in each dwelling. That is a result, not a bug —
> at that infiltration rate ventilation is never the binding constraint. The
> normative `cte` case reaches 538 ppm at night, on its CTE-default occupancy of
> 21 people rather than the census's 6.

### 🛠️ `run_behavior_scenarios(idf_path=…)` — hand-edit the model between build and run

The scenarios can now be driven from an ``.idf`` **on disk** rather than an
in-memory object, so a model can be generated, adjusted by hand or by another
tool, and then simulated with those adjustments intact:

```python
idf = hc.energy.build_energy_model(gdf, ref, wd=wd, weather_year=2021)
# …edit the .idf however you like…
kpis = hc.energy.run_behavior_scenarios(one_building, wd=wd, idf_path=idf.idfname,
                                        weather_year=2021)
```

`idf_path` takes precedence over `idf`, so the file is unambiguously what runs.

**This needed a sidecar.** The zone → use-type map lives on the IDF object as
`_hc_zone_meta`; EnergyPlus has no object to hold it and eppy drops stray comments
on save, so a plain reload came back with no idea which zone is a dwelling and
would have simulated nothing. `build_energy_model` now writes
`{model}.idf.hcmeta.json` beside every model it saves (zone metadata, the building
reference, the attached EPW, and whether the shading was already filtered), and
`load_energy_model(path)` reads both back. Keep the pair together; if you rename a
zone in the IDF, rename it in the sidecar too — an unmapped zone is **skipped, not
guessed at**, so a rename can never quietly turn a shop into a dwelling.

Verified end to end: generating a model, tripling every zone's infiltration in the
file, and running `idf_path=` moved January heating demand from ~31 to 38.8
kWh/m² — the edit is genuinely in the simulation.

### 🌡️ Temperature extremes, richer spread chart, worst-week detail, CSV output

- **`t_min_*` / `t_max_*`** join the percentiles on every KPI row. A band cannot
  say whether a dwelling ever touched 12 °C, and a compliance argument usually
  turns on exactly that — the one freezing night the p10 never reaches.
- The report's **temperature spread** chart now draws the whole distribution:
  min–max as a hairline, p10–p90, p20–p80, and the median as a marker, so a tight
  `cte` box and a sprawling free-floating one are distinguishable at a glance.
- **Worst cooling week AND worst heating week**, each at hourly resolution with
  indoor temperature above and HVAC demand below on a shared time axis. Two
  stacked panels rather than a second y-scale: with two scalings on one plot the
  eye reads crossings the data does not contain, and the apparent relationship
  changes with whichever scaling happened to be picked.
- **`output_path_html` and `output_path_csv`** on `scenario_report`, either or
  both. `output_path` still works as an alias.

### ☀️ The CTE case no longer deploys its awnings unconditionally

CTE DB-HE specifies the solar protection by **incident radiation**, all year — not
"deployed whenever it is daylight". The radiation trigger is what the persiana's
`WindowShadingControl` does (`OnIfHighSolarOnWindow`, ungated for the normative
case), but the awnings were *also* pinned at τ=0.4 through every daylight hour of
the year. That applied the normative protection twice and, being unconditional,
shaded the glazing on midwinter mornings when no control would have closed
anything.

The awnings are now retracted for `cte`; its solar protection is the
radiation-triggered persiana alone. `SHADE_CTE` is still authored, so the old
blanket-daytime behaviour is one assignment away for anyone who wants it back.

### 📊 `reporting.scenario_report` — an interactive HTML report of a simulation

New module `hypercadaster_ES.reporting`. One call turns a scenario run into a
self-contained page:

```python
kpis = hc.energy.run_behavior_scenarios(one_building, wd=wd, idf=idf, weather_year=2021)
hc.reporting.scenario_report(
    kpis, output_path=f"{wd}/{ref}_scenarios.html",
    output_dir=f"{wd}/energyplus/scenarios",     # adds the raw hourly section
    building_reference=ref, zone_areas=hc.energy._zone_floor_areas(idf))
```

**Summary half** — headline tiles (the demand spread between occupants), then a
chart per KPI: thermal demand, solar and internal gains, delivered setpoint,
day/night discomfort, DHW, and the indoor-temperature p10–p90 bands with the
median marked, all grouped by season with the scenarios as the comparison.

**Raw half** — the hourly EnergyPlus output each run actually produced: daily
indoor temperature against the outdoor dry bulb, daily HVAC energy, daily
transmitted solar, and an hourly window over the hottest days, where the
behaviours diverge most. Read from the per-scenario `eplusout.csv` the runner
leaves behind, so a summary that looks wrong can be traced to the year.

Plotly is inlined — the page opens from disk with no network and survives being
emailed. Notes on how it is drawn, since they are decisions rather than defaults:

- A **validated categorical palette**, assigned to scenarios in fixed order so a
  scenario keeps its colour across every chart and between runs. Both light and
  dark steps are checked (lightness band, chroma floor, CVD separation,
  normal-vision floor) on the adjacent pairlist these bar and line forms use.
- **Free-floating twins are dotted**, not just differently coloured: an `_ff` run
  often traces its conditioned partner exactly (identical shading, identical
  gains), and one line would otherwise hide the other completely.
- The building temperature is **floor-area weighted** across zones, not a plain
  mean of unequal rooms.
- Dates are plotted as **categories**. Plotly reads `"01-02"` as a date and labels
  the axis in years (2001, 2002 …); a category axis also draws a non-contiguous
  run period — simulating January and July — honestly.
- Every bar is directly labelled and the full KPI table is included, which is the
  relief the palette's contrast check requires and the accessible view of the
  charts.

### 🌡️ Indoor-temperature percentiles, one setpoint per row, CTE back to the standard

**Temperature percentiles over the occupied hours.** Each row now carries
`t_p10/p20/p50/p80/p90_day` and `…_night` — the indoor operative temperature the
occupants actually saw, split at 22:00–07:59 like the discomfort percentages. The
spread is what an average hides: on the reference building a free-floating
January night sits at `t_p10_night` = 8.9 °C while the CTE user never leaves
19.5–20.8 °C, and the two look far more alike through a mean. Percentiles cannot
be pooled exactly across zones without the raw hours, so each zone's percentile is
area-weighted, the same treatment the discomfort percentages get.

**The heating/cooling column pairs are gone.** A row is one season, so
`heating_demand_kwh_m2` next to `cooling_demand_kwh_m2` left one of them
meaningless in every row. What remains is season-agnostic:

| removed | kept |
|---|---|
| `heating_demand_kwh_m2`, `cooling_demand_kwh_m2` | `thermal_demand_kwh_m2` |
| `avg_heating_setpoint_c`, `avg_cooling_setpoint_c` | `avg_setpoint_c` |
| `heating_hours`, `cooling_hours` | `hvac_hours` |

`avg_setpoint_c` uses the HEATING setpoint in the hours the zone heated and the
COOLING one in the hours it cooled, weighted by those hours — so an in-between
season that saw both reports the blend rather than two half-empty columns.

**The CTE shadow control follows the standard again.** CTE DB-HE specifies it by
incident radiation all year, so the normative case is no longer season-gated —
unlike the occupant behaviours, which never shade in the heating season. The
difference is visible and intended: January solar gains are 17.93 kWh/m² for every
occupant behaviour and 6.38 for `cte`.

### 🪟 The persiana is a real shade material on a WindowShadingControl

The exterior roller blind was a `Shading:Building:Detailed` panel pasted 3 cm in
front of the glazing. That only removes the beam its own shadow happens to catch
and lets the sky diffuse straight through, so even a **fully closed** persiana
topped out at ~52 % of the transmitted solar — no schedule could make it behave
like a closed blind.

It is now a `WindowMaterial:Shade` layer driven by one `WindowShadingControl` per
residential zone (`ExteriorShade`, all the zone's windows listed). As a layer it
attenuates beam and diffuse alike and enters the window heat balance through its
air gap and long-wave properties. Held closed, it now blocks **92.3 %** of the
transmitted solar; under its normal control it blocks 46.5 % in July. Configure it
under `shading.persiana` (optical properties, air gap, openness, solar setpoint).

**The control never runs in the heating season.** It is `OnIfHighSolarOnWindow`
*and* scheduled, which in EnergyPlus means the persiana closes only when the
schedule allows **and** the sun on the window exceeds `solar_setpoint_w_m2`
(140 W/m² default). The schedule is the season gate: 0 through every heating day,
1 through the cooling and in-between seasons — in a Spanish winter that solar gain
is wanted, so nothing that shades the glazing operates. The **awnings** follow the
same rule (they used to retract in the in-between season too, and now deploy
there), as does the normative `cte` shadow control.

Measured on the reference building, January solar gains are now **identical
(17.93 kWh/m²) for every occupant behaviour**, while July separates them:

| scenario | July solar kWh/m² | July cooling kWh/m² |
|---|---|---|
| `unaware` (never touches them) | 6.85 | 15.85 |
| `random_mix` | 5.69 | 9.54 |
| `aware` | **3.79** | **1.75** |
| `cte` | 3.70 | 11.03 |

Two details worth knowing. The season gate the scenarios use is a **separate
schedule** (`PERSIANA_ALLOW_SEAS`) from the one authored at build time: the build
happens before the EPW is attached, so it can only use a month split, while the
seasons the KPIs report come from the weather. Sharing one name silently kept the
month version — which left the persianas operating on days the results called
heating, and was visible as a 12 % solar difference between `aware` and `unaware`
in the heating season. And the coincident `Blind_*` panels are gone: the geometry
they occupied is now a material property, so nothing has to be trimmed, oriented
or kept out of the shading cap.

### 🧭 Walls are now wound outward at build time

The root cause behind the façade shading: the surface builder emitted wall
vertices in a fixed order, `(x0,y0,z0) → (x1,y1,z0) → (x1,y1,z1) → (x0,y0,z1)`,
whose normal is outward only when the segment happens to be walked in the
direction of the room's counterclockwise ring. `_build_surfaces_topological`
takes its segments from the cell complex, whose face lines run in arbitrary
directions, so the winding came out inward on most walls — **0 of 195 walls faced
out of their own room** on the reference building.

Every wall is now wound against **its own room's plan polygon**
(`_wall_quad_outward`): step off the segment midpoint along the candidate normal,
and if that lands inside the room, emit the other order. Both builders use it, and
paired interior faces stay exact mirrors. After the fix, **195 of 195 walls face
outward**, and the balconies, awnings, exterior blinds and window reveals that
hang off those normals all sit outside the room — verified per element, not in
aggregate:

| element | before | after |
|---|---|---|
| exterior blinds outside the room | 30 of 45 | **45 of 45** |
| awnings outside the room | some | **10 of 10** |
| window reveals outside the room | 0 of 204 | **204 of 204** |

This is the upstream fix for the shading bugs below, and it removes the need for
the downstream guesswork: `_oriented_outward_normal` now just reads the winding.
Two heuristics that were tried and **measured to be worse** are recorded there so
they are not reintroduced — orienting against the zone centroid inverted 46 of 49
walls, and against the zone's floor surfaces inverted all of them (the floor
spans the un-shrunk footprint while the walls are inset by the CAT shrink, so
"inside the floor polygon" is not "inside the room").

> ⚠️ Wall winding changes the geometry EnergyPlus sees, so **existing `.idf` files
> and cached results are not comparable with new ones**. Rebuild them.

### 🪟 Awnings and exterior blinds were doing nothing — two bugs, both fixed

Every occupant type returned identical results because the operable façade shading
never reached the simulation. Two independent faults:

**1. The shading cap was deleting them.** `_trim_shading` sorted *every*
`Shading:Building:Detailed` panel by size and dropped the smallest past the cap —
and the smallest panels in any model are the window-sized blinds and awnings. On
the reference building that left exactly 200 panels: 197 neighbour + 3 balconies,
with all 45 blinds and 8 awnings deleted. `_apply_occupant_control` then had
nothing to deploy, so `aware`, `unaware` and `cte` produced the same numbers.

The cap now applies **only to neighbour panels** (`Shade_F*`), which is what
`max_shading` always meant and what the docs already said. The building's own
shading — balconies, awnings, blinds, window reveals, footprint remainders — is
part of the model, never context detail to be budgeted away. This bit hardest
after the filter moved into `build_energy_model` with the config default of 200;
the old example passed `max_shading=100000`, which is why it had not shown up.

**2. The shades were being placed on the wrong side of the wall.**
`_wall_outward_normal` flipped the surface winding to point away from the ZONE
CENTROID — but the centroid of an L-shaped or wrapped-around zone can sit on the
far side of its own wall, so the rule inverted 46 of 49 walls. Balconies, awnings
and blinds ended up **inside** the dwellings, where EnergyPlus dutifully simulated
them shading nothing.

Verified against EnergyPlus rather than by inspection: large opaque panels placed
along the surface winding block **61 %** of transmitted solar, the same panels on
the opposite side block **1.3 %**. The winding is therefore the outward direction,
and it is now trusted, with the building's convex hull — not a zone centroid — as
the tie-breaker for the walls whose winding is genuinely reversed (a step outward
must leave the envelope; a patio wall, where both steps stay inside, keeps its
winding).

Fully opaque blinds went from blocking **1.7 % → 59.5 %** of transmitted solar.
The scenarios now separate as intended (July, residential):

| scenario | solar gains kWh/m² | cooling kWh/m² |
|---|---|---|
| `unaware` (never operates them) | 6.52 | 12.25 |
| `random_mix` (half and half) | 5.55 | 8.68 |
| `cte` (normative daytime τ=0.4) | 4.56 | 10.39 |
| `aware` (blinds by orientation + awnings) | **4.26** | **3.85** |

### 📐 Awning geometry: angle measured from the vertical

`shading.awning.inclination_deg` (below the horizontal) is replaced by
**`inclination_from_vertical_deg`, default 75°** — 90° is a horizontal canopy, 0°
a fabric hanging flat down the glazing, so a Spanish retractable awning sits well
open, reaching far out and dropping little. The old key is still honoured, so an
existing config keeps meaning what it did.

### 🗓️ `season_ranges` replaces `season_start` / `season_end`

Seasons are classified from daily temperature and genuinely break into several
stretches, so a first/last pair described a Spanish heating season as spanning
January to December. Each row now carries **`season_ranges`**: the contiguous runs
as `DDMM/DDMM`, e.g. `"0101/0401, 0111/3112"` for a heating season wrapping the
turn of the year, or `"0806/1408"` for a summer. Runs join across month
boundaries and across 31/12 → 01/01.

### 📋 Richer scenario KPIs: delivered setpoints, season dates, solar gains, household size

`run_behavior_scenarios` now returns, per use type × season:

| Column | |
|---|---|
| `season_start` / `season_end` | the `MM-DD` calendar span of the season, alongside its day count. Seasons are temperature-derived and need not be contiguous, so this is the outer envelope of the days that fell in them — and it follows the simulated run period |
| `avg_heating_setpoint_c` / `avg_cooling_setpoint_c` | mean thermostat setpoint over the hours that service was **actually running** |
| `heating_demand_kwh_m2` / `cooling_demand_kwh_m2` | the split behind `thermal_demand_kwh_m2` |
| `solar_gains_kwh_m2` | solar transmitted through the glazing, separate from the people/lights/equipment `internal_gains_kwh_m2` |
| `people_per_dwelling` | the occupancy the run assumed, next to the `dhw_demand_kwh_m2` it produces |
| `heating_hours` / `cooling_hours` | per zone, the weights behind the setpoint means |

**Setpoints are averaged over running hours, not over the schedule.** Averaging the
schedule would mix in the setback and the free-floating hours, which is not a
temperature the building was ever held at. The distinction is the point of the
column: the scenarios move the setpoint around (EN 16798-1 adaptive band, income
offset, unoccupied setback, CTE constant), so what a run was actually driven by is
not readable from the config. On the Lleida building in the heating season:
`cte` 21.00 °C exactly, `unaware` 20.11 (21 less the income offset), `aware` 18.99
(adaptive plus setback), the shop 16.60 (RITE ≤ 19 with setback). Across zones the
mean is weighted by running hours, so a zone that heated for an hour does not
count as much as one that heated all season.

**Solar gains needed an EnergyPlus-version fix to work at all.** The variable was
renamed `Zone Windows Total Transmitted Solar Radiation Energy` →
`Enclosure Windows …` in 23.1, when radiant enclosures were split from thermal
zones. Requesting the old name on a modern EnergyPlus produces a warning in
`eplusout.err`, no column in the CSV, and a silent **0.0** in the KPIs — which is
exactly what the first run of this feature reported. The name is now picked from
the IDD version, and either spelling is read back, so old result CSVs still parse.

### 🛋️ Out-of-comfort hours: the occupied denominator is now visible and enforced

`pct_hours_out_of_comfort_day` / `_night` have always been taken over the
**occupied** hours only (`occ & season & day`, occupancy from the hourly
`Zone People Occupant Count`) — on the Lleida test building that is 49.6 % day
discomfort over occupied hours versus 37.1 % if every hour were counted. Two
changes make that trustworthy rather than merely true:

**The denominator is reported.** New `pct_occupied_hours` on every KPI row: the
share of the season's hours the comfort percentages rest on. It makes the basis
auditable and exposes a real caveat — the normative `cte` user reads **100 %**,
because `_CTE_OCC_PROFILE` never drops to zero (CTE DB-HE assumes the dwelling is
never empty), while the behaviour scenarios read ~77 % and a shop ~51 %. The `cte`
comfort figures are therefore over *all* hours by construction, which is worth
knowing before comparing them with the others.

**A zone with no occupancy output no longer counts as always occupied.** It used
to fall back to "every hour is occupied", which quietly answered a different
question under the same column name. Such a zone now yields NaN comfort
percentages and a warning, and is excluded from `pct_occupied_hours` on both
sides — it reports no comfort, so it must not deflate its use type's occupied
share either (a two-zone commercial use read 25.7 % instead of the correct
51.3 % when one zone had no `People` object).

### 🏪 Non-residential uses are reported once, under the normative case

The behaviour scenarios describe **residents**. Office and commercial premises run
the same normative user in every one of them — the RITE / RD 486-2022 tertiary
restriction (`_apply_nonresidential_setpoints`) — so emitting a `Commercial` row
under `random_mix`, `unaware`, `aware`, `cte`… read as if the shop had six
occupant behaviours of its own. It never did.

Those rows were not identical, which made it worse: the premises are thermally
coupled to the dwellings around them (68 interzone floor/ceiling surfaces on the
Lleida test building), so the shop's demand drifts a little with what the
residents do while its own setpoints and schedules never change. The spread was
easy to misread as an occupant effect on the tertiary premises.

Non-residential use types now appear **once**, under the scenario label
`normative`, taken from the `cte` run — the one where the dwellings around them
are normative too (`NONRESIDENTIAL_SOURCE_SCENARIO`; the first conditioned
scenario when `cte` is not being run, never a free-floating one, whose zero demand
would be a nonsense normative figure). Residential rows are unchanged.

```
  scenario    use_type  ...
random_mix Residential  ...
   unaware Residential  ...
     aware Residential  ...
       cte Residential  ...
 normative  Commercial  ...     <- once, not per scenario
```

Pass `nonresidential_reporting="per_scenario"` to restore the previous output.

### 👥 Census occupancy drives the internal gains, not just the DHW

The census-tract occupancy now sets the **`People` internal gains** of residential
zones, where it previously only fed the DHW demand — so metabolic heat, the
cooling load that follows from it, comfort, and hot water all describe the same
people. A building carrying `ctagg__people_per_m2` takes its `People/Area` from
it; one without keeps the `loads.residential.ppl_per_m2` default (0.028 people/m²,
CTE DB-HE). New `loads.residential_occupancy_from_census` (default `true`) turns
it off.

The density is derived from the per-dwelling head count, not passed straight
through: each dwelling gets `max(1, round(density × its area))` occupants — a
dwelling is never modelled as empty — and the zone density is that count over the
residential floor area. So the gains and the DHW are the same people, and the
min-1 floor lifts the effective density above the tract average for small
dwellings (0.0054 → 0.0081 people/m² on the Lleida test building).

The normative **`cte` scenario keeps the standards density**: it restores
`loads.residential.ppl_per_m2` over any census-derived value, exactly as its DHW
already used the CTE-default head count. It is a compliance case, not a
description of who lives there.

Measured on the test building (July, residential zones), census occupancy versus
the CTE default:

| | CTE default | census |
|---|---|---|
| internal gains | 3.62 kWh/m² | **2.93** |
| cooling demand (unaware) | 12.64 kWh/m² | **12.15** |
| DHW | 1.34 kWh/m² | **0.38** |
| `cte` scenario | 3.15 / 12.25 / 1.34 | **unchanged** |

**Removed: `residential_behavior.m2_per_person`.** It was documented as the
"fallback people/home" but the value was read into a local and never used — an
inert setting that looked like it controlled occupancy. The census occupancy above
is what actually determines it now.

### 🧮 `ctagg__*` — census-tract aggregations computed in `hc.merge`

`hc.merge` now aggregates the frame **by census tract** and writes the result onto
every building (`census_tract_aggregations=True`, on by default, a no-op without
the inputs): tract building and dwelling counts, summed residential floor area,
population, and the occupancy densities `ctagg__people_per_m2` /
`ctagg__people_per_dwelling`. See the output schema for the full list.

These are properties of the *tract*, not of the building, and the energy model
needs them. Computing them at merge time — while every building of the tract is
in hand — is what makes each row self-sufficient afterwards:

```python
one = gdf[gdf["building_reference"] == ref]      # carries its tract's density
hc.energy.run_behavior_scenarios(one, wd=wd, weather_year=2022)   # DHW is right
```

`energy._dwelling_occupants` prefers `ctagg__people_per_m2` over anything it could
re-derive, so `context_gdf=` is no longer needed for a frame from a current merge.
It stays as the fallback for frames merged before this existed.

**Partial frames publish no density.** `ctagg__dwelling_coverage` measures the
frame's dwellings against the tract's 2021-census main dwellings; below 50 %
(`mergers.CTAGG_MIN_COVERAGE`) the density columns are left NaN and
`ctagg__complete_tract` is False, rather than emitting a figure inflated by
however much of the tract is missing. The counts are still emitted. Without the
census yardstick the frame is assumed to hold the tract — what a
whole-municipality merge does.

### 🏠 `run_behavior_scenarios` takes the ONE building's frame

**Breaking signature change.** The building is now identified by the frame you
pass, not by a separate argument:

```python
# before
hc.energy.run_behavior_scenarios(gdf, ref, wd, …)
# now
hc.energy.run_behavior_scenarios(gdf[gdf["building_reference"] == ref], wd, …)
```

`building_reference` survives as a keyword for the case where the frame really
does hold several buildings. Without it, an ambiguous frame raises instead of
silently taking the first row. The old positional order is detected (its third
positional was a path where the new one is a scenarios dict, so there is no
ambiguity) and still works, with a `DeprecationWarning`.

**`context_gdf=` — and a guard that stops a one-row frame corrupting DHW.** The
census-tract DHW occupancy is the tract population divided by the residential
floor area of *every* building in the tract, so it reads the whole frame, not
just the simulated building. Handing it one row made the denominator that
building alone: on a Lleida test building the rate came out at **3.48 people/m²,
putting all 2 565 people of the tract inside one 630 m² block** — a ~120× DHW
overstatement that succeeded silently.

`_census_tract_person_rate` now rejects rates outside a plausible band
(`_DHW_PLAUSIBLE_RATE`, 0.005–0.10 people per m² of dwelling; the CTE default is
0.028) as evidence of a truncated frame, and those tracts fall back to the
CTE-default density. This protects every caller, not just the one-row one — a
frame filtered to a district or a sample was always vulnerable to it.

Pass `context_gdf=` (the municipality/tract frame) to keep the population-driven
figure. Measured on the same building: `dhw_demand_kwh_m2` 0.38 with the context
(6 people, from the tract population) versus 1.34 falling back to CTE (21
people). Thermal demand is unaffected either way, and the normative `cte`
scenario always used the CTE density, so it does not move.

### 🏗️ Shading filtered in the IDF generator; one IDF drives every scenario

**The neighbour-shading filter moved into `build_energy_model`.** It used to run
inside `run_behavior_scenarios`, just before each simulation — so the `.idf` on
disk and anything `plot_idf_geometry` drew still carried the full, unfiltered set
of context panels, while EnergyPlus saw a much smaller one. What you inspected was
not what you simulated. Now the filter and the cap are applied as the model is
built, before it is written or returned:

```python
idf = hc.energy.build_energy_model(gdf, ref, wd=wd, max_shading=200)
hc.energy.plot_idf_geometry(idf)     # the panels here ARE the simulated ones
```

New `filter_shading` / `max_shading` arguments on `build_energy_model`, defaulting
to the new `shading.neighbours` config block (`filter: true`, `max_panels: 200`,
`sun_exclude_halfwidth`, `occlusion`). The returned IDF carries
`_hc_shading_filtered`, so `run_behavior_scenarios` does not redo the work; its own
`filter_shading`/`max_shading` still apply when it builds the model itself, or when
handed an IDF from an older release.

**`run_behavior_scenarios(..., idf=…)`** takes an already-built model and runs each
scenario on a *copy* of it, instead of rebuilding from `gdf` six times. The
scenarios then share one geometry, envelope and shading **by construction** rather
than by trusting six independent rebuilds to agree, and the build cost is paid
once — measured at 57.2 s → 29.5 s for a six-scenario July run of one Lleida
building, with **byte-identical KPIs** to the rebuild path.

Only the behaviour-dependent wiring is re-applied per copy (occupant archetype,
setpoints, HVAC availability, ventilation), so scenarios cannot contaminate one
another. `_apply_residential_behavior` now seeds its "already made" set from the
objects the model carries, so re-applying it reuses the named schedules and
thermostats instead of authoring duplicates EnergyPlus would reject.

Copies go through the IDF text (`_copy_idf`) rather than `copy.deepcopy`, which
would duplicate or choke on the shared IDD tables; the `_hc_*` bookkeeping and the
attached EPW are carried over explicitly.

**Per-scenario `.idf` files now match what ran.** They were written by
`build_energy_model` *before* the scenario rewiring, so the file next to a
scenario's results described the pre-scenario model. They are now saved after the
rewiring, so `{ref}_{scenario}.idf` is the model EnergyPlus executed.

### 🕒 Time Use Survey occupancy agenda for the residential scenarios

The `aware` and `unaware` residential dwellings of
`energy.run_behavior_scenarios` now take their occupancy from the **INE Time Use
Survey** (EET 2009-2010) instead of a stylised profile. New
`social.time_use_household_occupancy(wd, census_tract_code)` wraps
`social_ES.INE.TimeUseSurvey` → `WeeklyScheduleHouseholdOccupancy` and returns the
census tract's **weekly household occupancy agenda**: the dominant state at each
of the 168 hours of the week — `Sleeping`, `WithActivity` or `NonOccupied` — for
the survey cell of the tract's autonomous community and household income band,
plus the per-state household shares.

The agenda drives three schedules per survey cell, all still season-gated:

- **occupancy** (People / Lights / Equipment) — a gains fraction per state
  (`Sleeping` 0.35, `WithActivity` 1.0, `NonOccupied` 0.0 by default): an hour
  asleep is at home but at rest, so it sits between the two extremes;
- **`aware` HVAC availability** — on while someone is in the dwelling, which is
  what "condition only when home" means;
- **`unaware` HVAC availability** — on through every waking hour, at home or not,
  which is what "leaves the HVAC on" means.

That last split is deliberate: both behaviours read the same measured week, but
the *availability* difference is what the archetype is, so it survives. Because
the survey resolves all seven weekdays, the weekday/weekend contrast is kept
rather than averaged away. Configure it under
`residential_behavior.time_use_occupancy` in `energy_config.yaml`
(`enabled`, `apply_to`, `state_fractions`, `present_states`, `awake_states`).

Tracts the income atlas does not cover fall back to the stylised residential
profile, as do runs without a `wd`.

> ⚠️ `social_ES` 1.0.3 ships a bug that makes `TimeUseSurvey` raise
> `TypeError: Expected numeric dtype, got object instead` on **every** call — its
> `*_share` columns are seeded with `None` and keep `object` dtype, so the
> `.round(2)` it then calls fails. `social._social_es_numeric_round()` works
> around it for the duration of the call by coercing object columns to numeric
> before rounding, and becomes a no-op once upstream fixes the dtype.

### 📊 Education KPIs are now cumulative; `so__pct_woman` replaces `so__pct_male`

**Breaking for these columns.** The four educational-attainment shares are
recomputed as a cumulative ladder — the share of the population aged 16+ that
reached **at most** that level:

| Before | After |
|--------|-------|
| `so__pct_edu_primary_or_below_{year}` | `so__pct_edu_lte_primary_or_below_{year}` |
| `so__pct_edu_lower_secondary_{year}` | `so__pct_edu_lte_lower_secondary_{year}` |
| `so__pct_edu_upper_secondary_{year}` | `so__pct_edu_lte_upper_secondary_{year}` |
| `so__pct_edu_tertiary_{year}` | `so__pct_edu_lte_tertiary_{year}` (= 100) |

INE publishes the four levels as *disjoint* shares, which answer "how many
stopped exactly here" — awkward across tracts, because a tract can read better or
worse depending on where the mass sits. The running sum is monotonic and directly
comparable. A level missing from the source leaves every KPI from it upwards NaN
rather than silently under-counting the ones above it.

`so__pct_male_{year}` becomes **`so__pct_woman_{year}`** (from the census's
`Population ~ Sex:Females`). The two are complementary, so only one is emitted.

### 💶 `so__household_income_group_{year}` — the Time Use Survey income band

The income atlas map now also emits the tract's monthly net household income,
deflated by `social_ES` to 2010 euros, bucketed into the four bands the Time Use
Survey respondents answered in (1 = ≤1,200 €, 2 = 1,201–2,000 €,
3 = 2,001–3,000 €, 4 = >3,000 €). It is the join key into the survey's schedules,
and is what `time_use_household_occupancy` matches a tract on.

### 🎯 `ec__*`: exact `social_ES` names, and a curated selection

**Breaking for every `ec__*` column.** The names `social_ES` returns are now kept
**verbatim**, `~` separator included — only the `ec__` prefix is added:

```
ec__main_dwellings_heating_type_individual   →  ec__main_dwellings_heating_type~individual
ec__main_dwellings_conservation_status_good  →  ec__main_dwellings_conservation_status~good
```

Flattening the separator to an underscore made the variable/class boundary
unrecoverable from the name (`..._heating_type_individual` could be read as
variable `heating` and class `type_individual`). With the `~` kept, everything
left of it is the variable and everything right of it the class it measures.
Re-run `hc.merge` to get the new spelling; the energy model reads both, so a
frame merged by an earlier release keeps driving the envelope.

**Only a curated 27 of the ~70 variables are emitted by default**
(`social.EC_SELECTED_VARIABLES`), chosen because they say something the `so__`
census layer and the cadaster do not already say — the dwelling's energy systems
(heating type and fuel, cooling, insulation, renewables, lighting, appliances),
its condition and accessibility, its interior, presence/absence, mobility,
housing cost burden and neighbourhood quality. Tenure, building type, floor area
and the single-person-household and parents'-origin blocks are dropped: the
census publishes them as head counts, and the cadaster measures them.

Pass your own sequence — or `None` for all ~256 columns — through
`social.join_social_ES(ec_variables=…)` /
`social.join_essential_characteristics(ec_variables=…)`.

### 🧹 social_ES source tables are freed as soon as they are joined

`social_ES` hands back every geographic level of a dataset (census tract /
district / municipality / province), of which only one is ever joined, and each of
the eight otherwise stayed alive until `join_social_ES` returned. New
`social.release(*frames)` empties them in place — the block manager's buffers, not
just the reference — as soon as each wide indicator table exists. The disk cache
under `{wd}/INE` is untouched, so a later dataset needing the same file re-reads
rather than re-downloads it.

Sizing this honestly: the tables come back already filtered to the municipalities
being enriched, so what is freed is **~30 MB for Barcelona** across the eight
datasets — measured, and it moves peak RSS by well under 1 %. The layer's real
peak (~2.2 GB) is inside `social_ES` while it reads the national source files, and
nothing in `hypercadaster_ES` can reach that. This is housekeeping, not a fix for
a memory ceiling.

### 🧮 social_ES 1.0.3: new dwelling datasets, de-duplicated indicators (breaking for some `so__`/`ec__` columns)

The socioeconomic layer is rebuilt on **`social_ES >= 1.0.3`** (now the minimum
in `setup.py`), which adds two dwelling censuses and already publishes the
Essential-Characteristics variables in English.

**Two new datasets** in `merge(social_ES_layer=True)`, joining `ALL_DATASETS` as
`"dwellings"` and `"empty_dwellings"`:

- **Empty and secondary dwellings**, per **municipality**, for the 2001, 2011 and
  2021 censuses, nationwide — `so__pct_dwellings_use_main_{year}`,
  `so__pct_dwellings_use_secondary_{year}`, `so__pct_dwellings_use_empty_{year}`
  and `so__municipality_dwellings_{year}`. 2021 replaced the census agent's
  judgement with a classification derived from each dwelling's yearly electricity
  consumption; `social_ES` harmonises the two into one series readable across all
  three censuses. Where INE withholds the split (the 2011 secondary/empty split
  below 2,000 inhabitants, the 2021 classification below 1,000), `social_ES`
  **models** it with gradient-boosted trees calibrated so each province
  reproduces the published figure; those rows are flagged in
  `so__dwelling_use_predicted_{year}` (1.0 = modelled) and should be excluded
  from anything turning on a single small municipality.
- **2021 dwellings census**, per **census tract** — `so__dwellings_2021`,
  `so__dwellings_main_2021`, `so__households_2021`, `so__pct_dwellings_main_2021`
  and the tenure of the main dwellings
  (`so__pct_main_dwellings_owned_2021` / `_rented_2021` / `_other_tenure_2021`).

**De-duplicated indicators.** Every indicator now comes from exactly one dataset
— the one publishing it at the finest geography over the longest run of years —
so the same figure no longer arrives twice under two names. Removed from the
income atlas, where the annual population census already publishes them (per
census tract, and further forward in time):

| Removed | Use instead |
|---|---|
| `so__population_{year}` (atlas) | `so__population_{year}` — same name, now the population census head count |
| `so__pct_over_65_{year}` | `so__pct_65_plus_{year}` |
| `so__pct_under_18_{year}` | `so__pct_under_15_{year}` |
| `so__pct_spanish_{year}` | `so__pct_foreign_nationality_{year}` (its complement) |

Added: **`so__net_income_per_household_2010eur_{year}`** (household net income
deflated to 2010 euros, so income is comparable across years — every other income
column is nominal) and **`so__pct_born_same_municipality_{year}`**.

**`ec__*` translation removed.** `social_ES` ≥ 1.0.3 emits the
Essential-Characteristics variables in short English snake_case itself and drops
the ones INE publishes twice, so `social.translate_ec_column()`,
`social.rename_ec_columns()` and `social.ec_column_rename_map()` — about 450
lines of Spanish→English dictionaries — are **deleted**. `hypercadaster_ES` now
only prefixes the columns and turns the `~` separator into `_`, giving names like
`ec__main_dwellings_heating_type_individual` and
`ec__main_dwellings_conservation_status_good` (~250 columns over 70 topics).

**Fixes:**

- **INE codes are stripped before zero-padding.** The rental index publishes its
  district codes as `"01 "`; padding alone carried the trailing space into a key
  that matched nothing, so **every district-level rental join came back empty**.
- **Rental index now joins by district** where INE publishes it (5,698 districts),
  falling back to the municipal series elsewhere — previously the whole city got
  its municipal average.
- **`ec__conservation_*` was never the real column name.** The energy model looked
  up `ec__conservation_{status}`, but the social layer emits
  `ec__main_dwellings_conservation_status_{status}`, so
  `_conservation_infiltration_factor()` and `_building_conservation()` silently
  returned the default envelope for every real frame. Both now read the emitted
  name (the short form still works).

### 🇪🇸 CTE residential user profile (Spanish standards)

A **third residential occupant profile — `cte`** (alongside *aware* / *unaware*) and a
new **`cte`** default scenario, following the CTE DB-HE *perfiles de uso* +
UNE-EN 16798, per the RETABIT reference (Mont Lecocq et al., *Energy & Buildings* 328
(2025) 115215, Table 25). The CTE user:

- **Setpoints**: constant **21 °C heating / 26 °C cooling**, no setback.
- **Internal gains**: the CTE 24-h fixed profiles — lighting and appliances peak at
  **4.40 W/m²** with the standard hourly steps (0.44 / 1.32 / 2.20 / 4.40 W/m² =
  4.40 × 0.1/0.3/0.5/1.0), occupancy sensible peaking at 2.15 W/m² (× 1.0/0.25/0.5).
- **Natural ventilation**: a **fixed 4 ren/h** on summer (cooling-season) nights
  **01:00–08:00** (not wind-driven).
- **Shadow control**: movable shades at **opaque fraction 0.6** (transmittance 0.4),
  the CTE value for keeping monthly incident radiation < 2 kWh/m²/month — the paper's
  140 W/m² radiation trigger is approximated here as **daytime deployment**.

All values live in `energy_config.yaml` → `residential_cte`.

### 💶 Income-driven setpoint variability

Following the RETABIT sensitivity result (Mont Lecocq et al. 2025, §5 / Fig. 14 — the
heating setpoint drives ±15–24 % of demand and **correlates with household income**),
the residential setpoints now shift with the building's **household net income** (from
the social_ES `so__*income*` layer). A linear ramp lowers the heating setpoint and
raises the cooling setpoint as income falls (energy-poverty under-heating / AC
under-use), reaching `heating_offset_max` / `cooling_offset_max` at/below `income_floor`
and zero at/above `reference_income`. It applies only to the real-behaviour profiles in
`income_setpoints.apply_to` (default `[unaware, aware]`) — the normative **`cte`** user
keeps its standard band. When the income layer is absent, `residential_behavior.
default_income` is used; disable with `income_setpoints.enabled: false`. Configured
under `energy_config.yaml` → `income_setpoints`.

### 🚿 Domestic hot water (DHW) end-use

The scenario KPIs now carry a **DHW** column (**`dhw_demand_kwh_m2`**) on each
residential per-season row (heating / cooling / in_between) — DHW is used year-round,
so its annual demand is **split across the simulated seasons** by the same EPW day→season
map the other KPIs use (and it honours `run_period_months`). Grounded in **CTE DB-HE
HE4** (28 L/person·day at 60 °C, monthly cold-water inlet temperatures).
Occupancy per household is derived from the **census-tract population** (social_ES
`population`) distributed over the tract's residential non-communal floor area, then
allocated to each Housing space by its own non-communal area and **floored at 1
person**. The normative **`cte`** scenario — and the fallback when population/tract data
is unavailable — uses the CTE-default occupancy density
(`loads.residential.ppl_per_m2`). Configured under `energy_config.yaml` →
`residential_dhw`; disable with `residential_dhw.enabled: false`.

### 🐛 Reproducibility fix

`_adopted()` (the `random_mix` aware/unaware split and awning/blind adoption) and the
unaware random-ventilation hour draw used Python's builtin `hash()`, which is **salted
per process** — so results changed every run. Both now use a **stable `zlib.crc32`**.

### 📊 Occupant-behaviour scenario analysis → per-use-type KPIs

New **`energy.run_behavior_scenarios(gdf, building_reference, wd, ...)`** builds and
runs a building through EnergyPlus under six occupant-behaviour scenarios and
returns global KPIs per thermal-zone **use type** (occupied zones only):

- **Scenarios**: (1) a demographic random mix of user types across dwellings;
  (2) all *unaware* users (HVAC on, random per-dwelling ventilation + erratic
  daytime HVAC use); (3) *unaware* **free-floating** with random ventilation;
  (4) *aware* **free-floating** with optimal-moment ventilation; (5) all *aware*
  users maintaining **19–22 °C in winter / 24–26 °C in summer** with optimal
  ventilation. The `*_ff` scenarios *are* the free-floating cases, so each scenario
  is simulated once (no separate twin).
- **Occupancy** follows fixed per-use-type schedules — residential (sleeping +
  morning/evening activity, partial midday, half-occupied weekends), office
  (08:00–20:00 weekdays), commercial (07:00–22:00 Mon–Sat).
- **Three temperature-based seasons**, from each day's **mean outdoor temperature**
  (from the EPW) **smoothed over a 3-day window** so seasons stay continuous (a
  single warm/cold day no longer flips the season): **in-between = 16–24 °C** (no
  HVAC for any user, for both the availability gate and the KPI split), below →
  heating, above → cooling. The KPI
  output reports the **number of days per season** (`season_days`).
- **EN 16798-1 adaptive setpoints** for the aware dwellings: instead of a fixed band,
  the heating/cooling setpoints **track the daily comfort temperature**
  Tc = 0.33·θrm + 18.8 (θrm = running-mean outdoor temperature, clamped 10–30 °C),
  conditioning to the Category-II adaptive band pulled 1 °C inward
  (`_apply_adaptive_setpoints`). So the HVAC keeps each dwelling inside the same
  comfort band the KPI evaluates against. **When the dwelling is unoccupied the aware
  setpoints set BACK to `hvac.aware_setback` (default 16 °C heating / 30 °C cooling)**,
  and the HVAC is left **available around the clock** in the heating/cooling seasons
  (season-gated always-on) so the setback is actually held rather than the zone
  free-floating.
- **Unaware users hold a fixed band** — `hvac.unaware` = **21 °C heating / 25 °C
  cooling** — whenever the HVAC is available.
- **Non-residential buildings have a single normative user** (no aware/unaware split —
  that behaviour model is residential-only): office/commercial/tertiary zones follow
  the **RITE / RD 486-2022 restriction** for tertiary buildings — **heating ≤ 19 °C,
  cooling ≥ 27 °C** while occupied (`hvac.nonresidential`), setting back to
  `hvac.nonresidential_setback` (16/30) when empty, with 24 h availability in the
  heating/cooling seasons (off in-between). The default (non-scenario) build's
  `schedules.setpoints` for office/commercial were aligned to the same 19/27 band.
  Their **fresh-air ventilation follows RITE IT 1.1.4.2** (IDA air-quality
  categories): offices/tertiary **IDA 2 = 12.5 l/s·person**, commercial/public-
  concurrence **IDA 3 = 8 l/s·person**, supplied mechanically by the HVAC while
  occupied (`hvac.nonresidential_ventilation_ls_per_person`). Their occupancy,
  lighting, equipment and infiltration follow the **CTE DB-HE "perfiles de uso"**
  for terciario (operating-hour occupancy schedules driving the internal gains).
- **Finite HVAC**: the ideal-loads plant is no longer an infinite system; heating and
  cooling capacity are **capped (`LimitCapacity`)** at `hvac.max_heating_w_per_m2` /
  `hvac.max_cooling_w_per_m2` (default **100 / 80 W·m⁻²**), sized from each
  conditioned zone's floor area.
- **Ventilation by behaviour**: *aware* users do a daily 07:45–08:00 hygiene airing,
  a heating-season 14:00–14:15 airing when it's mild (>20 °C outdoors), and a summer
  **night purge** (00:00–08:00) that runs only when the zone is warm (≥22 °C) — else
  the HVAC handles it; *unaware* users do short random daytime bursts. All natural
  ventilation is **wind-driven** (scales with wind speed, not a fixed rate).
- **KPIs per use type AND season** (heating / cooling / in-between; area-weighted):
  seasonal thermal demand per m², internal gains per m², and — using **EN 16798-1
  adaptive comfort** (Category II) — the % of occupied hours out of comfort split
  into **DAY (08:00–21:59)** and **NIGHT (22:00–07:59)**. The aware comfort band is
  **21.5–23 °C in winter** / 24–26 °C in summer.
- **Only residential/office/commercial buildings are thermally modelled**; any other
  use gets no HVAC even as a zone inside a modelled building, and a building with no
  conditioned use returns no model.
- **Use classification always prefers the CAT-file usage** (via the CAT-derived
  thermal zones), falling back to the cadastral `building_use` only when the CAT
  attributes are unavailable (`_resolve_use_category`).

### 🏠 Façade shading (balconies, awnings, blinds) and per-use glazing

RESIDENTIAL-only façade shading (`_add_facade_shading`):

- **Balconies** on residential **main-façade** walls from the first floor up, sized
  by construction period (old → short/shallow, modern → deep/full-width); each
  balcony wall's windows become 2 m balcony doors. Config: `shading.balcony`.
- **Awnings** over E/SE/S/SW/W windows (never north): an **inclined fabric** (1.5 m
  long, sloping 30° below horizontal) projecting **outward**, *installed* with a
  probability from **area income and dwelling conservation state** (`ec__*` /
  social_ES when present, else defaults). They are **operable**: aware users deploy
  them by day in the cooling season; unaware users never do (kept retracted). On the
  **top floor** (no balcony above) a horizontal awning of the balcony's projection
  depth is created over the window instead. Config: `shading.awning`.
  (All façade shading — balconies, awnings, blinds, and window reveals — is oriented
  by the wall's own-zone centroid so it always projects to the OUTSIDE.)
- **Window blinds** on every residential window, also operable: aware users close
  the sun-facing window to 75 % at its peak-sun time (east in the morning, south at
  midday, west in the afternoon/evening), otherwise open; unaware users never use
  the blinds.
- **`random_mix`** is now a 50/50 split of aware/unaware users across the dwellings.
  It is **residential-only** — skipped for buildings with no residential use.
- **Commercial premises are far less glazed** — a per-use WWR multiplier
  (`windows.wwr_by_use`, commercial 0.35) and, by default, glazing only on the
  commercial main façade.
- **Inputs from social_ES**: occupancy (people) from the sociodemographic layer
  (`br__average_household_size`) via the residential-behaviour engine, and dwelling
  **conservation status** from the Essential-Characteristics `ec__conservation_*`
  columns → an envelope-infiltration multiplier; both fall back to model defaults
  when the layers are absent.
- **Aware summer night purge**: in the cooling period the *aware* dwellings (the
  `aware`/`aware_ff` scenarios and the aware share of the random mix) open all
  windows through the night into the early morning (22:00–08:00) at a high air-
  change rate, with the HVAC off during that window — the standard passive night-
  cooling strategy.
- **Relevant-shading filter** (`filter_shading`, on by default): neighbour-shading
  panels that cannot affect the simulated building are dropped — those below its
  horizon from every vantage, those to the N/NE/NW of its centroid (no direct sun
  in the northern hemisphere), and those **occluded by a nearer panel** as seen
  from any part of the building — keeping the building's own self-shading. This
  both speeds the runs and removes irrelevant obstructions. `max_shading` is a
  further hard cap and `run_period_months` can restrict the simulated period for
  quick checks (drop it for the true annual KPIs). Wired into
  `examples/buildings_complete_inference.py` (writes `<ref>_scenario_kpis.csv`).

### 🏗️ `plot_idf_geometry` — party vs adiabatic walls, dimmed shading

- **Party walls and adiabatic partitions are now distinct** legend groups/colours
  in the 3-D IDF view. Both share the Adiabatic boundary condition, so they are
  kept apart by construction (party → `HC_PartyWall`, internal adiabatic →
  `HC_IntWall`; same thermal layers, so no change to simulation results): a party
  wall abuts the neighbour building (its outer face sees outdoor air) whereas an
  adiabatic wall is a purely internal partition.
- **Neighbour shading is rendered much more transparent** than the building
  (`shading_opacity=0.2` vs the `opacity=0.8` building surfaces) so the context
  obstructions no longer compete with the model; a surface seen through one or more
  others reads as clearly blurred/dimmed.

### 🧩 Thermal-zone floorplan synthesis — connected, proportional, façade-aware

`energy.synthesize_space_geometry` / `energy._partition_floor` (the on-demand
per-space geometry behind the EnergyPlus model, the 3-D view and
`plot_building_thermal_zones`) were reworked so every floor tiles **exactly** and
every zone is a shape you can actually simulate:

- **Single-connected zones.** Each building space *and* the communal core is now a
  single connected polygon instead of a scattered `MultiPolygon` (which was awkward
  to model as one thermal zone). The partition is a recursive area-balanced
  bisection (`_bisect_connected`) whose every cut is complementary and whose cut
  **angle is chosen to keep both halves connected**.
- **Areas stay proportional.** Spaces share each floor **in proportion to their CAT
  area**, scaled to fill exactly what is left after the communal core — so nothing
  is dropped and nothing over-fills, even when the cadastral footprint is smaller
  than the sum of constructed areas. This fixes both the *lost volume* on C-/U-shaped
  footprints (a far lobe was previously discarded) and the *disproportionate areas*
  the earlier connectivity-repair produced.
- **Communal core forced interior.** The communal stair/lift core is carved as a
  compact, connected block kept **off the main façade**, leaving the whole façade to
  the occupiable/parking spaces.
- **Every space fronts the main façade.** On floors without a communal core
  (ground-floor shops + parking, all-garage basements) all spaces are cut **normal
  to the façade** so shops and garages each reach the street — a ground-floor
  commercial premise is no longer landlocked behind the parking block.
- **Parking/warehouses need façade too.** Parking, warehouse, storage and garage
  spaces are no longer exempt from the ≥ 3 m main-façade rule — they need it for the
  vehicle door — and are flagged (`facade_deficit`) when they cannot reach it.
- **Zone labels.** `plot_building_thermal_zones` now labels each zone with its
  **distinguishing building-space reference** (e.g. `0003IL`) instead of the shared
  parcel prefix; the communal core is labelled `communal`.

### 🏭 Taller ground floor for industrial & agricultural buildings

Industrial and agricultural buildings now always use the taller
`ground_floor_height` (5 m) for the ground storey — regardless of how many floors
they have — for machinery/vehicle clearance, in addition to the existing
"≥ 5 floors above ground" rule. Centralised in
`utils.effective_ground_floor_height(n_floors_above_ground, ground_floor_height,
floor_height, building_use)` and `utils.is_tall_ground_floor_use(building_use)`
(keyed on the cadastral `building_use`, e.g. `3_industrial`, `2_agriculture`), and
applied consistently across the EnergyPlus geometry, the shadow eye-levels /
wall-typing (`building_inference`) and the 3-D / shadow plots.

## [1.2.3] - 2026-07-15

### 🐛 Whole cadastral zones lost when a building had no CAT record

A building absent from the CAT file (rural parcels, undeveloped "solares")
reached `aggregate_CAT_file_building_spaces` with an empty slice. pandas'
`groupby(...).apply(...)` never invokes the aggregation on an empty frame and
passes the *input* columns through instead, so the result carried no `br__*`
column at all and the downstream aggregation raised
`KeyError: ['br__building_spaces_by_floor']`. That exception reached the
zone-level handler, so **a single CAT-less building discarded every building in
its cadastral zone**. On Lleida (`25900`) this silently dropped **39 of 1086
zones — 4540 buildings, ~29% of the municipality**.

- `aggregate_CAT_file_building_spaces` now returns empty frames carrying the
  full column schema (declared with dtypes, so an empty frame stays
  concat-compatible instead of degrading numeric columns to `object`).
- The consumer in `process_zone` now reads the per-building aggregation cache
  through `_get_agg_CAT`, honouring the `None` it stores for buildings with no
  CAT rows rather than treating it as a cache miss and recomputing on the empty
  slice.

### 🏚️ Theoretical building space for buildings absent from the CAT file

Such buildings (1426 of 13619 in Lleida — 1392 `2_agriculture`, 31 with no
usage, 2 residential, 1 industrial) had no building spaces at all: every
CAT-derived `br__*` column came out NaN, `br__thermal_zones` was empty and no
energy model could be built. `building_inference.add_theoretical_CAT_spaces`
now gives each one a single theoretical space:

- `building_space_reference` == `building_reference` (the building *is* its only
  space);
- use type mapped from the cadaster `building_use` (`2_agriculture` →
  `Agricultural`, …), defaulting to `Unknown`;
- area from the cadaster's official built area (`building_area`, which equals
  the CAT total built area across floors for buildings that do have CAT data),
  falling back to the footprint area; all private, no communals;
- effective year from `year_of_construction`.

Injected in `mergers` *after* the CAT cache read/write, so `cat_building_spaces`
stays a pure function of the CAT files. Undeveloped-parcel supplements
("solares", no geometry) are left alone.

### 🚜 Agricultural buildings model as uninsulated warehouses

- New `agricultural` use category: same assumptions as a warehouse (no people,
  no equipment, no HVAC, vehicle door) but **uninsulated whatever the year**
  (new `archetype_envelope.uninsulated`, which omits the wall/roof/floor U
  targets so the solver drops the `INS` layer) and **very leaky**
  (`infil_ach: 5.0`). Kept out of the `parking` bucket so it does not inherit
  parking's vehicle-door *sizing* semantics elsewhere.
- `kind='non_occupied'` for agricultural zones across all five classifiers
  (`building_inference`, `mergers`, `utils`, and two in `energy`).
- `_dominant_use_type` now falls back to non-occupied zones when a building has
  no occupied ones — a barn's only zone is non-occupied, and it would otherwise
  resolve to the generic `other` archetype.

### 🏗️ BuildingParts declaring no floors at all

`n_floors_above_ground == 0` yields `range(0)` — no floor footprints — so the
building dropped out of the per-floor analysis and, downstream, out of the CAT
integration (gated on a non-empty per-floor frame). **55 buildings in Lleida
lost every CAT attribute this way, 48 of them with real CAT data**, including
residential buildings with dwellings. Such a part is now read as a single
storey, and `_augment_building_floors_from_cat` then rebuilds the floors the CAT
file reports, buffered to their CAT area.

Deliberately narrow — only when a building has no floors above **and** below:
a 0-floor part *inside* a building that has floors is a canopy/porch (763 in
Lleida) and stays excluded from the storeys, and the 1 underground-only
structure gains no spurious ground floor.

## [1.2.2] - 2026-07-15

### ⚡ CAT attribute caches in the central DuckDB (big re-run speedup)

A no-inference CAT merge over a whole province took ~1 h of "CAT" time. Profiling
showed the cost is **not** the CAT file read (~1 s even for a 160k-space
municipality) but `br_attributes_from_CAT` — a per-building aggregation that runs
~99 s for a 21k-space municipality (minutes for the largest). Both are now cached
in `results/building_results.duckdb`, keyed by `cadaster_code`:

- **`cat_building_spaces`** — the parsed per-space CAT table
  (`parse_horizontal_division_buildings_CAT_files`).
- **`cat_building_attributes`** — the per-building `br__*` aggregates
  (`br_attributes_from_CAT` output); complex dict/list columns are pickled.

Measured on the full Lleida province (231 municipalities, 831k spaces / 145k
buildings): the cold aggregation costs **71 min** in total — 938 s for Lleida
city (`25900`) alone — while the cached re-read of the same municipality takes
**2.6 s (~366×)**; smaller ones land at ~0.6–0.9 s (~99 s → 0.6 s, ~165× for
`25049`). Cached output is identical, nested `br__*` dict/list values included.
Like the raw `.CAT`→parquet cache, both caches are pure
functions of the static CAT files, so they are **reused regardless of
`force_update`** (the first run populates them). Clear them after replacing CAT
files with `hc.utils.clear_cat_cache(wd[, cadaster_code])`.

- Writes are idempotent per municipality and degrade gracefully — any cache
  read/write error falls back to a normal parse/aggregate and never breaks the
  merge.
- New helpers: `_db.cat_cache_read/write`, `_db.cat_attrs_read/write`,
  `_db.cat_cache_clear`, `utils.clear_cat_cache`.

### 🔤 Shorter `ec__*` names + income-source fixes (breaking for these columns)

- **`ec__*` Essential Characteristics** columns are now **shorter snake_case**,
  same `group_variable_subclass` hierarchy. The curated Spanish→English maps hold
  the final short values directly, so digit brackets are cleanly separated
  (fixes e.g. `ec__households_useful_floor_area_up_to45m2` →
  `ec__households_floor_area_le_45m2`, `..._heating_type_individual` →
  `..._heating_individual`).
- **Income Atlas "source of income"** indicators are **percentages**, not €, and
  renamed accordingly: `so__salary_income_per_person` →
  `so__pct_income_source_salary`, `…pension…` → `so__pct_income_source_pension`,
  `…unemployment…` → `so__pct_income_source_unemployment`,
  `so__other_benefits_income_per_person` → `so__pct_income_source_other_benefits`,
  `so__other_income_per_person` → `so__pct_income_source_capital_investments_secondary`.

### 🔊 Logging & warnings

- `merge()` now announces each contextual join on stderr regardless of `verbose`:
  `Joining the socioeconomic and sociodemographic data of last N years (datasets: …)`
  and `Joining the Weather data of last N years (YYYY-YYYY)`.
- Silenced the flood of `RuntimeWarning: invalid value encountered in divide`
  emitted by the third-party `social_ES` package during the `ec__*` downscaling
  (harmless 0/0 → NaN for empty section groups).

## [1.2.1] - 2026-07-14

### 🏷️ Namespaced, snake_case contextual columns (breaking)

The contextual `merge()` layers now emit **namespace-prefixed, snake_case**
column names, so their origin is unambiguous and the whole output schema is
consistent (no more CamelCase keys):

- **Weather** (`weather_layer`): `we__` prefix, e.g. `HDD_2023` → `we__hdd_2023`,
  `airTemperatureMean_2023` → `we__air_temperature_mean_2023`. Stems in
  `weather.WEATHER_INDICATORS` are now snake_case.
- **Socioeconomic** (`social_ES_layer`): `so__` prefix, e.g.
  `NetIncomePerHousehold_2020` → `so__net_income_per_household_2020`. All
  `social.*_INDICATORS` output names are now snake_case.
- **POIs** (`pois_layer`): `poi_` prefix → `poi__`, e.g. `poi_amenity_food_count`
  → `poi__amenity_food_count` (group/subgroup snake-cased).
- **Essential Characteristics** (`ec__*`): the Spanish→English translation now
  emits snake_case, e.g. `ec__MainDwellings_HeatingType_Individual` →
  `ec__main_dwellings_heating_type_individual`. `translate_ec_column()` /
  `rename_ec_columns()` output snake_case keys.
- New helper `utils.to_snake_case()` for normalising identifiers to snake_case.

Consumers referencing the old column names must update to the new ones.

## [1.2.0] - 2026-07-13

### 🌦️ Annual weather indicators from ERA5-Land

A new **`weather_layer`** in `merge()` attaches annually-aggregated ERA5-Land
climate indicators to every building. Each building is snapped to the nearest
0.1° ERA5-Land cell **with data** (coastal buildings fall back to the closest
inland cell), and the per-cell yearly statistics are added as `{Indicator}_{year}`
columns (year as a suffix, mirroring `social_ES`). It runs **before** the POI join
and uses `hypercadaster_ES.weather`.

#### Added
- `merge()` parameters: `weather_layer` (bool), `weather_years` (int = N most-recent
  **complete** calendar years, or an explicit list, default 5), `weather_indicators`
  (subset selector, default all), `weather_hdd_base` / `weather_cdd_base` (°C degree-day
  bases, default 18 / 21), `weather_bbox` (a predefined WGS84
  `[min_lon, min_lat, max_lon, max_lat]` download extent).
- Nine indicators per year: `HDD`, `CDD` (heating/cooling degree days),
  `precipitation` (mm), `GHI` (kWh/m²), `airTemperatureMean` / `_Min` / `_Max` (°C),
  `relativeHumidityMean` (%), `windSpeedMean` (m/s). See
  `hypercadaster_ES.weather.WEATHER_INDICATORS`.
- `weather.join_weather()` orchestrator. Cell resolution and per-cell statistics
  are computed over the **unique** snapped cells, not per building, so the cost is
  independent of the number of buildings (scales to city/province frames).
- ERA5-Land cache directory `utils.weather_era5_dir_(wd)` = `{wd}/weather/era5land`,
  created by `utils.create_dirs`.

#### ⚡ ARCO analysis-ready Zarr gatherer (priority, no queue)
- `weather.load_ERA5Land` now gathers with a two-tier strategy: **first** the CDS
  [Analysis-Ready Cloud-Optimised (ARCO)](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=analysis_ready_data)
  Zarr stores over HTTPS (`_load_ARD`, Bearer-authenticated with the `~/.cdsapirc`
  key — **no `retrieve` queue**), and **only if that fails** the classic cdsapi
  retrieve (GRIB grid / CSV timeseries). Toggle with `HC_ERA5_ARD=0/1`.
  A full year over a small area is fetched in ~seconds vs the queue's minutes-to-hours.
- **Province-adaptive download**: the grid download/cache extent is derived from the
  requested area (snapped outward to whole degrees), replacing the previous hard-coded
  Catalan region — any Spanish province now works, and same-tile municipalities share
  one cache.
- **Single-municipality** merges fetch only the ERA5-Land point nearest the municipality
  centroid (timeseries endpoint) instead of the whole grid, falling back to the grid if
  that point has no data.
- New dependencies for the ARD path: `zarr`, `aiohttp` (missing → graceful fallback to
  the cdsapi retrieve).

### 🧮 Socioeconomic indicators from `social_ES` (INE)

A new **`social_ES_layer`** in `merge()` attaches INE socioeconomic and
demographic indicators to every building, joining each source dataset at its own
finest geographic level (census **section** → **district** → **municipality** →
**province**) using the codes added by `census_layer`. It runs **before** the POI
join. Output columns use the `{Indicator}_{year}` convention (year as a suffix),
e.g. `NetIncomePerHousehold_2020`, keeping the most recent `social_ES_years`
(default 5) per dataset.

#### Added
- `hypercadaster_ES.social` module with `join_social_ES()` and the curated
  indicator maps. Datasets (`social.ALL_DATASETS`): `atlas` (Household Income
  Distribution Atlas — ~20 headline income/inequality/demographic indicators,
  section level), `population` (census population shares: foreign nationality/
  birth, sex, broad age bands), `education` (education level + labour-force status
  shares), `rental` (municipal rental price index), `price` (provincial housing
  price index, quarterly→annual), `electricity` (district electricity-consumption
  percentiles).
- `merge()` parameters: `social_ES_layer` (bool), `social_ES_years` (int, default
  5), `social_ES_datasets` (subset selector, default all). Source files are
  fetched once for the whole of Spain and cached under `{wd}/INE/…` by
  `social_ES` (EUPL-1.2), then reused on subsequent runs.
- Degrades gracefully: missing `social_ES`, absent `section_code`, or a dataset
  with no coverage for the selected area is skipped with a warning rather than
  failing the merge.
- **Essential Characteristics downscaling** — the INE *Essential Characteristics
  of Population and Households* survey is downscaled to building level via
  `social.join_essential_characteristics()`, adding `ec__*` proportion columns
  (age, income band, household nationality, dwelling size, building type/age,
  heating, vehicles, internet, …). It is exposed as a `social_ES` dataset
  (`social.ESSENTIAL_CHARACTERISTICS = "essential_characteristics"`) folded into
  the `social_ES_layer`: included when `social_ES_datasets` is `None` or lists
  `"essential_characteristics"`, **and additionally gated on `use_CAT_files=True`**
  (it consumes the CAT-based `br__area_without_communals` / `br__building_spaces`
  per-use-type dicts and `year_of_construction`). Requesting it without
  `use_CAT_files` skips it with a warning. Uses the updated `social_ES` signature
  that accepts the GeoDataFrame directly (`hypercadaster_ES_input_gdf=`) instead of
  a pickle path. Note the underlying INE survey is only published for larger
  municipalities (~147 nationwide), so `ec__*` values populate only there;
  buildings elsewhere are left unset.
- `ec__*` columns are now emitted with **English PascalCase keys directly** from
  `merge()`, e.g.
  `ec__Viviendas principales - Tipo de calefacción ~ Sí, individual` →
  `ec__MainDwellings_HeatingType_Individual`. The translation is compositional
  (curated group/variable/subclass dictionaries + accent-stripped fallback for
  unseen categories) and idempotent. Exposed as `social.rename_ec_columns(df)`
  (for pre-existing Spanish-named frames), `social.translate_ec_column()` and
  `social.ec_column_rename_map()`.

### 🏠 Addresses now sourced from CartoCiudad

Addresses are now taken from **CartoCiudad** (CNIG) instead of the Cadastre's
INSPIRE Address feed. CartoCiudad is distributed as one GeoPackage per province
and is auto-downloaded, by province name, from the CNIG *Centro de Descargas*
(the most recent monthly edition is always fetched). The Cadastre is still used
for parcels, buildings and CAT files.

#### Added
- `downloaders.cartociudad_downloader()` — resolves each province's current file
  and downloads/extracts its address GeoPackage to `{wd}/cartociudad/{province}.gpkg`.
  (Matches provinces by **name**: the CNIG `codProvincia` filter does not follow
  INE province codes.)
- `mergers.get_cartociudad_address()` — reads the CartoCiudad `portalpk_publi`
  address points, maps them to the canonical address schema, and recovers each
  point's `building_reference` via a spatial join to the cadastral parcels
  (`mergers._assign_points_to_parcels`, extracted from the old Barcelona path).
- New address columns: `population_entity`, `address_source`,
  `address_last_modification`, `postal_address_specification` (= "Portal").
- `downloaders.normalize_cartociudad_street_type()` — normalises the inconsistent
  `tipo_vial` to the canonical Catastro street-type name (see *Changed*). A full
  scan of all 52 provinces produced a mapping-review CSV (with per-province
  provenance) under `{wd}/cartociudad/street_type_mapping_review.csv`.
- `utils.match_building_space_postal_addresses()` — matches each building space's
  CAT postal address to the closest parcel address, producing three per-space
  columns: `building_space_postal_address` (the **matched CartoCiudad address**),
  `building_space_postal_address_from_CAT_file` (the **original CAT value**), and
  `building_space_postal_address_location` (the matched point). All three are
  building-level `{use_type: […]}` dicts that explode at the building-space
  resolution.
- `hc.merge(verbose=…)` — new parameter (default `"simple"`) that suppresses the
  per-stage `[stage +… | RSS …]` markers and per-municipality progress logs
  (`assign_building_zones` / `join_other_constructions`); pass `verbose="full"`
  to restore them (`utils.set_verbose` / `utils.verbose_log`).

#### Changed
- **Addresses are always compacted** to one row per parcel (`building_reference`),
  with per-address columns as aligned lists. The `compact_addresses` parameter of
  `hc.merge()` has been **removed** (behaviour is now always-on).
- **Renamed the compacted address columns** for clarity:
  `street_full_labels` → `postal_addresses_with_extensions`,
  `street_full_clean` → `postal_addresses_clean`,
  `address_location` → `postal_addresses_location`,
  `specification` → `postal_address_specification`.
- **Street-type normalisation.** `tipo_vial` regional-language/bilingual/
  descriptor/abbreviation/typo variants map to the Spanish canonical name
  (`AVINGUDA`/`KALEA`→`AVENIDA`/`CALLE`, `PLAÇA`→`PLAZA`, `PARTICULAR`→`PARTIDA`);
  genuine Spanish names with no Catastro type are kept; unrecognised short codes
  become `None`.
- **`building_space_postal_address` now holds the matched CartoCiudad address**
  (was the raw CAT value, which moved to `…_from_CAT_file`).
- A wrongly-elided Catalan `D'` before a consonant is normalised to `DE` in the
  full-address labels (`PASEO D'GUITART` → `PASEO DE GUITART`); valid elisions
  before a vowel/h (`D'URGELL`) are kept (`utils._expand_catalan_elision`).
- `postal_code` now comes from CartoCiudad (`cod_postal`); the postal-code boundary
  spatial join (`join_by_postal_codes`) is kept only as a fallback for parcels with
  no CartoCiudad address, and no longer overwrites an existing code.

#### Fixed
- POI join for large municipalities (e.g. Lleida city `25900`) failed with
  *"Must have equal len keys and value when setting with an iterable"*:
  `gpd.sjoin_nearest` emits one row per equidistant tie, inflating the fallback
  assignment. The nearest-parcel match (and the within-parcel join) are now
  de-duplicated to one row per POI (`utils.get_pois_open_street_maps`).
- `cadaster_downloader` works around a Catastro INSPIRE feed bug where
  special-character municipality names (e.g. the `Ç` in *Sant Llorenç de Morunys*,
  `25237`) produce a broken download URL: it validates the download is a real zip
  and retries with collapsed spaces (`downloaders._download_inspire_zip`).

#### Deprecated / removed
- The INSPIRE **Address** layer (`ES.SDGC.AD`) is no longer downloaded
  (`cadaster_downloader` still fetches parcels and buildings).
- The Barcelona Open Data **carrerer** street/address register download and its
  reader (`_process_barcelona_open_data` / `process_open_data_addresses`) and the
  old `get_cadaster_address` are deprecated (commented out).

## [1.1.0] - 2026-06-04

### 🚀 DuckDB Migration — Eliminating User-Facing RAM Peaks

The internal persistence layer has been migrated from pickle-based artifacts to
**DuckDB** with native spatial support. The central `building_results.duckdb`
file is now the canonical output of ``hc.merge()`` — pickle files are no longer
written by the library (user scripts may still materialise and save pickles as
an escape hatch).

#### Added

**DuckDB Persistence Layer** (`_db.py`)
- Central DuckDB file per ``results_dir`` with spatial extension (native GEOMETRY)
- Per-zone shard DBs for parallel worker writes (no single-writer contention)
- Schema reconciliation across shards (lazy ``ALTER TABLE ADD COLUMN``)
- Lossless round-trip for opaque Python objects (dict/list → pickled BLOB)
- CRS sidecar storage in ``_meta`` table
- ``ResultsHandle`` — lightweight wrapper around DB + cadaster_code
- Streaming readers (``read_df_safe_chunks``) for bounded-RAM materialisation
- Automatic WAL checkpointing and memory cap

**API Additions**
- ``hc.ResultsHandle`` — public class for lazy DB access
- ``hc.utils.get_heavy_columns_for_building()`` — fetch shadow/terrain BLOBs per building
- ``plot_zones_ratio`` parameter on ``hc.merge()`` to control plot scope
- ``force_update`` and ``cleanup_shards`` parameters for cache management

#### Changed

**Building Inference Pipeline**
- ``process_building_parts()`` now returns ``ResultsHandle`` (was ``(sbr_df, br_df)``)
- Per-zone writes: pickle → per-zone ``{zone}.duckdb`` shard files
- Phase A: shard ingestion via ``ATTACH``/``INSERT`` into central DB
- Phase B materialisation removed from ``process_building_parts`` (DB is the artifact)
- Aux frames (``gdf_global``, ``gdf_footprints_global``) stored in DuckDB tables
- Workers query aux slices on demand instead of COW-inheriting full frames

**Merger**
- SBR aggregation rewritten in SQL (``GROUP BY`` + ``json_group_object``) —
  replaces pandas ``groupby``/``apply`` dict construction (dominant RAM peak)
- ``buildings`` table written to central DB for every municipality

**Data Reading**
- ``read_br_inferred_indicators()`` / ``read_sbr_inferred_indicators()`` now query DuckDB
- ``read_addresses_indicators()`` queries DuckDB with pickle fallback

#### Removed

- Municipality-level pickle writes (``{code}_{sbr,br}_results.pkl``)
- ``_read_compressed_pickle()`` and gzip/zstd dual-decoder
- Per-zone pickle writes (replaced by shard DBs)
- ``_downcast_floats()`` (DuckDB column types provide same memory shape)

#### Performance Impact

- **RAM peak**: eliminated — the full sbr/br DataFrames are no longer held
  in-process during merging; SQL runs against the DB on disk
- **Resume semantics**: re-running with same ``(code, results_dir)`` skips
  completed zones (``zone_status`` table); delete the DB file for clean run
- **Dependency**: ``duckdb >= 1.5.3`` (spatial extension)

#### Migration Notes for User Scripts

- ``hc.merge()`` still returns a GeoDataFrame (backward compatible)
- The central ``building_results.duckdb`` is the persistent artifact
- ``read_*_indicators()`` still return pandas DataFrames (signature unchanged)
- Heavy BLOB columns (shadows, terrain grids) are excluded from bulk reads;
  use ``hc.utils.get_heavy_columns_for_building()`` for per-building access
- Pass ``wd=`` to ``plot_building_shadows_analysis()`` to auto-hydrate heavy columns

### ⚡ EnergyPlus Interoperability

Building inference outputs can now be exported to runnable **EnergyPlus** models
with real local weather.

#### Added

**Energy model generation** (`energy.py`)
- ``hc.energy.build_energy_model(gdf, building_reference, ...)`` — per-space 3-D thermal
  model exported as an EnergyPlus **IDF** via ``eppy`` + ``geomeppy`` (both MIT)
- Spanish archetype envelopes and constructions (``hc.energy.building_archetype``),
  window-to-wall-ratio prediction (``hc.energy.building_wwr``)
- YAML-driven defaults (``energy_config.yaml``) with
  ``hc.energy.configure()`` / ``hc.energy.get_config()`` overrides
- ``hc.energy.plot_idf_geometry()`` — 3-D viewer for a generated IDF

**Weather → EPW** (`weather.py`)
- ERA5-Land nearest-cell extraction with coastal fallback
- ``hc.weather.get_municipality_weather()`` — hourly timeseries for the closest cell
- ``hc.weather.weather_statistics()`` — heating/cooling degree days + climate summary
- ``hc.weather.municipality_epw()`` — cached per-year EnergyPlus EPW files, fed into
  ``build_energy_model(weather_year=...)``

### 📍 Points of Interest (OpenStreetMap)

#### Added

- ``pois_layer=True`` on ``hc.merge()`` — attaches per-building POI indicators
  from OpenStreetMap (groups: ``amenity``, ``emergency``, ``healthcare``,
  ``leisure``, ``office``, ``shop``, ``tourism``)
- Per group/subgroup columns: on-building counts and IDs
  (``poi_{prefix}_count``, ``poi_{prefix}_ids``) plus proximity counts within
  100 m / 250 m / 500 m / 1000 m / 1500 m of the building centroid
- Raw OSM query results cached under ``open_street/`` so re-runs skip the network

---

## [1.0.0] - 2025-08-28

### 🚀 Major Release - Initial Public Release

This marks the first major release of hypercadaster_ES, providing comprehensive Spanish cadastral data analysis capabilities.

#### Added

**Core Architecture**
- **Complete library structure** with 6 main modules for specialized functionality
- **Modular design** enabling flexible usage patterns from basic to advanced analysis
- **Comprehensive error handling** and robust data processing pipeline
- **Memory-efficient processing** optimized for municipal to provincial-level analysis

**Data Integration Capabilities**
- **Spanish cadastral data integration** with buildings, parcels, addresses, and zones
- **Multi-source data merging** with census tracts, postal codes, and elevation data
- **Barcelona open data integration** with neighborhoods, establishments, and enhanced addressing
- **CAT file processing** for detailed building space and horizontal property division data

**Advanced Analysis Features**
- **Building inference pipeline** with geometric analysis and space classification
- **Orientation and environmental analysis** including shadow calculations and street relationships
- **Floor footprint calculation** and building envelope analysis
- **Thermal analysis properties** for energy modeling applications

**Geographic Coverage**
- **National coverage** of peninsular Spain, Balearic Islands, and Canary Islands
- **Provincial and municipal-level** processing capabilities
- **Enhanced Barcelona coverage** with city-specific open data layers
- **Scalable processing** from individual buildings to entire autonomous communities

**External Tool Integration**
- **IREC energy simulation** dataset preparation and format conversion
- **Interoperability functions** for building energy modeling workflows
- **Visualization utilities** for spatial analysis and result interpretation
- **Export capabilities** for GIS and mapping applications

**Documentation and Examples**
- **Comprehensive documentation** with installation, configuration, and API reference
- **Practical examples** demonstrating various usage scenarios
- **Complete data schema reference** with 200+ possible output columns
- **Use case documentation** covering multiple application domains

#### Core Functions

**Primary Entry Points**
- `download()`: Automated data acquisition from multiple Spanish government sources
- `merge()`: Comprehensive data integration and processing pipeline

**Data Processing Modules**
- `mergers.py`: Advanced data joining and integration engine
- `downloaders.py`: Multi-source data acquisition and management
- `building_inference.py`: Geometric analysis and building space inference
- `utils.py`: 50+ utility functions for spatial analysis and data processing
- `interoperability.py`: External tool integration and format conversion

#### Geographic Data Sources

**Spanish Government Sources**
- **Spanish Cadastral Service**: Buildings, parcels, addresses, CAT files
- **National Statistics Institute (INE)**: Census tracts, demographics, administrative boundaries
- **National Geographic Institute (IGN)**: Digital elevation models, topographic data
- **Spanish Postal Service**: Postal code boundaries and delivery areas

**Regional and Municipal Sources**
- **Barcelona Open Data Portal**: Commercial establishments, neighborhood boundaries
- **OpenStreetMap Integration**: Street networks, points of interest, validation data

#### Output Data Schema

**Basic Building Information**
- Core identifiers, geometry, and physical characteristics
- Complete address information with administrative context
- Usage classifications and construction details

**Advanced Analysis Results** (with building_inference=True)
- Floor-by-floor geometric calculations and area distributions
- Building orientation and environmental context analysis
- Thermal envelope properties for energy modeling
- Shadow analysis and solar exposure calculations

**Detailed Space Analysis** (with CAT files)
- Individual space-level information and usage classifications
- Economic valuations and communal area calculations
- Horizontal property division analysis
- Statistical aggregations by space type and floor level

#### Technical Specifications

**Performance Characteristics**
- **Memory Efficiency**: Optimized for datasets up to 2M+ buildings
- **Processing Speed**: Municipal analysis in minutes to hours
- **Scalability**: Provincial analysis capabilities with appropriate hardware
- **Data Quality**: Automated validation and consistency checking

**Software Requirements**
- **Python 3.10+** compatibility with modern dependency management
- **Core Dependencies**: pandas, geopandas, shapely, requests
- **Optional Dependencies**: Advanced visualization and analysis libraries

### 🔄 Enhanced Core Functionality (Latest Updates)

This section documents significant enhancements implemented to strengthen the v1.0.0 release with improved usability, performance, and reliability.

#### Geographic Parameter Handling Enhancements

**Flexible Parameter Combination**
- **Multiple parameter support**: `download()` and `merge()` functions now accept any combination of `province_codes`, `ine_codes`, and `cadaster_codes`
- **Automatic list conversion**: All geographic parameters automatically converted to lists for consistent processing
- **Smart deduplication**: Automatic removal of duplicate municipalities across different parameter types
- **Backward compatibility**: All existing usage patterns remain fully functional

```python
# ✅ NEW: Combine multiple geographic parameters
hc.download(
    "./data",
    province_codes="25",                    # Entire Lleida province
    ine_codes=["08019", "46250"],          # Barcelona and Valencia cities
    cadaster_codes=["03014", "11012"]      # Additional municipalities
)
```

#### Building Analysis Safety & Performance

**Single Municipality Constraint**
- **Resource protection**: Building inference (`building_parts_inference=True` and `building_parts_plots=True`) restricted to single municipalities only
- **Clear error handling**: Descriptive `ValueError` raised when multiple municipalities attempted with building analysis
- **Performance optimization**: Prevents accidental resource-intensive operations on large datasets
- **Guided workflows**: Example files demonstrate proper usage patterns for multi-municipality analysis

**Random Zone Visualization**
- **New parameter**: `plot_zones_ratio=0.01` controls percentage of zones visualized (default: 1%)
- **Smart sampling**: Random zone selection reduces memory usage while maintaining representative coverage
- **Minimum guarantee**: At least 1 zone always plotted regardless of ratio setting
- **Configurable visualization**: Adjustable ratio allows fine-tuning of plot generation vs. performance

```python
# ✅ NEW: Control visualization scope
gdf = hc.merge(
    "./data",
    cadaster_codes=["25023"],           # Single municipality required
    building_parts_inference=True,      # Advanced analysis enabled
    building_parts_plots=True,          # Visualization enabled
    plot_zones_ratio=0.02              # Plot 2% of zones
)
```

#### Code Quality & Reliability Improvements

**Enhanced Error Handling**
- **Standardized logging**: Consistent `sys.stderr.write()` usage throughout data processing pipeline
- **Robust data processing**: Improved handling of edge cases and data inconsistencies
- **Critical bug fixes**: Added missing '0000' entry in `building_space_typologies` preventing processing failures
- **Comprehensive validation**: Better parameter validation and user feedback

**Example Files Overhaul**
- **Constraint compliance**: Updated `buildings_complete_inference.py` to handle single municipality constraint properly
- **Multi-municipality patterns**: Individual processing with result combination for building inference workflows
- **New example file**: `multi_municipality_basic.py` demonstrates efficient multi-municipal processing without inference
- **Enhanced documentation**: Improved comments, usage guidance, and parameter explanations

#### API Parameter Updates

**New Function Signatures**
```python
# Enhanced download function
hc.download(
    wd: str,
    province_codes: Optional[Union[str, List[str]]] = None,    # ✅ Enhanced
    ine_codes: Optional[Union[str, List[str]]] = None,         # ✅ Enhanced  
    cadaster_codes: Optional[Union[str, List[str]]] = None,    # ✅ Enhanced
    # ... existing parameters
)

# Enhanced merge function
hc.merge(
    wd: str,
    province_codes: Optional[Union[str, List[str]]] = None,    # ✅ Enhanced
    ine_codes: Optional[Union[str, List[str]]] = None,         # ✅ Enhanced
    cadaster_codes: Optional[Union[str, List[str]]] = None,    # ✅ Enhanced
    # ... existing parameters
    plot_zones_ratio: float = 0.01,                           # ✅ NEW
)
```

#### Workflow Improvements

**Efficient Multi-Municipality Processing**
- **Individual analysis**: Process municipalities separately when building inference is required
- **Result combination**: Automatic merging of individual municipality results
- **Performance optimization**: Memory-efficient processing for large-scale analysis
- **Flexible deployment**: Support for both single and multi-municipality workflows

**Enhanced User Experience**
- **Clear constraints**: Explicit validation prevents common usage errors
- **Better examples**: Comprehensive example files for different usage scenarios
- **Improved documentation**: Enhanced parameter descriptions and usage guidance
- **Performance predictability**: Clearer expectations for resource requirements

### 🔧 Technical Implementation

#### Data Processing Pipeline
1. **Download Phase**: Automated acquisition from multiple government sources with enhanced parameter handling
2. **Integration Phase**: Spatial and attribute joining with topology validation and smart deduplication
3. **Analysis Phase**: Constraint-aware geometric inference with configurable visualization
4. **Export Phase**: Format conversion and result preparation with improved error handling

#### Coordinate Reference Systems
- **Primary CRS**: EPSG:25831 (ETRS89 / UTM zone 31N) for Spain
- **Regional Support**: EPSG:25830 for western Spain, EPSG:25828/25829 for islands
- **Automatic Projection**: Coordinate system handling and transformation

#### Data Quality Assurance
- **Geometric Validation**: Automatic topology checking and correction
- **Attribute Consistency**: Standardized classification systems
- **Temporal Synchronization**: Quarterly data update alignment
- **Error Handling**: Comprehensive exception management

### 📊 Usage Statistics and Capabilities

#### Scale Capabilities
- **Individual Building**: Single building detailed analysis
- **Neighborhood**: 100-10,000 buildings with full inference
- **Municipal**: 1,000-500,000 buildings with configurable analysis depth
- **Provincial**: 100,000-2M+ buildings with performance optimizations

#### Analysis Depth Options
- **Basic**: Core building and address information
- **Enhanced**: Additional administrative and environmental context
- **Advanced**: Full geometric inference and thermal properties
- **Complete**: All features including detailed space analysis

### 🏆 Key Achievements

#### Research and Development
- **4+ years** of development and testing with real-world datasets
- **Collaboration** with CIMNE research institute and UPC university
- **Integration** of multiple Spanish government data sources
- **Validation** through academic research and practical applications

#### Community and Applications
- **Open Source**: EUPL v1.2 license supporting academic and commercial use
- **Documentation**: Comprehensive guides and API reference
- **Examples**: Practical use cases across multiple domains
- **Extensibility**: Modular architecture supporting custom analysis

### 🔮 Future Roadmap

#### Recently shipped
- ✅ INE socioeconomic integration via `social_ES` (income atlas, population,
  education, rental & housing price, electricity, Essential Characteristics) — v1.2.0
- ✅ EnergyPlus IDF generation and automatic simulations — v1.1.0+
- ✅ OpenStreetMap POI proximity indicators — v1.1.0
- ✅ Nationwide addresses from CartoCiudad — v1.2.0

#### Short-term Improvements
- Performance optimizations for large-scale processing
- Enhanced error handling and user feedback
- Additional data validation and quality checks

#### Medium-term Features
- Basque Country and Navarre cadastral integration
- Enhanced visualization and reporting capabilities
- Predicting WWR / façade material / energy systems (`epc_CAT`)
- Interoperability with VoxCity and city2graph

---

## Development Notes

### Version Numbering

hypercadaster_ES follows [Semantic Versioning](https://semver.org/):
- **Major version** (1.x.x): Breaking changes or major new capabilities
- **Minor version** (x.1.x): New features, backward compatible
- **Patch version** (x.x.1): Bug fixes, improvements, backward compatible

### Release Schedule

- **Major releases**: Annually or for significant architectural changes
- **Minor releases**: Quarterly for new features and data source additions
- **Patch releases**: Monthly for bug fixes and improvements

### Supported Versions

- **Current version** (1.0.x): Full support with updates and bug fixes
- **Previous major** (0.x.x): No previous versions exist
- **Legacy versions**: Will be supported for 1 year after major version release

---

*For more information about specific changes, see individual pull requests and commit history on [GitHub](https://github.com/BeeGroup-cimne/hypercadaster_ES).*

---

[← Contributing](contributing.md) | [Back to README](../README.md)