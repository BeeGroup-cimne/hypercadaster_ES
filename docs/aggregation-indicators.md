# 🧩 Aggregation indicators: every output field, defined

What each field of the aggregation output means: the square grid and H3 cells,
the building footprints, the weather stations and the rasters that
`hc.aggregation.export_merged` / `export_tiles` / `aggregate_and_export` write,
how each value is computed from the merged buildings or from the rasters, and
which QGIS map draws it. Everything here is driven by
[`aggregation_config.yaml`](../hypercadaster_ES/aggregation_config.yaml): an
entry whose input column the merged frame lacks (a layer left off, a source
that failed) is not written, and the provenance table says why.

For the merged building columns themselves (`we__*`, `so__*`, `rs__*`,
`oc__*`...) see [Output Data Schema](output-schema.md); for how the climate,
the satellite and the pedestrian heat are modelled, [Weather indicators &
microclimate](microclimate.md), [Land surface temperature](lst-model.md) and
[Heat in the city](heat-stress.md).

---

## 1. How to read the output

### 1.1 Layers and files

| Layer | Geometry | One row per | Key |
|---|---|---|---|
| `grid_100m` (any `grid_{size}m`) | Square cells, sides aligned to multiples of the size in the frame's metric CRS (EPSG:25831 in Catalonia) | Cell with buildings or satellite / street pixels (`cells: all`; `with_buildings`: only those with buildings) | `cell_id` |
| `h3_100m` (any `h3_{size}m`, `h3_r{res}`) | H3 hexagons of the resolution closest to that size (100 m → resolution 10, ~15 000 m²) | Same | `h3_id` |
| `grid_100m_overview`, `h3_100m_overview` | ~1 km cells (10 × 10 grid cells; H3 resolution 8) | Coarser cell holding finer ones | `cell_id` / `h3_id` |
| `buildings` | Cadastral footprints inside the municipalities' outline | Building | `building_reference` |
| `weather_stations` | Points | Weather station the climate was aligned to | `station` |

Files in `{wd}/aggregations/{name}/`:

| File | Content |
|---|---|
| `{name}_{layer}_{group}.gpkg` | One GeoPackage per layer and group of maps (Heat stress, Climate, Pedestrian heat stress, Surface temperature, Vegetation, Building stock, Population and income): the key, `n_buildings`, `cell_area_ha` and the columns of that group's maps, every year |
| `{name}_{layer}_other.gpkg` | The columns no map draws |
| `{name}_{layer}_overview_{group}.gpkg` | The overview cells of the group |
| `{name}_weather_stations.gpkg` | The stations, all their columns |
| `{name}_columns.csv` | Provenance: every configured output, its source column, its aggregation and status (`aggregated`, or `skipped: ...` with the reason) |
| `{name}_files.json` | Index `{layer: {group: file}}`; `aggregation.read_output(out_dir, name, layer)` joins a layer back |
| `{name}_satellite.tif` | The gap-filled satellite raster (10 m) the cell statistics come from, clipped to the area (§4.1) |
| `outdoor_comfort/{code}/` | By municipality, the pedestrian heat stress rasters and greenshadow's terrain (§4.2) |
| `{name}.qgz` | The QGIS project: one group per layer, subgroups per group of maps, the rasters, the stations on top, an OpenStreetMap basemap |

With `geopackage: split: false`, all the layers are in one `{name}.gpkg`.

### 1.2 Names and years

- **Cell outputs** have short names (`t_mean_2025`, `dwellings_per_ha`); the
  building columns they come from keep the merge's prefixes (`we__`, `so__`,
  `rs__`, `oc__`).
- **`{year}`** stands for each year the merge produced: one column per year
  (`heatwave_days_2016` ... `heatwave_days_2025`). The climate has the
  `weather_years` complete calendar years; each socioeconomic dataset its own
  latest `social_ES_years` (the income atlas lags two years, the dwellings
  census is 2021 only, the empty dwellings 2001 / 2011 / 2021). In QGIS one map
  holds all the years of an indicator and the **temporal controller** steps
  through them, from 1 January `weather_years` / `social_ES_years` back to
  1 January of the last complete year (2016–2025 in 2026); a map shows each
  year's value, keeps its last value until the next one is published, and
  nothing before its first.
- **Satellite and pedestrian outputs** have no year: they describe one summer
  (the satellite raster's season, the pedestrian layer's
  `outdoor_comfort_year`), named in the project's group labels.

### 1.3 From buildings to cells

Each building counts in every cell its footprint overlaps, **by the share of
its footprint in that cell** (`buildings: assign: footprint`; `centroid`: each
building whole in its centroid's cell). With `a` = the footprint area in the
cell and `f` = that share of the building's footprint:

| Aggregation | Cell value |
|---|---|
| `sum` | Σ value · f — an amount split between the cells the building touches |
| `sum_per_ha` | Σ value · f / `cell_area_ha` |
| `mean` | Σ value · a / Σ a — footprint-area weighted |
| `mean` with `weight: w` | Σ value · w · f / Σ w · f — e.g. weighted by the dwellings, so a census-tract figure counts as often as households live under it |
| `median` | Footprint-area weighted median |
| `min`, `max` | Over every building touching the cell |
| `share` (`values`) | Σ a over the buildings whose value is one of `values` / Σ a over the buildings with a value |

**Cells without buildings** (`empty` rule, the provenance table states it per output):

| Rule | Cell without buildings |
|---|---|
| `zero` | 0 inside the municipalities' outline (no dwellings there), NULL outside it (its buildings are not in the frame). Amounts and densities |
| `null` (default) | NULL: a mean of nothing (income, floors, year of construction, shares) |
| `interpolate` | Linear interpolation (Delaunay triangles) between the centres of the cells with buildings; beyond their hull, the nearest one. Fields that exist everywhere: the climate |

The building **maps** of a `null` output draw only the cells with buildings.
An output with no value in any cell (e.g. an all-NaN input) is dropped.

### 1.4 Overview cells

Zoomed out beyond 1:150 000 (`qgis: overview`), each grid / H3 map is drawn
from the overview layer: each coarse cell holds the **plain mean of the cells
it contains** (NaN left out), so it is on the same scale and legend; its
`n_buildings` is the mean of its cells' too (> 0 where any has buildings).
Only the columns some map draws are kept there.

---

## 2. Cell fields (`grid_*`, `h3_*`)

### 2.1 Identity

| Field | Unit | Description |
|---|---|---|
| `cell_id` | – | Grid cell id `"{floor(x/size)}_{floor(y/size)}"` in the frame's metric CRS: the same cell has the same id in every run and area |
| `h3_id` | – | H3 index of the hexagon |
| `n_buildings` | count | Buildings whose footprint touches the cell (a building on a border counts in each cell) |
| `cell_area_ha` | ha | Area of the cell (1 ha for a 100 m square); the denominator of the `_per_ha` outputs |

### 2.2 Building stock

From the cadastre (INSPIRE buildings; the CAT files for dwellings, units and
floor area by use: `use_CAT_files=True`).

| Field | Unit | Source column | Aggregation · empty | Description | Map |
|---|---|---|---|---|---|
| `dwellings` | count | `n_dwellings` | sum · zero | Cadastral residential units in the cell | |
| `dwellings_per_ha` | 1/ha | `n_dwellings` | sum_per_ha · zero | Dwelling density | Building stock |
| `building_units` | count | `n_building_units` | sum · zero | Cadastral units of any use (dwellings, premises, parking spaces...) | |
| `built_area_m2` | m² | `building_area` | sum · zero | Gross floor area above ground | |
| `built_area_m2_per_ha` | m²/ha | `building_area` | sum_per_ha · zero | Built floor area per hectare; / 10 000 = the floor area ratio | Building stock |
| `footprint_m2_per_ha` | m²/ha | `footprint_area_m2` (the footprint polygon's area) | sum_per_ha · zero | Built-up ground per hectare; / 10 000 = the ground coverage | Building stock |
| `area_residential_m2` | m² | `building_area_residential` | sum · zero | Residential floor area (CAT) | |
| `area_residential_m2_per_ha` | m²/ha | `building_area_residential` | sum_per_ha · zero | Residential floor area per hectare | Building stock |
| `area_commercial_m2` | m² | `building_area_commercial` | sum · zero | Commercial floor area (CAT) | |
| `area_offices_m2` | m² | `building_area_offices` | sum · zero | Office floor area (CAT) | |
| `area_industrial_m2` | m² | `building_area_industrial` | sum · zero | Industrial floor area (CAT) | |
| `area_warehouse_parking_m2` | m² | `building_area_warehouse_parking` | sum · zero | Storage and parking floor area (CAT) | |
| `area_agricultural_m2` | m² | `building_area_agricultural` | sum · zero | Agricultural floor area (sheds, barns) | |
| `residential_area_share` | 0–1 | derived `building_area_residential / building_area` | mean weighted by `building_area` · null | Share of the floor area that is residential | |
| `share_residential` | 0–1 | `building_use` | share of `1_residential` · null | Footprint share of the buildings whose INSPIRE current use is residential | Building stock |
| `share_services` | 0–1 | `building_use` | share of `4_1_office`, `4_2_retail`, `4_3_publicServices` · null | ... offices, retail or public services | |
| `share_industrial` | 0–1 | `building_use` | share of `3_industrial` · null | ... industrial | |
| `share_agriculture` | 0–1 | `building_use` | share of `2_agriculture` · null | ... agricultural | |
| `floors_wmean` | floors | `n_floors_above_ground` | mean weighted by `footprint_area_m2` · null | Mean number of floors above ground, by footprint | Building stock |
| `floors_max` | floors | `n_floors_above_ground` | max · null | Tallest building touching the cell | |
| `year_built_wmean` | year | `year_of_construction` | mean weighted by `building_area` · null | Mean year of construction, by floor area | Building stock |
| `year_built_median` | year | `year_of_construction` | median · null | Footprint-weighted median year of construction | |
| `year_built_min` | year | `year_of_construction` | min · null | Oldest building | |
| `year_effective_wmean` | year | `year_of_effective_construction` | mean weighted by `building_area` · null | Mean year of the latest major reform (CAT's *antigüedad efectiva*), by floor area | |
| `share_declined_or_ruin` | 0–1 | `building_status` | share of `declined`, `ruin` · null | Footprint share of the buildings not usable under normal conditions | Building stock |
| `share_urban_zone` | 0–1 | `zone_type` | share of `urban` · null | Footprint share in cadastral urban (not rustic) zones | |
| `elevation_mean` | m | `elevation` | mean · null | Ground elevation of the buildings (DEM) | |
| `roof_area_m2` | m² | `br__above_ground_roof_area` | sum · zero | Roof area (only with `building_parts_inference`) | |
| `share_detached` | 0–1 | `br__detached` | mean · null | Share of detached buildings (inference only) | |
| `street_width_mean` | m | `br__street_width_main_orientation` | mean · null | Width of the street the main façade faces (inference only) | |

### 2.3 Population and income

Census-tract figures (INE via `social_ES`, `social_ES_layer=True`) carried by
every building of the tract: **averaged** over the cell weighted by the
dwellings, never summed; the residents are estimated per building first.

| Field | Unit | Source column | Aggregation · empty | Description | Map |
|---|---|---|---|---|---|
| `residents_est` | people | derived `estimated_residents` = `n_dwellings × ctagg__people_per_dwelling` | sum · zero | Residents: each building's dwellings times its tract's people per cadastral dwelling | |
| `residents_est_per_ha` | people/ha | `estimated_residents` | sum_per_ha · zero | Population density | Population and income |
| `foreign_residents_est_{year}` | people | derived `estimated_residents × so__pct_foreign_nationality_{year} / 100` | sum · zero | Residents of foreign nationality | |
| `foreign_residents_est_per_ha_{year}` | people/ha | same | sum_per_ha · zero | Their density | Population and income |
| `net_income_per_household_{year}` | € | `so__net_income_per_household_{year}` | mean weighted by `n_dwellings` · null | Mean net income per household (Income Atlas, census tract) | Population and income |
| `net_income_per_person_{year}` | € | `so__net_income_per_person_{year}` | same · null | Mean net income per person | |
| `gini_index_{year}` | 0–100 | `so__gini_index_{year}` | same · null | Gini index of the income distribution | |
| `average_age_{year}` | years | `so__average_age_{year}` | same · null | Mean age of the population | |
| `household_size_{year}` | people | `so__average_household_size_{year}` | same · null | Mean household size (census) | |
| `pct_foreign_{year}` | % | `so__pct_foreign_nationality_{year}` | same · null | Population of foreign nationality | Population and income |
| `pct_foreign_born_{year}` | % | `so__pct_foreign_born_{year}` | same · null | Population born abroad | |
| `pct_unemployed_{year}` | % | `so__pct_unemployed_{year}` | same · null | Unemployed (Education & Employment Census) | |
| `pct_edu_lte_lower_secondary_{year}` | % | `so__pct_edu_lte_lower_secondary_{year}` | same · null | Population aged 16+ with at most lower-secondary studies | Population and income |
| `pct_dwellings_empty_{year}` | % | `so__pct_dwellings_use_empty_{year}` | same · null | Empty dwellings of the **municipality** (censuses 2001, 2011, 2021) | |
| `pct_rented_{year}` | % | `so__pct_main_dwellings_rented_{year}` | same · null | Main dwellings that are rented (2021 census) | |
| `people_per_dwelling` | people | `ctagg__people_per_dwelling` | same · null | The tract's population over its cadastral dwellings | |

### 2.4 Heat stress (air, at the buildings)

The climate layer (`weather_layer=True`): ERA5-Land moved to each building's
height, distance to the sea and urban heat island and aligned to the area's
weather stations ([how](microclimate.md)). Counts of **days per year** from the
hourly heat index (Lu & Romps), local daylight 09–20 h and night 21–08 h.
Every output: mean of the buildings, **interpolated** between cells.

| Field | Unit | Source column | Description | Map |
|---|---|---|---|---|
| `heatwave_days_{year}` | days | `we__heatwave_days_{year}` | Days whose daylight maximum heat index, and those of the two days before, exceed 33 °C (the days closing a run of ≥ 3 hot days) | Heat stress |
| `tropical_nights_{year}` | days | `we__tropical_nights_{year}` | Nights whose minimum heat index exceeds 20 °C | Heat stress |
| `torrid_nights_{year}` | days | `we__torrid_nights_{year}` | ... exceeds 25 °C | Heat stress |
| `infernal_nights_{year}` | days | `we__infernal_nights_{year}` | ... exceeds 30 °C | |
| `hi_max_caution_days_{year}` | days | `we__hi_max_caution_days_{year}` | Days whose daylight maximum heat index is 27–33 °C (NWS *caution*) | |
| `hi_max_extreme_caution_days_{year}` | days | `we__hi_max_extreme_caution_days_{year}` | ... 33–41 °C (*extreme caution*) | Heat stress |
| `hi_max_hazardous_days_{year}` | days | `we__hi_max_hazardous_days_{year}` | ... 41–52 °C (*danger*) | Heat stress |
| `hi_max_extreme_hazardous_days_{year}` | days | `we__hi_max_extreme_hazardous_days_{year}` | ... 52–92 °C (*extreme danger*) | |

### 2.5 Climate

| Field | Unit | Source column | Aggregation · empty | Description | Map |
|---|---|---|---|---|---|
| `t_mean_{year}` | °C | `we__air_temperature_mean_{year}` | mean · interpolate | Mean 2 m air temperature of the year | Climate |
| `hdd_{year}` | °C·day | `we__hdd_{year}` | mean · interpolate | Heating degree days, base 18 °C | Climate |
| `cdd_{year}` | °C·day | `we__cdd_{year}` | mean · interpolate | Cooling degree days, base 21 °C | Climate |
| `wind_mean_{year}` | m/s | `we__wind_speed_mean_{year}` | mean · interpolate | Mean 10 m wind speed (aligned to the stations by month) | Climate |
| `rh_mean_{year}` | % | `we__relative_humidity_mean_{year}` | mean · interpolate | Mean relative humidity | Climate |
| `precipitation_{year}` | mm | `we__precipitation_{year}` | mean · interpolate | Total precipitation | Climate |
| `ghi_{year}` | kWh/m² | `we__ghi_{year}` | mean · interpolate | Global horizontal irradiation, annual sum | Climate |
| `urban_heat_island_night_{year}` | K | `we__urban_heat_island_night_{year}` | mean · zero | Mean night-time warming of the air by the city added to ERA5-Land ([explained](heat-stress.md#1-the-urban-heat-island)); 0 without buildings | Climate |

### 2.6 Satellite, at the roofs

| Field | Unit | Source column | Aggregation · empty | Description | Map |
|---|---|---|---|---|---|
| `lst_roofs_mean` | °C | `rs__lst_{year}` | mean weighted by `footprint_area_m2` · null | Land surface temperature of the roofs (Landsat summer median over each footprint) | Surface temperature |
| `ndvi_roofs_mean` | – | `rs__ndvi_{year}` | same · null | NDVI of the roofs (Sentinel-2 summer median) | |

### 2.7 Satellite, over the whole cell

From the pixels of the 10 m satellite raster in the cell (§4.1), not from the
buildings: parks, fields and streets count. `{band}_{statistic}` for each band
and each statistic of `satellite: statistics`:

| Statistic | Description |
|---|---|
| `{band}_mean` | Mean of the cell's pixels |
| `{band}_std` | Standard deviation (population, ddof 0) |
| `{band}_p10`, `{band}_p90` | 10th and 90th percentiles (linear interpolation) |
| `{band}_interpolated_share` | Share of the cell's pixels filled by the gap filling (no clear observation; interpolated from valid pixels within 300 m). Gap-filled bands only |
| `green_share` | Share of pixels with NDVI ≥ 0.3 (vegetated) — map *Green share* |
| `n_pixels` | Pixels with a value in the cell (100 for a 100 m cell inside the area) |

The bands:

| Band | Unit | Description | Map (`_mean`) |
|---|---|---|---|
| `ndvi` | – | Summer median NDVI (Sentinel-2 L2A, clouds masked) | Vegetation |
| `lst` | °C | Summer median land surface temperature (Landsat 8/9 C2 L2, ~10:40 UTC) | Surface temperature |
| `lst_model_season` | °C | Modelled LST at the Landsat overpass, mean of every day of the season (`remote_sensing_lst_model`) | Surface temperature |
| `lst_model_heatwave` | °C | Same, mean of the season's heatwave days | Surface temperature |
| `lst_model_hottest` | °C | Same, on the day with the warmest air at the overpass | Surface temperature |
| `lst_model_rmse` | °C | The model's residual error at the pixel (clear dates) | Surface temperature |
| `lst_model_n_obs` | dates | Clear Landsat dates the pixel's model was fitted on | |
| `lst_afternoon_{season,heatwave,hottest}` | °C | Modelled LST at the MODIS Aqua day pass (~15:40 local summer time), 10 m (`remote_sensing_lst_fusion`) | Surface temperature (season, heatwave) |
| `lst_evening_{season,heatwave,hottest}` | °C | ... at the Terra night pass (~23:10) | Surface temperature (heatwave) |
| `lst_night_{season,heatwave,hottest}` | °C | ... at the Aqua night pass (~04:50, near the daily minimum; `hottest`: the warmest night) | Surface temperature |

The MODIS fusion bands are not gap-filled (no `_interpolated_share`). Map
*LST pixels interpolated* = `lst_interpolated_share`.

### 2.8 Pedestrian heat stress (by municipality, Catalonia)

From the 10 m means of the pedestrian points
(`outdoor_comfort/{code}/pedestrian_heat_stress_{year}_10m.tif`), over the
street space of the cell (parks and squares included; no gap filling): NULL
where the cell has no street space. `oc_{band}_mean` and `oc_{band}_p90`
(`outdoor_comfort: statistics`). Summer (June–August) of
`outdoor_comfort_year`, at 1.5 m over the ground ([method](heat-stress.md#2-pedestrian-heat-stress-hcoutdoor_comfort)).

| Band (`oc_{band}_mean`, `oc_{band}_p90`) | Unit | Description | Map (`_mean`) |
|---|---|---|---|
| `utci_midday` | °C | Mean UTCI, 11–17 h local time | Pedestrian heat stress |
| `tmrt_midday` | °C | Mean radiant temperature, 11–17 h | Pedestrian heat stress |
| `utci_daily_max` | °C | Mean of the days' maximum UTCI | Pedestrian heat stress |
| `utci_strong_hours` | h | Hours with UTCI > 32 °C (strong heat stress or worse) | |
| `utci_very_strong_hours` | h | Hours with UTCI > 38 °C | Pedestrian heat stress |
| `utci_extreme_hours` | h | Hours with UTCI > 46 °C | Pedestrian heat stress |
| `utci_very_strong_days` | days | Days whose maximum UTCI exceeds 38 °C | Pedestrian heat stress |
| `tree_utci_reduction` | K | Midday UTCI without the trees minus with them | Pedestrian heat stress |
| `tree_tmrt_reduction` | K | Midday Tmrt without the trees minus with them | Pedestrian heat stress |
| `shade_share` | 0–1 | Share of the direct sun blocked (buildings, trees), 09–19 h | Pedestrian heat stress |
| `sky_view_factor` | 0–1 | Share of the sky seen at 1.5 m through the crowns (horizontal surface) | Pedestrian heat stress |
| `tree_view_factor` | 0–1 | Share of the view taken by tree crowns | Pedestrian heat stress |

---

## 3. Building and station fields

### 3.1 `buildings`

The footprints inside the municipalities' outline with the merged columns
below (`building_layer: columns`; every year of the `{year}` ones). Their maps
share the legend of the cell output averaged from the same column, so a
colour means the same value on a building and on a cell.

| Field | Unit | Description | Map |
|---|---|---|---|
| `building_reference` | – | Cadastral reference of the building (14 characters) | |
| `cadaster_code` | – | Cadastral municipality code | |
| `building_use` | – | INSPIRE current use (`1_residential`, `2_agriculture`, `3_industrial`, `4_1_office`, `4_2_retail`, `4_3_publicServices`) | |
| `building_status` | – | `functional`, `declined`, `ruin` or `-` | |
| `year_of_construction` | year | Year of construction | Building stock |
| `year_of_effective_construction` | year | Year of the latest major reform | |
| `n_floors_above_ground` | floors | Floors above ground | Building stock |
| `n_dwellings` | count | Dwellings (CAT) | Building stock |
| `n_building_units` | count | Cadastral units | |
| `building_area` | m² | Gross floor area above ground | |
| `building_area_residential` | m² | Residential floor area (CAT) | |
| `footprint_area_m2` | m² | Footprint area | |
| `estimated_residents` | people | `n_dwellings × ctagg__people_per_dwelling` | Population and income |
| `estimated_foreign_residents_{year}` | people | `estimated_residents × so__pct_foreign_nationality_{year} / 100` | |
| `so__net_income_per_household_{year}` | € | Net income per household of its census tract | Population and income |
| `so__pct_foreign_nationality_{year}` | % | Foreign nationality, its census tract | Population and income |
| `so__pct_edu_lte_lower_secondary_{year}` | % | Lower-secondary studies or less, its census tract | Population and income |
| `we__heatwave_days_{year}` ... `we__ghi_{year}` | | The 13 Heat stress and Climate indicators of §2.4–2.5 at the building (the same definitions; cell name → building column: `t_mean` ← `we__air_temperature_mean`, `wind_mean` ← `we__wind_speed_mean`, `rh_mean` ← `we__relative_humidity_mean`, the others `we__` + the cell name) | Heat stress, Climate: the cells' list |
| `oc__{band}_{year}` | | The 12 pedestrian indicators of §2.8 over the street space within 20 m of the footprint nearer to it than to any other building | Pedestrian heat stress: the cells' list |
| `rs__lst_{year}` | °C | Roof LST (footprint mean) | Surface temperature |
| `rs__lst_model_season_{year}`, `rs__lst_model_heatwave_{year}` | °C | LST model at the overpass, season / heatwave days, footprint mean | Surface temperature (heatwave) |
| `rs__lst_afternoon_heatwave_{year}`, `rs__lst_evening_heatwave_{year}`, `rs__lst_night_heatwave_{year}` | °C | MODIS fusion LST of the heatwave days at each pass | Surface temperature (afternoon, night) |
| `rs__lst_night_excess` | K | Night surface temperature over that of the same place without buildings (the urban heat island's source) | Surface temperature |
| `rs__ndvi_{year}` | – | Roof NDVI | Vegetation |
| `rs__green_share_100m_{year}` | 0–1 | Share of pixels with NDVI ≥ 0.3 within 100 m | Vegetation |

### 3.2 `weather_stations`

The stations the climate was aligned to (`weather_station_correction`, within
the area + 10 km), each modelled as a building at its own position and height,
next to what it measured.

| Field | Unit | Description | Map |
|---|---|---|---|
| `station` | – | `{source}:{code}`, e.g. `xema:YP` (XEMA's two-character code, AEMET's *indicativo*) | |
| `source` | – | `xema` (Servei Meteorològic de Catalunya) or `aemet` | |
| `name` | – | Station name (the map labels) | |
| `altitude_m` | m | Station altitude | |
| The cells' climate names (`t_mean_{year}`, `heatwave_days_{year}`, `urban_heat_island_night_{year}`...) | | Every climate output of §2.4–2.5, the **model** where the station stands | Heat stress, Climate: the cells' list |
| `model_{k}_{year}` | | The model's value of indicator `k` (below) at the station | |
| `obs_{k}_{year}` | | What the station measured (years with ≥ 350 days of data) | Model vs observed |
| `err_{k}_{year}` | | `model − observed` | Model vs observed |
| `obs_n_days_{year}` | days | Days with data that year | |
| `station_offset_max_{year}`, `station_offset_min_{year}` | K | What the station still differs by, on the daily maximum / minimum, after the daily correction kriged from all the stations: added to the buildings within ~1.5 km of it | Station correction |

The indicators `k` a station reports (its daily maximum and minimum, and the
daily means it measures):

| `k` | Unit | Description |
|---|---|---|
| `tx_mean` | °C | Mean daily maximum air temperature |
| `tn_mean` | °C | Mean daily minimum |
| `txx`, `tnn` | °C | The year's highest maximum, lowest minimum |
| `tropical_nights_air` | days | Days with a minimum ≥ 20 °C (the meteorological definition, on the air) |
| `frost_days` | days | Days with a minimum < 0 °C |
| `hot_days` | days | Days with a maximum ≥ 30 °C |
| `wind_mean` | m/s | Mean wind speed |
| `rh_mean` | % | Mean relative humidity |
| `precipitation` | mm | Total precipitation |
| `ghi` | kWh/m² | Global irradiation (stations with a pyranometer) |

---

## 4. Rasters

### 4.1 `{name}_satellite.tif`

The 10 m raster the cells' satellite statistics come from, one band per
§2.7 band, gap-filled (the Landsat / Sentinel-2 and LST-model bands) and
clipped to the municipalities' outline; drawn in the project's *Satellite*
group with the cells' classes.

### 4.2 `outdoor_comfort/{code}/` (pedestrian heat stress, by municipality)

| File | Description |
|---|---|
| `pedestrian_heat_stress_{year}.tif` | The 12 bands of §2.8 per pedestrian point (2 m), a COG; group *Pedestrian heat stress, 2 m*, the cells' classes |
| `pedestrian_heat_stress_{year}_10m.tif` | Their 10 m means (bands `oc_{band}`), what §2.8 is computed from |
| `sky_view_factor_1.5m_{year}.tif` | Sky view factor (0–1) at 1.5 m over the DEM at every 0.5 m pixel outside buildings, structures and water (NaN there): band 1 through the crowns (their leaves' transmittance), band 2 with no trees; 449 sky directions. The pedestrian's view, not greenshadow's surface SVF (a roof's, a crown's top), which is not kept; group *Sky view factor at 1.5 m*, the 2 m map's classes |
| `sky_view_settings_{year}.json` | Its height, directions, tiles, leaf type and trees' growth |
| `dem.tif` | Ground elevation (m), greenshadow's LiDAR DEM; in the project on a continuous elevation ramp (2nd–98th percentiles, metres) and as a multidirectional relief laid over it |
| `dsm.tif` | Surface elevation (m): ground, buildings and trees; drawn as the DEM |
| `dsm_no_vegetation.tif` | Surface without the trees; drawn as the DEM |
| `dsm_class.tif` | LiDAR class of the surface (ASPRS / ICGC: 2 ground, 3–5 vegetation, 6 building, 9 water, 17 bridge...), drawn by name and colour (the classes present) |
| `greenshadow_terrain.json` | greenshadow's run: its folder, resolution and LiDAR flight date |
| `lidar_check.gpkg` | Every LiDAR tile: `high_share` and `built_share` (its terrain over 2.5 m; of it not vegetation), `footprint_m2` and `footprint_built` (its Catastro footprints' area; the share standing over 2.5 m with no vegetation), `edges_judged` / `edges_broken` (edges with built-up neighbours; those losing the buildings), `defective` and `reason`. A defective tile (its buildings labelled otherwise) is left out of the rasters above (NaN) and outlined in red, with its name, in the *LiDAR terrain* group |
| `settings_{year}.json` | Pedestrian height, point and sun steps, tiles, leaf type, trees' growth, the LiDAR tiles left out (`lidar_defects`) |
| `weather_{year}.parquet` | The hourly corrected weather at each 1 km tile's centre |

The terrain files are links to greenshadow's own (`{greenshadow_wd}/results/Spain/{name}`), with
overviews in `.ovr` files beside them.
