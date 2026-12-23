# Output Data Schema

This document provides a complete reference for the data structure and columns available in hypercadaster_ES output GeoDataFrames.

## 📊 Overview

The fields of the **aggregation** output (cells, buildings layer, stations) are in
[Aggregation indicators](aggregation-indicators.md).

The resulting GeoDataFrame provides comprehensive building-level information organized in logical column groups. The exact columns available depend on the configuration parameters used during processing.

Prefixes tell you where a column comes from:

- **no prefix** — cadastral/address/administrative attributes and join results.
- **`br__`** — building-reference inference outputs (one row per building;
  requires `building_parts_inference=True`).
- **`sbr__`** — single-building-reference inference outputs (one row per
  physically distinct building within a shared parcel; stored in the
  `sbr_results` table, see [Space-level results](#-space-level-results-sbr_results)).
- **`poi_…`** — OpenStreetMap POI indicators (requires `pois_layer=True`).

> **Heavy columns are not in the returned frame.** Eight per-building BLOB
> columns (shadows, terrain grids, wall segments) are deliberately **excluded**
> from `merge()`'s output and from the `buildings` table to keep memory bounded
> — they are only retrievable one building at a time via
> `get_heavy_columns_for_building()`. See
> [Heavy BLOB columns](#-heavy-blob-columns-on-demand-only).

## 🏗️ Core Building Identification & Geometry

### Primary Identifiers
| Column | Type | Description |
|--------|------|-------------|
| `building_reference` | String | Unique cadastral building identifier |
| `gml_id` | String | GML feature identifier |

### Geometric Information
| Column | Type | Description |
|--------|------|-------------|
| `building_geometry` | Polygon | Building footprint polygon |
| `building_area` | Float | Total gross floor area (m²) |
| `building_centroid` | Point | Building geometric center point |
| `postal_addresses_location` | List[Point] | Coordinates of each of the parcel's addresses (from CartoCiudad) |

## 🏠 Building Characteristics & Attributes

### Physical Characteristics
| Column | Type | Description |
|--------|------|-------------|
| `building_use` | String | Primary building usage classification |
| `building_status` | String | INSPIRE `conditionOfConstruction`: `functional`, `declined` (deficient, not usable under normal conditions), `ruin`, or `-` (no data; these carry no construction dates either) |
| `year_of_construction` | Integer | Construction year |
| `year_of_effective_construction` | Integer | Last year the building was made fit for use: the INSPIRE `dateOfConstruction/end`, i.e. CAT's *antigüedad efectiva* (latest reform or rehabilitation). Equal to `year_of_construction` when never reformed; for buildings that are not usable today (`building_status` `declined`/`ruin`) it is their last year of usefulness. A malformed construction year falls back to it |
| `n_building_units` | Integer | Number of individual units/dwellings |
| `n_dwellings` | Integer | Number of residential units |
| `n_floors_above_ground` | Integer | Floors above ground level |
| `n_floors_below_ground` | Integer | Basement/parking levels (building_inference=True only) |

## 📍 Complete Address Information

Addresses come from **CartoCiudad** (CNIG) and are always compacted to **one row
per parcel** (`building_reference`): the per-address columns are **lists**, all
aligned to the same order (the *i*-th entry of each list describes the parcel's
*i*-th address). The raw `street_type` / `street_name` / `street_number_*` columns
are collapsed into the combined `postal_addresses_*` label lists below.

Buildings with no CartoCiudad address are kept, with a cadastral address when
there is one (see `address_source` below and the fallback in
[Data Sources & Coverage](data-sources-coverage.md)), or with null address
columns and the parcel centroid as location.

**Street-type normalisation.** CartoCiudad's `tipo_vial` is inconsistent (regional
languages, bilingual `SPANISH / REGIONAL` forms, `X, Y` descriptors, abbreviations,
typos). It is normalised to the canonical Catastro full name via
`downloaders.normalize_cartociudad_street_type` — e.g. `AVINGUDA`/`KALEA`→`AVENIDA`/`CALLE`,
`PLAÇA`→`PLAZA`, `PARTICULAR`→`PARTIDA`. Genuine Spanish names with no Catastro
equivalent (`BULEVAR`, `AUTOPISTA`, `DISEMINADO`, `PARAJE`, …) are kept; unrecognised
short codes become `None`. The full mapping (with per-province provenance) is in
`{wd}/cartociudad/street_type_mapping_review.csv`.

### Structured Addressing
| Column | Type | Description |
|--------|------|-------------|
| `postal_addresses_with_extensions` | List[String] | Full address per entry, using the source number label with extension (e.g. "CALLE GRAN, 4", "CARRER MAJOR, 20(B)") |
| `postal_addresses_clean` | List[String] | Full address per entry, using the normalised number |
| `postal_code` | List[String] | Postal code of each address (from CartoCiudad `cod_postal`; boundary-polygon fallback) |
| `population_entity` | List[String] | Population entity / hamlet / estate name (`poblacion`) per address |
| `postal_addresses_location` | List[Point] | Address point coordinates (see Geometric Information) |
| `postal_address_specification` | String | Address type ("Portal" for CartoCiudad; the INSPIRE specification for "Catastro INSPIRE"; "Parcel" for "Catastro CAT") |
| `address_source` | String | Origin of the address: CartoCiudad's `fuente_datos`, or `"Catastro INSPIRE"` / `"Catastro CAT"` for the cadastral fallback |
| `address_last_modification` | Datetime | Source last-modification timestamp (`fecha_modificacion`) |

## 🗺️ Administrative Geography & Context

### Municipal Administration
| Column | Type | Description |
|--------|------|-------------|
| `cadaster_code` | String | Municipal cadastral code |
| `ine_code` | String | INE municipality code |
| `municipality_name` | String | Official municipality name |
| `province_name` | String | Province name |
| `autonomous_community_name` | String | Autonomous community name |

### Postal and Census Geography
| Column | Type | Description |
|--------|------|-------------|
| `postal_code` | String | Spanish postal code |
| `section_code` | String | Census tract identifier |
| `district_code` | String | Census district identifier |

### Barcelona-Specific (when applicable)
| Column | Type | Description |
|--------|------|-------------|
| `neighborhood_code` | String | Barcelona neighborhood identifier |
| `neighborhood_name` | String | Barcelona neighborhood name |
| `district_name` | String | Barcelona district name |

## 🏘️ Cadastral Zoning & Parcels

### Zoning Information
| Column | Type | Description |
|--------|------|-------------|
| `zone_reference` | String | Cadastral zone reference |
| `zone_type` | String | Zone classification (urban/disseminated) |

### Parcel Information (building_inference=True only)
| Column | Type | Description |
|--------|------|-------------|
| `parcel_geometry` | Polygon | Cadastral parcel boundary polygon |
| `parcel_centroid` | Point | Parcel geometric center |

## 🌍 Environmental & Topographic Data

### Elevation Information (when elevation_layer=True)
| Column | Type | Description |
|--------|------|-------------|
| `elevation` | Float | Ground elevation above sea level (meters) |

## 🏢 Building Usage Classification by Area (CAT files available)

### Detailed Usage Breakdown by Area (m²)
| Column | Type | Description |
|--------|------|-------------|
| `building_area_residential` | Float | Residential space area |
| `building_area_commercial` | Float | Commercial space area |
| `building_area_offices` | Float | Office space area |
| `building_area_warehouse_parking` | Float | Storage/parking area |
| `building_area_industrial` | Float | Industrial space area |
| `building_area_agricultural` | Float | Agricultural building area (rural sheds/barns; from the synthesized space for buildings absent from the CAT file) |
| `building_area_religious` | Float | Religious buildings area |
| `building_area_cultural` | Float | Cultural facilities area |
| `building_area_healthcare_and_charity` | Float | Healthcare facilities area |
| `building_area_sports_facilities` | Float | Sports facilities area |
| `building_area_entertainment_venues` | Float | Entertainment venues area |
| `building_area_leisure_and_hospitality` | Float | Hotels, restaurants area |
| `building_area_singular_building` | Float | Special/unique buildings area |
| `building_area_urbanization_and_landscaping_works_undeveloped_land` | Float | Landscaping area |
| `building_area_unknown` | Float | Area of spaces whose use type could not be resolved |

## 🔍 Advanced Building Space Analysis (building_inference=True and CAT files)

### Space Type Breakdown from Cadastral Records
| Column | Type | Description |
|--------|------|-------------|
| `br__building_spaces` | Dict | {space_type: count} |
| `br__area_without_communals` | Dict | {space_type: private_area_m2} |
| `br__area_with_communals` | Dict | {space_type: total_area_m2} |
| `br__area_with_communals_by_floor` | Dict | {space_type: {floor: area}} |
| `br__area_without_communals_by_floor` | Dict | {space_type: {floor: area}} |

### Space Metadata by Type
| Column | Type | Description |
|--------|------|-------------|
| `br__building_spaces_reference` | Dict | {space_type: [reference_codes]} |
| `br__building_spaces_floor_number` | Dict | {space_type: [floor_numbers]} |
| `br__building_spaces_category` | Dict | {space_type: [categories]} |
| `br__building_spaces_detailed_use_type` | Dict | {space_type: [detailed_uses]} |
| `br__building_spaces_economic_value` | Dict | {space_type: [values]} |
| `br__building_spaces_effective_year` | Dict | {space_type: [construction_years]} |
| `br__building_spaces_postal_address` | Dict | {space_type: [addresses]} — each space matched to the closest `postal_addresses_with_extensions` entry (CartoCiudad); None where the parcel has no address |
| `br__building_spaces_postal_address_from_CAT_file` | Dict | {space_type: [addresses]} — the original CAT-file per-space postal address (before the CartoCiudad match) |
| `br__building_spaces_postal_address_location` | Dict | {space_type: [Points]} — the matched address's point (`postal_addresses_location`) |
| `br__building_spaces_inner_address` | Dict | {space_type: [internal_refs]} |

> At the building-space resolution (`utils.flat_gdf_to_building_spaces_resolution`),
> these `br__building_spaces_*` dicts explode to one value per space, including
> `building_space_postal_address` (the matched CartoCiudad address),
> `building_space_postal_address_from_CAT_file` (the original CAT value) and
> `building_space_postal_address_location` (the matched point).

## 🏗️ Building Geometry & Structure Analysis (building_inference=True)

### Floor and Area Calculations
| Column | Type | Description |
|--------|------|-------------|
| `br__floors_above_ground` | Integer | Number of floors above ground |
| `br__floors_below_ground` | Integer | Number of basement floors |
| `br__building_footprint_area` | Float | Ground floor area (m²) |
| `br__above_ground_built_area` | Float | Total built area above ground |
| `br__below_ground_built_area` | Float | Total built area below ground |
| `br__above_ground_roof_area` | Float | Roof area above ground |

### Floor-by-Floor Breakdowns
| Column | Type | Description |
|--------|------|-------------|
| `br__above_ground_built_area_by_floor` | List | Built area per floor |
| `br__above_ground_roof_area_by_floor` | List | Roof area per floor |
| `br__below_ground_built_area_by_floor` | List | Basement area per floor |
| `br__building_perimeter_by_floor` | List | Perimeter per floor (above ground) |
| `br__building_perimeter_below_ground_by_floor` | List | Perimeter per basement floor |
| `br__building_footprint_by_floor` | Dict | Footprint geometry per floor |
| `br__building_footprint_geometry` | Geometry | Building outline |

### Structural Floors
| Column | Type | Description |
|--------|------|-------------|
| `br__structural_floors` | Float | Total number of structural floor slabs |
| `br__structural_floors_by_floor` | List | Structural slabs per above-ground floor |
| `br__structural_floors_below_ground_by_floor` | List | Structural slabs per basement floor |

## 🧭 Building Orientation & Environmental Analysis (building_inference=True)

### Orientation Analysis
| Column | Type | Description |
|--------|------|-------------|
| `br__parcel_orientations` | Dict | {orientation_degrees: facade_length} |
| `br__parcel_main_orientation` | Float | Primary facade orientation (degrees) |
| `br__street_width_by_orientation` | Dict | {orientation: street_width_m} |
| `br__street_width_main_orientation` | Float | Street width at main facade |

### Building Context Analysis
| Column | Type | Description |
|--------|------|-------------|
| `br__detached` | Boolean | Is building detached |
| `br__next_building_by_orientation` | Dict | {orientation: distance_to_next_m} |
| `br__next_building_main_orientation` | Float | Distance to next building at main orientation |

### Building Contour (light column)
| Column | Type | Description |
|--------|------|-------------|
| `br__building_contour_at_distance` | Dict | `{orientation_deg: distance_from_centroid_to_edge_m}` |

> The full per-floor shadow casting and terrain results
> (`br__shadows`, `br__shadows_at_distance`, `br__terrain_grid`) are **heavy
> BLOB columns** excluded from the frame — see
> [Heavy BLOB columns](#-heavy-blob-columns-on-demand-only).

## 🌡️ Thermal Analysis Properties (building_inference=True)

### Exterior Walls by Orientation
Exterior walls are split into **main-façade** walls (facing air/street) and
**party** walls (shared with an adjacent building on the same orientation).

| Column | Type | Description |
|--------|------|-------------|
| `br__main_facade_wall` | Dict | `{orientation_deg: facade_wall_area_m2}` |
| `br__main_facade_wall_by_floor` | Dict | `{orientation_deg: [area_per_floor]}` |
| `br__main_facade_wall_significant_orientations` | List | Dominant façade orientations |
| `br__main_facade_wall_significant_orientations_by_floor` | List | Per-floor dominant orientations |
| `br__party_wall` | Dict | `{orientation_deg: party_wall_area_m2}` (shared with neighbour) |
| `br__party_wall_by_floor` | Dict | `{orientation_deg: [area_per_floor]}` |
| `br__party_wall_significant_orientations` | List | Dominant party-wall orientations |
| `br__party_wall_significant_orientations_by_floor` | List | Per-floor dominant orientations |

### Internal & Ground-Contact Walls
| Column | Type | Description |
|--------|------|-------------|
| `br__adiabatic_wall` | Float | Total adiabatic (fully shared) wall area (m²) |
| `br__adiabatic_wall_by_floor` | List | Adiabatic wall area per floor |
| `br__terrain_contact_wall` | Float | Total wall area in contact with terrain (m²) |
| `br__terrain_contact_wall_by_floor` | List | Terrain-contact wall area per above-ground floor (always 0: only below-ground floors are terrain contact) |
| `br__terrain_contact_wall_below_ground_by_floor` | List | Terrain-contact wall area per basement floor |
| `br__walls_between_slabs` | Float | Total wall area between floor slabs |

### Courtyard/Patio Analysis
| Column | Type | Description |
|--------|------|-------------|
| `br__patios_area_by_floor` | List | Patio area per floor |
| `br__patios_number_by_floor` | List | Number of patios per floor |
| `br__patios_wall_by_floor` | List | Patio wall area per floor |
| `br__patios_wall_total` | Float | Total patio wall area |

## 💰 Economic & Statistical Aggregations (CAT files + building_inference=True)

### Economic Valuations
| Column | Type | Description |
|--------|------|-------------|
| `br__economic_value` | Dict | {space_type: cadastral_value} |
| `br__economic_value_by_floor` | Dict | {space_type: {floor: value}} |
| `br__communal_area` | Dict | {space_type: shared_area_m2} |
| `br__communal_area_by_floor` | Dict | {space_type: {floor: shared_area}} |

### Statistical Averages per Space Type
| Column | Type | Description |
|--------|------|-------------|
| `br__mean_building_space_area_with_communals` | Dict | {space_type: avg_area} |
| `br__mean_building_space_area_without_communals` | Dict | {space_type: avg_private_area} |
| `br__mean_building_space_economic_value` | Dict | {space_type: avg_value} |
| `br__mean_building_space_effective_year` | Dict | {space_type: avg_year} |
| `br__mean_building_space_category` | Dict | {space_type: avg_category} |
| `br__mean_building_space_communal_area` | Dict | {space_type: avg_shared_area} |

### Floor-Specific Averages
| Column | Type | Description |
|--------|------|-------------|
| `br__mean_building_space_area_with_communals_by_floor` | Dict | Per-floor averages |
| `br__mean_building_space_area_without_communals_by_floor` | Dict | Per-floor private averages |
| `br__mean_building_space_economic_value_by_floor` | Dict | Per-floor value averages |
| `br__mean_building_space_effective_year_by_floor` | Dict | Per-floor construction years |
| `br__mean_building_space_category_by_floor` | Dict | Per-floor category averages |
| `br__mean_building_space_communal_area_by_floor` | Dict | Per-floor shared area averages |

## 🧱 Heavy BLOB columns (on-demand only)

To keep memory bounded on large municipalities (each of these is on the order of
gigabytes for Barcelona), `merge()` **never materialises** the following eight
columns into the returned frame or the `buildings` table. They live in the
`br_results` / `sbr_results` tables and must be fetched one building at a time:

```python
heavy = hc.utils.get_heavy_columns_for_building(
    wd, cadaster_code, building_reference, table="br_results"  # or "sbr_results"
)
```

`table="br_results"` returns the four `br__` columns; `table="sbr_results"`
returns the four `sbr__` equivalents. Missing rows yield `None` per column.

| Column (`br__` / `sbr__`) | Type | Structure |
|---------------------------|------|-----------|
| `…__shadows` | Dict | `{floor_int: (Multi)Polygon}` — per-floor visible-sky / cast-shadow footprint |
| `…__shadows_at_distance` | Dict | `{orientation_deg_str: [distance_m per floor]}` — distance to the first taller obstruction |
| `…__terrain_grid` | Dict | Local DEM raster patch: `{x_min, y_min, cell_size, nx, ny, elev}`, where `elev` is an `ny × nx` grid of elevations (m) |
| `…__wall_segments` | List | Records `{geometry: LineString, type: "main_facade"｜"party"｜…, floor: int, orientation: …}` |

Plot helpers auto-hydrate these: passing `wd=` to
`hc.utils.plot_building_shadows_analysis(gdf, ref, wd=wd)` fetches the missing
shadow/terrain columns for the requested building automatically.

## 🏢 Space-level results (`sbr_results`)

When a cadastral parcel holds several physically distinct buildings, inference
also produces a **single-building-reference** row per building in the
`sbr_results` table (read with `hc.utils.read_sbr_inferred_indicators(code, wd)`).
It mirrors the `br__*` geometry/wall/shadow schema with an `sbr__` prefix, plus:

| Column | Type | Description |
|--------|------|-------------|
| `single_building_reference` | String | Identifier of the individual building within the parcel |
| `sbr__n_buildings` | Integer | Number of buildings sharing the parent building reference |
| `sbr__detached` | Boolean | Whether this building is detached |

All the per-building geometry, floor, wall (`sbr__main_facade_wall`,
`sbr__party_wall`, `sbr__terrain_contact_wall`, …), patio, structural-floor and
shadow/terrain columns exist with the `sbr__` prefix (the four
`sbr__shadows`/`sbr__shadows_at_distance`/`sbr__terrain_grid`/`sbr__wall_segments`
are heavy — fetch with `table="sbr_results"`).

## 🧮 Socioeconomic Indicators (social_ES_layer=True)

INE socioeconomic/demographic indicators from the `social_ES` package, joined
(before the POI join) at each dataset's finest geographic level using the census
codes added by `census_layer`. Column names follow `so__{indicator}_{year}`
(`so__` namespace prefix, snake_case indicator, year as a **suffix**); the most
recent `social_ES_years` (default 5) are kept per dataset.

Every indicator comes from exactly **one** dataset — the one publishing it at the
finest geography over the longest run of years — so no figure appears twice under
two names.

### Section/district/municipality/province indicators

| Column pattern | Level | Description |
|----------------|-------|-------------|
| `so__net_income_per_household_{year}`, `so__net_income_per_person_{year}`, `so__net_income_per_consumption_unit_{year}`, `so__gross_income_per_household_{year}`, `so__gross_income_per_person_{year}`, `so__median_income_per_consumption_unit_{year}` | Section | Income Atlas — mean/median income (€, nominal) |
| `so__net_income_per_household_2010eur_{year}` | Section | Income Atlas — household net income deflated to **2010 €** (comparable across years) |
| `so__pct_income_source_salary_{year}`, `so__pct_income_source_pension_{year}`, `so__pct_income_source_unemployment_{year}`, `so__pct_income_source_other_benefits_{year}`, `so__pct_income_source_capital_investments_secondary_{year}` | Section | Income Atlas — **% share** of household income by source (not €) |
| `so__gini_index_{year}`, `so__income_p80_p20_{year}`, `so__average_age_{year}`, `so__average_household_size_{year}`, `so__pct_single_person_households_{year}` | Section | Income Atlas — inequality & household structure |
| `so__household_income_group_{year}` | Section | Income Atlas — Time Use Survey household income band (1 = ≤1,200 €/month, 2 = 1,201–2,000 €, 3 = 2,001–3,000 €, 4 = >3,000 €, on income deflated to 2010 €). Join key into the survey's weekly occupancy agenda — see [Time Use occupancy](#-time-use-occupancy-agenda) |
| `so__population_{year}` | Section | Population Census — resident head count |
| `so__pct_foreign_nationality_{year}`, `so__pct_foreign_born_{year}`, `so__pct_born_same_municipality_{year}`, `so__pct_woman_{year}`, `so__pct_under_15_{year}`, `so__pct_working_age_{year}`, `so__pct_65_plus_{year}` | Section | Population Census — population shares (%) |
| `so__pct_edu_lte_primary_or_below_{year}`, `so__pct_edu_lte_lower_secondary_{year}`, `so__pct_edu_lte_upper_secondary_{year}`, `so__pct_edu_lte_tertiary_{year}` | Section | Education & Employment Census — **cumulative** attainment: % of the population aged 16+ that reached **at most** that level. Monotonically increasing; `lte_tertiary` = 100 |
| `so__pct_employed_{year}`, `so__pct_unemployed_{year}`, `so__pct_student_{year}`, `so__pct_pensioner_{year}`, `so__pct_other_inactive_{year}` | Section | Education & Employment Census — labour force status (%) |
| `so__dwellings_2021`, `so__dwellings_main_2021`, `so__households_2021` | Section | 2021 Dwellings Census — dwelling stock and households (counts) |
| `so__pct_dwellings_main_2021` | Section | 2021 Dwellings Census — main dwellings as % of all dwellings |
| `so__pct_main_dwellings_owned_2021`, `so__pct_main_dwellings_rented_2021`, `so__pct_main_dwellings_other_tenure_2021` | Section | 2021 Dwellings Census — tenure of the main dwellings (%, sums to 100) |
| `so__municipality_dwellings_{2001,2011,2021}` | Municipality | Empty & Secondary Dwellings — municipal dwelling stock at each census |
| `so__pct_dwellings_use_main_{year}`, `so__pct_dwellings_use_secondary_{year}`, `so__pct_dwellings_use_empty_{year}` | Municipality | Empty & Secondary Dwellings — main/secondary/**empty** split harmonised across the 2001, 2011 and 2021 censuses (%, sums to 100) |
| `so__dwelling_use_predicted_{year}` | Municipality | 1.0 where that split was **modelled** by `social_ES` (INE withholds it for small municipalities), 0.0 where published |
| `so__rental_price_index_{year}` | District, else Municipality | Household rental price index — by district where INE publishes it, municipal series elsewhere |
| `so__housing_price_index_total_{year}`, `so__housing_price_index_new_{year}`, `so__housing_price_index_second_hand_{year}` | Province | Housing price index (annual mean) |
| `so__electricity_consumption_p10_{year}`…`p90_{year}` | District | Electricity-consumption percentiles (kWh) |

Coverage reflects INE publication scope (e.g. rental index and electricity exist
only for some municipalities/districts); unmatched buildings get `NaN`.

> **Empty and secondary dwellings.** 2021 replaced the census agent's judgement
> at the door with a classification derived from each dwelling's yearly
> electricity consumption, so a change between 2011 and 2021 mixes a real change
> in use with the change of instrument — most visibly in tourist municipalities.
> Where INE withholds the split (the 2011 secondary/empty split below 2,000
> inhabitants, the 2021 classification below 1,000), `social_ES` models it from
> what is published everywhere and calibrates each province to the figure INE
> gives for it; those rows are flagged in `so__dwelling_use_predicted_{year}` and
> should be left out of anything turning on a single small municipality.

### Essential Characteristics of Households and People downscaling — `ec__*` (use_CAT_files=True only)

When `use_CAT_files=True` and the `essential_characteristics` dataset is selected
(default when `social_ES_datasets=None`), the INE *Essential Characteristics of
Population and Households* survey is downscaled to each building as `ec__*`
proportion columns (percentages; each variable group sums to 100).

Column names are exactly the ones `social_ES` (≥ 1.0.3) returns — short English
snake_case, with the class a column measures joined to its variable by a `~` —
with only the namespace prefix added:

`ec__{variable}~{class}`, e.g. `ec__main_dwellings_heating_type~individual`,
`ec__main_dwellings_conservation_status~good`, `ec__households_vehicles_number~3plus`.

Reading a column name therefore tells you unambiguously which variable it belongs
to (everything left of the `~`) and which class of it the proportion measures.

> ⚠️ **Breaking change (1.2.4).** These used to be flattened to
> `ec__{variable}_{class}` (a plain underscore). Frames merged by an earlier
> release keep the old spelling; re-run `hc.merge` to get the new one. The energy
> model reads both.

**Only a curated selection is emitted by default** — 27 of the ~70 variables
`social_ES` publishes, chosen because they say something the `so__` census layer
and the cadaster do not already say. In particular the survey is the *only*
source for the dwelling's energy systems:

| Group | Variables |
|-------|-----------|
| Dwelling energy systems | `main_dwellings_heating_type`, `main_dwellings_heating_fuel`, `main_dwellings_has_cooling`, `main_dwellings_insulation_issues`, `main_dwellings_renewable_device`, `main_dwellings_installations`, `main_dwellings_lighting_type`, `main_dwellings_domestic_appliances_type`, `main_dwellings_water_supply` |
| Condition & accessibility | `main_dwellings_conservation_status`, `main_dwellings_accessibility_status`, `main_dwellings_adapted_to_elderly` |
| Dwelling interior | `main_dwellings_n_bathrooms`, `main_dwellings_kitchen_sized_4m2plus`, `main_dwellings_n_rooms`, `main_dwellings_internet_connection` |
| Presence & absence | `households_second_home_ownership`, `households_secondary_second_home_occupancy`, `people16plus_work_or_study_place`, `people16plus_transport_daily_time` |
| Mobility & vehicles | `households_vehicles_number`, `households_vehicles_eco`, `people16plus_transport_mode` |
| Housing cost burden | `households_rented_monthly_rent`, `households_owned_monthly_mortgage` |
| Household composition | `households_n_children` |
| Neighbourhood quality | `main_dwellings_surroundings_issues` |

Dropped on purpose because a better source already covers them: tenure, building
type and floor area (`so__pct_main_dwellings_*` / the cadaster), the
single-person-household block (`so__pct_single_person_households` plus the `so__`
income / education / labour columns), the parents' origin and nationality blocks
(`so__pct_foreign_*` / `so__pct_born_*`), and the individual digital-access
questions (`main_dwellings_internet_connection` covers it at dwelling level).

Pass `social_ES.EC_SELECTED_VARIABLES` your own sequence — or `None` for all ~70
variables (~256 columns) — through `hc.merge(social_ES_ec_variables=…)` /
`social.join_social_ES(ec_variables=…)`.

The survey is published only for larger municipalities (~147 nationwide), so these
columns populate only there.

### 🕒 Time Use occupancy agenda

Not a column: `hypercadaster_ES.social.time_use_household_occupancy(wd,
census_tract_code)` returns a census tract's **weekly household occupancy agenda**
from the INE Time Use Survey (EET 2009-2010) via
`social_ES.INE.TimeUseSurvey` → `WeeklyScheduleHouseholdOccupancy`. The tract is
matched to a survey cell by its autonomous community and by its
`so__household_income_group_{year}` band, and the cell's dominant occupancy state
at each of the 168 hours of the week is returned (hour 0 = Monday 00:00):

| State | Meaning |
|-------|---------|
| `Sleeping` | at home, asleep |
| `WithActivity` | at home, awake and doing something |
| `NonOccupied` | out (paid work, study, social life, sport, travel …) |

```python
agenda = hc.social.time_use_household_occupancy(wd, "0801901001")
agenda["states"][:24]                      # Monday, hour by hour
agenda["shares"]["NonOccupied"][8]         # % of households out at Monday 08:00
agenda["household_income_group_label"]     # e.g. "2,001 to 3,000 €"
```

The energy model reads it to give its `aware` and `unaware` residential dwellings
a measured occupancy agenda — see `residential_behavior.time_use_occupancy` in
`energy_config.yaml`. Returns `None` for tracts the income atlas does not cover,
in which case the stylised residential profile is used instead.

## 🧮 Census-Tract Aggregations — `ctagg__*` (census_tract_aggregations=True, default)

The frame aggregated **by census tract** and written back onto every building, so
each row carries its tract's context. These are the tract-level quantities the
energy simulations need but cannot derive from one building — which is why they
are computed here, while the whole frame is in hand, rather than at simulation
time from whatever subset the caller still holds.

| Column | Description |
|--------|-------------|
| `ctagg__buildings` | Buildings of the tract present in this frame |
| `ctagg__residential_buildings` | How many of them carry residential space |
| `ctagg__residential_area_m2` | Σ non-communal residential floor area of the tract |
| `ctagg__dwellings` | Σ residential building spaces (dwellings) of the tract |
| `ctagg__population` | Tract head count, from `so__population_{year}` |
| `ctagg__people_per_m2` | `population / residential_area_m2` — the occupancy density driving the **DHW demand** in `energy.run_behavior_scenarios` |
| `ctagg__people_per_dwelling` | `population / dwellings` — mean household size as the cadaster counts dwellings (cf. `so__average_household_size_{year}`, counted the census's own way) |
| `ctagg__dwelling_coverage` | Share of the tract's 2021-census main dwellings (`so__dwellings_main_2021`) this frame's spaces account for |
| `ctagg__complete_tract` | Whether coverage clears 50 % (`mergers.CTAGG_MIN_COVERAGE`) |

**What reads it.** `ctagg__people_per_m2` is the single occupancy figure behind
every people-driven quantity of the energy model:

- **`People` internal gains** — metabolic heat, and the cooling load and comfort
  that follow from it (`loads.residential_occupancy_from_census`, on by default);
- **DHW demand** (`dhw_demand_kwh_m2`) — litres per person per CTE DB-HE HE4;
- **household size** — the occupants each dwelling is modelled with.

Each dwelling gets `max(1, round(density × its area))` occupants, so a dwelling is
never modelled as empty, and the zone density is that head count over the
residential floor area — gains and DHW therefore describe exactly the same people.
The normative `cte` scenario keeps the `loads.residential.ppl_per_m2` default
instead: it is a standards-compliance case, not a description of who lives there.

**Why it matters.** `ctagg__people_per_m2` is what lets a one-building frame be
simulated on its own:

```python
one = gdf[gdf["building_reference"] == ref]      # carries its tract's density
hc.energy.run_behavior_scenarios(one, wd=wd, weather_year=2022)
```

Deriving that density from `one` instead would divide the whole tract's
population by a single building's floor area — a rate as many times too high as
the tract has buildings, and one that looks perfectly plausible in the output.

**Partial frames publish no density.** When `ctagg__dwelling_coverage` falls below
50 %, the frame demonstrably holds only part of the tract, so
`ctagg__people_per_m2` and `ctagg__people_per_dwelling` are left **NaN** and
`ctagg__complete_tract` is False — the counts are still emitted. Without
`so__dwellings_main_2021` there is no yardstick to check against, so the frame is
assumed to hold the tract (what a whole-municipality merge does).

Requires `census_layer=True` (for `census_tract_code`) and `use_CAT_files=True`
(for `br__building_spaces_*`); `ctagg__population`, the densities and the coverage
check additionally need `social_ES_layer=True`. Anything missing degrades to a
no-op or to the columns that can be computed.

## 🌦️ Weather Indicators (weather_layer=True)

Annually-aggregated ERA5-Land climate indicators, joined after the satellite
layer and before the POI join: the indicators are computed at the ERA5-Land grid
points (0.1° apart) and each building gets them interpolated bilinearly between
the four points around its centroid, by its position between them
(`join_weather(interpolation="bilinear")`, the default; counts such as heatwave
days become fractional), after bringing each point to the building's ground
elevation, distance to the sea and urban heat island (below). Sea points without
data drop out and the others are re-weighted; a building with none around takes
the closest point with data. `interpolation="nearest"` snaps each building to
the nearest point instead. Column names follow
`we__{indicator}_{year}` (`we__` namespace prefix, snake_case indicator, year as
a **suffix**); one column per requested year (`weather_years`, default the 5 most
recent complete calendar years).

| Column pattern | Unit | Description |
|----------------|------|-------------|
| `we__hdd_{year}` | °C·day | Heating degree days (base `weather_hdd_base`, default 18 °C) |
| `we__cdd_{year}` | °C·day | Cooling degree days (base `weather_cdd_base`, default 21 °C) |
| `we__precipitation_{year}` | mm | Total annual precipitation |
| `we__ghi_{year}` | kWh/m² | Global horizontal irradiation (annual sum) |
| `we__air_temperature_mean_{year}` / `we__air_temperature_min_{year}` / `we__air_temperature_max_{year}` | °C | Mean / min / max 2 m air temperature |
| `we__relative_humidity_mean_{year}` | % | Mean relative humidity |
| `we__wind_speed_mean_{year}` | m/s | Mean 10 m wind speed |
| `we__heatwave_days_{year}` | days | Days closing a run of ≥ 3 days whose daylight heat-index maximum exceeds 33 °C |
| `we__tropical_nights_{year}` / `we__torrid_nights_{year}` / `we__infernal_nights_{year}` | days | Days whose night-time (21–08 h local) minimum heat index exceeds 20 / 25 / 30 °C |
| `we__hi_max_{band}_days_{year}` / `we__hi_mean_{band}_days_{year}` | days | Days whose daylight (09–20 h) max / mean heat index is in each NWS band: `safe` < 27, `caution` 27–33, `extreme_caution` 33–41, `hazardous` 41–52, `extreme_hazardous` 52–92, `beyond_human_limit` ≥ 92 °C |
| `we__urban_heat_island_night_{year}` | K | Mean night-time (sun below the horizon) warming of the air by the city that went into the indicators (with the urban correction; 0 in the open) |
| `rs__lst_night_excess` | K | Night LST (MODIS fusion, summer season) of the footprint minus that of the same place without buildings (with the urban correction) |

The heat-stress counts follow CR_BCN_meteo's `calculator_heat_kpis`: the hourly
heat index is the Lu & Romps (2022) extended heat index of air temperature and
relative humidity (`pythermalcomfort`), interpolated from a 1 °C × 1 % table
(`hc.weather.heat_index`); see `hc.weather.heat_stress_statistics`.

`weather_indicators` selects a subset of these stems (default: all 25). Buildings
with no resolvable cell (e.g. invalid geometry) get `NaN`. Source: Copernicus
Climate Data Store ERA5-Land (see [Data Sources](data-sources-coverage.md)).

### How the weather indicators are computed, and how to read them

In short below; the full explanation, with the estimated lapse rates, sea
effects and heat islands, is in
[How the weather indicators are computed](microclimate.md); what the heat
island is and how to read its map, next to the pedestrian heat stress, in
[Heat in the city](heat-stress.md).

1. **Data.** ERA5-Land (ECMWF reanalysis), hourly, on a 0.1° grid (~8 × 11 km
   at 41° N), from the ARCO analysis-ready store (CDS fallback): 2 m air and dew
   point temperature (→ relative humidity), 10 m wind, downward solar radiation
   (GHI), precipitation. One calendar year at a time (`weather_years`).
2. **Per grid point, per year** (`hc.weather.weather_statistics`), on local
   calendar days (`Europe/Madrid`):
   - degree days from the **daily mean** air temperature:
     `HDD = Σ max(0, 18 − T_day)`, `CDD = Σ max(0, T_day − 21)`;
   - the hourly **heat index** (Lu & Romps 2022, `pythermalcomfort`) of air
     temperature and humidity; it equals the air temperature in dry heat and
     runs slightly above it on humid nights (20 °C at 90 % → 21.0 °C);
   - per day: the **daylight** (09–20 h) maximum and mean heat index, and the
     **night** minimum over 00–08 h and 21–23 h of the same date;
   - `heatwave_days`: days whose daylight maximum **and those of the two days
     before** exceed 33 °C; `tropical / torrid / infernal_nights`: days whose
     night minimum exceeds 20 / 25 / 30 °C; `hi_*_{band}_days`: days per NWS
     band. These follow CR_BCN_meteo, **not** AEMET's definitions (AEMET's
     tropical night is a daily minimum *air* temperature ≥ 20 °C).
3. **Per building**: each of the four grid points around it is first brought
   to the building's ground elevation (`elevation`, from the DEM): its hourly
   air temperature shifted by the lapse rate times the height difference with
   the point's terrain (the mean DEM height of its 0.1° cell, as ERA5-Land's
   own orography). The lapse rate is estimated from the ERA5-Land grid around
   the area, hour by hour (temperature on terrain height, latitude and
   longitude), and summarised by month and local hour, so nights get their
   weaker lapse rate and afternoons their steeper one (around Cubells −3.4 and
   −4.4 K/km; −6.5 K/km where the grid is too flat). The dew point moves by
   −2 K/km and the humidity accordingly, and the
   indicators **recomputed** from that series (they are counts above
   thresholds, which do not move linearly). Then they are interpolated
   bilinearly by the building's position between the points, so counts become
   fractional. (`merge(weather_elevation_correction=False)` /
   `join_weather(dem_dir=None)`: no elevation correction.)
   - **Distance to the sea** (`merge(weather_sea_correction=True)`, the
     default; `join_weather(census_dir=...)`): the coastline is the outline of
     the census tracts along the water that holds an ERA5-Land sea cell, within
     20 km of it (so not
     the borders with France or Portugal). Every point and building gets a
     coast index `exp(-d / L)` (1 on the shore, 0 inland). In the same hourly
     regression as the lapse rate, the grid's temperature and dew point are
     regressed on it too (`hc.weather.estimate_gradients`; `L` of 5, 10 or
     20 km, whichever fits best: 20 km around Barcelona), giving by month and local hour the
     difference between the shore and inland: around Barcelona
     about −2.8 K on summer afternoons (sea breeze) and +2.1 K on winter nights.
     Each point is shifted by that times the building's coast index minus its
     own, so a building on the seafront is not given the climate of a point
     5 km inland.
   - **Urban heat island** (`merge(weather_urban_correction=True)` with
     `remote_sensing_lst_fusion=True`; `join_weather(lst_rasters=...)`):
     ERA5-Land has no towns, so its air is that of open land. The city's
     warming comes from the MODIS night LST (~04:50, summer, sharpened to
     10 m): `hc.microclimate.night_lst_excess` regresses it, over 100 m
     blocks, on the footprint share, NDVI, terrain height, coast index and a
     smooth trend, and each building's excess is its night LST minus that fit
     without buildings and with the NDVI of open land (`rs__lst_night_excess`).
     The air heat island is half of it (over 91 European cities the summer
     night air heat island averaged 0.47 °C against a surface one of 0.90 °C:
     IEEE J-STARS 2024), never negative, and varies with the weather: each
     day's factor of Theeuwes et al. (2017), `(S · DTR³ / U)^¼` (mean solar
     radiation, temperature range and wind of the day), relative to its summer
     mean, from noon to noon — calm clear nights carry up to 3 times the mean,
     windy or cloudy ones little. By day a tenth of it. Places too small for
     MODIS' 1 km to see (villages: no warming with the footprint share in the
     regression) get none.

   - **Weather stations** (`merge(weather_station_correction="auto")`, the
     default; `join_weather(stations=...)`): where there are stations (the
     Servei Meteorològic de Catalunya's XEMA in Catalonia, no key; AEMET with
     `AEMET_API_KEY`), each station is modelled as a building there would be
     and its daily max / min errors are kriged, day by day, into a correction
     of every grid point that stretches its day (ERA5-Land's days are too
     flat: afternoons ~1 K too cool, nights ~1.5 K too warm); what a station
     still differs by is added to the buildings within ~1.5 km of it
     (`hc.station_correction`).

   The offsets move each point's hourly series before the indicators
   are computed. To keep it cheap, every point's indicators are computed on a
   lattice of (height 50 m, coast index 0.1, heat island 0.25 K, station
   offsets 0.25 K) steps over the
   combinations its buildings need, all at once (`hc.weather.variant_statistics`),
   and interpolated multilinearly in between.
4. **Per grid / H3 cell** (aggregation): the mean of its buildings; cells
   without buildings are interpolated linearly between the built cells.

**Why the values can look high, or change a lot over a few kilometres:**

- *They are a 9 km reanalysis, not a station.* Each grid point is the average
  of ~90 km² of terrain, and ERA5-Land is known to run warm at night in inland
  basins with frequent inversions. Lleida's central point (2025): July mean
  night minimum 20.8 °C, 70 nights with air Tmin ≥ 20 °C, 76 by the heat-index
  definition — several times what a station in the plain usually records.
- *Counts above a threshold amplify small differences.* Around Cubells the two
  northern grid points (Segarra plateau) are ~1.5 °C cooler in summer than the
  two southern ones (mean daily max 31.1–31.2 vs 32.6–32.9 °C): 20 vs 27–32
  heatwave days and 33–35 vs 62–65 tropical nights. With the elevation
  correction the buildings follow their own height instead (Cubells, 276–512 m:
  18–34 heatwave days, correlation with elevation −0.96).
- *One year is one year.* `weather_years=1` is the latest complete year (2025,
  a very hot summer); several years give `we__*_{year}` per year to compare.
- *The urban heat island is a model.* It is calibrated on the satellite's
  night surface temperature, not on air temperature stations; its size (half
  the surface excess) is a European average (`join_weather(uhi_alpha=...)`).
  Near a station the station correction adjusts it; elsewhere it stays as
  modelled.
- Use them to compare places and years with each other, not as absolute local
  observations; the degree days and means are more robust than the counts.

## 🛰️ Satellite Surface Indicators (remote_sensing_layer=True)

The season's (default June–August) median **NDVI** from Sentinel-2 L2A (10 m) and
**land surface temperature** from the Landsat 8/9 Collection 2 Level-2 product
(°C), fetched through `greenshadow` onto one co-registered 10 m raster per
municipality (`{wd}/remote_sensing/{cadaster_code}_{year}_m06-08.tif`, bands
`ndvi`, `lst`). Clouds are masked per pixel before the median. Year as a
**suffix**; `{b}` is each radius of `remote_sensing_buffers` (default 100 m).

| Column pattern | Unit | Description |
|----------------|------|-------------|
| `rs__ndvi_{year}` | – | Mean NDVI of the pixels inside the footprint (the roof) |
| `rs__lst_{year}` | °C | Mean LST over the footprint (TIRS samples at 100 m: a block-scale value) |
| `rs__ndvi_{b}m_{year}` | – | Mean NDVI within `b` m of the building centroid |
| `rs__lst_{b}m_{year}` | °C | Mean LST within `b` m of the building centroid |
| `rs__green_share_{b}m_{year}` | 0–1 | Share of pixels with NDVI ≥ 0.3 within `b` m |

With `remote_sensing_lst_model=True` (`hc.lst_model`; greenshadow >= 1.3.0):

| Column pattern | Unit | Description |
|----------------|------|-------------|
| `rs__lst_model_season_{year}` | °C | Modelled LST at the Landsat overpass (~10:40 UTC, ~12:40 local summer time), mean over every day of the season, clear or not |
| `rs__lst_model_heatwave_{year}` | °C | Same, mean over the season's heatwave days (`weather.heat_stress_daily`); NaN when there are none |
| `rs__lst_model_hottest_{year}` | °C | Same, on the day with the warmest air at the overpass |
| `rs__lst_model_{season,heatwave,hottest}_{b}m_{year}` | °C | Within `b` m of the building |

Each pixel's `LST − T_air` is regressed on the ERA5-Land air temperature, GHI,
wind and humidity at the acquisition minute of every clear Landsat date of the
training years (`remote_sensing_lst_model_years`, default 5; all seasons, ~40
dates a year), slopes shrunk towards the area-wide fit, after dropping the dates
whose whole scene departs from the model (thin cloud, haze). The products raster
(`*_lstmodel.tif`) also holds `lst_model_rmse` and `lst_model_n_obs`; its tags hold
the leave-one-date-out validation. The model only knows the overpass time of day:
afternoons and nights come from the MODIS fusion below.

With `remote_sensing_lst_fusion=True` (`hc.lst_fusion`; implies the LST model; greenshadow >= 1.4.0):

| Column pattern | Unit | Description |
|----------------|------|-------------|
| `rs__lst_afternoon_{season,heatwave,hottest}_{year}` | °C | Modelled LST at the Aqua day pass (~13:30–14:00 local solar time, ~15:40 local summer time): mean over the season, over its heatwave days, on the day with the warmest air at that hour |
| `rs__lst_evening_{season,heatwave,hottest}_{year}` | °C | Same at the Terra night pass (~21:10 solar, ~23:10 local summer time) |
| `rs__lst_night_{season,heatwave,hottest}_{year}` | °C | Same at the Aqua night pass (~02:50 solar, ~04:50 local summer time, near the daily minimum; the night ending on that date) |
| `rs__lst_{afternoon,evening,night}_{season,heatwave,hottest}_{b}m_{year}` | °C | Within `b` m of the building |

Two steps. In time, at 1 km: per MODIS cell and pass, the LST model above is
fitted on the Terra/Aqua observations of the training years (~1 000 per pass
over 5 years) against the ERA5-Land weather at each observation's minute (the
orbits drift, so each observation keeps its own view time). In space, 1 km to
10 m: each product is regressed, across the 1 km cells inside the
municipality, on fine predictors averaged to 1 km — the overpass LST of the
LST model, NDVI and the cadastral built fraction (both averaged within 200 m)
— with the predictor subset chosen by leave-one-cell-out error, and the
regression's residual per cell is added back (bilinear), so the 1 km values are
kept. By day the pattern follows the overpass LST; at night the built fraction
(the urban heat island). The fusion raster (`*_lstfusion.tif`) is masked to the
municipality (its cadastral zoning: beyond it the built fraction misses the
neighbours' buildings) and is not gap-filled by the aggregation; its tags hold,
per time of day, the pass time, the 1 km leave-one-date-out validation, each
product's sharpening regression, and a day-time degrade test (the overpass LST
averaged to 1 km and sharpened back with NDVI and the built fraction). No 10 m
truth exists at night: the night maps rest on the 1 km regression holding at
finer scale.

A footprint smaller than a pixel takes the pixel under its centroid. The same
raster aggregates to square cells, H3 hexagons and street-network edges/nodes
with `hc.remote_sensing.aggregate_to_grid / aggregate_to_h3 /
aggregate_to_network` (columns `n_pixels`, `{ndvi,lst}_{mean,std,p10,p90}`,
`green_share`), which also cover parks and streets without buildings.

## 🌳 Pedestrian Heat Stress (outdoor_comfort_layer=True)

What a pedestrian at 1.5 m meets in the street in front of the building over
the summer (`outdoor_comfort_months`, default June–August) of
`outdoor_comfort_year`, from the ICGC LiDAR buildings and tree crowns and the
corrected weather (Catalonia only, by municipality: `hc.merge(cadaster_codes=...)`;
[how it is computed](heat-stress.md#2-pedestrian-heat-stress-hcoutdoor_comfort)).
Each value is the mean over the pedestrian points (every 2 m) within 20 m of
the footprint that are nearer to it than to any other building. Year as a
**suffix**.

| Column pattern | Unit | Description |
|----------------|------|-------------|
| `oc__utci_midday_{year}` | °C | Mean UTCI, 11–17 h local time |
| `oc__tmrt_midday_{year}` | °C | Mean radiant temperature, 11–17 h |
| `oc__utci_daily_max_{year}` | °C | Mean of the days' maximum UTCI |
| `oc__utci_strong_hours_{year}` | h | Hours with UTCI > 32 °C |
| `oc__utci_very_strong_hours_{year}` | h | Hours with UTCI > 38 °C |
| `oc__utci_extreme_hours_{year}` | h | Hours with UTCI > 46 °C |
| `oc__utci_very_strong_days_{year}` | days | Days whose maximum UTCI exceeds 38 °C |
| `oc__tree_utci_reduction_{year}` | K | Midday UTCI without the trees minus with them |
| `oc__tree_tmrt_reduction_{year}` | K | Midday Tmrt without the trees minus with them |
| `oc__shade_share_{year}` | 0–1 | Share of the direct sun blocked, 09–19 h |
| `oc__sky_view_factor_{year}` | 0–1 | Share of the sky seen |
| `oc__tree_view_factor_{year}` | 0–1 | Share of the view taken by tree crowns |

On the aggregation's cells the same indicators come from the street space of
each cell (the 10 m means of the pedestrian points), as `oc_{band}_mean` and
`oc_{band}_p90`; cells without street space are NULL.

## 📍 Points of Interest (pois_layer=True)

POI indicators are added when `pois_layer=True` is passed to `merge()`. Data is sourced from OpenStreetMap and joined at building level for the following groups: `amenity`, `emergency`, `healthcare`, `leisure`, `office`, `shop`, `tourism`.

For groups with subgroups (e.g. `amenity` → `food`, `education`, …) the column prefix is `poi__{group}_{subgroup}`. For groups without subgroups (e.g. `emergency`, `healthcare`) the prefix is `poi__{group}`. Group/subgroup names are snake_case.

### Per-group/subgroup Columns

| Column | Type | Description |
|--------|------|-------------|
| `poi__{prefix}_count` | Integer | Number of POIs located on the building footprint |
| `poi__{prefix}_ids` | List | OSM identifiers of POIs on the building |
| `poi__{prefix}_100m` | Integer | POI count within 100 m of building centroid |
| `poi__{prefix}_250m` | Integer | POI count within 250 m of building centroid |
| `poi__{prefix}_500m` | Integer | POI count within 500 m of building centroid |
| `poi__{prefix}_1000m` | Integer | POI count within 1000 m of building centroid |
| `poi__{prefix}_1500m` | Integer | POI count within 1500 m of building centroid |

### POI Groups and Subgroups

| Group | Subgroups | Example values |
|-------|-----------|----------------|
| `amenity` | `food`, `education`, `transport`, `financial`, `health`, `culture`, `public`, `facilities`, `waste`, `other` | restaurants, schools, banks, hospitals… |
| `emergency` | *(none)* | ambulance stations, defibrillators, fire hydrants… |
| `healthcare` | *(none)* | hospitals, clinics, doctors, dentists… |
| `leisure` | *(none)* | parks, playgrounds, sports centres, swimming pools… |
| `office` | *(none)* | company offices, government, lawyers… |
| `shop` | `food`, `general`, `clothing`, `health`, `diy`, `electronics`, `sports`, `culture`, `other` | supermarkets, pharmacies, electronics stores… |
| `tourism` | `accommodation`, `camping`, `culture`, `attraction`, `leisure`, `information`, `rental` | hotels, museums, viewpoints… |

**Examples of generated column names:**
- `poi__amenity_food_count` — restaurants/cafes/bars on the building
- `poi__amenity_food_250m` — food amenities within 250 m
- `poi__emergency_100m` — emergency facilities within 100 m
- `poi__shop_clothing_500m` — clothing shops within 500 m
- `poi__leisure_1500m` — leisure POIs within 1500 m
- `poi__tourism_accommodation_ids` — OSM IDs of accommodation on the building

## 🏪 Commercial Premises Analysis (Barcelona open_data_layers=True)

### Ground Floor Commercial Analysis
| Column | Type | Description |
|--------|------|-------------|
| `br__exists_ground_commercial_premises` | Boolean | Has ground floor commercial |
| `br__ground_commercial_premises_names` | List | Commercial establishment names |
| `br__ground_commercial_premises_typology` | List | Types of commercial premises |
| `br__ground_commercial_premises_last_revision` | List | Last update dates |

## 🗂️ Data Types and Formats

### Geometric Data Types
- **Point**: Shapely Point geometry (coordinates)
- **Polygon**: Shapely Polygon geometry (building footprints, parcels)
- **LineString**: Shapely LineString geometry (building outlines)

### Dictionary Data Types
- **Dict**: Python dictionary with structured keys
- **Lists of Dictionaries**: Complex nested structures for floor-by-floor data

### Coordinate Reference Systems
- **Default CRS**: EPSG:25831 (ETRS89 / UTM zone 31N) for Spain
- **Alternative**: EPSG:25830 for western Spain, EPSG:25828/25829 for islands

## 📋 Column Availability Matrix

| Feature Category                                           | Basic                | +CAT Files           | +Inference           | +Inference+CAT       |
|------------------------------------------------------------|----------------------|----------------------|----------------------|----------------------|
| Core Building Info                                         | ✓                    | ✓                    | ✓                    | ✓                    |
| Address Info                                               | ✓                    | ✓                    | ✓                    | ✓                    |
| Administrative                                             | ✓                    | ✓                    | ✓                    | ✓                    |
| Usage by Area                                              | -                    | ✓                    | -                    | ✓                    |
| Geometric Analysis                                         | -                    | -                    | ✓                    | ✓                    |
| Orientation Analysis                                       | -                    | -                    | ✓                    | ✓                    |
| Thermal Properties                                         | -                    | -                    | ✓                    | ✓                    |
| Space Breakdown                                            | -                    | -                    | -                    | ✓                    |
| Economic Data                                              | -                    | ✓                    | -                    | ✓                    |
| Heavy shadow/terrain columns                               | -                    | -                    | on-demand¹           | on-demand¹           |
| Space-level `sbr_results`                                  | -                    | -                    | ✓                    | ✓                    |
| POI Proximity                                              | pois_layer=True      | pois_layer=True      | pois_layer=True      | pois_layer=True      |
| Socioeconomic indicators                                   | social_ES_layer=True | social_ES_layer=True | social_ES_layer=True | social_ES_layer=True |
| Weather indicators                                         | weather_layer=True   | weather_layer=True   | weather_layer=True   | weather_layer=True   |
| Satellite NDVI / LST `rs__*`                               | remote_sensing_layer=True | remote_sensing_layer=True | remote_sensing_layer=True | remote_sensing_layer=True |
| Essential Characteristics of Households and People `ec__*` | -                    | social_ES_layer=True | -                    | social_ES_layer=True |
| Commercial Premises                                        | Barcelona Only       | Barcelona Only       | Barcelona Only       | Barcelona Only       |

¹ Never in the returned frame — fetch with `get_heavy_columns_for_building()`
(see [Heavy BLOB columns](#-heavy-blob-columns-on-demand-only)).

---

[← Configuration & Examples](configuration-examples.md) | [Contributing →](contributing.md) | [Back to README](../README.md)