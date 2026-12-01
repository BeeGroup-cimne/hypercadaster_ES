# Visualisation

Every plot hypercadaster_ES can draw, shown on one building: **1706206CG0110F**, an
eleven-storey block in Lleida (municipality `25900`) with a basement garage, two
shops on the ground floor, offices on the first floor, dwellings above and a
communal core. The figures were produced from a `hc.merge(...,
building_parts_inference=True, use_CAT_files=True)` result, as in
[`examples/buildings_complete_inference.py`](../examples/buildings_complete_inference.py).

| Plot | Function | Output | Needs |
|---|---|---|---|
| [Building on the map](#building-on-the-map) | `hc.utils.plot_building_reference` | PNG over OpenStreetMap | any `merge` result |
| [Terrain](#terrain) | `hc.utils.plot_building_dem` | PNG | `elevations_layer`, inference |
| [Wall types by storey](#wall-types-by-storey) | `hc.utils.plot_building_geometry` | PNG | inference |
| [Thermal zones by storey](#thermal-zones-by-storey) | `hc.utils.plot_building_thermal_zones` | PNG | inference + CAT files |
| [Shadows and horizon](#shadows-and-horizon) | `hc.utils.plot_building_shadows_analysis` | PNG/PDF or interactive HTML | inference |
| [3-D building geometry](#3-d-building-geometry) | `hc.utils.plot_building_3d_geometry` | interactive HTML (three.js) | inference + CAT files |
| [3-D EnergyPlus model](#3-d-energyplus-model) | `hc.energy.plot_idf_geometry` | interactive HTML (three.js) | an IDF from `build_energy_model` |
| [Scenario report](#scenario-report) | `hc.reporting.scenario_report` | one HTML page per use | `run_behavior_scenarios` |
| [Diagnostics](#diagnostic-plots) | `merge(building_parts_plots=True)`, `hc.interoperability.*` | PDF / PNG / Folium HTML | see below |

All the building plots take the `merge` frame and a `building_reference`. The heavy
per-building columns (`br__shadows`, `br__terrain_grid`, `br__wall_segments`,
`br__thermal_zones`, …) are left out of the frame `merge` returns. Pass `wd=` and
the plot fetches them from the central DuckDB itself.

```python
import hypercadaster_ES as hc

wd = "/data/hypercadaster_ES"
br = "1706206CG0110F"
gdf = hc.merge(wd=wd, cadaster_codes=["25900"], building_parts_inference=True,
               use_CAT_files=True, CAT_files_rel_dir="cadaster/CAT_files")
```

The interactive pages are self-contained. The three.js ones load the library from a
CDN, and the plotly ones inline it, so they open straight from disk.

---

## Building on the map

```python
hc.utils.plot_building_reference(gdf, br, output_path="building_reference.png")
```

![Building 1706206CG0110F on OpenStreetMap: its footprint over the parcel, with the parcel centroid and the postal address assigned to it](figures/building_reference.png)

The parcel, the building footprint, the building and parcel centroids, and every
postal address joined to the building, drawn over OpenStreetMap tiles. Use it to
check the geocoding: whether the CartoCiudad address landed on the right parcel and
which street the building fronts. `buffer_m` sets the margin around the parcel. A
plain DataFrame (a pickled row, say) has no CRS of its own, so pass `crs=`.

## Terrain

```python
hc.utils.plot_building_dem(gdf, br, output_path="building_dem.png", wd=wd)
```

<img src="figures/building_dem.png" width="560" alt="Terrain around 1706206CG0110F within ±120 m: a ridge running north-west to south with the building on it, falling about 10 m to the east">

The 5 m DEM sampled ±120 m around the building (`br__terrain_grid`), with contours.
`terrain_interp` picks how it is drawn: `'tin'` (default) triangulates the samples
as a point cloud, `'adaptive'` uses a decimated irregular network and `'tps'` a
smooth thin-plate spline. This is the ground the terrain-contact walls, the
building's elevation and the terrain shadows are worked out from.

## Wall types by storey

```python
hc.utils.plot_building_geometry(gdf, br, output_path="building_geometry.png", wd=wd)
```

![Floor plans of 1706206CG0110F storey by storey, the outline coloured by wall type: main façade on the street fronts, adiabatic and party walls on the sides, patio walls around the two light wells](figures/building_geometry.png)

The inferred wall segments (`br__wall_segments`) of each storey, coloured by type:

- **main façade**: open to the street;
- **party wall**: on the parcel boundary with no neighbour behind it;
- **adiabatic**: against a neighbouring building's storey;
- **patios**: around a light well;
- **terrain contact**: below ground.

The dotted grey line is the building's overall footprint, so set-backs show at a
glance. Here floor 0 covers the whole parcel, the two light wells open from floor
1, and floor 10 is a small top storey.

## Thermal zones by storey

```python
hc.utils.plot_building_thermal_zones(gdf, br, output_path="building_thermal_zones.png", wd=wd)
```

![Thermal-zone plans of 1706206CG0110F: basement parking with the core, two shops on floor 0, four offices on floor 1, four dwellings per storey on floors 2 to 9 around the communal core, and the core alone on floor 10](figures/building_thermal_zones.png)

The partition the energy model uses: every cadastral space placed on its storey as
a thermal zone, labelled with its reference and floor area. Occupied zones take the
colour of their use, the communal core is brown, and parking, storage and pools are
grey. A dwelling that could not get the minimum main-façade frontage is outlined
in red. The [energy model](energy-model.md#1-geometry) describes how the floor is
split.

## Shadows and horizon

```python
# Static: writes <stem>_polar.png and <stem>_multipoly.png (one PDF with both pages for .pdf)
hc.utils.plot_building_shadows_analysis(gdf, br, output_path="building_shadows.png", wd=wd)
# Interactive (plotly)
hc.utils.plot_building_shadows_analysis(gdf, br, output_path="building_shadows.html", wd=wd)
```

The extension of the output path picks the version. `.png`, `.pdf` or `.svg` give
the two static pages, `.html` gives the interactive plotly page, and no path at all
displays it.

**Horizon by orientation** (`_polar`): for each storey, the blocked horizon seen
from it. Grey is the sky hidden by neighbouring buildings or terrain, measured
outwards from the building's own outline (light grey in the centre). Compass
bearings, north up. Storeys above the building's own height that a neighbour still
reaches are drawn as "nbr-only".

![Per-storey polar horizon of 1706206CG0110F: the low storeys are enclosed almost all round; from floor 2 upwards the east and north-east open up](figures/building_shadows_polar.png)

**Blocked regions** (`_multipoly`): the same data as a map. These are the
neighbouring footprints that rise above each storey's eye level within 150 m. They
become the shading panels of the EnergyPlus model.

![Per-storey blocked regions around 1706206CG0110F: many neighbours block floors 0 and 1, fewer remain at each storey up, and only a handful of towers at floors 11 to 13](figures/building_shadows_multipoly.png)

**Interactive page**: the shadow distance per storey in polar form and against the
orientation, plus the terrain contours. Hover to read a distance, and click a
storey in the legend to hide it.

![Interactive shadow page of 1706206CG0110F: a polar plot and a line plot of the shadow distance per storey and orientation, and a terrain contour map](figures/building_shadows_interactive.png)

## 3-D building geometry

```python
hc.utils.plot_building_3d_geometry(gdf, br, output_path="3d_building_geometry.html", wd=wd)
```

[![3-D view of 1706206CG0110F in Envelope mode: walls coloured by type (main façade, party wall, adiabatic, patios), roofs in red and the terrain-contact basement in brown, among translucent neighbour shades](figures/3d_building_geometry.png)](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/3d_building_geometry.html?v=1.4.4)

*Click the image for the
[interactive view](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/3d_building_geometry.html?v=1.4.4)
([source file](figures/3d_building_geometry.html)).*

The building as the inference sees it, in three.js: the terrain coloured by height
above the building's ground, the neighbour shades over each storey, and the
envelope of the thermal zones. Walls are coloured by inferred type, with the
interior walls between zones as their own layer. Slabs are typed as terrain,
interior, exposed floor or roof.

- **View** (left) switches between the envelope, the thermal zones or both. Each
  wall and slab type, the terrain and the shades toggle on their own.
- **Filter by thermal zone** (right) picks zones by category: unfold a category
  to pick single zones. The storey chips pick storeys. The filter applies to the
  walls and slabs as well as the zones, because every surface belongs to the
  zone or zones it bounds. An interior wall or slab belongs to both sides, so
  picking one dwelling shows its façade, its floor and ceiling, and the walls it
  shares with its neighbours and the core.
- Drag to rotate, right-drag to pan, wheel to zoom. Hover a surface to identify
  it.

![The same view in Thermal zones mode: each zone as a translucent prism, coloured by zone, stacked storey by storey](figures/3d_building_geometry_zones.png)

`floor_height` / `ground_floor_height` set the storey heights. `terrain_interp`
works as in the terrain plot. `show_thermal_zones=False` leaves out the zone
prisms.

## 3-D EnergyPlus model

```python
idf = hc.energy.build_energy_model(gdf, br, wd=wd, weather_year=2021,
                                   filter_shading=False, max_shading=-1)
hc.energy.plot_idf_geometry(idf, output_path="3d_energyplus_geometry.html",
                            shading_opacity=0.6, opacity=0.8)
```

[![EnergyPlus geometry of 1706206CG0110F: eleven storeys over a basement, shopfronts and street doors on the ground floor, balconies and awnings on the dwellings, and the neighbouring buildings as shading panels](figures/3d_energyplus_geometry.png)](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/3d_energyplus_geometry.html?v=1.4.4)

*Click the image for the
[interactive viewer](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/3d_energyplus_geometry.html?v=1.4.4)
([source file](figures/3d_energyplus_geometry.html)).*

What EnergyPlus simulates, drawn from the **IDF object** (pass the object, not a
path, so the page shows the model you run): zone walls, roofs and floors, windows
and doors, the building's own shading (balconies, awnings) and the neighbour
panels. Toggle each surface category in the legend. The envelope is opaque
(`envelope_opacity`). `opacity` applies to the interior surfaces and the
building's own shading, `shading_opacity` to the neighbours. See
[Energy model § Geometry](energy-model.md#1-geometry).

## Scenario report

```python
kpis = hc.energy.run_behavior_scenarios(...)
reports = hc.reporting.scenario_report(
    kpis,
    output_path_html=f"{wd}/{br}_scenarios.html",
    output_path_csv=f"{wd}/{br}_scenario_kpis.csv",
    output_dir=f"{wd}/energyplus/scenarios",
    building_reference=br,
    zone_areas=hc.energy._zone_floor_areas(idf),
    zone_uses=hc.energy.zone_use_categories(idf),
    year=2021,
)   # → {"residential": "..._scenarios_residential.html", "commercial": ..., "offices": ...}
```

One self-contained HTML page **per use**, because a dwelling, a shop and the
garage below them are not one thing to average. The top half compares the
occupant scenarios on that use's zones:

- thermal demand;
- solar and internal gains;
- delivered setpoints;
- domestic hot water;
- discomfort;
- the indoor-temperature, CO₂ and air-change spreads.

Given `output_dir`, the bottom half adds the hourly EnergyPlus series behind those
numbers, including the worst heating and cooling weeks. Plotly is inlined, so the
page opens offline. On 1706206CG0110F that is three pages: residential (the 32
dwellings), commercial (the two shops) and offices (floor 1). The figures below
are from the residential page, with the six scenarios run over 2021.

![Residential scenario report of 1706206CG0110F: six scenarios, 3,134 m² over 32 dwellings, demand from 64.0 kWh/m² (aware) to 87.8 kWh/m² (unaware), and the thermal demand per scenario and season as bars](figures/scenario_report_summary.png)

The spreads show min–max, p10–p90 and p20–p80 bands with the **mean** as the
marker. Outdoor-air rates never use a median: a window opened for one hour in
twenty-one has a median of zero, which is not the air the room received.

![Outdoor-air change rate spread per scenario, day and night, in heating, in-between and cooling seasons](figures/scenario_report_spread.png)

See [Energy model § Scenarios](energy-model.md#5-the-scenarios) and
[§ KPIs and the report](energy-model.md#6-kpis-and-the-report) for what each
scenario and KPI means.

## Diagnostic plots

These exist to debug the inference and the joins, so they come without a gallery
here:

- **`hc.merge(..., building_parts_plots=True, plot_zones_ratio=0.01)`**: during
  the building-parts inference, writes `results/plots/zone_<zone>.pdf` for a
  random share of the cadastral zones. Each page shows a parcel group's
  footprints, their clusters and their shared edges. It works on a single
  municipality only.
- **`hc.utils.plot_shapely_geometries(geoms, labels, clusters, ...)`**: the generic
  matplotlib helper behind those pages. It handles any mix of shapely geometries,
  labelled and coloured by cluster.
- **`hc.interoperability.create_parcel_address_map(gdf, parcel_ref)`**: a Folium
  web map of one parcel and the addresses assigned to it.
- **`hc.interoperability.plot_weather_stations(gdf, column, filename)`**: buildings
  coloured by their weather cluster.
