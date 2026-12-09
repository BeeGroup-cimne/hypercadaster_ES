# ⚡ How the energy model is built

How `hypercadaster_ES` turns one cadastral building into an EnergyPlus model, and
how the occupant-behaviour scenarios are run on top of it.

This is the *why* document. For the API signatures see
[Library Structure](library-structure.md); for the knobs see
[Configuration & Examples](configuration-examples.md); for the KPI columns see
[Output Data Schema](output-schema.md).

Everything below is configured from one file — `hypercadaster_ES/energy_config.yaml`.
Point `HC_ENERGY_CONFIG` at your own copy, or call `energy.configure(path=...)`;
values are merged over the built-in defaults, so you only write what you change.

---

## The two entry points

```python
idf  = hc.energy.build_energy_model(gdf, ref, wd=wd, weather_year=2021)
kpis = hc.energy.run_behavior_scenarios(gdf, wd=wd, weather_year=2021, idf=idf)
```

`build_energy_model` returns a **complete, simulable** model: geometry, envelope,
loads, HVAC and a full occupant model. `run_behavior_scenarios` copies it once per
scenario and re-applies only the archetype assignment.

That matters more than it sounds. There is exactly **one occupant engine**
(`_wire_occupant_model`), called by both, so the `.idf` written to disk, the one
drawn by `plot_idf_geometry`, and the one simulated all carry the same wiring. A
scenario is an archetype assignment and nothing else.

---

## 1. Geometry

[![EnergyPlus geometry of the Lleida building 1706206CG0110F: eleven storeys over a basement, two shops with shopfronts and street doors on the ground floor, balconies and awnings on the dwellings, and the neighbouring buildings as shading panels](figures/3d_energyplus_geometry.png)](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/3d_energyplus_geometry.html?v=1.4.4)

*Lleida, 1706206CG0110F, as it is simulated: a basement garage, two shops on the
ground floor with shopfronts and street doors, nine storeys of dwellings around a
communal core, an unregistered top storey, balconies, awnings and the 613
neighbour panels around it (`filter_shading=False`). Click the image for the
[interactive viewer](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/3d_energyplus_geometry.html?v=1.4.4)
— rotate, zoom, and toggle each surface category in the legend
([source file](figures/3d_energyplus_geometry.html)).*

```python
idf = hc.energy.build_energy_model(gdf, "1706206CG0110F", wd=wd, weather_year=2021,
                                   filter_shading=False, max_shading=-1)
hc.energy.plot_idf_geometry(idf, output_path="3d_energyplus_geometry.html",
                            shading_opacity=0.6, opacity=0.8)
```

### Footprint, storeys and terrain

| step | what happens |
|---|---|
| Footprint | The rationalized cadastral footprint of each storey; the zones tile it exactly (nothing is eroded to the CAT built area) |
| Storeys | `floors.floor_height`, with a `ground_floor_height` storey for buildings of ≥ `ground_floor_min_floors` — counted on the building's **tallest** part, not its first |
| Elevation | Each building stands on its **lowest façade ground**: the minimum of the bilinear DEM along its exterior ring, leaving out stretches shared with another building. All its parts and its neighbours' view of it use that value |
| Terrain contact | Only below-ground floors are typed `terrain_contact` (Ground boundary, no windows or doors); every wall wholly below z = 0 is Ground too |
| Missing storeys | A basement the CAT file uses but the geometry does not report takes the footprint of the storey above. A storey no CAT space is on (set-back top floor, machine rooms) becomes part of the unconditioned communal zone instead of being left out |

### Thermal zones: the floorplan

One zone per **dwelling/premise per floor**, from a double-loaded-corridor
partition of each storey (`_partition_floor`):

- Dwellings front the façade (≥ 3 m each) around an **interior communal core**;
  the areas are corrected for appendages so the zones tile the floor exactly.
- **Every unit touches the core** with room for one door on a straight wall: the
  bisection only takes cuts that keep both halves on the core, tries every
  grouping of up to 5 units, rejects sub-0.8 m slivers, and, when no proportional
  cut works, turns the cut about a point of a core wall (`_pivot_cuts`).
- Each floor is laid out against **its own main façade**. Spaces that need the
  street (shops, garages) are cut side by side along it, so each keeps a frontage.
- **One continuous core**: floors without a core of their own take the shaft of
  the nearest floor that has one. On the ground floor it becomes the **lobby**,
  joined to the main entrance by a corridor.

### Surfaces: the cell complex

`topology.py` (MIT, shapely + networkx) builds a watertight cell complex from the
zones: neighbours are snapped onto each other (2 cm, on a 1 mm grid), each shared
wall is **one** face with two cells (an interzone pair in the IDF) — also round a
space standing in a hole of another, such as a core inside a basement garage —
while a patio void stays open with exterior walls round it. Slabs,
roofs and exposed floors are cut from the same snapped plan. A roof is whatever
part of a zone's top no zone above covers — every piece of it, also when the
storey above is narrower and leaves several separate pieces.

### Doors

| door | where |
|---|---|
| Main (`doors.main`) | On the street, into the ground-floor lobby |
| Unit (`doors.unit`, 0.9 × 2.1 m) | **One per unit**, on its longest straight wall onto the core, as an interzone pair; a duplex gets one, on its lowest floor |
| Street | A non-residential unit on the ground floor (a shop) gets its door on its street wall, preferring the main façade, instead of onto the core |
| Parking (`doors.parking`) | One vehicle door per parking zone, on an exterior wall wide enough for it |

### Windows

| rule | what happens |
|---|---|
| Panes | Equally-spaced panes sized to the WWR (`windows.*`, per use in `wwr_by_use`), clear of doors and wall ends; none on party walls, terrain contact, parking façades or walls onto the core |
| Commercial | Glazed on the main façade only (`shading.commercial_main_facade_only`) |
| **Shopfronts** | A ground-floor shop's main-façade wall is glazed as a shopfront: panes up to 3 m wide across the whole wall, 2.5–3 m tall (the tallest the storey allows) on a 0.3 m sill, 0.15 m mullions (`windows.shopfront`) |
| Reveals | Every exterior window and door gets a reveal shade around it (`reveal_depth`, the wall thickness); interior doors get none |

### Façade shading

By construction period and orientation (`shading.*`):

- **Balconies** project at least 1.5 m (`balcony.by_period`). Only the windows
  opening onto the slab become 2 m balcony doors, at most `balcony.max_doors` per
  balcony; the rest stay ordinary windows.
- **Awnings** on E–W-facing windows (`awning.orientations`), adopted by column
  with a probability driven by income and conservation status.
- **Persianas** (exterior roller blinds) as window shading materials, operated by
  the occupant model (§4).
- Windows onto **patios** get neither awnings nor persianas.

### Neighbour shading

Every `br__shadows` segment becomes a vertical panel one storey high. Coplanar
panels are then **joined** (`shading.neighbours.merge_coplanar`): segments in one
plane within `merge_angle_tol_deg` (1°) and `merge_offset_tol` (0.1 m) are joined
along the line where they touch, and the same stretch on consecutive storeys is
stacked into one panel. A neighbour's façade becomes a single rectangle,
`Shade_F{lowest floor}_{n}`. On the building above that is 613 panels instead of
2,510, with the same area, and a January run takes 64 s instead of 160 s with
heating demand within 0.002 %. With `filter_shading=True` (`shading.neighbours.filter`) a panel is kept only if it
can shade the building, judged from the middle of **every exterior wall** at its
own height:

- it is above that wall's horizon;
- it is outside the sun-free northern sector, whose half-width is the
  solstice-sunrise azimuth at the site latitude (`acos(sin 23.44° / cos φ)`,
  57.9° at 41.6° N), capped at `sun_exclude_halfwidth`;
- it is not hidden behind nearer panels (`occlusion`, 1° az × el bins).

`max_shading` / `max_panels` caps what survives (`-1` or `None` = no cap). On the
building above, 178 of the 613 joined panels can shade it. Unjoined, 587 of 2,510
could. The default cap is 400: across 23 Lleida buildings of 2–12 floors at most
349 joined panels survive the filter (mean 140). A joined panel is kept
whole if any part of it can shade. `filter_shading=False` keeps every panel, at an
EnergyPlus run-time cost and almost no extra shading.

### Viewing the model

`hc.energy.plot_idf_geometry(idf, output_path=...)` writes the self-contained
three.js page above from the **IDF object** you simulate, so what you see is what
runs. The envelope is opaque (`envelope_opacity`); `opacity` applies to the
interior surfaces and the building's own shading, `shading_opacity` to the
neighbours. Toggle an envelope category off in the legend to look inside.
`hc.utils.plot_building_thermal_zones` draws the per-floor 2-D partition
([all the plots, with figures](visualisation.md)).
`hc.utils.plot_building_3d_geometry` is the same kind of three.js page for the
inference side: terrain, neighbour shades, the zones' envelope (walls typed by
the inference; a synthesized basement shows terrain-contact walls), the interior
walls between zones, the slabs and the thermal zones. Its **View** switch flips
between the envelope, the zones or both. Every surface belongs to the zone(s) it
bounds — an interior wall or slab to both of its sides — so the right-hand pane
filters them by zone (or zone category) and storey: e.g. one dwelling's walls,
floor and ceiling, or only the shops' main façade and roof on floor 0.

Only **residential, office and commercial** uses are thermally modelled. A building
whose spaces are all parking/agricultural/communal has no thermal model at all.

## 2. Weather and seasons

The ERA5-Land EPW for the building's cell is attached **before** the systems are
built. This is load-bearing: seasons are derived from the weather, not the
calendar, and the schedule writers no-op on a name that already exists — wiring the
model before the EPW is attached would freeze a fixed month split into every
scenario.

A **day** is classified by its mean outdoor temperature, smoothed over a centred
week so a single warm day cannot flip the season:

- `heating` — below `seasons` lower bound (16 °C)
- `cooling` — above the upper bound (24 °C)
- `in_between` — between them: **no HVAC for any user**, whoever they are

Every seasonal schedule in the model is built from that per-day map.

## 3. Envelope and loads

Constructions are assembled to hit the target U-values of the building's
**construction period** (`archetype_envelope`: `pre1980`, `1980_2006`, `2007_2013`,
`post2013`) by solving for insulation thickness. Glazing takes the period's U, SHGC
and visible transmittance.

The period comes from the **effective year** (`year_of_effective_construction`,
the cadaster's *antigüedad efectiva*: the latest reform or rehabilitation), so a
1960 block rehabilitated in 2010 gets the 2007–2013 envelope and windows. It falls
back to `year_of_construction` when there is no effective year. Balconies and
the DB-HS3 ventilation rule still follow the construction year: a reform doesn't
add balconies, and the model doesn't assume a refit added mechanical ventilation.

Infiltration is the period's window technology (`windows.infiltration`), given as
the **mean seasonal rate**, not the n50 blower-door figure — derived by the n50/20
rule for a sheltered urban site. It is then scaled by the dwelling **conservation
status** from the social layer (`ec__main_dwellings_conservation_status~*`), once,
at build time: the factor scales the infiltration objects in place, so a second
pass would square it.

Occupant density comes from the building's census-tract population
(`ctagg__people_per_m2`) rather than a national default, and the same head count
drives the DHW demand.

## 4. The occupant model

This is where most of the modelling lives.

### One occupancy, for everything

Each dwelling has exactly **one** occupancy source, used for its setpoints, its
HVAC availability *and* every window opening:

1. the census tract's **INE Time Use Survey** week (via `social_ES`, matched by
   autonomous community and the tract's household income band), where it reaches
   the building;
2. otherwise the stylised profile `_AWARE_OCCUPIED_SPANS` — weekdays home
   00–09, 14–16 and 19–24; weekends all day.

`_apply_occupant_control` records which applies to each zone on `idf._hc_occ_tag`,
so the passes that run afterwards can ask rather than guess, and the stylised
"someone is home" availability schedule is *generated* from the same spans. Two
hand-maintained copies of "when is somebody home" is precisely how a model ends up
conditioning for one occupancy and ventilating for another.

### Archetypes

An archetype is a set of branches in the engine; the numbers live in `hvac:`,
`residential_cte:` and the airing blocks. `residential_behavior.behaviors` only
documents which is which.

| archetype | thermostat | availability | windows | shading |
|---|---|---|---|---|
| **aware** | EN 16798-1 adaptive, confined to the comfort field, setback when empty and asleep | around the clock, **off while a window is open** | hygiene + midday + summer night purge | operates awnings and persianas |
| **unaware** | fixed band (`hvac.unaware`) | every **waking** hour, home or not — plus the nights it forgets to switch off | 1–3 short random airings a day; sleeps with the windows open on some nights | never touches them |
| **passive** | as aware, widest tolerance | as aware | as aware | as aware |
| **always_on** | fixed band (`hvac.always_on`) | 24 h | none | none |
| **cte** | CTE normative 21/26, no setback | all year; cooling — and with it dehumidification — only in the cooling months (Jun–Sep) | fixed 4 ren/h on summer nights 01–08 | radiation-triggered persiana only |

`passive` and `always_on` are in no default scenario; reach them with
`build_energy_model(residential_behavior=…)` or a custom `scenarios=` dict.

The archetype is drawn per dwelling, weighted by the section's mean age
(`assignment.behavior_weights`), deterministically seeded by the dwelling
reference, unless a scenario fixes it.

### Setpoints

The aware/passive thermostat **tracks** the running-mean outdoor temperature —
`Tc = 0.33·θrm + 18.8`, ± the Category-II band pulled inward — and is then
**confined** to the extended comfort field (`comfort_zone.setpoints`), so the
occupant adapts to the climate without adapting out of comfort. Three modifiers,
applied in this order:

1. **Night setback** (`aware_night_setback`, 23:00–07:00, heating only). The
   occupied/away split never sets back at night — the dwelling is at its *fullest*
   at 03:00 — so it held the full comfort setpoint through every sleeping hour.
   Cooling is left alone: those nights are already purged with the windows open.
2. **Preconditioning** (`aware_preconditioning`, 60 min). Every comfort period
   starts an hour early, so the system is already working when the household walks
   in — and when it wakes — instead of spending their first hour recovering.
3. **Income offset** (`income_setpoints`). An energy-poor household underheats;
   applied *after* the comfort-field confinement, so confining the target cannot
   quietly erase the behaviour being modelled.

The unaware and always_on bands are constant. The normative `cte` band is never
shifted by anything.

### Ventilation

Four independent routes, and they answer to different things:

| route | who | when |
|---|---|---|
| **Infiltration** | the fabric | always; the building's, not the occupant's |
| **CTE DB-HS3** | the building, if built ≥ 2007 | continuously — a ventilation system is part of the building, so *every* occupant of a post-CTE dwelling has it, the normative one included |
| **RITE mechanical** | office/commercial | whenever the premises are open, including the shoulder season when the HVAC is gated off |
| **Window openings** | the occupant | see below |

Every window opening is **gated on occupancy** — intersected, per day type, with
the hours somebody is home. Nobody opens a window in a dwelling they are not in,
and ungated the airings ran on the clock alone, ventilating an empty flat.

One rate for all of them (`opening_ach`, 4 ren/h): what separates the behaviours is
*when* and *for how long* they open, not how wide.

- **Hygiene** (aware/passive) — an air-quality habit, not a thermal strategy, so
  it is ungated on temperature. Per season: morning + evening in the shoulder
  season; **one 15-minute airing in a 13:00–14:00 band** in heating (08:30 and
  20:30 are the two coldest hours a winter household is awake for); morning only in
  cooling, since the night purge already opens the dwelling from midnight.
- **Midday free cooling** (aware/passive) — gated on outdoor ≥ 12 °C.
- **Night purge** (aware/passive, cooling season) — 00:00–08:00, **unattended**.
  No indoor-temperature gate: the household is asleep and cannot reopen or reclose
  a window at 04:00. This is also what keeps `aware` and `aware_ff` differing only
  by the HVAC being off — an indoor gate opened the free-floating twin's windows
  for more hours, because it drifts warmer.
- **Unaware daytime** — 1–3 openings a day of 15–30 min, drawn per dwelling,
  halved through the heating season.
- **Unaware night** — sleeps with the windows open on a share of nights
  (cooling season only).

Durations snap to the simulation timestep, because EnergyPlus rounds a sub-timestep
`Until:` anyway — better that the config states what will actually run.

**While a window is open, the aware HVAC does not run.** Its availability schedule
is the exact complement of the same gated openings; heating into a dwelling you
have just decided to air is what an occupant who ventilates deliberately does not
do.

---

## 5. The scenarios

```python
kpis = hc.energy.run_behavior_scenarios(gdf, wd=wd, weather_year=2021, idf=idf)
```

| scenario | archetype | HVAC |
|---|---|---|
| `random_mix` | each dwelling independently aware or unaware, 50/50 | yes |
| `unaware` | all unaware | yes |
| `unaware_ff` | all unaware | **stripped** |
| `aware` | all aware | yes |
| `aware_ff` | all aware | **stripped** |
| `cte` | the Spanish standard's normative user | yes |

Two invariants hold, and both have tests:

- **`_ff` twins differ from their parent ONLY by the HVAC being off.** Nothing else
  may vary — which is why no ventilation carries an indoor-temperature gate.
- **A property belongs either to the BUILDING or to the OCCUPANT.** Fabric,
  ventilation systems, head count and metabolism go on every scenario; only
  behaviour varies between them. This is why the DB-HS3 ventilation is added ahead
  of the per-behaviour branch, and why a `cte` run houses the same census
  population as the others.

> **`cte` is normative, not comparable.** The standard prescribes a fixed occupancy
> gain and says nothing about sleeping metabolism, so its People sit at a waking
> 110 W all night while the behaviour scenarios drop to 72 W. EnergyPlus derives
> CO₂ from metabolic watts, so the normative case exhales ~1.5× more at 03:00 for
> the same head count. That is a property of the law, kept deliberately. Read its
> CO₂ apart from the others.

## 6. KPIs and the report

One row per **use type × season**, area-weighted across zones. Seasons are the
temperature-derived ones, so a row is a real stretch of weather rather than a
calendar quarter.

**Occupied hours** are one fixed set of hours across the whole comparison — the
Time Use Survey week — rather than each run's own People output. A percentage of
discomfort over one occupancy is not comparable with the same percentage over
another. The `cte` case is the exception: it carries no occupancy profile of its
own, so its KPIs are taken over *all* hours.

Reported per row: thermal demand, internal and solar gains, delivered setpoint,
out-of-comfort percentages (adaptive band *and* the Mollier comfort field), indoor
temperature percentiles, indoor CO₂, outdoor-air change rate, and DHW demand.

> **No medians on the outdoor-air rates.** An air change rate is a *flow*: what a
> dwelling renews over a season is the sum of its hourly flows, the mean. A series
> that is 0 for twenty hours and 4 ACH for one has a median of 0 — a dwelling that
> never opens a window, which is the one thing the number is asked. Percentiles
> stay, to separate a dwelling flung open for an hour from one left ajar.

### The scenario report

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

`hc.reporting.scenario_report` writes one self-contained HTML page **per use**,
because a dwelling, a shop and the garage below them are not one thing to
average. The top half compares the occupant scenarios on that use's zones:

- thermal demand;
- solar and internal gains;
- delivered setpoints;
- domestic hot water;
- discomfort;
- the indoor-temperature, CO₂ and air-change spreads.

Given `output_dir`, the bottom half adds the hourly EnergyPlus series behind those
numbers, including the worst heating and cooling weeks. Occupancy is shown as an
**average week** at hourly resolution — occupancy is a weekly rhythm, and a daily
mean flattened the one thing worth seeing. Plotly is inlined, so the page opens
offline.

On **1706206CG0110F**, the Lleida block of the [Visualisation](visualisation.md)
gallery, that is three pages, each with the six scenarios run over 2021:

| Use | Zones | Interactive report |
|---|---|---|
| Residential | the 32 dwellings | [open](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/scenario_report_residential.html?v=1.4.9) · [source](figures/scenario_report_residential.html) |
| Commercial | the two ground-floor shops | [open](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/scenario_report_commercial.html?v=1.4.9) · [source](figures/scenario_report_commercial.html) |
| Offices | floor 1 | [open](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/scenario_report_offices.html?v=1.4.9) · [source](figures/scenario_report_offices.html) |

The figures below are from the residential page.

[![Residential scenario report of 1706206CG0110F: six scenarios, 3,134 m² over 32 dwellings, demand from 64.0 kWh/m² (aware) to 87.8 kWh/m² (unaware), and the thermal demand per scenario and season as bars](figures/scenario_report_summary.png)](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/scenario_report_residential.html?v=1.4.9)

*Click the image for the
[interactive residential report](https://raw.githack.com/BeeGroup-cimne/hypercadaster_ES/main/docs/figures/scenario_report_residential.html?v=1.4.9).
These copies load plotly from a CDN instead of inlining it, to keep the
repository small.*

The spreads show min–max, p10–p90 and p20–p80 bands with the **mean** as the
marker — never a median for the outdoor-air rates, as above.

![Outdoor-air change rate spread per scenario, day and night, in heating, in-between and cooling seasons](figures/scenario_report_spread.png)

---

## Where to change what

| you want to change | edit |
|---|---|
| storey heights, glazing, shopfronts | `floors`, `windows` |
| door sizes | `doors` |
| envelope U-values by period | `archetype_envelope`, `insulation` |
| balconies, awnings, persianas, neighbour shading | `shading` |
| setpoints and HVAC limits | `hvac`, `comfort_zone.setpoints`, `income_setpoints` |
| who the occupants are and what they do | `residential_behavior` |
| the normative user | `residential_cte` |
| season boundaries, timestep, outputs | `seasons`, `simulation` |

Changing anything under `residential_behavior` or `hvac` changes simulation output:
**re-run the scenarios**, don't reuse cached KPIs.
