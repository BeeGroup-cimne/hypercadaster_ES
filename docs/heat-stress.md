# 🌡️ Heat in the city: the urban heat island and the pedestrian

Three different temperatures describe the heat of a city, and the library
computes all three. They answer different questions, and the aggregation's
QGIS project draws each in its own group of maps:

| | What it is | Where | Source | Columns | Map group |
|---|---|---|---|---|---|
| **Air** | The air temperature at the building, and the heat-index counts built on it (heatwave days, tropical nights...) | Every building in Spain | ERA5-Land, moved to the building's height, distance to the sea and **urban heat island**, aligned to the weather stations | `we__*_{year}` | Heat stress, Climate |
| **Surface** | How hot the ground and the roofs are | Every 10 m pixel | Landsat, MODIS, models | `rs__lst_*` | Surface temperature (satellite) |
| **Pedestrian** | What a person in the street **feels**: the radiation they receive (sun, sky, walls, ground) and the air, as one equivalent temperature (UTCI) | Every 2 m of street in Catalonia | ICGC LiDAR (buildings and trees), the corrected weather | `oc__*_{year}` | Pedestrian heat stress |

This page explains the **urban heat island** (§1), the warming of the air by
the city that is part of the first, and the **pedestrian heat stress** (§2),
the third. The surface is in [How the LST models work](lst-model.md); all the
climate corrections in [How the weather indicators are computed](microclimate.md).

---

## 1. The urban heat island

### 1.1 What it is

A city is warmer than the countryside around it, above all at night. During
the day its stone, brick, asphalt and concrete store the sun's heat, far more
than soil and plants do; after sunset they give it back. The streets between
tall buildings see little sky, so that heat escapes slowly as long-wave
radiation; there is little vegetation and bare soil to cool by evaporation;
the buildings slow the wind that would mix the warm air away; and traffic, air
conditioners and people add heat of their own. On a calm, clear summer night
the air of a dense centre can stay several degrees warmer than open land
nearby. By day the difference in the **air** is small (the sun heats both, and
the city's air mixes upwards), even though its **surfaces** (roofs, asphalt)
run far hotter than fields.

So there are two heat islands, and they are not the same thing:

- the **surface** heat island, what a thermal satellite sees: large by day
  (sunlit roofs, dry ground), smaller at night;
- the **air** heat island, what a thermometer feels: mostly nocturnal, about
  half of the surface one at night (0.47 °C against 0.90 °C on average over 91
  European cities in summer) and a small fraction of it by day.

It matters for health because it takes away the cool of the night: hot nights
(tropical nights, minimum ≥ 20 °C) are when bodies fail to recover from a hot
day, and the heat island adds them in the densest neighbourhoods.

### 1.2 How the library estimates it

ERA5-Land, the climate reanalysis behind the weather layer, has no towns: its
air is that of open land. The heat island is added to it per building
(`merge(weather_urban_correction=True)`, with `remote_sensing_lst_fusion=True`):

1. **Where the city holds its heat.** The modelled night land surface
   temperature (MODIS, ~04:50 summer time, sharpened to 10 m) is compared, for
   each building, with what the same place would be **without buildings**: a
   regression of the night LST on the built share, the vegetation (NDVI), the
   height and the distance to the sea, evaluated with no footprint and the
   vegetation of open land. The difference is the building's night **surface
   excess** (`rs__lst_night_excess`, K).
2. **From the surface to the air.** Half of it (α = 0.5, the European night
   ratio above), and never negative: `UHI_night = 0.5 · max(0, excess)`.
3. **Night by night.** The heat island is strongest after a sunny, calm day
   with a wide temperature range and weak with wind or clouds. Each day is
   weighted by the weather (Theeuwes et al. 2017: `(S · DTR³ / U)^¼`, divided by
   its summer mean), the night hours get the full weight, the daylight ones a
   tenth of it.
4. **Into the indicators.** That warming is added hour by hour to the
   ERA5-Land air of every building **before** the degree days and heat-stress
   counts are computed (they are thresholds, which do not shift linearly).

The details, the fitted coefficients and the checks are in
[§4 of the microclimate document](microclimate.md#4-the-city-urban-heat-island-from-the-night-lst).

### 1.3 Reading the map

The map **"Urban heat island, night mean {year} (K)"** (group Climate, on the
cells, the buildings and the weather stations; column
`we__urban_heat_island_night_{year}` / `urban_heat_island_night_{year}`) is
the mean night-time warming of the air that was added, per year (the pattern
is the summer's, its size each year's weather). Around Barcelona it reaches
1–1.3 K in the dense centre and L'Hospitalet; the median building gets +0.5 K
(p95 +1.1 K), in Lleida +0.65 K (p95 +1.5 K). Its effect on the indicators,
mean over the buildings (2025):

| | Lleida | Barcelona box |
|---|---|---|
| Mean air temperature | +0.36 K | +0.31 K |
| Tropical nights | +2.6 | +2.8 |
| Cooling degree days | +49 | +31 |
| Heating degree days | −69 (−5 %) | −69 (−5 %) |

Cells without buildings get 0: the correction is the buildings'. A village
whose town MODIS cannot see (1 km cells) gets none (the regression finds no
warming with the built share and the correction is skipped there).

**What it is not.** It is the heat island of the **air at the building**,
at night. It does not include the radiation of the street, the shade or the
hot asphalt a pedestrian feels by day: that is §2.

---

## 2. Pedestrian heat stress (`hc.outdoor_comfort`)

### 2.1 Why the air temperature is not enough

Two streets of the same neighbourhood share the same air within a few tenths
of a degree. A person walking down them at three in the afternoon does not feel
the same heat: in the open one the sun, the hot pavement and the sunlit walls
add hundreds of watts per square metre; under a closed row of plane trees most
of that is gone. Segura-Barrero et al. (2026, *Urban Climate* 68:103086)
simulated two parallel streets of Barcelona's Eixample with a coupled
building-tree-soil model (BEP-Tree): the tree-lined Carrer d'Aribau was up to
11.5 °C cooler in **mean radiant temperature** than the sparse Carrer de
Balmes at its hot spots, and 1.4–3.2 °C cooler in **UTCI**, while the trees'
cooling of the **air** was a fraction of a degree, and shrank when the soil
dried. **Shade**, not air cooling, is what trees do for a pedestrian.

So the layer computes the radiation a pedestrian receives, from a 3-D model of
the buildings and the trees, and combines it with the corrected weather into
the UTCI.

### 2.2 The two quantities

**Mean radiant temperature (Tmrt, °C).** The temperature of a uniform
enclosure that would exchange as much radiation with a standing person as the
real surroundings do: the direct and diffuse sun, its reflection on the
ground and the walls, the long-wave radiation of the sky (cold), of the
pavement and the walls (hot in the afternoon) and of the tree crowns (near the
air temperature). In the summer sun Tmrt reaches 60–70 °C; in deep shade it
stays near the air temperature. It is the largest single driver of outdoor
heat stress by day.

**Universal Thermal Climate Index (UTCI, °C).** The air temperature of a
reference environment (shade, light wind, 50 % humidity) in which a walking
person's physiological response would be the same as in the actual air
temperature, Tmrt, wind and humidity (a multi-node model of human
thermoregulation, Bröde et al. 2012). Its heat-stress classes:

| UTCI | Heat stress |
|---|---|
| 26–32 °C | moderate |
| 32–38 °C | **strong** |
| 38–46 °C | **very strong** |
| > 46 °C | **extreme** |

### 2.3 How it is computed

For each municipality (`outdoor_comfort_for_area`; by municipality only), in
tiles of 1 km run in parallel:

1. **The city in 3-D: greenshadow's own run.** The terrain is a greenshadow
   run of the municipality, in **greenshadow's working directory**
   (`{greenshadow_wd}/results/Spain/{name}`) with greenshadow's own settings
   and Python (`greenshadow_terrain`): from the ICGC LiDAR point clouds, the
   surface model at greenshadow's resolution (0.5 m), the same without
   vegetation, the ground (DEM) and the point classes. If greenshadow
   already ran that municipality, its rasters are used as they are; if not,
   they are made there and any later greenshadow run reuses them. The high
   vegetation becomes semi-transparent **tree crowns** (greenshadow's canopy
   model: base and top per pixel), **grown** from the LiDAR flight to the
   middle of the summer analysed (greenshadow's 0.25 m of height and 0.20 m of
   crown a year). Buildings are opaque; crowns let light through by
   Beer–Lambert, with a leaf density per month (deciduous: thin in spring,
   dense in summer).
2. **Pedestrians.** A point every 2 m at **1.5 m over the DEM**
   (greenshadow's elevated height, the usual pedestrian level), outside
   buildings and water.
3. **What each point sees.** Rays are traced through the 3-D model in 113 sky
   directions (8 elevation bands × 16 azimuths and the zenith): each ends in
   the sky, a wall or a crown, which gives the point's **sky, wall and tree
   view factors** at 1.5 m, weighted for a horizontal surface, the head, and
   for a vertical one, the body's sides. The step of each ray is bounded in
   height, so a high sun cannot jump over a crown right above.
4. **The sun.** Every summer hour's sun position falls in a 3° bin (130 bins
   for June–August); a ray towards each gives the share of direct sun that
   reaches the point through the leaves (0 behind a building).
5. **The weather.** The hourly corrected weather of the tile's centre
   (`weather.point_weather`: ERA5-Land moved to its height and distance to the
   sea and aligned to the stations of the area): air temperature, humidity,
   wind, direct and diffuse sun. The sky's long-wave radiation comes from the
   air temperature, humidity and a cloud fraction derived from how much of the
   clear-sky sun arrived (Prata; Crawford & Duchon).
6. **Tmrt.** SOLWEIG's six-direction scheme (Lindberg et al. 2008), written
   here (UMEP is GPL): short-wave and long-wave fluxes from above, below and
   the four sides, from the view factors, the sun and the surfaces. The
   pavement and the sunlit walls heat up through the day with the sun's height
   and the sky's clearness (SOLWEIG's ground and wall models; grass less than
   asphalt); the crowns radiate at the air temperature. A standing person
   absorbs 70 % of the short-wave and 97 % of the long-wave:

   ```
   Sstr = 0.70 · (0.28·K_direct + 0.06·(K_down + K_up) + 0.22·ΣK_sides)
        + 0.97 · (0.06·(L_down + L_up) + 0.22·ΣL_sides)
   Tmrt = (Sstr / (0.97·σ))^¼ − 273.15
   ```
7. **UTCI** (pythermalcomfort, MIT) from the air temperature, Tmrt, the
   humidity and the wind in the street (the 10 m wind reduced with the
   street's openness to the sky).
8. **Without trees.** The midday hours are computed again with the crowns
   removed (the sky, or the walls behind, where they were), so the cooling the
   trees bring is measured at each point, everything else equal.
9. **The sky view factor map** (`sky_view_tile`). The same rays, from every
   0.5 m pixel of the terrain outside buildings, other structures and water
   (NaN there), at 1.5 m over the DEM, in 449 sky directions (6° bands × 32
   azimuths and the zenith): the share of the sky seen through the crowns
   (their leaves' transmittance) and with no trees. It is the pedestrian's
   view, not the surface's: greenshadow's own SVF is computed on the DSM, so
   under a tree it is the view from the crown's top and on a building its
   roof's; neither is where a person stands. Under the crowns the
   pedestrian's sky is the gap below them (low elevations, between the
   trunks) plus what the leaves let through: in the Eixample, the points
   under a plane tree see 0.07 of the sky through the leaves and 0.47 with no
   trees, against 0.40 and 0.53 for those with no crown above (one 1 km
   tile around Aribau / Balmes). It agrees with the 2 m points' own
   `sky_view_factor` where they meet (r = 0.999). Over Barcelona the median
   pedestrian sees 0.41 of the sky (p10 0.04 under the crowns, p90 0.94 in
   the open), 0.92 with no trees.

10. **LiDAR tiles whose buildings are not buildings** (`hc.lidar_check`). A
    LiDAR delivery is classified tile by tile, and a tile can come out wrong
    as a whole: Barcelona's ICGC tiles 431582 and 433584
    have no building class, their roofs are "high vegetation" (and have holes
    in the DSM), so the DSM with no vegetation has no buildings there; the
    model would put pedestrians on the roofs and let the light through the
    buildings as through crowns (no-tree sky view factor 0.97 against 0.6–0.8
    next door). Each LiDAR tile is checked against the municipality's
    Catastro footprints (of 30–5 000 m², 1 m inside their outline): where
    they stand over 2.5 m in the DSM with no vegetation on less than 15 % of
    their area (0.1 % in those two; 30 % the next lowest, 94 % the median),
    the tile is **left out**: no pedestrian, no sky view factor (NaN), a
    warning, the tile outlined in red in the project. With no footprints the
    tile's edges tell it (a classification stops at the tile's edge, the city
    does not): the buildings next door are lost across the edge while the
    surface still stands and the roofs go on, as high, labelled otherwise.
    Both find exactly those two in Barcelona, and the same check finds one in
    greenshadow's Pradamano pilot (FVG: farm buildings as "low vegetation")
    and none in its Portuguese ones (DGT). greenshadow now repairs such tiles
    itself (after 1.4.0: where a footprint has no building returns, its
    unclassified ones are read as building), and Barcelona's terrain made
    again passes the check (97 % and 93 % of their footprints standing):
    nothing is left out there. A terrain made again (its files' dates and
    sizes are in the settings) computes the whole heat stress again.

The rays and the whole hourly loop (Tmrt, UTCI with pythermalcomfort's own
polynomial compiled for it, the counts) run on an NVIDIA GPU when numba-cuda
finds one, one thread per point (a 2 m tile ~4 s instead of 68 s;
`pip install 'hypercadaster_ES[outdoor_comfort_gpu]'`; `HC_CUDA=0` keeps them
on the CPU), else on every CPU core: the same values.

Barcelona (101 km², 154 tiles): greenshadow's terrain at 0.5 m the first time
took ~2 h (the DSM, the DSM without vegetation and the DEM ~15–25 min each
with 4 tile workers; greenshadow's own surface SVF, no longer asked for,
took ~20 min more on the GPU and ~27 GB of memory), then the pedestrians
63 min on 6 processes on the CPU (a 2 m tile 68 s; ~4 s on the GPU, so ~10
min for the city), and the sky view factor map 5 min on the GPU (117 tiles;
~3.5 h on the CPU: the first 37 tiles ran there, the same values within
0.003). A second run reuses all of it.

### 2.4 The indicators

Per pedestrian point (2 m raster), over the summer (June–August):

| Band (`oc__{band}_{year}` on the buildings) | Unit | Description |
|---|---|---|
| `utci_midday` | °C | Mean UTCI over 11–17 h local time |
| `tmrt_midday` | °C | Mean Tmrt over 11–17 h |
| `utci_daily_max` | °C | Mean of the days' maximum UTCI |
| `utci_strong_hours` | h | Hours with UTCI > 32 °C (strong heat stress or worse) |
| `utci_very_strong_hours` | h | Hours with UTCI > 38 °C |
| `utci_extreme_hours` | h | Hours with UTCI > 46 °C |
| `utci_very_strong_days` | days | Days whose maximum UTCI exceeds 38 °C |
| `tree_utci_reduction` | K | Midday UTCI without the trees minus with them |
| `tree_tmrt_reduction` | K | Midday Tmrt without the trees minus with them |
| `shade_share` | 0–1 | Share of the direct sun blocked, 09–19 h |
| `sky_view_factor` | 0–1 | Share of the sky seen at 1.5 m through the crowns (horizontal surface) |
| `tree_view_factor` | 0–1 | Share of the view taken by tree crowns |

**On the buildings** (`oc__{band}_{year}`): the mean over the street space
within 20 m of the footprint that is nearer to it than to any other building:
its share of the pavement in front of it (the open courtyards inside the
blocks count as well). In Barcelona every one of the 68 149 buildings gets a
value.

**On the cells** (grid, H3: `oc_{band}_mean`, `oc_{band}_p90`): from the
10 m means of the pedestrian points (`outdoor_comfort.cell_raster`), the
street space of the cell, parks and squares included; cells without street
space get NULL. The cells' and the buildings' maps share their legend.

![Pedestrian UTCI at midday on the 100 m grid, Barcelona, summer 2025](figures/outdoor_comfort_grid_utci.png)

*Mean UTCI at midday (11–17 h), June–August 2025, at 1.5 m, on the 100 m grid
of Barcelona (27.5–36.4 °C). Shade sets it: the cells whose street space is
more than 70 % shaded (3 570) have a median of 31.8 °C, those under 30 %
(2 499) 35.1 °C; the port and the Zona Franca, open and treeless, 35.2 °C.
Across the cells the midday UTCI correlates at −0.82 with the shade, −0.91
with the trees in view and +0.83 with the open sky. Basemap © OpenStreetMap
contributors.*

![Pedestrian UTCI at midday on the buildings, Eixample](figures/outdoor_comfort_buildings_utci.png)

*The same on the buildings of the Eixample (the street in front of each, same
legend). Basemap © OpenStreetMap contributors.*

### 2.5 Check against the paper

Aribau (tree cover 0.65) minus Balmes (0.16), Gran Via to Diagonal, the
street space within 9 m of each axis, 11–17 h (the paper's 9–15 UTC), summer
2025, at 1.5 m, the trees grown 3.3 years past the LiDAR flight (April 2022):

| | p10 | median | p90 | mean | Paper |
|---|---|---|---|---|---|
| Tmrt | −3.7 | **−13.4** | −1.0 | −7.7 °C | −11.5 ± 2.2 at the hot spot, −3.8 ± 1.2 at the cold spot |
| UTCI | −1.0 | **−3.2** | −0.1 | −1.8 °C | −1.4 to −3.2 |
| Daily maximum UTCI | | −4.5 | | −2.6 °C | |
| Hours of very strong stress | | −122 | | −66 h | |

Balmes: median Tmrt 48.8 °C (p90 57.7), 39 % of the sky in view; Aribau:
35.4 °C, under crowns that leave it 4 % of the sky. The small p90 difference is the Eixample's open,
treeless intersections, which both streets cross (the paper's model has none).
Both differences come from shade alone: this layer keeps the air temperature
identical with and without trees.

Barcelona as a whole (2025): on the 100 m cells, midday UTCI 32.0 / 33.1 /
34.3 °C (quartiles). In front of the median building, midday Tmrt 44.0 °C and
UTCI 32.9 °C, 78 hours of very strong heat stress over the summer, on 25 days;
its trees lower the midday UTCI by 2.0 K.

### 2.6 Using it

```python
import hypercadaster_ES as hc

# greenshadow's working directory (its results, LiDAR tiles and caches) and
# the Python that runs it; or $HC_GREENSHADOW_WD / $HC_GREENSHADOW_PYTHON.
greenshadow = dict(greenshadow_wd="/data/greenshadow",
                   greenshadow_python="/venvs/greenshadow/bin/python")

# By municipality: computed (resumed, and greenshadow's terrain reused when it
# is there), then joined (oc__*_{year} on every building).
gdf = hc.merge(wd, cadaster_codes=["08900"], outdoor_comfort_layer=True,
               outdoor_comfort_year=2025, outdoor_comfort_kwargs=greenshadow)

# Or only joined where it was computed before (no LiDAR work):
gdf = hc.merge(wd, cadaster_codes=["08900"], outdoor_comfort_layer="available")

# The municipality's export finds it on its own: the cells from its 10 m
# means, the buildings joined if they lack it, and everything in the folder.
hc.aggregation.export_merged(gdf, wd)
```

`merge_bounding_box` and the tiles of a region leave it out: a municipality
at a time, as greenshadow runs.

**In the aggregation folder** (`{wd}/aggregations/{name}/outdoor_comfort/{code}/`,
drawn in the QGIS project, paths relative to it, in three raster groups after
the satellite's: *Pedestrian heat stress, 2 m*, *Sky view factor at 1.5 m*
and *LiDAR terrain*):

| File | What |
|---|---|
| `pedestrian_heat_stress_{year}.tif` | The 12 indicators at 2 m (one band each, a COG with overviews); a group of maps "Pedestrian heat stress, 2 m" with the cells' classes |
| `pedestrian_heat_stress_{year}_10m.tif` | Their 10 m means, what the cells are drawn from |
| `sky_view_factor_1.5m_{year}.tif` | The sky view factor at 1.5 m over the DEM at 0.5 m, through the crowns (band 1) and with no trees (band 2), NaN on buildings, structures and water (a COG); a group "Sky view factor at 1.5 m" on the 2 m map's classes |
| `sky_view_settings_{year}.json` | How it was computed (height, directions, trees' growth...) |
| `dem.tif`, `dsm.tif`, `dsm_no_vegetation.tif`, `dsm_class.tif` | greenshadow's terrain of the municipality (hard links of its files, overviews in `.ovr`); a group "LiDAR terrain" drawn as greenshadow's projects draw it: each elevation in metres on a continuous hypsometric ramp (its 2nd–98th percentiles) with a multidirectional relief of it to lay over it (the group lets both be on), the LiDAR classes by name and colour |
| `greenshadow_terrain.json` | greenshadow's run: its folder, resolution, LiDAR flight date |
| `lidar_check.gpkg` | Every LiDAR tile of the terrain, its statistics (`footprint_built`, `edges_broken`...), `defective` and `reason`; the defective ones, left out, outlined in red in the "LiDAR terrain" group |
| `settings_{year}.json` | How the indicators were computed (height, steps, trees' growth, the LiDAR tiles left out...) |
| `weather_{year}.parquet` | The hourly corrected weather of each 1 km tile's centre |

The computation itself lives in `{wd}/outdoor_comfort/{cadaster_code}/` (a
GeoTIFF per tile, resumed where it stopped and made again when the settings
change). Needs `pip install 'hypercadaster_ES[outdoor_comfort]'` (greenshadow,
EUPL-1.2), or `[outdoor_comfort_gpu]` to add numba-cuda (BSD-2) for an NVIDIA
GPU, and greenshadow's Python for the terrain.

### 2.7 Limits

- **Catalonia only**: it needs the ICGC LiDAR. Elsewhere the layer is skipped.
- **The air is the tile's.** One weather series per 1 km tile, without the
  urban heat island of §1 (at night the city's air is ~0.5 K warmer than what
  this layer uses; by day the difference is small) and without any cooling or
  moistening of the air by the trees (the paper finds it small, and smaller
  with dry soil). Within a tile, what varies is the radiation and the wind.
- **Wind in the street** is the 10 m wind scaled by the street's openness to
  the sky, not a flow model: canyons channel and corners accelerate it.
- **The sunlit walls** of a point are taken as the tile's mean share of sun,
  not the walls it actually faces.
- **The trees** are the LiDAR flight's (2021–2023), grown at greenshadow's
  mean rates: planted or felled since, they are not; one deciduous leaf cycle
  for all of them.
- **A wrong LiDAR tile is left out, not repaired**: its streets have no
  values (and the buildings beside them fewer), and the points of the tiles
  next to it still see its buildings as crowns (shadows, walls) within the
  250 m buffer. greenshadow's terrain rebuilds them from the footprints
  since its release after 1.4.0; an older terrain keeps them left out.
- **No people's exposure** yet: hours of stress are those of the place, not of
  anyone in it. Crossing them with the residents and their age is the next
  step.
