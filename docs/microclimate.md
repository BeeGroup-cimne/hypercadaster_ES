# 🌦️ How the weather indicators are computed: elevation, sea, city and stations

How `hypercadaster_ES` turns the ERA5-Land reanalysis into the `we__*` climate
indicators of each building (`merge(weather_layer=True)`,
`weather.join_weather`), and how the satellite land surface temperature (LST)
feeds them through the urban heat island (`hc.microclimate`), and how the model
is aligned to the weather stations of the area (`hc.station_correction`) and
validated against them (`hc.validation`).

This is the *why* document. What the heat island means and how to read its
map, next to the pedestrian heat stress, is in
[Heat in the city](heat-stress.md). For the columns see
[Output Data Schema](output-schema.md) (Weather Indicators);
for the LST products used here, [Land Surface Temperature Models](lst-model.md);
for the function signatures, [Library Structure](library-structure.md).

| Correction | What ERA5-Land lacks | Where the correction comes from | Switch |
|---|---|---|---|
| **Elevation** | Each point is the mean height of its 0.1° cell | Lapse rate estimated from the ERA5-Land grid, by month and hour | `weather_elevation_correction` |
| **Sea** | A 9 km cell mixes shore and hinterland | Coast effect estimated from the ERA5-Land grid, by month and hour | `weather_sea_correction` |
| **City** | No towns at all: its air is that of open land | Night LST excess of the MODIS fusion, scaled by the day's weather | `weather_urban_correction` |
| **Stations** | Its day is too flat; no valley cold pools, no dense cores | Daily max / min errors at the area's weather stations, kriged to the grid + local offsets | `weather_station_correction` |

The first two are learnt from ERA5-Land itself: how its own temperature changes
with height and with distance to the sea, between its grid points. The third
cannot be: ERA5-Land has no urban surface, so the city never warms it. That is
where the satellite comes in. The fourth is measured: where there are weather
stations, what they observed day by day corrects the rest (§6).

```
ERA5-Land, hourly, 0.1° ─────────────┬──────────────────────────────────────────┐
                                     │ every hour, all grid points:             │
DEM tiles ──► height of each cell ───┤  T ~ height + coast index + lat + lon    │
census tracts + ERA5 sea cells       │  Td ~ the same                           │
  ──► coastline ──► coast index ─────┘  → lapse rate, coast effect (§2, §3)     │
                                                                                │
Landsat, 5 years ──► overpass LST model (lst_model) ─┐                          │
MODIS, 5 years ──► 1 km night model (lst_fusion) ────┼─► night LST at 10 m      │
NDVI, cadastral footprints ──────────────────────────┘   (lst_night_season)     │
                    ▼                                                           │
          night LST excess over the same place without buildings (§4.2)        │
                    ▼  × 0.5 (night air / surface heat island, §4.3)            │
          night air heat island of the building ──► × daily weather factor (§4.4)
                                                                                │
weather stations of the area (XEMA, AEMET), daily max / min                    │
   ──► errors at the stations ──► network mean + kriged anomalies (§6)          │
   ──► each grid point's day stretched (min by cn, max by cx);                  │
       stations' remaining offsets ──► dx, dn of the buildings within ~1.5 km   │
                                                                                │
for every building × each of its 4 grid points:  ◄──────────────────────────────┘
   ΔT(t)  = lapse(t)·Δz + coast_T(t)·Δc + UHI·G(t) + dx·w(t) + dn·(1 − w(t))
   ΔTd(t) = −2 K/km·Δz  + coast_Td(t)·Δc            (w: position in the day's range)
   → the point's (stretched) hourly series moved by ΔT, ΔTd (humidity follows)
   → indicators (degree days, heat index counts, ...)      (§5)
   → bilinear mix of the 4 points ──► we__{indicator}_{year}
```

---

## 1. The starting point: ERA5-Land

ERA5-Land (ECMWF) is an hourly land reanalysis on a 0.1° grid (~8 × 11 km at
41° N). From it the pipeline reads 2 m air temperature `T` and dew point `Td`
(→ relative humidity), 10 m wind, downward solar radiation (GHI) and
precipitation (ARCO store first, CDS as fallback; see
[Data Sources](data-sources-coverage.md)).

**Which hour a row is.** ERA5-Land's radiation and precipitation stamped T are
the hour **ending** at T, while its temperatures, humidity and wind are
instantaneous. In `averaged` mode (the default) every row describes that hour:
the instantaneous variables become `(x(T−1h) + x(T)) / 2`, and the sun of the
GHI's beam / sky split (DISC) and `sunElevation` / `sunAzimuth` are taken at
T − 30 min. Before 1.8 the temperatures were `(x(T) + x(T+1h)) / 2` and the sun
at T + 30 min, an hour after the GHI they split (on 21 June at Lleida, 628 W/m²
of beam at 18:00 UTC with the sun at 10°, then none at 19:00 with 111 W/m² of
GHI). The cache files carry their mode (`..._grid_averaged.parquet`,
`..._instantaneous.parquet`), so a frame made one way never serves the other;
a file of an older version is converted once (its mode told from the sun it
stores; the old averaged one shifted an hour, exactly, and its sun recomputed:
23 s for the Barcelona box's 3.7 M rows).

A grid point's series describes an average over its cell: its terrain height is
the cell's mean, its surface is the cell's land cover (no towns: the ECMWF land
model has no urban tile), and coastal cells blend shore and hinterland. Pure sea
cells have no data at all.

Without corrections, each building got the indicators of the four points around
it, mixed bilinearly by its position between them. That gives smooth maps, but
a building on the seafront got the climate of an average of points several km
inland, a building 300 m up a hill that of the valley, and the centre of Lleida
that of the surrounding orchards. The three corrections below move each grid
point's hourly series **to the building** before the indicators are computed.

---

## 2. Elevation: the lapse rate

**Idea.** Air cools with height, at a rate that depends on the hour: steeply on
sunny afternoons (a well-mixed boundary layer), weakly or even inverted on clear
calm nights (cold air pools in the valleys).

**Heights.** A grid point's height is the mean of the DEM (Copernicus, the
`elevations_layer` tiles) over its 0.1° cell, like ERA5-Land's own orography
(`weather.grid_point_elevations`). A building's height is its `elevation`
column, from the same DEM. `Δz` is their difference.

**Estimation** (`weather.estimate_gradients`). Every hour of the year, the
temperature of all the grid points loaded around the area (the box ± 0.6°;
~150 points around Barcelona) is regressed on:

```
T_i(t) = a(t) + γ(t)·z_i/1000 + κ(t)·c_i + β_lat(t)·(lat_i − lat̄) + β_lon(t)·(lon_i − lon̄)
```

`z_i` the point's height, `c_i` its coast index (§3), and latitude and longitude
so that a large-scale gradient (warmer south, cooler north) is not read as
height. `γ(t)` is that hour's lapse rate (K/km). The hourly values are noisy, so
the **median per (month, local hour)** is used, clipped to ±10 K/km. Below 8
points with a height, or when their heights span less than 100 m, the standard
atmosphere's −6.5 K/km is used instead.

| Area (2025) | Night (0–6 h) | Afternoon (12–17 h) |
|---|---|---|
| Cubells | −3.4 K/km | −4.4 K/km |
| Lleida | −3.8 K/km | −4.5 K/km |
| Barcelona box | −3.8 K/km | −4.4 K/km (−5.4 on August afternoons) |

ERA5-Land does not resolve the valley inversions of the Lleida plain (a 9 km
cell is too coarse), so its nights keep a negative lapse rate; the correction
can only reproduce what the reanalysis contains.

**Dew point.** It changes much less with height: a fixed −2 K/km.

![Lapse rate and sea effect by month and local hour](figures/microclimate_gradients.png)

*Left: the lapse rate around Barcelona, by month and local hour (steepest on
summer afternoons). Middle and right: the sea effect of §3 on air temperature
and dew point.*

---

## 3. Distance to the sea

**Idea.** The sea moderates: afternoons are cooler by the shore (sea breeze),
nights milder in the cold season (the sea is warmer than the land), and the
air is more humid. A 0.1° cell on the coast mixes the seafront with the land
several km inland, and the bilinear mix of four points pulls a seafront building
further inland.

### 3.1 The coastline (`microclimate.coastline`)

1. **Land.** The union of the INE census tracts (`validated_census_2022.gpkg`,
   already downloaded for the census layer) within the loaded box, or any land
   polygons given (`join_weather(land=...)`, `coastline(land=...)`: GISCO's or
   OpenStreetMap's, so the coast is known outside Spain too).
2. **Sea.** The parts of the box outside the land that contain an ERA5-Land sea
   point (a grid node without data, `microclimate.sea_points`). Reservoirs and
   gaps between tracts inland are outside the land too, but hold no sea point,
   so they are not sea.
3. **Coast.** The outline of the land along that sea, within 20 km of a sea
   point (so the borders with France, Andorra and Portugal are left out, except
   their last few km to the shore) and 2 km away from the box edges (where the
   land is only cut by the box).

Around Barcelona it is 277 km of coastline, port docks included.

### 3.2 The coast index

The distance `d` from a point or building to the coastline
(`microclimate.coast_distance`, an STRtree of its segments) becomes a coast
index:

```
c = exp(−d / L)          1 on the shore, 0.37 at L, ~0 far inland
```

The sea's influence fades over a few km, and an exponential captures both the
strong change near the shore and the flat hinterland. `L` is chosen from 5, 10
and 20 km as the one whose regression (below) leaves the smallest error over
the year: 20 km around Barcelona.

### 3.3 Estimation

The coast index `c_i` is the `κ(t)` term of the hourly regression of §2, fitted
together with height and latitude/longitude, so the coast effect is not confused
with the coastal plain being low or with the south being warmer. `κ(t)` is the
temperature difference between a point on the shore (`c = 1`) and one far
inland (`c = 0`), all else equal. The dew point `Td` is regressed the same way
for its own `κ_d(t)`. Both are summarised by the median per (month, local hour),
clipped to ±5 K.

Around Barcelona (2025, `L` = 20 km; middle and right panels of the figure):

| Shore − inland | 04 h | 10 h | 15 h | 22 h |
|---|---|---|---|---|
| January, T | +3.6 K | +0.9 | −1.0 | +3.1 |
| April, T | +1.4 | −0.5 | −2.5 | +0.8 |
| August, T | +1.6 | −0.3 | −3.0 | +0.3 |
| November, T | +3.8 | +1.1 | −0.2 | +3.5 |
| June, Td | −0.3 | +0.5 | +1.7 | −0.2 |
| August, Td | −0.6 | −0.6 | +0.7 | −1.5 |

Cooler afternoons from spring to autumn (sea breeze, strongest in summer:
median −2.8 K at 12–17 h in June–August) and much milder nights in autumn and
winter (median +2.1 K at 0–6 h in December–February; the sea is warmer than the
land). The dew point's coast effect is smaller and less consistent: moister
early-summer afternoons when the breeze brings sea air (+1.7 K in June), drier
summer evenings. It is also the part that depends most on `L` (see §8).

### 3.4 Applying it

Each grid point is moved by `κ(t)·(c_building − c_point)`: a seafront building
(`c ≈ 1`) served by a point 5 km inland (`c = e^(−5/20) ≈ 0.78`) gets
0.22·κ(t): about −0.65 K on an August afternoon and +0.8 K on a January
night. Inland areas (Lleida: ~90 km from the sea) have
`c ≈ 0` everywhere, so nothing changes there.

---

## 4. The city: urban heat island from the night LST

### 4.1 Why the satellite

ERA5-Land's air is that of open land. A city keeps the day's heat in its
materials, traps it between buildings and has little vegetation to evaporate:
on calm clear nights its air stays several degrees warmer than the
surroundings. Nothing in ERA5-Land can learn that.

Air temperature stations in every neighbourhood would be the direct measure;
the night land surface temperature is the next best thing that exists
everywhere. At night the surface and the air above it are coupled (no sun
heating the surface on its own), and the night surface heat island maps where
the city holds its heat.

### 4.2 The night LST excess (`microclimate.night_lst_excess`)

**The LST used.** `lst_night_season` of the MODIS fusion
(`{name}_{year}_m06-08_lstfusion.tif`, see
[§3 of the LST document](lst-model.md#3-afternoon-evening-and-night-the-modis-fusion-hclst_fusion)):
the modelled LST of the Aqua night pass (~04:50 summer time, near the daily
minimum) averaged over every night of June–August, at 1 km from five years of
MODIS and ERA5-Land, sharpened to 10 m with the overpass LST model, the NDVI and
the cadastral built fraction.

**The question.** How much warmer is this building's surface at night than the
same place would be **without buildings**? Not "than the coldest field nearby",
which would also count the sea, the height and the vegetation, already handled
elsewhere.

**Regression.** The night LST, the summer NDVI (surface-indicators raster), the
share of cadastral footprint, the terrain height (DEM) and the coast index
(§3) are averaged over 100 m blocks (10 × 10 pixels). Over every block with all
of them (NDVI > 0, so no water):

```
LST_night = b0 + b_built·footprint_share + b_ndvi·NDVI + b_z·z/1000 + b_c·c
            + quadratic trend in x, y
```

The trend absorbs the regional gradient across the area. Around Barcelona
(160 392 blocks, R² 0.75): +2.3 K per unit of footprint share (a fully built
block vs an open one), −0.75 K per unit of NDVI, −0.8 K/km of height (weak, as
expected at night), +0.7 K on the shore. In Lleida (21 860 blocks, R² 0.66):
+5.4 K per unit of footprint share, −0.2 K per unit of NDVI.

**The counterfactual.** For each building, the fit evaluated at its own
position, height and coast index, but with **no footprint** and the **NDVI of
open land** (the median NDVI of the blocks with less than 2 % footprint: 0.60
around Barcelona). Its excess (`rs__lst_night_excess`) is its footprint-mean
night LST minus that counterfactual:

```
excess = LST_night(footprint) − fit(footprint_share = 0, NDVI = NDVI_open, z, c, x, y)
```

So the excess holds the effect of the buildings and the missing vegetation, plus
whatever the regression does not explain at that spot (materials, a park next
door, irrigation). Buildings outside the fused area take the fitted built and
vegetation terms of their block.

| Area | Dense blocks (≥ 30 % footprint): median excess | Buildings, median (p95) |
|---|---|---|
| Lleida | +2.6 K | +1.7 K (+4.1) |
| Barcelona box | +1.5 K | +1.3 K (+2.6) |
| Cubells | no signal: skipped | – |

**Villages.** If the night LST does not warm with the footprint share (a
negative `b_built`), the MODIS cells (1 km) do not see the town: Cubells (a
small village) has −1.1 K per unit of footprint share. Then the
urban correction is skipped there rather than applying noise.

### 4.3 From the surface to the air: α = 0.5

The surface heat island is not the air's. Over 91 European cities in summer
(MODIS LST against Netatmo citizen weather stations, 2019–2021), the night air
heat island averaged 0.47 °C against a night surface one of 0.90 °C; by day the
surface one was some 40 times larger than the air's
([IEEE J-STARS, 2024](https://doaj.org/article/da5e90b186df4f7d8d0f96f47e79209c)).
So:

```
UHI_night(building) = α · max(0, excess),      α = 0.5   (microclimate.UHI_ALPHA)
```

**Never negative**: ERA5-Land already is the open-land reference, and a
negative excess at a rural building is the regression's noise, not a cool
island to subtract. `join_weather(uhi_alpha=...)` changes α, e.g. after
comparing with local stations.

### 4.4 Day to day: the weather factor

The night LST is a summer mean, but the heat island is not the same every
night: it is strongest on calm, clear nights after a sunny day, and nearly
gone with wind or cloud. Theeuwes et al. (2017, *Int. J. Climatol.* 37:
443–454) found the daily maximum urban heat island of European cities to be

```
UHI_max = (2 − SVF − F_veg) · (S · DTR³ / U)^¼
```

`SVF` (sky view factor) and `F_veg` (vegetation fraction) are the city's
geometry, which the LST excess already carries. The second factor is the
weather's: `S` the day's mean solar radiation, `DTR` the day's temperature range
(both from the ERA5-Land point, which is rural, as in the formula), `U` the
day's mean wind speed (at least 1 m/s). `microclimate.urban_profile` computes it
for every day and divides it by its **mean over the season of the night LST**
(June–August):

```
G(day) = Φ(day) / mean_JJA(Φ),       Φ = (S · DTR³ / U)^¼,    0 ≤ G ≤ 3
```

so a mean summer night carries exactly the heat island the satellite saw, and
the other days scale from it. Units cancel in the ratio.

- A day's factor applies **from its noon to the next noon**: the heat island
  builds up after sunset on the energy stored during the day.
- **Night** hours (sun below the horizon, from ERA5-Land's solar position) get
  `G`; **daylight** hours a tenth of it (`microclimate.UHI_DAY_SHARE` = 0.1;
  the air heat island is mostly nocturnal).

At the point 41.4 N 2.1 E (2025), the night weight averages 1.13 in June,
0.88–1.0 in July and August, 0.7–0.8 in spring and autumn and 0.59 in December;
5–95 % of nights fall between 0.34 and 1.25.

![Urban heat island map and daily weight](figures/microclimate_urban.png)

*Left: the mean night-time air heat island added to ERA5-Land in 2025, on the
100 m grid (the dense centre of Barcelona and L'Hospitalet reaches 1–1.3 K; the
coastline of §3 in blue). Right: the night weight `G` day by day.*

---

## 5. Putting it together

For each building `b` and each of its four grid points `p`, the point's hourly
series is moved by

```
ΔT(t)  = γ(t)·(z_b − z_p)/1000 + κ(t)·(c_b − c_p) + UHI_night(b)·G_p(t)
ΔTd(t) = −2·(z_b − z_p)/1000   + κ_d(t)·(c_b − c_p)
RH'    = RH · [e_s(Td + ΔTd) / e_s(Td)] / [e_s(T + ΔT) / e_s(T)]     (Magnus, clipped 0–100 %)
```

(the city warms the air but does not add moisture: its relative humidity
drops). The indicators are then **recomputed** from the moved series, not
shifted afterwards: degree days and heat-index counts are thresholds, which do
not move linearly with the temperature. Finally the four points' indicators are
mixed bilinearly by the building's position between them (sea points drop out).

**Cost.** Computing every building's year separately would be millions of
series. Instead each point's indicators are computed on a **lattice** of the
three offsets its buildings need (`Δz` every 50 m, `Δc` every 0.1, UHI every
0.25 K), and each building's values are interpolated multilinearly between the
8 lattice corners around it. `weather.variant_statistics` computes all those
variants at once with arrays: identical to `weather_statistics` one by one,
~50× faster. The Barcelona box (469 273 buildings, 35 points, 7 872 variants)
takes about 2.5 minutes.

**Columns.** Besides the `we__{indicator}_{year}` indicators (now including all
three corrections), the urban correction adds `we__urban_heat_island_night_{year}`
(the mean night-time warming applied, in K) and `rs__lst_night_excess` (the
surface excess of §4.2).

### Effect on the indicators (2025)

| | Lleida | Barcelona box |
|---|---|---|
| Air heat island at night, median building (p95) | +0.65 K (+1.5) | +0.5 K (+1.1) |
| Mean air temperature, mean change | +0.36 K | +0.31 K |
| Tropical nights, mean change | +2.6 | +2.8 |
| Cooling degree days, mean change | +49 | +31 |
| Heating degree days, mean change | −69 (−5 %; up to −11 % in the centre) | −69 (−5 %) |

In Cubells the elevation correction alone applies (no urban signal, no sea).

---

## 6. Aligning to weather stations

The three corrections move places relative to each other, but they keep
ERA5-Land's own day, which is too flat: against the Meteocat stations its
afternoons are ~1.8 K too cool and its nights ~1.3 K too warm (§7), so the
counts above a threshold (tropical nights, hot days) are off by weeks. Where
there are weather stations, `hc.station_correction` aligns the model to them
(`merge(weather_station_correction="auto")`, the default;
`join_weather(stations=...)`).

**Which stations.** Those of the **area of analysis**: the bounding box (or the
buildings' extent of the municipalities merged) widened by 10 km
(`station_margin_km`), so its edges are covered by the stations just outside,
not the whole network; and with an ERA5-Land grid point with data within 1.5
grid steps (a cape past the last land point is modelled from the points it has,
as a building there is). The networks: the Servei Meteorològic de Catalunya's
XEMA automatic stations (~190, the Generalitat's open data portal, no key) where
the area touches Catalonia, and AEMET OpenData's where `AEMET_API_KEY` is set;
where both apply, both together (in Catalonia ~3 XEMA stations for each AEMET
one). Their daily maximum and minimum air temperature are cached under
`{wd}/weather/{xema|aemet}`.

**1. The error at each station, day by day.** Each station is modelled as a
building there would be: bilinear between its four grid points, each brought to
the station's height, coast index and heat island (§2–§4). Its error on day `d`
is the observed minus the modelled daily max, `rx(s, d)`, and min, `rn(s, d)`
(UTC days, as the stations report them).

**2. Network mean + kriged anomalies.** The error of a day splits into the
network's mean error of that day, `μ(d)` (the median over the stations; the
month's when fewer than half the stations, or 5, report) and each station's
anomaly from it, `ε(s, d)`. `μ(d)` is the flat-day bias (and that day's
regional weather error); `ε` is what varies in space. The anomalies get an
exponential variogram, pooled over the year,

```
γ(h) = nugget + psill · (1 − exp(−h / range))
```

and are kriged (simple kriging, zero mean) to every ERA5-Land grid point,
treating the nugget as noise: what a single station does not share with its
neighbours (its siting) is smoothed out instead of spread around. The
correction of a grid point on day `d` is

```
cx(p, d) = μx(d) + Σ_s wx_s(p) · εx(s, d)        (daily max)
cn(p, d) = μn(d) + Σ_s wn_s(p) · εn(s, d)        (daily min)
```

Far from every station the weights vanish and the point gets the network's
daily mean: the flat-day bias is corrected everywhere in the area.

**3. The stretch.** Each grid point's day is stretched so its minimum moves by
`cn` and its maximum by `cx`, the hours in between in proportion to where they
sit in the day's range:

```
T'(t) = T(t) + cn + (cx − cn) · (T(t) − Tmin) / (Tmax − Tmin)
```

The dew point is kept at or below the new air temperature and the humidity
follows. The elevation, sea and city offsets are then added on top, as before.

**4. Local offsets.** What each station still differs by after (3), on average
over the year (`dx_s` for the max, `dn_s` for the min: a dense street canyon, a
valley floor's cold air), is added to the buildings around it, fading over
1.5 km (`station_local_range_m`; simple kriging with an exponential covariance
of that range, so a building on the station gets almost all of it and one
4–5 km away nothing). In the hourly series it moves the minimum by `dn` and the
maximum by `dx`, like (3). They are two more axes of the per-point lattice
(steps of 0.25 K).

Around Barcelona (2025, the box and 10 km around: 48 stations, 34 XEMA and 14
AEMET): the network says the model's daily max is 2.1 K too cool and its min
0.6 K too warm; the daily error at the stations falls from 2.6 to 1.2 K (max)
and from 2.0 to 1.4 K (min); the local offsets reach 2.5 K. The max anomalies
vary over 38 km. The min anomalies take the longest range tried (300 km): their
variogram keeps growing across the whole area, close to linear, and ~75 % of
their day-to-day variance is the nugget (what a station does on its own that
night), so kriging smooths them broadly and the local offsets carry most of the
rest. With XEMA alone (same box) the ranges are 56 / 94 km and the max nugget
is 1.0 K² instead of 1.6: AEMET's stations disagree more with their XEMA
neighbours day to day, which raises the max error left at the stations
(1.2 K; 0.9 K with XEMA alone). Their local offsets warm the nights by 0.6 K on average
(and cool the max by 0.35 K): the warmer siting of §7. The box's export from
cached layers took 16 minutes (59 860 series), including fetching its
ERA5-Land tile again (the cache fix of the changelog).

### 6.1 Wind, irradiance, rain and humidity, by month

The temperature is aligned day by day; the other variables a station measures
are aligned by month (`hc.station_factors`, `join_weather(station_factors=True)`,
the default with stations), before the height, sea, city and daily station
corrections:

- **Wind speed** (10 m), **global irradiance** and **precipitation**: a factor,
  the month's sum at the station over the model's at the station (bilinear
  between the grid points) on the days both have;
- **Humidity**: an offset of the dew point, the station's minus the model's,
  each from the day's mean temperature and relative humidity, the model's
  brought to the station's height (−2 K/km); the relative humidity follows
  (and with it the heat index).

A station-month needs 85 % of its days, a ratio within a sane range (a month
too dry to compare, below 10 mm of modelled rain, is left out), and a value
within 4 robust deviations of the network's (a faulty sensor, a pyranometer
under rime). At any point the month's value is the network's median of that
month plus the stations' anomalies weighted by `exp(−d / 10 km)`, beside a
weight of `exp(−1)` for the median itself: next to a station mostly its own,
away from them the network's. The factors multiply the hours (and the GHI's
beam and diffuse parts); ERA5-Land's timing stays (its clouds, showers and
gusts), at the stations' level. Irradiance comes from XEMA's ~150 pyranometers
(AEMET publishes no irradiation history); wind, humidity and rain from XEMA
(~100 anemometers at 10 m, ~180 hygrometers and gauges) and AEMET. The daily
means are reduced on the portal (`validation.xema_daily_means`, one query per
month) and AEMET's come with its daily values (`velmedia`, `hrMedia`, `prec`).

Barcelona box, 2025 (XEMA + AEMET; the median of the stations' monthly
errors, each station left out of the field that predicts it; the monthly
values in brackets are XEMA's alone):

| Variable | Network factor | Stations | Monthly error, raw → aligned |
|---|---|---|---|
| Irradiance (XEMA) | ×1.01 (0.90 in March, 1.07 in September) | 28 | 3.7 → 2.0 % |
| Dew point | −0.9 K (−1.3 K in January and June) | 51 | 0.8 → 0.4 K |
| Precipitation | ×0.69 (0.27 in January: ERA5-Land's drizzle) | 51 | 37 → 23 % |
| Wind speed | ×0.84 (0.68 in December, 1.03 in July) | 33 | 29 → 28 % |

The irradiance agrees with the network-wide check of greenshadow (ERA5-Land
within ~2 % a year; clear days too dark, overcast days too bright, which a
monthly factor cannot fix hour by hour). The wind gains least: an anemometer's
exposure (a roof, a valley, a cape) is its own, so the field carries the
network's mean bias and little of the station's. The ERA5-Land air is drier
than the stations' by ~0.8 K of dew point, which raises the relative humidity
and the heat index a little.

### 6.2 The corrected weather at a point

`weather.point_weather(era5_dir, lat, lon, years, ...)` returns the hourly
series `join_weather` builds for a building there, without the indicators: the
four grid points brought to the point (its height, its distance to the sea,
the stations' stretch and local offset, the monthly factors) and mixed
bilinearly hour by hour, the sun and the beam / sky split at the point; the
city only with `lst_rasters`. The satellite layer takes its heatwave days from
it ([LST models](lst-model.md#25-prediction-the-season-products)), and other
tools (greenshadow's PV losses) can take the series itself.

---

## 7. Validation against weather stations

`hc.validation` compares the indicators a station reports (mean daily max / min,
annual extremes, tropical nights, frost days, hot days) with the same indicators
modelled at each station's position, for the same year, adding the corrections
one at a time, and then the station correction (§6) twice: **cross-validated**
(`stations_cv`: the stations split in 5 folds at random, each fold modelled with
a correction fitted on the other stations of its area only, so a station never
corrects itself: what the correction gives between stations) and **in-sample**
(`stations`: fitted on all of them: what it gives where a station exists). Each
station is modelled as a point at its own height (the station's altitude, not
the DEM), with the night LST excess of the buildings within 300 m. Two networks,
scored separately or together (`source=["xema", "aemet"]`):

- **XEMA** (Servei Meteorològic de Catalunya, ~190 automatic stations) from the
  Generalitat's open data portal, no key: the half-hourly maxima and minima are
  reduced to daily values on the portal (UTC days, ≥ 40 of 48 half hours);
- **AEMET OpenData**, all of Spain (needs `AEMET_API_KEY`).

Some stations are in both networks: AEMET distributes a few of the SMC's
(Caldes de Montbui, Sant Pau de Segúries: 15 m apart, the same daily values),
and others share a weather park (Barcelona – Fabra, 46 m). In the
cross-validation a held-out station's twin of the other network (within 1 km,
`cv_exclusion_m`) is left out with it, or it would give the station away.

`examples/validate_weather_with_stations.py` runs it; the table is written to
`{wd}/weather/validation_{sources}_{year}.csv`. The scores are the **bias**
(model − station, mean), the **centred RMSE** (cRMSE: the RMSE once the bias is
removed, i.e. the error in the spatial pattern, which is what the corrections
can fix) and Pearson's **r**.

### XEMA + AEMET, Catalonia, 2025 (234 stations with a whole year: 175 XEMA, 59 AEMET)

Each province on its own ERA5-Land grid, as a merge of it would be (its
stations and those within 10 km), the station correction from both networks.

| Indicator, cRMSE / r | ERA5-Land | + elevation | + sea | + city | + stations, cross-validated | + stations, in-sample |
|---|---|---|---|---|---|---|
| Mean daily max (K) | 1.82 / .82 | 1.25 / .92 | 1.25 / .92 | 1.25 / .92 | 1.13 / .93 | 0.08 / 1.00 |
| Mean daily min (K) | 1.45 / .91 | 1.34 / .92 | 1.33 / .92 | 1.32 / .93 | 1.23 / .93 | 0.10 / 1.00 |
| Annual max (K) | 3.17 / .74 | 2.53 / .84 | 2.54 / .84 | 2.53 / .84 | 2.06 / .89 | 0.91 / .98 |
| Annual min (K) | 3.03 / .74 | 2.94 / .76 | 2.93 / .77 | 2.92 / .77 | 2.32 / .82 | 1.20 / .96 |
| Tropical nights | 20.4 / .77 | 21.3 / .76 | 21.3 / .76 | 21.2 / .76 | 15.5 / .84 | 4.2 / .99 |
| Frost days | 16.0 / .93 | 15.9 / .93 | 16.0 / .93 | 15.9 / .93 | 15.9 / .93 | 4.9 / .99 |
| Hot days (max ≥ 30 °C) | 18.8 / .78 | 17.0 / .82 | 16.9 / .82 | 16.9 / .82 | 13.2 / .90 | 4.7 / .99 |

| Bias (model − station) | + city | + stations, cross-validated | + stations, in-sample |
|---|---|---|---|
| Mean daily max | −1.66 K | −0.05 K | +0.01 K |
| Mean daily min | +1.12 K | +0.12 K | +0.07 K |
| Annual max | −1.03 K | −0.14 K | −0.18 K |
| Annual min | +2.16 K | +0.41 K | +0.36 K |
| Tropical nights | +15.7 | −1.1 | −1.1 |
| Frost days | −9.4 | −2.7 | −1.0 |
| Hot days | −23.5 | −2.5 | −0.9 |

**The station correction removes the flat-day bias** (hot days −23 → −2.5,
tropical nights +16 → −1, even at stations it never saw) and, between
stations, cuts the pattern error of the hot days by a fifth and of the
tropical nights and annual extremes by a quarter. **Where a station exists**
the model reproduces it (mean daily max / min within 0.1 K, tropical nights
within ~4). Frost days improve least between stations: a frost hollow is a
few hundred metres wide.

By network (bias / cRMSE):

| | | + city | + stations, cross-validated | + stations, in-sample |
|---|---|---|---|---|
| XEMA (175) | Mean daily max (K) | −1.63 / 1.26 | −0.05 / 1.12 | +0.01 / 0.07 |
| | Mean daily min (K) | +1.28 / 1.30 | +0.28 / 1.15 | +0.07 / 0.10 |
| | Tropical nights | +18.9 / 21.5 | +1.7 / 14.2 | −1.0 / 4.1 |
| | Hot days | −23.4 / 16.7 | −2.4 / 12.5 | −1.0 / 4.2 |
| AEMET (59) | Mean daily max (K) | −1.75 / 1.23 | −0.05 / 1.17 | +0.02 / 0.11 |
| | Mean daily min (K) | +0.62 / 1.26 | −0.36 / 1.32 | +0.04 / 0.12 |
| | Tropical nights | +6.2 / 17.3 | −9.4 / 16.2 | −1.2 / 4.4 |
| | Hot days | −23.7 / 17.5 | −2.9 / 15.1 | −0.7 / 5.9 |

**AEMET's nights are ~0.8 K warmer than XEMA's**, relative to the model (the
bias of the mean daily min: +0.62 against +1.28 K). Where the two share a site
they agree within 0.3 K, and the AEMET station is the warmer one at night in
most pairs a few hundred metres to a few km apart (Mollerussa +1.3 K, Girona
+2.9 K, La Bisbal +1.3 K, Reus +1.4 K): it is where the stations stand, not how
they measure. With three XEMA stations for every AEMET one, the correction
between stations follows XEMA's nights, and the AEMET stations' cross-validated
tropical nights come out 9 short (13 at its 6 coastal stations). In-sample
each network gets its own.

Before the station correction, over the whole network the **elevation**
correction does the work: it removes almost a third of the pattern error of the
daily maxima (Catalonia spans 0 to 2 500 m). The sea and the city barely move
the totals because few stations are on the shore or in a town; on those they
matter, and the station correction more:

| Subset (bias / cRMSE) | Indicator | + elevation | + sea | + city | + stations, cross-validated | + stations, in-sample |
|---|---|---|---|---|---|---|
| 16 urban stations (heat island > 0.1 K) | Mean daily min (K) | +0.4 / 1.3 | +0.5 / 1.2 | +0.7 / 1.2 | +0.3 / 0.9 | +0.1 / 0.1 |
| | Tropical nights | +11.6 / 17.7 | +12.2 / 16.5 | +15.0 / 16.3 | +4.5 / 12.1 | +1.3 / 2.5 |
| 15 coastal stations (sea term > 0.15 K) | Mean daily min (K) | +0.2 / 1.5 | +0.5 / 1.5 | +0.6 / 1.4 | −0.4 / 1.2 | 0.0 / 0.1 |
| | Tropical nights | +7.5 / 20.4 | +11.3 / 20.2 | +12.1 / 19.6 | −7.5 / 17.6 | +0.5 / 3.8 |

| Station | Observed mean daily min / tropical nights | + city | + stations, cross-validated | + stations, in-sample |
|---|---|---|---|---|
| Barcelona – el Raval (XEMA) | 16.2 °C / 110 | 14.7 / 97 | 15.3 / 101 | 16.1 / 115 |
| Barcelona, Drassanes (AEMET, 1.1 km from Raval) | 16.0 / 113 | 14.8 / 98 | 15.5 / 106 | 15.9 / 112 |
| Badalona – Museu (XEMA) | 15.0 / 94 | 14.7 / 97 | 14.4 / 87 | 14.9 / 96 |
| Barcelona – Zona Universitària (XEMA) | 14.4 / 85 | 14.2 / 93 | 14.3 / 87 | 14.5 / 89 |
| Barcelona airport (AEMET) | 14.4 / 93 | 14.5 / 96 | 13.9 / 76 | 14.4 / 89 |
| Caldes de Montbui (valley, both networks) | 10.1 / 19 | 11.9 / 52 | 11.1 / 32 | 10.1 / 20 |
| Sant Sadurní d'Anoia (valley) | 10.2 / 14 | 12.3 / 59 | 11.6 / 39 | 10.4 / 17 |
| Sant Salvador de Guardiola | 7.9 / 2 | 10.3 / 29 | 10.2 / 24 | 8.2 / 4 |
| Martinet (AEMET, Cerdanya valley floor) | 3.8 / 0 | 6.5 / 1 | 6.3 / 1 | 4.1 / 0 |
| Cap de Creus (AEMET) | 16.6 / 107 | 13.4 / 63 | 11.5 / 33 | 16.3 / 111 |
| Blanes (AEMET) | 14.6 / 79 | 13.1 / 67 | 11.3 / 32 | 14.5 / 88 |
| L'Estartit (AEMET) | 13.9 / 76 | 14.9 / 86 | 12.1 / 42 | 13.8 / 74 |

The dense core's warmth is local but shared by its two stations: with Raval
held out, Drassanes (1.1 km away) brings part of it back, and the other way
round. The valleys' cold pools are partly shared by their neighbours
(cross-validated, half of the excess tropical nights go) and fully corrected
around their own station. The Costa Brava's capes and beaches are warm at night
on their own: between stations the correction, driven by the inland ones, makes
them colder than the model without it (Cap de Creus 33 tropical nights against
107); around their station it gets them right.

What the stations say about the model without them:

- **ERA5-Land's daily range is too narrow everywhere**: afternoons 1.7 K too
  cool, nights 1.1 K too warm (1.3 K at the XEMA stations, 0.6 K at AEMET's).
  That bias, not the spatial pattern, dominates the threshold counts: +16
  tropical nights and −23 hot days on average. Only the
  station correction addresses it (the others move places relative to each
  other).
- **The city term goes the right way but falls short in the dense core.** At
  Barcelona – el Raval the station's mean daily min is 16.2 °C; the model gives
  14.4 °C without the city term and 14.7 °C with it (heat island 0.58 K), with
  110 tropical nights observed against 97 modelled; AEMET's Drassanes, 1.1 km
  away, says the same (16.0 °C observed, 14.8 °C modelled). Badalona and Zona
  Universitària are within 0.3 K. A larger α, or one that grows with density,
  would fit the core better (the citizen stations of Meteoclimatic pointed the
  same way, ~0.4 K short on the coldest nights).
- **Inland valleys are colder at night than any correction makes them**
  (Caldes de Montbui, Sant Sadurní d'Anoia, Sant Salvador de Guardiola: ~2 K,
  27–44 tropical nights too many): cold-air pooling, which ERA5-Land's 9 km
  cells and a lapse rate cannot see. Their small heat island comes from a few
  buildings in the 300 m circle and does not help.
- **The sea term helps the nights and slightly over-cools the coast's
  afternoons around Barcelona** (−3.2 K on the shore on summer afternoons; it
  widens the gap of the coastal stations' mean daily max by 0.1 K). In
  Girona and Tarragona the grid gives a small *positive* summer-afternoon coast
  effect (+0.9 and +0.4 K): with the Pyrenees and the Ebro valley in the box,
  the coast index and the position terms share the signal; there the sea term
  is mostly a night-time one.

---

## 8. Limits

- **The heat island's size is a European average.** α = 0.5 comes from 91
  European cities in summer, not from stations in the area; a given city may
  sit above or below. Against the Barcelona stations it falls short (§7); near a
  station the station correction (§6) makes up the difference.
- **Without stations the day stays too flat.** ERA5-Land's afternoons are
  ~1.8 K too cool and its nights ~1.3 K too warm (§7); the station correction
  (§6) fixes it only where the area has stations within 10 km (outside
  Catalonia, only AEMET's, which needs its key). Elsewhere the threshold counts
  (tropical nights, hot days) carry that bias: compare places and years with
  each other.
- **Cold-air pooling and dense cores are only seen at stations.** Valley floors
  are ~2 K colder at night than the model and Barcelona's core ~1.5 K warmer;
  the station correction carries a station's offset 1.5 km around it, not to
  the valley or core next door. Between stations the cross-validated errors of
  §7 apply.
- **Between stations, the majority's siting.** AEMET's stations are ~0.8 K
  warmer at night than XEMA's relative to the model (§7); in Catalonia, with
  three XEMA stations for each AEMET one, the correction between stations
  follows XEMA's, and warm spots on their own (a cape, a beach town) come out
  too cool until a station sees them.
- **A station is a point.** Its local offset is spread to the buildings around
  it whether they share its siting or not (a station in a park and the street
  next to it), and a faulty year at one station moves its neighbourhood (daily
  errors beyond 10 K are dropped).
- **A summer pattern, applied all year.** The excess is the summer night LST's;
  winter heat islands (heating, lower sun) may have another pattern and size.
  The daily weather factor scales its size, not its pattern.
- **The 10 m detail comes from the sharpening.** MODIS measures the night LST
  at 1 km; within a cell the 10 m pattern is the sharpening's regression on the
  overpass LST, NDVI and built fraction. The excess is as fine as that
  sharpening, and villages below 1 km get no urban correction at all.
- **The sea term is what ERA5-Land resolves.** It is learnt between 9 km cells
  and extrapolated along the coast index to the seafront; a sea breeze front
  sharper than that, or a cliff, is not captured. Its size depends on the decay
  length `L`: around Barcelona, cleaning the coastline of inland reservoirs moved
  the best `L` from 10 to 20 km and the winter-night effect on the shore from
  +0.7 to +2.1 K (the summer afternoons barely: −2.6 to −2.8 K). The dew point
  term is the least robust.
- **One coast for the whole box.** Rivers and estuaries count as sea only where
  they connect to an ERA5-Land sea cell.
- **No valley inversions** beyond what ERA5-Land contains (§2).
- **Wind, sun and rain by month, not by hour.** The monthly factors fix the
  level, not which hours are windy, cloudy or wet: ERA5-Land's clouds and
  showers are its own (its clear days are a few % too dark and its overcast
  ones far too bright at the station). A station's wind says more about its
  mast than about the street next to it.
- **Indicators are still from a model.** Use them to compare places and years
  with each other; the means and degree days are more robust than the counts
  above thresholds.

## 9. Parameters, code and tests

| Parameter (`merge` / `join_weather`) | Default | Meaning |
|---|---|---|
| `weather_elevation_correction` / `dem_dir` | on | Lapse-rate correction |
| `lapse_rate` | `"grid"` | `"grid"` (estimated) or a constant in K/km |
| `weather_sea_correction` / `census_dir`, `sea` | on | Sea correction |
| `weather_urban_correction` / `lst_rasters` | on (needs `remote_sensing_lst_fusion`) | Urban heat island |
| `uhi_alpha` | 0.5 | Air / surface heat island at night |
| `uhi_day_share` | 0.1 | Share of it while the sun is up |
| `uhi_months` | (6, 8) | Season of the night LST (reference of the weather factor) |
| `weather_station_correction` / `stations` | `"auto"` | Station correction: XEMA in Catalonia, + AEMET with `AEMET_API_KEY` (both together where both apply); `False`: off |
| `station_margin_km` | 10 km | Stations within this of the area of analysis |
| `station_local_range_m` | 1 500 m | Fading of a station's local offset (0: none) |
| `station_factors` | on (with stations) | Wind, irradiance, rain and dew point aligned to the stations by month (§6.1); a list picks the variables |
| `land` | — | Land polygons for the coastline instead of the census tracts |
| `weather_station_layer` | on | The stations used, modelled as buildings, as a `weather_stations` layer of the aggregation export (layer's values, observed, model − observed, offsets) |
| `elevation_step_m`, `coast_step`, `uhi_step_k`, `station_step_k` | 50 m, 0.1, 0.25 K, 0.25 K | Lattice steps |

| Step | Function |
|---|---|
| Heights of the grid points | `weather.grid_point_elevations` |
| Lapse rate and coast effect | `weather.estimate_gradients` (`estimate_lapse_rate`: lapse only) |
| Sea points, coastline, distance, index | `microclimate.sea_points`, `coastline`, `coast_distance`, `coast_index` |
| Night LST excess | `microclimate.night_lst_excess` |
| Daily weight | `microclimate.urban_profile` |
| Indicators of many shifted series | `weather.variant_statistics` (`apply_offsets`, `offset_humidity`) |
| Station observations | `station_correction.load_observations` (`validation.station_inventory`, `station_daily`) |
| Daily correction, variogram, kriging | `station_correction.fit_daily`, `daily_at`, `fit_variogram`, `kriging_weights` |
| Stretch, local offsets | `station_correction.stretch`, `local_offsets` |
| Monthly factors | `station_factors.fit_factors` (`model_daily`, `station_months`), `FactorField.at`, `apply_factors` |
| Corrected hourly series at points | `weather.point_weather` |
| Validation | `validation.validate_weather` (`source=`, `cv_folds=`, `cv_exclusion_m=`), `validation_summary` |
| Fusion raster paths | `remote_sensing.lst_fusion_paths` |
| End to end | `weather.join_weather` |

`tests/test_microclimate.py`: the vectorised indicators equal the one-by-one
ones, the coast effect and length are recovered on a synthetic coast, the
coastline keeps the shore and drops inland borders, the night excess finds a
synthetic city (and no city when the footprint does not warm the night), the
daily weight follows the wind, and `join_weather` warms only the buildings with
a positive excess. `tests/test_weather.py`: elevation correction and lapse
rate. `tests/test_station_correction.py`: the variogram and kriging recover a
random field, the stretch moves the daily extremes exactly, local offsets fade,
`join_weather` follows synthetic stations, ignores those outside the area and
uses one on a cape past the last grid point. `tests/test_validation.py`: both
networks scored together, with a held-out station's twin left out of its
training. `tests/test_weather_plan.py`: averaged rows are the hour ending at
the stamp (beam in every sunny hour), an older cache converted exactly, the
monthly factors recover synthetic stations' ratios and move the layer's wind,
rain and humidity, `point_weather` gives the layer's values at the point, a
coastline from a land polygon, and the LST products take the given heatwave
days.

## References

- Muñoz Sabater, J. et al. (2021). ERA5-Land: a state-of-the-art global
  reanalysis dataset for land applications. *Earth System Science Data* 13,
  4349–4383.
- Theeuwes, N. E., Steeneveld, G.-J., Ronda, R. J., Holtslag, A. A. M. (2017).
  A diagnostic equation for the daily maximum urban heat island effect for
  cities in northwestern Europe. *International Journal of Climatology* 37,
  443–454.
- Comparison of the surface and canopy-layer urban heat islands of 91 European
  cities from MODIS LST and Netatmo stations, summers 2019–2021. *IEEE Journal
  of Selected Topics in Applied Earth Observations and Remote Sensing* (2024),
  [doaj.org/article/da5e90b186df4f7d8d0f96f47e79209c](https://doaj.org/article/da5e90b186df4f7d8d0f96f47e79209c).
- Lu, Y.-C., Romps, D. M. (2022). Extending the heat index. *Journal of Applied
  Meteorology and Climatology* 61, 1367–1383.
