# 🌡️ How the land surface temperature models work

How `hypercadaster_ES` turns satellite land surface temperature (LST) into the
`rs__lst_*` columns: the season composite, the per-pixel model at the Landsat
overpass (`hc.lst_model`) and the afternoon / evening / night fusion with MODIS
(`hc.lst_fusion`).

The LST and the climate indicators depend on each other: the LST models are
driven by the ERA5-Land weather, and the night LST of the fusion gives the
weather indicators their urban heat island (§4, and
[How the weather indicators are computed](microclimate.md)).

This is the *why* document. For the columns see
[Output Data Schema](output-schema.md);
for the function signatures, [Library Structure](library-structure.md); for the
sources, [Data Sources & Coverage](data-sources-coverage.md). How the satellite
values themselves are read (cloud masks, scale factors, MODIS view times) is in
greenshadow's
[satellite_indices.md](https://github.com/BeeGroup-cimne/greenshadow/blob/master/docs/satellite_indices.md).

| Product | Time of day | Pixel | Built from | Columns |
|---|---|---|---|---|
| Season composite | Landsat overpass, clear days only | 10 m (LST from 100 m thermal) | median of the clear June–August Landsat days | `rs__lst_{year}` |
| Overpass model | ~10:40 UTC (~12:40 CEST), any day | 10 m (30 m model) | 5 years of clear Landsat days + ERA5-Land | `rs__lst_model_{season,heatwave,hottest}_{year}` |
| MODIS fusion | ~15:40, ~23:10, ~04:50 CEST, any day | 10 m (1 km model, sharpened) | 5 years of MODIS + ERA5-Land; overpass model, NDVI, cadastre | `rs__lst_{afternoon,evening,night}_{season,heatwave,hottest}_{year}` |

All three are skin temperatures of what the satellite sees (roofs, canopy,
pavement), not air temperatures. §4 is how the night one is turned into an air
temperature correction.

---

## 1. The satellite layer: NDVI and the season composite

`merge(remote_sensing_layer=True)` (`remote_sensing.join_remote_sensing`) gets
one raster per municipality from `greenshadow.satellite.get_vegetation_surface_indices`:
on a 10 m grid in the frame's CRS, scenes June–August (`DEFAULT_MONTHS`) with
scene cloud cover < 20 %, `composition="median"`.

- **NDVI** = (NIR − red) / (NIR + red) from Sentinel-2 L2A B08 and B04, per
  pixel and day, on the clear pixels of the scene classification; the median of
  the clear days.
- **LST** = Landsat 8/9 Collection 2 Level-2 surface temperature
  (`ST_B10 × 0.00341802 + 149 − 273.15` °C; USGS already corrected it for the
  atmosphere and emissivity), clear pixels by `QA_PIXEL`; the median of the
  clear days, resampled bilinearly from 30 m to 10 m.

Per building (`building_surface_indicators`):

- `rs__{ndvi,lst}_{year}`: mean of the pixels whose centre is inside the
  footprint; a footprint with no pixel centre inside takes the pixel under its
  centroid.
- `rs__{ndvi,lst}_{b}m_{year}`: mean of the valid pixels within `b` m of the
  centroid (a disk, FFT convolution); `rs__green_share_{b}m_{year}`: share of
  those pixels with NDVI ≥ 0.3.

For the grid / H3 / street aggregations, `fill_gaps` first fills pixels without
a clear observation by inverse-distance weighting (GDAL `FillNodata`) from valid
pixels within 300 m, and reports `{band}_interpolated_share`.

The composite's weakness is the reason for the models below: it is the median of
the few clear summer days, so its level depends on which days
happened to be clear, and it only knows the late-morning overpass.

---

## 2. The overpass model (`hc.lst_model`)

**Idea.** How much warmer than the air a surface runs depends on the weather
(sun, wind, humidity, the air temperature itself) and on the surface. Learn
that relation per pixel from every clear Landsat day of several years, then
apply it to the weather of every day of the season, clear or not.

### 2.1 Training data

- **LST**: every clear Landsat 8/9 observation of the training years, all
  seasons, from `greenshadow.satellite.get_lst(composition="stack")` at 30 m over
  the municipality's bounds + 300 m, scenes up to 60 % cloud cover (clouds are
  masked per pixel). Cached as `{rs_dir}/{name}_landsat_lst_{y0}-{y1}.tif`, one
  band per date, described by its UTC acquisition time. About 40 dates a year.
- **Training years**: `remote_sensing_lst_model_years` (default 5): the five
  complete years ending at the target year (or last year, if later).
- **Weather**: hourly ERA5-Land at the land cell closest to the area's centre
  (`area_weather`), the four covariates `airTemperature`, `GHI`, `windSpeed`,
  `relativeHumidity`, linearly interpolated to the minute of each acquisition
  (`covariates_at`). Each ERA5-Land row is the hour ending at its stamp, so it
  is placed at that hour's middle (stamp − 30 min) first: the air, humidity,
  wind and irradiance at an acquisition minute all describe that minute (before
  1.8 the temperatures described half an hour later and the irradiance half an
  hour earlier; the per-pixel coefficients absorbed most of that lag). One
  weather series for the whole area: what varies across the area goes into
  each pixel's coefficients.

### 2.2 The model

For pixel *p* and date *t*:

```
LST_p(t) − T_air(t) = b0_p + b1_p·z_Tair(t) + b2_p·z_GHI(t) + b3_p·z_wind(t) + b4_p·z_RH(t)
```

`z_x = (x − mean_x) / std_x`, with mean and std over the training dates, the
same for every pixel. So `b0_p` is the pixel's mean excess over the air at
average conditions, and each slope is in °C per standard deviation of its
covariate. A covariate whose std is below `MIN_STD` (GHI on a night pass) counts
as constant and drops out.

### 2.3 Fitting: ridge towards the area-wide fit

1. **Pooled fit.** Ordinary least squares over every (pixel, date) of the pixels
   with at least `min_obs` (8) observations → `β_pooled`.
2. **Per-pixel fit.** For each pixel with ≥ `min_obs` (8) clear observations:

   ```
   β_p = (DᵀD + P)⁻¹ (Dᵀy + P·β_pooled),     P = λ·diag(0, 1, 1, 1, 1),  λ = 10
   ```

   over its own dates (D = [1, z], y = LST − T_air). The intercept is free; the
   slopes are pulled towards the pooled ones with the weight of λ = 10
   observations (the z's are standardised, so λ is comparable to a count). A
   pixel with 15 clear days mostly takes the area's sensitivities to weather and
   keeps its own level; one with 150 days gets its own slopes.
3. Pixels with fewer than 8 observations get no model (NaN).
4. `lst_model_rmse` is each pixel's in-sample residual RMS.

The fit runs on sufficient statistics (DᵀD, Dᵀy, yᵀy per pixel) accumulated in
blocks of 100 000 pixels, so Lleida (~32 × 25 km at 30 m) peaks at ~5 GB.

### 2.4 Screening hazy dates

Thin cloud, haze or smoke that `QA_PIXEL` misses cools the whole scene at once.
`screen_dates` fits the model on every date, takes each date's median residual
over the area, and drops the dates more than 3 robust standard deviations
(1.4826 × MAD) from the median of those offsets. Then the model is fitted again
on the kept dates. Lleida: 20 of 286 dates dropped.

### 2.5 Prediction: the season products

For each day of the season (default June–August) of the target year, the
ERA5-Land covariates at the **overpass time of day** (the mean UTC time of day
of the training acquisitions, ~10:40 UTC) feed:

```
LST_p(day) = T_air(day) + D(day)·β_p
```

The covariates, `T_air` included, are **clipped to their training range**
first, so a day outside the weather the model saw is not extrapolated linearly.

- `lst_model_season`: mean over every day of the season.
- `lst_model_heatwave`: mean over the season's heatwave days
  (`weather.heat_stress_daily`: the days whose daylight maximum heat index and
  those of the two days before are all > 33 °C); NaN when there are none. With
  the weather layer on, the days are those of the **corrected** weather at the
  buildings' median position (`weather.point_weather`: height, sea, stations;
  `lst_model.heatwave_weather`), the days `we__heatwave_days_{year}` counts
  there; ERA5-Land's own day is too flat, and in Catalonia the station
  correction moves the hot days by weeks. The products record it
  (`heatwave_source`, `heatwave_dates` tags) and one made from ERA5-Land's days
  is made again. The fit itself keeps the open-land ERA5-Land air (a station
  stretch helped the afternoon pass but hurt the evening's in Cubells, and the
  city's warmth would feed back into the heat island the fusion gives).
- `lst_model_hottest`: the day with the warmest air at the overpass.

They are written with `lst_model_rmse` and `lst_model_n_obs` to
`{rs_dir}/{name}_{year}_m06-08_lstmodel.tif`, resampled bilinearly (n_obs
nearest) onto the 10 m grid of the satellite layer. The tags hold the training
years and dates, the dropped dates, the pooled coefficients, the hottest day
and the cross-validation.

### 2.6 Validation

`cross_validate` leaves one date out at a time, on 20 000 random pixels with at
least 9 observations, and compares the prediction for the left-out date with
two baselines:

- **composite**: the median LST of the other summer dates (what `rs__lst_{year}`
  does), scored on summer dates only;
- **offset**: `T_air` + the pixel's mean `LST − T_air` of the other dates (the
  model without weather slopes).

| Area | Dates | Summer RMSE, model | composite | offset |
|---|---|---|---|---|
| Cubells (25095), 2022–2026 | 226 | **4.1 °C** | 5.7 | 5.9 |
| Lleida (25900) | 286 (20 dropped) | **3.6 °C** | 4.9 | – |

---

## 3. Afternoon, evening and night: the MODIS fusion (`hc.lst_fusion`)

Every Landsat training day is from the same ~10:40 UTC overpass, so the
overpass model cannot see the daily cycle: the urban fabric that keeps its heat
into the night. MODIS (Terra and Aqua) sees each place up to four times a day,
but at 1 km. The fusion does time at 1 km, then space from 1 km to 10 m.

### 3.1 MODIS observations

`greenshadow.satellite.get_modis_lst_years` (greenshadow ≥ 1.4.0) gathers the
daily MOD11A1 / MYD11A1 v6.1 LST of the training years and the target year,
cached per year (`{rs_dir}/{name}_modis_lst_{year}.tif`). It keeps the pixels
produced with good or other quality and an LST error ≤ 2 K, and gives each
observation the UTC time of its median per-pixel view time (the orbits drift).
The grid is the satellite layer's extent plus one MODIS cell, at 1 km.

Three passes are modelled (`TIMES`):

| Product | Pass | Local solar time | CEST (mid-July) |
|---|---|---|---|
| `afternoon` | Aqua day | ~13:30–14:00 | ~15:40 |
| `evening` | Terra night | ~21:00–21:30 | ~23:10 |
| `night` | Aqua night | ~02:30–03:00 | ~04:50, near the daily minimum |

The Terra day pass (~11:00 solar) is not used: it is the time the overpass model
already covers, at 30 m.

### 3.2 Time, at 1 km

For each pass with ≥ 10 observations (~1 000 over five years), the model of §2
is fitted per 1 km cell, with the same screening, shrinkage and validation, on
the ERA5-Land weather at each observation's own minute. GHI is ~0 on the night
passes and drops out. The season products (season, heatwave, hottest) are
predicted at the pass's mean time of day.

| Leave-one-date-out summer RMSE | afternoon | evening | night |
|---|---|---|---|
| Lleida, model (composite of the other summer passes) | **2.9** (3.6) | **1.3** (2.6) | **1.3** (2.8) |
| Cubells | **3.4** (4.5) | **1.2** (2.8) | **1.5** (3.1) |

### 3.3 Space, 1 km → 10 m (sharpening)

TsHARP / DisTrad-style regression (`Sharpener`). Fine predictors on the 10 m grid
(`PREDICTORS`):

- `lst_overpass`: the overpass model's `lst_model_season`: what the surface
  is made of, as the day sees it;
- `ndvi`: the summer NDVI, averaged within 200 m of each pixel;
- `built_fraction`: the share of cadastral footprint within 200 m of each pixel
  (footprints rasterised by pixel centre, then the same disk mean).

NDVI and the built fraction are smoothed because a slope fitted between 1 km
cells does not hold for their 10 m detail, which thermal data do not have: in
the degrade test (below) 10 m NDVI made Lleida worse than the plain 1 km field
(3.5 vs 2.0 °C), 200 m NDVI better (1.7 vs 2.0 °C; Cubells 1.0 vs 1.3 °C).

For each 1 km product:

1. **Cells.** Each predictor is averaged per 1 km cell. A cell enters the
   regression when ≥ 80 % of it has every predictor and lies inside the
   municipality; fewer than 12 such cells → no sharpening (bilinear 1 km field).
2. **Predictor subset.** Every subset of the three predictors (including none)
   is fitted by ordinary least squares across the cells and scored by its
   leave-one-cell-out RMSE (PRESS, from the hat matrix). The smallest subset
   within 2 % of the best score wins, so a predictor only enters when it helps.
3. **Trend + residual.** With coefficients β from the chosen subset:

   ```
   fine(x) = β0 + Σ βk·predictor_k(x)  +  bilinear( y_cell − (β0 + Σ βk·mean_k(cell)) )
   ```

   The 10 m trend carries the pattern; each cell's residual, interpolated
   bilinearly, puts the 1 km level back (approximately: a bilinear surface does
   not reproduce each cell's mean exactly). Pixels missing a chosen predictor
   take the bilinear 1 km field.
4. **Mask.** The result is NaN outside the municipality (cadastral zoning):
   beyond it the built fraction would miss the neighbours' buildings. The raster
   is tagged `gap_fill=false` so the aggregation does not fill it.

In Lleida the afternoon follows the overpass LST (R² 0.81 leave-one-cell-out,
177 cells), the evening and night the built fraction (R² 0.70 and 0.52; +8–9 °C
per unit of built fraction at night). The densest 100 m cells (≥ 40 %
footprint) run 2.8 °C warmer at night than cells without buildings.

### 3.4 Validation

Stored in the tags of `{rs_dir}/{name}_{year}_m06-08_lstfusion.tif`: per time
of day the pass, its UTC and local time, the 1 km leave-one-date-out scores
(§3.2), and each product's sharpening (cells, predictors, coefficients,
leave-one-cell-out RMSE and R²). Plus a **day-time degrade test**: the 10 m
overpass LST is averaged to 1 km, sharpened back with NDVI and the built
fraction only, and compared with its own 10 m values against the plain bilinear
1 km field. There is no 10 m truth at night: the night maps rest on the 1 km
relation with the built fraction holding at finer scale.

---

## 4. From the LST to the weather indicators

The three products are linked to each other and to the climate layer:

```
ERA5-Land hourly (one point per area, raw)
   │  covariates at each acquisition minute
   ▼
Landsat, 5 years ──► overpass model (§2) ──► lst_model_season ─┐ fine predictor
MODIS, 5 years ────► 1 km pass models (§3.2) ──────────────────┼─► sharpening (§3.3)
NDVI (200 m), cadastral built fraction (200 m) ────────────────┘        │
                                                                        ▼
                                          lst_{afternoon,evening,night}_* at 10 m
                                                                        │ lst_night_season
                                                                        ▼
                     microclimate.night_lst_excess: night LST over the same place
                     without buildings (100 m regression on footprint share, NDVI,
                     height, coast index, trend)  ──►  rs__lst_night_excess
                                                                        │ × 0.5, ≥ 0
                                                                        ▼
                     night air heat island × daily weather factor (Theeuwes 2017)
                                                                        │
                                                                        ▼
                     weather.join_weather: every ERA5-Land point moved to the
                     building (+ elevation, + sea) ──► we__* indicators,
                     we__urban_heat_island_night_{year}
```

**Weather → LST.** Both models learn how much warmer than the air each surface
runs, given the ERA5-Land air temperature, sun, wind and humidity at the
acquisition minute (§2.1). The `heatwave` products use the weather layer's own
heatwave definition (`weather.heat_stress_daily`) on the corrected weather at
the buildings' median position, so they average the days the layer counts
(§2.5). The fit's weather is the raw ERA5-Land point nearest the area's
centre, **not** the corrected one of the climate layer (§5): what changes
across the area is in each pixel's coefficients.

**Overpass model → fusion.** `lst_model_season` is one of the fine predictors of
the sharpening (§3.3): the day-time thermal fabric of the surface, at 30 m.
In Lleida it carries the afternoon map; the night maps follow the built
fraction.

**Night LST → air.** ERA5-Land has no towns, so its air is that of open land.
Of the three products only the **night** one is used for the air, because at
night the surface and the air are coupled and the heat island is nocturnal; by
day the surface runs far hotter than the air (sunlit roofs, dry fields) and
says little about it. `microclimate.night_lst_excess` turns `lst_night_season`
into each building's excess over a no-buildings counterfactual at the same
place, height and distance to the sea; half of it (the European night ratio of
air to surface heat island, 0.47 / 0.90 °C) is the air's heat island, scaled
day by day by the weather and added to the hourly ERA5-Land series before the
degree days and heat-stress counts are computed. All of it is in
[How the weather indicators are computed](microclimate.md#4-the-city-urban-heat-island-from-the-night-lst).

**What that implies.**

- The air heat island is only as fine as the sharpening: MODIS measures 1 km,
  the 10 m pattern within a cell is the sharpening's regression. Villages
  below that size show no urban signal and get no correction.
- The night LST is a **summer** mean (the season of the satellite layer); the
  same spatial pattern is used all year, its size scaled by each day's weather.
- `merge()` joins the weather **after** the satellite layer for this, and a
  bounding box joins it once, after the box's satellite raster
  (`examples/buildings_without_inference_and_satellite_data_aggregated_from_boundary_box.py`).
- Without `remote_sensing_lst_fusion`, the weather indicators keep only the
  elevation and sea corrections.

---

## 5. Limits

- **One weather point per area.** The covariates come from the ERA5-Land cell
  nearest the area's centre, without the elevation correction of the weather
  layer. Differences across the area are absorbed by each pixel's coefficients,
  not by the weather.
- **No extrapolation beyond the training weather.** Covariates, `T_air`
  included, are clipped to their training range: a day hotter than any training
  acquisition is predicted at the hottest training conditions, so a record
  heatwave is underestimated.
- **Trained on clear skies, applied to every day.** The training days are clear
  at the pixel; cloudy days are predicted through their lower GHI, within the
  training range, but such conditions are thinly represented.
- **GHI time stamp, to check.** ERA5-Land's radiation at a stamp *T* is the
  mean of the hour ending at *T*; interpolated linearly at the overpass minute
  it describes ~30 min earlier. The lag is the same on every date, so the
  slopes mostly absorb it, but it has not been tested.
- **Light leakage in the validation.** The standardisation, the pooled prior and
  the date screening use every date, the held-out one included; the per-pixel
  fit does not. The scores are slightly optimistic.
- **Pass time of day.** The arithmetic mean of the UTC times of day; right as
  long as a pass does not straddle 00:00 UTC (true in Spain: Aqua night ≈
  02:50 UTC).
- **Emissivity and resolution are the products'.** Landsat's ASTER GED and
  MODIS's land-cover emissivities do not know recent buildings; Landsat's
  thermal pixel is 100 m and MODIS's 1 km, so no 10 m value is a thermal
  measurement.

## 6. Code and tests

| Step | Function |
|---|---|
| Landsat training stack | `lst_model.landsat_lst_stack` |
| ERA5-Land at the acquisitions | `lst_model.area_weather`, `covariates_at` |
| Fit, screening, prediction | `fit_pixel_model`, `screen_dates`, `predict` |
| Season products, validation | `season_products`, `cross_validate` |
| End to end, overpass model | `lst_model.lst_model_for_area` |
| MODIS stack | `lst_fusion.modis_stack` |
| 1 km pass models | `lst_fusion.pass_models` |
| Sharpening, degrade test | `lst_fusion.Sharpener`, `built_fraction` |
| End to end, fusion | `lst_fusion.lst_fusion_for_area` |
| Night LST excess (→ weather) | `microclimate.night_lst_excess` |

`tests/test_lst_model.py` (coefficients recovered on synthetic data, shrinkage
and `min_obs`, covariate clipping, cross-validation beating the baselines,
hazy-date screening, block-wise fit equal to the whole) and
`tests/test_lst_fusion.py` (sharpening recovers a known fine field,
uninformative predictors leave the 1 km field, area mask and `min_cells`,
built fraction, constant GHI at night, the greenshadow ≥ 1.4 gatherer).
