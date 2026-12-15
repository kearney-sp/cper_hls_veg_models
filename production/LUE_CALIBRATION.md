# LUE production model at CPER: calibration, RAP cover, and lessons learned

*Status as of 2026-12-15. Branch `utilization_poc`.*

We reimplemented the Rangeland Analysis Platform (RAP) production model on our own daily HLS NDVI. The aim is for production and standing biomass to come from the same NDVI, which removes the mismatch between RAP and HLS in the utilization estimates. We then calibrated the model to caged clip biomass at CPER.

RAP's production chain, which the model follows:

1. MOD17-Landsat GPP and NPP (Robinson et al. 2018).
2. NDVI unmixing to plant functional types (Robinson et al. 2019).
3. Conversion from NPP to biomass (Jones et al. 2021).

Code and notebooks:

| What | Where |
|---|---|
| Model | [`lue_npp.py`](lue_npp.py) |
| Calibration | [`lue_calibrate.py`](lue_calibrate.py) |
| Earth Engine extracts | [`ee_lue_extracts.py`](ee_lue_extracts.py) |
| Flux tower comparison | [`flux_tower.py`](flux_tower.py) |
| Download inputs | [`../utilization/08_download_lue_inputs.ipynb`](../utilization/08_download_lue_inputs.ipynb) |
| RAP-faithful run (`lue16`) | [`../utilization/09_lue_production.ipynb`](../utilization/09_lue_production.ipynb) |
| Calibrated run (`lue16cal`) | [`../utilization/10_lue_cper_calibrated.ipynb`](../utilization/10_lue_cper_calibrated.ipynb) |

## 1. How RAP cover data was used

RAP cover entered the work in three places. **The calibrated model used for utilization does not use it.**

### 1a. The RAP-faithful partitioned run (notebooks 08–09, output `lue16`)

This is the only run that uses cover the way RAP does.

**Download.** [`rap_funcs.download_rap_cover_year`](../utilization/rap_funcs.py) pulls the annual RAP v3 cover image (`projects/rap-data-365417/assets/vegetation-cover-v3`). It takes all six bands:

- AFG, annual forbs and grasses
- PFG, perennial forbs and grasses
- SHR, shrubs
- TRE, trees
- BGR, bare ground
- LTR, litter

It divides the bands by 100 and resamples them nearest-neighbour onto the HLS temporal-zarr grid. RAP's `gridmet-MAT` comes the same way. MAT has to come from RAP's own asset because it can't be rebuilt from gridMET: RAP's MAT is 1.5–1.8 °C warmer at CPER.

**Endmember fit** (`fit_endmembers`), once per year over all of CPER:

- For each plant type, draw 100 random pixels above that type's 90th-percentile cover.
- Ridge-regress daily pixel NDVI on the six cover fractions, with no intercept and λ = 0.1.
- The result is a daily NDVI curve for each plant type.

**Pixel adjustment** (`adjust_to_pixel`). Every plant type's NDVI is scaled by pixel NDVI ÷ cover-weighted estimate. The cover-weighted mix then reproduces the observed pixel NDVI.

**Production.** MOD17-Landsat runs on each productive type's NDVI:

- AFG and PFG use the grassland parameters (GR_L30).
- SHR uses the shrubland parameters (SH_L30).

Each type's NPP is multiplied by its cover, and the results are summed.

### 1b. Diagnosing the 2023–25 divergence

The `pasture_composites` extract in [`ee_lue_extracts.py`](ee_lue_extracts.py) produces pasture-mean RAP cover alongside Landsat 8/9 NDVI composites. The output is `data/training/lue/cper_pasture_landsat_rapcover_2015_2025.csv`.

It showed that RAP's cover maps capture a real shift in plant community after the 2022 drought:

- Russian thistle replaced blue grama in several pastures.
- October 2023 VOR hits track RAP annual-grass cover (r 0.79) and perennial-grass cover (r 0.71).

### 1c. The calibrated model (notebook 10, output `lue16cal`)

The calibrated model treats every pixel as pure grassland and uses no cover. RAP uses cover to strip non-herbaceous background out of NDVI. Here a per-pixel, per-year NDVI floor does that job instead (section 2).

### How our use of cover differs from RAP's production

| | RAP production | Ours (RAP-faithful run) |
|---|---|---|
| NDVI | 16-day gap-filled Landsat composites, interpolated to daily | Daily smoothed HLS (L30 + S30) |
| Cover vs NDVI | Both from the same Landsat pixels | RAP cover resampled onto the HLS grid. Cover and NDVI come from different sensors and processing, and may be slightly misregistered |
| Endmember sampling | Sample points across the EPA Level IV ecoregion, weighted by distance | One regression per date over CPER only, unweighted |
| Ridge λ | Not published | 0.1 (Earth Engine's default; unverified) |
| Biome parameters per plant type | Not stated beyond "biome-specific" | AFG/PFG use grassland, SHR uses shrubland, trees dropped. This is our reading of the paper |
| Conversion constants | Paper text prints 0.129 and 0.475 | 0.0129 and 0.47, which reproduce the RAP API within 0.1%. RAP's MAT asset used directly |
| Negative NPP | Never negative in RAP's outputs | Clipped to 0 each day, which matches RAP's outputs |

### Results of the RAP-faithful run against RAP

These are pixel-level means for 2015–2025.

**Unpartitioned (pure grassland).** The core model reproduces RAP:

- Production is 0.99–1.21× RAP.
- GPP is 0.99–1.20× Robinson's published Landsat GPP (`UMT/NTSG/v2/LANDSAT/GPP`), with 16-day r = 0.98.

**Partitioned with RAP cover.** The level is too low:

- Production is only 0.54–0.96× RAP, lowest in 2022–2025 (2024: 0.54).
- Our annual-grass share is higher than RAP's (2024: 0.28 vs 0.12).

**Spatial pattern.** The partitioned run does follow RAP's pattern after 2022. Its pixel r with RAP is 0.78–0.91 in 2023–25, against 0.27–0.34 for pure grassland. So the cover maps carry the community-shift signal.

**Open question.** Why the partitioned level is low has not been diagnosed. The likely causes are:

- the endmember fit drawing only on CPER;
- fitting HLS NDVI against cover derived from Landsat.

## 2. Calibration method (notebook 10, [`lue_calibrate.py`](lue_calibrate.py))

### Target

The target is caged CARM/AGM clip totals: AG + BOBU + C3PG + FORB + WSPG, in kg/ha.

- All plot-years count, because the clips are caged.
- The zarr fit uses 760 plot-years from 2015–2022.
- Each clip is compared with modelled production summed from Jan 1 to its clip date.

### Model

MOD17-Landsat, run as pure grassland:

- gridMET weather, interpolated bilinearly, with PAR = 0.45 × shortwave.
- Daytime temperature and VPD calculated as in Robinson et al. (2018), using 3DEP elevation.
- Respiration at the Robinson (2018) grassland values.
- RAP MAT for the conversion to biomass.
- Daily NPP clipped at 0.

LUEmax also absorbs fANPP and the carbon fraction. These can't be separated because MAT barely varies across CPER.

### Model selection

1. Each candidate parameter set is scored by leave-one-year-out cross-validation (CV). Plot-level CV would be optimistic, because the year-to-year signal rests on only 8–9 years.
2. The chosen set is the one with the fewest parameters within 1% of the best RMSE.
3. That set is refitted on all years.

### NDVI floor (`early_cummin`, `lue_npp.ndvi_baseline`)

The floor is set per pixel and per year:

- **Background.** The Jan–Mar median NDVI of each pixel.
- **Cap.** From April on, the background is capped by the running minimum of NDVI. A background that disappears mid-season is then not read as growth; the standing dead thistle had blown away by summer 2024.
- **FPAR.** FPAR starts at background + a fitted offset.

The method uses only past days, so it also works within the current season.

### Leave-one-year-out CV results

| Fit set | Plot RMSE (kg/ha) | Plot R² | Year RMSE |
|---|---|---|---|
| RAP's own production at the plots | 493 (bias −165) | 0.29 | 324 |
| RAP, rescaled | 469 | 0.36 | 290 |
| RAP-faithful model | 498 | 0.28 | 323 |
| Earlier iAPAR regression | 421 | 0.48 | 230 |
| LUEmax only | 498 | 0.28 | 326 |
| + fixed NDVI floor | 455 | 0.40 | 286 |
| + VPD off | 431 | 0.46 | 253 |
| + Tmin top | 420 | 0.49 | 241 |
| All weather ramps free | 464 | 0.38 | 316 |
| **Per-pixel floor, VPD off (`base_novpd`, selected)** | **394** | **0.55** | **189** |

The selected parameters are LUEmax 0.00153 (Robinson's grassland value is 0.00091) and an NDVI offset of 0.031. The record is in `utilization/outputs/cper_lue_calibration_zarr.json`.

## 3. What we learned

**1. The NDVI floor matters most.**

- Robinson's NDVI floor of 0.03 turns dormant CPER vegetation (NDVI around 0.19) into production.
- Raising the floor gave the largest single gain.
- Making it per-pixel and per-year gave the next gain. It also fixed the 2023–25 problem: 2024 correlation with Landsat greenness above dormant rose from 0.29 to 0.86.

**2. The VPD scalar double-counts drought at CPER.**

- NDVI already carries the drought signal, so switching VPD off improves the clip fit.
- The flux tower agrees only partly. Its best fit wants a VPD ramp, but that ramp hurts the clips (CV RMSE 431).

**3. Freeing all the weather parameters overfits.** Its CV RMSE of 464 is worse than fitting LUEmax and the floor alone.

**4. The calibrated model varies much more from year to year than RAP.**

- Pasture means run from 385 kg/ha (2024) to 2986 kg/ha (2023). RAP runs from 967 to 1724.
- The 2023 clips (about 2500 kg/ha) support the calibrated level.
- The NEON flux tower (US-xCP) also supports the wider range: 8-day slope 1.12 for the calibrated model, against 0.59 for the RAP-faithful parameters.

**5. The spatial pattern is better.**

- Across pastures, the calibrated model correlates more strongly than RAP with independent Landsat greenness above dormant, in every year from 2015–2025.
- Within a year, its spread across pastures matches the clips' scale: slope 0.99, against 1.79 for RAP.

**6. Spring timing is the known weakness.** The clips only constrain the total at the August clip date. The symptoms:

- The model gives 29% of the tower's Apr 1–May 15 GPP and 1.8× the tower in Aug–Sep.
- In utilization this shows up as negative April–May removal on 62–87% of pasture-days.

Fixes tried, none adopted:

- A decay term improves CV RMSE to 375–386, but the clips can't pin down its rate.
- Fitting the shape to the tower and the level to the clips gave only a modest gain (391 vs 397).
- SMAP soil moisture did not help.

All of these stay within the project's design constraints: inputs available over broad areas, no dependence on exclosures, and no calibration to HLS standing biomass, which would be circular.

**7. Effect on utilization (`lue16cal` vs RAP).**

Better with `lue16cal`:

- More stable background loss in exclosures (SD 6 vs 13 points).
- Almost no negative removal from July on.
- A larger contrast between grazed areas and exclosures.
- Better correlation of end-of-deployment utilization with GPS grazing (about +0.08).

Worse with `lue16cal`:

- Spring.
- Agreement with stocking rate (Spearman 0.21 vs 0.35).
- Late-season GPS correlations.

### Caveat

The calibrated model drops RAP's split between annual and perennial grass. If that split matters later, for example in cheatgrass or Russian thistle pastures, the partitioned path would need its level gap fixed first.

## References

- Robinson, N.P., et al. 2018. Terrestrial primary production for the conterminous United States derived from Landsat 30 m and MODIS 250 m. *Remote Sensing in Ecology and Conservation* 4:264–280.
- Robinson, N.P., et al. 2019. Rangeland productivity partitioned to sub-pixel plant functional types. *Remote Sensing* 11:1427.
- Jones, M.O., et al. 2021. Annual and 16-day rangeland production estimates for the western United States. *Rangeland Ecology & Management* 77:112–117.
- Running, S.W., and M. Zhao. 2021. MOD17 C6.1 User's Guide.
