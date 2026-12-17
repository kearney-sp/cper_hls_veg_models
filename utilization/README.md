# Utilization proof of concept (CPER, 2015–2025)

This proof of concept estimates daily forage utilization at 30 m and per pasture. It combines the CPER HLS standing-biomass model (daily, kg/ha, from the hls_nrt temporal zarr stores) with RAP 16-day herbaceous production.

## Method

For each pixel and year, with `t` from SOS onward:

| quantity | definition |
|---|---|
| `SOS` | start of season from daily smoothed NDVI (`calc_sos`, ported from `production/ndvi_smooth_and_sos.ipynb`) |
| `base_bm` | mean standing biomass over SOS ± 7 days: last year's residual |
| `cumP(t)` | RAP production smoothed to daily and summed from SOS to t |
| `avail(t)` | `base_bm + cumP(t)`: total available forage |
| `removal(t)` | `avail(t) − B(t)`, which equals `cumP − (B − base_bm)` |
| **`util_total`** | `100 · removal / avail` (primary) |
| `util_cyp` | `100 · removal / cumP`: current-year production only, masked where `cumP < 50 kg/ha` |

Other details:

- **Smoothing RAP to daily.** Monotone PCHIP is fitted through RAP's cumulative production at period boundaries, then differenced. Each 16-day total is kept exactly and daily values are never negative.
- **Pasture scale.** Utilization is a ratio of means (`mean(removal) / mean(avail)`), not a mean of pixel percentages.
- **SOS quality.** Pixels where `calc_sos` fails, or whose SOS is more than 30 days from the pasture median, take the pasture median (`sos_flag`).
- **Background loss.** `util_total` is not zero in ungrazed areas. It picks up loss of last year's residual (weathering, decomposition, wildlife) plus any mismatch in scale between RAP and HLS. Exclosures and rested pastures give a background curve for this. `util_grazing = util_total − util_total(exclosures)` is the part attributable to grazing.
- **Exclosures.** These are the interior rings (holes) of the "w_exclosures" pasture shapefiles. Holes that overlap other named pastures are dropped.

## Run order (SCINet Atlas)

| notebook | env | output |
|---|---|---|
| `01_download_rap_16day.ipynb` | `hls_nrt_gee_env` | `$UTIL_ROOT/rap16/cper_rap_prod16_{yr}.nc` |
| `02_sos_base_bm.ipynb` | `hls_nrt_env` | `$UTIL_ROOT/cper_sos_base_bm_2015_2025.nc` |
| `03_utilization_daily.ipynb` | `hls_nrt_env` | `$UTIL_ROOT/daily/cper_util_{yr}.zarr` (date, y, x; EPSG:5070). With `prod_source` other than `'rap16'`, it writes `$UTIL_ROOT/daily_{prod_source}/` instead (see *Production source* below). |
| `04_pasture_summaries.ipynb` | `hls_nrt_env` | `outputs/cper_pasture_utilization_2015_2025.csv` |
| `05_validation.ipynb` | `hls_nrt_env` | figures and tables (reference loss, scale check, timing, stocking, LTGI ranking) |
| `06_carm_trm_evenness.ipynb` | `hls_nrt_env` | `outputs/cper_carm_trm_evenness_2015_2023.csv`, `..._stats_2015_2023.csv`, `outputs/figs/carm_trm_evenness/` (Camargo evenness of biomass, production and utilization, CARM vs TRM) |
| `07_gps_grazing_vs_util.ipynb` | `hls_nrt_env` | `outputs/cper_gps_grazing_vs_util_2016_2018.csv`, `..._stats_2016_2018.csv`, `..._compare_2016_2018.csv`, `outputs/figs/gps_grazing_vs_util/` (GPS-collar grazing time in TRM pastures 2016–2018 vs Δremoval by week, collar deployment and season, and cumulative grazing vs utilization at the end of each deployment; paired comparison with standing biomass alone) |
| `08_download_lue_inputs.ipynb` | `hls_nrt_gee_env` | `$UTIL_ROOT/lue_inputs/`: RAP v3 cover (AFG, PFG, SHR, TRE, BGR, LTR) and RAP `gridmet-MAT` per year, 3DEP elevation, and UMT Landsat 16-day GPP (≤2021, diagnostic only). All are on the HLS grid. |
| `09_lue_production.ipynb` | `hls_nrt_env` | `$UTIL_ROOT/lue16/cper_lue_prod16_{yr}.nc` (16-day herbaceous production from our own HLS NDVI using RAP's method; `her` partitioned, `her_pure` with no unmixing), `outputs/cper_lue_vs_rap_*.csv`, `outputs/figs/lue_vs_rap/` |
| `10_lue_cper_calibrated.ipynb` | `hls_nrt_env` | Calibrates the production model to the caged CARM clips, with model choice by leave-one-year-out CV. Writes `outputs/cper_lue_calibration_{ndvi_source}.json` and `outputs/cper_lue_cal_cv_*.csv`, then runs the calibrated model per pixel to `$UTIL_ROOT/lue16cal/cper_lue_cal_prod16_{yr}.nc` (`her`, kg/ha per 16-day period). Also writes `outputs/figs/lue_cper_cal/`. Run with `ndvi_source = 'zarr'` on Atlas, after 08 and 09. |

Paths:

- `UTIL_ROOT` defaults to `/90daydata/cper_neon_aop/utilization`, which is scratch storage.
- Outputs are also copied to `UTIL_PERSIST` (`/project/cper_neon_aop/utilization`).
- Inputs are read from `$HLS_NRT_ROOT/zarr/cper/` (temporal stores and woody mask).

Production source (`prod_source`):

- Notebooks 03–07 each have a `prod_source` parameter. It can be `'rap16'` (default, RAP), `'lue16cal'` (CPER-calibrated, notebook 10) or `'lue16'` (RAP-faithful, notebook 09).
- Notebook 03 reads production from `uf.prod16_path(yr, prod_source)` and skips any year whose file is missing. It records `prod_source` and `prod_file` in the zarr attrs.
- With `'rap16'`, every path is unchanged. With any other source, the daily zarrs go to `daily_{prod_source}/`, and the CSVs and figure folders from 04–07 get a `_{prod_source}` suffix (for example `outputs/cper_pasture_utilization_2015_2025_lue16cal.csv`). The RAP and alternative runs can therefore sit side by side.
- To run the calibrated version, set `prod_source = 'lue16cal'` in 03 and run it, then set the same value in 04, 05, 06 and 07 and run them in order. `lue16cal` has only `her`, which is all that 03 uses.

Shared code:

- `util_funcs.py`: SOS, base biomass, RAP smoothing, utilization, pasture and exclosure masks, grazing records.
- `rap_funcs.py`: Earth Engine downloads (RAP 16-day NPP, RAP cover, RAP MAT, 3DEP elevation, UMT GPP), NPP→biomass conversion, and the RAP API client.
- `../production/lue_npp.py`: our reimplementation of RAP production. It covers Robinson 2019 NDVI unmixing, MOD17-Landsat (Robinson 2018 parameters and SI equations), gridMET loading, and aggregation to RAP's 16-day periods. Tests: `python test_lue_npp.py` from `production/`.
- `../production/lue_calibrate.py`: CPER calibration of that model (plot-year assembly, nested fit sets, leave-one-year-out CV, RAP and iAPAR baselines, plot-polygon means from grids). Its inputs are in `data/training/lue/`: plot elevation and RAP MAT, gridMET 2014–2022, RAP 16-day production per plot, and Landsat NDVI and RAP cover by pasture. All were built with `production/ee_lue_extracts.py` (Earth Engine). Tests: `python test_lue_calibrate.py`.
- `evenness_funcs.py`: CARM/TRM blocks and comparison dates, Camargo evenness, paired CARM vs TRM tests, block maps.
- `gps_funcs.py`: GPS grazing windows (deployment spans, missing-week rule), GPS UTM grid, block means, within-pasture correlations and their summary across pasture-years.
- `ltgi_herdout_pixels.py`: run on Atlas from this folder after 03–04 (`python ltgi_herdout_pixels.py [--source lue16cal rap16] [--kind box|violin]`). It covers the LTGI pastures (23W light, 15E moderate, 23E heavy) for 2015–2024, with herd-out dates from the LTGI stocking table. All three pastures are compared on one date per year, the latest herd-out. That is the herd-out date every year except 2022, when 23E came off on June 16 and all three are evaluated on July 31 (starred and footnoted in the figures).
  - Pixel scale: every rangeland pixel on that date, written to `outputs/cper_ltgi_herdout_pixels_2015_2024{suffix}.csv.gz`. Their distribution by year is plotted to `outputs/figs/ltgi_herdout{suffix}/`, with the pasture-scale value and the exclosure background on the same day.
  - Pasture scale: one figure each for utilization (ratio of means), production since SOS, HLS standing biomass and removal since SOS (`ltgi_herdout_pasture_{var}.png`). Each shows the pasture value with ±1 SD across pixels, the pooled exclosure value on the same day, and a box of the annual values. There is one row per production source, except biomass, which does not depend on it. Written to `outputs/cper_ltgi_herdout_pasture_2015_2024.csv` and `outputs/figs/ltgi_herdout_pasture_scale/`.
    - Values come from the notebook 04 CSVs. The SD bars for the kg/ha variables come from the pixel CSVs, so `--pasture-only` (no daily zarrs) uses the pixel CSVs from an earlier run and leaves out bars they don't cover.
  - Stocking response (`outputs/cper_ltgi_stocking_response_2015_2024.csv`): does a metric follow grazing pressure within a pasture? Each metric is oriented so that positive means more grazing, then fitted as `metric ~ C(Year) + C(Pasture) + steer_days_ha` on pasture-years (pixels are not replicates). The pasture effects absorb the fixed differences between the three pastures, including the long-term-grazing legacy that already ranks biomass at herd-in. Reported: OLS t and p, the partial correlation, a permutation p (stocking shuffled across years within each pasture), and a year-block bootstrap of the partial correlation and of its difference from raw standing biomass. Production since SOS is a negative control. Biomass relative to the exclosures is a reference that needs exclosures. With only 10 years, the permutation p is more reliable than the bootstrap intervals.
- `prep_gps_grazing.py`: run locally (the source CSVs are on the E: backup drive). Averages weekly grazing time across collared animals and writes `data/ground/grazing/gps_grazing_time_weekly_2016_2018.csv.gz`, which notebook 07 reads.
- `test_util_funcs.py`, `test_evenness_funcs.py`, `test_gps_funcs.py`: run `python test_util_funcs.py` (and the others) from this folder.

## Known caveats and things to verify on the first run

- **RAP conversion.** NPP→biomass uses RAP's published constants (`rap_funcs.py`). Check them against RAP's current conversion script and the cross-check against the `production16dayV3` API in notebook 01. Notebook 01 also has a fallback that applies a per-year factor derived from the API.
- **16-day period dates.** These come from the Earth Engine `system:time_start` / `system:time_end`. Confirm them against the API's `doy` labels in notebook 01.
- **RAP 2025.** This year may come from the provisional asset (`rap_provisional` attribute in the outputs).
- **Grazing records.** CARM/TRM records run 2013–2023 and LTGI records 2000–2024, so 2024–2025 can only be checked partially.
- **Negative removal** (`neg_flag`) is kept as-is, not clipped. It flags places and dates where HLS biomass exceeds `base_bm + cumP`, which is a sign of a scale mismatch between RAP and HLS.
- **What `removal` includes.** It is all disappearance: grazing intake, trampling, prairie dogs and insects, as well as residual loss. Expected intake from stocking (notebook 05) is therefore a lower bound.
- **Our own production (notebooks 08–09).** `lue16` files use the same variables and 16-day periods as `rap16` (`afg`, `pfg`, `her`, kg/ha per period). To drive utilization with them, set `prod_source = 'lue16'` in notebooks 03–07. Points to check:
  - MAT comes from RAP's `gridmet-MAT` asset. We could not reproduce it from gridMET: our values run about 1.5–2 °C low, which would lower AGB by about 10%. Notebook 09 falls back to gridMET and sets `mat_source` when the asset is missing.
  - In the pasture-scale smoke test, pure-grassland production matched RAP to within 0.98–1.08. The partitioned (RAP-method) version was 0.73–0.95. Notebook 09 reports both. The partitioned result depends on how well the HLS NDVI unmixes against RAP cover; check `endmember_ndvi`.
  - The notebook 08 kernel on Atlas may be named `hls_nrt_ee_env` rather than `hls_nrt_gee_env`.
- **CPER-calibrated production (notebook 10).** `lue16cal` has the same period layout as `rap16`, but only `her`. To drive utilization with it, set `prod_source = 'lue16cal'` in notebooks 03–07.
  - **Current model (`base_novpd`, chosen 2026-12-14).** Two fitted parameters: LUEmax 0.0015 and an NDVI offset of 0.029. VPD limitation is off. The FPAR floor is set per pixel and year, as the `early_cummin` NDVI background plus the offset. That background is the Jan–Mar median NDVI, capped from April on by the lowest NDVI seen since then.
    - Fit on the plot CSV NDVI (852 caged plot-years, 2014–2022), leave-one-year-out plot RMSE is 397 kg/ha (r 0.74), and year means reach r 0.91 (RMSE 179).
    - For comparison: RAP 495 (bias −173, year r 0.90), the RAP-faithful model 497, the iAPAR regression 432, and the earlier fixed-floor fit 419.
    - The fixed-floor fit on zarr NDVI on Atlas (2015–2022) matched the CSV fit, and zarr and CSV NDVI agree for 2015–2022. The Atlas rerun with the baseline (zarr NDVI, 760 plot-years, 2015–2022) chose `base_novpd` again: LUEmax 0.00153 and offset 0.031. Its CV RMSE is 394 (r 0.75, year r 0.91), against 493 for RAP. The map at the plots reproduces the in-sample fit (RMSE 370 vs 371).
  - **Why the baseline.** RAP diverges from our NDVI in 2023–2025 because its cover maps capture a real change in plant community after the 2022 drought. October 2023 CARM VOR hits track RAP's annual cover (r 0.79) and perennial cover (r 0.71), and Russian thistle replaced blue grama in 21N, 22E, 28N, CN and 22W.
    - Those pastures had a raised dormant NDVI from standing dead thistle and litter. A fixed floor read it as growth, so the 2024 pattern was lost (r 0.24 with Landsat greenness above dormant).
    - With the baseline, a model driven by Landsat pasture NDVI recovers that pattern (r 0.89) and fits the clips better.
    - The capped (`early_cummin`) variant handles backgrounds that disappear mid-season, such as thistle blown away by summer 2024.
    - Evidence: `data/training/lue/cper_pasture_landsat_rapcover_2015_2025.csv` and `cper_pasture_landsat_scenes_2015_2025.csv`, built with `production/ee_lue_extracts.py`.
  - **Level vs RAP.** The calibrated model keeps the range between wet and dry years that RAP compresses. The 2023 VOR-calibration clips (about 2200–2500 kg/ha) support the calibrated level (about 2600) over RAP (about 1600). The 2024 CPER mean is low (about 330 kg/ha by the Landsat proxy). That is consistent with 2024 NDVI matching 2022, when the clips averaged 363.
  - **Late-season growth is unchecked.** Clips are taken in early August, so growth after that is not constrained. That matters for utilization late in the season.
  - **It estimates standing crop, not gross production.** The August clips measure current-year biomass still standing in August. Early growth that has senesced, shattered or decayed by then, such as cheatgrass, is partly missing from them.
    - The calibration therefore credits little spring greenness. In plots with the most annual grass the model over-predicts the clips (+103 kg/ha in the top quartile of annual-grass share), and in plots with the least it under-predicts (−110).
    - `lue16cal` is best read as "production still standing in August". That pairs naturally with HLS standing biomass.
    - A decay term (August standing crop = daily production decayed by a daily rate *k*) fits the clips better and removes the annual-grass bias. But the clips alone cannot determine *k*. Fitted freely, it implies gross production about three times the August standing crop, so it was not adopted.
  - **Spring utilization is unreliable.** By May 15 the calibrated model has produced about 70 kg/ha, while HLS biomass has gained about 200 kg/ha since start of season. This is true both in exclosures and in pastures before the herds arrive. RAP is in between at about 150.
    - In the `lue16cal` run, removal is therefore negative on 62% of pasture-days in April and 87% in May (RAP: 34% and 67%). From July on it is almost never negative.
    - It is not known which side is wrong. HLS biomass may also be off in spring, and there is no spring standing-biomass data to check against.
    - Give less weight to utilization before about June. End-of-deployment and end-of-season values are more reliable.
    - We do not calibrate production to HLS biomass or exclosures. That would be circular for utilization, and exclosures do not exist across the wider region.
    - The diagnosis ruled out NDVI smoothing, the Jan–Mar baseline (prior-fall NDVI is always higher) and respiration (about 10%) as causes. The lag comes from the NDVI offset and the low-temperature limit, which the August clips favour.
  - **Flux-tower check (`production/flux_tower.py`, NEON tower US-xCP in 23W, May 2021–2024).** This compares model GPP with tower GPP, without reference to HLS biomass. NDVI here is HLS within 250 m of the tower from Earth Engine, a proxy for our HLS product.
    - The calibrated model matches the tower's range between years: 8-day slope 1.12 and r 0.92, at about 1.2× the tower mean, which is within the spread between the two GPP partitioning methods.
    - RAP's GR_L30 parameters compress that range (slope 0.59). In the 2022 drought they give 271 g C m⁻², against 76 at the tower. This is independent support for the per-pixel baseline.
    - The calibrated season is late at both ends. It produces 29% of the tower's Apr 1–May 15 GPP, so the spring lag is real, though some early GPP may go below ground. It also runs 1.8× the tower in Aug–Sep, after tower GPP has collapsed.
    - Refitting the shape to the tower favours a steep VPD ramp (about 2.2–2.85 kPa) and a near-zero offset. That brings spring to 0.44 and Aug–Sep to 1.35 of the tower. The rest of the gap is NDVI itself: it lags photosynthesis in spring and stays green after it stops in late summer.
    - **Two-stage test (`flux_tower.two_stage`): shape from the tower, LUEmax refit to the clips.**
      - The tower's offset-only shape (offset 0.021) gives clip LOYO RMSE 391, against 397 for the clip-only fit, and year RMSE 165 against 179: a modest gain.
      - Adding the tower's VPD ramp hurts the clips (LOYO 431): it penalises warm productive years such as 2019 and 2021. So the tower and the clips disagree about VPD.
      - The clip-fitted LUEmax is 1.21–1.25× the tower-fitted one for every shape. The gap is stable, which is consistent with caged clips against a lightly grazed tower footprint.
      - Not adopted for the maps: it rests on one tower.
    - **SMAP soil-moisture stress (tested 2026-12-14, not adopted).** SMAP L4 (`NASA/SMAP/SPL4SMGP/008`, 3 pixels over CPER) replaced VPD as a GPP ramp, testing root-zone and surface moisture separately. SMAP L3 surface retrievals agree with L4 surface (r 0.92 in May–Sep). Clip tests used 2015–2022, the SMAP record. On those years the no-stress reference gives LOYO 402 and the tower-offset two-stage 392.
      - Root zone (0.12–0.20 m³/m³) makes the weekly tower fit worse (LOYO 0.77–1.00 against 0.62) and barely changes Aug–Sep (1.4–1.5× the tower). On the clips, the best version gives 392 with worse year RMSE (205 against 182).
      - Surface moisture fits the tower at 0.66–0.67 and trims Aug–Sep to 1.3–1.4×. The clips get 403–448.
      - As with VPD, it raises the already over-predicted wet year 2015 and does not raise 2019 or 2021. Late-season over-production is still unexplained. In-situ soil-moisture sensors at the towers are the next test. gridMET precipitation/ET bucket models were ruled out, to keep inputs independent of precipitation.
    - Data and citation: `data/training/lue/flux/README.md`.
