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
| `03_utilization_daily.ipynb` | `hls_nrt_env` | `$UTIL_ROOT/daily/cper_util_{yr}.zarr` (date, y, x; EPSG:5070) |
| `04_pasture_summaries.ipynb` | `hls_nrt_env` | `outputs/cper_pasture_utilization_2015_2025.csv` |
| `05_validation.ipynb` | `hls_nrt_env` | figures and tables (reference loss, scale check, timing, stocking, LTGI ranking) |
| `06_carm_trm_evenness.ipynb` | `hls_nrt_env` | `outputs/cper_carm_trm_evenness_2015_2023.csv`, `..._stats_2015_2023.csv`, `outputs/figs/carm_trm_evenness/` (Camargo evenness of biomass, production and utilization, CARM vs TRM) |
| `07_gps_grazing_vs_util.ipynb` | `hls_nrt_env` | `outputs/cper_gps_grazing_vs_util_2016_2018.csv`, `..._stats_2016_2018.csv`, `..._compare_2016_2018.csv`, `outputs/figs/gps_grazing_vs_util/` (GPS-collar grazing time in TRM pastures 2016–2018 vs Δremoval by week, collar deployment and season, and cumulative grazing vs utilization at the end of each deployment; paired comparison with standing biomass alone) |

Paths:

- `UTIL_ROOT` defaults to `/90daydata/cper_neon_aop/utilization`, which is scratch storage.
- Outputs are also copied to `UTIL_PERSIST` (`/project/cper_neon_aop/utilization`).
- Inputs are read from `$HLS_NRT_ROOT/zarr/cper/` (temporal stores and woody mask).

Shared code:

- `util_funcs.py`: SOS, base biomass, RAP smoothing, utilization, pasture and exclosure masks, grazing records.
- `rap_funcs.py`: Earth Engine download, NPP→biomass conversion, and the RAP API client.
- `evenness_funcs.py`: CARM/TRM blocks and comparison dates, Camargo evenness, paired CARM vs TRM tests, block maps.
- `gps_funcs.py`: GPS grazing windows (deployment spans, missing-week rule), GPS UTM grid, block means, within-pasture correlations and their summary across pasture-years.
- `prep_gps_grazing.py`: run locally (the source CSVs are on the E: backup drive). Averages weekly grazing time across collared animals and writes `data/ground/grazing/gps_grazing_time_weekly_2016_2018.csv.gz`, which notebook 07 reads.
- `test_util_funcs.py`, `test_evenness_funcs.py`, `test_gps_funcs.py`: run `python test_util_funcs.py` (and the others) from this folder.

## Known caveats and things to verify on the first run

- **RAP conversion.** NPP→biomass uses RAP's published constants (`rap_funcs.py`). Check them against RAP's current conversion script and the cross-check against the `production16dayV3` API in notebook 01. Notebook 01 also has a fallback that applies a per-year factor derived from the API.
- **16-day period dates.** These come from the Earth Engine `system:time_start` / `system:time_end`. Confirm them against the API's `doy` labels in notebook 01.
- **RAP 2025.** This year may come from the provisional asset (`rap_provisional` attribute in the outputs).
- **Grazing records.** CARM/TRM records run 2013–2023 and LTGI records 2000–2024, so 2024–2025 can only be checked partially.
- **Negative removal** (`neg_flag`) is kept as-is, not clipped. It flags places and dates where HLS biomass exceeds `base_bm + cumP`, which is a sign of a scale mismatch between RAP and HLS.
- **What `removal` includes.** It is all disappearance: grazing intake, trampling, prairie dogs and insects, as well as residual loss. Expected intake from stocking (notebook 05) is therefore a lower bound.
