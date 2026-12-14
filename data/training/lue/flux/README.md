# NEON CPER flux tower (AmeriFlux US-xCP)

Used by `production/flux_tower.py` to compare model GPP with eddy covariance GPP.

| file | content |
|---|---|
| `AMF_US-xCP_FLUXNET_FLUXMET_DD_2019-2024_v1.3_r1.csv` | FLUXNET-1F (ONEFlux) daily fluxes and met, v1.3_r1. -9999 = missing. GPP: `GPP_NT_VUT_REF`, `GPP_DT_VUT_REF` (g C m-2 d-1). |
| `AMF_US-xCP_FLUXNET_BIFVARINFO_DD_2019-2024_v1.3_r1.csv` | Variable definitions and units for the daily file. |
| `AMF_US-xCP_DATA_POLICY_LICENSE_AND_INSTRUCTIONS.txt` | Data licence and attribution terms (as distributed). |
| `us_xcp_hls_scenes_2018_2024.csv` | Per-scene HLS v2.0 NDVI within 100/250/500 m of the tower, from `production/ee_lue_extracts.py tower_scenes`. |
| `us_xcp_gridmet_2018_2024.nc` | gridMET at the tower. Git-ignored; `flux_tower.load_tower_met` downloads it when missing. |

Site details:
- **Location:** 40.8155, −104.7456, elevation 1654 m, in pasture 23W (LTGI light grazing).
- **Download:** downloaded 2026-12-14 through the AmeriFlux API (FLUXNET product, FULLSET, CC-BY-4.0 policy).
- **Usable record:** May 2021 to 2024. In 2019–2020, half or more of the half-hours are gaps (see `NEE_VUT_REF_QC`).

Citation (CC-BY-4.0; cite in any publication):
NEON (National Ecological Observatory Network). AmeriFlux FLUXNET-1F US-xCP NEON Central Plains Experimental Range (CPER), Ver. v1.3_r1 (2019-2024). AmeriFlux AMP. https://doi.org/10.17190/AMF/1985436
