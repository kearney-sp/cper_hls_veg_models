"""
RAP-style herbaceous production from our own daily NDVI.

Reimplements the Rangeland Analysis Platform (RAP) production chain:

1. Unmix pixel NDVI to plant functional types (PFTs) using fractional cover
   (Robinson et al. 2019, Remote Sensing 11:1427).
2. Run the Landsat-adapted MOD17 GPP/NPP model daily on each PFT's NDVI with
   gridMET weather (Robinson et al. 2018 RSEC 4:264), multiply by that PFT's
   cover and sum to 16-day periods (Jones et al. 2021 REM 77:112).
3. Convert herbaceous NPP to aboveground biomass:
   AGB = NPP * fANPP / 0.47, with fANPP = 0.0129 * MAT + 0.171.

Provenance tags used below:

[R18]    Robinson et al. 2018, Table 2 (GPP/NPP_L30 rows) and Fig. 1.
[R18SI]  Robinson et al. 2018 Supporting Information Data S1, eqs. 1-12.
[MOD17]  MOD17 C6.1 User's Guide (Running & Zhao 2021), eqs. 1.4-1.13.
[R19]    Robinson et al. 2019, sections 2.1-2.2.
[J21]    Jones et al. 2021, Methods.
[RAPCHK] utilization/01_download_rap_16day.ipynb: RAP's NPP assets converted
         with these constants match the production16dayV3 API within 0.1%.
[RAPEE]  Direct checks of RAP's Earth Engine assets at CPER (2020-2021):
         16-day NPP is never negative, annual NPP equals the sum of the
         16-day values, and gridmet-MAT is not a plain gridMET mean.
[UNVERIFIED] A choice that none of the sources pins down.

Units: GPP, respiration and NPP are g C m-2 d-1. Biomass is kg/ha. Weather
inputs are temperatures in deg C, VPD in Pa and shortwave radiation in
MJ m-2 d-1.

Deliberate departures from RAP:
- NDVI is our daily smoothed HLS NDVI. RAP linearly interpolates 16-day
  gap-filled Landsat composites to daily [R18SI, J21].
- Unmixing solves one ridge regression per date over the whole AOI. CPER
  lies inside a single EPA Level IV ecoregion, and RAP weights its sample
  points by distance across the ecoregion, which we skip [R19].
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BPLUT:
    """Biome parameters [R18 Table 2; MOD17 Table 2.2]."""
    lue_max: float            # kg C MJ-1 (per m2 ground)
    tmin_min: float           # deg C, scalar = 0 at or below
    tmin_max: float           # deg C, scalar = 1 at or above
    vpd_min: float            # Pa, scalar = 1 at or below
    vpd_max: float            # Pa, scalar = 0 at or above
    lai_max: float            # m2 m-2, for the FPAR->LAI relation [R18SI eq. 12]
    sla: float                # m2 leaf (kg C)-1
    froot_leaf_ratio: float
    livewood_leaf_ratio: float
    leaf_mr_base: float       # kg C (kg C)-1 d-1 at 20 C
    froot_mr_base: float
    livewood_mr_base: float
    q10_froot: float = 2.0    # [R18SI] constant Q10 for fine roots and live wood;
    q10_livewood: float = 2.0  # leaves use the acclimated Q10 3.22 - 0.046*T


# The PDF text of R18 Table 2 drops minus signs; Tmin_min values are negative
# (compare the MOD17 rows of the same table, printed "8.00" for -8.00).
BPLUT_TABLE = {
    # Landsat 30 m product, parameters optimized to CONUS flux towers [R18]
    'GR_L30': BPLUT(0.00091, -11.57, 8.44, 828.54, 7697.52, 6.606,
                    37.5, 2.6, 0.000, 0.0098, 0.00819, 0.00000),
    'SH_L30': BPLUT(0.00101, -7.94, 9.97, 647.37, 4287.20, 6.328,
                    11.5, 1.3, 0.040, 0.00519, 0.00519, 0.00218),
    # Original global MOD17 C6.1 (for comparison; LAImax from R18)
    'GR_MOD17': BPLUT(0.000860, -8.00, 12.02, 650.0, 5300.0, 6.606,
                      37.5, 2.6, 0.000, 0.0098, 0.00819, 0.00000),
    'SH_MOD17': BPLUT(0.000841, -8.00, 8.80, 650.0, 4800.0, 6.328,
                      11.5, 1.3, 0.040, 0.00519, 0.00519, 0.00218),
}

# [UNVERIFIED] which biome each RAP PFT uses. [R19] says only "the set of
# biome specific parameters for the given PFT"; grassland for herbaceous
# PFTs and shrubland for shrubs is the natural reading. Trees are left out:
# CPER has essentially none.
PFT_BIOME = {'afg': 'GR_L30', 'pfg': 'GR_L30', 'shr': 'SH_L30'}

# RAP v3 cover bands, in the order used for unmixing (rap_funcs.COVER_BANDS).
COVER_PFTS = ('afg', 'pfg', 'shr', 'tre', 'bgr', 'ltr')
PRODUCTIVE_PFTS = ('afg', 'pfg', 'shr')
HERB_PFTS = ('afg', 'pfg')

PAR_FRACTION = 0.45          # [R18SI eq. 1]
NPP_GR_FACTOR = 0.8          # [MOD17 eq. 1.13]: Rg = 0.25 * NPP -> NPP = 0.8 * (GPP - Rm)
CARBON_FRACTION = 0.47       # [RAPCHK]; [J21] text says 0.475
FANPP_SLOPE = 0.0129         # [RAPCHK]; [J21] eq. 1 prints 0.129 (typo)
FANPP_INTERCEPT = 0.171


# ---------------------------------------------------------------------------
# NDVI -> FPAR -> LAI  [R18SI eqs. 11-12]
# ---------------------------------------------------------------------------
NDVI_MIN, NDVI_MAX = 0.03, 0.96   # 2nd and 98th percentiles of NDVI
FPAR_MIN, FPAR_MAX = 0.001, 0.95


def ndvi_to_fpar(ndvi, ndvi_min=NDVI_MIN, ndvi_max=NDVI_MAX):
    """Linear NDVI -> FPAR [R18SI eq. 11]. Clipped to [FPAR_MIN, FPAR_MAX]
    (our guard; the paper does not say how out-of-range NDVI is handled).
    ndvi_min/ndvi_max default to R18's values; the CPER calibration raises
    ndvi_min so dormant-season NDVI gives little or no FPAR."""
    fpar = (ndvi - ndvi_min) * (FPAR_MAX - FPAR_MIN) / (ndvi_max - ndvi_min) + FPAR_MIN
    return np.minimum(np.maximum(fpar, FPAR_MIN), FPAR_MAX)


def linear_fpar(ndvi_min=NDVI_MIN, ndvi_max=NDVI_MAX):
    """ndvi_to_fpar with a different NDVI floor, as a one-argument function
    for herb_production_daily(fpar_fn=...). Named so output attrs record it."""
    def fpar_fn(ndvi):
        return ndvi_to_fpar(ndvi, ndvi_min, ndvi_max)
    fpar_fn.__name__ = f'ndvi_to_fpar(ndvi_min={ndvi_min:.4f}, ndvi_max={ndvi_max:.4f})'
    return fpar_fn


# Per-pixel, per-year NDVI baseline (CPER calibration). A fixed NDVI floor
# reads a raised background as growth: after the 2022 drought, pastures where
# Russian thistle replaced blue grama had dormant NDVI ~0.03 higher (standing
# dead thistle and litter), which a fixed floor turned into production.
BASELINE_METHODS = ('early_median', 'early_cummin', 'early_late', 'p05')
EARLY_DOY_END = 90     # Jan-Mar
LATE_DOY_START = 305   # Nov-Dec


def ndvi_baseline(ndvi, method='early_median', time_dim='date', doy_end=EARLY_DOY_END):
    """
    Background NDVI of each pixel for one calendar year of daily NDVI:
    'early_median' = median over DOY 1..doy_end (dormant season before
    green-up; snow is smoothed out of the daily series), no time_dim.
    'early_late' = daily background interpolated linearly from the Jan-Mar
    median (at its mid-point) to the Nov-Dec median (at its mid-point),
    constant outside; keeps time_dim. It follows a background that changes
    through the year, e.g. standing dead thistle in winter 2024 that was gone
    by summer. Needs the whole year, so not for in-season (incomplete) years.
    'early_cummin' = the early_median, capped from DOY doy_end+1 on by the
    running minimum of NDVI since then; keeps time_dim. Identical to
    early_median while NDVI stays above it, and drops with the background when
    the background itself falls during the season. Uses only past days, so it
    works in-season.
    'p05' = 5th percentile over the whole year, no time_dim.
    """
    doy = ndvi[time_dim].dt.dayofyear
    if method == 'early_median':
        return ndvi.where(doy <= doy_end, drop=True).median(time_dim, skipna=True)
    if method == 'early_cummin':
        b0 = ndvi.where(doy <= doy_end, drop=True).median(time_dim, skipna=True)
        after = ndvi.where(doy > doy_end).fillna(np.inf)
        # np.minimum.accumulate, not DataArray.cummin (absent in older xarray)
        run_min = after.copy(data=np.minimum.accumulate(after.values, axis=after.get_axis_num(time_dim)))
        return np.minimum(b0, run_min).transpose(time_dim, ...)
    if method == 'early_late':
        n = int(doy.max())
        b0 = ndvi.where(doy <= doy_end, drop=True).median(time_dim, skipna=True)
        b1 = ndvi.where(doy >= LATE_DOY_START, drop=True).median(time_dim, skipna=True)
        d0, d1 = (1 + doy_end) / 2.0, (LATE_DOY_START + n) / 2.0
        w = ((doy - d0) / (d1 - d0)).clip(0, 1)
        return (b0 + w * (b1 - b0)).transpose(time_dim, ...)
    if method == 'p05':
        return ndvi.quantile(0.05, dim=time_dim, skipna=True).drop_vars('quantile')
    raise ValueError(f'unknown baseline method: {method!r}')


def baseline_fpar(baseline, offset, ndvi_max=NDVI_MAX):
    """FPAR with a per-pixel floor = baseline + offset (offset fitted to clips).
    baseline must broadcast against the NDVI passed in (e.g. (y, x) against
    (date, y, x), or (n, 1) against (n, days))."""
    def fpar_fn(ndvi):
        return ndvi_to_fpar(ndvi, baseline + offset, ndvi_max)
    fpar_fn.__name__ = f'ndvi_to_fpar(ndvi_min=baseline+{offset:.4f}, ndvi_max={ndvi_max:.4f})'
    return fpar_fn


def fpar_to_lai(fpar, p):
    """LAI = ln(1 - FPAR) / ln(1 - FPAR_MAX) * LAImax [R18SI eq. 12]."""
    fpar = np.minimum(np.maximum(fpar, FPAR_MIN), FPAR_MAX)
    return np.log(1.0 - fpar) / np.log(1.0 - FPAR_MAX) * p.lai_max


# Alternatives kept for comparison (not RAP):
SR_MIN, SR_MAX = 1.11, 11.62  # extras/carm3/carm3_calculate_iapar.ipynb


def ndvi_to_fpar_sr(ndvi):
    """Simple-ratio FPAR used in this repo's earlier iAPAR work."""
    sr = (1 + ndvi) / (1 - ndvi)
    return np.minimum(np.maximum((sr - SR_MIN) / (SR_MAX - SR_MIN), 0.0), FPAR_MAX)


# ---------------------------------------------------------------------------
# Weather  [R18SI eqs. 5-9]
# ---------------------------------------------------------------------------
def daytime_temp(tmin_c, tmax_c):
    """Tday = 0.45 * (Tmax - Tavg) + Tavg, with Tavg = (Tmin + Tmax) / 2
    [R18SI eq. 5; the Tavg definition is assumed]."""
    tavg = (tmin_c + tmax_c) / 2.0
    return 0.45 * (tmax_c - tavg) + tavg


def air_pressure(elev_m):
    """Standard barometric formula, Pa [R18SI eq. 9]."""
    return 101325.0 * (1.0 - 0.0065 * elev_m / 288.15) ** 5.25588


def vpd_from_sph(tday_c, sph, elev_m):
    """VPD (Pa) from daytime temperature and specific humidity (kg/kg)
    [R18SI eqs. 6-8]. Clipped at 0."""
    vp_sat = 611.0 * np.exp(17.502 * tday_c / (tday_c + 240.97))
    vp_act = sph * 1000.0 * air_pressure(elev_m) / 621.97
    return np.maximum(vp_sat - vp_act, 0.0)


def add_r18_met(met, elev_m):
    """Add tday_c and vpd_pa (the R18 versions) to a Dataset holding tmin_c,
    tmax_c and sph. elev_m can be a scalar or a DataArray on met's grid; R18
    used the 10 m NED at output resolution."""
    met = met.copy()
    met['tday_c'] = daytime_temp(met['tmin_c'], met['tmax_c'])
    met['vpd_pa'] = vpd_from_sph(met['tday_c'], met['sph'], elev_m)
    return met


# ---------------------------------------------------------------------------
# MOD17 core (works on numpy arrays or xarray objects that broadcast)
# ---------------------------------------------------------------------------
def _ramp(x, lo, hi):
    return np.minimum(np.maximum((x - lo) / (hi - lo), 0.0), 1.0)


def tmin_scalar(tmin_c, p):
    return _ramp(tmin_c, p.tmin_min, p.tmin_max)


def vpd_scalar(vpd_pa, p):
    return 1.0 - _ramp(vpd_pa, p.vpd_min, p.vpd_max)


def mod17_daily(ndvi, tmin_c, tresp_c, vpd_pa, swrad_mj, p,
                fpar_fn=ndvi_to_fpar, lai_fn=fpar_to_lai, par_mj=None):
    """
    Daily MOD17 terms in g C m-2 d-1 [R18SI eqs. 1, 3-4; MOD17 eqs. 1.4-1.8].

    tresp_c: temperature that drives respiration. R18 uses average daytime
    temperature (Tday); MOD17 uses daily mean.
    par_mj: optional incident PAR (MJ m-2 d-1), e.g. NEON tower PAR,
    overriding 0.45 * swrad_mj (not RAP-faithful).
    fpar_fn(ndvi) -> FPAR; lai_fn(fpar, p) -> LAI.

    Returns a dict: gpp, leaf_mr, froot_mr, psn_net, leaf_mass (kg C m-2),
    fpar, lai.
    """
    fpar = fpar_fn(ndvi)
    lai = lai_fn(fpar, p)
    ipar = PAR_FRACTION * swrad_mj if par_mj is None else par_mj
    eps = p.lue_max * tmin_scalar(tmin_c, p) * vpd_scalar(vpd_pa, p)
    gpp = 1000.0 * eps * fpar * ipar
    leaf_mass = lai / p.sla
    q10_leaf = 3.22 - 0.046 * tresp_c
    leaf_mr = 1000.0 * leaf_mass * p.leaf_mr_base * q10_leaf ** ((tresp_c - 20.0) / 10.0)
    froot_mr = (1000.0 * leaf_mass * p.froot_leaf_ratio * p.froot_mr_base
                * p.q10_froot ** ((tresp_c - 20.0) / 10.0))
    return {'gpp': gpp, 'leaf_mr': leaf_mr, 'froot_mr': froot_mr,
            'psn_net': gpp - leaf_mr - froot_mr, 'leaf_mass': leaf_mass,
            'fpar': fpar, 'lai': lai}


def livewood_mr_daily(leaf_mass, tresp_c, p, time_dim='date'):
    """
    Daily live-wood maintenance respiration (g C m-2 d-1). Live-wood mass is
    the annual maximum leaf mass times livewood_leaf_ratio [MOD17 eqs.
    1.9-1.10]; summed over a year it equals eq. 1.10. It is zero for grassland.
    leaf_mass must hold exactly one calendar year along time_dim.
    """
    if p.livewood_leaf_ratio == 0 or p.livewood_mr_base == 0:
        return 0.0 * leaf_mass
    lw_mass = leaf_mass.max(time_dim) * p.livewood_leaf_ratio
    return 1000.0 * lw_mass * p.livewood_mr_base * p.q10_livewood ** ((tresp_c - 20.0) / 10.0)


def npp_from_terms(psn_net, livewood_mr=0.0, clip='daily', time_dim='date'):
    """
    NPP = 0.8 * (GPP - Rm), applied day by day as [J21] describes.

    clip: 'daily' (default) sets negative days to 0. This matches [RAPEE]:
    RAP's 16-day NPP is never negative and its annual NPP is the plain sum
    of the 16-day values. Clipping each day and clipping each 16-day period
    can't be told apart from RAP's outputs. 'annual' is the original
    MOD17/R18 rule: leave days unclipped unless the year's total is
    negative, then zero every day (needs xarray input). None does no
    clipping.
    """
    npp = NPP_GR_FACTOR * (psn_net - livewood_mr)
    if clip == 'daily':
        return np.maximum(npp, 0.0)
    if clip == 'annual':
        tot = npp.sum(time_dim)
        return npp.where(tot > 0, 0.0)
    if clip is None:
        return npp
    raise ValueError(f'unknown clip: {clip!r}')


def fanpp(mat_c):
    """Fraction of NPP allocated aboveground (Hui & Jackson 2006) [J21, RAPCHK]."""
    return FANPP_SLOPE * mat_c + FANPP_INTERCEPT


def npp_to_agb_kg_ha(npp_gc_m2, mat_c, carbon_fraction=CARBON_FRACTION):
    """g C m-2 of NPP -> kg/ha aboveground dry biomass. Same arithmetic as
    utilization/rap_funcs.npp_to_agb_lbs after its lbs/ac -> kg/ha step.
    For RAP-faithful MAT use rap_funcs.download_rap_mat_year [RAPEE]."""
    return npp_gc_m2 * 10.0 * fanpp(mat_c) / carbon_fraction


# ---------------------------------------------------------------------------
# NDVI unmixing to PFTs [R19]
# ---------------------------------------------------------------------------
def sample_pure_pixels(cover, n_per_pft=100, pct=90, min_cover=0.02, seed=0):
    """
    Indices of sample pixels: for each PFT, up to n_per_pft random pixels whose
    cover is above that PFT's pct-th percentile [R19].

    cover: array (n_pft, n_pix) of fractions (0-1) with no NaN.
    PFTs whose max cover < min_cover are skipped as samples, but stay in the
    design matrix.
    """
    rng = np.random.default_rng(seed)
    idx = []
    for k in range(cover.shape[0]):
        c = cover[k]
        if c.max() < min_cover:
            continue
        thr = np.percentile(c, pct)
        cand = np.flatnonzero(c > thr) if np.any(c > thr) else np.flatnonzero(c >= thr)
        idx.append(rng.choice(cand, size=min(n_per_pft, cand.size), replace=False))
    return np.unique(np.concatenate(idx)) if idx else np.array([], dtype=int)


def ridge_endmember_ndvi(ndvi_s, cover_s, lam=0.1):
    """
    Solve NDVI_s = cover_s.T @ b (no intercept) by ridge regression, for every
    date at once [R19 eqs. 1-2].

    ndvi_s: (n_date, n_samp). cover_s: (n_pft, n_samp).
    Returns b: (n_date, n_pft), the mean NDVI of each PFT on each date.
    lam defaults to 0.1, the default of Earth Engine's ridgeRegression reducer;
    [UNVERIFIED] the lambda RAP used.
    """
    X = cover_s.T                                     # (n_samp, n_pft)
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ ndvi_s.T).T       # (n_date, n_pft)


def adjust_to_pixel(b, cover, ndvi, eps=1e-6):
    """
    Pixel-specific PFT NDVI: scale the endmembers so that the cover-weighted
    sum reproduces the observed pixel NDVI. Each PFT takes a share of the
    residual proportional to its share of the estimate [R19], which is the
    same as scaling every PFT by NDVI/estimate.

    b: (n_date, n_pft). cover: (n_pft, n_pix). ndvi: (n_date, n_pix).
    Returns (n_date, n_pft, n_pix).
    """
    est = b @ cover                                   # (n_date, n_pix)
    scale = np.where(np.abs(est) > eps, ndvi / np.where(np.abs(est) > eps, est, 1.0), np.nan)
    return b[:, :, None] * scale[:, None, :]


def _flatten(ndvi, cover, time_dim, pft_dim):
    space = [d for d in ndvi.dims if d != time_dim]
    cover = cover.transpose(pft_dim, *space)
    nd = ndvi.transpose(time_dim, *space).values.reshape(ndvi.sizes[time_dim], -1)
    cv = cover.values.reshape(cover.sizes[pft_dim], -1)
    ok = np.all(np.isfinite(nd), axis=0) & np.all(np.isfinite(cv), axis=0)
    return space, cover, nd, cv, ok


def fit_endmembers(ndvi, cover, time_dim='date', pft_dim='pft', lam=0.1,
                   n_per_pft=100, pct=90, min_cover=0.02, seed=0):
    """
    AOI-wide mean NDVI of each PFT on each date [R19]: sample the purest
    pixels of each PFT, then ridge-regress pixel NDVI on cover.

    ndvi: DataArray (time_dim, *space). cover: DataArray (pft_dim, *space),
    fractions 0-1 labelled as in COVER_PFTS, for the same year
    (rap_funcs.download_rap_cover_year gives exactly this). Pixels with NaN
    NDVI on any date or NaN cover are not sampled.

    Returns a DataArray (time_dim, pft_dim). Fit it once on the whole AOI,
    then pass it to unmix_ndvi / herb_production_daily for spatial blocks.
    """
    _, cover, nd, cv, ok = _flatten(ndvi, cover, time_dim, pft_dim)
    samp = sample_pure_pixels(cv[:, ok], n_per_pft, pct, min_cover, seed)
    if samp.size < cv.shape[0]:
        raise ValueError(f'only {samp.size} sample pixels for {cv.shape[0]} PFTs')
    ok_idx = np.flatnonzero(ok)[samp]
    b = ridge_endmember_ndvi(nd[:, ok_idx], cv[:, ok_idx], lam)
    endm = xr.DataArray(b, dims=(time_dim, pft_dim),
                        coords={time_dim: ndvi[time_dim].values, pft_dim: cover[pft_dim].values})
    endm.attrs.update({'n_samples': int(samp.size), 'lambda': lam, 'pct': pct})
    return endm


def unmix_ndvi(ndvi, cover, time_dim='date', pft_dim='pft', endmembers=None, **fit_kw):
    """
    Unmix pixel NDVI into PFT NDVI [R19]: endmember NDVI scaled per pixel so
    that the cover-weighted sum reproduces the pixel NDVI (adjust_to_pixel).

    ndvi, cover: as in fit_endmembers. endmembers: a (time_dim, pft_dim)
    DataArray from fit_endmembers; if None, it is fitted on these pixels
    with fit_kw (lam, n_per_pft, pct, min_cover, seed).
    Pixels with NaN NDVI on any date or NaN cover come back as NaN.

    Returns:
      pft_ndvi: DataArray (time_dim, pft_dim, *space)
      endmembers: DataArray (time_dim, pft_dim)
    """
    if endmembers is None:
        endmembers = fit_endmembers(ndvi, cover, time_dim, pft_dim, **fit_kw)
    space, cover, nd, cv, ok = _flatten(ndvi, cover, time_dim, pft_dim)
    b = endmembers.sel({pft_dim: cover[pft_dim].values}).transpose(time_dim, pft_dim).values

    out = np.full((nd.shape[0], cv.shape[0], nd.shape[1]), np.nan, dtype='float32')
    out[:, :, ok] = adjust_to_pixel(b, cv[:, ok], nd[:, ok])
    shape = (nd.shape[0], cv.shape[0]) + tuple(ndvi.sizes[d] for d in space)
    coords = {k: v for k, v in ndvi.coords.items() if set(v.dims) <= set([time_dim] + space)}
    coords[pft_dim] = cover[pft_dim].values
    pft_ndvi = xr.DataArray(out.reshape(shape), dims=(time_dim, pft_dim, *space), coords=coords)
    return pft_ndvi, endmembers


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------
def herb_production_daily(ndvi, met, mat_c, cover=None, time_dim='date', pft_dim='pft',
                          pft_biome=None, bplut=None, clip='daily', par_mj=None,
                          fpar_fn=ndvi_to_fpar, lai_fn=fpar_to_lai, tresp='tday_c',
                          unmix_kw=None):
    """
    Daily RAP-style aboveground production (kg/ha per day) for one calendar year.

    ndvi: DataArray (time_dim, *space), daily, one year.
    met: Dataset with tmin_c, vpd_pa, swrad_mj and the respiration temperature
         named by `tresp` (default tday_c, per R18). It must broadcast against
         ndvi: (time_dim,) for a single gridMET cell, or (time_dim, *space)
         after met_to_target. load_gridmet + add_r18_met produce these.
    mat_c: mean annual temperature (scalar or DataArray over space); use RAP's
         gridmet-MAT for RAP-faithful biomass (rap_funcs.download_rap_mat_year).
    cover: DataArray (pft_dim, *space) of fractions with COVER_PFTS labels.
         If given, NDVI is unmixed and each PFT's NPP is weighted by its cover
         (RAP-faithful). If None, the pixel is treated as pure grassland and
         all NPP is reported as pfg; this matches the unpartitioned R18
         product, not RAP's partitioned one.

    unmix_kw: passed to unmix_ndvi, e.g. {'endmembers': fit_endmembers(...)}
         to process spatial blocks with AOI-wide endmembers.

    Returns a Dataset: afg, pfg, her (kg/ha/day), plus npp_{pft} and gpp_{pft}
    (g C m-2 d-1, cover-weighted) and, when unmixing, the endmember NDVI.
    """
    pft_biome = pft_biome or PFT_BIOME
    bplut = bplut or BPLUT_TABLE
    met = met.transpose(time_dim, ...) if time_dim in met.dims else met
    out = xr.Dataset()

    if cover is None:
        pft_ndvi = {'pfg': ndvi}
        weights = {'pfg': 1.0}
    else:
        pn, endm = unmix_ndvi(ndvi, cover, time_dim, pft_dim, **(unmix_kw or {}))
        pft_ndvi = {k: pn.sel({pft_dim: k}, drop=True) for k in PRODUCTIVE_PFTS
                    if k in pn[pft_dim].values}
        weights = {k: cover.sel({pft_dim: k}, drop=True) for k in pft_ndvi}
        out['endmember_ndvi'] = endm

    for k, nd in pft_ndvi.items():
        p = bplut[pft_biome[k]]
        t = mod17_daily(nd, met['tmin_c'], met[tresp], met['vpd_pa'], met['swrad_mj'], p,
                        fpar_fn=fpar_fn, lai_fn=lai_fn, par_mj=par_mj)
        lw = livewood_mr_daily(t['leaf_mass'], met[tresp], p, time_dim)
        npp = npp_from_terms(t['psn_net'], lw, clip=clip, time_dim=time_dim) * weights[k]
        out[f'npp_{k}'] = npp.astype('float32')
        out[f'gpp_{k}'] = (t['gpp'] * weights[k]).astype('float32')

    for k in HERB_PFTS:
        if f'npp_{k}' in out:
            out[k] = npp_to_agb_kg_ha(out[f'npp_{k}'], mat_c).astype('float32')
        else:
            out[k] = 0.0 * out[f'npp_{HERB_PFTS[1]}']
        out[k].attrs['units'] = 'kg/ha per day'
    out['her'] = (out['afg'] + out['pfg']).astype('float32')
    out['her'].attrs['units'] = 'kg/ha per day'
    out.attrs.update({'method': ('MOD17-Landsat (Robinson 2018) daily, RAP partitioning '
                                 '(Robinson 2019) and conversion (Jones 2021)') if cover is not None
                      else 'MOD17-Landsat (Robinson 2018) daily, unpartitioned (pure grassland)',
                      'biomes': str({k: pft_biome[k] for k in pft_ndvi}),
                      'clip': str(clip), 'carbon_fraction': CARBON_FRACTION,
                      'fpar_fn': fpar_fn.__name__, 'lai_fn': lai_fn.__name__,
                      'respiration_temp': tresp,
                      'par_source': 'gridMET 0.45*srad' if par_mj is None else 'user PAR'})
    return out


def to_rap_periods(daily, time_dim='date'):
    """
    Sum daily values into RAP's 16-day periods: DOY 1-16, 17-32, ..., with the
    last period running to Dec 31 (353-365/366), matching the production16dayV3
    API [RAPCHK] and R18's product periods. Returns dims (period, ...) with
    start_doy/end_doy coords, the same layout as rap_funcs.download_rap16_year.
    """
    doy = daily[time_dim].dt.dayofyear
    period = np.minimum((doy.values - 1) // 16, 22)
    g = daily.assign_coords(period=(time_dim, period)).groupby('period').sum(time_dim)
    start = np.arange(g.sizes['period']) * 16 + 1
    end = np.minimum(start + 15, int(doy.max()))
    end[-1] = int(doy.max())
    return g.assign_coords(start_doy=('period', start), end_doy=('period', end))


# ---------------------------------------------------------------------------
# gridMET
# ---------------------------------------------------------------------------
GRIDMET_URL = ('http://thredds.northwestknowledge.net:8080/thredds/dodsC/'
               'agg_met_{v}_1979_CurrentYear_CONUS.nc')
GRIDMET_VARS = {'tmmn': 'daily_minimum_temperature',          # K
                'tmmx': 'daily_maximum_temperature',          # K
                'sph': 'daily_mean_specific_humidity',        # kg/kg
                'vpd': 'daily_mean_vapor_pressure_deficit',   # kPa
                'srad': 'daily_mean_shortwave_radiation_at_surface'}  # W m-2


def load_gridmet(bounds_4326, start, end, buffer_deg=0.05):
    """
    Daily gridMET over a lon/lat box from the Northwest Knowledge OPeNDAP
    server (needs internet, so on Atlas use a login or DTN node).

    Returns a Dataset with dims (date, lat, lon): tmin_c, tmax_c, sph,
    swrad_mj (MJ m-2 d-1) and vpd_gridmet_pa (gridMET's own daily-mean VPD,
    for comparison only). Call add_r18_met (after met_to_target, if
    regridding) to get R18's tday_c and vpd_pa.
    """
    xmin, ymin, xmax, ymax = bounds_4326
    das = {}
    for v, name in GRIDMET_VARS.items():
        with xr.open_dataset(GRIDMET_URL.format(v=v)) as ds:
            das[v] = ds[name].sel(lat=slice(ymax + buffer_deg, ymin - buffer_deg),
                                  lon=slice(xmin - buffer_deg, xmax + buffer_deg),
                                  day=slice(str(start), str(end))).load()
    met = xr.Dataset({
        'tmin_c': das['tmmn'] - 273.15,
        'tmax_c': das['tmmx'] - 273.15,
        'sph': das['sph'],
        'swrad_mj': das['srad'] * 0.0864,
        'vpd_gridmet_pa': das['vpd'] * 1000.0,
    }).rename(day='date')
    for v in met.data_vars:
        met[v].attrs = {}
    met.attrs['source'] = 'gridMET (Abatzoglou 2013) via ' + GRIDMET_URL.format(v='{v}')
    return met


def gridmet_mat(met, year, time_dim='date'):
    """Same-year mean of daily (Tmin+Tmax)/2. NOT what RAP uses [RAPEE]: at
    CPER RAP's gridmet-MAT is 1.5-1.8 C warmer (2019-2021), which raises
    fANPP by about 8%. Fallback only for years the RAP asset lacks."""
    sel = met.sel({time_dim: slice(f'{year}-01-01', f'{year}-12-31')})
    return ((sel['tmin_c'] + sel['tmax_c']) / 2.0).mean(time_dim)


def met_to_target(met, target, resampling='bilinear'):
    """Regrid gridMET (lat/lon) onto a rioxarray target grid (e.g. the HLS
    grid). Bilinear, as R18 did [R18SI]."""
    import rioxarray  # noqa: F401
    from rasterio.enums import Resampling
    m = met.rename(lat='y', lon='x').rio.write_crs('EPSG:4326')
    return m.rio.reproject_match(target, resampling=getattr(Resampling, resampling))


def met_at_point(met, lon, lat):
    """gridMET time series of the cell nearest a lon/lat point."""
    return met.sel(lon=lon, lat=lat, method='nearest').drop_vars(['lat', 'lon'])


def year_dates(year):
    return pd.date_range(f'{year}-01-01', f'{year}-12-31', freq='D')
