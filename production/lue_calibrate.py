"""
Calibrate the MOD17-Landsat model in lue_npp.py to CPER caged clip biomass.

Target: caged CARM/AGM clips, Total_Biomass = AG + BOBU + C3PG + FORB + WSPG
(kg/ha; standing dead and SS excluded, as in production/calculate_iapar.ipynb).
Each clip is compared with model aboveground production summed from Jan 1 to
the clip date. All plot-years are used because the clips are caged.

Model: pure grassland (no unmixing), gridMET weather bilinearly interpolated
to the plot, R18 daytime temperature and VPD with 3DEP elevation, RAP's MAT
for the NPP->biomass conversion, and daily NPP clipped at 0, all as in
lue_npp.py. FIT_SETS lists the candidate parameter sets: LUEmax; + the NDVI
floor of the FPAR relation; then with the VPD scalar switched off (NDVI
already carries drought, so VPD double-counts it at CPER); + the top of the
Tmin ramp; and the full set with both ramps free, for reference. The
base_* sets replace the fixed NDVI floor with a per-pixel, per-year one
(baseline NDVI + a fitted offset; see lue_npp.ndvi_baseline).
select_fit_set picks one from the LOYO scores. Respiration stays at the R18
grassland values. LUEmax absorbs the
NPP->biomass conversion (fANPP and carbon fraction), which can't be fitted
separately because MAT barely varies across CPER.

Evaluation is leave-one-year-out (LOYO): the year-to-year signal comes from
only 9 years, so random plot-level CV would be optimistic. Baselines are
RAP's own production at the plots, the RAP-faithful model (each also with a
LOYO rescale), and the repo's earlier iAPAR linear model.

Inputs (paths relative to the repo root; built locally on 2026-12-11):
  CLIP_CSV       clips with dates and iAPAR (production/fit_production_models_fnl.ipynb)
  NDVI_CSV       daily plot NDVI, LMF 2014-2015 and HLS 2016-2022
                 (extract_hls/extract_hls_ndvi_for_iapar.ipynb). The maps use
                 the hls_nrt temporal zarr instead; plot_ndvi_from_grid
                 extracts that at the plots so the fit can use the same source.
  PLOT_ATTR_CSV  plot centroids, 3DEP elevation and RAP gridmet-MAT per year (EE)
  GRIDMET_NC     daily gridMET over CPER (lue_npp.load_gridmet)
  RAP16_CSV      RAP 16-day production (kg/ha) averaged over each plot polygon (EE)
"""
import dataclasses
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import least_squares

import lue_npp as ln

CLIP_CSV = 'data/training/iapar/model_selection/cper_biomass_iapar_2014_2022_carm.csv'
NDVI_CSV = 'data/training/iapar/cper_ndvi_plotscale_2014_2022_cln.csv'
PLOT_ATTR_CSV = 'data/training/lue/cper_plot_elev_mat.csv'
GRIDMET_NC = 'data/training/lue/cper_gridmet_2014_2022.nc'
RAP16_CSV = 'data/training/lue/cper_plot_rap16_2014_2022.csv'
PLOT_SHP = 'data/ground/boundaries/CPER_plots_from_vor_transects.shp'

BASE_BIOME = 'GR_L30'
CAL_BIOME = 'GR_CPER'
MET_VARS = ('tmin_c', 'tday_c', 'vpd_pa', 'swrad_mj')

# name: (scale for the optimizer, lower bound, upper bound). The Tmin and VPD
# ramp ends get non-overlapping bounds so the ramps can't invert.
PARAM_INFO = {
    'lue_max': (1e-3, 1e-4, 5e-3),
    'ndvi_min': (0.1, -0.2, 0.4),
    'ndvi_offset': (0.1, -0.15, 0.25),
    'tmin_min': (10.0, -25.0, 5.0),
    'tmin_max': (10.0, 5.5, 25.0),
    'vpd_min': (1000.0, 0.0, 2500.0),
    'vpd_max': (1000.0, 2600.0, 15000.0),
}
# VPD ramp moved far above any observed VPD, so the VPD scalar is always 1.
NO_VPD = {'vpd_min': 1e9, 'vpd_max': 1e9 + 1}
# Per-pixel, per-year NDVI floor = baseline (lue_npp.ndvi_baseline) + ndvi_offset,
# in place of the single fixed ndvi_min.
BASELINE = {'baseline': 'early_cummin'}   # chosen 2026-12-14: best LOYO CV, robust to mid-season background loss
# name: (fitted parameters, fixed overrides of the R18 values)
FIT_SETS = {
    'lue': (('lue_max',), {}),
    'lue_ndvi': (('lue_max', 'ndvi_min'), {}),
    'lue_ndvi_novpd': (('lue_max', 'ndvi_min'), NO_VPD),
    'lue_ndvi_tmax_novpd': (('lue_max', 'ndvi_min', 'tmin_max'), NO_VPD),
    'lue_ndvi_tmin_vpd': (('lue_max', 'ndvi_min', 'tmin_min', 'tmin_max', 'vpd_min', 'vpd_max'), {}),
    'base_novpd': (('lue_max', 'ndvi_offset'), {**NO_VPD, **BASELINE}),
    'base_tmax_novpd': (('lue_max', 'ndvi_offset', 'tmin_max'), {**NO_VPD, **BASELINE}),
}
_BPLUT_FIELDS = {f.name for f in dataclasses.fields(ln.BPLUT)}


def _path(repo_root, rel):
    return os.path.join(repo_root, rel)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_clips(repo_root):
    """One row per plot-year: Id, Pasture, Year, Date (clip date), clip_doy,
    biomass (kg/ha) and the earlier iAPAR."""
    d = pd.read_csv(_path(repo_root, CLIP_CSV), parse_dates=['Date'])
    d = d.rename(columns={'Total_Biomass': 'biomass'})
    if (d['Date'].dt.year != d['Year']).any():
        raise ValueError('clip Date and Year disagree')
    d['clip_doy'] = d['Date'].dt.dayofyear
    cols = ['Id', 'Pasture', 'Plot', 'Year', 'Date', 'clip_doy', 'biomass',
            'Block', 'Ecosite', 'Treatment', 'Graze_timing', 'iAPAR']
    return d[cols].sort_values(['Year', 'Id']).reset_index(drop=True)


def load_plot_ndvi_csv(repo_root, col='NDVI_smooth_avg'):
    """Daily plot NDVI from the iAPAR work, long format: Date, Id, NDVI."""
    d = pd.read_csv(_path(repo_root, NDVI_CSV), usecols=['Date', 'Id', col], parse_dates=['Date'])
    return d.rename(columns={col: 'NDVI'})


def load_plots(repo_root):
    """Plot polygons (GeoDataFrame: Id, Pasture, geometry)."""
    import geopandas as gpd
    g = gpd.read_file(_path(repo_root, PLOT_SHP))
    return g.rename(columns={'Id_plot': 'Id', 'PastureNm': 'Pasture'})[['Id', 'Pasture', 'geometry']]


def load_plot_attrs(repo_root):
    return pd.read_csv(_path(repo_root, PLOT_ATTR_CSV))


MET_YEARS = (2014, 2022)


def load_met(repo_root, path=None):
    """
    Daily gridMET over the plots for MET_YEARS. The .nc is git-ignored (the
    repo ignores *.nc), so on a fresh clone it is downloaded once from the
    gridMET OPeNDAP server (needs internet) and cached at the same path.
    """
    path = path or _path(repo_root, GRIDMET_NC)
    if not os.path.exists(path):
        attrs = load_plot_attrs(repo_root)
        bounds = (attrs['lon'].min(), attrs['lat'].min(), attrs['lon'].max(), attrs['lat'].max())
        print(f'{path} not found; downloading gridMET {MET_YEARS[0]}-{MET_YEARS[1]}')
        met = ln.load_gridmet(bounds, f'{MET_YEARS[0]}-01-01', f'{MET_YEARS[1]}-12-31', buffer_deg=0.05)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        met.astype('float32').to_netcdf(path, encoding={v: {'zlib': True, 'complevel': 4} for v in met.data_vars})
    with xr.open_dataset(path) as ds:
        return ds.load()


def load_rap16(repo_root):
    return pd.read_csv(_path(repo_root, RAP16_CSV))


def plot_means(da, plots, dim='date'):
    """
    Mean of a loaded (dim, y, x) DataArray with rio metadata over each plot
    polygon (pixels whose centres fall inside). Returns a long DataFrame:
    `dim`, Id, value, n_pix. Plots with no pixel centre inside are skipped.
    """
    from rasterio import features
    plots = plots.to_crs(da.rio.crs)
    transform = da.rio.transform(recalc=True)
    shape = (da.sizes['y'], da.sizes['x'])
    vals = np.asarray(da.transpose(dim, 'y', 'x').values)
    rows = []
    for _, r in plots.iterrows():
        m = features.geometry_mask([r.geometry], out_shape=shape, transform=transform, invert=True)
        if not m.any():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ts = np.nanmean(vals[:, m], axis=1)
        rows.append(pd.DataFrame({dim: da[dim].values, 'Id': r['Id'], 'value': ts, 'n_pix': int(m.sum())}))
    return pd.concat(rows, ignore_index=True)


def plot_ndvi_from_grid(ndvi, plots):
    """Plot-mean daily NDVI from a loaded (date, y, x) grid, e.g.
    util_funcs.open_hls_year(yr, ('NDVI',))['NDVI'].load(). Long format:
    Date, Id, NDVI, n_pix (the input to build_plot_years)."""
    d = plot_means(ndvi, plots, 'date').rename(columns={'date': 'Date', 'value': 'NDVI'})
    d['Date'] = pd.to_datetime(d['Date'])
    return d


def plot_prod16_from_grid(prod16, plots, year, var='her'):
    """Plot means of a 16-day production grid (lue16/rap16 layout: period with
    start_doy/end_doy coords), in the format of RAP16_CSV so rap_cum_to_doy
    applies: Id, Year, period, start_doy, end_doy, afg (0), pfg (= var)."""
    d = plot_means(prod16[var], plots, 'period')
    d['start_doy'] = prod16['start_doy'].values[d['period'].values]
    d['end_doy'] = prod16['end_doy'].values[d['period'].values]
    return d.assign(Year=int(year), afg=0.0).rename(columns={'value': 'pfg'})[
        ['Id', 'Year', 'period', 'start_doy', 'end_doy', 'afg', 'pfg', 'n_pix']]


# ---------------------------------------------------------------------------
# Plot-year arrays
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class PlotYears:
    """Model inputs for n plot-years, each padded to 366 days (NaN after Dec 31
    in non-leap years). meta holds the clip rows plus MAT."""
    meta: pd.DataFrame
    ndvi: np.ndarray
    tmin_c: np.ndarray
    tday_c: np.ndarray
    vpd_pa: np.ndarray
    swrad_mj: np.ndarray
    mat: np.ndarray

    def subset(self, mask):
        mask = np.asarray(mask)
        kw = {f.name: getattr(self, f.name)[mask] for f in dataclasses.fields(self) if f.name != 'meta'}
        return PlotYears(meta=self.meta[mask].reset_index(drop=True), **kw)

    def __len__(self):
        return len(self.meta)


def build_plot_years(clips, ndvi_long, met, attrs):
    """
    Assemble PlotYears for every clip row that has a plot location, weather
    for its year and NDVI on every day up to the clip date. Dropped rows are
    reported in .meta.attrs['dropped'].
    """
    attrs = attrs.set_index('Id')
    clips = clips[clips['Id'].isin(attrs.index)].reset_index(drop=True)
    ids = np.array(sorted(clips['Id'].unique()))
    pts = attrs.loc[ids]
    met = met.sortby('lat').sortby('lon')
    mi = met.interp(lat=xr.DataArray(pts['lat'].values, dims='Id', coords={'Id': ids}),
                    lon=xr.DataArray(pts['lon'].values, dims='Id', coords={'Id': ids}))
    mi = ln.add_r18_met(mi, xr.DataArray(pts['elev_m'].values, dims='Id', coords={'Id': ids}))
    piv = ndvi_long.pivot_table(index='Date', columns='Id', values='NDVI')

    n = len(clips)
    arr = {k: np.full((n, 366), np.nan) for k in ('ndvi',) + MET_VARS}
    for yr, g in clips.groupby('Year'):
        dates = ln.year_dates(int(yr))
        nd = len(dates)
        rows, pid = g.index.values, g['Id'].values
        arr['ndvi'][rows, :nd] = piv.reindex(index=dates, columns=pid).values.T
        ms = mi.reindex(date=dates).sel(Id=pid)
        for v in MET_VARS:
            arr[v][rows, :nd] = ms[v].transpose('Id', 'date').values
    mat = np.array([attrs.loc[i, f'mat_{y}'] for i, y in zip(clips['Id'], clips['Year'])], float)

    day = np.arange(1, 367)
    n_days = np.where(pd.to_datetime(clips['Year'].astype(str) + '-12-31').dt.dayofyear == 366, 366, 365)
    upto = day[None, :] <= np.minimum(clips['clip_doy'].values, n_days)[:, None]
    ok = np.isfinite(mat)
    for k in arr:
        ok &= ~(upto & ~np.isfinite(arr[k])).any(axis=1)
    meta = clips.assign(mat=mat)
    py = PlotYears(meta=meta, mat=mat, **arr).subset(ok)
    py.meta.attrs['dropped'] = clips.loc[~ok, ['Id', 'Year']].to_dict('records')
    return py


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def default_params(base=BASE_BIOME):
    p = dataclasses.asdict(ln.BPLUT_TABLE[base])
    p['ndvi_min'] = ln.NDVI_MIN
    p['ndvi_offset'] = 0.0
    return p


def baseline_from_array(ndvi, method, doy_end=ln.EARLY_DOY_END):
    """lue_npp.ndvi_baseline for a (n, 366) array of plot-years (NaN-padded
    past Dec 31 in non-leap years). Returns (n, 1), or (n, 366) for
    'early_late', so it broadcasts against ndvi."""
    if method == 'early_median':
        return np.nanmedian(ndvi[:, :doy_end], axis=1)[:, None]
    if method == 'early_cummin':
        b0 = np.nanmedian(ndvi[:, :doy_end], axis=1)[:, None]
        after = np.where(np.arange(ndvi.shape[1])[None, :] >= doy_end, np.nan_to_num(ndvi, nan=np.inf), np.inf)
        return np.minimum(b0, np.minimum.accumulate(after, axis=1))
    if method == 'early_late':
        n = np.isfinite(ndvi).sum(axis=1)                       # 365 or 366
        b0 = np.nanmedian(ndvi[:, :doy_end], axis=1)
        day = np.arange(1, ndvi.shape[1] + 1)
        late = np.where(day[None, :] >= ln.LATE_DOY_START, ndvi, np.nan)
        b1 = np.nanmedian(late, axis=1)
        d0, d1 = (1 + doy_end) / 2.0, (ln.LATE_DOY_START + n) / 2.0
        w = np.clip((day[None, :] - d0) / (d1 - d0)[:, None], 0, 1)
        return b0[:, None] + w * (b1 - b0)[:, None]
    if method == 'p05':
        return np.nanpercentile(ndvi, 5, axis=1)[:, None]
    raise ValueError(f'unknown baseline method: {method!r}')


def model_kwargs(params, base=BASE_BIOME, name=CAL_BIOME, baseline=None):
    """herb_production_daily keyword arguments for a parameter dict, so the map
    run and the plot fit go through the same code (cover=None, pure grassland).
    If params has a 'baseline' method, `baseline` (from lue_npp.ndvi_baseline
    on the same NDVI) is required and the FPAR floor is baseline + ndvi_offset."""
    p = dataclasses.replace(ln.BPLUT_TABLE[base],
                            **{k: float(v) for k, v in params.items() if k in _BPLUT_FIELDS})
    if params.get('baseline'):
        if baseline is None:
            raise ValueError(f"params use a '{params['baseline']}' NDVI baseline; pass baseline=")
        fpar_fn = ln.baseline_fpar(baseline, float(params['ndvi_offset']))
    else:
        fpar_fn = ln.linear_fpar(float(params.get('ndvi_min', ln.NDVI_MIN)))
    return {'bplut': {name: p}, 'pft_biome': {'pfg': name}, 'fpar_fn': fpar_fn}


def daily_agb(py, params, base=BASE_BIOME, clip='daily'):
    """(n, 366) daily aboveground production, kg/ha/day."""
    b = baseline_from_array(py.ndvi, params['baseline']) if params.get('baseline') else None
    kw = model_kwargs(params, base, baseline=b)
    p = kw['bplut'][CAL_BIOME]
    t = ln.mod17_daily(py.ndvi, py.tmin_c, py.tday_c, py.vpd_pa, py.swrad_mj, p, fpar_fn=kw['fpar_fn'])
    npp = ln.npp_from_terms(t['psn_net'], 0.0, clip=clip)
    return ln.npp_to_agb_kg_ha(npp, py.mat[:, None])


def cum_to_doy(daily, doy):
    """Sum days 1..doy (inclusive) of each row of a (n, 366) array."""
    day = np.arange(1, daily.shape[1] + 1)
    return np.where(day[None, :] <= np.asarray(doy)[:, None], np.nan_to_num(daily), 0.0).sum(axis=1)


def predict(py, params, base=BASE_BIOME, to='clip'):
    """Production (kg/ha) from Jan 1 to the clip date (to='clip') or Dec 31 ('year')."""
    doy = py.meta['clip_doy'].values if to == 'clip' else np.full(len(py), 366)
    return cum_to_doy(daily_agb(py, params, base), doy)


def fit(py, y, names, base=BASE_BIOME, start=None, fixed=None):
    """
    Least-squares fit of the parameters in `names` to observed biomass y
    (kg/ha), starting from `start` (default: R18 values with LUEmax scaled
    to match mean biomass); `fixed` overrides other parameters (e.g. NO_VPD).
    Returns (params dict, scipy result).
    """
    p0 = default_params(base)
    p0.update(fixed or {})
    if start:
        p0.update({k: v for k, v in start.items() if k in names})
    if 'lue_max' in names and not (start and 'lue_max' in start):
        p0['lue_max'] *= float(np.mean(y) / np.mean(predict(py, p0, base)))
    scale = np.array([PARAM_INFO[k][0] for k in names])
    lo = np.array([PARAM_INFO[k][1] for k in names]) / scale
    hi = np.array([PARAM_INFO[k][2] for k in names]) / scale
    z0 = np.array([p0[k] for k in names]) / scale
    z0 = np.clip(z0, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))

    def resid(z):
        return predict(py, {**p0, **dict(zip(names, z * scale))}, base) - y

    res = least_squares(resid, z0, bounds=(lo, hi), diff_step=1e-3)
    return {**p0, **dict(zip(names, res.x * scale))}, res


def fit_set(py, y, key, base=BASE_BIOME, start=None):
    """fit() for a named entry of FIT_SETS."""
    names, fixed = FIT_SETS[key]
    return fit(py, y, names, base, start, fixed)


def loyo(py, y, names, base=BASE_BIOME, start=None, fixed=None):
    """Leave-one-year-out predictions for one parameter set. Returns (oof
    array, DataFrame of per-fold parameters)."""
    years = py.meta['Year'].values
    oof = np.full(len(y), np.nan)
    rows = []
    for yr in np.unique(years):
        tr = years != yr
        p, _ = fit(py.subset(tr), y[tr], names, base, start, fixed)
        oof[~tr] = predict(py.subset(~tr), p, base)
        rows.append({'held_out': int(yr), **{k: p[k] for k in names}})
    return oof, pd.DataFrame(rows)


def loyo_set(py, y, key, base=BASE_BIOME, start=None):
    """loyo() for a named entry of FIT_SETS."""
    names, fixed = FIT_SETS[key]
    return loyo(py, y, names, base, start, fixed)


def loyo_scale(x, y, years):
    """LOYO ratio-of-means rescale y ~ b*x (a fair level-corrected baseline)."""
    oof = np.full(len(y), np.nan)
    for yr in np.unique(years):
        tr = years != yr
        oof[~tr] = x[~tr] * y[tr].sum() / x[tr].sum()
    return oof


def loyo_ols(x, y, years):
    """LOYO ordinary least squares y ~ a + b*x (the earlier iAPAR model form)."""
    oof = np.full(len(y), np.nan)
    for yr in np.unique(years):
        tr = (years != yr) & np.isfinite(x)
        b, a = np.polyfit(x[tr], y[tr], 1)
        oof[years == yr] = a + b * x[years == yr]
    return oof


# ---------------------------------------------------------------------------
# RAP at the plots
# ---------------------------------------------------------------------------
def rap_cum_to_doy(rap16, meta, doy_col='clip_doy'):
    """RAP herbaceous production (kg/ha) summed from Jan 1 to each row's doy,
    prorating the 16-day period that contains it. NaN where RAP is missing."""
    r = rap16.assign(her=rap16['afg'] + rap16['pfg'])
    m = meta[['Id', 'Year', doy_col]].reset_index().merge(r, on=['Id', 'Year'], how='left')
    frac = ((m[doy_col] - m['start_doy'] + 1) / (m['end_doy'] - m['start_doy'] + 1)).clip(0, 1)
    tot = (m['her'] * frac).groupby(m['index']).sum(min_count=1)
    return tot.reindex(range(len(meta))).values


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def _basic(o, p):
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok], p[ok]
    sse = ((p - o) ** 2).sum()
    return {'n': int(ok.sum()), 'r': np.corrcoef(o, p)[0, 1], 'r2': 1 - sse / ((o - o.mean()) ** 2).sum(),
            'rmse': np.sqrt(sse / len(o)), 'bias': (p - o).mean(), 'ratio_means': p.mean() / o.mean()}


def score(meta, pred, obs='biomass'):
    """Plot-year, pasture-year mean and CPER year mean skill of `pred`."""
    d = meta[['Year', 'Pasture', obs]].assign(pred=np.asarray(pred))
    d = d[np.isfinite(d['pred'])]
    out = {f'plot_{k}': v for k, v in _basic(d[obs].values, d['pred'].values).items()}
    pyr = d.groupby(['Pasture', 'Year'])[[obs, 'pred']].mean()
    out.update({f'pastyr_{k}': v for k, v in _basic(pyr[obs].values, pyr['pred'].values).items()
                if k in ('n', 'r', 'rmse')})
    yr = d.groupby('Year')[[obs, 'pred']].mean()
    out.update({f'year_{k}': v for k, v in _basic(yr[obs].values, yr['pred'].values).items()
                if k in ('n', 'r', 'rmse')})
    return out


def select_fit_set(cv, tol=0.01, metric='plot_rmse'):
    """The fit set with the fewest parameters whose CV `metric` is within
    `tol` (fraction) of the best one. cv: DataFrame indexed by fit-set name
    with a column `metric` (rows not in FIT_SETS are ignored)."""
    c = cv.loc[[k for k in FIT_SETS if k in cv.index], metric]
    ok = c[c <= c.min() * (1 + tol)].index
    return min(ok, key=lambda k: len(FIT_SETS[k][0]))


def calibration_record(params, key, base=BASE_BIOME, **extra):
    """JSON-safe record of a calibration: every model parameter, plus the
    fit set used and which parameters it fitted or fixed."""
    names, fixed = FIT_SETS[key]
    return {'base_biome': base, 'fit_set': key, 'fitted': list(names), 'fixed': dict(fixed),
            'params': {k: (v if isinstance(v, str) else float(v)) for k, v in params.items()}, **extra}
