"""
Model GPP vs eddy covariance GPP at the NEON CPER flux tower (AmeriFlux US-xCP,
pasture 23W, light grazing).

Inputs (data/training/lue/flux/):
  AMF_US-xCP_FLUXNET_FLUXMET_DD_2019-2024_v1.3_r1.csv   FLUXNET-1F daily
      (ONEFlux; CC-BY-4.0, DOI 10.17190/AMF/1985436). Usable from May 2021;
      2019-2020 are mostly gaps.
  us_xcp_hls_scenes_2018_2024.csv   per-scene HLS NDVI around the tower
      (ee_lue_extracts.py tower_scenes). A proxy for the hls_nrt NDVI, which
      only exists on Atlas.
  us_xcp_gridmet_2018_2024.nc   gridMET at the tower; git-ignored, so it is
      downloaded on first use.

Run from production/:  python flux_tower.py   (prints the comparison tables)

Result (2026-12-14): the CPER-calibrated model matches the tower's year-to-year
range (8-day slope 1.12, r 0.92), where RAP's GR_L30 parameters compress it
(slope 0.59). But its season is late: 29% of the tower's Apr 1-May 15 GPP, and
1.8x the tower in Aug-Sep. Refitting the shape to the tower favours a steep VPD
ramp (about 2.2-2.85 kPa) and a near-zero NDVI offset.

Two-stage test (two_stage(): shape from the tower, LUEmax refit to the clips):
- The tower's offset-only shape (offset 0.021) gives clip LOYO RMSE 391,
  against 397 for the clip-only fit, and year RMSE 165 against 179: a modest gain.
- Adding the tower's VPD ramp hurts the clips (LOYO 431, year r 0.86). It
  penalises warm productive years (2019, 2021) and boosts 2015.
- The clip-fitted LUEmax is 1.21-1.25x the tower-fitted one for every shape.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lue_npp as ln          # noqa: E402
import lue_calibrate as lc    # noqa: E402

TOWER = {'site': 'US-xCP', 'lon': -104.7456, 'lat': 40.8155, 'elev_m': 1654.0, 'pasture': '23W'}
FLUX_DIR = 'data/training/lue/flux'
FLUX_DD_CSV = f'{FLUX_DIR}/AMF_US-xCP_FLUXNET_FLUXMET_DD_2019-2024_v1.3_r1.csv'
HLS_SCENES_CSV = f'{FLUX_DIR}/us_xcp_hls_scenes_2018_2024.csv'
TOWER_GRIDMET_NC = f'{FLUX_DIR}/us_xcp_gridmet_2018_2024.nc'
NDVI_START, NDVI_END = '2018-01-01', '2024-12-31'
FIRST_GOOD = '2021-05-01'    # tower coverage is poor before this
COMPARE_YEARS = (2021, 2022, 2023, 2024)
CAL_JSON = 'utilization/outputs/cper_lue_calibration_zarr.json'
VPD_ON = {'vpd_min': 828.54, 'vpd_max': 7697.52}   # GR_L30 values


def _path(repo_root, rel):
    return os.path.join(repo_root, rel)


def load_tower_daily(repo_root):
    """Daily FLUXNET-1F data (date index). gpp_tower = mean of the night-time
    and daytime partitioned GPP (VUT_REF), g C m-2 d-1."""
    t = pd.read_csv(_path(repo_root, FLUX_DD_CSV), na_values=[-9999])
    t.index = pd.to_datetime(t['TIMESTAMP'].astype(str))
    t.index.name = 'date'
    t['gpp_tower'] = t[['GPP_NT_VUT_REF', 'GPP_DT_VUT_REF']].mean(axis=1)
    return t


def tower_ndvi_daily(repo_root, radius=250, min_clear=0.8, outlier=0.05, window=15):
    """Daily NDVI at the tower from the HLS scenes: scenes with at least
    min_clear of the buffer clear, low outliers (more than `outlier` below a
    5-scene rolling median, i.e. residual cloud or snow) dropped, linear
    interpolation to days, then a centred `window`-day running mean."""
    s = pd.read_csv(_path(repo_root, HLS_SCENES_CSV), parse_dates=['date'])
    s = s[(s[f'n_{radius}'] >= min_clear * s[f'ntot_{radius}']) & s[f'ndvi_{radius}'].notna()]
    d = s.groupby('date')[f'ndvi_{radius}'].mean()
    med = d.rolling(5, center=True, min_periods=3).median()
    d = d[(d - med) > -outlier]
    idx = pd.date_range(NDVI_START, NDVI_END)
    daily = d.reindex(d.index.union(idx)).interpolate('time').reindex(idx)
    return daily.rolling(window, center=True, min_periods=1).mean().rename('ndvi')


def load_tower_met(repo_root):
    """gridMET at the tower with R18's tday_c and vpd_pa; cached as a git-ignored .nc."""
    path = _path(repo_root, TOWER_GRIDMET_NC)
    if not os.path.exists(path):
        print(f'{path} not found; downloading gridMET')
        met = ln.load_gridmet((TOWER['lon'], TOWER['lat'], TOWER['lon'], TOWER['lat']),
                              NDVI_START, NDVI_END, buffer_deg=0.05)
        met = ln.add_r18_met(met.interp(lat=TOWER['lat'], lon=TOWER['lon']), TOWER['elev_m'])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        met.to_netcdf(path)
    with xr.open_dataset(path) as ds:
        return ds.load()


def load_cal_params(repo_root):
    return json.load(open(_path(repo_root, CAL_JSON)))['params']


def rap_params():
    """RAP-faithful GR_L30: linear FPAR with the fixed 0.03 floor, VPD on."""
    return lc.default_params()


def model_gpp(params, ndvi, met, years=COMPARE_YEARS):
    """Daily model GPP (g C m-2 d-1) for calendar years `years`. A params
    'baseline' method is applied per year, as in the map run."""
    out = []
    for y in years:
        nd = ndvi[str(y)]
        m = met.sel(date=nd.index)
        b = None
        if params.get('baseline'):
            b = ln.ndvi_baseline(xr.DataArray(nd.values, dims='date', coords={'date': nd.index}),
                                 params['baseline']).values
        kw = lc.model_kwargs(params, baseline=b)
        t = ln.mod17_daily(nd.values, m.tmin_c.values, m.tday_c.values, m.vpd_pa.values, m.swrad_mj.values,
                           kw['bplut'][lc.CAL_BIOME], fpar_fn=kw['fpar_fn'])
        out.append(pd.Series(t['gpp'], index=nd.index))
    return pd.concat(out)


def weekly(s, tower, min_qc=0.8, months=range(3, 12)):
    """Weekly means over the well-measured period: weeks from FIRST_GOOD, in
    `months`, with mean NEE_VUT_REF_QC >= min_qc."""
    ok = (s.index >= FIRST_GOOD) & s.index.month.isin(list(months))
    wk = s.index.to_period('W')
    qc = tower['NEE_VUT_REF_QC'].reindex(s.index)[ok].groupby(wk[ok]).mean()
    return s[ok].groupby(wk[ok]).mean()[qc >= min_qc]


def season_share(s, dates=('04-30', '05-15', '06-01', '06-15', '07-15')):
    """Share of each year's total reached by each date, plus the 10% and 50% days."""
    rows = []
    for y, g in s.groupby(s.index.year):
        cs = g.cumsum() / g.sum()
        rows.append({'year': y, **{d: float(cs[f'{y}-{d}']) for d in dates},
                     'doy_10pct': int(cs.searchsorted(0.1)) + 1, 'doy_50pct': int(cs.searchsorted(0.5)) + 1})
    return pd.DataFrame(rows).set_index('year')


def compare(repo_root, series):
    """Comparison tables for model GPP series (dict name -> daily Series)
    against the tower. Returns dict of DataFrames."""
    tower = load_tower_daily(repo_root)
    obs = tower['gpp_tower']
    allx = pd.DataFrame({'tower': obs, 'tower_nt': tower['GPP_NT_VUT_REF'], 'tower_dt': tower['GPP_DT_VUT_REF'],
                         **series}).loc[FIRST_GOOD:f'{COMPARE_YEARS[-1]}-12-31']
    out = {'annual': allx.groupby(allx.index.year).sum(),
           'monthly': allx.groupby([allx.index.year, allx.index.month]).sum()}
    g = allx[allx.index.month.isin(range(4, 11))].assign(qc=tower['NEE_VUT_REF_QC'])
    w = g.resample('8D').mean()             # same bins for GPP and QC
    w = w[w['qc'] >= 0.8].dropna()
    rows = []
    for name in series:
        for ref in ('tower', 'tower_nt', 'tower_dt'):
            rows.append({'model': name, 'ref': ref, 'n': len(w), 'r': np.corrcoef(w[name], w[ref])[0, 1],
                         'slope': np.polyfit(w[ref], w[name], 1)[0], 'ratio_of_means': w[name].mean() / w[ref].mean(),
                         'rmse': np.sqrt(((w[name] - w[ref]) ** 2).mean())})
    out['eight_day'] = pd.DataFrame(rows)
    full = allx.loc['2022-01-01':]
    out['timing'] = pd.concat({c: season_share(full[c]) for c in ['tower'] + list(series)})
    return out


def fit_shape(repo_root, ndvi, met, names, fixed=None, start=None, loyo=True):
    """Least-squares fit of parameters `names` to weekly tower GPP, starting
    from the CPER calibration (or `start`) with `fixed` overrides. Returns
    (params, leave-one-year-out weekly predictions or None, weekly obs)."""
    tower = load_tower_daily(repo_root)
    p0 = {**(start or load_cal_params(repo_root)), **(fixed or {})}
    obs = weekly(tower['gpp_tower'], tower)
    years = np.array([p.start_time.year for p in obs.index])
    sc = np.array([lc.PARAM_INFO[n][0] for n in names])
    lo = np.array([lc.PARAM_INFO[n][1] for n in names]) / sc
    hi = np.array([lc.PARAM_INFO[n][2] for n in names]) / sc

    def pred(p):
        return weekly(model_gpp(p, ndvi, met), tower).reindex(obs.index).values

    def one(mask):
        z0 = np.clip(np.array([p0[n] for n in names]) / sc, lo + 1e-6, hi - 1e-6)
        r = least_squares(lambda z: (pred({**p0, **dict(zip(names, z * sc))}) - obs.values)[mask],
                          z0, bounds=(lo, hi), diff_step=1e-3)
        return {**p0, **dict(zip(names, r.x * sc))}

    p = one(np.ones(len(obs), bool))
    oof = None
    if loyo:
        oof = pd.Series(np.nan, index=obs.index)
        for y in np.unique(years):
            oof[years == y] = pred(one(years != y))[years == y]
    return p, oof, obs


SHAPE_SETS = {
    'lue only': (('lue_max',), {}),
    'lue + offset': (('lue_max', 'ndvi_offset'), {}),
    'lue + offset + Tmin ramp': (('lue_max', 'ndvi_offset', 'tmin_min', 'tmin_max'), {}),
    'lue + offset + VPD ramp': (('lue_max', 'ndvi_offset', 'vpd_min', 'vpd_max'), VPD_ON),
    'lue + offset + Tmin + VPD': (('lue_max', 'ndvi_offset', 'tmin_min', 'tmin_max', 'vpd_min', 'vpd_max'), VPD_ON),
}


def shape_table(repo_root, ndvi, met):
    """LOYO skill and seasonal ratios for the current calibration and each SHAPE_SETS refit."""
    tower = load_tower_daily(repo_root)
    obs_d = tower['gpp_tower']
    cal = load_cal_params(repo_root)
    rows = []
    for name, spec in [('current calibration (no refit)', None)] + list(SHAPE_SETS.items()):
        if spec is None:
            p, obs = cal, weekly(obs_d, tower)
            oof = weekly(model_gpp(cal, ndvi, met), tower).reindex(obs.index)
        else:
            p, oof, obs = fit_shape(repo_root, ndvi, met, *spec)
        full = model_gpp(p, ndvi, met)
        rows.append({'model': name,
                     **{k: p[k] for k in (spec[0] if spec else ())},
                     'loyo_rmse': float(np.sqrt(np.mean((oof - obs) ** 2))),
                     'loyo_r': float(np.corrcoef(oof, obs)[0, 1]),
                     'spring_ratio_2022_24': _spring(full) / _spring(obs_d),
                     'aug_sep_ratio': _late(full) / _late(obs_d),
                     'annual_ratio_2022_24': full.loc['2022':'2024'].sum() / obs_d.loc['2022':'2024'].sum()})
    return pd.DataFrame(rows).set_index('model')


TWO_STAGE_SHAPES = ('lue + offset', 'lue + offset + Tmin ramp', 'lue + offset + VPD ramp',
                    'lue + offset + Tmin + VPD')


def _spring(s):
    """Apr 1-May 15 total over 2022-2024."""
    return s[(s.index.month == 4) | ((s.index.month == 5) & (s.index.day <= 15))].loc['2022':'2024'].sum()


def _late(s):
    """Aug-Sep total over the well-measured period."""
    return s[s.index.month.isin([8, 9])].loc[FIRST_GOOD:].sum()


def two_stage(repo_root, ndvi, met, shape_names=TWO_STAGE_SHAPES, py=None):
    """
    Two-stage calibration: shape from the tower, level from the clips.

    Stage 1 fits each SHAPE_SETS entry in `shape_names` to weekly tower GPP
    (all years), keeping everything except lue_max. Stage 2 refits lue_max
    only to the caged CARM clips (plot CSV NDVI, 2014-2022 unless `py` is
    given), with leave-one-year-out CV. The clip-only calibration (FIT_SETS
    'base_novpd') is the reference row. The tower never sees the clips, so
    the clip CV stays a fair test.

    Returns (summary DataFrame by model, year-mean DataFrame of observed and
    LOYO-predicted clip biomass).
    """
    tower = load_tower_daily(repo_root)
    tw = tower['gpp_tower']
    if py is None:
        py = lc.build_plot_years(lc.load_clips(repo_root), lc.load_plot_ndvi_csv(repo_root),
                                 lc.load_met(repo_root), lc.load_plot_attrs(repo_root))
    y = py.meta['biomass'].values
    yrs = py.meta['Year'].values
    clip = pd.read_csv(_path(repo_root, lc.CLIP_CSV))[['Id', 'Year', 'AG', 'Total_Biomass']]
    ag = py.meta[['Id', 'Year']].merge(clip, on=['Id', 'Year'], how='left')
    ag_q = pd.qcut((ag['AG'] / ag['Total_Biomass']).rank(method='first'), 4,
                   labels=['Q1', 'Q2', 'Q3', 'Q4']).values

    specs = [('clip-only (current)', None)]
    for name in shape_names:
        shp, _, _ = fit_shape(repo_root, ndvi, met, *SHAPE_SETS[name], loyo=False)
        specs.append(('tower: ' + name.replace('lue + ', ''), shp))

    rows, years = [], {'obs': pd.Series(y).groupby(yrs).mean()}
    for name, shp in specs:
        if shp is None:
            names, fixed = lc.FIT_SETS['base_novpd']
            tower_lue = np.nan
        else:
            names, fixed = ('lue_max',), {k: v for k, v in shp.items() if k != 'lue_max'}
            tower_lue = shp['lue_max']
        p, _ = lc.fit(py, y, names, fixed=fixed)
        oof, _ = lc.loyo(py, y, names, fixed=fixed)
        d = lc.daily_agb(py, p)
        pin = lc.cum_to_doy(d, py.meta['clip_doy'].values)
        season = lc.cum_to_doy(d, np.full(len(py), 366)).mean()
        ym = pd.DataFrame({'y': y, 'o': oof, 'Year': yrs}).groupby('Year').mean()
        years[name] = ym['o']
        g = model_gpp(p, ndvi, met)
        bq = pd.Series(pin - y).groupby(ag_q).mean()
        rows.append({'model': name, 'lue_clip': p['lue_max'], 'lue_tower': tower_lue,
                     'clip_to_tower_lue': p['lue_max'] / tower_lue,
                     **{k: p[k] for k in ('ndvi_offset', 'vpd_min', 'vpd_max', 'tmin_min', 'tmin_max')},
                     'insample_rmse': float(np.sqrt(np.mean((pin - y) ** 2))),
                     'loyo_rmse': float(np.sqrt(np.mean((oof - y) ** 2))),
                     'loyo_r': float(np.corrcoef(oof, y)[0, 1]),
                     'year_r': float(np.corrcoef(ym['o'], ym['y'])[0, 1]),
                     'year_rmse': float(np.sqrt(((ym['o'] - ym['y']) ** 2).mean())),
                     'plots_may15': lc.cum_to_doy(d, np.full(len(py), 135)).mean(),
                     'plots_jun01': lc.cum_to_doy(d, np.full(len(py), 152)).mean(),
                     'plots_season': season, 'plots_post_clip_share': 1 - pin.mean() / season,
                     'tower_annual_ratio_2022_24': g.loc['2022':'2024'].sum() / tw.loc['2022':'2024'].sum(),
                     'tower_spring_ratio': _spring(g) / _spring(tw),
                     'tower_aug_sep_ratio': _late(g) / _late(tw),
                     'clip_bias_ag_q1': bq['Q1'], 'clip_bias_ag_q4': bq['Q4']})
    return pd.DataFrame(rows).set_index('model'), pd.DataFrame(years)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    ndvi = tower_ndvi_daily(root)
    met = load_tower_met(root)
    series = {'cal': model_gpp(load_cal_params(root), ndvi, met), 'rap': model_gpp(rap_params(), ndvi, met)}
    res = compare(root, series)
    for k in ('annual', 'eight_day', 'timing'):
        print(f'\n== {k}\n', res[k].round(3).to_string())
    print('\n== shape refits to the tower (weekly, leave one year out)\n', shape_table(root, ndvi, met).round(4).to_string())
    summ, yrs = two_stage(root, ndvi, met)
    print('\n== two-stage: tower shape, clip LUE (clip LOYO)\n', summ.T.to_string(float_format=lambda v: f'{v:.4g}'))
    print('\n== two-stage: clip year means, observed vs LOYO\n', yrs.round(0).to_string())
