"""Test 3: simple tower estimators of the NDVI offset vs the full tower fit.

dNDVI = tower NDVI (HLS 250 m proxy) - early_cummin baseline, per year.
(a) Full fit: LUEmax + offset to weekly tower GPP (as flux_tower.fit_shape),
    all years and each year alone.
(b) Onset threshold: dNDVI on the first day of a 10-day run with 7-day mean
    tower GPP >= X% of that year's peak.
(c) x-intercept: regress weekly GPP / (PAR * Tmin scalar) on weekly dNDVI
    (model structure with VPD off: GPP = LUE * FPAR * PAR * f(Tmin), FPAR
    linear in NDVI above the floor); intercept -a/b is the floor offset.
    Fitted on spring (before the year's GPP peak), fall (after) and both.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import least_squares
from scipy.stats import theilslopes

from common import RESULTS, ROOT, lc, ln, ft, tower_inputs

ndvi_t, met_t, tower = tower_inputs()
tw = tower['gpp_tower']
cal = ft.load_cal_params(ROOT)
YEARS = (2021, 2022, 2023, 2024)

# dNDVI
base = pd.concat([pd.Series(ln.ndvi_baseline(xr.DataArray(ndvi_t[str(y)].values, dims='date',
                                                          coords={'date': ndvi_t[str(y)].index}),
                                             'early_cummin').values, index=ndvi_t[str(y)].index)
                  for y in YEARS])
dndvi = (ndvi_t.reindex(base.index) - base).rename('dndvi')

# (a) full fits
obs = ft.weekly(tw, tower)
wy = np.array([p.start_time.year for p in obs.index])
names = ('lue_max', 'ndvi_offset')
sc = np.array([lc.PARAM_INFO[n][0] for n in names])
lo = np.array([lc.PARAM_INFO[n][1] for n in names]) / sc
hi = np.array([lc.PARAM_INFO[n][2] for n in names]) / sc


def pred(p):
    return ft.weekly(ft.model_gpp(p, ndvi_t, met_t), tower).reindex(obs.index).values


def fit_mask(mask):
    z0 = np.array([cal[n] for n in names]) / sc
    r = least_squares(lambda z: (pred({**cal, **dict(zip(names, z * sc))}) - obs.values)[mask],
                      z0, bounds=(lo, hi), diff_step=1e-3)
    return dict(zip(names, r.x * sc))


full = [{'fit': 'all years', 'n_weeks': len(obs), **fit_mask(np.ones(len(obs), bool))}]
for y in YEARS:
    m = wy == y
    full.append({'fit': str(y), 'n_weeks': int(m.sum()), **fit_mask(m)})
full = pd.DataFrame(full).set_index('fit')
print('== (a) full fit of LUEmax + offset to weekly tower GPP\n', full.round(5).to_string())

# (b) onset threshold
g7 = tw.rolling(7, center=True, min_periods=5).mean()
rows = []
for y in (2022, 2023, 2024):       # 2021 tower data start in May
    gy = g7[str(y)]
    peak = gy.max()
    for pct in (5, 10, 20):
        above = (gy >= pct / 100 * peak).astype(int)
        run = above.rolling(10).sum().shift(-9)          # 10-day run starting at each day
        day = run[(run == 10) & (gy.index.dayofyear > 60)].index[0]
        rows.append({'year': y, 'pct_of_peak': pct, 'onset_date': day.date(),
                     'dndvi_at_onset': float(dndvi[day]), 'ndvi_at_onset': float(ndvi_t[day]),
                     'baseline': float(base[day])})
on = pd.DataFrame(rows)
print('\n== (b) dNDVI on the tower GPP onset date\n', on.round(4).to_string(index=False))
print(on.groupby('pct_of_peak')['dndvi_at_onset'].agg(['mean', 'min', 'max']).round(4).to_string())

# (c) x-intercept on weekly means
p_cal = lc.model_kwargs(cal, baseline=0.0)['bplut'][lc.CAL_BIOME]
d = pd.DataFrame({'gpp': tw, 'dndvi': dndvi, 'par': ln.PAR_FRACTION * met_t['swrad_mj'].to_series(),
                  'ftmin': ln.tmin_scalar(met_t['tmin_c'].to_series(), p_cal),
                  'qc': tower['NEE_VUT_REF_QC']}).loc[ft.FIRST_GOOD:'2024-12-31']
d = d[d.index.month.isin(range(3, 12))]
wk = d.resample('W').mean()
wk = wk[(wk['qc'] >= 0.8) & (wk['ftmin'] > 0.2)].dropna()
wk['eff'] = wk['gpp'] / (wk['par'] * wk['ftmin'])     # = LUE * FPAR (g C / MJ)
peak_day = {y: g7[str(y)].idxmax() for y in YEARS}
wk['branch'] = ['spring' if t <= peak_day[t.year] else 'fall' for t in wk.index]
xr_rows = []
for label, sub in [('all', wk), ('spring', wk[wk.branch == 'spring']), ('fall', wk[wk.branch == 'fall'])]:
    for est in ('ols', 'theil-sen'):
        if est == 'ols':
            b, a = np.polyfit(sub['dndvi'], sub['eff'], 1)
        else:
            b, a, _, _ = theilslopes(sub['eff'], sub['dndvi'])
        xr_rows.append({'branch': label, 'estimator': est, 'n_weeks': len(sub), 'slope': b, 'intercept': a,
                        'x_intercept_offset': -a / b,
                        'r': float(np.corrcoef(sub['dndvi'], sub['eff'])[0, 1])})
xi = pd.DataFrame(xr_rows)
print('\n== (c) x-intercept of weekly GPP/(PAR*f(Tmin)) vs dNDVI\n', xi.round(4).to_string(index=False))
# per year (all branches, Theil-Sen)
py_rows = []
for y in YEARS:
    sub = wk[wk.index.year == y]
    b, a, _, _ = theilslopes(sub['eff'], sub['dndvi'])
    py_rows.append({'year': y, 'n_weeks': len(sub), 'x_intercept_offset': -a / b})
print(pd.DataFrame(py_rows).round(4).to_string(index=False))

full.to_csv(os.path.join(RESULTS, 'test3_full_fits.csv')); on.to_csv(os.path.join(RESULTS, 'test3_onset.csv'), index=False); xi.to_csv(os.path.join(RESULTS, 'test3_xint.csv'), index=False)
wk.to_csv(os.path.join(RESULTS, 'test3_weekly.csv'))
