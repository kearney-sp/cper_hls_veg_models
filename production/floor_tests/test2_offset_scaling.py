"""Test 2: what does the 0.03 offset correspond to, and does a scaled offset
(k x a per-plot-year NDVI statistic) beat a constant one at CPER?

Statistics (all computable from NDVI anywhere):
  sd_dorm    SD of daily (less-smoothed) NDVI, Jan-Mar
  iqr_dorm   p90 - p50 of daily NDVI, Jan-Mar (spread above the baseline)
  b0         Jan-Mar median of smoothed NDVI (the baseline level)
  amp_year   season max - b0 (needs the whole season; not in-season usable)
  amp_clim   plot mean of amp_year over all years (usable in-season)
Each scaled model has 2 parameters (LUEmax, k), like base_novpd.
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from common import RESULTS, FIXED, NAMES, ROOT, lc, plot_years, predict_rows, tower_inputs, ft

py, y = plot_years()
yrs = py.meta['Year'].values

# less-smoothed daily NDVI on the same rows
raw = lc.load_plot_ndvi_csv(ROOT, col='NDVI').pivot_table(index='Date', columns='Id', values='NDVI')
sd, iqr = [], []
for i, r in py.meta.iterrows():
    v = raw.loc[f"{r['Year']}-01-01":f"{r['Year']}-03-31", r['Id']].dropna().values
    sd.append(v.std()); iqr.append(np.percentile(v, 90) - np.percentile(v, 50))
st = pd.DataFrame({'sd_dorm': sd, 'iqr_dorm': iqr,
                   'b0': np.nanmedian(py.ndvi[:, :90], axis=1),
                   'amp_year': np.nanmax(py.ndvi, axis=1) - np.nanmedian(py.ndvi[:, :90], axis=1)})
st['amp_clim'] = st.groupby(py.meta['Id'].values)['amp_year'].transform('mean')

print('== spread of the statistics across plot-years (CSV NDVI)')
q = st.describe(percentiles=[.1, .5, .9]).T[['mean', '10%', '50%', '90%']]
q['cv'] = st.std() / st.mean()
q['0.03_in_units'] = 0.03 / q['50%']
print(q.round(4).to_string())
print('\ncorrelation of statistics:\n', st.corr().round(2).to_string())


def fit_scaled(m, stat):
    """Fit LUEmax and k for offset = k * stat on rows m."""
    s = stat[m]
    k0 = 0.03 / np.median(stat)
    sub = py.subset(m)

    def resid(z):
        return predict_rows(sub, z[0] * 1e-3, z[1] * k0 * s) - y[m]
    r = least_squares(resid, [1.5, 1.0], bounds=([0.1, -5], [5, 10]), diff_step=1e-3)
    return r.x[0] * 1e-3, r.x[1] * k0


def loyo_scaled(stat):
    oof = np.full(len(y), np.nan)
    ks = []
    for yr in np.unique(yrs):
        tr = yrs != yr
        lue, k = fit_scaled(tr, stat)
        oof[~tr] = predict_rows(py.subset(~tr), lue, k * stat[~tr])
        ks.append(k)
    lue, k = fit_scaled(np.ones(len(y), bool), stat)
    return oof, lue, k, ks


rows = []
# reference: constant offset (base_novpd)
oof_c, _ = lc.loyo(py, y, NAMES, fixed=FIXED)
pc, _ = lc.fit(py, y, NAMES, fixed=FIXED)
rows.append({'model': 'constant offset', 'k': pc['ndvi_offset'], 'lue_max': pc['lue_max'],
             **lc.score(py.meta, oof_c)})
for c in st.columns:
    oof, lue, k, ks = loyo_scaled(st[c].values)
    rows.append({'model': f'offset = k * {c}', 'k': k, 'lue_max': lue, 'k_fold_cv': np.std(ks) / np.mean(ks),
                 'implied_offset_p10': k * np.percentile(st[c], 10), 'implied_offset_p90': k * np.percentile(st[c], 90),
                 **lc.score(py.meta, oof)})
res = pd.DataFrame(rows).set_index('model')
print('\n== LOYO on clips\n', res[['k', 'lue_max', 'k_fold_cv', 'implied_offset_p10', 'implied_offset_p90',
                                    'plot_rmse', 'plot_r2', 'pastyr_rmse', 'year_rmse']].round(4).to_string())
res.to_csv(os.path.join(RESULTS, 'test2_offset_scaling.csv'))

# the same statistics at the tower, from the raw HLS scenes (250 m)
s = pd.read_csv(f'{ROOT}/{ft.HLS_SCENES_CSV}', parse_dates=['date'])
s = s[(s['n_250'] >= 0.8 * s['ntot_250']) & s['ndvi_250'].notna()]
d = s.groupby('date')['ndvi_250'].mean()
d = d[(d - d.rolling(5, center=True, min_periods=3).median()) > -0.05]
ndvi_t, _, _ = tower_inputs()
trows = []
for yr in range(2018, 2025):
    dj = d[f'{yr}-01-01':f'{yr}-03-31']
    nt = ndvi_t[str(yr)]
    b0 = nt[:f'{yr}-03-31'].median()
    trows.append({'year': yr, 'n_dorm_scenes': len(dj), 'sd_dorm_scenes': dj.std(),
                  'iqr_dorm_scenes': dj.quantile(.9) - dj.quantile(.5), 'b0': b0, 'amp_year': nt.max() - b0})
tt = pd.DataFrame(trows).set_index('year')
print('\n== tower (raw HLS scenes for dormant spread, smoothed daily for b0/amp)\n', tt.round(4).to_string())
print('\n0.021 (tower fit) and 0.031 (zarr clip fit) in tower units (median over years):')
for c in ['sd_dorm_scenes', 'iqr_dorm_scenes', 'amp_year']:
    m = tt[c].median()
    print(f'  {c}: 0.021 = {0.021 / m:.2f} x, 0.031 = {0.031 / m:.2f} x')
