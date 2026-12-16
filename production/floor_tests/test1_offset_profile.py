"""Test 1: how sensitive is clip skill to the NDVI offset?

Offset fixed on a grid; LUEmax refit (in-sample and leave-one-year-out).
Also records season shape against the tower at each offset (with the
clip-fitted LUEmax, so ratios include the ~1.2x clip/tower level gap) and the
early-season production at the plots.
"""
import os

import numpy as np
import pandas as pd

from common import RESULTS, FIXED, NAMES, ROOT, ag_quartile, ft, lc, plot_years, tower_inputs

py, y = plot_years()
aq = ag_quartile(py)
ndvi_t, met_t, tower = tower_inputs()
tw = tower['gpp_tower']
obs_w = ft.weekly(tw, tower)

# reference: both parameters free
pfree, _ = lc.fit(py, y, NAMES, fixed=FIXED)
oof_free, folds = lc.loyo(py, y, NAMES, fixed=FIXED)
print(f"free fit (CSV NDVI): offset {pfree['ndvi_offset']:.4f}, LUEmax {pfree['lue_max']:.5f}, "
      f"LOYO RMSE {np.sqrt(np.mean((oof_free - y) ** 2)):.1f}")
print('per-fold offsets:', folds['ndvi_offset'].round(4).tolist())

rows = []
for off in np.round(np.arange(-0.02, 0.0651, 0.005), 4):
    fx = {**FIXED, 'ndvi_offset': float(off)}
    p, _ = lc.fit(py, y, ('lue_max',), fixed=fx)
    oof, _ = lc.loyo(py, y, ('lue_max',), fixed=fx)
    s = lc.score(py.meta, oof)
    d = lc.daily_agb(py, p)
    pin = lc.cum_to_doy(d, py.meta['clip_doy'].values)
    bq = pd.Series(pin - y).groupby(aq).mean()
    g = ft.model_gpp(p, ndvi_t, met_t)
    gw = ft.weekly(g, tower).reindex(obs_w.index)
    rows.append({'offset': off, 'lue_max': p['lue_max'],
                 'loyo_rmse': s['plot_rmse'], 'loyo_r2': s['plot_r2'],
                 'pastyr_rmse': s['pastyr_rmse'], 'year_rmse': s['year_rmse'], 'year_r': s['year_r'],
                 'plots_may15': lc.cum_to_doy(d, np.full(len(py), 135)).mean(),
                 'bias_agQ1': bq['Q1'], 'bias_agQ4': bq['Q4'],
                 'tower_wk_r': float(np.corrcoef(gw, obs_w)[0, 1]),
                 'tower_spring': ft._spring(g) / ft._spring(tw),
                 'tower_augsep': ft._late(g) / ft._late(tw),
                 'tower_annual': g.loc['2022':'2024'].sum() / tw.loc['2022':'2024'].sum()})
prof = pd.DataFrame(rows).set_index('offset')
prof['d_rmse_vs_best'] = prof['loyo_rmse'] - prof['loyo_rmse'].min()
print(prof.round(4).to_string())
prof.to_csv(os.path.join(RESULTS, 'test1_offset_profile.csv'))
