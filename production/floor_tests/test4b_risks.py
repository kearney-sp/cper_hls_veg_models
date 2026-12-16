"""Risk checks for the two-branch floor, at the fitted clip parameters.
1. Phantom production: NDVI flat at the plot's Jan-Mar median (+ smoothed noise).
2. Grazing confound: plot NDVI lowered by a grazing drop (ramp to -drop over
   14 days from June 1, held), as a grazed pixel would look. Production should
   ideally not fall much (removal is not lost growth); compare the loss.
"""
import os
import sys
import numpy as np, pandas as pd
sys.argv = ['x']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test4_two_branch.py')).read().split('VARIANTS = ')[0])   # reuse helpers and inputs, no runs

fits = {}
for rule, par in [('const', 0.0), ('peak', 0.02), ('slope', 0.01)]:
    fits[(rule, par)] = fit_clips(np.ones(len(y), bool), rule, par)

rng = np.random.default_rng(0)
b0 = np.nanmedian(py.ndvi[:, :90], axis=1)[:, None]
noise = pd.DataFrame(rng.normal(0, 0.012, py.ndvi.shape).T).rolling(15, center=True, min_periods=1).mean().values.T
day = np.arange(1, 367)[None, :]
rows = []
for (rule, par), p in fits.items():
    full = lambda nd: lc.cum_to_doy(Inputs(nd, py.tmin_c, py.tday_c, py.vpd_pa, py.swrad_mj, py.mat)
                                    .agb(*p, rule, par), np.full(len(py), 366)).mean()
    base = full(py.ndvi)
    r = {'variant': f'{rule} {par}', 'o_spring': p[1], 'o_fall': p[2], 'annual_actual': base,
         'phantom_flat': full(np.broadcast_to(b0, py.ndvi.shape).copy()),
         'phantom_flat_noise': full(b0 + noise)}
    for drop in (0.02, 0.05):
        g = np.clip((day - 152) / 14, 0, 1) * drop
        r[f'graze_{drop}_loss_pct'] = 100 * (1 - full(py.ndvi - g) / base)
    for drop in (0.03, 0.06):   # season-long: linear decline Jun 1 - Sep 30, held after
        g = np.clip((day - 152) / (273 - 152), 0, 1) * drop
        r[f'seasonlong_{drop}_loss_pct'] = 100 * (1 - full(py.ndvi - g) / base)
    rows.append(r)
out = pd.DataFrame(rows).set_index('variant')
out.to_csv(os.path.join(RESULTS, 'test4b_risks.csv'))
print(out.round(3).to_string())
