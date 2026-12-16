"""Test 4: a two-branch (phase-dependent) NDVI floor.

floor_t = baseline_t + o_spring * (1 - w_t) + o_fall * w_t, with w_t in [0, 1]
the senescence weight, computed from past days only (works in-season):
  peak   w = clip((running max of NDVI since DOY 91 - NDVI) / delta, 0, 1)
  slope  w = clip(0.5 - (NDVI_t - NDVI_{t-14}) / (2 eps), 0, 1)
DOY 1-90 (the baseline window, dormant) uses the fall branch (w = 1), so a
negative spring offset can't make winter production.
Constant offset = both branches equal (reproduces base_novpd).

Scored on: clip LOYO (LUEmax, o_spring, o_fall free); tower weekly GPP
(pooled fit and leave-one-year-out); two-stage (offsets from the tower,
LUEmax refit to clips, clip LOYO).
"""
import dataclasses

import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from common import RESULTS, ROOT, ag_quartile, ft, lc, ln, plot_years, tower_inputs

DORM_END = ln.EARLY_DOY_END      # 90
P_GR = ln.BPLUT_TABLE[lc.BASE_BIOME]


def senescence_weight(ndvi, rule, par):
    n, d = ndvi.shape
    day = np.arange(1, d + 1)[None, :]
    if rule == 'const':
        w = np.zeros_like(ndvi)
    elif rule == 'peak':
        x = np.where(day > DORM_END, np.nan_to_num(ndvi, nan=-np.inf), -np.inf)
        m = np.maximum.accumulate(x, axis=1)
        w = np.clip((m - ndvi) / par, 0, 1)
    elif rule == 'slope':
        lag = np.full_like(ndvi, np.nan)
        lag[:, 14:] = ndvi[:, :-14]
        w = np.clip(0.5 - (ndvi - lag) / (2 * par), 0, 1)
    else:
        raise ValueError(rule)
    w = np.where(day <= DORM_END, 1.0, w)
    return np.nan_to_num(w, nan=1.0)


class Inputs:
    """ndvi and met as (n, 366) arrays + mat (n,)."""
    def __init__(self, ndvi, tmin, tday, vpd, sw, mat):
        self.ndvi, self.tmin, self.tday, self.vpd, self.sw, self.mat = ndvi, tmin, tday, vpd, sw, mat
        self.base = lc.baseline_from_array(ndvi, 'early_cummin')
        self._w = {}

    def w(self, rule, par):
        k = (rule, par)
        if k not in self._w:
            self._w[k] = senescence_weight(self.ndvi, rule, par)
        return self._w[k]

    def terms(self, lue, o_s, o_f, rule, par):
        p = dataclasses.replace(P_GR, lue_max=float(lue), vpd_min=1e9, vpd_max=1e9 + 1)
        w = self.w(rule, par)
        floor = self.base + o_s * (1 - w) + o_f * w
        return ln.mod17_daily(self.ndvi, self.tmin, self.tday, self.vpd, self.sw, p,
                              fpar_fn=ln.baseline_fpar(floor, 0.0))

    def agb(self, *a):
        npp = ln.npp_from_terms(self.terms(*a)['psn_net'], 0.0, clip='daily')
        return ln.npp_to_agb_kg_ha(npp, self.mat[:, None])

    def subset(self, m):
        s = Inputs.__new__(Inputs)
        for k in ('ndvi', 'tmin', 'tday', 'vpd', 'sw', 'mat', 'base'):
            setattr(s, k, getattr(self, k)[m])
        s._w = {k: v[m] for k, v in self._w.items()}
        return s


# ---------------------------------------------------------------- plots
py, y = plot_years()
yrs = py.meta['Year'].values
doy = py.meta['clip_doy'].values
aq = ag_quartile(py)
P = Inputs(py.ndvi, py.tmin_c, py.tday_c, py.vpd_pa, py.swrad_mj, py.mat)

# ---------------------------------------------------------------- tower
ndvi_t, met_t, tower = tower_inputs()
tw = tower['gpp_tower']
TY = (2021, 2022, 2023, 2024)
arr = {k: np.full((len(TY), 366), np.nan) for k in ('ndvi', 'tmin_c', 'tday_c', 'vpd_pa', 'swrad_mj')}
tdates = []
for i, yr in enumerate(TY):
    dts = ln.year_dates(yr)
    arr['ndvi'][i, :len(dts)] = ndvi_t.reindex(dts).values
    m = met_t.sel(date=dts)
    for k in ('tmin_c', 'tday_c', 'vpd_pa', 'swrad_mj'):
        arr[k][i, :len(dts)] = m[k].values
    tdates.append(dts)
T = Inputs(arr['ndvi'], arr['tmin_c'], arr['tday_c'], arr['vpd_pa'], arr['swrad_mj'], np.zeros(len(TY)))
obs_w = ft.weekly(tw, tower)
wyear = np.array([p.start_time.year for p in obs_w.index])


def tower_gpp(lue, o_s, o_f, rule, par):
    g = T.terms(lue, o_s, o_f, rule, par)['gpp']
    return pd.concat([pd.Series(g[i, :len(d)], index=d) for i, d in enumerate(tdates)])


def tower_weekly(*a):
    return ft.weekly(tower_gpp(*a), tower).reindex(obs_w.index).values


# ---------------------------------------------------------------- fitting
SC = np.array([1e-3, 0.01, 0.01])
LO, HI = np.array([0.1, -6.0, -6.0]), np.array([5.0, 10.0, 10.0])


def fit_clips(m, rule, par, fixed_offsets=None):
    sub = P.subset(m)
    if fixed_offsets is not None:                    # LUEmax only
        o_s, o_f = fixed_offsets
        f = lambda z: lc.cum_to_doy(sub.agb(z[0] * 1e-3, o_s, o_f, rule, par), doy[m]) - y[m]
        r = least_squares(f, [1.5], bounds=([0.1], [5.0]), diff_step=1e-3)
        return r.x[0] * 1e-3, o_s, o_f
    if rule == 'const':
        f = lambda z: lc.cum_to_doy(sub.agb(z[0] * 1e-3, z[1] * .01, z[1] * .01, rule, par), doy[m]) - y[m]
        r = least_squares(f, [1.5, 3.0], bounds=(LO[:2], HI[:2]), diff_step=1e-3)
        return r.x[0] * 1e-3, r.x[1] * .01, r.x[1] * .01
    f = lambda z: lc.cum_to_doy(sub.agb(*(z * SC), rule, par), doy[m]) - y[m]
    r = least_squares(f, [1.5, 2.0, 3.0], bounds=(LO, HI), diff_step=1e-3)
    return tuple(r.x * SC)


def loyo_clips(rule, par, fixed_offsets=None):
    oof = np.full(len(y), np.nan)
    folds = []
    for yr in np.unique(yrs):
        tr = yrs != yr
        p = fit_clips(tr, rule, par, fixed_offsets)
        oof[~tr] = lc.cum_to_doy(P.subset(~tr).agb(*p, rule, par), doy[~tr])
        folds.append(p)
    return oof, np.array(folds)


def fit_tower(mask, rule, par):
    def f(z):
        o_s, o_f = (z[1] * .01, z[1] * .01) if rule == 'const' else (z[1] * .01, z[2] * .01)
        return (tower_weekly(z[0] * 1e-3, o_s, o_f, rule, par) - obs_w.values)[mask]
    z0, lo, hi = ([1.2, 2.0], LO[:2], HI[:2]) if rule == 'const' else ([1.2, 0.0, 2.0], LO, HI)
    r = least_squares(f, z0, bounds=(lo, hi), diff_step=1e-3)
    o = (r.x[1] * .01, r.x[1] * .01) if rule == 'const' else (r.x[1] * .01, r.x[2] * .01)
    return r.x[0] * 1e-3, *o


def tower_loyo(rule, par):
    oof = pd.Series(np.nan, index=obs_w.index)
    for yr in TY:
        m = wyear == yr
        p = fit_tower(~m, rule, par)
        oof[m] = tower_weekly(*p, rule, par)[m]
    return float(np.sqrt(np.mean((oof - obs_w) ** 2)))


def describe(lue, o_s, o_f, rule, par):
    """Season shape at the plots and the tower for one parameter set."""
    d = P.agb(lue, o_s, o_f, rule, par)
    pin = lc.cum_to_doy(d, doy)
    bq = pd.Series(pin - y).groupby(aq).mean()
    g = tower_gpp(lue, o_s, o_f, rule, par)
    gw = ft.weekly(g, tower).reindex(obs_w.index)
    s = float((gw * obs_w).sum() / (gw ** 2).sum())        # LUE rescale to the tower (shape only)
    win = lambda x: x[x.index.month.isin([11, 12, 1, 2, 3])].loc['2022':'2024'].sum()
    return {'plots_may15': lc.cum_to_doy(d, np.full(len(py), 135)).mean(),
            'plots_jun15': lc.cum_to_doy(d, np.full(len(py), 166)).mean(),
            'bias_agQ1': bq['Q1'], 'bias_agQ4': bq['Q4'],
            'tower_spring': ft._spring(g) / ft._spring(tw), 'tower_augsep': ft._late(g) / ft._late(tw),
            'tower_winter': win(g) / win(tw),
            'tower_shape_rmse': float(np.sqrt(np.mean((s * gw - obs_w) ** 2))),
            'tower_shape_spring': ft._spring(s * g) / ft._spring(tw),
            'tower_shape_augsep': ft._late(s * g) / ft._late(tw)}


VARIANTS = [('const', 0.0), ('peak', 0.01), ('peak', 0.02), ('peak', 0.04), ('slope', 0.005), ('slope', 0.01)]
rows = []
for rule, par in VARIANTS:
    name = rule if rule == 'const' else f'{rule} {par}'
    print('...', name, flush=True)
    # A. clip-only calibration
    p = fit_clips(np.ones(len(y), bool), rule, par)
    oof, folds = loyo_clips(rule, par)
    s = lc.score(py.meta, oof)
    rows.append({'variant': name, 'calibration': 'clips', 'lue_max': p[0], 'o_spring': p[1], 'o_fall': p[2],
                 'o_spring_folds': f'{folds[:, 1].min():.3f}..{folds[:, 1].max():.3f}',
                 'clip_loyo_rmse': s['plot_rmse'], 'clip_year_rmse': s['year_rmse'],
                 'tower_loyo_rmse': np.nan, **describe(*p, rule, par)})
    # B. tower shape, clip level (two-stage)
    pt = fit_tower(np.ones(len(obs_w), bool), rule, par)
    p2 = fit_clips(np.ones(len(y), bool), rule, par, fixed_offsets=pt[1:])
    oof2, _ = loyo_clips(rule, par, fixed_offsets=pt[1:])
    s2 = lc.score(py.meta, oof2)
    rows.append({'variant': name, 'calibration': 'tower offsets, clip LUE', 'lue_max': p2[0],
                 'o_spring': pt[1], 'o_fall': pt[2], 'o_spring_folds': '',
                 'lue_tower': pt[0], 'clip_to_tower_lue': p2[0] / pt[0],
                 'clip_loyo_rmse': s2['plot_rmse'], 'clip_year_rmse': s2['year_rmse'],
                 'tower_loyo_rmse': tower_loyo(rule, par), **describe(*p2, rule, par)})

res = pd.DataFrame(rows).set_index(['variant', 'calibration'])
res.to_csv(os.path.join(RESULTS, 'test4_two_branch.csv'))
cols1 = ['lue_max', 'o_spring', 'o_fall', 'o_spring_folds', 'clip_loyo_rmse', 'clip_year_rmse', 'tower_loyo_rmse',
         'clip_to_tower_lue']
cols2 = ['plots_may15', 'plots_jun15', 'bias_agQ1', 'bias_agQ4', 'tower_spring', 'tower_augsep', 'tower_winter',
         'tower_shape_rmse', 'tower_shape_spring', 'tower_shape_augsep']
print(res[cols1].to_string(float_format=lambda v: f'{v:.4g}'))
print(res[cols2].round(3).to_string())
