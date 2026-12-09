"""
Checks for gps_funcs. Run with `python test_gps_funcs.py` (or pytest) from
utilization/.
"""
import os

import numpy as np
import pandas as pd

import gps_funcs as gf

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _records(yr=2016, pastures=('A',)):
    return pd.DataFrame({'Year': yr, 'Pasture': list(pastures),
                         'DateIn': pd.Timestamp(f'{yr}-05-13'), 'DateOut': pd.Timestamp(f'{yr}-10-01')})


def _gps(weeks, yr=2016, past='A'):
    return pd.DataFrame({'Year': yr, 'Pasture': past, 'week': weeks})


def test_average_animals():
    raw = pd.DataFrame({'Year': 2016, 'Pasture': ['a'] * 4 + ['a'] * 2, 'week': [20] * 4 + [21] * 2,
                        'Steer_ID': ['s1', 's1', 's2', 's2', 's1', 's1'],
                        'UTM_X': [15., 45., 15., 45., 15., 45.], 'UTM_Y': 15.,
                        'grazing_secs': [100., 0., 300., 50., 7., 9.]})
    out = gf.average_animals(raw).set_index(['week', 'UTM_X'])
    assert out.loc[(20, 15.), 'grazing_secs'] == 200 and out.loc[(20, 45.), 'grazing_secs'] == 25
    assert out.loc[(20, 15.), 'n_animals'] == 2 and out.loc[(21, 15.), 'n_animals'] == 1
    assert (out['Pasture'] == 'A').all()


def test_iso_week_bounds():
    mon, sun = gf.iso_week_bounds(2016, 20)
    assert mon == pd.Timestamp('2016-05-16') and sun == pd.Timestamp('2016-05-22')
    assert mon.isocalendar()[1] == 20 and sun.isocalendar()[1] == 20


def test_windows_missing_rule_and_dates():
    spans = {2016: {'D1': (20, 25), 'D2': (27, 34), 'D3': (36, 39)}}
    # D1: 2 missing (kept); D2: 3 missing (dropped); D3: complete
    weeks = [19, 20, 21, 23, 24, 27, 28, 29, 30, 31, 36, 37, 38, 39]
    w = gf.build_windows(_gps(weeks), _records(), spans).set_index('window')
    assert w.loc['D1', 'keep'] and w.loc['D1', 'n_missing'] == 2 and w.loc['D1', 'weeks'] == (20, 21, 23, 24)
    assert not w.loc['D2', 'keep'] and w.loc['D2', 'n_missing'] == 3
    assert w.loc['D3', 'keep'] and w.loc['D3', 'n_missing'] == 0
    # season dropped because a deployment was dropped; it uses every week with data
    assert not w.loc['season', 'keep'] and w.loc['season', 'weeks'] == tuple(weeks)
    # window dates: day before Monday of first week to Sunday of last week, clipped to herd in/out
    assert w.loc['D1', 'start'] == pd.Timestamp('2016-05-15') and w.loc['D1', 'end'] == pd.Timestamp('2016-06-26')
    assert w.loc['D3', 'end'] == pd.Timestamp('2016-10-01')   # herd-out Saturday of week 39
    assert w.loc['season', 'start'] == pd.Timestamp('2016-05-12')
    wk = w.loc['week'].set_index('span')
    assert len(wk) == len(weeks)
    assert wk.loc['19', 'start'] == pd.Timestamp('2016-05-12')   # herd-in Friday 13th, minus 1 day
    # cumulative windows: herd-in to end of each deployment, all weeks up to then
    assert w.loc['cum_D1', 'weeks'] == (19, 20, 21, 23, 24) and w.loc['cum_D1', 'keep']
    assert w.loc['cum_D1', 'start'] == pd.Timestamp('2016-05-12') and w.loc['cum_D1', 'end'] == pd.Timestamp('2016-06-26')
    assert not w.loc['cum_D2', 'keep'] and w.loc['cum_D2', 'n_missing'] == 5   # D2 dropped
    assert not w.loc['cum_D3', 'keep']                                          # an earlier deployment dropped
    assert w.loc['cum_D3', 'weeks'] == w.loc['season', 'weeks'] and w.loc['cum_D3', 'end'] == w.loc['season', 'end']
    # changeover week 26 counts toward no deployment
    w2 = gf.build_windows(_gps([20, 21, 22, 23, 24, 25, 26]), _records(), spans).set_index('window')
    assert w2.loc['D1', 'n_missing'] == 0 and w2.loc['D2', 'n_missing'] == 8


def test_windows_season_kept_when_all_deployments_kept():
    spans = {2016: {'D1': (20, 25), 'D2': (27, 34), 'D3': (36, 39)}}
    weeks = [20, 22, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 36, 38, 39]
    w = gf.build_windows(_gps(weeks), _records(), spans).set_index('window')
    assert w.loc[['D1', 'D2', 'D3', 'season', 'cum_D1', 'cum_D2', 'cum_D3'], 'keep'].all()


def test_window_grazing_mean_over_weeks():
    g = pd.DataFrame({'week': [20, 20, 21, 21, 22, 22], 'UTM_X': [15., 45.] * 3, 'UTM_Y': 15.,
                      'grazing_secs': [10., 0., 30., 4., 1000., 1000.]})
    m = gf.window_grazing(g, (20, 21))
    assert m.loc[(15., 15.)] == 20 and m.loc[(45., 15.)] == 2


def test_template_and_to_grid():
    gps = pd.DataFrame({'UTM_X': [522435., 522465., 522435.], 'UTM_Y': [4519545., 4519545., 4519515.]})
    t = gf.gps_template(gps, pad=1)
    assert t.shape == (4, 4)
    tr = t.rio.transform()
    assert tr.a == 30 and tr.e == -30 and tr.c == 522435 - 45 and tr.f == 4519545 + 45
    img = gf.to_grid(pd.Series([1., 2., 3.], index=pd.MultiIndex.from_frame(gps)), t)
    assert img[1, 1] == 1 and img[1, 2] == 2 and img[2, 1] == 3 and np.isfinite(img).sum() == 3
    try:
        gf.gps_template(pd.DataFrame({'UTM_X': [0., 31.], 'UTM_Y': [0., 0.]}))
        raise AssertionError('off-grid cells not caught')
    except ValueError:
        pass


def test_block_mean():
    img = np.arange(36, dtype=float).reshape(6, 6)
    mask = np.ones_like(img, bool)
    np.testing.assert_allclose(gf.block_mean(img, mask, 3), [[7, 10], [25, 28]])
    mask[:3, :3] = False
    mask[0, 0] = True
    assert np.isnan(gf.block_mean(img, mask, 3)[0, 0])   # 1 of 9 valid
    assert np.array_equal(np.isnan(gf.block_mean(img, mask, 1)), ~mask)


def test_corr_stats():
    rng = np.random.default_rng(1)
    g = rng.gamma(2, 100, (60, 60))
    u = 2 * g + rng.normal(0, 50, g.shape)
    mask = np.ones(g.shape, bool)
    s = gf.corr_stats(g, u, mask, covar=rng.normal(size=g.shape))
    assert s['n_30m'] == 3600 and s['n_90m'] == 400
    assert s['rho_30m'] > 0.9 and s['r_30m'] > 0.9 and s['prho_30m'] > 0.9
    # perfectly confounded: partial correlation near 0
    z = rng.normal(size=g.shape)
    s2 = gf.corr_stats(z + 0.01 * rng.normal(size=g.shape), z + 0.01 * rng.normal(size=g.shape), mask, covar=z)
    assert s2['rho_30m'] > 0.99 and abs(s2['prho_30m']) < 0.1
    s3 = gf.corr_stats(g, u, np.zeros(g.shape, bool))
    assert s3['n_30m'] == 0 and np.isnan(s3['rho_30m'])


def test_summarize_rho():
    res = pd.DataFrame({'window': ['D1'] * 6 + ['week'] * 6,
                        'rho_30m': [.3, .4, .2, .5, .35, .25, .1, -.1, .05, -.05, 0., .02]})
    s = gf.summarize_rho(res).set_index('window')
    assert s.loc['D1', 'n'] == 6 and s.loc['D1', 'ci_lo'] > 0 and s.loc['D1', 't_p'] < 0.01
    assert s.loc['week', 'ci_lo'] < 0 < s.loc['week', 'ci_hi']
    # mean is the back-transformed Fisher-z mean, so it always sits inside its CI
    skew = pd.DataFrame({'window': 'D2', 'rho_30m': [.95, .96, .94, .97, .2, .95]})
    r = gf.summarize_rho(skew).iloc[0]
    assert r['ci_lo'] <= r['mean'] <= r['ci_hi'] and r['median'] == 0.95


def test_compare_rho():
    a = np.array([.3, .4, .2, .5, .35, .25])
    past = list('ABCDEF')
    res = pd.concat([pd.DataFrame({'Year': 2016, 'Pasture': past, 'window': 'D1', 'metric': 'm1', 'rho_30m': a}),
                     pd.DataFrame({'Year': 2016, 'Pasture': past[::-1], 'window': 'D1', 'metric': 'm2',
                                   'rho_30m': a[::-1] - [.1, .12, .08, .11, .09, np.nan]})])
    r = gf.compare_rho(res, 'm1', ['m2', 'absent'])
    assert len(r) == 1 and r.loc[0, 'n'] == 5          # paired by pasture, not row order; NaN pair dropped
    assert r.loc[0, 'frac_ref_higher'] == 1 and 0.05 < r.loc[0, 'ci_lo'] < r.loc[0, 'diff'] < r.loc[0, 'ci_hi'] < 0.2


def test_real_gps_file():
    f = os.path.join(REPO, gf.GPS_FILE)
    if not os.path.exists(f):
        print('skip: no GPS file')
        return
    import util_funcs as uf
    gps = pd.read_csv(f)
    assert set(gps['Year']) == {2016, 2017, 2018} and gps['n_animals'].between(1, 3).all()
    w = gf.build_windows(gps, uf.load_grazing_records(REPO))
    dep = w[w['window'].isin(['D1', 'D2', 'D3'])]
    assert len(dep) == 90 and dep['keep'].sum() == 80
    assert w[w['window'] == 'season']['keep'].sum() == 21
    assert w[w['window'].isin(gf.CUM_WINDOWS)].groupby('window', observed=True)['keep'].sum().tolist() == [28, 21, 21]
    for yr in (2016, 2017, 2018):
        gf.gps_template(gps[gps['Year'] == yr])   # regular grid


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
