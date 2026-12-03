"""
Checks for evenness_funcs. Run with `python test_evenness_funcs.py` (or
pytest) from utilization/.
"""
import os
from itertools import combinations

import numpy as np
import pandas as pd

import evenness_funcs as ef
import util_funcs as uf

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _camargo_bruteforce(x):
    p = x / x.sum()
    return 1 - sum(abs(a - b) for a, b in combinations(p, 2)) / len(p)


def test_camargo_matches_definition():
    rng = np.random.default_rng(0)
    for n in [2, 3, 10, 57]:
        x = rng.gamma(2.0, 300.0, n)
        np.testing.assert_allclose(ef.camargo_evenness(x), _camargo_bruteforce(x), rtol=1e-12)


def test_camargo_limits_and_masking():
    assert ef.camargo_evenness(np.full(100, 7.0)) == 1.0
    x = np.zeros(50)
    x[3] = 10
    np.testing.assert_allclose(ef.camargo_evenness(x), 1 / 50)
    # NaNs dropped; negatives count as 0
    np.testing.assert_allclose(ef.camargo_evenness([1, 2, np.nan, 3]), _camargo_bruteforce(np.array([1., 2, 3])))
    np.testing.assert_allclose(ef.camargo_evenness([-5, 2, 4]), _camargo_bruteforce(np.array([0., 2, 4])))
    assert np.isnan(ef.camargo_evenness([5.0]))
    assert np.isnan(ef.camargo_evenness([0.0, -1.0, np.nan]))


def test_blocks():
    b = ef.load_carm_trm_blocks(REPO)
    assert len(b) == 10 and b['Block'].tolist() == list(range(1, 11))
    pairs = dict(zip(b['CARM'], b['TRM']))
    assert pairs['10S'] == '15E' and pairs['21N'] == '24W' and pairs['17S'] == '17N'


def test_event_dates():
    b = ef.load_carm_trm_blocks(REPO)
    ev = ef.carm_trm_event_dates(uf.load_grazing_records(REPO), b, range(2015, 2024))
    assert len(ev) == 90 and ev['herd_dates_from_records'].all()
    e = ev.set_index(['Year', 'CARM'])
    # 2015: herds 5/15 - 10/3; 10S (code NH) grazed 7/7 - 8/20; 26W rested
    r = e.loc[(2015, '10S')]
    assert (r['herd_in'], r['carm_in'], r['carm_out'], r['herd_off']) == tuple(
        pd.Timestamp(s) for s in ['2015-05-15', '2015-07-07', '2015-08-20', '2015-10-03'])
    assert e.loc[(2015, '26W'), 'carm_rested'] and pd.isnull(e.loc[(2015, '26W'), 'carm_in'])
    # 2020: TRM dates missing, so herd dates come from CARM records; 25NW grazed twice
    r = e.loc[(2020, '25NW')]
    assert r['herd_in'] == pd.Timestamp('2020-05-15') and r['herd_off'] == pd.Timestamp('2020-10-02')
    assert r['carm_n_bouts'] == 2 and r['carm_out'] == pd.Timestamp('2020-09-14')
    assert r['carm_days_grazed'] == 12 + 11
    # dates in season order wherever CARM grazed
    g = ev[~ev['carm_rested']]
    assert ((g['herd_in'] <= g['carm_in']) & (g['carm_in'] < g['carm_out'])
            & (g['carm_out'] <= g['herd_off'])).all()


def test_gini_mean_difference():
    rng = np.random.default_rng(2)
    x = rng.normal(10, 30, 40)  # includes negatives
    brute = np.mean([abs(a - b) for a, b in combinations(x, 2)])
    np.testing.assert_allclose(ef.gini_mean_difference(x), brute, rtol=1e-12)
    np.testing.assert_allclose(ef.gini_mean_difference(x + 100), brute, rtol=1e-12)
    assert ef.gini_mean_difference([3.0, 3.0, np.nan]) == 0.0
    assert np.isnan(ef.gini_mean_difference([1.0]))


def _synthetic_pairs(shift, sd_by_year=None, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for yr, s in shift.items():
        sd = (sd_by_year or {}).get(yr, 0.01)
        for blk in range(1, 11):
            block_year = rng.normal(0, 0.05)
            noise = rng.normal(0, sd)
            for trt in ['CARM', 'TRM']:
                rows.append({'Year': yr, 'Block': blk, 'Treatment': trt,
                             'evenness_qc': 0.8 + block_year + (s + noise if trt == 'CARM' else 0)})
    return pd.DataFrame(rows)


def test_compare_treatments_recovers_effect():
    shift = {2015: 0.0, 2016: 0.08, 2017: -0.05}
    df = _synthetic_pairs(shift)
    df = df.drop(df.index[(df['Year'] == 2017) & (df['Block'] == 3) & (df['Treatment'] == 'TRM')])
    out = ef.compare_treatments(df).set_index('Year')
    assert out.loc[2017, 'n_pairs'] == 9, 'incomplete pair dropped'
    for yr, s in shift.items():
        np.testing.assert_allclose(out.loc[yr, 'mean_diff'], s, atol=0.015)
        assert out.loc[yr, 'ci_lo'] < out.loc[yr, 'mean_diff'] < out.loc[yr, 'ci_hi']
    assert out.loc[2015, 't_p'] > 0.01 and out.loc[2016, 't_p'] < 1e-4 and out.loc[2017, 't_p'] < 1e-4
    assert out['t_p_bh'].notnull().sum() == 3 and np.isnan(out.loc['all', 't_p_bh'])
    # 'all' row: blocks are the replicates
    assert out.loc['all', 'n_blocks'] == 10 and out.loc['all', 'n_pairs'] == 29
    np.testing.assert_allclose(out.loc['all', 'mean_diff'], np.mean(list(shift.values())), atol=0.01)


def test_compare_treatments_uses_each_years_own_variance():
    # one noisy year must not borrow the precision of the quiet years
    shift = {2015: 0.0, 2016: 0.0, 2017: 0.0, 2018: -0.09}
    df = _synthetic_pairs(shift, sd_by_year={2018: 0.16}, seed=3)
    out = ef.compare_treatments(df).set_index('Year')
    se = out.loc[2018, 'sd_diff'] / np.sqrt(10)
    np.testing.assert_allclose(out.loc[2018, 'ci_hi'] - out.loc[2018, 'mean_diff'],
                               2.262157 * se, rtol=1e-5)


def test_add_qc():
    base = {'Year': 2020, 'Block': 1, 'Treatment': 'CARM', 'evenness': 0.8, 'sd': 10.0, 'frac_valid': 1.0}
    rows = [
        dict(base, product='biomass', date_type='herd_in', frac_neg=0.0, carm_rested=False),
        dict(base, product='utilization', date_type='herd_in', frac_neg=0.0, carm_rested=False),
        dict(base, product='utilization', date_type='carm_in', frac_neg=0.3, carm_rested=False),
        dict(base, product='utilization', date_type='carm_out', frac_neg=0.05, carm_rested=False),
        dict(base, product='utilization', date_type='herd_off', frac_neg=0.0, carm_rested=True),
        dict(base, product='biomass', date_type='herd_off', frac_neg=0.0, carm_rested=True),
    ]
    q = ef.add_qc(pd.DataFrame(rows), max_frac_neg=0.10)
    np.testing.assert_array_equal(q['evenness_qc'].notnull(), [True, False, False, True, False, True])
    # spread (SD) handles negatives, so only the negative-pixel rule is waived for it
    np.testing.assert_array_equal(q['spread_qc'].notnull(), [True, False, True, True, False, True])
    assert q.loc[1, 'qc_note'] == 'utilization at herd entry'
    assert q.loc[4, 'qc_note'] == 'CARM pasture rested'


def _moran_bruteforce(img, mask, res, d_lo, d_hi):
    iy, ix = np.where(mask & np.isfinite(img))
    x = img[iy, ix]
    z = x - x.mean()
    d = res * np.hypot(iy[:, None] - iy[None, :], ix[:, None] - ix[None, :])
    w = ((d > d_lo) & (d <= d_hi)).astype(float)
    return len(x) / w.sum() * (z @ w @ z) / (z @ z)


def test_morans_i_matches_bruteforce():
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:25, 0:30]
    img = np.sin(xx / 4.0) + 0.5 * np.cos(yy / 3.0) + rng.normal(0, 0.4, xx.shape)
    img[3:6, 10:14] = np.nan                      # missing pixels
    mask = (yy - 12) ** 2 / 150 + (xx - 15) ** 2 / 200 < 1   # irregular pasture
    out = ef.morans_i_bands(img, mask, res=30.0, bands=(60, 120, 240))
    edges = [0, 60, 120, 240]
    for k, (lo, hi) in zip(['moran_60', 'moran_120', 'moran_240'], zip(edges[:-1], edges[1:])):
        np.testing.assert_allclose(out[k], _moran_bruteforce(img, mask, 30.0, lo, hi), rtol=1e-10)


def test_morans_i_patterns():
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:40, 0:40]
    full = np.ones((40, 40), bool)
    smooth = ef.morans_i_bands(xx + yy + rng.normal(0, 1, xx.shape), full, bands=(60, 240))
    assert smooth['moran_60'] > 0.9
    noise = ef.morans_i_bands(rng.normal(0, 1, xx.shape), full, bands=(60, 240))
    assert abs(noise['moran_60']) < 0.05 and abs(noise['moran_240']) < 0.05
    # rook neighbours only (30 m band): a checkerboard is perfectly negative
    checker = ef.morans_i_bands(((xx + yy) % 2).astype(float), full, bands=(30,))
    np.testing.assert_allclose(checker['moran_30'], -1.0)
    # shifting the values (e.g. adding 100) changes nothing
    a = ef.morans_i_bands(xx * 1.0 - 50, full)
    b = ef.morans_i_bands(xx * 1.0 + 50, full)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
    assert np.isnan(ef.morans_i_bands(np.ones((5, 5)), np.ones((5, 5), bool))['moran_60'])


def test_window_change():
    rows = []
    for trt, (v_in, v_out) in {'CARM': (0.9, 0.8), 'TRM': (0.85, 0.84)}.items():
        for dt, v in [('carm_in', v_in), ('carm_out', v_out), ('herd_off', 0.5)]:
            rows.append({'Year': 2020, 'Block': 1, 'Treatment': trt, 'Pasture': trt[0], 'product': 'biomass',
                         'date_type': dt, 'evenness_qc': v, 'carm_days_grazed': 20})
    w = ef.window_change(pd.DataFrame(rows), ['evenness_qc']).set_index('Treatment')
    np.testing.assert_allclose(w.loc['CARM', 'evenness_qc'], -0.1)
    np.testing.assert_allclose(w.loc['TRM', 'evenness_qc'], -0.01)
    assert (w['date_type'] == 'carm_window').all() and (w['carm_days_grazed'] == 20).all()


def test_add_qc_neg_safe_columns():
    df = pd.DataFrame([{'Year': 2020, 'Block': 1, 'Treatment': 'CARM', 'product': 'utilization',
                        'date_type': 'carm_in', 'evenness': 0.5, 'sd': 9.0, 'gmd': 8.0, 'moran_60': 0.4,
                        'frac_neg': 0.4, 'frac_valid': 1.0, 'carm_rested': False}])
    q = ef.add_qc(df)
    assert np.isnan(q.loc[0, 'evenness_qc'])
    assert q.loc[0, 'gmd_qc'] == 8.0 and q.loc[0, 'moran_60_qc'] == 0.4
    assert 'moran_60_qc_qc' not in ef.add_qc(q).columns


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        print(fn.__name__)
        fn()
    print(f'{len(tests)} tests passed')
