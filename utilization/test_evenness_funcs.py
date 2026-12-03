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


def test_compare_treatments_recovers_effect():
    rng = np.random.default_rng(1)
    rows = []
    shift = {2015: 0.0, 2016: 0.08, 2017: -0.05}
    for yr, s in shift.items():
        for blk in range(1, 11):
            block_year = rng.normal(0, 0.05)
            for trt in ['CARM', 'TRM']:
                rows.append({'Year': yr, 'Block': blk, 'Treatment': trt,
                             'evenness': 0.8 + block_year + (s if trt == 'CARM' else 0)
                             + rng.normal(0, 0.01)})
    df = pd.DataFrame(rows)
    df = df.drop(df.index[(df['Year'] == 2017) & (df['Block'] == 3) & (df['Treatment'] == 'TRM')])
    out = ef.compare_treatments(df).set_index('Year')
    assert out.loc[2017, 'n_pairs'] == 9, 'incomplete pair dropped'
    assert out['lmm_method'].notnull().all(), out['lmm_note'].iloc[0]
    for yr, s in shift.items():
        np.testing.assert_allclose(out.loc[yr, 'lmm_est'], s, atol=0.015)
        np.testing.assert_allclose(out.loc[yr, 'mean_diff'], s, atol=0.015)
    assert out.loc[2015, 'lmm_p'] > 0.01 and out.loc[2016, 'lmm_p'] < 1e-4
    assert out.loc[2016, 't_p'] < 1e-4 and out.loc[2017, 't_p'] < 1e-4
    np.testing.assert_allclose(out.loc['all', 'lmm_est'], np.mean(list(shift.values())), atol=0.01)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        print(fn.__name__)
        fn()
    print(f'{len(tests)} tests passed')
