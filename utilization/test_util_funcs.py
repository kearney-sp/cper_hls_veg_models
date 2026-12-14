"""
Unit checks for util_funcs on synthetic data and the existing plot-level SOS
outputs. Run with `python test_util_funcs.py` (or pytest) from utilization/.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr

import util_funcs as uf

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _synthetic_periods(n_days=365):
    start = np.arange(1, n_days + 1, 16)
    end = np.minimum(start + 15, n_days)
    # bell-shaped production peaking in June, two pixels (second scaled x2)
    mid = (start + end) / 2
    p = 120 * np.exp(-((mid - 165) / 40) ** 2)
    prod = np.stack([p, 2 * p], axis=1)
    return start, end, prod


def test_rap16_mass_conserving_and_nonnegative():
    start, end, prod = _synthetic_periods()
    cum = uf.rap16_to_daily_cum(prod, end, 365, start_doy=start[0])
    daily = np.diff(np.concatenate([np.zeros((1, 2)), cum]), axis=0)
    assert np.all(daily >= -1e-9), 'daily production must be non-negative'
    # cumulative at each period end equals the RAP cumulative total
    np.testing.assert_allclose(cum[end - 1], np.cumsum(prod, axis=0), rtol=1e-9, atol=1e-9)
    # each period's daily values sum to its 16-day total
    for s, e, p in zip(start, end, prod):
        np.testing.assert_allclose(daily[s - 1:e].sum(axis=0), p, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(cum[-1], prod.sum(axis=0))


def test_rap16_late_start_and_nan_pixel():
    end = np.array([48, 64, 80, 96, 368])  # last period runs past Dec 31
    prod = np.array([[10, np.nan], [20, np.nan], [30, np.nan], [40, np.nan], [5, np.nan]])
    cum = uf.rap16_to_daily_cum(prod, end, 365, start_doy=33)
    assert np.all(cum[:32, 0] == 0), 'no production before the first period'
    np.testing.assert_allclose(cum[-1, 0], 105)
    assert np.all(np.isnan(cum[:, 1])), 'all-NaN pixels stay NaN'


def test_calc_utilization_algebra():
    n = 365
    dates = pd.date_range('2020-01-01', periods=n)
    t = xr.DataArray(np.arange(n), dims='date', coords={'date': dates})
    sos = xr.DataArray(np.array([[100.0, 120.0]]), dims=('y', 'x'))
    base = xr.DataArray(np.array([[400.0, 300.0]]), dims=('y', 'x'))
    cum_jan1 = (t.clip(min=0) * 2.0).broadcast_like(sos).transpose('date', 'y', 'x').astype(float)
    cum_since_sos = (cum_jan1 - sos * 2.0).clip(min=0)

    # ungrazed pixel 0: B = base + cumP -> removal 0; pixel 1: remove 100 kg/ha
    removal_true = xr.DataArray(np.array([[0.0, 100.0]]), dims=('y', 'x'))
    bm = (base + cum_since_sos - removal_true.where(t >= 200, 0.0)).transpose('date', 'y', 'x')

    ds = uf.calc_utilization(bm, base, cum_jan1, sos, min_cyp=50)
    for v in ds.data_vars:
        assert ds[v].dims == bm.dims, f'{v} dims {ds[v].dims} != {bm.dims}'
    assert np.isnan(ds['util_total'].isel(date=50)).all(), 'NaN before SOS'
    d = ds.isel(date=300, y=0)
    np.testing.assert_allclose(d['removal'].values, [0.0, 100.0], atol=1e-9)
    cp = np.array([2.0 * (300 - 100), 2.0 * (300 - 120)])
    np.testing.assert_allclose(d['cum_prod'].values, cp)
    np.testing.assert_allclose(d['util_cyp'].values, [0.0, 100 * 100 / cp[1]])
    np.testing.assert_allclose(d['util_total'].values, [0.0, 100 * 100 / (300 + cp[1])])
    # util_cyp masked while cumP < 50 kg/ha (pixel 0: days 100-124)
    assert np.isnan(ds['util_cyp'].isel(date=110, y=0, x=0))
    assert np.isfinite(ds['util_total'].isel(date=110, y=0, x=0))


def test_base_bm_window():
    n = 365
    bm = xr.DataArray(np.arange(n, dtype=float)[:, None, None] * np.ones((1, 1, 2)),
                      dims=('date', 'y', 'x'))
    sos = xr.DataArray(np.array([[50.0, 200.0]]), dims=('y', 'x'))
    out = uf.base_bm_xr(bm, sos, half_win=7)
    np.testing.assert_allclose(out.values, [[50.0, 200.0]])


def test_regularize_sos():
    sos = xr.DataArray(np.array([[80.0, 82.0, np.nan, 160.0]]), dims=('y', 'x'))
    zones = np.array([['A', 'A', 'A', 'A']])
    fixed, flag = uf.regularize_sos(sos, zones, max_dev=30)
    med = np.nanmedian([80, 82, 160])
    np.testing.assert_allclose(fixed.values, [[80, 82, np.round(med), np.round(med)]])
    np.testing.assert_array_equal(flag.values, [[0, 0, 1, 2]])


def test_calc_sos_matches_plot_level_outputs():
    ndvi_f = os.path.join(REPO, 'data/training/iapar/cper_ndvi_plotscale_2014_2022_cln.csv')
    sos_f = os.path.join(REPO, 'data/training/iapar/cper_sos_2014_2022.csv')
    if not (os.path.exists(ndvi_f) and os.path.exists(sos_f)):
        print('  (skipped: plot-level SOS files not found)')
        return
    ndvi = pd.read_csv(ndvi_f, parse_dates=['Date'])
    ref = pd.read_csv(sos_f)
    n_ok, n_tot = 0, 0
    for (yr, pid), g in ndvi.groupby([ndvi['Date'].dt.year, 'Id']):
        if len(g) < 365:
            continue
        r = ref[(ref['Year'] == yr) & (ref['Id'] == pid)]
        if r.empty:
            continue
        n_tot += 1
        n_ok += int(uf.calc_sos_1d(g['NDVI_smooth2'].values) == r['SOS_doy'].values[0])
    assert n_tot > 0
    assert n_ok == n_tot, f'calc_sos_1d matched {n_ok}/{n_tot} plot-years'
    print(f'  calc_sos_1d matched {n_ok}/{n_tot} plot-years')


def test_grazing_records_15e_dates():
    """15E is TRM and LTGI_MOD: one record per year, with LTGI dates filling
    the TRM records that have none (2020-2021)."""
    g = uf.load_grazing_records(REPO)
    e = g[(g['Pasture'] == '15E') & g['Year'].between(2015, 2024)]
    assert not e.duplicated(['Year', 'Pasture']).any()
    assert e['DateIn'].notnull().all() and e['DateOut'].notnull().all()
    filled = e[e['Year'].isin([2020, 2021])]
    assert (filled['source'] == 'CARM').all() and (filled['date_source'] == 'LTGI').all()
    assert filled.set_index('Year')['DateOut'].dt.strftime('%m-%d').to_dict() == {2020: '10-03', 2021: '10-02'}
    # rows dated by their own table are untouched
    assert (g.loc[g['source'] == 'LTGI', 'date_source'] == 'LTGI').all()
    assert (g.loc[(g['source'] == 'CARM') & ~((g['Pasture'] == '15E') & g['Year'].isin([2020, 2021])),
                  'date_source'] == 'CARM').all()


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        print(fn.__name__)
        fn()
    print(f'{len(tests)} tests passed')
