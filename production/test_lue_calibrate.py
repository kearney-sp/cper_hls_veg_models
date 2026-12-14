"""Tests for lue_calibrate.py. Run from production/: python test_lue_calibrate.py"""
import numpy as np
import pandas as pd
import xarray as xr

import lue_calibrate as lc
import lue_npp as ln


def synthetic_plot_years(n=60, seed=0):
    rng = np.random.default_rng(seed)
    day = np.arange(1, 367)
    peak = rng.uniform(0.35, 0.6, n)[:, None]
    ndvi = 0.2 + (peak - 0.2) * np.exp(-((day - rng.uniform(170, 200, n)[:, None]) / 40.0) ** 2)
    tmin = -5 + 17 * np.sin(np.pi * (day - 15) / 365.0)[None, :] + rng.normal(0, 2, (n, 366))
    tday = tmin + 14
    vpd = np.clip(800 + 2500 * np.sin(np.pi * (day - 15) / 365.0), 100, None)[None, :].repeat(n, 0)
    swrad = (12 + 14 * np.sin(np.pi * (day - 15) / 365.0))[None, :].repeat(n, 0)
    years = 2014 + np.arange(n) // 10
    meta = pd.DataFrame({'Id': [f'P{i}' for i in range(n)], 'Pasture': [f'X{i % 6}' for i in range(n)],
                         'Year': years, 'clip_doy': rng.integers(205, 225, n), 'biomass': 0.0})
    ndvi[:, 365] = np.nan  # pad day of a non-leap year
    return lc.PlotYears(meta=meta, ndvi=ndvi, tmin_c=tmin, tday_c=tday, vpd_pa=vpd, swrad_mj=swrad,
                        mat=np.full(n, 10.5))


def test_fit_recovers_parameters():
    py = synthetic_plot_years()
    true = {**lc.default_params(), 'lue_max': 0.0021, 'ndvi_min': 0.17}
    y = lc.predict(py, true)
    names, fixed = lc.FIT_SETS['lue_ndvi']
    p, _ = lc.fit(py, y, names, fixed=fixed)
    assert abs(p['lue_max'] / true['lue_max'] - 1) < 0.01, p['lue_max']
    assert abs(p['ndvi_min'] - true['ndvi_min']) < 0.005, p['ndvi_min']


def test_loyo_shapes_and_skill():
    py = synthetic_plot_years()
    y = lc.predict(py, {**lc.default_params(), 'lue_max': 0.0015})
    oof, folds = lc.loyo(py, y, ('lue_max',))
    assert np.isfinite(oof).all() and len(folds) == py.meta['Year'].nunique()
    assert lc.score(py.meta.assign(biomass=y), oof)['plot_r2'] > 0.999


def test_model_kwargs_match_herb_production_daily():
    """The plot fit and the map run must give the same numbers for one plot-year."""
    py = synthetic_plot_years(n=10)
    params = {**lc.default_params(), 'lue_max': 0.002, 'ndvi_min': 0.18, **lc.NO_VPD}
    i = 3
    dates = ln.year_dates(2021)
    nd = len(dates)
    ndvi = xr.DataArray(py.ndvi[i, :nd], dims='date', coords={'date': dates})
    met = xr.Dataset({v: ('date', getattr(py, v)[i, :nd]) for v in lc.MET_VARS}, coords={'date': dates})
    d = ln.herb_production_daily(ndvi, met, py.mat[i], clip='daily', **lc.model_kwargs(params))
    ours = lc.daily_agb(py, params)[i, :nd]
    np.testing.assert_allclose(d['her'].values, ours, rtol=1e-5, atol=1e-6)


def test_no_vpd_scalar_is_one():
    p = lc.model_kwargs({**lc.default_params(), **lc.NO_VPD})['bplut'][lc.CAL_BIOME]
    assert np.all(ln.vpd_scalar(np.array([0.0, 5000.0, 20000.0]), p) == 1.0)


def test_rap_cum_to_doy_prorates():
    rows = []
    for k in range(23):
        s = k * 16 + 1
        e = 365 if k == 22 else s + 15
        rows.append({'Id': 'A', 'Year': 2021, 'period': k, 'start_doy': s, 'end_doy': e,
                     'afg': 0.0, 'pfg': float(e - s + 1)})   # 1 kg/ha per day
    meta = pd.DataFrame({'Id': ['A', 'A', 'B'], 'Year': [2021, 2021, 2021], 'clip_doy': [216, 100, 216]})
    out = lc.rap_cum_to_doy(pd.DataFrame(rows), meta)
    np.testing.assert_allclose(out[:2], [216.0, 100.0])
    assert np.isnan(out[2])


def test_select_fit_set_prefers_fewer_parameters():
    cv = pd.DataFrame({'plot_rmse': [500.0, 437.0, 436.0, 435.0, 434.0]},
                      index=['lue', 'lue_ndvi', 'lue_ndvi_novpd', 'lue_ndvi_tmax_novpd', 'lue_ndvi_tmin_vpd'])
    assert lc.select_fit_set(cv) == 'lue_ndvi'          # 437 is within 1% of 434
    cv.loc['lue_ndvi_tmax_novpd', 'plot_rmse'] = 400.0
    assert lc.select_fit_set(cv) == 'lue_ndvi_tmax_novpd'


def test_plot_means_on_grid():
    import geopandas as gpd
    import rioxarray  # noqa: F401
    from shapely.geometry import box
    x = np.arange(15.0, 300.0, 30.0)
    y = np.arange(285.0, 0.0, -30.0)
    vals = np.arange(x.size * y.size, dtype=float).reshape(1, y.size, x.size)
    da = xr.DataArray(np.concatenate([vals, 2 * vals]), dims=('date', 'y', 'x'),
                      coords={'date': pd.date_range('2021-01-01', periods=2), 'y': y, 'x': x}).rio.write_crs('EPSG:5070')
    plots = gpd.GeoDataFrame({'Id': ['P1', 'P2']}, geometry=[box(0, 240, 60, 300), box(400, 400, 500, 500)],
                             crs='EPSG:5070')
    out = lc.plot_means(da, plots, 'date')
    assert set(out['Id']) == {'P1'}                      # P2 is off the grid
    expect = vals[0, :2, :2].mean()
    np.testing.assert_allclose(out['value'].values, [expect, 2 * expect])
    assert (out['n_pix'] == 4).all()


def test_baseline_array_matches_xarray():
    """Plot-year arrays and map grids must give the same baseline."""
    py = synthetic_plot_years(n=4)
    dates = ln.year_dates(2021)
    nd = len(dates)
    ndvi = py.ndvi[:, :nd].copy()
    ndvi[1, 150:200] -= 0.06            # a mid-season background drop for early_cummin
    da = xr.DataArray(ndvi.T[:, :, None], dims=('date', 'y', 'x'), coords={'date': dates})
    arr = np.full((4, 366), np.nan)
    arr[:, :nd] = ndvi
    for m in ln.BASELINE_METHODS:
        b_xr = ln.ndvi_baseline(da, m)
        b_np = lc.baseline_from_array(arr, m)
        if 'date' in b_xr.dims:
            np.testing.assert_allclose(b_np[:, :nd], b_xr.isel(x=0).transpose('y', 'date').values, rtol=1e-6, err_msg=m)
        else:
            np.testing.assert_allclose(b_np[:, 0], b_xr.isel(x=0).values, rtol=1e-6, err_msg=m)


def test_early_cummin_only_bites_when_background_drops():
    py = synthetic_plot_years(n=3)
    hi = py.ndvi.copy()
    hi[:, 90:] += 0.01                   # NDVI stays above the early median after DOY 90
    em = lc.baseline_from_array(hi, 'early_median')
    ec = lc.baseline_from_array(hi, 'early_cummin')
    np.testing.assert_allclose(ec[:, :365], np.broadcast_to(em, (3, 365)))
    low = hi.copy()
    low[:, 200:220] = em - 0.05
    ec2 = lc.baseline_from_array(low, 'early_cummin')
    assert np.allclose(ec2[:, 210], em[:, 0] - 0.05) and np.allclose(ec2[:, 100], em[:, 0])


def test_baseline_params_match_map_path():
    """A baseline calibration gives the same numbers on plot arrays and on a grid."""
    py = synthetic_plot_years(n=6)
    params = {**lc.default_params(), 'lue_max': 0.0015, 'ndvi_offset': 0.03, **lc.NO_VPD, **lc.BASELINE}
    i, dates = 2, ln.year_dates(2021)
    nd = len(dates)
    ndvi = xr.DataArray(py.ndvi[i, :nd], dims='date', coords={'date': dates})
    met = xr.Dataset({v: ('date', getattr(py, v)[i, :nd]) for v in lc.MET_VARS}, coords={'date': dates})
    b = ln.ndvi_baseline(ndvi, params['baseline'])
    d = ln.herb_production_daily(ndvi, met, py.mat[i], clip='daily', **lc.model_kwargs(params, baseline=b))
    np.testing.assert_allclose(d['her'].values, lc.daily_agb(py, params)[i, :nd], rtol=1e-5, atol=1e-6)
    try:
        lc.model_kwargs(params)
        raise AssertionError('missing baseline should raise')
    except ValueError:
        pass


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
