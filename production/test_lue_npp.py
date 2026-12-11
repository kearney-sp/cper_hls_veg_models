"""
Unit checks for lue_npp on synthetic data. Run with `python test_lue_npp.py`
(or pytest) from production/. No network access needed.
"""
import numpy as np
import pandas as pd
import xarray as xr

import lue_npp as ln

GRASS = ln.BPLUT_TABLE['GR_L30']


def test_scalars_ramp_endpoints():
    p = GRASS
    mid_t = (p.tmin_min + p.tmin_max) / 2
    np.testing.assert_allclose(ln.tmin_scalar(np.array([-30, p.tmin_min, mid_t, p.tmin_max, 30]), p),
                               [0, 0, 0.5, 1, 1], atol=1e-9)
    mid_v = (p.vpd_min + p.vpd_max) / 2
    np.testing.assert_allclose(ln.vpd_scalar(np.array([0, p.vpd_min, mid_v, p.vpd_max, 9000]), p),
                               [1, 1, 0.5, 0, 0], atol=1e-9)


def test_fpar_lai_r18():
    f = ln.ndvi_to_fpar(np.array([-0.2, 0.03, 0.495, 0.96, 0.99]))
    np.testing.assert_allclose(f, [0.001, 0.001, 0.001 + 0.5 * 0.949, 0.95, 0.95])
    # LAI reaches LAImax at FPAR_MAX and is ~0 at FPAR_MIN
    lai = ln.fpar_to_lai(np.array([0.001, 0.95]), GRASS)
    np.testing.assert_allclose(lai, [np.log(0.999) / np.log(0.05) * GRASS.lai_max, GRASS.lai_max])


def test_r18_met():
    # Tday = Tavg + 0.45 * (Tmax - Tavg)
    np.testing.assert_allclose(ln.daytime_temp(0.0, 20.0), 10 + 0.45 * 10)
    np.testing.assert_allclose(ln.air_pressure(0.0), 101325.0)
    assert 83000 < ln.air_pressure(1650.0) < 84500
    # dry air: VPD = VPsat; saturated air (sph that gives VPact = VPsat): VPD = 0
    vps = 611 * np.exp(17.502 * 25 / (25 + 240.97))
    np.testing.assert_allclose(ln.vpd_from_sph(25.0, 0.0, 0.0), vps)
    sph_sat = vps * 621.97 / (1000 * 101325.0)
    np.testing.assert_allclose(ln.vpd_from_sph(25.0, sph_sat, 0.0), 0.0, atol=1e-6)
    met = xr.Dataset({'tmin_c': ('date', [5.0]), 'tmax_c': ('date', [25.0]), 'sph': ('date', [0.005])})
    m = ln.add_r18_met(met, 1650.0)
    assert set(['tday_c', 'vpd_pa']) <= set(m.data_vars)


def test_mod17_daily_hand_calc():
    p = GRASS
    ndvi, tmin, tresp, vpd, sw = 0.5, 15.0, 20.0, 500.0, 25.0
    t = ln.mod17_daily(ndvi, tmin, tresp, vpd, sw, p)
    fpar = ln.ndvi_to_fpar(ndvi)
    gpp = 1000 * p.lue_max * fpar * 0.45 * sw          # both scalars = 1
    np.testing.assert_allclose(t['gpp'], gpp)
    leaf_mass = ln.fpar_to_lai(fpar, p) / p.sla
    # at 20 C both Q10 terms equal 1
    np.testing.assert_allclose(t['leaf_mr'], 1000 * leaf_mass * p.leaf_mr_base)
    np.testing.assert_allclose(t['froot_mr'], 1000 * leaf_mass * p.froot_leaf_ratio * p.froot_mr_base)
    np.testing.assert_allclose(t['psn_net'], t['gpp'] - t['leaf_mr'] - t['froot_mr'])


def test_leaf_q10_acclimated():
    p = GRASS
    t30 = ln.mod17_daily(0.5, 15.0, 30.0, 500.0, 25.0, p)
    t20 = ln.mod17_daily(0.5, 15.0, 20.0, 500.0, 25.0, p)
    np.testing.assert_allclose(t30['leaf_mr'] / t20['leaf_mr'], 3.22 - 0.046 * 30)
    np.testing.assert_allclose(t30['froot_mr'] / t20['froot_mr'], 2.0)


def test_npp_clip_modes():
    d = pd.date_range('2020-01-01', periods=4)
    psn = xr.DataArray([-1.0, 2.0, 3.0, -0.5], dims='date', coords={'date': d})
    np.testing.assert_allclose(ln.npp_from_terms(psn, clip='daily'), [0, 1.6, 2.4, 0])
    np.testing.assert_allclose(ln.npp_from_terms(psn, clip=None), 0.8 * psn)
    np.testing.assert_allclose(ln.npp_from_terms(psn, clip='annual'), 0.8 * psn)
    np.testing.assert_allclose(ln.npp_from_terms(-abs(psn), clip='annual'), 0)


def test_conversion_matches_rap_funcs_arithmetic():
    # rap_funcs: stored NPP (x 0.0001 kg C m-2) -> lbs/ac, then * 1.12085 -> kg/ha
    mat = 9.0
    npp_gc = 1.0
    stored = npp_gc / 1000 / 0.0001
    lbs = stored * 0.0001 * 2.20462 * 4046.86 * (0.0129 * mat + 0.171) / 0.47
    np.testing.assert_allclose(ln.npp_to_agb_kg_ha(npp_gc, mat), lbs * 1.12085, rtol=1e-4)


def _synthetic_scene(n_pix=3000, seed=1):
    rng = np.random.default_rng(seed)
    cover = rng.dirichlet([1.0, 3.0, 0.5, 0.05, 1.5, 1.0], size=n_pix).T   # (6, n_pix)
    doy = np.arange(1, 367)
    green = lambda peak, w, amp: 0.15 + amp * np.exp(-((doy - peak) / w) ** 2)
    endm = np.stack([green(130, 20, 0.5), green(180, 40, 0.5), green(170, 60, 0.2),
                     green(180, 60, 0.4), 0.12 + 0 * doy, 0.2 + 0 * doy], axis=1)  # (366, 6)
    ndvi = endm @ cover                                                      # (366, n_pix)
    return cover, endm, ndvi


def test_ridge_recovers_endmembers():
    cover, endm, ndvi = _synthetic_scene()
    samp = ln.sample_pure_pixels(cover, n_per_pft=100, seed=0)
    b = ln.ridge_endmember_ndvi(ndvi[:, samp], cover[:, samp], lam=1e-6)
    np.testing.assert_allclose(b, endm, atol=1e-4)


def test_adjust_reproduces_pixel_ndvi():
    cover, endm, ndvi = _synthetic_scene()
    noisy = ndvi * (1 + 0.05 * np.random.default_rng(2).standard_normal(ndvi.shape))
    adj = ln.adjust_to_pixel(endm, cover, noisy)
    recon = np.einsum('tkp,kp->tp', adj, cover)
    np.testing.assert_allclose(recon, noisy, rtol=1e-9)


def _grid(arr, dims, coords):
    return xr.DataArray(arr, dims=dims, coords=coords)


def test_unmix_xr_and_nan_pixels():
    cover, endm, ndvi = _synthetic_scene(n_pix=40 * 50)
    dates = pd.date_range('2020-01-01', periods=366)
    yx = {'y': np.arange(40), 'x': np.arange(50)}
    nd = _grid(ndvi.reshape(366, 40, 50), ('date', 'y', 'x'), {'date': dates, **yx})
    nd[:, 0, 0] = np.nan
    cv = _grid(cover.reshape(6, 40, 50), ('pft', 'y', 'x'), {'pft': list(ln.COVER_PFTS), **yx})
    pn, em = ln.unmix_ndvi(nd, cv, lam=1e-6)
    assert pn.dims == ('date', 'pft', 'y', 'x')
    assert np.all(np.isnan(pn[:, :, 0, 0]))
    np.testing.assert_allclose(pn.sel(pft='pfg')[:, 5, 5], endm[:, 1], atol=1e-3)
    np.testing.assert_allclose(em.values, endm, atol=1e-4)


def _met(dates):
    doy = dates.dayofyear.values
    tavg = 8 + 14 * np.sin(2 * np.pi * (doy - 105) / 365)
    met = xr.Dataset({'tmin_c': ('date', tavg - 7), 'tmax_c': ('date', tavg + 7),
                      'sph': ('date', 0.004 + 0.004 * np.clip(np.sin(2 * np.pi * (doy - 105) / 365), 0, 1)),
                      'swrad_mj': ('date', 17 + 9 * np.sin(2 * np.pi * (doy - 80) / 365))},
                     coords={'date': dates})
    return ln.add_r18_met(met, 1650.0)


def test_end_to_end_partitioned_vs_pure():
    cover, endm, ndvi = _synthetic_scene(n_pix=30 * 30)
    dates = pd.date_range('2020-01-01', periods=366)
    yx = {'y': np.arange(30), 'x': np.arange(30)}
    nd = _grid(ndvi.reshape(366, 30, 30), ('date', 'y', 'x'), {'date': dates, **yx})
    cv = _grid(cover.reshape(6, 30, 30), ('pft', 'y', 'x'), {'pft': list(ln.COVER_PFTS), **yx})
    met = _met(dates)
    part = ln.herb_production_daily(nd, met, 9.0, cover=cv, unmix_kw={'lam': 1e-6})
    pure = ln.herb_production_daily(nd, met, 9.0)
    for ds in (part, pure):
        assert ds['her'].dims == ('date', 'y', 'x')
        assert float(ds['her'].min()) >= 0
        np.testing.assert_allclose(ds['her'], ds['afg'] + ds['pfg'], rtol=1e-6)
    ann = part['her'].sum('date')
    assert 100 < float(ann.mean()) < 5000, float(ann.mean())
    # partitioned NPP = MOD17 NPP on the unmixed PFT NDVI, times PFT cover
    pn = ln.unmix_ndvi(nd, cv, lam=1e-6)[0].sel(pft='pfg', drop=True)
    t = ln.mod17_daily(pn, met['tmin_c'], met['tday_c'], met['vpd_pa'], met['swrad_mj'], GRASS)
    expect = (ln.npp_from_terms(t['psn_net']) * cv.sel(pft='pfg', drop=True)).sum('date')
    np.testing.assert_allclose(part['npp_pfg'].sum('date'), expect, rtol=1e-5)


def test_blockwise_matches_whole_scene():
    cover, endm, ndvi = _synthetic_scene(n_pix=30 * 30)
    ndvi = ndvi * (1 + 0.03 * np.random.default_rng(3).standard_normal(ndvi.shape))
    dates = pd.date_range('2020-01-01', periods=366)
    yx = {'y': np.arange(30), 'x': np.arange(30)}
    nd = _grid(ndvi.reshape(366, 30, 30), ('date', 'y', 'x'), {'date': dates, **yx})
    cv = _grid(cover.reshape(6, 30, 30), ('pft', 'y', 'x'), {'pft': list(ln.COVER_PFTS), **yx})
    met = _met(dates)
    em = ln.fit_endmembers(nd, cv)
    whole = ln.herb_production_daily(nd, met, 9.0, cover=cv, unmix_kw={'endmembers': em})
    blocks = [ln.herb_production_daily(nd.isel(y=s), met, 9.0, cover=cv.isel(y=s),
                                       unmix_kw={'endmembers': em})
              for s in (slice(0, 11), slice(11, 30))]
    joined = xr.concat([b['her'] for b in blocks], dim='y')
    np.testing.assert_allclose(joined, whole['her'], rtol=1e-6)
    assert set(['gpp_afg', 'gpp_pfg', 'gpp_shr']) <= set(whole.data_vars)


def test_to_rap_periods_leap_and_mass():
    for yr, n in [(2020, 366), (2021, 365)]:
        dates = pd.date_range(f'{yr}-01-01', periods=n)
        da = xr.DataArray(np.ones((n, 2)), dims=('date', 'x'), coords={'date': dates})
        p = ln.to_rap_periods(da)
        assert p.sizes['period'] == 23
        assert p['start_doy'].values[0] == 1 and p['start_doy'].values[-1] == 353
        assert p['end_doy'].values[-1] == n and p['end_doy'].values[0] == 16
        np.testing.assert_allclose(p.sum('period'), n)
        np.testing.assert_allclose(p.isel(period=-1), n - 352)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for t in tests:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(tests)} passed')
