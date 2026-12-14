"""
Core functions for the CPER utilization proof of concept.

Utilization is estimated per pixel and day from two inputs:
  * B(t)      HLS standing biomass (kg/ha, daily, smoothed) from the hls_nrt
              temporal zarr stores
  * P16       RAP 16-day herbaceous production (kg/ha per 16-day period)

    SOS         start of season from daily smoothed NDVI (calc_sos logic from
                production/ndvi_smooth_and_sos.ipynb)
    base_bm     mean B over SOS +/- half_win days (residual from last year)
    cumP(t)     RAP production smoothed to daily, accumulated from SOS to t
    avail(t)    base_bm + cumP(t)                 total available forage
    removal(t)  avail(t) - B(t)                   (== cumP - (B - base_bm))
    util_total  100 * removal / avail             primary metric
    util_cyp    100 * removal / cumP              current-year-production
                                                  metric, masked where
                                                  cumP < min_cyp

This module has no Earth Engine dependency (see rap_funcs.py) and imports
dask only lazily, so it can be used for local testing.
"""
import os

import numpy as np
import pandas as pd
import xarray as xr

HLS_NRT_ROOT = os.environ.get('HLS_NRT_ROOT', '/90daydata/cper_neon_aop/hls_nrt')
UTIL_ROOT = os.environ.get('UTIL_ROOT', '/90daydata/cper_neon_aop/utilization')
UTIL_PERSIST = os.environ.get('UTIL_PERSIST', '/project/cper_neon_aop/utilization')
PREFIX = 'cper'

LBS_AC_TO_KG_HA = 1.12085

# CARM grazing-table pasture codes that differ from the shapefile Past_Name_
CARM_CODE_TO_PASTURE = {'NH': '10S', '2930': '29-30'}


# ---------------------------------------------------------------------------
# paths / IO
# ---------------------------------------------------------------------------
def temporal_zarr_path(yr, prefix=PREFIX):
    return os.path.join(HLS_NRT_ROOT, 'zarr', prefix, f'{prefix}_temporal_{yr}.zarr')


def woody_mask_path(yr, prefix=PREFIX):
    return os.path.join(HLS_NRT_ROOT, 'zarr', prefix, f'{prefix}_woody_mask_{yr}.zarr')


def rap16_path(yr, root=UTIL_ROOT):
    return os.path.join(root, 'rap16', f'cper_rap_prod16_{yr}.nc')


def sos_base_path(root=UTIL_ROOT):
    return os.path.join(root, 'cper_sos_base_bm_2015_2025.nc')


# Production that drives utilization (notebook 03's prod_source): RAP 16-day
# (default), our CPER-calibrated model (notebook 10) or the RAP-faithful
# reimplementation (notebook 09, partitioned 'her'). All share the rap16 layout.
PROD_SOURCES = ('rap16', 'lue16cal', 'lue16')


def prod16_path(yr, source='rap16', root=UTIL_ROOT):
    if source not in PROD_SOURCES:
        raise ValueError(f'prod_source must be one of {PROD_SOURCES}, not {source!r}')
    return {'rap16': rap16_path, 'lue16cal': lue16cal_path, 'lue16': lue16_path}[source](yr, root)


def output_suffix(source='rap16'):
    """'' for RAP (the original file names), '_{source}' otherwise, so outputs
    driven by different production sources sit side by side."""
    if source not in PROD_SOURCES:
        raise ValueError(f'prod_source must be one of {PROD_SOURCES}, not {source!r}')
    return '' if source == 'rap16' else f'_{source}'


def util_zarr_path(yr, root=UTIL_ROOT, source='rap16'):
    """Daily utilization store; RAP-driven ones keep the original 'daily' folder."""
    return os.path.join(root, 'daily' + output_suffix(source), f'cper_util_{yr}.zarr')


# RAP-style production from our own NDVI (notebooks 08-09, production/lue_npp.py)
def lue_inputs_path(yr, root=UTIL_ROOT):
    """RAP cover (pft, y, x) and RAP MAT (y, x) on the HLS grid."""
    return os.path.join(root, 'lue_inputs', f'cper_lue_inputs_{yr}.nc')


def lue_elev_path(root=UTIL_ROOT):
    return os.path.join(root, 'lue_inputs', 'cper_elevation.nc')


def umt_gpp16_path(yr, root=UTIL_ROOT):
    return os.path.join(root, 'lue_inputs', f'cper_umt_gpp16_{yr}.nc')


def gridmet_path(y0, y1, root=UTIL_ROOT):
    return os.path.join(root, 'lue_inputs', f'cper_gridmet_{y0}_{y1}.nc')


def lue16_path(yr, root=UTIL_ROOT):
    """Same layout as rap16_path (period, y, x; afg, pfg, her in kg/ha per period)."""
    return os.path.join(root, 'lue16', f'cper_lue_prod16_{yr}.nc')


def lue_cal_dir(root=UTIL_ROOT):
    """CPER calibration of the production model (notebook 10): plot NDVI
    from the temporal stores and the calibration record."""
    return os.path.join(root, 'lue_cal')


def lue16cal_path(yr, root=UTIL_ROOT):
    """16-day production from the CPER-calibrated model (notebook 10)."""
    return os.path.join(root, 'lue16cal', f'{PREFIX}_lue_cal_prod16_{yr}.nc')


def read_netcdf(path, **kwargs):
    """Load a netCDF fully into memory and close the file, so no open handle
    (and HDF5 lock) is left behind to block a later rewrite."""
    with xr.open_dataset(path, **kwargs) as ds:
        return ds.load()


def write_netcdf(ds, path):
    """
    Write via a temp file + atomic rename. Overwrites even if another process
    (e.g. a different notebook kernel) still holds the old file open, since
    that process keeps the old inode rather than locking the path.
    """
    tmp = path + '.tmp'
    if os.path.exists(tmp):
        os.remove(tmp)
    ds.to_netcdf(tmp)
    os.replace(tmp, path)


def open_hls_year(yr, variables=('Biomass', 'NDVI'), prefix=PREFIX, chunks=None):
    """
    Open the hls_nrt temporal zarr store for one year and return the requested
    variables on a complete daily Jan 1 - Dec 31 calendar (dim 'date').

    Missing days (e.g. the current year, or gaps) are reindexed to NaN so that
    positional day indices equal day-of-year - 1, which calc_sos relies on.
    """
    if chunks is None:
        chunks = {'date': -1, 'y': 150, 'x': 150}
    ds = xr.open_zarr(temporal_zarr_path(yr, prefix), decode_coords='all',
                      consolidated=True)
    if 'time' in ds.dims:
        ds = ds.rename({'time': 'date'})
    crs = ds.rio.crs
    ds = ds[list(variables)]
    full = pd.date_range(f'{yr}-01-01', f'{yr}-12-31', freq='D')
    dates = pd.DatetimeIndex(ds['date'].values).normalize()
    ds = ds.assign_coords(date=dates)
    if len(dates) != len(full) or not (dates == full).all():
        ds = ds.reindex(date=full)
    ds = ds.chunk(chunks)
    return ds.rio.write_crs(crs)


def open_woody_mask(yr, like=None, prefix=PREFIX):
    """
    Return a boolean (y, x) DataArray, True where the pixel is rangeland
    (not woody). Falls back to the most recent earlier woody mask; returns
    None (with a printed warning) if none exists.
    """
    for y in range(int(yr), int(yr) - 6, -1):
        p = woody_mask_path(y, prefix)
        if os.path.exists(p):
            wm = xr.open_zarr(p, decode_coords='all', consolidated=True)['woody_mask'].load()
            keep = wm != 1
            if like is not None:
                keep = keep.reindex_like(like, method='nearest', tolerance=1.0)
                keep = keep.fillna(True).astype(bool)
            return keep
    print(f'WARNING: no woody mask found for {yr} or 5 years prior; not masking woody pixels')
    return None


# ---------------------------------------------------------------------------
# start of season
# ---------------------------------------------------------------------------
def running_mean(x, N):
    cumsum = np.cumsum(np.insert(x, 0, 0))
    return (cumsum[N:] - cumsum[:-N]) / float(N)


def calc_sos_1d(ndvi_ts):
    """
    Start of season (0-based day index from Jan 1) for one smoothed daily
    NDVI series covering a full calendar year. Port of calc_sos in
    production/ndvi_smooth_and_sos.ipynb; returns NaN instead of raising when
    the series is too sparse or no SOS is found.
    """
    ndvi_ts = np.asarray(ndvi_ts, dtype='float64')
    if ndvi_ts.size < 300 or np.isnan(ndvi_ts[:250]).mean() > 0.2:
        return np.nan
    try:
        if np.isnan(ndvi_ts).any():
            idx = np.arange(ndvi_ts.size)
            ok = ~np.isnan(ndvi_ts)
            ndvi_ts = np.interp(idx, idx[ok], ndvi_ts[ok])
        ndvi_thresh1 = np.nanpercentile(ndvi_ts[91:201], 40.0)
        date_thresh1 = next(x for x in np.where(ndvi_ts > ndvi_thresh1)[0] if x > 30)
        dndvi_ts = np.ones_like(ndvi_ts) * np.nan
        dndvi_ts[25:] = running_mean(np.diff(ndvi_ts), 25)
        dndvi_thresh2 = np.nanpercentile(dndvi_ts[:date_thresh1], 35.0)
        sos = np.where(dndvi_ts[:date_thresh1] < dndvi_thresh2)[0][-1]
        return float(sos)
    except (StopIteration, IndexError, ValueError):
        return np.nan


def calc_sos_xr(ndvi, time_dim='date'):
    """Per-pixel SOS (0-based day index) from a (date, y, x) NDVI DataArray."""
    if ndvi.chunks is not None:
        ndvi = ndvi.chunk({time_dim: -1})
    sos = xr.apply_ufunc(
        calc_sos_1d, ndvi,
        input_core_dims=[[time_dim]],
        vectorize=True,
        dask='parallelized',
        output_dtypes=['float32'])
    return sos.rename('SOS_idx')


def regularize_sos(sos, zones, max_dev=30):
    """
    Replace failed (NaN) SOS values, and values more than max_dev days from
    their zone median, with the zone median. Pixels outside any zone
    (zones == 0 / '') fall back to the AOI median.

    Parameters
    ----------
    sos : (y, x) DataArray, in-memory
    zones : (y, x) array-like of zone labels (e.g. pasture id), same shape

    Returns
    -------
    sos_fixed, sos_flag  where flag 0 = original, 1 = failed->filled,
                         2 = outlier->replaced
    """
    vals = np.asarray(sos.values, dtype='float32').copy()
    z = np.asarray(zones)
    flag = np.zeros(vals.shape, dtype='int8')
    aoi_med = np.nanmedian(vals)
    med = np.full(vals.shape, aoi_med, dtype='float32')
    for zone in np.unique(z):
        if zone in (0, '', None, 'UNK'):
            continue
        sel = z == zone
        m = np.nanmedian(vals[sel]) if np.isfinite(vals[sel]).any() else aoi_med
        med[sel] = m
    failed = ~np.isfinite(vals)
    outlier = ~failed & (np.abs(vals - med) > max_dev)
    vals[failed] = med[failed]
    vals[outlier] = med[outlier]
    flag[failed] = 1
    flag[outlier] = 2
    sos_fixed = sos.copy(data=np.round(vals))
    sos_flag = xr.DataArray(flag, coords=sos.coords, dims=sos.dims, name='sos_flag')
    return sos_fixed.rename('SOS_idx'), sos_flag


def base_bm_xr(bm, sos, half_win=7, time_dim='date'):
    """
    Mean standing biomass over SOS +/- half_win days per pixel.
    bm is (date, y, x) on a full Jan 1 - Dec 31 calendar; sos is the 0-based
    day index (y, x).
    """
    day_idx = xr.DataArray(np.arange(bm.sizes[time_dim]), dims=[time_dim],
                           coords={time_dim: bm[time_dim]})
    win = np.abs(day_idx - sos) <= half_win
    return bm.where(win).mean(time_dim).rename('base_bm')


# ---------------------------------------------------------------------------
# RAP 16-day -> daily
# ---------------------------------------------------------------------------
def rap16_to_daily_cum(prod16, end_doy, n_days, start_doy=None, axis=0):
    """
    Mass-conserving conversion of 16-day period production to a daily
    *cumulative* curve (production accumulated from Jan 1 through the end of
    each day).

    Knots are the cumulative totals at period boundaries; a monotone PCHIP
    interpolant through them is evaluated at each day end. Because PCHIP is
    monotone for monotone data, daily increments are never negative, and
    cumulative values at period boundaries equal the RAP totals exactly.

    Parameters
    ----------
    prod16 : ndarray, (n_periods, ...) production per period (>= 0); NaN
             pixels propagate as NaN
    end_doy : (n_periods,) 1-based day-of-year of the last day of each period
              (values > n_days are clipped to n_days)
    n_days : int, days in the year (365/366)
    start_doy : optional 1-based first day of the first period; defaults to
                end_doy[0] - 15
    """
    # imported here, not at module level: dask workers unpickle util_funcs to
    # run calc_sos_1d, and on Atlas scipy can fail to load in worker processes
    # (system libstdc++ older than the conda env's; GLIBCXX_3.4.30 not found)
    from scipy.interpolate import PchipInterpolator

    prod16 = np.moveaxis(np.asarray(prod16, dtype='float64'), axis, 0)
    end_doy = np.minimum(np.asarray(end_doy, dtype='float64'), n_days)
    if start_doy is None:
        start_doy = max(end_doy[0] - 15, 1)
    nan_mask = np.isnan(prod16).all(axis=0)
    p = np.nan_to_num(np.clip(prod16, 0, None))
    cum = np.cumsum(p, axis=0)

    # knots in "end of day" coordinates (x = DOY at end of that day; x = 0 is
    # the start of Jan 1). Cumulative production is 0 at the start of the
    # first period and at x = 0.
    x = np.concatenate([[0.0, float(start_doy) - 1.0], end_doy])
    y = np.concatenate([np.zeros((2,) + p.shape[1:]), cum], axis=0)
    # drop duplicate x (start_doy == 1, or several periods clipped to n_days),
    # keeping the last (largest cumulative) value of each
    keep = np.r_[x[1:] != x[:-1], True]
    x, y = x[keep], y[keep]

    days = np.arange(1, n_days + 1, dtype='float64')
    out = PchipInterpolator(x, y, axis=0, extrapolate=False)(np.minimum(days, x[-1]))
    out[days > x[-1]] = y[-1]  # hold the annual total after the final knot
    out[:, nan_mask] = np.nan
    return np.moveaxis(out, 0, axis)


def rap16_to_daily_cum_xr(prod16, year, period_dim='period'):
    """
    xarray wrapper. prod16 is (period, y, x) with coords 'end_doy' and
    'start_doy' on the period dim. Returns a (date, y, x) cumulative daily
    production DataArray for the full calendar year.
    """
    dates = pd.date_range(f'{year}-01-01', f'{year}-12-31', freq='D')
    end_doy = prod16['end_doy'].values
    start_doy = int(prod16['start_doy'].values[0])
    arr = prod16.transpose(period_dim, ...).values
    out = rap16_to_daily_cum(arr, end_doy, len(dates), start_doy=start_doy)
    dims = ('date',) + tuple(d for d in prod16.dims if d != period_dim)
    coords = {k: v for k, v in prod16.coords.items()
              if period_dim not in v.dims}
    coords['date'] = dates
    return xr.DataArray(out.astype('float32'), dims=dims, coords=coords,
                        name='cum_prod_jan1')


# ---------------------------------------------------------------------------
# utilization
# ---------------------------------------------------------------------------
def calc_utilization(bm, base_bm, cum_prod_jan1, sos, min_cyp=50.0, time_dim='date'):
    """
    Compute utilization variables on a (date, y, x) grid.

    Parameters
    ----------
    bm : standing biomass B(t), kg/ha
    base_bm : (y, x) biomass at SOS, kg/ha
    cum_prod_jan1 : daily cumulative RAP production from Jan 1, kg/ha
    sos : (y, x) 0-based SOS day index
    min_cyp : util_cyp is masked where cumP < min_cyp kg/ha

    Returns
    -------
    Dataset with cum_prod, avail, removal, util_total, util_cyp, neg_flag;
    all NaN before SOS.
    """
    n = bm.sizes[time_dim]
    day_idx = xr.DataArray(np.arange(n), dims=[time_dim], coords={time_dim: bm[time_dim]})
    after_sos = day_idx >= sos
    cum_at_sos = cum_prod_jan1.where(day_idx == sos).sum(time_dim, min_count=1)
    cum_prod = (cum_prod_jan1 - cum_at_sos).clip(min=0).where(after_sos)
    avail = (base_bm + cum_prod).where(after_sos)
    removal = (avail - bm).where(after_sos)
    util_total = 100.0 * removal / avail.where(avail > 0)
    util_cyp = 100.0 * removal / cum_prod.where(cum_prod >= min_cyp)
    neg_flag = (removal < 0).where(removal.notnull())
    ds = xr.Dataset({
        'Biomass': bm.where(after_sos),
        'cum_prod': cum_prod,
        'avail': avail,
        'removal': removal,
        'util_total': util_total,
        'util_cyp': util_cyp,
        'neg_flag': neg_flag,
    })
    # broadcasting (y, x) + (date, y, x) puts y, x first; keep bm's dim order
    ds = ds.transpose(*bm.dims)
    units = {'Biomass': 'kg/ha', 'cum_prod': 'kg/ha', 'avail': 'kg/ha',
             'removal': 'kg/ha', 'util_total': '%', 'util_cyp': '%',
             'neg_flag': '1 = removal < 0'}
    for k, u in units.items():
        ds[k].attrs['units'] = u
    return ds


def util_from_means(df, min_cyp=50.0):
    """
    Pasture-scale utilization as a ratio of means (columns removal, avail,
    cum_prod must already be pasture means).
    """
    df = df.copy()
    df['util_total_pct'] = 100.0 * df['removal'] / df['avail'].where(df['avail'] > 0)
    df['util_cyp_pct'] = 100.0 * df['removal'] / df['cum_prod'].where(df['cum_prod'] >= min_cyp)
    return df


# ---------------------------------------------------------------------------
# pastures / exclosures
# ---------------------------------------------------------------------------
def pasture_shapefile(yr, repo_root):
    """Pasture boundary file and name column for a given year."""
    if yr >= 2025:
        return (os.path.join(repo_root, 'extras/carm3/data/pastures/'
                             'cper_pastures_2025_w_carm3_zones_w_excl.shp'), 'Viewer_ID')
    return (os.path.join(repo_root, 'data/ground/boundaries/'
                         'cper_pastures_2022_w_exclosures_spk.shp'), 'Past_Name_')


def load_units(yr, repo_root, crs, min_excl_ha=0.4):
    """
    Load pasture polygons (dissolved by name) plus exclosures, which are the
    interior rings (holes) of the "w_exclosures" pasture polygons. Returns a
    GeoDataFrame with columns Pasture, unit_type ('pasture'|'exclosure'),
    geometry, in `crs`.
    """
    import geopandas as gpd
    from shapely.geometry import Polygon

    f, name_col = pasture_shapefile(yr, repo_root)
    g = gpd.read_file(f)
    g = g.rename(columns={name_col: 'Pasture'})
    g = g[g['Pasture'].notnull()]
    g['Pasture'] = g['Pasture'].astype(str).str.upper()

    holes = []
    for _, r in g.iterrows():
        geoms = r.geometry.geoms if r.geometry.geom_type == 'MultiPolygon' else [r.geometry]
        for p in geoms:
            for ring in p.interiors:
                poly = Polygon(ring)
                if poly.area / 1e4 >= min_excl_ha:
                    holes.append({'parent': r['Pasture'], 'geometry': poly})
    excl = gpd.GeoDataFrame(holes, geometry='geometry', crs=g.crs)
    if len(excl):
        excl = excl.drop_duplicates(subset='geometry')
        # holes that are (partly) other named pastures nested in a parent
        # (e.g. CARM3 sub-zones in 2025) are not exclosures
        all_past = g.unary_union
        ovl = np.array([geom.intersection(all_past).area / geom.area for geom in excl.geometry])
        excl = excl[ovl < 0.1].copy()
        excl['n'] = excl.groupby('parent').cumcount() + 1
        excl['Pasture'] = 'EXCL_' + excl['parent'] + '_' + excl['n'].astype(str)
        excl['unit_type'] = 'exclosure'

    past = g[['Pasture', 'geometry']].dissolve('Pasture').reset_index()
    past['unit_type'] = 'pasture'
    units = pd.concat([past, excl[['Pasture', 'unit_type', 'geometry']]] if len(excl) else [past],
                      ignore_index=True)
    return gpd.GeoDataFrame(units, geometry='geometry', crs=g.crs).to_crs(crs)


def units_mask(units, like):
    """
    Rasterize unit polygons onto the grid of `like` (a (y, x) or (date, y, x)
    object with rio metadata). Exclosures are burned after pastures so they
    take precedence. Returns a (y, x) DataArray of unit names ('' = none).
    """
    from hlsstack.hls_funcs.masks import shp2mask

    units = units.reset_index(drop=True)
    order = np.argsort((units['unit_type'] == 'exclosure').values, kind='stable')
    units = units.iloc[order].reset_index(drop=True)
    shapes = [(geom, i + 1) for i, geom in enumerate(units.geometry)]
    tmpl = like.isel({d: 0 for d in like.dims if d not in ('y', 'x')}) if like.ndim > 2 else like
    ids = shp2mask(shp=shapes, xr_object=tmpl, transform=tmpl.rio.transform(recalc=True),
                   outshape=(tmpl.sizes['y'], tmpl.sizes['x']), dtype='int32')
    names = np.array([''] + units['Pasture'].tolist(), dtype=object)
    return xr.DataArray(names[ids.values].astype(str), coords={'y': tmpl['y'], 'x': tmpl['x']},
                        dims=('y', 'x'), name='Pasture')


# ---------------------------------------------------------------------------
# grazing records
# ---------------------------------------------------------------------------
def load_grazing_records(repo_root):
    """
    Combine CARM/TRM grazing records (2013-2023) and LTGI 28-day stocking
    (2000-2024) into one table: Year, Pasture, Treatment, Rest, NumSteers,
    DateIn, DateOut, source, date_source.

    15E is both LTGI_MOD and TRM from 2014 on, so it appears in both tables.
    The CARM/TRM record is kept, but where it has no DateIn/DateOut (TRM in
    2020-2021) those are taken from the LTGI record; date_source says which
    table each row's dates came from.
    """
    carm = pd.read_csv(os.path.join(repo_root, 'data/ground/grazing/CARM_ActualGrazingInfov4_2013-2023.csv'))
    carm = carm.assign(
        Pasture=carm['PastureCode'].replace(CARM_CODE_TO_PASTURE).str.upper(),
        DateIn=pd.to_datetime(carm['DateInPasture'], format='%m/%d/%Y', errors='coerce'),
        DateOut=pd.to_datetime(carm['DateOutPasture'], format='%m/%d/%Y', errors='coerce'),
        Rest=carm['Rest'].fillna(0).astype(int),
        source='CARM')
    carm = carm[['Year', 'Pasture', 'Treatment', 'Rest', 'NumSteers', 'DateIn', 'DateOut', 'source']].copy()

    ltgi = pd.read_csv(os.path.join(
        repo_root, 'data/ground/cattle_weights/cper_28day_stocking_rate_2000-present_2024-10-28.csv'))
    ltgi = ltgi[ltgi['Treatment'].str.startswith('LTGI')]
    ltgi = pd.DataFrame({
        'Year': ltgi['Year'],
        'Pasture': ltgi['Pasture'].str.upper(),
        'Treatment': ltgi['Treatment'],
        'Rest': 0,
        'NumSteers': pd.to_numeric(ltgi['Allocation.number'], errors='coerce'),
        'DateIn': pd.to_datetime(ltgi['Actual.on.date']),
        'DateOut': pd.to_datetime(ltgi['Actual.off.date']),
        'source': 'LTGI'})
    # 15E is both LTGI_MOD and TRM in 2014+; keep the CARM/TRM record there,
    # filling dates it lacks from the LTGI record of the same pasture-year
    key = ['Year', 'Pasture']
    lt_dates = ltgi.drop_duplicates(key).set_index(key)[['DateIn', 'DateOut']]
    carm['date_source'] = 'CARM'
    fill = carm['DateIn'].isna() & carm['DateOut'].isna()
    idx = pd.MultiIndex.from_frame(carm.loc[fill, key])
    fill_in = lt_dates['DateIn'].reindex(idx).values
    fill_out = lt_dates['DateOut'].reindex(idx).values
    carm.loc[fill, 'DateIn'] = fill_in
    carm.loc[fill, 'DateOut'] = fill_out
    carm.loc[fill & carm['DateIn'].notna(), 'date_source'] = 'LTGI'
    ltgi['date_source'] = 'LTGI'
    dup = ltgi.set_index(key).index.isin(carm.set_index(key).index)
    return pd.concat([carm, ltgi[~dup]], ignore_index=True)
