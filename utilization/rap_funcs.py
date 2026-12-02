"""
RAP 16-day herbaceous production: Earth Engine download and RAP API
cross-check, for the CPER utilization proof of concept.

Run in an environment with the `ee` package (on Atlas: hls_nrt_gee_env, the
same env used by py_hls_nrt/hls_woody_mask.py). EE authentication and AOI
tiling reuse py_hls_nrt's hls_woody_mask helpers (_init_ee, _tile_bounds).

Conversion NPP -> aboveground herbaceous biomass (lbs/acre) follows RAP's
published GEE conversion (Robinson et al. 2019; Jones et al. 2021):

    agb = NPP * 0.0001        # stored scale -> kg C / m^2
              * 2.20462       # kg C -> lbs C
              * 4046.86       # per m^2 -> per acre
              * fANPP         # fraction of NPP aboveground
              / 0.47          # carbon -> biomass
    fANPP = 0.0129 * MAT + 0.171, MAT = mean annual temperature (deg C)

VERIFY these constants and the MAT asset against RAP's current conversion
script (https://code.earthengine.google.com/91c11938c061abbe99d26c0cd3fa9980).
The notebook cross-checks the converted grid against RAP's production16dayV3
API (already lbs/acre), and can fall back to an API-derived per-year factor.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import requests
import xarray as xr

RAP_NPP16 = 'projects/rap-data-365417/assets/npp-partitioned-16day-v3'
RAP_NPP16_PROV = 'projects/rap-data-365417/assets/npp-partitioned-16day-v3-provisional'
RAP_MAT = 'projects/rap-data-365417/assets/gridmet-MAT'
NPP_BANDS = ['afgNPP', 'pfgNPP']
RAP_API_16DAY = 'https://us-central1-rap-data-365417.cloudfunctions.net/production16dayV3'

FILL = -9999.0
LBS_AC_TO_KG_HA = 1.12085  # same as util_funcs; duplicated so this module needs no scipy


def _woody_helpers():
    """Import EE helpers from py_hls_nrt/hls_woody_mask.py."""
    py_hls_nrt = os.environ.get('PY_HLS_NRT', '/project/cper_neon_aop/py_hls_nrt')
    if py_hls_nrt not in sys.path:
        sys.path.insert(0, py_hls_nrt)
    from hls_woody_mask import _init_ee, _tile_bounds  # noqa: E402
    return _init_ee, _tile_bounds


def init_ee(ee_key_path=None):
    _init_ee, _ = _woody_helpers()
    _init_ee(ee_key_path)


def npp_to_agb_lbs(img, mat_coll):
    """Convert one 16-day NPP image (afgNPP, pfgNPP) to lbs/acre AGB."""
    import ee
    yr = ee.Date(img.get('system:time_start')).get('year')
    mat = (mat_coll.filter(ee.Filter.calendarRange(yr, yr, 'year')).first()
           .select([0]))
    fanpp = mat.multiply(0.0129).add(0.171)
    agb = (img.select(NPP_BANDS).multiply(0.0001)
           .multiply(2.20462).multiply(4046.86)
           .multiply(fanpp).divide(0.47))
    return agb.rename(['afg', 'pfg']).copyProperties(img, img.propertyNames())


def describe_collection(year, asset=RAP_NPP16):
    """Return a DataFrame of image ids, band names and date properties for a year."""
    import ee
    coll = ee.ImageCollection(asset).filterDate(f'{year}-01-01', f'{year + 1}-01-01')
    info = coll.getInfo()
    rows = []
    for f in info.get('features', []):
        p = f.get('properties', {})
        rows.append({
            'id': f.get('id'),
            'bands': [b['id'] for b in f.get('bands', [])],
            'time_start': pd.to_datetime(p.get('system:time_start'), unit='ms'),
            'time_end': (pd.to_datetime(p['system:time_end'], unit='ms')
                         if 'system:time_end' in p else pd.NaT),
            'props': {k: v for k, v in p.items() if not k.startswith('system:')},
        })
    return pd.DataFrame(rows)


def period_table(year, asset=RAP_NPP16):
    """
    Period start/end DOY for each 16-day image in a year, from
    system:time_start (start) and system:time_end (exclusive end) when
    present, otherwise start + 16 days.
    """
    d = describe_collection(year, asset).sort_values('time_start').reset_index(drop=True)
    if d.empty:
        return d
    start = d['time_start'].dt.normalize()
    end_excl = d['time_end'].dt.normalize().where(d['time_end'].notnull(), start + pd.Timedelta(days=16))
    end_incl = end_excl - pd.Timedelta(days=1)
    n_days = 366 if pd.Timestamp(f'{year}-12-31').dayofyear == 366 else 365
    d['start_doy'] = np.clip(start.dt.dayofyear.where(start.dt.year == year, 1), 1, n_days)
    d['end_doy'] = np.where(end_incl.dt.year > year, n_days, end_incl.dt.dayofyear)
    return d


def download_rap16_year(year, target, asset=RAP_NPP16, ee_key_path=None, buffer_m=200):
    """
    Download one year of RAP 16-day production (afg, pfg; lbs/acre) over the
    extent of `target` (an xarray object with rio CRS on the HLS analysis
    grid), regrid to it with nearest neighbour, convert to kg/ha.

    Returns a Dataset with dims (period, y, x), variables afg, pfg, her
    (kg/ha per period), period coords start_doy/end_doy/time_start, and
    attrs recording the asset used.
    """
    import ee
    import rioxarray as riox
    from rasterio.enums import Resampling
    from rioxarray.merge import merge_arrays

    _init_ee, _tile_bounds = _woody_helpers()
    _init_ee(ee_key_path)

    periods = period_table(year, asset)
    if periods.empty:
        raise RuntimeError(f'No images in {asset} for {year}')
    ids = periods['id'].tolist()

    mat_coll = ee.ImageCollection(RAP_MAT)
    imgs = [npp_to_agb_lbs(ee.Image(i), mat_coll) for i in ids]
    band_names = []
    for k in range(len(imgs)):
        band_names += [f'p{k:02d}_afg', f'p{k:02d}_pfg']
    stack = ee.Image.cat(imgs).rename(band_names).toFloat().unmask(FILL)

    crs = target.rio.crs.to_string()
    xmin, ymin, xmax, ymax = target.rio.bounds()
    bounds = [float(xmin - buffer_m), float(ymin - buffer_m),
              float(xmax + buffer_m), float(ymax + buffer_m)]
    tiles, _, _ = _tile_bounds(bounds, scale=30, n_bands=len(band_names))

    with tempfile.TemporaryDirectory() as tmpdir:
        das = []
        for i, (tx0, ty0, tx1, ty1) in enumerate(tiles):
            region = ee.Geometry.Rectangle([tx0, ty0, tx1, ty1], proj=crs, geodesic=False)
            url = stack.getDownloadURL({'region': region, 'scale': 30, 'crs': crs,
                                        'format': 'GEO_TIFF'})
            resp = requests.get(url, timeout=600)
            resp.raise_for_status()
            fp = os.path.join(tmpdir, f'rap16_{year}_{i}.tif')
            with open(fp, 'wb') as f:
                f.write(resp.content)
            das.append(riox.open_rasterio(fp, masked=False).load())
        da = das[0] if len(das) == 1 else merge_arrays(das)

    da = da.assign_coords(band=band_names)
    da = da.where(da != FILL)
    da = da.rio.write_nodata(np.nan).rio.write_crs(crs)
    da = da.rio.reproject_match(target, resampling=Resampling.nearest)

    n = len(ids)
    afg = da.sel(band=[f'p{k:02d}_afg' for k in range(n)]).values * LBS_AC_TO_KG_HA
    pfg = da.sel(band=[f'p{k:02d}_pfg' for k in range(n)]).values * LBS_AC_TO_KG_HA
    coords = {'period': np.arange(n),
              'start_doy': ('period', periods['start_doy'].astype(int).values),
              'end_doy': ('period', periods['end_doy'].astype(int).values),
              'time_start': ('period', periods['time_start'].values),
              'y': da['y'].values, 'x': da['x'].values}
    ds = xr.Dataset({'afg': (('period', 'y', 'x'), afg.astype('float32')),
                     'pfg': (('period', 'y', 'x'), pfg.astype('float32'))}, coords=coords)
    ds['her'] = (ds['afg'] + ds['pfg']).astype('float32')
    for v in ['afg', 'pfg', 'her']:
        ds[v].attrs['units'] = 'kg/ha per 16-day period'
    ds = ds.rio.write_crs(crs)
    ds.attrs.update({'source_asset': asset, 'mat_asset': RAP_MAT, 'year': int(year),
                     'conversion': 'NPP*0.0001*2.20462*4046.86*(0.0129*MAT+0.171)/0.47 lbs/ac '
                                   f'* {LBS_AC_TO_KG_HA} -> kg/ha',
                     'created': pd.Timestamp.utcnow().isoformat()})
    return ds


# ---------------------------------------------------------------------------
# RAP API cross-check
# ---------------------------------------------------------------------------
def rap_api_16day(geom_4326, year, mask=False, timeout=300):
    """
    Query RAP's production16dayV3 API for one (Multi)Polygon in EPSG:4326.
    Returns a DataFrame with date, year, doy, AFG, PFG, HER (lbs/acre).
    """
    from shapely.geometry import mapping
    feature = {'type': 'Feature', 'geometry': mapping(geom_4326),
               'properties': {'mask': bool(mask), 'year': int(year)}}
    resp = requests.post(RAP_API_16DAY, json=feature, timeout=timeout)
    resp.raise_for_status()
    tab = resp.json()['properties']['production16day']
    df = pd.DataFrame(tab[1:], columns=tab[0])
    df['date'] = pd.to_datetime(df['date'])
    return df
