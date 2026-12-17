"""
Earth Engine extractions behind data/training/lue/ (production calibration and
the 2023-2025 RAP divergence diagnosis). Run from production/.

    # 1. GeoJSON inputs from the repo shapefiles (needs geopandas, e.g. hls_nrt_env)
    python ee_lue_extracts.py geojson OUT_DIR
    # 2. EE extractions (need earthengine-api; plot_rap16 also imports
    #    utilization/rap_funcs.py, so it needs xarray too, e.g. hls_nrt_ee_env)
    python ee_lue_extracts.py plot_elev_mat     OUT_DIR/plot_centroids.csv ../data/training/lue/cper_plot_elev_mat.csv
    python ee_lue_extracts.py plot_rap16        OUT_DIR/plots_4326.geojson ../data/training/lue/cper_plot_rap16_2014_2022.csv 2014 2022
    python ee_lue_extracts.py pasture_composites OUT_DIR/pastures_4326.geojson ../data/training/lue/cper_pasture_landsat_rapcover_2015_2025.csv 2015 2025
    python ee_lue_extracts.py pasture_scenes    OUT_DIR/pastures_4326.geojson ../data/training/lue/cper_pasture_landsat_scenes_2015_2025.csv 2015 2025
    python ee_lue_extracts.py tower_scenes      ../data/training/lue/flux/us_xcp_hls_scenes_2018_2024.csv 2018 2024
    python ee_lue_extracts.py tower_scenes      ../data/training/lue/flux/ars_15e_hls_scenes_2016_2024.csv 2016 2024 15E
    python ee_lue_extracts.py tower_scenes      ../data/training/lue/flux/ars_10s_hls_scenes_2016_2024.csv 2016 2024 10S

Outputs:
  plot_elev_mat       3DEP elevation and RAP gridmet-MAT (2014-2025) at each
                      plot centroid, joined to the centroid table.
  plot_rap16          RAP 16-day herbaceous production (kg/ha, afg/pfg)
                      averaged over each plot polygon.
  pasture_composites  RAP v3 cover by pasture and year, plus Landsat 8/9
                      Collection 2 NDVI median composites: dormant (Jan-Mar and
                      Nov-Dec), season (Apr 15-Oct 15), peak (Jun-Aug) and the
                      season max. Pastures are the 2022 pasture polygons
                      (util_funcs.load_units(2022)), exclosures excluded.
  pasture_scenes      Per-scene Landsat 8/9 NDVI by pasture: mean over clear
                      pixels and the clear fraction, for building daily
                      pasture NDVI series independent of the HLS pipeline.
  tower_scenes        Per-scene HLS v2.0 (L30 + S30) NDVI within 100, 250 and
                      500 m of a CPER flux tower (TOWERS: US-xCP by default,
                      or the USDA-ARS towers 15E and 10S): clear-pixel mean
                      and clear/total pixel counts. Input to flux_tower.py.
"""
import csv
import json
import os
import sys


def _ee():
    import ee
    ee.Initialize()
    return ee


def _fc_from_geojson(ee, path, key):
    gj = json.load(open(path))
    return ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry']), {key: f['properties'][key]})
                                 for f in gj['features']])


def _landsat_ndvi(ee, aoi):
    """Landsat 8 + 9 Collection 2 L2 NDVI with clouds, cirrus, shadows and
    snow masked (QA_PIXEL bits 1-5)."""
    def f(img):
        mask = img.select('QA_PIXEL').bitwiseAnd(0b111110).eq(0)
        sr = img.select(['SR_B4', 'SR_B5']).multiply(0.0000275).add(-0.2)
        return (sr.normalizedDifference(['SR_B5', 'SR_B4']).rename('ndvi').updateMask(mask)
                .copyProperties(img, ['system:time_start', 'SPACECRAFT_ID']))
    coll = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
            .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')).filterBounds(aoi))
    return ee.ImageCollection(coll.map(f))


def cmd_geojson(out_dir):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utilization'))
    import geopandas as gpd
    import util_funcs as uf
    import lue_calibrate as lc
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    os.makedirs(out_dir, exist_ok=True)
    g = lc.load_plots(repo)
    c = g.geometry.centroid
    ll = gpd.GeoSeries(c, crs=g.crs).to_crs(4326)
    cent = g[['Pasture', 'Id']].copy()
    cent['x_utm13'], cent['y_utm13'] = c.x.round(1), c.y.round(1)
    cent['lon'], cent['lat'] = ll.x.round(6), ll.y.round(6)
    cent.to_csv(os.path.join(out_dir, 'plot_centroids.csv'), index=False)
    g[['Id', 'geometry']].to_crs(4326).to_file(os.path.join(out_dir, 'plots_4326.geojson'), driver='GeoJSON')
    u = uf.load_units(2022, repo, 'EPSG:4326')
    u[u['unit_type'] == 'pasture'][['Pasture', 'geometry']].to_file(
        os.path.join(out_dir, 'pastures_4326.geojson'), driver='GeoJSON')


def cmd_plot_elev_mat(centroids_csv, out_csv, y0=2014, y1=2025):
    import pandas as pd
    ee = _ee()
    rows = list(csv.DictReader(open(centroids_csv)))
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r['lon']), float(r['lat'])]), {'Id': r['Id']})
                               for r in rows])
    mat = ee.ImageCollection('projects/rap-data-365417/assets/gridmet-MAT')
    img = ee.ImageCollection('USGS/3DEP/10m_collection').select('elevation').mosaic().rename('elev_m')
    for yr in range(int(y0), int(y1) + 1):
        img = img.addBands(mat.filter(ee.Filter.calendarRange(yr, yr, 'year')).first().select([0]).rename(f'mat_{yr}'))
    res = img.reduceRegions(fc, ee.Reducer.first(), scale=10).getInfo()['features']
    vals = pd.DataFrame([ft['properties'] for ft in res])
    out = pd.read_csv(centroids_csv).merge(vals, on='Id')
    for c in out.columns:
        if c == 'elev_m' or c.startswith('mat_'):
            out[c] = out[c].round(3)
    out.to_csv(out_csv, index=False)


def cmd_plot_rap16(plots_geojson, out_csv, y0, y1):
    import pandas as pd
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utilization'))
    import rap_funcs as rf
    ee = _ee()
    fc = _fc_from_geojson(ee, plots_geojson, 'Id')
    mat_coll = ee.ImageCollection(rf.RAP_MAT)
    rows = []
    for yr in range(int(y0), int(y1) + 1):
        per = rf.period_table(yr)
        imgs = [rf.npp_to_agb_lbs(ee.Image(i), mat_coll) for i in per['id']]
        names = [f'p{k:02d}_{v}' for k in range(len(imgs)) for v in ('afg', 'pfg')]
        stack = ee.Image.cat(imgs).rename(names)
        res = stack.reduceRegions(fc, ee.Reducer.mean(), scale=30, crs='EPSG:5070').getInfo()['features']
        for ft in res:
            p = ft['properties']
            for k, (s, e) in enumerate(zip(per['start_doy'], per['end_doy'])):
                rows.append({'Id': p['Id'], 'Year': yr, 'period': k, 'start_doy': int(s), 'end_doy': int(e),
                             'afg': p[f'p{k:02d}_afg'] * rf.LBS_AC_TO_KG_HA,
                             'pfg': p[f'p{k:02d}_pfg'] * rf.LBS_AC_TO_KG_HA})
        print(yr, len(per), 'periods', flush=True)
    pd.DataFrame(rows).round(3).to_csv(out_csv, index=False)


def cmd_pasture_composites(pastures_geojson, out_csv, y0, y1):
    import pandas as pd
    ee = _ee()
    fc = _fc_from_geojson(ee, pastures_geojson, 'Pasture')
    ls = _landsat_ndvi(ee, fc.geometry().bounds())
    cover = ee.ImageCollection('projects/rap-data-365417/assets/vegetation-cover-v3')
    rows = []
    for yr in range(int(y0), int(y1) + 1):
        img = cover.filter(ee.Filter.calendarRange(yr, yr, 'year')).first().select(
            ['AFG', 'PFG', 'SHR', 'TRE', 'BGR', 'LTR'])
        season = ls.filterDate(f'{yr}-04-15', f'{yr}-10-15')
        comps = {'ndvi_peak': ls.filterDate(f'{yr}-06-01', f'{yr}-09-01').median(),
                 'ndvi_season': season.median(),
                 'ndvi_dormant': ls.filterDate(f'{yr}-01-01', f'{yr}-03-31')
                 .merge(ls.filterDate(f'{yr}-11-01', f'{yr + 1}-01-01')).median(),
                 'ndvi_max': season.max()}
        for k, c in comps.items():
            img = img.addBands(c.rename(k))
        res = img.reduceRegions(fc, ee.Reducer.mean(), scale=30, crs='EPSG:32613').getInfo()['features']
        n_sc = season.size().getInfo()
        rows += [{'year': yr, 'n_scenes_season': n_sc, **ft['properties']} for ft in res]
        print(yr, n_sc, flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def cmd_pasture_scenes(pastures_geojson, out_csv, y0, y1):
    import pandas as pd
    ee = _ee()
    fc = _fc_from_geojson(ee, pastures_geojson, 'Pasture')
    ls = _landsat_ndvi(ee, fc.geometry().bounds())

    def per_scene(img):
        nd = img.select('ndvi')
        both = nd.addBands(nd.mask().gt(0).unmask(0).rename('clear'))
        red = both.reduceRegions(fc, ee.Reducer.mean(), scale=30, crs='EPSG:32613')
        return red.map(lambda f: f.set({'time': img.get('system:time_start'),
                                        'sensor': img.get('SPACECRAFT_ID')}))
    rows = []
    for yr in range(int(y0), int(y1) + 1):
        n = 0
        for m0 in (1, 4, 7, 10):   # quarters keep each query under EE's 5000-element limit
            end = f'{yr}-{m0 + 3:02d}-01' if m0 < 10 else f'{yr + 1}-01-01'
            feats = ls.filterDate(f'{yr}-{m0:02d}-01', end).map(per_scene).flatten()
            res = feats.filter(ee.Filter.gt('clear', 0)).getInfo()['features']
            rows += [ft['properties'] for ft in res]
            n += len(res)
        print(yr, n, 'pasture-scenes', flush=True)
    d = pd.DataFrame(rows)
    d['date'] = pd.to_datetime(d['time'], unit='ms').dt.normalize()
    d[['Pasture', 'date', 'sensor', 'ndvi', 'clear']].sort_values(['Pasture', 'date']).round(4).to_csv(
        out_csv, index=False)


# Flux tower locations (lon, lat). US-xCP: NEON CPER tower (pasture 23W).
# 15E and 10S: USDA-ARS CARM pair (TRM and AGM "Nighthawk"), converted from
# EPSG:32613 (520230, 4520250) and (519619, 4521051) in hls_nrt's
# data/ground/EC_Tower_Locations19_20.csv.
TOWERS = {'US-xCP': (-104.7456, 40.8155),
          '15E': (-104.76006, 40.83303),
          '10S': (-104.76728, 40.84026)}
TOWER_LONLAT = TOWERS['US-xCP']
TOWER_RADII = (100, 250, 500)         # m


def cmd_tower_scenes(out_csv, y0, y1, site='US-xCP'):
    """Per-scene HLS v2.0 (L30 + S30) NDVI around a flux tower (TOWERS key):
    mean over clear pixels (Fmask bits 1-5: cloud, adjacent, shadow, snow/ice,
    water) in each buffer radius, with the clear and total pixel counts."""
    import pandas as pd
    ee = _ee()
    pt = ee.Geometry.Point(list(TOWERS[site]))

    def per_scene(sensor, nir):
        def f(img):
            fm = img.select('Fmask')
            bad = fm.bitwiseAnd(0b111110).neq(0)
            nd = img.normalizedDifference([nir, 'B4']).rename('NDVI').updateMask(bad.Not())
            out = {}
            for r in TOWER_RADII:
                g = pt.buffer(r)
                s = nd.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), g, 30)
                tot = nd.unmask(0).reduceRegion(ee.Reducer.count(), g, 30)
                out[f'ndvi_{r}'] = s.get('NDVI_mean')
                out[f'n_{r}'] = s.get('NDVI_count')
                out[f'ntot_{r}'] = tot.get('NDVI')
            return ee.Feature(None, out).set('date', img.date().format('YYYY-MM-dd'), 'sensor', sensor)
        return f

    rows = []
    for coll, sensor, nir in [('NASA/HLS/HLSL30/v002', 'HLSL30', 'B5'), ('NASA/HLS/HLSS30/v002', 'HLSS30', 'B8A')]:
        for yr in range(int(y0), int(y1) + 1):
            for m0 in (1, 4, 7, 10):
                end = f'{yr}-{m0 + 3:02d}-01' if m0 < 10 else f'{yr + 1}-01-01'
                ic = ee.ImageCollection(coll).filterBounds(pt).filterDate(f'{yr}-{m0:02d}-01', end)
                rows += [ft['properties'] for ft in
                         ee.FeatureCollection(ic.map(per_scene(sensor, nir))).getInfo()['features']]
            print(sensor, yr, len(rows), flush=True)
    d = pd.DataFrame(rows)
    cols = ['date', 'sensor'] + [f'{k}_{r}' for r in TOWER_RADII for k in ('ndvi', 'n', 'ntot')]
    d[cols].sort_values(['date', 'sensor']).round(5).to_csv(out_csv, index=False)


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    {'geojson': cmd_geojson, 'plot_elev_mat': cmd_plot_elev_mat, 'plot_rap16': cmd_plot_rap16,
     'pasture_composites': cmd_pasture_composites, 'pasture_scenes': cmd_pasture_scenes,
     'tower_scenes': cmd_tower_scenes}[cmd](*args)
