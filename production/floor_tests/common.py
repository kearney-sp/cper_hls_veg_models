"""Shared loaders for the NDVI-floor transfer tests (production/LUE_CALIBRATION.md, section 4).

Run any test from anywhere with the hls_nrt_env Python, e.g.
    python production/floor_tests/test1_offset_profile.py
Inputs are the plot CSV NDVI, clips and gridMET used by lue_calibrate.py, and
the US-xCP tower files used by flux_tower.py. Tables print to stdout; CSVs go
to floor_tests/results/.
"""
import dataclasses
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
RESULTS = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(ROOT, 'production'))
import lue_npp as ln          # noqa: E402
import lue_calibrate as lc    # noqa: E402
import flux_tower as ft       # noqa: E402

warnings.filterwarnings('ignore')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)

NAMES, FIXED = lc.FIT_SETS['base_novpd']


def plot_years():
    py = lc.build_plot_years(lc.load_clips(ROOT), lc.load_plot_ndvi_csv(ROOT),
                             lc.load_met(ROOT), lc.load_plot_attrs(ROOT))
    return py, py.meta['biomass'].values


def tower_inputs():
    return ft.tower_ndvi_daily(ROOT), ft.load_tower_met(ROOT), ft.load_tower_daily(ROOT)


def predict_rows(py, lue, off_rows, to='clip'):
    """base_novpd production with a per-row NDVI offset (array, len n)."""
    p = dataclasses.replace(ln.BPLUT_TABLE[lc.BASE_BIOME], lue_max=float(lue),
                            vpd_min=lc.NO_VPD['vpd_min'], vpd_max=lc.NO_VPD['vpd_max'])
    b = lc.baseline_from_array(py.ndvi, 'early_cummin') + np.asarray(off_rows, float)[:, None]
    t = ln.mod17_daily(py.ndvi, py.tmin_c, py.tday_c, py.vpd_pa, py.swrad_mj, p,
                       fpar_fn=ln.baseline_fpar(b, 0.0))
    agb = ln.npp_to_agb_kg_ha(ln.npp_from_terms(t['psn_net'], 0.0, clip='daily'), py.mat[:, None])
    doy = py.meta['clip_doy'].values if to == 'clip' else np.full(len(py), 366)
    return lc.cum_to_doy(agb, doy)


def ag_quartile(py):
    clip = pd.read_csv(os.path.join(ROOT, lc.CLIP_CSV))[['Id', 'Year', 'AG', 'Total_Biomass']]
    ag = py.meta[['Id', 'Year']].merge(clip, on=['Id', 'Year'], how='left')
    return pd.qcut((ag['AG'] / ag['Total_Biomass']).rank(method='first'), 4,
                   labels=['Q1', 'Q2', 'Q3', 'Q4']).values
