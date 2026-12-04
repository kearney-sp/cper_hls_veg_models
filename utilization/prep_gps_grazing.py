"""
Average weekly GPS grazing time across collared animals and write one compact
table for notebook 07.

    python prep_gps_grazing.py [SRC_DIR]

SRC_DIR holds {year}_grazing_time_gridded_all.csv (default: the GPS_v_hetgen
data folder on the E: backup drive, mounted in WSL). Run it from utilization/.
Output: ../data/ground/grazing/gps_grazing_time_weekly_2016_2018.csv.gz
(Year, Pasture, week, UTM_X, UTM_Y, grazing_secs, n_animals).
"""
import os
import sys

import pandas as pd

import gps_funcs as gf

SRC = '/mnt/e/ARS_backup_2025/Documents/Projects/GPS_v_hetgen/data'
YEARS = [2016, 2017, 2018]


def main(src=SRC):
    raw = []
    for yr in YEARS:
        d = pd.read_csv(os.path.join(src, f'{yr}_grazing_time_gridded_all.csv'),
                        usecols=['week', 'Pasture', 'Steer_ID', 'UTM_X', 'UTM_Y', 'grazing_secs'])
        raw.append(d.assign(Year=yr))
    raw = pd.concat(raw, ignore_index=True)
    # every animal-week covers the whole pasture grid, so a cell mean is a mean over animals
    cells = raw.groupby(['Year', 'Pasture'])[['UTM_X', 'UTM_Y']].apply(lambda g: len(g.drop_duplicates()))
    per_aw = raw.groupby(['Year', 'Pasture', 'week', 'Steer_ID']).size()
    full = per_aw.groupby(['Year', 'Pasture']).min() == cells
    if not full.all():
        print('warning: some animal-weeks do not cover the full pasture grid:\n', full[~full])
    out = gf.average_animals(raw)
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', gf.GPS_FILE)
    out.round({'grazing_secs': 3}).to_csv(dst, index=False, compression='gzip')
    print(f'{len(raw):,} animal-cell-week rows -> {len(out):,} cell-week rows')
    pw = out.drop_duplicates(['Year', 'Pasture', 'week'])
    print('pasture-weeks by number of animals:\n',
          pw.groupby(['Year', 'n_animals']).size().unstack(fill_value=0).to_string())
    print('wrote', os.path.normpath(dst))


if __name__ == '__main__':
    main(*sys.argv[1:2])
