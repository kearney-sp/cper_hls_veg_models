"""
Utilization at herd-out in the three LTGI pastures
(23W light, 15E moderate, 23E heavy), 2015-2024.

Run on Atlas from utilization/ after notebooks 03 and 04 (hls_nrt_env):

    python ltgi_herdout_pixels.py                         # lue16cal and rap16
    python ltgi_herdout_pixels.py --source lue16cal --kind violin
    python ltgi_herdout_pixels.py --pasture-only          # no zarrs needed

Pixel outputs, for each source (skipped with --pasture-only):
    outputs/cper_ltgi_herdout_pixels_2015_2024{suffix}.csv.gz   one row per pixel
    outputs/figs/ltgi_herdout{suffix}/ltgi_herdout_util_total_{kind}.png
where {suffix} is uf.output_suffix(source) ('' for RAP).

Pasture-scale outputs, all sources together (only the notebook 04 CSVs are read):
    outputs/cper_ltgi_herdout_pasture_2015_2024.csv
    outputs/figs/ltgi_herdout_pasture_scale/ltgi_herdout_pasture_scale.png

Herd-out dates come from the LTGI 28-day stocking table for all three
pastures. (load_grazing_records() keeps the CARM/TRM record for 15E, whose
dates are a day or two off the LTGI ones in some years.) All three pastures
are evaluated on one date per year, DateEval: the latest herd-out that year.
That is the herd-out date in every year except 2022, when 23E came off on
June 16 and the others on July 31; all three are evaluated on July 31 and
the figures mark the year with an asterisk and a footnote.

The pixel figure shows, per year, the distribution of pixel util_total
(removal / avail) across each pasture on DateEval. The box spans the
interquartile range and the whiskers span the 5th-95th percentiles. Two
markers are added: the pasture-scale value (ratio of means, as in notebooks
04-05) and the pooled exclosure util_total on the same day (background loss,
as in notebook 05). The pasture-scale figure shows the ratio-of-means value
with +/-1 SD across pixels for each year, and a box of the annual values.
"""
import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

import util_funcs as uf

LTGI = {'23W': 'Light (23W)', '15E': 'Moderate (15E)', '23E': 'Heavy (23E)'}
# ordinal one-hue ramp, light -> dark (dataviz reference blue, steps 250/500/700)
LTGI_COLORS = {'23W': '#84b9f3', '15E': '#2370cd', '23E': '#0e3d7e'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
PIX_VARS = ['util_total', 'removal', 'avail', 'Biomass', 'base_bm', 'cum_prod']


def ltgi_herdout_dates(repo_root, y0=2015, y1=2024):
    s = pd.read_csv(os.path.join(
        repo_root, 'data/ground/cattle_weights/cper_28day_stocking_rate_2000-present_2024-10-28.csv'))
    s = s[s['Treatment'].str.startswith('LTGI') & s['Year'].between(y0, y1)]
    return pd.DataFrame({'Year': s['Year'].astype(int), 'Pasture': s['Pasture'].str.upper(),
                         'DateIn': pd.to_datetime(s['Actual.on.date']).dt.normalize(),
                         'DateOut': pd.to_datetime(s['Actual.off.date']).dt.normalize()}
                        ).reset_index(drop=True)


def ltgi_eval_dates(repo_root, y0=2015, y1=2024):
    """Herd-out dates plus DateEval, the one date per year on which all three
    pastures are compared: the latest herd-out that year."""
    d = ltgi_herdout_dates(repo_root, y0, y1)
    d['DateEval'] = d.groupby('Year')['DateOut'].transform('max')
    return d


def pasture_csv(source, out_dir='./outputs'):
    return os.path.join(out_dir, f'cper_pasture_utilization_2015_2025{uf.output_suffix(source)}.csv')


def herdout_summary(source, dates, out_dir='./outputs'):
    """Pasture-scale util_total (ratio of means) and the pooled exclosure
    util_total on each DateEval, from the notebook 04 CSV."""
    df = pd.read_csv(pasture_csv(source, out_dir), parse_dates=['date'])
    ex = df[(df['unit_type'] == 'exclosure')].dropna(subset=['avail'])
    w = ex['n_pix']
    ref = pd.DataFrame({v: (ex[v] * w).groupby(ex['date']).sum() / w.groupby(ex['date']).sum()
                        for v in ['cum_prod', 'avail', 'removal']})
    ref = uf.util_from_means(ref)['util_total_pct'].rename('util_ref_pct')
    p = df[df['unit_type'] == 'pasture'].set_index(['Pasture', 'date'])
    out = dates.copy()
    keys = list(zip(out['Pasture'], out['DateEval']))
    out['util_pasture_pct'] = p['util_total_pct'].reindex(keys).values
    out['util_pix_sd'] = p['util_total_pix_sd'].reindex(keys).values
    out['util_ref_pct'] = ref.reindex(out['DateEval']).values
    out['util_grazing_pct'] = out['util_pasture_pct'] - out['util_ref_pct']
    return out


def extract_pixels(source, dates, repo_root='..', root=uf.UTIL_ROOT):
    """All rangeland pixels of each LTGI pasture on its DateEval."""
    rows = []
    for yr, g in dates.groupby('Year'):
        f = uf.util_zarr_path(yr, root=root, source=source)
        if not os.path.exists(f):
            print(f'{yr}: {f} missing; skipping')
            continue
        u = xr.open_zarr(f, decode_coords='all')
        units = uf.load_units(yr, repo_root, u.rio.crs)
        labels = uf.units_mask(units, u['base_bm']).transpose('y', 'x').values
        rangeland = u['rangeland'].transpose('y', 'x').values == 1
        for _, r in g.iterrows():
            idx = (labels == r['Pasture']) & rangeland
            if not idx.any():
                print(f'{yr} {r["Pasture"]}: no rangeland pixels')
                continue
            sl = u[PIX_VARS].sel(date=r['DateEval'])
            d = {v: sl[v].transpose('y', 'x').values[idx] for v in PIX_VARS}
            d.update({'Year': yr, 'Pasture': r['Pasture'], 'DateOut': r['DateOut'],
                      'DateEval': r['DateEval'], 'source': source})
            rows.append(pd.DataFrame(d))
        print(f'{yr}: done')
    px = pd.concat(rows, ignore_index=True)
    return px[['source', 'Year', 'Pasture', 'DateOut', 'DateEval'] + PIX_VARS]


def _style(ax):
    ax.set_facecolor('white')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(TEXT2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, width=0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def year_labels(summ):
    """'2015\\n10-03' (year and DateEval). Years where a pasture left before
    DateEval get '*' and a footnote."""
    labs, notes = [], []
    for yr, g in summ.groupby('Year'):
        ev = g['DateEval'].iloc[0]
        early = g[g['DateOut'] != ev]
        if early.empty:
            labs.append(f'{yr}\n{ev:%m-%d}')
        else:
            labs.append(f'{yr}\n{ev:%m-%d}*')
            outs = ', '.join(f'{r.Pasture} out {r.DateOut:%m-%d}' for r in early.itertuples())
            notes.append(f'*{yr}: {outs}; all pastures evaluated {ev:%m-%d}.')
    return labs, notes


def _pyplot():
    import matplotlib
    if __name__ == '__main__':
        matplotlib.use('Agg')   # headless on Atlas compute nodes
    import matplotlib.pyplot as plt
    return plt


def plot_herdout(px, summ, title, out_png, kind='box', var='util_total'):
    plt = _pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    years = sorted(summ['Year'].unique())
    order = list(LTGI)
    n, width = len(order), 0.8
    offs = (np.arange(n) - (n - 1) / 2) * width / n
    fig, ax = plt.subplots(figsize=(13, 5.2))
    _style(ax)
    for i, yr in enumerate(years):
        for j, p in enumerate(order):
            v = px.loc[(px['Year'] == yr) & (px['Pasture'] == p), var].dropna().values
            if v.size == 0:
                continue
            x = i + offs[j]
            w = width / n * 0.82
            if kind == 'violin':
                lo, hi = np.percentile(v, [1, 99])
                vp = ax.violinplot(v[(v >= lo) & (v <= hi)], positions=[x], widths=w,
                                   showextrema=False)
                for b in vp['bodies']:
                    b.set_facecolor(LTGI_COLORS[p]); b.set_edgecolor('white')
                    b.set_linewidth(1); b.set_alpha(1)
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.vlines(x, q1, q3, color='white', linewidth=2.5, zorder=3)
                ax.scatter([x], [med], s=10, color=TEXT, zorder=4)
            else:
                ax.boxplot(v, positions=[x], widths=w, whis=(5, 95), showfliers=False,
                           patch_artist=True,
                           boxprops=dict(facecolor=LTGI_COLORS[p], edgecolor='white', linewidth=1),
                           medianprops=dict(color='white' if p != '23W' else TEXT, linewidth=1.5),
                           whiskerprops=dict(color=TEXT2, linewidth=1),
                           capprops=dict(color=TEXT2, linewidth=1))
            s = summ[(summ['Year'] == yr) & (summ['Pasture'] == p)]
            if len(s) and var == 'util_total':
                # exclosure background on the evaluation day, across this pasture's box
                ax.hlines(s['util_ref_pct'], x - w / 2 - 0.02, x + w / 2 + 0.02, color=TEXT,
                          linestyle=(0, (2, 1.5)), linewidth=1.3, zorder=4)
                ax.scatter([x], s['util_pasture_pct'], marker='D', s=26, color='white',
                           edgecolor=TEXT, linewidth=1, zorder=5)
    labs, notes = year_labels(summ)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.6, len(years) - 0.4)
    ax.set_ylabel('util_total at herd-out (%)', color=TEXT)
    ax.set_xlabel('year and herd-out date', color=TEXT)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    lo = np.nanpercentile(px[var], 1)
    ax.set_ylim(min(-10, np.floor(lo / 10) * 10), 100)
    ax.set_title(title, color=TEXT, loc='left', fontsize=12)
    spread = ('box = IQR, whiskers = 5th-95th pct' if kind == 'box'
              else 'violin = 1st-99th pct; bar = IQR, dot = median')
    handles = [Patch(facecolor=LTGI_COLORS[p], edgecolor='white', label=LTGI[p]) for p in order]
    if var == 'util_total':
        handles += [Line2D([], [], marker='D', linestyle='', markerfacecolor='white',
                           markeredgecolor=TEXT, label='pasture scale (ratio of means)'),
                    Line2D([], [], color=TEXT, linestyle=(0, (2, 1.5)),
                           label='exclosure background, same day')]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.005, 1), frameon=False,
              labelcolor=TEXT, fontsize=9)
    fig.text(0.01, 0.01, f'Pixels across each pasture on the herd-out date; {spread}. '
             + '  '.join(notes), color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor='white')
    plt.close(fig)
    return out_png


SOURCE_NAMES = {'rap16': 'RAP 16-day production', 'lue16cal': 'CPER-calibrated production (lue16cal)',
                'lue16': 'RAP-faithful production (lue16)'}


def plot_pasture_scale(summs, out_png):
    """Pasture-scale util_total on each year's DateEval, one row per source:
    ratio of means +/-1 SD across pixels with the exclosure background
    (left), and a box of the annual values per pasture (right).
    `summs` is {source: herdout_summary(...)}."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    order = list(LTGI)
    n = len(summs)
    fig, axs = plt.subplots(n, 2, figsize=(15, 4.75 * n), sharey=True, squeeze=False,
                            gridspec_kw={'width_ratios': [5, 1.15], 'wspace': 0.04, 'hspace': 0.42})
    notes = []
    for r, (src, summ) in enumerate(summs.items()):
        ax = axs[r, 0]
        _style(ax)
        years = sorted(summ['Year'].unique())
        offs = (np.arange(3) - 1) * 0.8 / 3
        for i, yr in enumerate(years):
            for j, p in enumerate(order):
                s = summ[(summ['Year'] == yr) & (summ['Pasture'] == p)]
                if s.empty:
                    continue
                s = s.iloc[0]
                x = i + offs[j]
                ax.hlines(s['util_ref_pct'], x - 0.11, x + 0.11, color=TEXT, linestyle=(0, (2, 1.5)),
                          linewidth=1.3, zorder=2)
                ax.errorbar(x, s['util_pasture_pct'], yerr=s['util_pix_sd'], fmt='o', ms=8,
                            color=LTGI_COLORS[p], mec='white', mew=1.5, ecolor=LTGI_COLORS[p],
                            elinewidth=2, capsize=0, zorder=3)
        labs, notes = year_labels(summ)
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels(labs)
        ax.set_xlim(-0.6, len(years) - 0.4)
        ax.axhline(0, color=TEXT2, linewidth=0.8)
        ax.set_ylabel('util_total at herd-out (%)', color=TEXT)
        ax.set_title(f'{SOURCE_NAMES[src]}: each year', loc='left', color=TEXT, fontsize=11.5)

        bx = axs[r, 1]
        _style(bx)
        for j, p in enumerate(order):
            v = summ.loc[summ['Pasture'] == p, 'util_pasture_pct'].dropna().values
            bx.boxplot(v, positions=[j], widths=0.6, whis=(0, 100), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=LTGI_COLORS[p], edgecolor='white'),
                       medianprops=dict(color='white' if p != '23W' else TEXT, linewidth=1.5),
                       whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2))
            bx.scatter(np.full(v.size, j) + np.linspace(-0.12, 0.12, v.size), v, s=12, color=TEXT,
                       zorder=4, linewidths=0)
        bx.set_xticks(range(3))
        bx.set_xticklabels(['Light', 'Mod.', 'Heavy'])
        bx.set_xlim(-0.6, 2.6)
        bx.axhline(0, color=TEXT2, linewidth=0.8)
        bx.set_title(f'{len(years)} years', loc='left', color=TEXT, fontsize=11.5)
    # y floor from the points, not the SD bars, so one very wide bar can't squash the rest
    lo = min(np.nanmin(s['util_pasture_pct']) for s in summs.values())
    axs[0, 0].set_ylim(min(-10, np.floor(lo / 10) * 10), 100)
    handles = [Patch(facecolor=LTGI_COLORS[p], label=LTGI[p]) for p in order] + [
        Line2D([], [], color=TEXT2, linewidth=2, label='\u00b11 SD across pixels'),
        Line2D([], [], color=TEXT, linestyle=(0, (2, 1.5)), label='exclosure background, same day')]
    axs[0, 0].legend(handles=handles, loc='lower left', ncol=5, frameon=False, fontsize=9.5,
                     bbox_to_anchor=(-0.01, 1.07), labelcolor=TEXT, handlelength=1.8, columnspacing=1.6)
    axs[0, 0].text(0, 1.2, 'LTGI pastures: pasture-scale utilization at herd-out',
                   transform=axs[0, 0].transAxes, color=TEXT, fontsize=13)
    fig.text(0.06, -0.01, 'Points: pasture util_total (ratio of means). Bars: SD of pixel util_total '
             'that day. Right: box of the annual points, whiskers = min\u2013max. ' + '  '.join(notes),
             color=TEXT2, fontsize=8.5)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', nargs='+', default=['lue16cal', 'rap16'], choices=uf.PROD_SOURCES)
    ap.add_argument('--kind', default='box', choices=['box', 'violin'])
    ap.add_argument('--repo-root', default='..')
    ap.add_argument('--util-root', default=uf.UTIL_ROOT)
    ap.add_argument('--out-dir', default='./outputs')
    ap.add_argument('--pasture-only', action='store_true',
                    help='only the pasture-scale CSV and figure (no daily zarrs needed)')
    a = ap.parse_args()

    dates = ltgi_eval_dates(a.repo_root)
    summs = {src: herdout_summary(src, dates, a.out_dir) for src in a.source}
    f = os.path.join(a.out_dir, 'cper_ltgi_herdout_pasture_2015_2024.csv')
    pd.concat([s.assign(source=k) for k, s in summs.items()]).round(3).to_csv(f, index=False)
    print('wrote', f)
    print('wrote', plot_pasture_scale(summs, os.path.join(
        a.out_dir, 'figs', 'ltgi_herdout_pasture_scale', 'ltgi_herdout_pasture_scale.png')))
    if a.pasture_only:
        return

    for src in a.source:
        sfx = uf.output_suffix(src)
        summ = summs[src]
        px = extract_pixels(src, dates, a.repo_root, a.util_root)
        px = px.merge(summ[['Year', 'Pasture', 'util_ref_pct']], on=['Year', 'Pasture'], how='left')
        px['util_grazing'] = px['util_total'] - px['util_ref_pct']
        f = os.path.join(a.out_dir, f'cper_ltgi_herdout_pixels_2015_2024{sfx}.csv.gz')
        px.round(3).to_csv(f, index=False)
        print('wrote', f)
        png = plot_herdout(px, summ, f'LTGI pastures: utilization at herd-out, {SOURCE_NAMES[src]}',
                           os.path.join(a.out_dir, 'figs', f'ltgi_herdout{sfx}',
                                        f'ltgi_herdout_util_total_{a.kind}.png'), kind=a.kind)
        print('wrote', png)


if __name__ == '__main__':
    main()
