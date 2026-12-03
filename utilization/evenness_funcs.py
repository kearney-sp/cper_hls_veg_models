"""
CARM vs TRM spatial evenness (Camargo's index) of standing biomass, RAP
production and utilization at four grazing-season dates. Used by
06_carm_trm_evenness.ipynb.

    herd_in    herds enter CPER (earliest CARM/TRM DateIn of the year, ~May 15)
    carm_in    CARM herd enters the block's CARM pasture
    carm_out   CARM herd leaves the block's CARM pasture
    herd_off   herds come off CPER (latest CARM/TRM DateOut of the year, ~Oct)

TRM pastures are season-long, so each TRM pasture takes the carm_in /
carm_out dates of the CARM pasture in its block.
"""
import os
import warnings

import numpy as np
import pandas as pd

import util_funcs as uf

DATE_TYPES = ['herd_in', 'carm_in', 'carm_out', 'herd_off']
DATE_LABELS = {'herd_in': 'Herds enter CPER', 'carm_in': 'CARM enters',
               'carm_out': 'CARM leaves', 'herd_off': 'Herds off CPER'}


# ---------------------------------------------------------------------------
# evenness
# ---------------------------------------------------------------------------
def camargo_evenness(x, clip_negative=True):
    """
    Camargo (1993) evenness of the finite values in x:

        E' = 1 - sum_{i<j} |p_i - p_j| / S,   p_i = x_i / sum(x)

    over the S finite values (pixels). E' = 1 when every pixel has the same
    value and falls toward 1/S when one pixel holds everything. It equals
    1 - Gini coefficient. The pairwise sum is computed in O(S log S) from the
    sorted values: sum_{i<j} |x_i - x_j| = sum_k (2k - S - 1) x_(k).

    Proportions need x >= 0. With clip_negative (default), negative values
    (e.g. pixels where utilization < 0) count as 0; otherwise they raise.
    Returns NaN for fewer than 2 values or a zero total.
    """
    x = np.asarray(x, dtype='float64').ravel()
    x = x[np.isfinite(x)]
    if (x < 0).any():
        if not clip_negative:
            raise ValueError('camargo_evenness needs non-negative values')
        x = np.clip(x, 0, None)
    s = x.size
    tot = x.sum()
    if s < 2 or tot <= 0:
        return np.nan
    xs = np.sort(x)
    k = np.arange(1, s + 1, dtype='float64')
    pair_sum = np.sum((2.0 * k - s - 1.0) * xs) / tot
    return float(1.0 - pair_sum / s)


# ---------------------------------------------------------------------------
# blocks and dates
# ---------------------------------------------------------------------------
def load_carm_trm_blocks(repo_root):
    """
    CARM/TRM pasture pairs (blocks) from the CARM plot attributes, where the
    treatments are coded AGM (CARM) and TGM (TRM). Returns Block, CARM, TRM
    with pasture names as in the pasture shapefiles.
    """
    a = pd.read_csv(os.path.join(repo_root, 'data/ground/boundaries/CARM_PlotAttributes_spk.csv'))
    a = a[a['Treatment'].isin(['AGM', 'TGM']) & a['Block'].notnull()]
    a = a.assign(Block=a['Block'].astype(int),
                 Treatment=a['Treatment'].map({'AGM': 'CARM', 'TGM': 'TRM'}),
                 Pasture=a['PastureCode'].astype(str).replace(uf.CARM_CODE_TO_PASTURE).str.upper())
    a = a[['Block', 'Treatment', 'Pasture']].drop_duplicates()
    n = a.groupby(['Block', 'Treatment']).size()
    if (n != 1).any():
        raise ValueError(f'expected one pasture per block and treatment:\n{n[n != 1]}')
    w = a.pivot(index='Block', columns='Treatment', values='Pasture').reset_index()
    w.columns.name = None
    return w[['Block', 'CARM', 'TRM']]


def carm_trm_event_dates(grazing, blocks, years, default_in=(5, 15), default_off=(10, 15)):
    """
    The four comparison dates for each Year and Block.

    Parameters
    ----------
    grazing : output of util_funcs.load_grazing_records
    blocks : output of load_carm_trm_blocks
    years : iterable of years
    default_in, default_off : (month, day) used for herd_in / herd_off only
        when a year has no dated CARM/TRM records (herd_dates_from_records
        is then False)

    Notes
    -----
    * herd_in / herd_off are CPER-wide: the earliest DateIn and latest
      DateOut over all CARM and TRM records that year. (TRM dates are
      missing in 2020-2021, so the CARM records set them there.)
    * carm_in / carm_out are the first DateIn and last DateOut of the
      block's CARM pasture. A pasture grazed in more than one bout (split
      herds in 2020 and 2022) spans first entry to last exit, with
      carm_n_bouts > 1 and carm_days_grazed the days actually grazed.
    * carm_in / carm_out are NaT when the CARM pasture was rested.
    """
    g = grazing[(grazing['source'] == 'CARM') & grazing['Treatment'].isin(['CARM', 'TRM'])]
    rows = []
    for yr in years:
        gy = g[g['Year'] == yr]
        din, dout = gy['DateIn'].min(), gy['DateOut'].max()
        from_records = pd.notnull(din) and pd.notnull(dout)
        if pd.isnull(din):
            din = pd.Timestamp(yr, *default_in)
        if pd.isnull(dout):
            dout = pd.Timestamp(yr, *default_off)
        for _, b in blocks.iterrows():
            c = gy[(gy['Pasture'] == b['CARM']) & gy['DateIn'].notnull() & gy['DateOut'].notnull()]
            rows.append({
                'Year': yr, 'Block': b['Block'], 'CARM': b['CARM'], 'TRM': b['TRM'],
                'herd_in': din,
                'carm_in': c['DateIn'].min() if len(c) else pd.NaT,
                'carm_out': c['DateOut'].max() if len(c) else pd.NaT,
                'herd_off': dout,
                'carm_rested': len(c) == 0,
                'carm_n_bouts': len(c),
                'carm_days_grazed': int((c['DateOut'] - c['DateIn']).dt.days.sum()),
                'herd_dates_from_records': from_records,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def _fit_lmm(d):
    """
    evenness ~ Treatment * Year, random intercepts for Block, Block x Year
    (the within-year pairing) and Pasture (the same pasture across years).
    Tries several optimizers; returns (result, method, note) or
    (None, None, error).
    """
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    # 'trt', not 'Treatment': that name would shadow patsy's Treatment() contrast
    formula = "y ~ C(trt, levels=['TRM', 'CARM']) * C(Year)"
    vc = {'block_year': '0 + C(Year)', 'pasture': '0 + C(trt)'}
    err = ''
    for method in ['lbfgs', 'powell', 'nm']:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                m = smf.mixedlm(formula, d, groups='Block', re_formula='1', vc_formula=vc)
                r = m.fit(reml=True, method=method)
            except (np.linalg.LinAlgError, ValueError) as e:
                err = f'{method}: {e}'
                continue
        conv = [str(x.message) for x in w if issubclass(x.category, ConvergenceWarning)]
        if r.converged and np.all(np.isfinite(r.bse_fe)):
            return r, method, '; '.join(sorted(set(conv)))[:200]
        err = f'{method}: not converged'
    return None, None, err


def _year_contrasts(res, years):
    """
    CARM - TRM contrast vectors (on the fixed effects) for each year, and
    their average across years.
    """
    from patsy import build_design_matrices

    di = res.model.data.design_info
    L = {}
    for yr in years:
        nd = pd.DataFrame({'trt': ['CARM', 'TRM'], 'Year': [yr, yr], 'y': [0.0, 0.0]})
        X = np.asarray(build_design_matrices([di], nd)[0])
        L[yr] = X[0] - X[1]
    L['all'] = np.mean([L[yr] for yr in years], axis=0)
    return L


def compare_treatments(df, value='evenness'):
    """
    Paired CARM vs TRM comparison, year by year, for one product and date
    type. df has Year, Block, Treatment ('CARM'|'TRM'), value. Only blocks
    with both treatments measured in a year (complete pairs) are used.

    For each year (and 'all' years pooled):
      * linear mixed model (_fit_lmm): the CARM - TRM contrast for that year
        with a Wald z test (lmm_*). The model pools residual variance across
        years and accounts for the block pairing and repeated pastures.
      * paired t-test and Wilcoxon signed-rank test on the block differences
        of that year alone (t_*, wilcoxon_p). With one value per treatment
        per block, the paired t-test is the exact small-sample equivalent of
        a per-year mixed model with a random block intercept.
    p-values are also adjusted across years (Benjamini-Hochberg, *_p_bh).
    """
    from scipy import stats
    from statsmodels.stats.multitest import multipletests

    d = df[['Year', 'Block', 'Treatment', value]].dropna()
    w = d.pivot_table(index=['Year', 'Block'], columns='Treatment', values=value)
    if not {'CARM', 'TRM'} <= set(w.columns):
        return pd.DataFrame()
    w = w.dropna(subset=['CARM', 'TRM'])
    rows = []
    for yr, g in w.groupby(level='Year'):
        diff = g['CARM'] - g['TRM']
        r = {'Year': yr, 'n_pairs': len(diff), 'mean_CARM': g['CARM'].mean(),
             'mean_TRM': g['TRM'].mean(), 'mean_diff': diff.mean(),
             'sd_diff': diff.std(ddof=1) if len(diff) > 1 else np.nan,
             't_stat': np.nan, 't_p': np.nan, 'wilcoxon_p': np.nan}
        if len(diff) >= 2 and diff.std(ddof=1) > 0:
            r['t_stat'], r['t_p'] = stats.ttest_rel(g['CARM'], g['TRM'])
            if (diff != 0).any():
                r['wilcoxon_p'] = stats.wilcoxon(g['CARM'], g['TRM']).pvalue
        rows.append(r)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    diff_all = w['CARM'] - w['TRM']
    out = pd.concat([out, pd.DataFrame([{
        'Year': 'all', 'n_pairs': len(diff_all), 'mean_CARM': w['CARM'].mean(),
        'mean_TRM': w['TRM'].mean(), 'mean_diff': diff_all.mean(),
        'sd_diff': diff_all.std(ddof=1)}])], ignore_index=True)

    # mixed model on the complete pairs, all years together
    dd = d.merge(w.reset_index()[['Year', 'Block']], on=['Year', 'Block'])
    dd = dd.rename(columns={value: 'y', 'Treatment': 'trt'}).assign(Year=lambda x: x['Year'].astype(str))
    years = sorted(dd['Year'].unique())
    res, method, note = (None, None, 'fewer than 2 years') if len(years) < 2 else _fit_lmm(dd)
    out['lmm_method'], out['lmm_note'] = method, note
    for c in ['lmm_est', 'lmm_se', 'lmm_z', 'lmm_p']:
        out[c] = np.nan
    if res is not None:
        k = len(res.fe_params)
        cov = np.asarray(res.cov_params())[:k, :k]
        for key, L in _year_contrasts(res, years).items():
            est = float(L @ res.fe_params.values)
            se = float(np.sqrt(L @ cov @ L))
            z = est / se
            i = out.index[out['Year'].astype(str) == str(key)]
            out.loc[i, ['lmm_est', 'lmm_se', 'lmm_z', 'lmm_p']] = \
                [est, se, z, 2 * stats.norm.sf(abs(z))]

    yr_rows = out['Year'] != 'all'
    for c in ['lmm_p', 't_p']:
        out[c + '_bh'] = np.nan
        ok = yr_rows & out[c].notnull()
        if ok.any():
            out.loc[ok, c + '_bh'] = multipletests(out.loc[ok, c], method='fdr_bh')[1]
    return out


# ---------------------------------------------------------------------------
# maps
# ---------------------------------------------------------------------------
PRODUCT_LABELS = {'biomass': 'Standing biomass (kg/ha)',
                  'production': 'RAP production since SOS (kg/ha)',
                  'utilization': 'Utilization (%)'}
MAP_CMAPS = {'biomass': 'Greens', 'production': 'Blues', 'utilization': 'Oranges'}


def crop_pasture(arrs, pix, x, y, geom):
    """
    Crop (date, y, x) arrays to one pasture's bounding box for mapping.
    arrs: {key: 2D (y, x) array}; pix: boolean (y, x) mask of the pasture's
    pixels; returns {'x', 'y', 'geom', key: cropped array (NaN off-pasture)}.
    """
    iy, ix = np.where(pix)
    sy, sx = slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1)
    out = {'x': np.asarray(x)[sx], 'y': np.asarray(y)[sy], 'geom': geom}
    for k, a in arrs.items():
        out[k] = np.where(pix, a, np.nan)[sy, sx]
    return out


def _extent(c, dx=0.0, dy=0.0):
    x, y = c['x'], c['y']
    r = abs(x[1] - x[0]) if len(x) > 1 else 30.0
    return [x.min() - r / 2 + dx, x.max() + r / 2 + dx, y.min() - r / 2 + dy, y.max() + r / 2 + dy]


def _trm_offset(c_carm, c_trm, gap=150.0):
    """
    (dx, dy) to draw the TRM pasture with: 0 when the two pastures share a
    fence; otherwise move TRM just right of CARM, centred vertically.
    """
    gc, gt = c_carm['geom'], c_trm['geom']
    if gc is None or gt is None or gc.distance(gt) < 100:
        return 0.0, 0.0
    ec, et = _extent(c_carm), _extent(c_trm)
    return ec[1] + gap - et[0], (ec[2] + ec[3]) / 2 - (et[2] + et[3]) / 2


def _outline(ax, geom, dx, dy):
    from shapely.affinity import translate
    geom = translate(geom, dx, dy)
    for p in getattr(geom, 'geoms', [geom]):
        for ring in [p.exterior] + list(p.interiors):
            ax.plot(*ring.xy, color='0.15', lw=0.6)


def plot_pair_maps(event, crops, evenness, products=PRODUCT_LABELS, cmaps=MAP_CMAPS, pct_max=98):
    """
    One 3 x 4 figure for a block and year: rows are products, columns the
    four dates, each panel showing the CARM and TRM pasture together.

    event : one row of carm_trm_event_dates
    crops : {'CARM': crop, 'TRM': crop} from crop_pasture, keyed inside by
            (product, date_type)
    evenness : {(treatment, product, date_type): Camargo evenness}

    Colour scales are shared along each row (0 to the pct_max percentile
    over both pastures and all four dates). Negative utilization is drawn
    grey: it counts as 0 in the evenness index.
    """
    import matplotlib.pyplot as plt

    dx, dy = _trm_offset(crops['CARM'], crops['TRM'])
    fig, axs = plt.subplots(len(products), len(DATE_TYPES), figsize=(17, 4.2 * len(products)),
                            layout='constrained')
    for i, (prod, plabel) in enumerate(products.items()):
        vals = [crops[t][(prod, dt)] for t in ('CARM', 'TRM') for dt in DATE_TYPES
                if (prod, dt) in crops[t]]
        vals = np.concatenate([v[np.isfinite(v)].ravel() for v in vals]) if vals else np.array([])
        vmax = np.percentile(vals[vals > 0], pct_max) if (vals > 0).any() else 1.0
        cmap = plt.get_cmap(cmaps[prod]).copy()
        cmap.set_under('0.65')
        im = None
        for j, dt in enumerate(DATE_TYPES):
            ax = axs[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                d = event[dt]
                ax.set_title(f'{DATE_LABELS[dt]}\n' + (f'{d:%d %b %Y}' if pd.notnull(d) else '-'),
                             fontsize=11)
            if j == 0:
                ax.set_ylabel(plabel, fontsize=11)
            if pd.isnull(event[dt]):
                ax.text(0.5, 0.5, 'CARM pasture rested\nthis year', ha='center', va='center',
                        transform=ax.transAxes, color='0.35', fontsize=11)
                continue
            exts = []
            for trt, (ox, oy) in (('CARM', (0.0, 0.0)), ('TRM', (dx, dy))):
                c = crops[trt]
                ext = _extent(c, ox, oy)
                exts.append(ext)
                origin = 'upper' if c['y'][0] > c['y'][-1] else 'lower'
                im = ax.imshow(c[(prod, dt)], extent=ext, origin=origin, cmap=cmap,
                               vmin=0, vmax=vmax,
                               interpolation='nearest')
                if c['geom'] is not None:
                    _outline(ax, c['geom'], ox, oy)
                ax.text((ext[0] + ext[1]) / 2, ext[3] + 40, f'{event[trt]} ({trt})', ha='center',
                        va='bottom', fontsize=8.5, color='0.15')
            ex = np.array(exts)
            ax.set_xlim(ex[:, 0].min() - 60, ex[:, 1].max() + 60)
            ax.set_ylim(ex[:, 2].min() - 60, ex[:, 3].max() + 260)
            ax.set_aspect('equal')
            e_c = evenness.get(('CARM', prod, dt), np.nan)
            e_t = evenness.get(('TRM', prod, dt), np.nan)
            ax.text(0.5, -0.01, f"Camargo E′   CARM {e_c:.3f}   TRM {e_t:.3f}", ha='center', va='top',
                    transform=ax.transAxes, fontsize=9.5, color='0.15')
        if im is not None:
            cb = fig.colorbar(im, ax=axs[i, :], shrink=0.85, pad=0.01,
                              extend='min' if prod == 'utilization' else 'neither')
            cb.ax.tick_params(labelsize=9)
    title = f"Block {event['Block']}: {event['CARM']} (CARM) vs {event['TRM']} (TRM), {event['Year']}"
    sub = ('CARM pasture rested' if event['carm_rested'] else
           f"CARM grazed {event['carm_in']:%d %b} – {event['carm_out']:%d %b}"
           + (f" ({event['carm_n_bouts']} bouts, {event['carm_days_grazed']} days)"
              if event['carm_n_bouts'] > 1 else ''))
    if dx or dy:
        sub += '  ·  pastures not adjacent: drawn side by side, not in true position'
    sub += '  ·  grey = utilization < 0'
    fig.suptitle(f'{title}\n{sub}', fontsize=13)
    return fig
