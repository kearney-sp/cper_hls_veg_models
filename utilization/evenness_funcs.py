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


def gini_mean_difference(x):
    """
    Mean absolute difference between all pairs of finite values,
    sum_{i<j} |x_i - x_j| / (S (S - 1) / 2), in the units of x.

    The same pairwise comparison as Camargo's index, but not divided by the
    total, so it accepts negative values and does not change when a constant
    is added. Larger = less even. For utilization it is in percentage points.
    """
    x = np.asarray(x, dtype='float64').ravel()
    x = np.sort(x[np.isfinite(x)])
    s = x.size
    if s < 2:
        return np.nan
    k = np.arange(1, s + 1, dtype='float64')
    return float(2.0 * np.sum((2.0 * k - s - 1.0) * x) / (s * (s - 1)))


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
      DateOut over all CARM and TRM records that year, using only dates
      from the CARM table (date_source == 'CARM'). TRM dates are missing
      there in 2020-2021, so the CARM records set them; 15E's dates in
      those years come from the LTGI table, which runs about a day off
      the CARM table, and are left out.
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
        own = gy if 'date_source' not in gy else gy[gy['date_source'] == 'CARM']
        din, dout = own['DateIn'].min(), own['DateOut'].max()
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
# spatial autocorrelation
# ---------------------------------------------------------------------------
def _band_offsets(d_lo, d_hi, res):
    """
    Pixel offsets (dy, dx) with d_lo < distance <= d_hi metres, one of each
    +/- pair (half plane), so every pixel pair is counted once.
    """
    r = int(np.floor(d_hi / res))
    out = []
    for dy in range(0, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx <= 0:
                continue
            d = res * np.hypot(dy, dx)
            if d_lo < d <= d_hi:
                out.append((dy, dx))
    return out


def morans_i_bands(img, mask, res=30.0, bands=(60, 120, 240, 480), min_pix=30):
    """
    Moran's I of one pasture's pixels for distance bands, with binary weights
    (1 for pixel pairs whose centres are d_lo < d <= d_hi apart, else 0):

        I = (n / W) * sum_ij w_ij z_i z_j / sum_i z_i^2,   z = x - mean(x)

    over the n finite pixels in mask. Band edges are (0, bands[0]],
    (bands[0], bands[1]], ...; with 30 m pixels the first band (60 m) holds
    the 8 queen neighbours plus pixels 2 apart in a row or column. Near +1 =
    values cluster in patches at that distance, ~0 (expected -1/(n-1)) =
    no spatial pattern, negative = neighbours differ (checkerboard).
    Unlike evenness it is unaffected by the mean and accepts negative values.

    Adjacent 30 m pixels are correlated by construction (HLS resampling and
    the biomass model), so I at 60 m is inflated for every pasture; compare
    treatments at the longer bands too.

    Returns {'moran_<d_hi>': I} (NaN with fewer than min_pix pixels, no
    variance, or no pairs in a band).
    """
    img = np.asarray(img, dtype='float64')
    ok = np.asarray(mask, dtype=bool) & np.isfinite(img)
    keys = [f'moran_{int(b)}' for b in bands]
    if ok.sum() < min_pix:
        return dict.fromkeys(keys, np.nan)
    iy, ix = np.where(ok)
    sy, sx = slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1)
    ok = ok[sy, sx]
    z = np.where(ok, img[sy, sx] - img[sy, sx][ok].mean(), 0.0)
    m2 = np.sum(z[ok] ** 2)
    n = ok.sum()
    ny, nx = z.shape
    out = {}
    edges = [0.0] + [float(b) for b in bands]
    for key, d_lo, d_hi in zip(keys, edges[:-1], edges[1:]):
        s, w = 0.0, 0
        for dy, dx in _band_offsets(d_lo, d_hi, res):
            if dy >= ny or abs(dx) >= nx:
                continue
            a = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))
            b = (slice(dy, ny), slice(max(0, dx), nx - max(0, -dx)))
            both = ok[a] & ok[b]
            s += np.sum(z[a][both] * z[b][both])
            w += int(both.sum())
        out[key] = float(n / w * s / m2) if (w > 0 and m2 > 0) else np.nan
    return out


def neg_safe_cols(df):
    """Measures that accept negative values: Gini mean difference, Moran's I."""
    return [c for c in df.columns
            if (c == 'gmd' or c.startswith('moran_')) and not c.endswith('_qc')]


# ---------------------------------------------------------------------------
# quality control for the comparisons
# ---------------------------------------------------------------------------
def add_qc(df, max_frac_neg=0.10, drop_util_herd_in=True, util_grazed_only_herd_off=True,
           min_frac_valid=0.5):
    """
    Add comparison columns to the evenness table (one row per year, block,
    treatment, product, date):

      evenness_qc  evenness, NaN where it should not be compared
      spread_qc    sd (pixel SD, unclipped), NaN under the same rules except
                   the negative-pixel rule, which does not apply to it, and
                   where fewer than min_frac_valid of the pixels have data
      gmd_qc, moran_<d>_qc
                   the same for the Gini mean difference and Moran's I, when
                   those columns are present (both accept negative values)
      qc_note      why a row was excluded ('' if kept)

    Rules (utilization only; biomass and production are never negative):
      * drop_util_herd_in: utilization at herd entry is ~0 or negative for
        most pixels (RAP/HLS mismatch early in the season), so it says
        nothing about grazing pattern
      * max_frac_neg: evenness counts negative pixels as 0, so above this
        share of negative pixels it mainly measures that share
      * util_grazed_only_herd_off: at herds-off, drop blocks whose CARM
        pasture was rested that year, so that low utilization in an
        ungrazed pasture is not read as uneven grazing

    A pair drops out of a comparison when either of its pastures is excluded.
    """
    df = df.copy()
    util = df['product'] == 'utilization'
    reasons = pd.Series('', index=df.index)
    if util_grazed_only_herd_off:
        m = util & (df['date_type'] == 'herd_off') & df['carm_rested'].astype(bool)
        reasons[m] = 'CARM pasture rested'
    m = util & (df['frac_neg'] > max_frac_neg)
    reasons[m & (reasons == '')] = f'> {max_frac_neg:.0%} pixels negative'
    if drop_util_herd_in:
        reasons[util & (df['date_type'] == 'herd_in')] = 'utilization at herd entry'
    neg_only = reasons.str.contains('pixels negative')
    df['evenness_qc'] = df['evenness'].where(reasons == '')
    neg_safe_ok = ((reasons == '') | neg_only) & (df['frac_valid'] >= min_frac_valid)
    df['spread_qc'] = df['sd'].where(neg_safe_ok)
    for c in neg_safe_cols(df):
        df[c + '_qc'] = df[c].where(neg_safe_ok)
    df['qc_note'] = reasons
    return df


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def window_change(df, cols, start='carm_in', end='carm_out'):
    """
    Change of each measure over the CARM grazing window (value at `end`
    minus value at `start`) for every pasture, year and product. TRM
    pastures use their block's CARM dates, so for a block the comparison

        (CARM_end - CARM_start) - (TRM_end - TRM_start)

    is the effect of the CARM grazing bout with TRM over the same days as the
    control; each pasture's own built-in heterogeneity cancels. Rested CARM
    blocks have no window. Returns rows with date_type 'carm_window'.
    """
    keys = ['Year', 'Block', 'Treatment', 'Pasture', 'product']
    a = df[df['date_type'] == start].set_index(keys)[cols]
    b = df[df['date_type'] == end].set_index(keys)[cols]
    d = (b - a).dropna(how='all').reset_index()
    extra = df[df['date_type'] == end][keys + ['carm_days_grazed']]
    return d.merge(extra, on=keys, how='left').assign(date_type='carm_window')


def _paired(carm, trm):
    """Paired t-test (with 95% CI of the mean difference) and Wilcoxon test."""
    from scipy import stats

    diff = np.asarray(carm) - np.asarray(trm)
    n = len(diff)
    r = {'n_pairs': n, 'mean_CARM': np.mean(carm), 'mean_TRM': np.mean(trm),
         'mean_diff': diff.mean() if n else np.nan,
         'sd_diff': diff.std(ddof=1) if n > 1 else np.nan,
         'ci_lo': np.nan, 'ci_hi': np.nan, 't_stat': np.nan, 't_p': np.nan, 'wilcoxon_p': np.nan}
    if n >= 2 and diff.std(ddof=1) > 0:
        se = diff.std(ddof=1) / np.sqrt(n)
        h = stats.t.ppf(0.975, n - 1) * se
        r.update(ci_lo=diff.mean() - h, ci_hi=diff.mean() + h, t_stat=diff.mean() / se,
                 t_p=2 * stats.t.sf(abs(diff.mean() / se), n - 1))
        if (diff != 0).any():
            r['wilcoxon_p'] = stats.wilcoxon(diff).pvalue
    return r


def compare_treatments(df, value='evenness_qc'):
    """
    Paired CARM vs TRM comparison for one product and date. df has Year,
    Block, Treatment ('CARM'|'TRM') and `value`; only blocks with both
    treatments measured in a year (complete pairs) are used.

    * each year: paired t-test (with 95% CI) and Wilcoxon signed-rank test
      on that year's block differences (CARM - TRM). With one value per
      treatment per block this is the exact equivalent of a per-year mixed
      model with a random block intercept, and it uses only that year's
      variability, which differs a lot between years.
    * 'all': each block's mean difference over the years it was compared,
      tested across blocks (n = blocks). This respects the pairing and the
      repeated measures without assuming equal variance between years.

    t_p_bh / wilcoxon_p_bh are Benjamini-Hochberg adjusted across the years
    of this product and date; use adjust_family for the whole table.
    """
    d = df[['Year', 'Block', 'Treatment', value]].dropna()
    w = d.pivot_table(index=['Year', 'Block'], columns='Treatment', values=value)
    if not {'CARM', 'TRM'} <= set(w.columns):
        return pd.DataFrame()
    w = w.dropna(subset=['CARM', 'TRM'])
    if w.empty:
        return pd.DataFrame()
    rows = [{'Year': yr, **_paired(g['CARM'].values, g['TRM'].values)}
            for yr, g in w.groupby(level='Year')]
    bm = w.groupby(level='Block')[['CARM', 'TRM']].mean()
    r_all = _paired(bm['CARM'].values, bm['TRM'].values)
    r_all.update(Year='all', n_blocks=r_all.pop('n_pairs'), n_pairs=len(w))
    out = pd.DataFrame(rows + [r_all])
    out['n_blocks'] = out['n_blocks'].fillna(out['n_pairs']).astype(int)
    return adjust_family(out, ['t_p', 'wilcoxon_p'])


def adjust_family(stats_df, cols=('t_p', 'wilcoxon_p'), suffix='_bh'):
    """Benjamini-Hochberg adjustment over the per-year rows (Year != 'all')."""
    from statsmodels.stats.multitest import multipletests

    out = stats_df.copy()
    yr_rows = out['Year'].astype(str) != 'all'
    for c in cols:
        out[c + suffix] = np.nan
        ok = yr_rows & out[c].notnull()
        if ok.any():
            out.loc[ok, c + suffix] = multipletests(out.loc[ok, c], method='fdr_bh')[1]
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
    evenness : {(treatment, product, date_type): Camargo evenness}; NaN
               (e.g. excluded by add_qc) is shown as n/a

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
            fmt = lambda v: 'n/a' if pd.isnull(v) else f'{v:.3f}'
            ax.text(0.5, -0.01, f"Camargo E′   CARM {fmt(e_c)}   TRM {fmt(e_t)}", ha='center', va='top',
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
