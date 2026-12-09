"""
Functions for comparing GPS-collar grazing intensity with utilization
(notebook 07, prep_gps_grazing.py).

GPS grazing time comes from collared steers in the 10 TRM pastures, 2016-2018,
gridded to 30 m in UTM 13N (cell centres) by ISO week. When a pasture has more
than one collared animal in a week, grazing time is averaged across animals
(prep_gps_grazing.py).

Comparison windows, per pasture and year:
  * week     each ISO week that has collar data (reference: no correlation is
             expected at this scale)
  * D1-D3    fixed week spans of the three collar deployments (DEPLOY_SPANS).
             Weeks without data are skipped; a pasture/deployment with more than
             `max_missing` weeks missing is dropped.
  * season   herd-in to herd-out, every week with data. Kept only when every
             deployment of that pasture-year is kept.
  * cum_D1-cum_D3
             herd-in to the end of each deployment, every week with data up to
             then (including week 19 and changeover weeks). Kept only when that
             deployment and every earlier one are kept. cum_D3 ends at herd-out,
             so it covers the same weeks and days as season.

Grazing intensity over a window is the mean weekly grazing time per cell over
the weeks with data (s/week); within a pasture-window this ranks cells the same
as cumulative grazing time. For the change windows (CHANGE_WINDOWS) utilization
is the change from the day before the window starts to its last day; for the
cumulative windows (CUM_WINDOWS) it is the level at the window's last day
(util_total, removal since SOS) and removal since the day before herd-in.
Both kinds also get the standing-biomass metrics (BM_METRICS), which use HLS
biomass without RAP production.
"""
import warnings

import numpy as np
import pandas as pd
import rioxarray  # noqa: F401  (registers .rio)
import xarray as xr

GPS_CRS = 'EPSG:32613'   # UTM 13N, WGS84
GPS_RES = 30.0
GPS_FILE = 'data/ground/grazing/gps_grazing_time_weekly_2016_2018.csv.gz'

# Full collar weeks of each deployment (ISO weeks, inclusive). Herd-in falls on
# a Friday in week 19, so week 19 has three days of grazing and few collars.
# The changeover weeks between deployments (26, and 35 in 2016-2017 or 34 in
# 2018) have data in at most one pasture. Those weeks are outside every
# deployment span but are used in the full-season window.
DEPLOY_SPANS = {
    2016: {'D1': (20, 25), 'D2': (27, 34), 'D3': (36, 39)},
    2017: {'D1': (20, 25), 'D2': (27, 34), 'D3': (36, 39)},
    2018: {'D1': (20, 25), 'D2': (27, 33), 'D3': (35, 39)},
}
CHANGE_WINDOWS = ['week', 'D1', 'D2', 'D3', 'season']
CUM_WINDOWS = ['cum_D1', 'cum_D2', 'cum_D3']
WINDOW_ORDER = CHANGE_WINDOWS + CUM_WINDOWS
# Standing biomass at the window end (sign flipped) and biomass lost over the
# window. Both are signed so that a positive correlation means more grazing
# where less biomass is left, as for removal and utilization.
BM_METRICS = ['bm_end_neg', 'bm_loss']


# ---------------------------------------------------------------------------
# GPS data
# ---------------------------------------------------------------------------
def average_animals(raw):
    """
    Average grazing time across animals for each Year, Pasture, week and cell.
    `raw` has columns Year, Pasture, week, Steer_ID, UTM_X, UTM_Y, grazing_secs.
    Returns Year, Pasture, week, UTM_X, UTM_Y, grazing_secs, n_animals.
    """
    keys = ['Year', 'Pasture', 'week', 'UTM_X', 'UTM_Y']
    out = (raw.groupby(keys, sort=True)
              .agg(grazing_secs=('grazing_secs', 'mean'), n_animals=('Steer_ID', 'nunique'))
              .reset_index())
    out['Pasture'] = out['Pasture'].astype(str).str.upper()
    return out


def iso_week_bounds(year, week):
    """Monday and Sunday of an ISO week."""
    mon = pd.Timestamp.fromisocalendar(int(year), int(week), 1)
    return mon, mon + pd.Timedelta(days=6)


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------
def build_windows(gps, records, spans=DEPLOY_SPANS, max_missing=2):
    """
    One row per comparison window: Year, Pasture, window, weeks (tuple of weeks
    with data), n_weeks, span (first-last week), n_missing, keep, drop_reason,
    start (day before the window, removal baseline), end (last day).

    `records` is uf.load_grazing_records(...): its DateIn/DateOut clip the
    windows to the days the herd was in the pasture.
    """
    have = gps.groupby(['Year', 'Pasture'])['week'].agg(lambda s: sorted(set(s)))
    rec = records.set_index(['Year', 'Pasture'])[['DateIn', 'DateOut']].sort_index()
    rows = []
    for (yr, past), weeks in have.items():
        if (yr, past) not in rec.index:
            raise KeyError(f'no grazing record for {past} {yr}')
        r = rec.loc[(yr, past)]
        date_in, date_out = (r.iloc[0] if isinstance(r, pd.DataFrame) else r)[['DateIn', 'DateOut']]

        def clip(first_wk, last_wk):
            mon, _ = iso_week_bounds(yr, first_wk)
            _, sun = iso_week_bounds(yr, last_wk)
            start = max(mon, date_in) - pd.Timedelta(days=1)
            end = min(sun, date_out)
            return start, end

        for w in weeks:
            s, e = clip(w, w)
            rows.append(dict(Year=yr, Pasture=past, window='week', weeks=(w,), n_weeks=1,
                             span=f'{w}', n_missing=0, keep=True, drop_reason='', start=s, end=e))
        dep_keep, dep_miss = [], []
        for dep, (a, b) in spans[yr].items():
            in_span = tuple(w for w in weeks if a <= w <= b)
            n_miss = (b - a + 1) - len(in_span)
            keep = n_miss <= max_missing and len(in_span) > 0
            dep_keep.append(keep)
            dep_miss.append(n_miss)
            s, e = clip(a, b)
            rows.append(dict(Year=yr, Pasture=past, window=dep, weeks=in_span, n_weeks=len(in_span),
                             span=f'{a}-{b}', n_missing=n_miss, keep=keep,
                             drop_reason='' if keep else f'{n_miss} weeks missing', start=s, end=e))
        n_dep_drop = int(np.sum(~np.array(dep_keep)))
        all_span = [w for a, b in spans[yr].values() for w in range(a, b + 1)]
        rows.append(dict(Year=yr, Pasture=past, window='season', weeks=tuple(weeks), n_weeks=len(weeks),
                         span=f'{date_in:%m-%d}..{date_out:%m-%d}',
                         n_missing=len(set(all_span) - set(weeks)), keep=n_dep_drop == 0,
                         drop_reason='' if n_dep_drop == 0 else f'{n_dep_drop} deployment(s) dropped',
                         start=date_in - pd.Timedelta(days=1), end=date_out))
        for k, (dep, (a, b)) in enumerate(spans[yr].items()):
            cum_weeks = tuple(w for w in weeks if w <= b)
            n_drop = int(np.sum(~np.array(dep_keep[:k + 1])))
            _, e = clip(a, b)
            rows.append(dict(Year=yr, Pasture=past, window=f'cum_{dep}', weeks=cum_weeks, n_weeks=len(cum_weeks),
                             span=f'{date_in:%m-%d}..wk{b}', n_missing=int(sum(dep_miss[:k + 1])),
                             keep=n_drop == 0 and len(cum_weeks) > 0,
                             drop_reason='' if n_drop == 0 else f'{n_drop} deployment(s) up to {dep} dropped',
                             start=date_in - pd.Timedelta(days=1), end=e))
    out = pd.DataFrame(rows)
    out['window'] = pd.Categorical(out['window'], WINDOW_ORDER, ordered=True)
    return out.sort_values(['Year', 'Pasture', 'window', 'span']).reset_index(drop=True)


def window_grazing(gps_yr_past, weeks):
    """
    Mean weekly grazing time per cell over `weeks` (s/week) for one pasture and
    year. Returns a Series indexed by (UTM_X, UTM_Y).
    """
    g = gps_yr_past[gps_yr_past['week'].isin(weeks)]
    return g.groupby(['UTM_X', 'UTM_Y'])['grazing_secs'].mean()


# ---------------------------------------------------------------------------
# grids
# ---------------------------------------------------------------------------
def gps_template(gps_yr, res=GPS_RES, pad=2):
    """
    Empty (y, x) DataArray in GPS_CRS whose cell centres include every GPS cell
    of the year (cells are on a regular `res` grid), padded by `pad` cells.
    """
    x0, y0 = gps_yr['UTM_X'].min(), gps_yr['UTM_Y'].min()
    for c, o in [('UTM_X', x0), ('UTM_Y', y0)]:
        off = np.abs(((gps_yr[c] - o) / res) - np.round((gps_yr[c] - o) / res)).max()
        if off > 1e-6:
            raise ValueError(f'{c} is not on a regular {res} m grid')
    xs = np.arange(x0 - pad * res, gps_yr['UTM_X'].max() + (pad + 0.5) * res, res)
    ys = np.arange(gps_yr['UTM_Y'].max() + pad * res, y0 - (pad + 0.5) * res, -res)
    da = xr.DataArray(np.full((len(ys), len(xs)), np.nan, dtype='float32'),
                      coords={'y': ys, 'x': xs}, dims=('y', 'x'))
    return da.rio.write_crs(GPS_CRS).rio.write_transform(da.rio.transform(recalc=True))


def to_grid(series, template):
    """Place a Series indexed by (UTM_X, UTM_Y) onto `template`'s grid."""
    out = np.full(template.shape, np.nan, dtype='float64')
    x, y = series.index.get_level_values(0).values, series.index.get_level_values(1).values
    res = float(template['x'][1] - template['x'][0])
    ix = np.round((x - float(template['x'][0])) / res).astype(int)
    iy = np.round((float(template['y'][0]) - y) / res).astype(int)
    out[iy, ix] = series.values
    return out


# ---------------------------------------------------------------------------
# correlation
# ---------------------------------------------------------------------------
def block_mean(img, mask, k):
    """
    k x k block means of `img` over cells where `mask` is True. Blocks with
    fewer than half their cells valid are NaN.
    """
    if k == 1:
        return np.where(mask, img, np.nan)
    ny, nx = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    v = np.where(mask, img, np.nan)[:ny, :nx].reshape(ny // k, k, nx // k, k)
    n = np.isfinite(v).sum(axis=(1, 3))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN blocks
        m = np.nanmean(v, axis=(1, 3))
    return np.where(n >= (k * k) / 2, m, np.nan)


def _rank(a):
    from scipy.stats import rankdata
    return rankdata(a)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing a linear effect of z (all ranked)."""
    rx, ry, rz = _rank(x), _rank(y), _rank(z)
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def corr_stats(graze, util, mask, covar=None, ks=(1, 3), min_n=30):
    """
    Correlation between grazing and utilization images over `mask`, at each
    block size in `ks` (1 = 30 m pixels, 3 = 90 m blocks). Returns a dict with
    n_<res>, rho_<res> (Spearman), r_<res> (Pearson) and, if `covar` is given,
    prho_<res> (partial Spearman controlling for covar).

    Pixel-level p-values are not returned: neighbouring cells are spatially
    autocorrelated, so the pasture-year is the unit of replication.
    """
    from scipy.stats import spearmanr

    out = {}
    for k in ks:
        tag = f'{int(GPS_RES * k)}m'
        g, u = block_mean(graze, mask, k), block_mean(util, mask, k)
        c = block_mean(covar, mask, k) if covar is not None else None
        ok = np.isfinite(g) & np.isfinite(u) & (np.isfinite(c) if c is not None else True)
        n = int(ok.sum())
        out[f'n_{tag}'] = n
        if n < min_n or np.ptp(g[ok]) == 0 or np.ptp(u[ok]) == 0:
            out.update({f'rho_{tag}': np.nan, f'r_{tag}': np.nan})
            if c is not None:
                out[f'prho_{tag}'] = np.nan
            continue
        out[f'rho_{tag}'] = float(spearmanr(g[ok], u[ok])[0])
        out[f'r_{tag}'] = float(np.corrcoef(g[ok], u[ok])[0, 1])
        if c is not None:
            out[f'prho_{tag}'] = partial_spearman(g[ok], u[ok], c[ok])
    return out


def summarize_rho(res, value='rho_30m', by=('window',)):
    """
    Across pasture-years: mean and 95% CI (both back-transformed from Fisher z),
    median, SD, share positive, Fisher-z t-test and Wilcoxon signed-rank test
    against 0.
    """
    from scipy.stats import t as tdist, ttest_1samp, wilcoxon

    rows = []
    for key, g in res.groupby(list(by), observed=True):
        v = g[value].dropna().values
        n = len(v)
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        z = np.arctanh(np.clip(v, -0.999999, 0.999999))
        row.update(n=n, mean=np.tanh(z.mean()) if n else np.nan, median=np.median(v) if n else np.nan,
                   sd=np.std(v, ddof=1) if n > 1 else np.nan, frac_pos=np.mean(v > 0) if n else np.nan)
        if n > 2:
            half = tdist.ppf(0.975, n - 1) * z.std(ddof=1) / np.sqrt(n)
            row.update(ci_lo=np.tanh(z.mean() - half), ci_hi=np.tanh(z.mean() + half),
                       t_p=ttest_1samp(z, 0).pvalue, wilcoxon_p=wilcoxon(v).pvalue)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_rho(res, ref, others, value='rho_30m', windows=None):
    """
    Paired comparison of two metrics' correlations with grazing: for each
    window and each metric in `others`, Fisher z of `ref` minus Fisher z of the
    other metric, across the pasture-years that have both.

    `diff` is the mean z difference with its 95% CI (positive: `ref` agrees
    better with grazing); t_p and wilcoxon_p are paired tests against 0.
    """
    from scipy.stats import t as tdist, ttest_1samp, wilcoxon

    windows = [w for w in WINDOW_ORDER if w != 'week'] if windows is None else windows
    rows = []
    for win in windows:
        wide = (res[res['window'] == win]
                .pivot(index=['Year', 'Pasture'], columns='metric', values=value))
        for m in others:
            if ref not in wide or m not in wide:
                continue
            z = np.arctanh(wide[[ref, m]].dropna().clip(-0.999999, 0.999999))
            d = (z[ref] - z[m]).values
            n = len(d)
            row = dict(value=value, window=win, ref=ref, other=m, n=n,
                       mean_ref=np.tanh(z[ref].mean()), mean_other=np.tanh(z[m].mean()),
                       diff=d.mean() if n else np.nan,
                       frac_ref_higher=np.mean(d > 0) if n else np.nan)
            if n > 2 and np.ptp(d) > 0:
                half = tdist.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                row.update(ci_lo=d.mean() - half, ci_hi=d.mean() + half,
                           t_p=ttest_1samp(d, 0).pvalue, wilcoxon_p=wilcoxon(d).pvalue)
            rows.append(row)
    return pd.DataFrame(rows)
