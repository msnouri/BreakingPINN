"""Figure of the raw-return test for the paper (fig_field_raw.pdf).

    python plot_raw_paper.py raw_match_summary.csv raw_breakers/summary.csv raw_controls/summary.csv \
        raw_roughness.csv --outdir FIGDIR

(a) share of the 4 m around the crest with no lidar return within 10 cm, before onset;
(b) B_max from PINNs trained on the raw returns, breakers against non-breaking waves;
(c) AUC of crest roughness against time before onset, adjusted for H/h, H and crest position,
    with 95% bootstrap intervals.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figstyle  # noqa: E402
from raw_roughness import auc  # noqa: E402

MAXLAG = 8
DT = 1 / 5.17


def adjusted(v, cov):
    v = np.log(v)
    ok = np.isfinite(v) & np.isfinite(cov).all(1)
    res = np.full(v.shape, np.nan)
    A = np.column_stack([np.ones(ok.sum()), cov[ok]])
    coef, *_ = np.linalg.lstsq(A, v[ok], rcond=None)
    res[ok] = v[ok] - A @ coef
    return res


def boot_auc(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    vals = []
    for _ in range(n):
        i = rng.integers(0, y.size, y.size)
        if y[i].min() != y[i].max():
            vals.append(auc(y[i], s[i]))
    return auc(y, s), np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('match')
    ap.add_argument('breakers')
    ap.add_argument('controls')
    ap.add_argument('roughness')
    ap.add_argument('--outdir', default='.')
    a = ap.parse_args()
    figstyle.use()

    m = pd.read_csv(a.match)
    m['brk'] = m['type'].isin(['spilling', 'plunging'])
    s = pd.concat([pd.read_csv(a.breakers), pd.read_csv(a.controls)])
    s['brk'] = s['type'].isin(['spilling', 'plunging'])
    qc = (s.crest_kin < 5) & (s.crest_laplace < 10) & s.C_at_B_max.between(3, 9)
    s = s[qc]
    r = pd.read_csv(a.roughness)
    y = r['breaker'].values.astype(int)

    fig, ax = plt.subplots(1, 3, figsize=(19, 5.4))

    # (a) gaps near the crest
    bins = np.linspace(0, 1, 21)
    ax[0].hist(m.loc[m.brk, 'crest_gap_frac_raw'], bins=bins, color=figstyle.COLORS['spilling'], alpha=0.6,
               label='breakers')
    ax[0].hist(m.loc[~m.brk, 'crest_gap_frac_raw'], bins=bins, histtype='step', color='k', lw=1.8,
               label='non-breaking')
    ax[0].axvline(m.crest_gap_frac_raw.median(), color='0.3', ls='--', lw=1.5)
    ax[0].set_xlabel('Share of crest window without returns')
    ax[0].set_ylabel('Waves')
    ax[0].legend(loc='upper left', bbox_to_anchor=(0.0, 0.88))

    # (b) B_max from the raw returns
    bins = np.linspace(0.1, 1.0, 19)
    bb, bc = s.loc[s.brk, 'B_max'], s.loc[~s.brk, 'B_max']
    ax[1].hist(bb.clip(upper=0.99), bins=bins, color=figstyle.COLORS['spilling'], alpha=0.6, label='breakers')
    ax[1].hist(bc.clip(upper=0.99), bins=bins, histtype='step', color='k', lw=1.8, label='non-breaking')
    ax[1].axvline(0.85, color='0.3', ls='--', lw=1.5)
    A, ci = boot_auc(s['brk'].values.astype(int), s['B_max'].values)
    ax[1].text(0.97, 0.95, f'AUC {A:.2f}\n({ci[0]:.2f}--{ci[1]:.2f})', transform=ax[1].transAxes,
               ha='right', va='top')
    ax[1].set_xlabel(r'$B_{\max}$ (raw returns)')
    ax[1].set_ylabel('Waves')
    ax[1].set_ylim(0, 1.32 * ax[1].get_ylim()[1])
    ax[1].legend(loc='upper left', bbox_to_anchor=(0.0, 0.88))

    # (c) lead time
    g, H = r['gamma_last'].values, r['H_last'].values
    lags = np.arange(1, MAXLAG + 1)
    for key, col, lab, ls in (('local_crest', figstyle.COLORS['plunging'], 'local roughness at the crest', '-'),
                              ('grid_crest', '0.35', 'departure from the gridded surface', '--')):
        A_, lo, hi = [], [], []
        for lag in lags:
            cov = np.column_stack([g, H, r[f'lag{lag}_xc'].values])
            res = adjusted(r[f'lag{lag}_{key}'].values, cov)
            v, c = boot_auc(y, res, seed=lag)
            A_.append(v); lo.append(c[0]); hi.append(c[1])
        t = lags * DT
        ax[2].fill_between(t, lo, hi, color=col, alpha=0.18, lw=0)
        ax[2].plot(t, A_, 'o' + ls, color=col, label=lab)
    ax[2].axhline(0.5, color='0.6', ls=':', lw=1.2)
    ax[2].set_xlim(t[-1] + 0.1, 0.0)
    ax[2].set_ylim(0.35, 0.9)
    ax[2].set_xlabel('Time before onset (s)')
    ax[2].set_ylabel('AUC, adjusted for $H/h$, $H$, $x$')
    ax[2].legend(loc='upper left', bbox_to_anchor=(0.0, 0.88))

    from matplotlib.ticker import MaxNLocator
    for k in (0, 1):
        ax[k].yaxis.set_major_locator(MaxNLocator(integer=True))
    figstyle.panel_labels(ax)
    os.makedirs(a.outdir, exist_ok=True)
    fig.savefig(os.path.join(a.outdir, 'fig_field_raw.pdf'))
    fig.savefig(os.path.join(a.outdir, 'fig_field_raw.png'), dpi=150)
    print('written', os.path.join(a.outdir, 'fig_field_raw.pdf'))


if __name__ == '__main__':
    main()
