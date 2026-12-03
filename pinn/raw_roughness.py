"""Surface roughness from the raw lidar returns, before breaking onset only.

For each wave in raw_points/ (written by raw_match.py) this computes, from scans
recorded BEFORE the onset scan (breakers) or over the record (non-breaking waves):

  grid_rms        rms of (gridded eta - raw return), all returns in the window
  grid_rms_crest  the same, within +-HALF_WIDTH of the tracked crest
  local_rms       rms of raw returns about their own running median in x
                  (independent of the gridded product), whole window
  local_rms_crest the same near the crest
and the same four over the last LAST scans before onset (end of record for
non-breaking waves), with suffix _last.

It prints the breakers-vs-controls AUC of each measure and writes raw_roughness.csv.

Usage:
    python raw_roughness.py carini_pinn_input.mat ~/B_value/raw_points
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carini_pinn_load import load  # noqa: E402

HALF_WIDTH = 2.0      # m
BIN = 0.10            # m, running-median bin
LAST = 3              # scans
MAXLAG = 8            # scans back from onset in the lead-time table


def auc(y, s):
    """Area under the ROC curve (Mann-Whitney), y = 1 for breakers."""
    y, s = np.asarray(y), np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    r = np.argsort(np.argsort(s)) + 1.0
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r)
    r = (sums / cnt)[inv]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def local_dev(x, e):
    """Deviation of each return from the running median of its 0.1 m bin and neighbours."""
    if x.size < 10:
        return np.array([])
    b = np.floor((x - x.min()) / BIN).astype(int)
    nb = b.max() + 1
    med = np.full(nb, np.nan)
    for k in range(nb):
        sel = (b >= k - 1) & (b <= k + 1)
        if sel.sum() >= 3:
            med[k] = np.median(e[sel])
    d = e - med[b]
    return d[np.isfinite(d)]


def rms(v):
    v = np.asarray(v)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('rawdir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    waves, _ = load(a.export, retained_only=False)
    byid = {int(w['id']): w for w in waves}
    rows = []
    for f in sorted(glob.glob(os.path.join(a.rawdir, '*_raw.npz'))):
        wid = int(os.path.basename(f).split('_')[0])
        w = byid.get(wid)
        if w is None:
            continue
        r = np.load(f)
        X, E, S, R = r['x'], r['eta'], r['scan'], r['resid']
        nt = w['t'].size
        brk = int(w['type'] in (2, 3))
        n_pre = int(w['onset']) - 1 if np.isfinite(w['onset']) else nt   # scans strictly before onset
        if n_pre < 1:
            continue
        sets = {'': range(n_pre), '_last': range(max(n_pre - LAST, 0), n_pre)}
        row = {'id': wid, 'type': w['typeName'], 'breaker': brk, 'scans_pre': n_pre}
        for suf, scans in sets.items():
            g_all, g_cr, l_all, l_cr = [], [], [], []
            for j in scans:
                m = S == j
                if m.sum() < 10:
                    continue
                x, e, res = X[m], E[m], R[m]
                o = np.argsort(x)
                x, e, res = x[o], e[o], res[o]
                g_all.append(res[np.isfinite(res)])
                l_all.append(local_dev(x, e))
                xc = w['xc'][j]
                if np.isfinite(xc):
                    c = np.abs(x - xc) <= HALF_WIDTH
                    g_cr.append(res[c & np.isfinite(res)])
                    l_cr.append(local_dev(x[c], e[c]))
            cat = lambda L: np.concatenate(L) if L else np.array([])
            row['grid_rms' + suf] = rms(cat(g_all))
            row['grid_rms_crest' + suf] = rms(cat(g_cr))
            row['local_rms' + suf] = rms(cat(l_all))
            row['local_rms_crest' + suf] = rms(cat(l_cr))
        for lag in range(1, MAXLAG + 1):          # lag 1 = the scan just before onset (last scan for controls)
            j = n_pre - lag
            lc = gc = np.nan
            xcj = np.nan
            if j >= 0:
                m = S == j
                xcj = w['xc'][j]
                if m.sum() >= 10 and np.isfinite(xcj):
                    x, e, res = X[m], E[m], R[m]
                    o = np.argsort(x)
                    x, e, res = x[o], e[o], res[o]
                    c = np.abs(x - xcj) <= HALF_WIDTH
                    lc = rms(local_dev(x[c], e[c]))
                    gc = rms(res[c & np.isfinite(res)])
            row[f'lag{lag}_local_crest'] = lc
            row[f'lag{lag}_grid_crest'] = gc
            row[f'lag{lag}_xc'] = float(xcj)
        ok = np.isfinite(w['hMSL'])
        h = np.interp(w['xc'], w['x'][ok], w['hMSL'][ok], left=np.nan, right=np.nan)
        H = np.asarray(w['H'], float).ravel()
        last = list(sets['_last'])
        row['H_last'] = float(np.nanmean(H[last]))
        row['h_last'] = float(np.nanmean(h[last]))
        row['gamma_last'] = float(np.nanmean((H / h)[last]))
        row['T'] = float(w.get('T', np.nan))
        row['xc_last'] = float(np.nanmean(w['xc'][last]))
        rows.append(row)

    out = a.out or os.path.join(a.rawdir, 'raw_roughness.csv')
    with open(out, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    y = np.array([r['breaker'] for r in rows])
    print(f'{len(rows)} waves ({y.sum()} breakers, {(1 - y).sum()} controls); scans before onset only')
    print(f"{'measure':22s} {'AUC':>6s} {'median brk':>11s} {'median ctl':>11s}")
    for k in [c for c in rows[0] if 'rms' in c and not c.startswith('lag')]:
        v = np.array([r[k] for r in rows], float)
        print(f'{k:22s} {auc(y, v):6.3f} {np.nanmedian(v[y == 1]) * 1000:9.1f}mm {np.nanmedian(v[y == 0]) * 1000:9.1f}mm')
    # does roughness add anything beyond steepness?
    g = np.array([r['gamma_last'] for r in rows], float)
    Hl = np.array([r['H_last'] for r in rows], float)
    print(f"\n{'gamma_last (H/h)':22s} {auc(y, g):6.3f} {np.nanmedian(g[y == 1]):11.2f} {np.nanmedian(g[y == 0]):11.2f}")
    print(f"{'H_last (m)':22s} {auc(y, Hl):6.3f} {np.nanmedian(Hl[y == 1]):11.2f} {np.nanmedian(Hl[y == 0]):11.2f}")
    # 1) roughness with the part explained by H/h and H removed (linear fit on log roughness, all waves)
    # 2) breakers matched one-to-one to the control nearest in H/h (no reuse)
    ib, ic = np.flatnonzero(y == 1), list(np.flatnonzero(y == 0))
    pairs = []
    for i in ib[np.argsort(g[ib])]:
        if not ic or not np.isfinite(g[i]):
            continue
        j = min(ic, key=lambda k: abs(g[k] - g[i]) if np.isfinite(g[k]) else np.inf)
        if abs(g[j] - g[i]) <= 0.05:
            pairs.append((i, j))
            ic.remove(j)
    mi = np.array([k for p in pairs for k in p], dtype=int)
    print(f'\nwith steepness accounted for ({len(pairs)} breaker-control pairs matched within 0.05 in H/h, '
          f'median H/h {np.nanmedian(g[mi]):.2f}):')
    print(f"{'measure':22s} {'AUC resid':>10s} {'AUC matched':>12s}")
    xl = np.array([r['xc_last'] for r in rows], float)
    print(f"{'crest x at last scans':22s} AUC {auc(y, xl):.3f}  median brk {np.nanmedian(xl[y == 1]):.1f} m, "
          f"ctl {np.nanmedian(xl[y == 0]):.1f} m")
    A = np.column_stack([np.ones_like(g), g, Hl, xl])
    for k in [c for c in rows[0] if 'rms' in c and not c.startswith('lag')]:
        v = np.log(np.array([r[k] for r in rows], float))
        okk = np.isfinite(v) & np.isfinite(g) & np.isfinite(Hl)
        coef, *_ = np.linalg.lstsq(A[okk], v[okk], rcond=None)
        res = np.full(v.shape, np.nan)
        res[okk] = v[okk] - A[okk] @ coef
        print(f'{k:22s} {auc(y, res):10.3f} {auc(y[mi], v[mi]):12.3f}')

    # lead time: roughness at each scan before onset, steepness- and position-adjusted and in the matched pairs
    T = np.array([r['T'] for r in rows], float)
    print(f'\nlead time (lag 1 = scan just before onset; 1 scan = 0.19 s, median T {np.nanmedian(T):.1f} s):')
    print(f"{'lag':>4s} {'s':>5s} {'n':>4s} {'local crest':>12s} {'adj':>6s} {'matched':>8s} {'grid crest':>11s} {'adj':>6s} {'matched':>8s}")
    for lag in range(1, MAXLAG + 1):
        line = f'{lag:4d} {lag * 0.193:5.2f}'
        xg_ = np.array([r[f'lag{lag}_xc'] for r in rows], float)
        n = 0
        for key in ('local_crest', 'grid_crest'):
            v = np.log(np.array([r[f'lag{lag}_{key}'] for r in rows], float))
            A2 = np.column_stack([np.ones_like(g), g, Hl, xg_])
            okk = np.isfinite(v) & np.isfinite(A2).all(1)
            n = okk.sum()
            res = np.full(v.shape, np.nan)
            if okk.sum() > 10:
                coef, *_ = np.linalg.lstsq(A2[okk], v[okk], rcond=None)
                res[okk] = v[okk] - A2[okk] @ coef
            line += f' {auc(y, v):12.3f} {auc(y, res):6.3f} {auc(y[mi], v[mi]):8.3f}' if key == 'local_crest' \
                else f' {auc(y, v):11.3f} {auc(y, res):6.3f} {auc(y[mi], v[mi]):8.3f}'
        print(line[:10] + f' {n:4d}' + line[10:])
    print(f'written {out}')


if __name__ == '__main__':
    main()
