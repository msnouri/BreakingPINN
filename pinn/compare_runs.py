"""Compare two sets of field reconstructions wave by wave, e.g. before and after the mean water
level of each record was subtracted from the lidar surface (18 Dec 2026).

    python compare_runs.py --old ~/B_value/raw_breakers ~/B_value/raw_controls \
                           --new ~/B_value/swl_breakers ~/B_value/swl_controls

For the waves present in both sets it prints the AUC of B_max (breakers against non-breaking
waves) in each set with a bootstrap 95% interval, the medians by class, the change of B_max, u
and C wave by wave, the rank correlation of B_max between the sets, and the share of
reconstructions that pass the quality check of the paper (crest kinematic residual < 5, crest
Laplace residual < 10, 3 < C < 9 m/s at B_max). It also checks that both sets used the same scans.
Writes compare_runs.csv in the first new folder (or --out).
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from raw_roughness import auc  # noqa: E402

BREAKERS = ('spilling', 'plunging')


def read(folders):
    """{wave id: result} from every <id>_pinn.json of the folders that holds a B_max."""
    out = {}
    for folder in folders:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(folder), '*_pinn.json'))):
            r = json.load(open(f))
            if r.get('B_max') is None:
                continue
            fc = r.get('final_losses_crest') or [np.nan] * 5
            c = r.get('C_at_B_max', np.nan)
            out[int(r['id'])] = {
                'type': r['type'], 'breaker': int(r['type'] in BREAKERS), 'B_max': float(r['B_max']),
                'u': float(r.get('u_at_B_max', np.nan)), 'C': float(c), 'scan_range': tuple(r.get('scan_range', ())),
                'qc': bool(fc[2] < 5 and fc[1] < 10 and 3 < c < 9), 'crest_laplace': fc[1], 'crest_kin': fc[2],
                'swl': float(r.get('swl', np.nan)), 'datum': r.get('datum', 'lidar datum, no level removed')}
    return out


def auc_ci(y, s, n_boot=2000, seed=1):
    """AUC and its 95% interval from a bootstrap that resamples breakers and controls separately."""
    y, s = np.asarray(y), np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if i1.size < 2 or i0.size < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        k = np.r_[rng.choice(i1, i1.size), rng.choice(i0, i0.size)]
        boot[b] = auc(y[k], s[k])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return auc(y, s), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', nargs='+', required=True, help='result folders of the first set')
    ap.add_argument('--new', nargs='+', required=True, help='result folders of the second set')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    old, new = read(a.old), read(a.new)
    ids = sorted(set(old) & set(new))
    print(f'{len(old)} waves in the old set, {len(new)} in the new set, {len(ids)} in both')
    if len(ids) < 4:
        sys.exit('too few waves in both sets')
    y = np.array([old[i]['breaker'] for i in ids])
    same = sum(old[i]['scan_range'] == new[i]['scan_range'] for i in ids)
    print(f'same scans used in both sets: {same} of {len(ids)} waves'
          + ('' if same == len(ids) else '   <-- the others are not a like-for-like comparison'))
    for name, s in (('old', old), ('new', new)):
        lev = np.array([s[i]['swl'] for i in ids])
        kinds = sorted({s[i]['datum'] for i in ids})
        txt = f"median {np.nanmedian(lev):.2f} m" if np.isfinite(lev).any() else 'not stored'
        print(f"  {name}: {'; '.join(kinds)} (level {txt})")

    def col(s, k):
        return np.array([s[i][k] for i in ids], float)

    print(f"\n{'set':4s} {'waves':>6s} {'AUC of B_max (95% CI)':>24s} {'median brk':>11s} {'median ctl':>11s} "
          f"{'>= 0.85':>8s} {'pass QC':>8s} {'AUC, QC passers (95% CI)':>26s}")
    for name, s in (('old', old), ('new', new)):
        b = col(s, 'B_max')
        q = np.array([s[i]['qc'] for i in ids])
        au, lo, hi = auc_ci(y, b)
        aq, lq, hq = auc_ci(y[q], b[q])
        print(f"{name:4s} {len(ids):6d} {f'{au:.3f} ({lo:.2f}-{hi:.2f})':>24s} {np.median(b[y == 1]):11.3f} "
              f"{np.median(b[y == 0]):11.3f} {int((b >= 0.85).sum()):8d} {int(q.sum()):8d} "
              f"{f'{aq:.3f} ({lq:.2f}-{hq:.2f})':>26s}")

    from scipy.stats import spearmanr
    bo, bn = col(old, 'B_max'), col(new, 'B_max')
    print('\nchange from old to new, wave by wave (median, with the 10th and 90th percentiles):')
    for lab, sel in (('all', np.ones(y.size, bool)), ('breakers', y == 1), ('non-breaking', y == 0)):
        d = (bn - bo)[sel]
        ru = (col(new, 'u') / col(old, 'u'))[sel]
        rc = (col(new, 'C') / col(old, 'C'))[sel]
        rho = spearmanr(bo[sel], bn[sel]).correlation
        print(f"  {lab:13s} n = {sel.sum():3d}: B_max {np.median(d):+.3f} ({np.percentile(d, 10):+.3f} to "
              f"{np.percentile(d, 90):+.3f}), u {100 * (np.nanmedian(ru) - 1):+.1f}%, C {100 * (np.nanmedian(rc) - 1):+.1f}%, "
              f"rank correlation of B_max {rho:.2f}")
    for name, s in (('old', old), ('new', new)):
        print(f"  crest residuals, {name}: Laplace {np.nanmedian(col(s, 'crest_laplace')):.2f}, "
              f"kinematic {np.nanmedian(col(s, 'crest_kin')):.2f} (medians, in units of the tolerance)")

    out = a.out or os.path.join(os.path.expanduser(a.new[0]), 'compare_runs.csv')
    with open(out, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['id', 'type', 'breaker', 'swl', 'B_max_old', 'B_max_new', 'u_old', 'u_new', 'C_old', 'C_new',
                     'qc_old', 'qc_new', 'same_scans'])
        for i in ids:
            o, n = old[i], new[i]
            lev = n['swl'] if np.isfinite(n['swl']) else o['swl']
            wr.writerow([i, o['type'], o['breaker'], lev, o['B_max'], n['B_max'], o['u'], n['u'], o['C'], n['C'],
                         int(o['qc']), int(n['qc']), int(o['scan_range'] == n['scan_range'])])
    print(f'written {out}')


if __name__ == '__main__':
    main()
