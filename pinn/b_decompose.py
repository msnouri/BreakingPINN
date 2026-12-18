"""Split the reconstructed B into the part fixed by continuity and the rest, and recompute B
with other crest speeds.

Continuity. For a wave of permanent form with no net mass flux, the depth-averaged horizontal
velocity under the crest is fixed by the surface alone:

    U_c / C = eta_c / (h + eta_c)        (B_cont)

with eta_c the crest elevation above the mean water level of the record and h the depth below it
(hMSL). Runs made before 18 Dec 2026 stored eta_c in the lidar datum (NAVD88); the level of the
record is subtracted from them here. B_cont depends only
on the shape of the surface, mostly on steepness, and stays far below 0.85 for any realistic crest
(it would need eta_c = 5.7 h). The rest of B, B - B_cont, is the excess of the surface velocity at
the crest over the depth average, which depends on how sharp the crest is. If the reconstructed B
is mostly B_cont, the reconstruction resolves the mass flux but not the sharpness of the crest.

Crest speed. B is also recomputed with the reconstructed u at the crest divided by
  - the Booij (1981) speed sqrt(g (h + H/2)), which fits breaking crests at Duck best
    (LeClair et al., 2027),
  - the linear shallow-water speed sqrt(g h),
  - the speed of the crest tracked in the dataset (straight-line fit to five positions).
If the AUC stays near 0.5 with every denominator, the crest speed is not the problem.

Usage (results folders written by run_batch.py, holding <id>_pinn.json):
    python b_decompose.py carini_pinn_input.mat ~/B_value/raw_breakers ~/B_value/raw_controls

Prints the AUC (breakers against non-breaking waves) of each measure and writes b_decompose.csv
in the first results folder (or --out). Only reconstructions that pass the quality check of the
paper are used (crest kinematic residual < 5, crest Laplace residual < 10, 3 < C < 9 m/s at B_max);
--no-qc keeps all.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carini_pinn_load import load, still_water_level  # noqa: E402
from raw_roughness import auc  # noqa: E402

G = 9.81
BREAKERS = ('spilling', 'plunging')


def wave_row(r, w):
    """Per-wave measures from one result file r and its wave w in the export."""
    good = np.asarray(r['good'], bool)
    B = np.asarray(r['B'], float)
    C = np.asarray(r['C'], float)
    xc = np.asarray(r['x_crest'], float)
    etac = np.asarray(r['eta_crest'], float)
    level_removed = str(r.get('datum', '')).startswith('mean water level')
    swl = float(r['swl']) if level_removed else still_water_level(w)[0]
    if not level_removed:               # surface left in the lidar datum: measure the crest from the mean level
        etac = etac - swl
    n = B.size
    ctr = np.full(n, np.nan)
    ctr[:min(n, len(r.get('C_tracked', [])))] = np.asarray(r.get('C_tracked', []), float)[:n]
    scans = (int(r['scan_range'][0]) - 1) + np.arange(n)          # 0-based scans of the wave
    H = np.full(n, np.nan)
    inside = scans < w['H'].size
    H[inside] = w['H'][scans[inside]]
    ok = np.isfinite(w['hMSL'])
    h = np.interp(xc, w['x'][ok], w['hMSL'][ok], left=np.nan, right=np.nan)

    with np.errstate(invalid='ignore', divide='ignore'):
        ua = B * C                      # fluid velocity at the crest along the direction of propagation
        b_cont = etac / (h + etac)
        c_booij = np.sqrt(G * (h + H / 2))
        c_lin = np.sqrt(G * h)
        b_booij = ua / c_booij
        b_lin = ua / c_lin
        b_tr = ua / ctr

    m = good & np.isfinite(B)
    if not m.any():
        return None
    im = int(np.flatnonzero(m)[np.argmax(B[m])])

    def mx(v):
        v = np.where(m, v, np.nan)
        return float(np.nanmax(v)) if np.isfinite(v).any() else np.nan

    fc = r.get('final_losses_crest') or [np.nan] * 5
    c_at = r.get('C_at_B_max', C[im])
    qc = bool(fc[2] < 5 and fc[1] < 10 and 3 < c_at < 9)
    return {
        'id': r['id'], 'type': r['type'], 'breaker': int(r['type'] in BREAKERS), 'qc': int(qc),
        'swl': swl, 'level_removed_in_fit': int(level_removed),
        'scan_B_max': int(scans[im] + 1),
        'h': h[im], 'H': H[im], 'gamma': H[im] / h[im] if h[im] > 0 else np.nan,
        'eta_c': etac[im], 'u_c': ua[im], 'C': C[im], 'C_booij': c_booij[im], 'C_tracked': ctr[im],
        'B_max': B[im],
        'B_max_booij': mx(b_booij), 'B_max_lin': mx(b_lin), 'B_max_tracked': mx(b_tr),
        'B_cont_at_Bmax': b_cont[im], 'B_excess_at_Bmax': B[im] - b_cont[im],
        'surface_over_depthavg_at_Bmax': B[im] / b_cont[im] if b_cont[im] > 0 else np.nan,
        'share_cont_at_Bmax': b_cont[im] / B[im] if B[im] > 0 else np.nan,
        'B_cont_max': mx(b_cont),
        'C_over_Cbooij_at_Bmax': C[im] / c_booij[im], 'C_over_Ctracked_at_Bmax': C[im] / ctr[im],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('results', nargs='+', help='folders with <id>_pinn.json (breakers and controls)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-qc', action='store_true')
    a = ap.parse_args()

    waves, _ = load(a.export, retained_only=False)
    byid = {int(w['id']): w for w in waves}
    rows = []
    for folder in a.results:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(folder), '*_pinn.json'))):
            r = json.load(open(f))
            w = byid.get(int(r['id']))
            if w is None or 'B' not in r:
                continue
            row = wave_row(r, w)
            if row is not None:
                rows.append(row)
    if not rows:
        sys.exit('no results found')

    out = a.out or os.path.join(os.path.expanduser(a.results[0]), 'b_decompose.csv')
    with open(out, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    use = [r for r in rows if a.no_qc or r['qc']]
    y = np.array([r['breaker'] for r in use])
    print(f"{len(rows)} reconstructions read, {len(use)} used "
          f"({y.sum()} breakers, {(1 - y).sum()} non-breaking){'' if a.no_qc else ' after the quality check'}")
    fixed = sum(r['level_removed_in_fit'] for r in rows)
    print(f"mean water level of the record: median {np.median([r['swl'] for r in rows]):.2f} m; removed before the fit in "
          f"{fixed} runs, bed too low by that level in the other {len(rows) - fixed}")
    if 0 < fixed < len(rows):
        print('WARNING: the folders mix runs with and without the level removed; compare them with compare_runs.py')

    def col(k):
        return np.array([r[k] for r in use], float)

    print(f"\n{'measure':40s} {'AUC':>6s} {'median brk':>11s} {'median ctl':>11s}")
    for k, label in [('B_max', 'B_max, as reconstructed'),
                     ('B_max_booij', 'B_max with C = sqrt(g(h+H/2)) (Booij)'),
                     ('B_max_lin', 'B_max with C = sqrt(g h)'),
                     ('B_max_tracked', 'B_max with C of the tracked crest'),
                     ('B_cont_at_Bmax', 'continuity part eta/(h+eta), at B_max'),
                     ('B_excess_at_Bmax', 'surface excess B - B_cont, at B_max'),
                     ('surface_over_depthavg_at_Bmax', 'u surface / u depth-averaged, at B_max'),
                     ('B_cont_max', 'continuity part, largest over scans'),
                     ('gamma', 'H/h at B_max'),
                     ('C_over_Cbooij_at_Bmax', 'C / C_Booij at B_max'),
                     ('C_over_Ctracked_at_Bmax', 'C / C_tracked at B_max')]:
        v = col(k)
        print(f"{label:40s} {auc(y, v):6.3f} {np.nanmedian(v[y == 1]):11.3f} {np.nanmedian(v[y == 0]):11.3f}")

    from scipy.stats import spearmanr
    b, bc = col('B_max'), col('B_cont_at_Bmax')
    print('\nSpearman rank correlation of B_max with its continuity part:')
    for lab, sel in [('all', np.ones(y.size, bool)), ('breakers', y == 1), ('non-breaking', y == 0)]:
        ok = sel & np.isfinite(b) & np.isfinite(bc)
        if ok.sum() > 3:
            rho = spearmanr(b[ok], bc[ok]).correlation
            print(f"  {lab:13s} rho = {rho:.2f} (n = {ok.sum()})")
    sh = col('share_cont_at_Bmax')
    print(f"median share of B_max fixed by continuity: breakers {np.nanmedian(sh[y == 1]):.2f}, "
          f"non-breaking {np.nanmedian(sh[y == 0]):.2f}")
    print(f'written {out}')


if __name__ == '__main__':
    main()
