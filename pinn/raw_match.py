"""Match the waves of the PINN export to the raw (ungridded) lidar returns.

Carini shared the rectified lidar returns of 7 and 8 Nov 2016 as rect_YYYYMMDDTHHMMSS.mat
files (one per 5 minutes, packed in zips). Each file holds, for every scan k, the returns
x{k}, y{k}, z{k} in FRF coordinates and the scan time t(k) as a MATLAB datenum.

For every wave of the B test (retained breakers and the steepest retained non-breaking
controls) this script
  1. finds the raw scan closest in time to each gridded scan of the wave,
  2. keeps the returns inside the wave's grid,
  3. finds the constant offset between raw z and the datum of the gridded eta,
  4. writes the returns, in the eta datum, to <outdir>/<id>_raw.npz,
  5. reports how much of the surface near the crest has no return within 10 cm,
     next to the gap-fill fraction of the export.

Usage:
    python raw_match.py carini_pinn_input.mat /home/cedric/B_value/Roxanne --outdir raw_points
    python raw_match.py carini_pinn_input.mat ROXANNE_DIR --ids 915 132 --outdir raw_test

Output: raw_points/<id>_raw.npz (x, t, eta, scan, plus the matching statistics) and
raw_points/raw_match_summary.csv.
"""
import argparse
import calendar
import csv
import os
import re
import sys
import tempfile
import time
import zipfile
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carini_pinn_load import load  # noqa: E402

FILE_SPAN = 310.0          # s covered by one rect file (5 min plus a margin)
GAP = 0.10                 # m; a stretch with no return over at least this length is a gap
HALF_WIDTH = 2.0           # m; half width of the crest window
OUTLIER = 0.25             # m; returns this far from the gridded surface are dropped


def datenum_to_epoch(dn):
    return (np.asarray(dn, float) - 719529.0) * 86400.0


def index_raw(folder):
    """[(start epoch, zip path, member name)] for every rect_*.mat inside the zips."""
    out = []
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith('.zip'):
            continue
        p = os.path.join(folder, f)
        try:
            names = zipfile.ZipFile(p).namelist()
        except zipfile.BadZipFile:
            print(f'  skipping unreadable zip {f}')
            continue
        for n in names:
            m = re.search(r'rect_(\d{8}T\d{6})\.mat$', n)
            if m:
                t0 = calendar.timegm(time.strptime(m.group(1), '%Y%m%dT%H%M%S'))
                out.append((t0, p, n))
    out.sort()
    return out


def read_vars(path, names):
    """Read only the named variables of a v5 .mat file (skips MATLAB objects that scipy cannot parse)."""
    from scipy.io.matlab._mio5 import MatFile5Reader
    out = {}
    with open(path, 'rb') as fh:
        r = MatFile5Reader(fh, struct_as_record=False, squeeze_me=True, verify_compressed_data_integrity=False)
        fh.seek(0)
        r.initialize_read()
        r.read_file_header()
        while not r.end_of_stream() and len(out) < len(names):
            hdr, next_pos = r.read_var_header()
            name = hdr.name.decode('latin1') if hdr.name else ''
            if name in names:
                out[name] = r.read_var_array(hdr, process=True)
            fh.seek(next_pos)
    return out


def load_raw(zip_path, member, cache):
    key = (zip_path, member)
    if key in cache:
        return cache[key]
    cache.clear()                                  # keep one file in memory at a time
    with tempfile.TemporaryDirectory() as td:
        path = zipfile.ZipFile(zip_path).extract(member, td)
        v = read_vars(path, {'t', 'x', 'z'})
    t = datenum_to_epoch(np.atleast_1d(v['t']))
    xs = [np.atleast_1d(np.asarray(a, float)) for a in np.atleast_1d(v['x'])]
    zs = [np.atleast_1d(np.asarray(a, float)) for a in np.atleast_1d(v['z'])]
    cache[key] = (t, xs, zs)
    return cache[key]


def gap_fraction(xr, lo, hi, gap=GAP):
    """Share of [lo, hi] lying in stretches of at least `gap` with no return."""
    pts = np.sort(xr[(xr >= lo) & (xr <= hi)])
    edges = np.concatenate([[lo], pts, [hi]])
    d = np.diff(edges)
    return float(d[d >= gap].sum() / (hi - lo)), pts.size


def files_for(t_lo, t_hi, raw_index):
    return [(p, n) for t0, p, n in raw_index if t0 - 5 <= t_hi and t0 + FILE_SPAN >= t_lo]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('rawdir')
    ap.add_argument('--outdir', default='raw_points')
    ap.add_argument('--ids', type=int, nargs='*', default=None)
    ap.add_argument('--n-controls', type=int, default=165)
    ap.add_argument('--max-dt', type=float, default=0.06, help='largest time mismatch accepted (s)')
    a = ap.parse_args()

    waves, _ = load(a.export, retained_only=False)
    byid = {int(w['id']): w for w in waves}
    if a.ids:
        ids = a.ids
    else:
        from run_batch import pick_waves
        ids = pick_waves(waves, 'breakers', 0) + pick_waves(waves, 'controls', a.n_controls)
    print(f'{len(ids)} waves')

    raw_index = index_raw(a.rawdir)
    print(f'{len(raw_index)} raw files, {time.strftime("%Y-%m-%d %H:%M", time.gmtime(raw_index[0][0]))} '
          f'to {time.strftime("%Y-%m-%d %H:%M", time.gmtime(raw_index[-1][0]))} UTC')

    # group waves by the raw files they need, so each file is read once
    need = defaultdict(list)
    for wid in ids:
        w = byid[wid]
        tE = float(w['tEpoch0']) + w['t']
        fl = files_for(tE.min(), tE.max(), raw_index)
        if not fl:
            print(f'  wave {wid}: no raw file covers it')
        need[tuple(fl)].append(wid)

    os.makedirs(a.outdir, exist_ok=True)
    rows = []
    cache = {}
    t_start = time.time()
    done = 0
    for files, wids in sorted(need.items(), key=lambda kv: kv[0]):
        if not files:
            continue
        parts = [load_raw(p, n, cache) if len(files) == 1 else load_raw(p, n, {}) for p, n in files]
        t = np.concatenate([q[0] for q in parts])
        xs = sum([q[1] for q in parts], [])
        zs = sum([q[2] for q in parts], [])
        for wid in wids:
            w = byid[wid]
            tE = float(w['tEpoch0']) + w['t']
            k = np.searchsorted(t, tE)
            k = np.clip(k, 1, t.size - 1)
            k = np.where(np.abs(t[k - 1] - tE) < np.abs(t[k] - tE), k - 1, k)
            dt = t[k] - tE
            xg, eta = w['x'], w['eta']
            xlo, xhi = float(xg.min()), float(xg.max())
            X, T, Z, S, D = [], [], [], [], []
            offs, n_out = [], 0
            for j in range(tE.size):
                if abs(dt[j]) > a.max_dt:
                    continue
                xr, zr = xs[k[j]], zs[k[j]]
                m = np.isfinite(xr) & np.isfinite(zr) & (xr >= xlo) & (xr <= xhi)
                xr, zr = xr[m], zr[m]
                col = eta[:, j]
                ok = np.isfinite(col)
                if ok.sum() < 5 or xr.size < 5:
                    continue
                eg = np.interp(xr, xg[ok], col[ok], left=np.nan, right=np.nan)
                d = eg - zr
                fin = np.isfinite(d)
                if fin.sum() < 5:
                    continue
                off_j = np.median(d[fin])
                offs.append(off_j)
                X.append(xr); Z.append(zr); T.append(np.full(xr.size, w['t'][j])); S.append(np.full(xr.size, j))
                D.append(d)
            if not offs:
                print(f'  wave {wid}: no scan matched (median |dt| {np.median(np.abs(dt)):.3f} s)')
                continue
            off = float(np.median(offs))
            X, Z, T, S, D = map(np.concatenate, (X, Z, T, S, D))
            resid = D - off                         # gridded eta minus raw, in the eta datum
            keep = ~(np.isfinite(resid) & (np.abs(resid) > OUTLIER))
            n_out = int((~keep).sum())
            X, Z, T, S, resid = X[keep], Z[keep], T[keep], S[keep], resid[keep]
            E = Z + off

            # coverage near the crest, scans before onset (all scans for non-breaking waves)
            nb = int(w['onset']) - 1 if np.isfinite(w['onset']) else w['t'].size
            gf_raw, gf_grid, n_crest = [], [], []
            for j in range(nb):
                xc = w['xc'][j]
                if not np.isfinite(xc) or not (S == j).any():
                    continue
                lo, hi = max(xc - HALF_WIDTH, xlo), min(xc + HALF_WIDTH, xhi)
                if hi - lo < HALF_WIDTH:
                    continue
                g, n = gap_fraction(X[S == j], lo, hi)
                gf_raw.append(g); n_crest.append(n)
                sel = (xg >= lo) & (xg <= hi)
                gf_grid.append(float(w['gapFill'][sel, j].mean()))
            np.savez_compressed(os.path.join(a.outdir, f'{wid}_raw.npz'), x=X, t=T, eta=E, scan=S,
                                offset=off, dt=dt, resid=resid)
            fin = np.isfinite(resid)
            row = {
                'id': wid, 'type': w['typeName'], 'onset': w['onset'], 'n_scans': int(tE.size),
                'scans_matched': int(np.unique(S).size), 'median_abs_dt_s': float(np.median(np.abs(dt))),
                'max_abs_dt_s': float(np.max(np.abs(dt))), 'offset_m': off,
                'offset_spread_m': float(np.std(offs)), 'grid_minus_raw_rms_m': float(np.sqrt(np.mean(resid[fin] ** 2))),
                'outliers_dropped': n_out, 'returns': int(X.size),
                'crest_returns_median': float(np.median(n_crest)) if n_crest else np.nan,
                'crest_gap_frac_raw': float(np.mean(gf_raw)) if gf_raw else np.nan,
                'crest_gapfill_frac_export': float(np.mean(gf_grid)) if gf_grid else np.nan,
            }
            rows.append(row)
            done += 1
            print(f"  wave {wid:5d} {w['typeName']:>12}: {row['scans_matched']}/{row['n_scans']} scans, "
                  f"|dt| {row['median_abs_dt_s']:.3f} s, offset {off:+.3f} m (spread {row['offset_spread_m']:.3f}), "
                  f"grid-raw rms {row['grid_minus_raw_rms_m']:.3f} m, crest gaps raw {row['crest_gap_frac_raw']:.2f} "
                  f"vs export {row['crest_gapfill_frac_export']:.2f}  [{done}/{len(ids)}, "
                  f"{(time.time() - t_start) / 60:.1f} min]", flush=True)

    if rows:
        path = os.path.join(a.outdir, 'raw_match_summary.csv')
        with open(path, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        cols = ['median_abs_dt_s', 'offset_spread_m', 'grid_minus_raw_rms_m', 'crest_returns_median',
                'crest_gap_frac_raw', 'crest_gapfill_frac_export']
        print(f'\n{len(rows)} waves written to {a.outdir}/ ; medians over waves:')
        for c in cols:
            v = np.array([r[c] for r in rows], float)
            print(f'  {c:28s} {np.nanmedian(v):.4f}')
        print(f'summary: {path}')


if __name__ == '__main__':
    main()
