#!/usr/bin/env python3
"""Copy one row of a few FUNWAVE-TVD runs into small files that can be uploaded.

    python3 funwave_extract_sample.py /media/msnouri/Expansion/Ryan

The runs are one-dimensional (three rows along Y), so one row holds everything. For each chosen run
the script writes ~/funwave_samples/<set>_tri_#####.npz with the surface eta(t, x), the breaking
viscosity nubrk, the wet mask, the roller and undertow fields, the depth, the output times, the
wavemaker components and every attribute of the file. The part of the domain seaward of the
wavemaker is left out. It only reads: nothing on the drive changes.

By default it takes exp2/nc_files/tri_00152.nc and the most energetic of the first 400 runs of exp2
with a peak period of 8 to 13 s. Name other files after the folder to choose them instead:

    python3 funwave_extract_sample.py /media/msnouri/Expansion/Ryan junio/nc_files/tri_00094.nc
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import netCDF4

FIELDS = ('eta', 'nubrk', 'mask', 'roller', 'U_undertow')


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v.item() if hasattr(v, 'item') else v


def most_energetic(folder, n=400):
    """The run with output and the largest Hs among the first n files, peak period 8 to 13 s."""
    best = None
    names = sorted(f for f in os.listdir(folder) if f.endswith('.nc'))[:n]
    for i, name in enumerate(names):
        p = os.path.join(folder, name)
        if os.path.getsize(p) < 1e6:
            continue
        try:
            with netCDF4.Dataset(p, 'r') as ds:
                if 'eta' not in ds.variables:
                    continue
                hs, tp = float(ds.getncattr('Hs')), float(ds.getncattr('PeakPeriod'))
        except Exception:
            continue
        if 8 <= tp <= 13 and (best is None or hs > best[0]):
            best = (hs, tp, p)
    return best


def extract(path, outdir):
    t0 = time.time()
    with netCDF4.Dataset(path, 'r') as ds:
        if 'eta' not in ds.variables:
            print(f'{path}: no eta in this file (the run did not finish), skipped')
            return None
        attrs = {k: plain(ds.getncattr(k)) for k in ds.ncattrs()}
        x = np.asarray(ds['X'][:], 'f8')
        t = np.asarray(ds['t_FW'][:], 'f8')
        ny = len(ds.dimensions['Y'])
        j = ny // 2
        i0 = int(np.searchsorted(x, float(attrs.get('Xc_WK', x[0])) - 30.0))      # keep from just seaward of the wavemaker
        some = np.asarray(ds['eta'][::max(1, t.size // 40), :, :], 'f8')           # are the rows the same?
        rows_diff = float(np.nanmax(np.abs(some - some[:, [j], :])))
        data = {}
        for name in FIELDS:
            if name not in ds.variables:
                continue
            a = np.ma.filled(ds[name][:, j, :], np.nan)[:, i0:]
            data[name] = a.astype('u1') if name == 'mask' else a.astype('f4')
        z = np.asarray(np.ma.filled(ds['Z'][:], np.nan), 'f8')
        z = z[:, j] if z.shape[0] == x.size else z[j, :]
        extra = {k: np.asarray(ds[k][:], 'f8') for k in ('period', 'amp', 'phase') if k in ds.variables}
    folder = os.path.basename(os.path.dirname(os.path.dirname(path))) or 'set'
    out = os.path.join(outdir, f'{folder}_{os.path.splitext(os.path.basename(path))[0]}.npz')
    np.savez_compressed(out, x=x[i0:], depth=z[i0:], x_full=x, depth_full=z, t=t, row=j, rows_max_diff=rows_diff,
                        attrs=json.dumps(attrs, default=str), source=path, **data, **extra)
    wet = data['mask'].mean() if 'mask' in data else np.nan
    brk = (data['nubrk'] > 0).mean() if 'nubrk' in data else np.nan
    print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB, eta {data['eta'].shape[0]} times x {data['eta'].shape[1]} points, "
          f"Hs {attrs.get('Hs', float('nan')):.2f} m, Tp {attrs.get('PeakPeriod', float('nan')):.1f} s, DX {attrs.get('DX', float('nan')):.2f} m, "
          f"rows differ by at most {rows_diff:.2g} m, breaking in {100 * brk:.3f}% of the points, {time.time() - t0:.0f} s")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('files', nargs='*', help='files to take, relative to the folder')
    ap.add_argument('--out', default=os.path.join(os.path.expanduser('~'), 'funwave_samples'))
    a = ap.parse_args()
    root = os.path.abspath(a.folder)
    outdir = os.path.abspath(a.out)
    if (outdir + os.sep).startswith(root + os.sep):
        sys.exit('choose --out outside the folder being read, so that nothing in it changes')
    os.makedirs(outdir, exist_ok=True)
    paths = [os.path.join(root, f) for f in a.files]
    if not paths:
        first = os.path.join(root, 'exp2', 'nc_files', 'tri_00152.nc')
        if os.path.exists(first):
            paths.append(first)
        print('looking for an energetic run among the first 400 of exp2 ...', file=sys.stderr, flush=True)
        best = most_energetic(os.path.join(root, 'exp2', 'nc_files'))
        if best and best[2] not in paths:
            paths.append(best[2])
    written = [extract(p, outdir) for p in paths if os.path.exists(p)]
    written = [w for w in written if w]
    if not written:
        sys.exit('nothing written')
    print('\nUpload: ' + '  '.join(written))


if __name__ == '__main__':
    main()
