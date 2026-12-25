#!/usr/bin/env python3
"""What the NetCDF files of a set of FUNWAVE-TVD runs hold.

    python3 inspect_funwave_nc.py /media/msnouri/Expansion/Ryan

Reads only. Writes funwave_nc_report.txt in the home folder (or --out):
  1. the sizes of the files in every folder,
  2. the full header of a small, a typical and a large file (dimensions, variables, attributes),
  3. the values in the typical file: the axes, their steps, and the range of every variable,
  4. the headers of a sample of files, to see what changes from run to run.
Needs numpy and netCDF4.
"""
import argparse
import collections
import os
import random
import sys
import time
import warnings

import numpy as np
import netCDF4


def human(n):
    n = float(n)
    for unit in ('B', 'kB', 'MB', 'GB', 'TB'):
        if n < 1000 or unit == 'TB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1000.0


def short(v, n=170):
    if isinstance(v, np.ndarray):
        if v.size > 8:
            s = f'{v.size} values ({v.dtype}): ' + np.array2string(v.ravel()[:6], precision=5, separator=', ') + ' ...'
        else:
            s = np.array2string(v, precision=6, separator=', ')
    else:
        s = str(v)
    s = ' '.join(s.split())
    return s if len(s) <= n else s[:n] + ' ...'


def variables(ds, prefix=''):
    """(name with group path, variable) for every variable of the file, groups included."""
    for name, v in ds.variables.items():
        yield prefix + name, v
    for gname, g in ds.groups.items():
        for item in variables(g, prefix + gname + '/'):
            yield item


def header(ds, out, indent='    '):
    dims = ', '.join(f"{k} = {len(d)}{' (unlimited)' if d.isunlimited() else ''}" for k, d in ds.dimensions.items())
    out(f'{indent}dimensions: {dims if dims else "none"}')
    for k in ds.ncattrs():
        out(f'{indent}attribute {k} = {short(ds.getncattr(k))}')
    for name, v in ds.variables.items():
        extra = ''
        try:
            f = v.filters() or {}
            packed = [k for k in ('zlib', 'szip', 'zstd', 'bzip2', 'blosc') if f.get(k)]
            if packed:
                extra += f"  compressed ({packed[0]}{' level ' + str(f.get('complevel')) if f.get('complevel') else ''})"
            ch = v.chunking()
            if ch and ch != 'contiguous':
                extra += f'  chunks {tuple(ch)}'
        except Exception:
            pass
        out(f"{indent}{name}({', '.join(v.dimensions)})   shape {v.shape}   {v.dtype}{extra}")
        for k in v.ncattrs():
            out(f'{indent}    {k} = {short(v.getncattr(k))}')
    for gname, g in ds.groups.items():
        out(f'{indent}group {gname}:')
        header(g, out, indent + '    ')


def fmt(values):
    return ', '.join(f'{x:.5g}' for x in values)


def values(ds, out, budget=30e6):
    for name, v in variables(ds):
        try:
            n = int(np.prod(v.shape)) if v.shape else 1
            if v.dtype == str or getattr(v.dtype, 'kind', 'f') in 'SUO':
                out(f'    {name}: text, {n} values, first: {short(np.asarray(v[...]).ravel()[:2])}')
                continue
            if n == 0:
                out(f'    {name}: empty')
                continue
            note = ''
            if n <= budget or len(v.shape) < 2:
                a = v[...]
            else:
                k = max(1, int(budget // (n // v.shape[0])))
                a = v[:k]
                note = f' (from the first {k} of {v.shape[0]} along {v.dimensions[0]})'
            a = np.ma.filled(np.ma.masked_invalid(np.ma.asarray(a, dtype='f8')), np.nan)
            a = np.atleast_1d(a)
            ok = np.isfinite(a)
            if not ok.any():
                out(f'    {name}: no finite value{note}')
                continue
            if a.ndim == 1 and a.size <= 12:
                out(f'    {name} = {fmt(a)}')
            elif a.ndim == 1:
                d = np.diff(a[ok])
                step = (f'constant step {np.median(d):.6g}' if np.allclose(d, np.median(d), rtol=1e-3, atol=1e-9)
                        else f'steps from {d.min():.6g} to {d.max():.6g} (median {np.median(d):.6g})')
                out(f'    {name}: {a.size} values, {fmt(a[:4])} ... {fmt(a[-2:])}; {step}; '
                    f'min {np.nanmin(a):.5g}, max {np.nanmax(a):.5g}')
            else:
                out(f'    {name}{note}: min {np.nanmin(a):.5g}, mean {np.nanmean(a):.5g}, max {np.nanmax(a):.5g}, '
                    f'std {np.nanstd(a):.5g}; {100 * (1 - ok.mean()):.2f}% missing, {100 * np.mean(a == 0):.2f}% exactly zero')
                if a.ndim == 2 and min(a.shape) >= 8:
                    cols = np.linspace(0, a.shape[1] - 1, 8).astype(int)
                    out(f"        along {v.dimensions[1]} at positions {', '.join(str(c) for c in cols)}:")
                    out(f'        mean over {v.dimensions[0]}: {fmt(np.nanmean(a[:, cols], axis=0))}')
                    out(f'        std over {v.dimensions[0]}:  {fmt(np.nanstd(a[:, cols], axis=0))}')
                    mid = a.shape[1] // 2
                    out(f'        first 8 values at position {mid}: {fmt(a[:8, mid])}')
        except Exception as err:
            out(f'    {name}: could not be read: {type(err).__name__}: {str(err)[:120]}')


def survey(files, n, out):
    rng = random.Random(1)
    by_folder = collections.defaultdict(list)
    for path, size in files:
        by_folder[os.path.dirname(path)].append((path, size))
    pick = []
    for folder in sorted(by_folder):
        pick += rng.sample(by_folder[folder], min(len(by_folder[folder]), max(1, n // len(by_folder))))
    varsets, dims, scal, texts, failed = collections.Counter(), collections.defaultdict(list), \
        collections.defaultdict(list), collections.defaultdict(set), []
    t0 = time.time()
    for i, (path, size) in enumerate(sorted(pick)):
        if i and i % 50 == 0:
            print(f'  ... {i} of {len(pick)} headers, {time.time() - t0:.0f} s', file=sys.stderr, flush=True)
        try:
            with netCDF4.Dataset(path, 'r') as ds:
                names = tuple(sorted(nm for nm, _ in variables(ds)))
                varsets[(os.path.basename(os.path.dirname(os.path.dirname(path))) or os.path.dirname(path), names)] += 1
                for k, d in ds.dimensions.items():
                    dims[k].append(len(d))
                for k in ds.ncattrs():
                    val = ds.getncattr(k)
                    if isinstance(val, str):
                        texts[k].add(val[:60])
                    elif np.size(val) == 1:
                        scal['attribute ' + k].append(float(np.ravel(val)[0]))
                for nm, v in variables(ds):
                    if (int(np.prod(v.shape)) if v.shape else 1) == 1 and getattr(v.dtype, 'kind', 'f') in 'fiu':
                        scal['variable ' + nm].append(float(np.ravel(np.ma.filled(v[...], np.nan))[0]))
        except Exception as err:
            failed.append(f'{path} ({human(size)}): {type(err).__name__}: {str(err)[:100]}')
    out(f'{len(pick)} files opened, {len(failed)} could not be opened')
    out('sets of variables (folder: files in the sample):')
    for (folder, names), c in sorted(varsets.items(), key=lambda kv: (kv[0][0], -kv[1])):
        out(f"    {folder}: {c} files with {len(names)} variables: {short(', '.join(names), 260)}")
    out('dimension sizes over the sample (min, median, max):')
    for k, v in dims.items():
        out(f'    {k}: {min(v)}, {int(np.median(v))}, {max(v)}   ({len(set(v))} different sizes)')
    if scal:
        out('single numbers stored with each run (min, median, max, number of different values):')
        for k, v in scal.items():
            v = np.array(v, float)
            out(f'    {k}: {np.nanmin(v):.6g}, {np.nanmedian(v):.6g}, {np.nanmax(v):.6g}   ({len(np.unique(v[np.isfinite(v)]))})')
    if texts:
        out('text attributes (up to 4 different values):')
        for k, v in texts.items():
            out(f'    {k}: {len(v)} different, e.g. ' + ' | '.join(sorted(v)[:4]))
    for line in failed[:15]:
        out('    FAILED ' + line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--out', default=os.path.join(os.path.expanduser('~'), 'funwave_nc_report.txt'))
    ap.add_argument('--headers', type=int, default=150, help='number of files whose header is read for the survey')
    a = ap.parse_args()
    warnings.simplefilter('ignore')                 # all-missing columns only give 'nan' in the report
    root = os.path.abspath(a.folder)
    if os.path.abspath(a.out).startswith(root + os.sep):
        sys.exit('choose --out outside the folder being read, so that nothing in it changes')
    files = []
    for folder, _, names in os.walk(root):
        for nm in names:
            if nm.lower().endswith(('.nc', '.nc4', '.cdf')):
                p = os.path.join(folder, nm)
                files.append((p, os.path.getsize(p)))
    if not files:
        sys.exit(f'no NetCDF file under {root}')
    files.sort()
    rep = []
    out = rep.append
    out(f'NetCDF files under {root}')
    out(time.strftime('written %Y-%m-%d %H:%M:%S') + f' by inspect_funwave_nc.py, netCDF4 {netCDF4.__version__}, numpy {np.__version__}')

    out('\n== 1. File sizes ==')
    edges = [0, 1e6, 10e6, 50e6, 100e6, 200e6, 1e18]
    labels = ['under 1 MB', '1 to 10 MB', '10 to 50 MB', '50 to 100 MB', '100 to 200 MB', 'over 200 MB']
    by_folder = collections.defaultdict(list)
    for p, s in files:
        by_folder[os.path.dirname(p)].append(s)
    for folder in sorted(by_folder):
        s = np.array(by_folder[folder], float)
        counts = np.histogram(s, edges)[0]
        out(f'{folder}: {s.size} files, {human(s.sum())}; smallest {human(s.min())}, median {human(np.median(s))}, largest {human(s.max())}')
        out('    ' + '; '.join(f'{lab}: {c}' for lab, c in zip(labels, counts)))
    tiny = [(p, s) for p, s in files if s < 1e6]
    if tiny:
        out(f'{len(tiny)} files under 1 MB, for example: ' + ', '.join(os.path.relpath(p, root) for p, _ in tiny[:8]))

    normal = [(p, s) for p, s in files if s >= 1e6] or files
    med = float(np.median([s for _, s in normal]))
    typical = min(normal, key=lambda ps: abs(ps[1] - med))
    chosen = [('typical', typical), ('smallest', min(files, key=lambda ps: ps[1])), ('largest', max(files, key=lambda ps: ps[1]))]
    out('\n== 2. Headers ==')
    for label, (p, s) in chosen:
        out(f'--- {label}: {p} ({human(s)}) ---')
        try:
            with netCDF4.Dataset(p, 'r') as ds:
                out(f'    format {ds.data_model}')
                header(ds, out)
        except Exception as err:
            out(f'    could not be opened: {type(err).__name__}: {str(err)[:150]}')

    out(f'\n== 3. Values in the typical file {typical[0]} ==')
    print('reading the values of one typical file ...', file=sys.stderr, flush=True)
    try:
        with netCDF4.Dataset(typical[0], 'r') as ds:
            values(ds, out)
    except Exception as err:
        out(f'    could not be read: {type(err).__name__}: {str(err)[:150]}')

    out(f'\n== 4. Headers of a sample of files ==')
    print('reading the headers of a sample of files ...', file=sys.stderr, flush=True)
    survey(files, a.headers, out)

    with open(a.out, 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    print(f'report written to {a.out} ({len(rep)} lines). Upload it, or paste the output of: cat {a.out}')


if __name__ == '__main__':
    main()
