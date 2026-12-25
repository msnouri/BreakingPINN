#!/usr/bin/env python3
"""Inventory of a folder of FUNWAVE-TVD runs, or of data derived from them.

    python3 inspect_funwave_data.py /media/msnouri/Expansion/Ryan

Reads the folder without changing anything in it and writes funwave_inventory.txt in the home
folder (or --out): the size and number of files, the folder tree with repeated names collapsed,
the kinds of files, the FUNWAVE input files, notes and scripts, and what a few sample files of
each kind hold (shape and type of the arrays, or the first lines of text). It needs only
Python 3. h5py, netCDF4, scipy and pyarrow are used when they are installed. Pickle files are
listed but never opened. Ctrl-C stops the walk and the report is written from what was seen.
"""
import argparse
import ast
import collections
import gzip
import heapq
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import zipfile

PICKLES = ('.pkl', '.pickle', '.joblib', '.pt', '.pth', '.sav', '.rds', '.rda', '.rdata')
NOTES = ('.md', '.rst', '.py', '.m', '.sh', '.slurm', '.qs', '.sbatch', '.ipynb', '.yml', '.yaml', '.json',
         '.jl', '.r', '.f90', '.cfg', '.ini', '.toml')
SCRIPT_WORDS = ('post', 'process', 'stat', 'read', 'load', 'gen', 'make', 'run', 'submit', 'skew', 'asym', 'spec')


def human(n):
    n = float(n)
    for unit in ('B', 'kB', 'MB', 'GB', 'TB'):
        if n < 1000 or unit == 'TB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1000.0


def pattern(name):
    """File or folder name with every run of digits replaced by #."""
    return re.sub(r'\d+', '#', name)


def kind(name):
    low = name.lower()
    for double in ('.tar.gz', '.tar.bz2', '.tar.xz'):
        if low.endswith(double):
            return double
    ext = os.path.splitext(low)[1]
    if ext and not ext[1:].isdigit() and len(ext) <= 9:
        return ext
    return pattern(name) + '  (no extension)'


class Dir(object):
    __slots__ = ('path', 'depth', 'nfiles', 'bytes', 'tfiles', 'tbytes', 'subdirs', 'pats', 'links')

    def __init__(self, path, depth):
        self.path, self.depth = path, depth
        self.nfiles = self.bytes = self.tfiles = self.tbytes = self.links = 0
        self.subdirs, self.pats = [], {}


def walk(root, max_entries):
    dirs, order, kinds, errors = {}, [], {}, []
    inputs, input_dirs, notes, biggest = [], {}, [], []
    n_inputs = 0
    stack, n, stopped = [(root, 0)], 0, ''
    rng = random.Random(1)
    t0 = time.time()
    try:
        while stack:
            path, depth = stack.pop()
            d = Dir(path, depth)
            dirs[path] = d
            order.append(path)
            try:
                it = os.scandir(path)
            except OSError as err:
                errors.append(f'{path}: {err}')
                continue
            with it:
                for e in it:
                    n += 1
                    try:
                        if e.is_symlink():
                            d.links += 1
                            continue
                        if e.is_dir(follow_symlinks=False):
                            d.subdirs.append(e.name)
                            stack.append((e.path, depth + 1))
                            continue
                        size = e.stat(follow_symlinks=False).st_size
                    except OSError as err:
                        errors.append(f'{e.path}: {err}')
                        continue
                    d.nfiles += 1
                    d.bytes += size
                    p = pattern(e.name)
                    rec = d.pats.get(p)
                    if rec is None:
                        d.pats[p] = [1, size, e.name, size, size]
                    else:
                        rec[0] += 1
                        rec[1] += size
                        rec[3], rec[4] = min(rec[3], size), max(rec[4], size)
                    k = kind(e.name)
                    if k not in kinds and len(kinds) >= 400:
                        k = '(other kinds)'
                    kr = kinds.setdefault(k, [0, 0, []])
                    kr[0] += 1
                    kr[1] += size
                    if len(kr[2]) < 3:
                        kr[2].append((e.path, size))
                    else:
                        j = rng.randrange(kr[0])
                        if j < 3:
                            kr[2][j] = (e.path, size)
                    low = e.name.lower()
                    if 'input' in low and size < 300000 and not low.endswith(PICKLES):
                        n_inputs += 1
                        input_dirs.setdefault(path, e.path)
                        if len(inputs) < 4000:
                            inputs.append(e.path)
                    if depth <= 3 and size < 400000 and len(notes) < 400 and (
                            low.endswith(NOTES) or low.startswith(('readme', 'notes', 'makefile', 'about'))):
                        notes.append((e.path, size))
                    if len(biggest) < 15:
                        heapq.heappush(biggest, (size, e.path))
                    elif size > biggest[0][0]:
                        heapq.heapreplace(biggest, (size, e.path))
                    if n % 200000 == 0:
                        print(f'  ... {n:,} entries, {human(sum(x.bytes for x in dirs.values()))}, '
                              f'{time.time() - t0:.0f} s', file=sys.stderr, flush=True)
                    if n >= max_entries:
                        raise OverflowError
    except KeyboardInterrupt:
        stopped = 'stopped with Ctrl-C'
    except OverflowError:
        stopped = f'stopped at {max_entries:,} entries (--max-entries)'
    for path in reversed(order):                       # totals of every subtree
        d = dirs[path]
        d.tfiles += d.nfiles
        d.tbytes += d.bytes
        parent = os.path.dirname(path)
        if path != root and parent in dirs:
            dirs[parent].tfiles += d.tfiles
            dirs[parent].tbytes += d.tbytes
    return dict(dirs=dirs, kinds=kinds, errors=errors, inputs=inputs, n_inputs=n_inputs, input_dirs=input_dirs,
                notes=notes, biggest=sorted(biggest, reverse=True), stopped=stopped, entries=n, seconds=time.time() - t0)


def tree(dirs, root, max_depth, max_lines):
    lines = []

    def show(path, indent):
        d = dirs[path]
        pats = sorted(d.pats.items(), key=lambda kv: -kv[1][1])
        for p, (c, b, example, lo, hi) in pats[:8]:
            if len(lines) >= max_lines:
                return
            each = human(lo) if lo == hi else f'{human(lo)} to {human(hi)}'
            lines.append(f'{indent}- {example if c == 1 else p}   x{c}   {each} each, {human(b)} in all')
        if len(pats) > 8:
            lines.append(f'{indent}- ... and {len(pats) - 8} more name patterns')
        if d.links:
            lines.append(f'{indent}- {d.links} links (not followed)')
        if not d.subdirs:
            return
        if d.depth >= max_depth:
            lines.append(f'{indent}({len(d.subdirs)} folders below, not shown)')
            return
        groups = collections.OrderedDict()
        for name in sorted(d.subdirs):
            groups.setdefault(pattern(name), []).append(name)
        for p, names in groups.items():
            chosen = names
            if len(names) > 3:
                known = [dirs[os.path.join(path, x)] for x in names if os.path.join(path, x) in dirs]
                lines.append(f'{indent}[{len(names)} folders named like {p}/ : {human(sum(x.tbytes for x in known))} and '
                             f'{sum(x.tfiles for x in known):,} files in all. First, middle and last shown]')
                chosen = [names[0], names[len(names) // 2], names[-1]]
            for name in chosen:
                sub = os.path.join(path, name)
                if sub not in dirs or len(lines) >= max_lines:
                    continue
                lines.append(f'{indent}{name}/   {human(dirs[sub].tbytes)}, {dirs[sub].tfiles:,} files')
                show(sub, indent + '    ')

    lines.append(f'{root}/   {human(dirs[root].tbytes)}, {dirs[root].tfiles:,} files')
    show(root, '    ')
    if len(lines) >= max_lines:
        lines.append(f'(tree cut at {max_lines} lines)')
    return lines


def looks_text(b):
    if not b:
        return True
    if b'\x00' in b:
        return False
    s = b.decode('utf-8', 'replace')
    ok = sum(ch.isprintable() or ch in '\r\n\t' for ch in s)
    return ok / float(len(s)) > 0.95 and s.count('\ufffd') < 0.02 * len(s)


def is_number(tok):
    try:
        float(tok.replace('D', 'E').replace('d', 'e'))
        return True
    except ValueError:
        return False


def npy_header(fh):
    if fh.read(6) != b'\x93NUMPY':
        return None
    major = fh.read(2)[0]
    hlen = struct.unpack('<H', fh.read(2))[0] if major == 1 else struct.unpack('<I', fh.read(4))[0]
    d = ast.literal_eval(fh.read(hlen).decode('latin-1'))
    return f"array, shape {d.get('shape')}, type {d.get('descr')}"


def funwave_grid(path, input_dirs):
    """(Mglob, Nglob) from an input file in the folder of path or up to two folders above it."""
    folder = os.path.dirname(path)
    for _ in range(3):
        f = input_dirs.get(folder)
        if f:
            try:
                text = open(f, 'r', errors='replace').read(200000)
                m = re.search(r'^\s*Mglob\s*=\s*(\d+)', text, re.M | re.I)
                n = re.search(r'^\s*Nglob\s*=\s*(\d+)', text, re.M | re.I)
                if m and n:
                    return int(m.group(1)), int(n.group(1))
            except OSError:
                pass
        folder = os.path.dirname(folder)
    return None


def describe_text(path, size, head, out):
    lines = head.decode('utf-8', 'replace').splitlines()
    if len(head) == 65536 and len(lines) > 1:
        lines = lines[:-1]                                  # the last line of the piece read may be cut
    for ln in lines[:3]:
        out('        | ' + ln[:170] + (' ...' if len(ln) > 170 else ''))
    rows = [ln.replace(',', ' ').split() for ln in lines if ln.strip()]
    numeric = [r for r in rows if r and all(is_number(t) for t in r)]
    if size <= 40e6:
        with open(path, 'rb') as fh:
            nl = sum(chunk.count(b'\n') for chunk in iter(lambda: fh.read(1 << 20), b''))
        count = f'{nl:,} lines'
    else:
        mean = max(1.0, sum(len(ln) + 1 for ln in lines) / float(max(1, len(lines))))
        count = f'about {size / mean:,.0f} lines'
    if rows and len(numeric) >= max(1, len(rows) - 2):
        cols = collections.Counter(len(r) for r in numeric).most_common(1)[0][0]
        msg = f'        text table of numbers: {count}, {cols} numbers per line'
        firsts = [float(r[0].replace('D', 'E').replace('d', 'e')) for r in numeric[:6] if len(r) == cols]
        if cols >= 2 and cols <= 12 and len(firsts) >= 3:
            steps = [b - a for a, b in zip(firsts[:-1], firsts[1:])]
            msg += f'; first column starts {firsts[0]:g}, {firsts[1]:g}, {firsts[2]:g} (step {steps[0]:g})'
        out(msg)
    else:
        out(f'        text: {count}')


def describe_binary(path, size, head, out, grid):
    out(f"        binary. First bytes {head[:16].hex()}. Size {size:,} bytes = {size / 4.0:,.2f} x 4 = {size / 8.0:,.2f} x 8")
    if len(head) >= 32:
        f4, f8 = struct.unpack('<8f', head[:32]), struct.unpack('<4d', head[:32])
        out('        read as 4-byte reals: ' + ', '.join(f'{v:.4g}' for v in f4[:6]))
        out('        read as 8-byte reals: ' + ', '.join(f'{v:.4g}' for v in f8))
    if grid:
        m, n = grid
        for nbytes, name in ((4, 'single'), (8, 'double')):
            if size == m * n * nbytes:
                out(f'        size equals Mglob x Nglob = {m} x {n} values in {name} precision')
            elif size == m * n * nbytes + 8 or size == n * (m * nbytes + 8):
                out(f'        size equals Mglob x Nglob = {m} x {n} values in {name} precision plus Fortran record marks')


def describe_hdf5(path, out):
    try:
        import h5py
    except ImportError:
        try:                                              # NetCDF4 files are HDF5 files: the netCDF4 library reads them
            import netCDF4
            with netCDF4.Dataset(path, 'r') as ds:
                out('        NetCDF4 file. Dimensions: ' + ', '.join(f'{k} = {len(v)}' for k, v in ds.dimensions.items()))
                for name, v in list(ds.variables.items())[:80]:
                    out(f"          {name}({', '.join(v.dimensions)})   shape {v.shape}   {v.dtype}")
                for k in ds.ncattrs()[:20]:
                    out(f'          attribute {k} = {str(ds.getncattr(k))[:80]}')
                if ds.groups:
                    out('          groups: ' + ', '.join(list(ds.groups)[:20]))
            return
        except ImportError:
            pass
        except Exception as err:
            out(f'        not readable with netCDF4: {type(err).__name__}: {str(err)[:100]}')
        tool = shutil.which('h5ls')
        if tool:
            res = subprocess.run([tool, '-r', path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            out('        HDF5 file, listed with h5ls (first 80 lines):')
            for line in res.stdout.decode('utf-8', 'replace').splitlines()[:80]:
                out('          ' + line[:150])
        else:
            out('        HDF5 file. Install h5py to see inside (pip install h5py) and run again')
        return
    items = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            items.append(f'{name}   shape {obj.shape}   {obj.dtype}')
        else:
            items.append(f'{name}/   group of {len(obj)}')
        return True if len(items) >= 80 else None

    with h5py.File(path, 'r') as f:
        f.visititems(visit)
        attrs = [f'{k} = {str(v)[:80]}' for k, v in list(f.attrs.items())[:20]]
    out('        HDF5 file' + (', first 80 entries:' if len(items) >= 80 else ':'))
    for line in items:
        out('          ' + line)
    for line in attrs:
        out('          attribute ' + line)


def describe_netcdf3(path, out):
    try:
        from scipy.io import netcdf_file
    except ImportError:
        tool = shutil.which('ncdump')
        if tool:
            res = subprocess.run([tool, '-h', path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            out('        NetCDF classic file, header from ncdump:')
            for line in res.stdout.decode('utf-8', 'replace').splitlines()[:80]:
                out('          ' + line[:150])
        else:
            out('        NetCDF classic file. Install scipy or netCDF4 to see inside')
        return
    with netcdf_file(path, 'r', mmap=False) as f:
        out('        NetCDF classic file. Dimensions: ' + ', '.join(f'{k} = {v}' for k, v in f.dimensions.items()))
        for name, v in list(f.variables.items())[:80]:
            out(f'          {name}{v.dimensions}   shape {v.shape}   {v.typecode()}')


def list_tar(path, mode, out):
    names = []
    with tarfile.open(path, mode) as tf:
        for i, m in enumerate(tf):
            if i >= 30:
                break
            names.append(f'{m.name}{"/" if m.isdir() else ""}   {human(m.size)}')
    out(f'        tar archive, first {len(names)} members:')
    for line in names:
        out('          ' + line)


def describe(path, size, out, input_dirs):
    low = path.lower()
    out(f'      {path}   ({human(size)})')
    if low.endswith(PICKLES):
        out('        pickle or saved model: not opened')
        return
    try:
        with open(path, 'rb') as fh:
            head = fh.read(65536)
        if head[:6] == b'\x93NUMPY':
            with open(path, 'rb') as fh:
                out('        numpy file: ' + str(npy_header(fh)))
        elif head[:4] == b'PK\x03\x04':
            with zipfile.ZipFile(path) as zf:
                infos = zf.infolist()
                out(f'        zip archive of {len(infos)} members' + (', first 40:' if len(infos) > 40 else ':'))
                for info in infos[:40]:
                    extra = ''
                    if info.filename.endswith('.npy'):
                        with zf.open(info) as m:
                            extra = '   ' + str(npy_header(m))
                    out(f'          {info.filename}   {human(info.file_size)}{extra}')
        elif head[:8] == b'\x89HDF\r\n\x1a\n' or head[:10] == b'MATLAB 7.3' or head[512:520] == b'\x89HDF\r\n\x1a\n':
            describe_hdf5(path, out)
        elif head[:3] == b'CDF' and head[3:4] in (b'\x01', b'\x02', b'\x05'):
            describe_netcdf3(path, out)
        elif head[:19] == b'MATLAB 5.0 MAT-file':
            try:
                from scipy.io import whosmat
                out('        MATLAB v5 file:')
                for name, shape, cls in whosmat(path)[:80]:
                    out(f'          {name}   shape {shape}   {cls}')
            except ImportError:
                out('        MATLAB v5 file. Install scipy to see inside')
        elif head[:4] == b'PAR1':
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(path)
                out(f'        Parquet file: {pf.metadata.num_rows:,} rows, {pf.metadata.num_columns} columns')
                for fld in list(pf.schema_arrow)[:60]:
                    out(f'          {fld.name}   {fld.type}')
            except ImportError:
                out('        Parquet file. Install pyarrow to see inside')
        elif head[:2] == b'\x1f\x8b':
            if low.endswith(('.tar.gz', '.tgz')):
                list_tar(path, 'r|gz', out)
            else:
                with gzip.open(path, 'rb') as g:
                    inner = g.read(65536)
                out('        gzip file holding ' + ('text:' if looks_text(inner) else 'binary data'))
                if looks_text(inner):
                    for ln in inner.decode('utf-8', 'replace').splitlines()[:3]:
                        out('        | ' + ln[:170])
        elif low.endswith(('.tar.bz2', '.tar.xz')):
            list_tar(path, 'r|' + low.rsplit('.', 1)[1], out)
        elif head[257:262] == b'ustar':
            list_tar(path, 'r|', out)
        elif looks_text(head[:8192]):
            describe_text(path, size, head, out)
        else:
            describe_binary(path, size, head, out, funwave_grid(path, input_dirs))
    except Exception as err:                                # one unreadable file must not stop the report
        out(f'        could not be read: {type(err).__name__}: {str(err)[:150]}')


def mount_of(root):
    best = None
    try:
        real = os.path.realpath(root)
        for line in open('/proc/mounts'):
            dev, mnt, fstype, opts = line.split()[:4]
            mnt = mnt.replace('\\040', ' ')
            if (real == mnt or real.startswith(mnt.rstrip('/') + '/')) and (best is None or len(mnt) > len(best[1])):
                best = (dev, mnt, fstype, opts.split(',')[0])
    except (OSError, ValueError):
        pass
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--out', default=os.path.join(os.path.expanduser('~'), 'funwave_inventory.txt'))
    ap.add_argument('--depth', type=int, default=4, help='depth of the folder tree in the report')
    ap.add_argument('--max-entries', type=int, default=20000000)
    a = ap.parse_args()
    root = os.path.abspath(a.folder)
    if not os.path.isdir(root):
        sys.exit(f'{root} is not a folder')
    if os.path.abspath(a.out).startswith(root + os.sep):
        sys.exit('choose --out outside the folder being read, so that nothing in it changes')
    print(f'reading {root} (Ctrl-C stops the walk and writes the report so far)', file=sys.stderr)
    w = walk(root, a.max_entries)
    dirs, kinds = w['dirs'], w['kinds']
    rep = []
    out = rep.append

    out(f'Inventory of {root}')
    out(time.strftime('written %Y-%m-%d %H:%M:%S') + f' by inspect_funwave_data.py, Python {sys.version.split()[0]}')
    out(f"{dirs[root].tfiles:,} files in {len(dirs):,} folders, {human(dirs[root].tbytes)}; "
        f"{w['entries']:,} entries read in {w['seconds']:.0f} s" + (f"; WALK NOT COMPLETE: {w['stopped']}" if w['stopped'] else ''))
    mnt = mount_of(root)
    if mnt:
        try:
            st = os.statvfs(root)
            space = f', {human(st.f_bavail * st.f_frsize)} free of {human(st.f_blocks * st.f_frsize)}'
        except OSError:
            space = ''
        out(f'drive: {mnt[0]} mounted at {mnt[1]}, file system {mnt[2]} ({mnt[3]}){space}')
    for lib in ('numpy', 'scipy', 'h5py', 'netCDF4', 'pyarrow', 'torch'):
        try:
            mod = __import__(lib)
            rep.append(f'  {lib} {getattr(mod, "__version__", "")} is installed')
        except Exception:
            rep.append(f'  {lib} is not installed')

    out('\n== 1. Folder tree (names with numbers are grouped, # stands for a number) ==')
    rep.extend(tree(dirs, root, a.depth, 500))

    out('\n== 2. Kinds of files, largest first ==')
    out(f"{'files':>10s} {'size':>10s}   kind")
    for k, (c, b, _) in sorted(kinds.items(), key=lambda kv: -kv[1][1])[:60]:
        out(f'{c:10,d} {human(b):>10s}   {k}')
    if len(kinds) > 60:
        out(f'  ... and {len(kinds) - 60} more kinds')

    out('\n== 3. Largest files ==')
    for size, path in w['biggest']:
        out(f'{human(size):>10s}   {path}')
    out('\nFolders with the most files directly in them:')
    for d in sorted(dirs.values(), key=lambda x: -x.nfiles)[:8]:
        out(f'{d.nfiles:10,d}   {d.path}')

    out(f"\n== 4. FUNWAVE input files ({w['n_inputs']:,} files with 'input' in the name) ==")
    def input_lines(path):
        try:
            text = open(path, 'r', errors='replace').read(300000)
        except OSError:
            return None
        if 'mglob' not in text.lower():
            return None
        return [ln.rstrip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(('!', '#', '-'))]

    def settings(lines):
        return collections.OrderedDict((ln.split('=', 1)[0].strip(), ln.split('=', 1)[1].strip()) for ln in lines if '=' in ln)

    shown = 0
    ordered = sorted(w['inputs'])
    first = None
    for path in ordered:
        first = input_lines(path)
        if first is not None:
            shown = 1
            out(f'--- {path} (lines that are not comments) ---')
            for ln in first[:200]:
                out('    ' + ln[:130])
            if len(first) > 200:
                out(f'    ... {len(first) - 200} more lines')
            break
    for other in (ordered[len(ordered) // 2], ordered[-1]) if shown and len(ordered) > 1 else ():
        lines = input_lines(other)
        if lines is None or other == path:
            continue
        a_set, b_set = settings(first), settings(lines)
        diff = [f'{k} = {b_set.get(k, "(absent)")}   [first file: {a_set.get(k, "(absent)")}]'
                for k in list(b_set) + [k for k in a_set if k not in b_set] if a_set.get(k) != b_set.get(k)]
        out(f'--- {other}: {len(diff)} settings differ from the first file ---')
        for ln in diff[:60]:
            out('    ' + ln[:170])
    if not shown:
        out('none found with Mglob in it')
        for path in sorted(w['inputs'])[:10]:
            out('    ' + path)

    out(f"\n== 5. Notes and scripts in the top levels ({len(w['notes'])} files) ==")
    notes = sorted(w['notes'])
    for path, size in notes[:120]:
        out(f'{human(size):>10s}   {path}')

    def rank(item):
        low = os.path.basename(item[0]).lower()
        return (0 if low.startswith(('readme', 'notes', 'about')) else 1 if any(s in low for s in SCRIPT_WORDS) else 2,
                item[0].count(os.sep), low)
    budget = 420
    for path, size in sorted(notes, key=rank)[:9]:
        if budget <= 0 or path.lower().endswith(('.ipynb', '.json')):
            continue
        try:
            lines = open(path, 'r', errors='replace').read(60000).splitlines()
        except OSError:
            continue
        take = 60 if os.path.basename(path).lower().startswith(('readme', 'notes', 'about')) else 45
        out(f'--- first lines of {path} ---')
        for ln in lines[:take]:
            out('    ' + ln[:150])
        budget -= take

    out('\n== 6. What sample files hold (up to 3 files of each kind, 25 largest kinds) ==')
    for k, (c, b, samples) in sorted(kinds.items(), key=lambda kv: -kv[1][1])[:25]:
        out(f'\n  {k}: {c:,} files, {human(b)}')
        for path, size in sorted(samples):
            describe(path, size, out, w['input_dirs'])

    if w['errors']:
        out(f"\n== 7. Could not be read ({len(w['errors'])}) ==")
        rep.extend('    ' + e for e in w['errors'][:40])

    with open(a.out, 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    print('\n'.join(rep[:4]))
    print(f'\nreport written to {a.out} ({len(rep)} lines). Upload that file.')


if __name__ == '__main__':
    main()
