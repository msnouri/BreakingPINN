"""Inspect the raw Duck 2016 lidar files shared by R. Carini.

Lists every zip in a folder, the files inside each one, and the variables
(names, types, shapes, a few values) in one .mat file per zip. Nothing is
unpacked to disk except one sample .mat per zip, in a temporary folder.

Usage:
    python inspect_carini_raw.py /home/cedric/B_value/Roxanne > carini_raw_report.txt 2>&1
"""
import io
import os
import sys
import zipfile
import tempfile

import numpy as np

MAX_DEPTH = 4
MAX_FIELDS = 40


def fmt_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def describe_array(a):
    a = np.asarray(a)
    s = f"{a.dtype} {a.shape}"
    if a.dtype.kind in "fiu" and a.size:
        f = a.astype(float).ravel()
        fin = f[np.isfinite(f)]
        s += f"  nan={f.size - fin.size}"
        if fin.size:
            s += f"  min={fin.min():.4g} max={fin.max():.4g}"
            s += f"  first={np.array2string(f[:6], precision=4)}"
    elif a.dtype.kind in "US" and a.size:
        s += f"  value={str(a.ravel()[0])[:80]!r}"
    return s


def walk_scipy(obj, name, depth, out):
    pad = "  " * depth
    if depth > MAX_DEPTH:
        out.append(f"{pad}{name}: ...")
        return
    if hasattr(obj, "_fieldnames"):  # mat_struct
        out.append(f"{pad}{name}: struct fields={obj._fieldnames}")
        for f in obj._fieldnames[:MAX_FIELDS]:
            walk_scipy(getattr(obj, f), f, depth + 1, out)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        out.append(f"{pad}{name}: cell/struct array {obj.shape}")
        if obj.size:
            walk_scipy(obj.ravel()[0], f"{name}[0]", depth + 1, out)
            if obj.size > 1:
                walk_scipy(obj.ravel()[-1], f"{name}[-1]", depth + 1, out)
    else:
        out.append(f"{pad}{name}: {describe_array(obj)}")


def walk_h5(g, depth, out):
    import h5py
    pad = "  " * depth
    for k in list(g.keys())[:MAX_FIELDS]:
        if k == "#refs#":
            continue
        v = g[k]
        if isinstance(v, h5py.Group):
            out.append(f"{pad}{k}: group fields={list(v.keys())[:MAX_FIELDS]}")
            if depth < MAX_DEPTH:
                walk_h5(v, depth + 1, out)
        else:
            mcls = v.attrs.get("MATLAB_class", b"").decode(errors="ignore")
            if v.dtype.kind == "O":
                out.append(f"{pad}{k}: refs {v.shape} class={mcls}")
                try:
                    r = v[()].ravel()[0]
                    d = g.file[r]
                    out.append(f"{pad}  [0] -> {d.dtype if hasattr(d, 'dtype') else 'group'} "
                               f"{getattr(d, 'shape', '')}")
                    if hasattr(d, "shape") and d.dtype.kind in "fiu":
                        out.append(f"{pad}  [0] {describe_array(d[()])}")
                except Exception as e:
                    out.append(f"{pad}  (could not follow ref: {e})")
            else:
                data = v[()] if v.size < 5e7 else v[tuple(slice(0, 6) for _ in v.shape)]
                out.append(f"{pad}{k}: class={mcls} {describe_array(data)} (full shape {v.shape})")


def describe_mat(path):
    out = []
    try:
        from scipy.io import loadmat, whosmat
        out.append("whosmat: " + str(whosmat(path)))
        d = loadmat(path, struct_as_record=False, squeeze_me=True)
        for k, v in d.items():
            if not k.startswith("__"):
                walk_scipy(v, k, 1, out)
    except NotImplementedError:
        import h5py
        out.append("MATLAB v7.3 (HDF5) file")
        with h5py.File(path, "r") as f:
            walk_h5(f, 1, out)
    except Exception as e:
        out.append(f"could not read: {e!r}")
    return out


def main(folder):
    files = sorted(os.listdir(folder))
    print(f"Folder: {folder}\n")
    for f in files:
        p = os.path.join(folder, f)
        if os.path.isfile(p):
            print(f"  {f:60s} {fmt_size(os.path.getsize(p))}")
    print()

    for f in files:
        p = os.path.join(folder, f)
        low = f.lower()
        if low.endswith((".txt", ".csv", ".log", ".md")):
            print(f"===== {f} (first 80 lines) =====")
            with open(p, errors="ignore") as fh:
                for i, line in enumerate(fh):
                    if i >= 80:
                        break
                    print("  " + line.rstrip())
            print()
        elif not low.endswith(".zip"):
            continue
        else:
            print(f"===== {f} =====")
            try:
                z = zipfile.ZipFile(p)
            except Exception as e:
                print(f"  not a readable zip: {e!r}\n")
                continue
            infos = [i for i in z.infolist() if not i.is_dir()]
            total = sum(i.file_size for i in infos)
            print(f"  {len(infos)} files, {fmt_size(total)} unzipped")
            for i in infos[:15]:
                print(f"    {i.filename:70s} {fmt_size(i.file_size)}")
            if len(infos) > 15:
                print(f"    ... ({len(infos) - 15} more)")
                for i in infos[-3:]:
                    print(f"    {i.filename:70s} {fmt_size(i.file_size)}")
            # one sample .mat per zip (smallest, to keep it quick)
            mats = [i for i in infos if i.filename.lower().endswith(".mat")]
            if mats:
                sample = min(mats, key=lambda i: i.file_size)
                print(f"\n  sample: {sample.filename} ({fmt_size(sample.file_size)})")
                with tempfile.TemporaryDirectory() as td:
                    sp = z.extract(sample, td)
                    for line in describe_mat(sp):
                        print("  " + line)
            # also print any text files inside the zip
            for i in infos:
                if i.filename.lower().endswith((".txt", ".log", ".csv", ".m")) and i.file_size < 200000:
                    print(f"\n  --- {i.filename} (first 40 lines) ---")
                    txt = z.read(i).decode(errors="ignore").splitlines()
                    for line in txt[:40]:
                        print("    " + line)
            print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
