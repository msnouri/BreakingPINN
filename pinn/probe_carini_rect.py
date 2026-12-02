"""Read the variables of one rect_*.mat file one at a time.

scipy's loadmat stops at the first variable it cannot parse (for example a
MATLAB object such as datetime or table). This script reads the variable
headers directly and tries each variable on its own, so the rest of the file
is still reported.

Usage (path to a zip, plus the name of the .mat inside it, or a bare .mat):
    python probe_carini_rect.py ZIP rectifiedLidarAgain/rect_20161107T234046.mat
    python probe_carini_rect.py rect_20161107T234046.mat
"""
import os
import sys
import zipfile
import tempfile

import numpy as np

MCLASS = {1: "cell", 2: "struct", 3: "object", 4: "char", 5: "sparse",
          6: "double", 7: "single", 8: "int8", 9: "uint8", 10: "int16",
          11: "uint16", 12: "int32", 13: "uint32", 14: "int64", 15: "uint64",
          16: "function", 17: "opaque (MATLAB class object)"}


def summary(a):
    a = np.asarray(a)
    s = f"{a.dtype} {a.shape}"
    if a.dtype.kind in "fiu" and a.size:
        f = a.astype(float).ravel()
        fin = f[np.isfinite(f)]
        s += f"  nan={f.size - fin.size}"
        if fin.size:
            s += f"  min={fin.min():.5g} max={fin.max():.5g}"
            s += f"  first={np.array2string(f[:8], precision=5)}"
            if a.ndim == 2 and min(a.shape) > 1:
                row = a[0].astype(float)
                rf = row[np.isfinite(row)]
                s += f"\n        row0: n_finite={rf.size} of {row.size}"
                if rf.size > 2:
                    d = np.diff(rf)
                    s += f"  diff min={d.min():.4g} median={np.median(d):.4g} max={d.max():.4g}"
    elif a.dtype.kind in "US" and a.size:
        s += f"  value={str(a.ravel()[0])[:100]!r}"
    return s


def walk(obj, name, depth=1):
    pad = "  " * depth
    if depth > 5:
        print(f"{pad}{name}: ...")
        return
    if hasattr(obj, "_fieldnames"):
        print(f"{pad}{name}: struct fields={obj._fieldnames}")
        for f in obj._fieldnames[:50]:
            walk(getattr(obj, f), f, depth + 1)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        print(f"{pad}{name}: cell/struct array {obj.shape}")
        if obj.size:
            walk(obj.ravel()[0], f"{name}[0]", depth + 1)
            if obj.size > 1:
                walk(obj.ravel()[-1], f"{name}[-1]", depth + 1)
    else:
        print(f"{pad}{name}: {summary(obj)}")


def probe_v5(path):
    from scipy.io.matlab._mio5 import MatFile5Reader
    with open(path, "rb") as fh:
        r = MatFile5Reader(fh, struct_as_record=False, squeeze_me=True,
                           verify_compressed_data_integrity=False)
        fh.seek(0)
        r.initialize_read()
        r.read_file_header()
        while not r.end_of_stream():
            hdr, next_pos = r.read_var_header()
            name = hdr.name.decode("latin1") if hdr.name else "(no name)"
            cls = MCLASS.get(hdr.mclass, hdr.mclass)
            print(f"\n  VAR {name}  class={cls}  dims={tuple(hdr.dims) if hdr.dims is not None else None}")
            try:
                data = r.read_var_array(hdr, process=True)
                walk(data, name)
            except Exception as e:
                print(f"    could not read this variable: {e!r}")
            fh.seek(next_pos)


def probe_h5(path):
    import h5py

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            mcls = obj.attrs.get("MATLAB_class", b"").decode(errors="ignore")
            line = f"  {name}: class={mcls} shape={obj.shape} dtype={obj.dtype}"
            if obj.dtype.kind in "fiu" and 0 < obj.size < 5e7:
                line += "\n    " + summary(obj[()])
            print(line)
        else:
            print(f"  {name}/  (group)")

    with h5py.File(path, "r") as f:
        f.visititems(visit)


def main():
    args = sys.argv[1:]
    with tempfile.TemporaryDirectory() as td:
        if args[0].lower().endswith(".zip"):
            z = zipfile.ZipFile(args[0])
            path = z.extract(args[1], td)
        else:
            path = args[0]
        with open(path, "rb") as fh:
            head = fh.read(128)
        print("File:", os.path.basename(path), f"{os.path.getsize(path)/2**20:.1f} MB")
        print("Header:", head[:116].decode("latin1", errors="replace").strip())
        if head[:8] == b"\x89HDF\r\n\x1a\n" or b"MATLAB 7.3" in head:
            print("Format: MATLAB v7.3 (HDF5)")
            probe_h5(path)
        else:
            print("Format: MATLAB v5/v7")
            probe_v5(path)


if __name__ == "__main__":
    main()
