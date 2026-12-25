#!/usr/bin/env python3
"""Repeat stored FUNWAVE-TVD runs from their own settings, on the same grid or a finer one, with the velocity written out.

    python3 funwave_repeat.py funwave_inputs.npz exp2_tri_04454 --refine 4 --plot 0.05 --exe ./funwave_row --out runs

The inputs come from funwave_export_pinn.py (funwave_inputs.npz, one small file for many runs) or from a sample of
funwave_extract_sample.py. For each run the script writes input.txt, bathy.txt and spectra.txt into
<out>/<run>_x<refine>, starts the model there and leaves one binary file per field.

The grid is refined by a whole factor: the cells of the stored grid stay cells of the new one, the depth is
interpolated linearly between them, and everything else is unchanged.

The executable is FUNWAVE-TVD built with -DAB_OUTPUT (which writes the two second derivatives of the velocity
profile, Ax = (h u)_xx and Bx = u_xx) and with the output routine changed by ../funwave/funwave_one_row.patch, so that
the middle row of every field is appended to one file as 4-byte reals (<field>.bin). read_case() reads such a folder.
Energetic runs on finer grids also need ../funwave/funwave_viscous_step.patch, which shortens the time step while waves
break (see docs/funwave_b.md).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

SETTINGS = ('PeakPeriod', 'Xc_WK', 'Yc_WK', 'DEP_WK', 'Delta_WK', 'PERIODIC', 'DIFFUSION_SPONGE', 'FRICTION_SPONGE',
            'DIRECT_SPONGE', 'Sponge_west_width', 'Sponge_east_width', 'Sponge_south_width', 'Sponge_north_width',
            'Cd', 'CFL', 'FroudeCap', 'MinDepth', 'VISCOSITY_BREAKING', 'Cbrk1', 'Cbrk2')
INPUT_KEYS = ('x', 'depth', 'period', 'amp', 'phase')


def load_inputs(path):
    """{run label: {attrs, x, depth, period, amp, phase}} from an inputs file or from one sample."""
    z = np.load(path, allow_pickle=False)
    if 'labels' in z.files:
        out = {}
        for i, label in enumerate(z['labels'].tolist()):
            out[label] = dict(attrs=json.loads(str(z['attrs'][i])), **{k: z['%s_%d' % (k, i)] for k in INPUT_KEYS})
        return out
    label = os.path.splitext(os.path.basename(path))[0]
    label = label.split('-', 1)[1] if label.count('-') and len(label.split('-', 1)[0]) == 8 else label
    return {label: dict(attrs=json.loads(str(z['attrs'])), x=z['x_full'], depth=z['depth_full'], period=z['period'],
                        amp=z['amp'], phase=z['phase'])}


def save_inputs(path, inputs):
    """One small file with the inputs of many runs (the reverse of load_inputs)."""
    labels = sorted(inputs)
    data = dict(labels=np.array(labels), attrs=np.array([json.dumps(inputs[k]['attrs'], default=str) for k in labels]))
    for i, label in enumerate(labels):
        for k in INPUT_KEYS:
            data['%s_%d' % (k, i)] = np.asarray(inputs[label][k], 'f8')
    np.savez_compressed(path, **data)


def _fmt(v):
    """A value as FUNWAVE reads it: a real number always has a decimal point."""
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return 'T' if v else 'F'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    s = '%.10g' % float(v)
    return s if any(c in s for c in '.en') else s + '.0'


def write_case(folder, inp, refine=1, plot_intv=0.15, plot_start=0.0, extra=None):
    """input.txt, bathy.txt and spectra.txt for one run. Returns (dx, number of cells)."""
    a = inp['attrs']
    dx = float(a['DX']) / refine
    n0 = np.asarray(inp['depth']).size
    n = (n0 - 1) * refine + 1
    depth = np.interp(np.arange(n) / refine, np.arange(n0), np.asarray(inp['depth'], 'f8'))
    os.makedirs(os.path.join(folder, 'output'), exist_ok=True)
    row = ' '.join('%.6f' % v for v in depth)
    with open(os.path.join(folder, 'bathy.txt'), 'w') as fh:
        fh.write('\n'.join([row] * 3) + '\n')
    with open(os.path.join(folder, 'spectra.txt'), 'w') as fh:
        for p, am, ph in zip(inp['period'], inp['amp'], inp['phase']):
            fh.write('%.8f %.8f %.8f\n' % (p, am, ph))
    card = dict(TITLE='rerun', PX=1, PY=1, DEPTH_TYPE='DATA', DEPTH_FILE='bathy.txt', RESULT_FOLDER='output/', Mglob=n,
                Nglob=3, TOTAL_TIME=float('%.9g' % float(a['TOTAL_TIME'])), PLOT_INTV=float(plot_intv))
    if plot_start > 0:
        card['PLOT_START_TIME'] = float(plot_start)
    card.update(PLOT_INTV_STATION=0.1, SCREEN_INTV=25.0, DX=dx, DY=dx, WAVEMAKER='WK_TIME_SERIES',
                NumWaveComp=int(len(inp['period'])), WaveCompFile='spectra.txt')
    for k in SETTINGS:
        if k in a:
            v = a[k]
            card[k] = v if isinstance(v, str) else float('%.10g' % float(v))
    card.update(DEPTH_OUT='T', ETA='T', MASK='T', U='T', V='F', P='F', AGE='F', ROLLER='F', UNDERTOW='F', OUT_NU='T',
                NumberStations=0)
    card.update(extra or {})
    with open(os.path.join(folder, 'input.txt'), 'w') as fh:
        fh.writelines('%s = %s\n' % (k, _fmt(v)) for k, v in card.items())
    with open(os.path.join(folder, 'attrs.json'), 'w') as fh:
        json.dump(dict(a, DX=dx, DY=dx, Mglob=n, refine=refine), fh)
    return dx, n


def run_case(folder, exe):
    """Run the model in the folder. Returns the seconds it took."""
    for f in os.listdir(os.path.join(folder, 'output')):                # the model appends to its files
        os.remove(os.path.join(folder, 'output', f))
    t0 = time.time()
    with open(os.path.join(folder, 'stdout.txt'), 'w') as fh:
        rc = subprocess.call([os.path.abspath(exe), 'input.txt'], cwd=folder, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        raise RuntimeError('the model stopped with code %s, see %s' % (rc, os.path.join(folder, 'stdout.txt')))
    return time.time() - t0


def read_case(folder, i0=0):
    """Fields of a finished run as arrays (outputs, cells) that stay on the disk, from cell i0 on.

    Returns dict(attrs, t, x, depth, eta, mask, u, nubrk, Ax, Bx); a field that was not written is None."""
    with open(os.path.join(folder, 'attrs.json')) as fh:
        attrs = json.load(fh)
    n = int(attrs['Mglob'])
    out = os.path.join(folder, 'output')
    t = np.loadtxt(os.path.join(folder, 'time_dt.out'), ndmin=2)[:, 0]
    run = dict(attrs=attrs, x=(np.arange(n) * float(attrs['DX']))[i0:],
               depth=np.fromfile(os.path.join(out, 'dep.out'), 'f4')[:n].astype('f8')[i0:])
    nt = t.size
    for name in ('eta', 'mask', 'u', 'nubrk', 'Ax', 'Bx'):
        p = os.path.join(out, name + '.bin')
        if not os.path.exists(p):
            run[name] = None
            continue
        a = np.memmap(p, dtype='f4', mode='r')
        a = a[:a.size // n * n].reshape(-1, n)
        nt = min(nt, a.shape[0])
        run[name] = a[:, i0:]
    for name in ('eta', 'mask', 'u', 'nubrk', 'Ax', 'Bx'):
        if run[name] is not None:
            run[name] = run[name][:nt]
    run['t'] = t[:nt]
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', help='funwave_inputs.npz, or one sample .npz')
    ap.add_argument('runs', nargs='*', help='run labels (default: every run of the file)')
    ap.add_argument('--refine', type=int, default=1, help='grid finer by this whole factor')
    ap.add_argument('--plot', type=float, default=0.15, help='seconds between outputs')
    ap.add_argument('--start', type=float, default=0.0, help='first output time (s)')
    ap.add_argument('--exe', required=True, help='FUNWAVE-TVD built as described above')
    ap.add_argument('--out', default='funwave_repeats')
    a = ap.parse_args()
    inputs = load_inputs(a.inputs)
    for label in (a.runs or sorted(inputs)):
        if label not in inputs:
            sys.exit('%s is not in %s' % (label, a.inputs))
        folder = os.path.join(a.out, '%s_x%d' % (label, a.refine))
        dx, n = write_case(folder, inputs[label], a.refine, a.plot, a.start)
        print('%s: DX %.4f m, %d cells ...' % (label, dx, n), flush=True)
        print('   done in %.0f s -> %s' % (run_case(folder, a.exe), folder), flush=True)


if __name__ == '__main__':
    main()
