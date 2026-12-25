#!/usr/bin/env python3
"""Crests of stored FUNWAVE-TVD runs as test cases with a known answer for the PINN.

    python3 funwave_export_pinn.py /media/msnouri/Expansion/Ryan

From ten runs whose breaking is best resolved, the script takes three groups of crests: at random, crests with a model
onset (the first output with breaking viscosity on the front of the crest); for each of them a steep crest of the same
run that never gets the viscosity but reaches the same wave height over depth; and the crest with the largest B at its
model onset ("sharp"). It writes two files into ~/funwave_pinn:

    funwave_waves.npz    the surface in a window around each crest up to the onset, with the known crest velocity,
                         crest speed and B. This is the input of run_funwave_waves.py. The window is the one of the
                         field runs at Duck, 40 m and up to 5 s in 3.5 m of water, scaled to the depth under the crest
                         (lengths with the depth, times with its square root).
    funwave_inputs.npz   settings, depth and wavemaker components of the ten runs and of ten runs without any
                         breaking away from the shoreline, so that they can be repeated with funwave_repeat.py.

It only reads the folder of runs: nothing in it changes. Needs numpy, scipy and netCDF4. About 1 min per run.

The velocities of each crest, all from the stored surface (the runs did not store the velocity):
    u_pot    velocity at the crest of the irrotational flow with this surface and this volume flux (crest_potential.py).
             It is what a potential-flow network should return, at any steepness.
    u_model  velocity at the crest from the quadratic profile of FUNWAVE-TVD (trusted for moderate steepness only)
    u_alpha  the model's own velocity, at z = -0.531 h + 0.469 eta
    u_bar    depth-averaged velocity, from the volume balance alone
and
    dyn      how far the model's surface is from that of an exact potential flow: rms residual of the dynamic surface
             condition within one depth of the crest (m2/s2). FUNWAVE-TVD solves approximate equations and the network the
             exact ones, so the two can agree only as far as this misfit allows. The time step of the stored output (0.15 s)
             limits this measure: for exact steady waves it returns about 1% of g H at B = 0.56 and 4 to 5% at B = 0.75
             (0.03% and 0.5% with output at 20 Hz on a grid of a ninth of the depth).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crest_potential as cp                                             # noqa: E402
import funwave_b as fb                                                   # noqa: E402
import funwave_repeat as fr                                              # noqa: E402

# 30 or more model onsets and a median DX / depth of 0.35 or less at the onset, in the random sample of 300 runs
RESOLVED = ('exp2_tri_04454', 'junio2_tri_06107', 'junio2_tri_05525', 'exp2_tri_02688', 'junio2_tri_03016',
            'exp2_tri_00926', 'junio2_tri_08486', 'junio2_tri_09740', 'junio2_tri_04191', 'junio2_tri_08782')
# no model onset at all, spread over the range of wave height over grid size, and cheap to repeat on a finer grid
QUIET = ('junio2_tri_05660', 'junio_tri_04488', 'exp2_tri_03536', 'exp2_tri_02023', 'junio2_tri_09054',
         'exp2_tri_02363', 'junio2_tri_09184', 'junio_tri_04726', 'junio2_tri_04285', 'junio_tri_04825')
FIELD_DEPTH = 3.5                                                        # still-water depth of the lidar line at Duck (m)
CREST_COLUMNS = ('t', 'x', 'eta', 'H', 'C', 'u_pot', 'u_model', 'u_alpha', 'u_bar', 'nubrk', 'dyn')


def nc_path(root, label):
    folder, number = label.rsplit('_tri_', 1)
    return os.path.join(root, folder, 'nc_files', 'tri_%s.nc' % number)


def read_inputs_nc(path):
    """Settings, still-water depth and wavemaker components of one run."""
    import netCDF4
    with netCDF4.Dataset(path, 'r') as ds:
        attrs = {k: fb._plain(ds.getncattr(k)) for k in ds.ncattrs()}
        x = np.asarray(ds['X'][:], 'f8')
        z = np.asarray(np.ma.filled(ds['Z'][:], np.nan), 'f8')
        j = len(ds.dimensions['Y']) // 2
        out = dict(attrs=attrs, x=x, depth=z[:, j] if z.shape[0] == x.size else z[j, :])
        for k in ('period', 'amp', 'phase'):
            out[k] = np.asarray(ds[k][:], 'f8')
    return out


def choose(cols, waves, pairs, rng, min_depth=0.8, min_lead=2.5, tail=0.35, gamma_tol=0.06, depth_ratio=1.5, speed=(0.8, 1.3)):
    """Candidate pairs (onset crest, matched crest without onset), in random order.

    A crest without onset is taken at the output where its height over depth is largest, in water deeper than
    min_depth, as the steep non-breaking waves of the field test were. It is matched on height over depth.
    Crests that move much slower or faster than sqrt(g H) at that output are left out: they are bumps on another
    wave or two crests that merge."""
    def steady(w):
        cr = w['C_onset'] / np.sqrt(fb.GRAV * max(w['depth_onset'] + w['eta_c_onset'], 0.05))
        return speed[0] < cr < speed[1]

    on = [w for w in waves if w['breaks'] and not w['born_breaking'] and np.isfinite(w['B_onset'])
          and w['depth_onset'] >= min_depth and w['t_onset'] - w['t_first'] >= min_lead and steady(w)]
    rest = []
    order = np.argsort(cols['wave'], kind='stable')
    ws = cols['wave'][order]
    for w in waves:
        if w['breaks']:
            continue
        m = order[np.searchsorted(ws, w['wave']):np.searchsorted(ws, w['wave'], side='right')]
        m = m[np.argsort(cols['t'][m])]
        t, dep = cols['t'][m], cols['depth'][m]
        cr = cols['C'][m] / np.sqrt(fb.GRAV * np.maximum(cols['H'][m], 0.05))
        ok = np.isfinite(cols['B'][m]) & (dep >= min_depth) & (t - t[0] >= min_lead) & (t[-1] - t >= tail) & (cr > speed[0]) & (cr < speed[1])
        if not ok.any():
            continue
        g = np.where(ok, cols['height'][m] / np.maximum(dep, 0.05), -1.0)
        j = int(np.argmax(g))
        rest.append(dict(wave=w['wave'], t_ref=float(t[j]), gamma=float(g[j]), depth=float(dep[j]), height=float(cols['height'][m][j])))
    out, used = [], set()
    for i in rng.permutation(len(on)):
        w = on[i]
        a = dict(wave=w['wave'], t_ref=w['t_onset'], gamma=w['height_onset'] / w['depth_onset'], depth=w['depth_onset'], height=w['height_onset'])
        best = None
        for r in rest:
            if r['wave'] in used or not 1 / depth_ratio <= r['depth'] / a['depth'] <= depth_ratio:
                continue
            d = abs(r['gamma'] - a['gamma'])
            if d <= gamma_tol and (best is None or d < best[0]):
                best = (d, r)
        if best is None:
            continue
        used.add(best[1]['wave'])
        out.append((a, best[1]))
    return out


def cut_wave(run, track_t, track_x, t_ref, wk_end, length=40.0, ahead=8.0, lead_max=5.0, path_max=28.0, pad=0.45,
             min_lead=2.0, min_length=28.0, min_water=0.25, c_time=0.58):
    """The window of one crest: surface on the model's own cells and output times, flux, depth, and the crest quantities.

    The lengths and times of the window are for FIELD_DEPTH and are scaled to the depth under the crest at t_ref.
    Returns None when the window would leave the water or the crest was not followed for long enough."""
    a = run['attrs']
    t, x, h = run['t'], np.asarray(run['x'], 'f8'), np.asarray(run['depth'], 'f8')
    dx = float(a['DX'])
    mindep = min(float(a.get('MinDepth', 0.1)), float(a.get('MinDepthFrc', 0.1)))
    near = np.abs(track_t - t_ref) < 0.75
    if near.sum() < 4:
        return None
    c = float(np.polyfit(track_t[near], track_x[near], 1)[0])
    if not c > 0.5:
        return None
    x_ref = float(np.interp(t_ref, track_t, track_x))
    scale = float(np.interp(x_ref, x, h)) / FIELD_DEPTH
    if not scale > 0.1:
        return None
    root = scale ** 0.5
    length, ahead, path_max, min_length = length * scale, ahead * scale, path_max * scale, min_length * scale
    lead_max, pad, min_lead, c_time = lead_max * root, pad * root, min_lead * root, c_time * root
    lead = min(lead_max, max(0.5 * float(a['PeakPeriod']), 3.0 * root), path_max / c, t_ref - track_t[0])
    if lead < min_lead:
        return None
    k0, k1 = int(np.searchsorted(t, t_ref - lead - 1e-6)), int(np.searchsorted(t, min(t_ref + pad, track_t[-1]) + 1e-6))
    dt = float(np.median(np.diff(t[k0:k1])))
    half = max(2, int(round(c_time / dt)))
    q0, q1 = max(0, k0 - half - 4), min(t.size, k1 + half + 4)            # margin for the time derivative and the speed

    eta = np.asarray(run['eta'][q0:q1], 'f8')                            # all cells to the wall: the volume balance needs them
    wet = np.asarray(run['mask'][q0:q1]) > 0.5
    ts = np.asarray(t[q0:q1], 'f8')
    inside = slice(k0 - q0, k1 - q0)
    water = np.where(wet[inside], eta[inside] + h[None, :], 0.0).min(axis=0)
    dry = np.nonzero((water < min_water) & (x > x_ref - length))[0]
    x_wet = x[dry[0]] - dx if dry.size else x[-1]
    x_hi = min(x_ref + ahead + c * pad, x_wet)
    x_lo = max(x_hi - length, wk_end + 2 * dx)
    if x_hi - x_ref < 5.0 * scale or x_hi - x_lo < min_length:
        return None

    i_a = max(0, int(np.searchsorted(x, x_lo)) - 45)
    eta, wet, xs, hs = eta[:, i_a:], wet[:, i_a:], x[i_a:], h[i_a:]
    P = fb.face_flux(ts, eta, dx)
    u, _ = fb.invert_velocity(P, eta, hs, wet, dx, mindep)
    Ax, Bx = fb.profile_terms(u, hs, dx, mindep)
    us = fb.velocity_at(eta, u, Ax, Bx, eta, hs)
    xf = xs - 0.5 * dx                                                   # P is the flux through the left face of a cell
    n_in = int(np.searchsorted(xs, min(x_wet, x_hi + 25.0)))             # the splines stop short of dry cells
    bed = cp.smooth_depth(xs, hs, max(1.5, dx))
    x_max = xs[n_in - 1] - dx

    m = ts.size
    xc, ec = np.full(m, np.nan), np.full(m, np.nan)
    splines = [None] * m
    guess = np.interp(ts, track_t, track_x)
    guess = np.where(ts < track_t[0], track_x[0] + c * (ts - track_t[0]), np.where(ts > track_t[-1], track_x[-1] + c * (ts - track_t[-1]), guess))
    for k in range(m):
        E = CubicSpline(xs[:n_in], eta[k, :n_in])
        g = guess[k] + np.linspace(-1, 1, 241) * max(1.6 * dx, 1.0)
        g = g[(g > xs[1]) & (g < x_max)]
        if g.size < 50:
            continue
        e = E(g)
        j = int(np.argmax(e))
        if 0 < j < g.size - 1:                                           # an interior maximum: a crest
            xc[k], ec[k] = g[j], e[j]
            splines[k] = E
    good = np.isfinite(xc)
    if good[inside].mean() < 0.9:
        return None
    C = np.full(m, np.nan)
    C[good] = fb.crest_speed(ts[good], xc[good], half=half)
    n_out = k1 - k0
    crest = np.full((n_out, len(CREST_COLUMNS)), np.nan)
    fluxes = [CubicSpline(xf[:n_in], P[k, :n_in]) for k in range(m)]
    lim = (xs[0] + 2 * dx, x_max)
    flows = [cp.surface_flow(splines[k], fluxes[k], bed, xc[k], width=4.0, limits=lim) if good[k] else None for k in range(m)]
    nub = None if run.get('nubrk') is None else np.asarray(run['nubrk'][k0:k1], 'f4')[:, i_a:]
    for r in range(n_out):
        k = r + k0 - q0
        crest[r, 0] = ts[k]
        if not good[k]:
            continue
        i = int(np.clip(round((xc[k] - xs[0]) / dx), 1, xs.size - 2))
        off = (xc[k] - xs[i]) / dx

        def par(F):                                                      # parabola through three cells, as in funwave_b.py
            return F[k, i] + 0.5 * off * (F[k, i + 1] - F[k, i - 1]) + 0.5 * off * off * (F[k, i - 1] - 2 * F[k, i] + F[k, i + 1])

        H = float(bed(xc[k]) + ec[k])
        up = flows[k]['u_crest'] if flows[k] is not None else np.nan
        misfit = cp.dynamic_misfit(ts, flows, splines, fluxes, k, xc[k], float(bed(xc[k])))
        front = slice(i - 1, min(i + max(3, int(12.0 / dx)), xs.size))
        crest[r] = (ts[k], xc[k], ec[k], H, C[k], up, par(us), par(u), float(fluxes[k](xc[k])) / H,
                    float(nub[r, front].max()) if nub is not None else np.nan, misfit)
    sel = (xs >= x_lo - 3 * dx) & (xs <= x_hi + 3 * dx)
    return dict(t=ts[inside], x=xs[sel], eta=eta[inside][:, sel].astype('f4'), flux=P[inside][:, sel].astype('f4'), h=hs[sel],
                crest=crest, x_lo=float(x_lo), x_hi=float(x_hi), x_ref=x_ref, c_ref=c, scale=scale)


def waves_of_run(run, label, pairs, rng, wk_end=None, coarse=1, sharp=0):
    """Windows of up to `pairs` pairs of crests of one run, and of the `sharp` further crests with the largest B at their
    model onset. coarse: use every coarse-th output to find and follow the crests."""
    a = run['attrs']
    if wk_end is None:
        wk_end = float(a['Xc_WK']) + fb.width_wk(float(a['PeakPeriod']), float(a['DEP_WK']), float(a.get('Delta_WK', 0.5)))
    s = slice(None, None, coarse)
    thin = dict(attrs=a, t=run['t'][s], x=run['x'], depth=run['depth'], eta=run['eta'][s], mask=run['mask'][s],
                nubrk=None if run.get('nubrk') is None else run['nubrk'][s])
    cols, waves, info, _ = fb.analyse_run(thin, potential=sharp > 0)
    order = np.argsort(cols['wave'], kind='stable')
    ws = cols['wave'][order]

    def cut_of(w, group):
        m = order[np.searchsorted(ws, w['wave']):np.searchsorted(ws, w['wave'], side='right')]
        m = m[np.argsort(cols['t'][m])]
        cut = cut_wave(run, cols['t'][m], cols['x'][m], w['t_ref'], wk_end)
        if cut is not None:
            cut['meta'] = dict(run=label, wave=int(w['wave']), group=group, t_ref=float(w['t_ref']), depth=float(w['depth']), height=float(w['height']),
                               gamma=float(w['gamma']), Hs=float(a.get('Hs', np.nan)), Tp=float(a['PeakPeriod']), dx=float(a['DX']),
                               x_lo=cut.pop('x_lo'), x_hi=cut.pop('x_hi'), x_ref=cut.pop('x_ref'), c_ref=cut.pop('c_ref'), scale=cut.pop('scale'))
        return cut

    out = []
    cand = choose(cols, waves, pairs, rng)
    n_done = 0
    for a_on, a_no in cand:
        if n_done >= pairs:
            break
        both = []
        for group, w in (('onset', a_on), ('steep', a_no)):
            cut = cut_of(w, group)
            if cut is None:
                break
            both.append(cut)
        if len(both) == 2:
            for cut in both:
                cut['meta']['pair'] = '%s_%02d' % (label, n_done)
            out += both
            n_done += 1
    if sharp > 0:
        taken = {c['meta']['wave'] for c in out}
        on = [w for w in waves if w['breaks'] and not w['born_breaking'] and np.isfinite(w['B_pot_onset']) and w['depth_onset'] >= 0.8
              and w['t_onset'] - w['t_first'] >= 2.5 and w['wave'] not in taken]
        n_done = 0
        for w in sorted(on, key=lambda w: -w['B_pot_onset']):
            if n_done >= sharp:
                break
            cut = cut_of(dict(wave=w['wave'], t_ref=w['t_onset'], gamma=w['height_onset'] / w['depth_onset'], depth=w['depth_onset'], height=w['height_onset']), 'sharp')
            if cut is not None:
                cut['meta']['pair'] = ''
                out.append(cut)
                n_done += 1
    return out, dict(info, onsets=sum(1 for w in waves if w['breaks'] and not w['born_breaking']), candidates=len(cand))


def save_waves(path, waves):
    data = dict(meta=json.dumps([w['meta'] for w in waves]), crest_columns=np.array(CREST_COLUMNS))
    for i, w in enumerate(waves):
        for k in ('t', 'x', 'eta', 'flux', 'h', 'crest'):
            data['%s_%d' % (k, i)] = w[k]
    np.savez_compressed(path, **data)


def load_waves(path):
    z = np.load(path, allow_pickle=False)
    waves = []
    for i, meta in enumerate(json.loads(str(z['meta']))):
        w = {k: z['%s_%d' % (k, i)] for k in ('t', 'x', 'eta', 'flux', 'h')}
        w['crest'] = {c: z['crest_%d' % i][:, j].astype('f8') for j, c in enumerate(z['crest_columns'].tolist())}
        w['meta'] = meta
        waves.append(w)
    return waves


def label_of(w):
    m = w['meta']
    return '%s_w%05d_%s' % (m['run'], m['wave'], m['group'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='folder with exp2/nc_files, junio/nc_files, junio2/nc_files')
    ap.add_argument('--out', default=os.path.join(os.path.expanduser('~'), 'funwave_pinn'))
    ap.add_argument('--runs', nargs='*', default=list(RESOLVED), help='runs to take crests from, e.g. exp2_tri_04454')
    ap.add_argument('--inputs', nargs='*', default=list(QUIET), help='further runs whose inputs alone are copied')
    ap.add_argument('--pairs', type=int, default=3, help='pairs of crests per run')
    ap.add_argument('--sharp', type=int, default=1, help='further crests per run, those with the largest B at the model onset')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    root, outdir = os.path.abspath(a.folder), os.path.abspath(os.path.expanduser(a.out))
    if (outdir + os.sep).startswith(root + os.sep):
        sys.exit('choose --out outside the folder being read, so that nothing in it changes')
    os.makedirs(outdir, exist_ok=True)

    inputs = {}
    for label in list(a.runs) + [r for r in a.inputs if r not in a.runs]:
        p = nc_path(root, label)
        if not os.path.exists(p):
            print('%s: not found (%s), left out' % (label, p))
            continue
        try:
            inputs[label] = read_inputs_nc(p)
        except Exception as e:                                           # one bad file must not stop the rest
            print('%s: inputs not read (%s: %s)' % (label, type(e).__name__, e))
    if not inputs:
        sys.exit('none of the runs was found under %s' % root)
    f_in = os.path.join(outdir, 'funwave_inputs.npz')
    fr.save_inputs(f_in, inputs)
    print('inputs of %d runs written to %s (%.2f MB)' % (len(inputs), f_in, os.path.getsize(f_in) / 1e6), flush=True)

    waves = []
    for n, label in enumerate(a.runs, 1):
        if label not in inputs:
            continue
        t0 = time.time()
        try:
            run = fb.read_nc(nc_path(root, label))
            if run is None or run.get('mask') is None:
                print('[%d/%d] %s: no surface in this file' % (n, len(a.runs), label), flush=True)
                continue
            got, info = waves_of_run(run, label, a.pairs, np.random.default_rng([a.seed, n]), sharp=a.sharp)
        except Exception as e:
            print('[%d/%d] %s: failed (%s: %s)' % (n, len(a.runs), label, type(e).__name__, e), flush=True)
            continue
        waves += got
        print('[%d/%d] %s: %d model onsets, %d matched pairs, %d crests taken (%.0f s)'
              % (n, len(a.runs), label, info['onsets'], info['candidates'], len(got), time.time() - t0), flush=True)
        save_waves(os.path.join(outdir, 'funwave_waves.npz'), waves)      # after every run, so that a stop loses nothing
    if not waves:
        sys.exit('no crests taken')
    f_w = os.path.join(outdir, 'funwave_waves.npz')
    print('\n%d crests written to %s (%.1f MB)' % (len(waves), f_w, os.path.getsize(f_w) / 1e6))
    print('\n                  B at the last output before the reference time            misfit of the surface to the exact dynamic')
    print(' group   crests   (irrotational flow with this surface): 25%, median, 75%    condition, last second, in % of g H: median')
    for g in ('onset', 'steep', 'sharp'):
        v, d = [], []
        for w in waves:
            if w['meta']['group'] != g:
                continue
            c = {k: w['crest'][:, j] for j, k in enumerate(CREST_COLUMNS)}
            ok = (c['t'] <= w['meta']['t_ref'] + 1e-3) & np.isfinite(c['u_pot']) & np.isfinite(c['C'])
            if ok.any():
                j = np.nonzero(ok)[0][-1]
                v.append(c['u_pot'][j] / c['C'][j])
                q = c['dyn'][ok & (c['t'] >= w['meta']['t_ref'] - 1.0)]
                if np.isfinite(q).any():
                    d.append(100 * np.nanmedian(q) / (fb.GRAV * w['meta']['height']))
        if v:
            print(' %-6s  %5d    %s                                       %s'
                  % (g, len(v), '  '.join('%.3f' % q for q in np.percentile(v, [25, 50, 75])), '%.1f' % np.median(d) if d else '-'))
    print('\nCopy funwave_waves.npz to the computer with the GPU, and upload both files to the chat.')


if __name__ == '__main__':
    main()
