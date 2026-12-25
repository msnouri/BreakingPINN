#!/usr/bin/env python3
"""Reconstruct FUNWAVE-TVD crests with the PINN and compare with the known velocities.

    python run_funwave_waves.py funwave_waves.npz --limit 2          # quick trial: two fits
    python run_funwave_waves.py funwave_waves.npz                    # every crest, both samplings
    python run_funwave_waves.py funwave_waves.npz --summary-only     # rebuild the table

funwave_waves.npz comes from funwave_export_pinn.py. Every crest is scaled (Froude) to 3.5 m of still water, the depth of
the lidar line at Duck, so that the window, the scan rate, the gaps, the noise and the tolerances of the fit mean the same
as in the field runs. B does not change with this scaling. The results are written in the size of the simulation. Each
crest is fitted twice, with the settings of the field runs:

    full     the surface at every stored output, a point every 5 cm, no gaps and no noise
    lidar    the surface sampled like the Duck lidar: 5.17 scans per second, clustered gaps that leave about 55% of the
             points, 5 mm of noise
    lidar10  the same at 10 scans per second (any rate works; only useful for output stored at 10 Hz or faster)

Each fit runs in its own process, one after another, and writes <outdir>/<crest>_<sampling>.json. Finished fits are
skipped, so an interrupted batch goes on where it stopped. The order is shuffled (fixed seed), so a partial batch
already covers all runs and both groups. summary.csv has one row per fit.

The reference is the crest velocity of the irrotational flow with the same surface and the same volume flux (u_pot),
which is what the network should return. The network is not given the flux.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIELDS = ('t', 'x', 'eta', 'flux', 'h')
FIELD_DEPTH = 3.5                                                        # still-water depth of the lidar line at Duck (m)


def load_waves(path):
    z = np.load(path, allow_pickle=False)
    waves = []
    for i, meta in enumerate(json.loads(str(z['meta']))):
        w = {k: z['%s_%d' % (k, i)] for k in FIELDS}
        w['crest'] = {c: z['crest_%d' % i][:, j].astype('f8') for j, c in enumerate(z['crest_columns'].tolist())}
        w['meta'] = meta
        w['label'] = '%s_w%05d_%s' % (meta['run'], meta['wave'], meta['group'])
        waves.append(w)
    return waves


def scaled(w, L):
    """The same crest with all lengths divided by L, times and velocities by sqrt(L) (Froude scaling, B unchanged)."""
    T = L ** 0.5
    by = dict(t=T, x=L, eta=L, H=L, C=T, u_pot=T, u_model=T, u_alpha=T, u_bar=T, nubrk=L ** 1.5, dyn=L)
    m = dict(w['meta'])
    for k, f in (('depth', L), ('height', L), ('Hs', L), ('dx', L), ('x_lo', L), ('x_hi', L), ('x_ref', L), ('t_ref', T), ('Tp', T), ('c_ref', T)):
        m[k] = m[k] / f
    return dict(w, t=w['t'] / T, x=w['x'] / L, eta=w['eta'] / L, flux=w['flux'] / L ** 1.5, h=w['h'] / L, meta=m,
                crest={k: v / by[k] for k, v in w['crest'].items()})


def scans_at_rate(t, rate):
    """Stored outputs nearest to a clock of `rate` scans per second that ends at the last output."""
    want = t[-1] - np.arange(0, int((t[-1] - t[0]) * rate) + 1)[::-1] / rate
    return np.unique(np.argmin(np.abs(t[None, :] - want[:, None]), axis=1))


def observe(w, sampling, seed, spacing=0.05, noise=0.005, gap_params=(0.1, 0.12)):
    """(x, t, eta) of the observed points and the indices of the outputs used as scans."""
    from scipy.interpolate import CubicSpline
    from bench_steady import clustered_mask
    m = w['meta']
    rng = np.random.default_rng([seed, m['wave'], len(sampling)])
    xg = np.arange(m['x_lo'], m['x_hi'] + 1e-9, spacing)
    if sampling == 'full':
        scans, gaps, sd = np.arange(w['t'].size), False, 0.0
    elif sampling.startswith('lidar'):
        rate = float(sampling[5:] or 5.17)
        scans, gaps, sd = scans_at_rate(w['t'], rate), True, noise
    else:
        raise SystemExit('unknown sampling ' + sampling)
    X, T, E = [], [], []
    for k in scans:
        e = CubicSpline(w['x'], w['eta'][k].astype('f8'))(xg)
        keep = clustered_mask(xg.size, spacing, rng, *gap_params) if gaps else np.ones(xg.size, bool)
        X.append(xg[keep])
        T.append(np.full(int(keep.sum()), w['t'][k]))
        E.append(e[keep] + rng.normal(0.0, sd, int(keep.sum())) if sd else e[keep])
    return np.concatenate(X), np.concatenate(T), np.concatenate(E), scans


def fit_one(w, sampling, a):
    import pinn_potential as pp
    L = 1.0 if a.no_scaling else float(w['meta'].get('scale', w['meta']['depth'] / FIELD_DEPTH))
    T = L ** 0.5
    f = scaled(w, L)                                                     # the crest at the depth of the field site
    m, c = f['meta'], f['crest']
    x_obs, t_obs, e_obs, scans = observe(f, sampling, a.seed, gap_params=tuple(a.gap_params))
    t0 = float(f['t'][0])                                                # times from the start of the window
    ts = f['t'][scans] - t0
    dt = float(np.median(np.diff(ts)))
    cw = 2 * max(2, int(round(0.58 / dt))) + 1                           # about 1.2 s, as the seven scans of the field runs
    cfg = pp.Config(steps_eta=a.steps // 5, steps_phi=2 * a.steps // 5, steps_joint=2 * a.steps // 5, seed=a.seed,
                    log_every=max(a.steps // 10, 1), steps_lbfgs=a.lbfgs, lbfgs_rounds=a.lbfgs_rounds, lbfgs_batch=4.0,
                    crest_focus=0.5, tol_data=a.tol_data, tol_dyn=a.tol_dyn, sigma_eta=(a.sigma_eta_x, 1.0))
    print('%s, %s: still depth %.2f m scaled to %.2f m, %d points in %d scans over %.1f s, window %.1f m, H/h %.2f, %d scans in the fit for C'
          % (w['label'], sampling, w['meta']['depth'], m['depth'], x_obs.size, scans.size, ts[-1], m['x_hi'] - m['x_lo'], m['gamma'], cw))
    tic = time.time()
    model = pp.fit(x_obs, t_obs - t0, e_obs, f['x'].astype('f8'), f['h'].astype('f8'), cfg, crest_track=(f['t'] - t0, c['x']))
    seconds = time.time() - tic
    known = np.isfinite(c['x'])
    guess = np.interp(ts, (f['t'] - t0)[known], c['x'][known])
    k = pp.crest_kinematics(model, ts, guess, c_window=cw)
    # velocity at the reference level of the model and averaged over the depth, under the reconstructed crest
    h = np.interp(k['xc'], f['x'], f['h'])
    za = -0.531 * h + 0.469 * k['eta_c']
    ua, ub = np.full(ts.size, np.nan), np.full(ts.size, np.nan)
    ok = np.isfinite(k['xc'])
    ua[ok] = model.velocity(k['xc'][ok], za[ok], ts[ok])[0]
    q, wq = np.polynomial.legendre.leggauss(12)
    z = -h[ok, None] + 0.5 * (q[None, :] + 1) * (h[ok] + k['eta_c'][ok])[:, None]
    ub[ok] = (0.5 * wq[None, :] * model.velocity(k['xc'][ok, None] * np.ones_like(z), z, ts[ok, None] * np.ones_like(z))[0]).sum(axis=1)
    hw = cw // 2
    n = ts.size
    edge = (k['xc'] - m['x_lo'] < a.edge) | (m['x_hi'] - k['xc'] < a.edge)
    one_sided = (np.arange(n) < hw) | (np.arange(n) > n - 1 - hw)
    # back to the size of the simulation
    t_run, t_ref = w['t'][scans], w['meta']['t_ref']
    before = t_run <= t_ref + 1e-3
    true = {q_: v[scans] for q_, v in w['crest'].items()}
    xc, ec, uc, C = k['xc'] * L, k['eta_c'] * L, k['u'] * T, k['C'] * T
    good = ~edge & ~one_sided & np.isfinite(k['B']) & np.isfinite(true['u_pot']) & np.isfinite(true['C'])
    # the last scans before the reference time lie at the time edge of the fit; those with a one-sided fit for C are
    # flagged, as in the field runs
    out = dict(label=w['label'], sampling=sampling, meta=w['meta'], scale=L, seconds=seconds, args=vars(a), scans=int(n), c_window=cw,
               points=int(x_obs.size), t=t_run.tolist(), before=before.tolist(), good=good.tolist(),
               x=xc.tolist(), eta=ec.tolist(), u=uc.tolist(), C=C.tolist(), B=k['B'].tolist(),
               u_alpha=(ua * T).tolist(), u_bar=(ub * T).tolist(), true={q_: v.tolist() for q_, v in true.items()},
               final_losses=model.history[-1, 2:].tolist(), final_losses_crest=model.final_crest)
    os.makedirs(a.outdir, exist_ok=True)
    name = os.path.join(a.outdir, '%s_%s.json' % (w['label'], sampling))
    json.dump(out, open(name, 'w'))
    print('\n   t - t_ref    x err     C  (true)       u  (true)       B  (true)    flag')
    for i in range(n):
        tb = true['u_pot'][i] / true['C'][i]
        print('  %8.2f  %8.2f  %5.2f (%5.2f)  %6.2f (%5.2f)  %6.3f (%5.3f)  %s'
              % (t_run[i] - t_ref, xc[i] - true['x'][i], C[i], true['C'][i], uc[i], true['u_pot'][i], k['B'][i], tb,
                 '' if good[i] and before[i] else ('after' if not before[i] else ('edge' if edge[i] else 'time edge'))))
    r = row_of(out)
    if r['n'] > 0:
        print('B_max %.3f, true %.3f; median error of u_c %+.1f%%, of C %+.1f%%, of the depth-averaged velocity %+.1f%% (%d scans, %.0f s)'
              % (r['B_max'], r['B_max_true'], 100 * r['err_u'], 100 * r['err_C'], 100 * r['err_u_bar'], r['n'], seconds))
    fl = out['final_losses_crest'] or out['final_losses']
    print('residuals near the crest (relative to tolerance): data %.2f, laplace %.2f, kinematic %.2f, dynamic %.2f, bed %.2f' % tuple(fl[:5]))
    print('written', name)


def row_of(r):
    """One row of the summary from one result."""
    m, tr = r['meta'], {k: np.array(v, float) for k, v in r['true'].items()}
    g = np.array(r['good'], bool) & np.array(r['before'], bool)
    v = {k: np.array(r[k], float) for k in ('u', 'C', 'B', 'u_alpha', 'u_bar')}
    Bt, Bm = tr['u_pot'] / tr['C'], tr['u_model'] / tr['C']
    out = dict(label=r['label'], sampling=r['sampling'], run=m['run'], group=m['group'], pair=m.get('pair', ''), depth=m['depth'], gamma=m['gamma'],
               Hs=m['Hs'], Tp=m['Tp'], dx=m['dx'], n=int(g.sum()), seconds=round(r['seconds'], 1))
    nan = float('nan')
    late = np.array(r['before'], bool) & (np.array(r['t'], float) >= m['t_ref'] - 1.0) & np.isfinite(tr.get('dyn', np.full(g.size, nan)))
    out['misfit'] = float(100 * np.median(tr['dyn'][late]) / (9.81 * m['height'])) if late.any() else nan      # % of g H, last second
    keys = ('B_max', 'B_max_true', 'B_max_true_model', 'B_last', 'B_last_true', 't_last', 'err_u', 'err_C', 'err_B', 'err_u_alpha', 'err_u_bar', 'Bbar_max', 'Bbar_max_true')
    out.update({k: nan for k in keys})
    if g.any():
        j = int(np.nonzero(g)[0][-1])
        out.update(B_max=float(v['B'][g].max()), B_max_true=float(Bt[g].max()), B_max_true_model=float(np.nanmax(Bm[g])),
                   B_last=float(v['B'][j]), B_last_true=float(Bt[j]), t_last=float(r['t'][j] - m['t_ref']),
                   err_u=float(np.median(v['u'][g] / tr['u_pot'][g] - 1)), err_C=float(np.median(v['C'][g] / tr['C'][g] - 1)),
                   err_B=float(np.median(v['B'][g] - Bt[g])), err_u_alpha=float(np.median(v['u_alpha'][g] / tr['u_alpha'][g] - 1)),
                   err_u_bar=float(np.median(v['u_bar'][g] / tr['u_bar'][g] - 1)),
                   Bbar_max=float((v['u_bar'] / v['C'])[g].max()), Bbar_max_true=float((tr['u_bar'] / tr['C'])[g].max()))
    fc = (r.get('final_losses_crest') or [nan] * 5)
    out.update(res_data=fc[0], res_laplace=fc[1], res_kin=fc[2], res_dyn=fc[3], res_bed=fc[4])
    return {k: (float('%.5g' % x) if isinstance(x, float) and np.isfinite(x) else x) for k, x in out.items()}


def roc(pos, neg):
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size < 5 or neg.size < 5:
        return float('nan')
    rk = rankdata(np.r_[pos, neg])
    return float((rk[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def summarize(outdir):
    rows = [row_of(json.load(open(f))) for f in sorted(glob.glob(os.path.join(outdir, '*_w[0-9]*_*.json')))]
    if not rows:
        print('no results yet')
        return rows
    out = os.path.join(outdir, 'summary.csv')
    with open(out, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print('\n%d fits in %s' % (len(rows), out))
    print('\n                        median error                              largest B before the reference time, median')
    print(' sampling  group  fits     u_c       C    depth-averaged u     network   known   difference (10% to 90%)     fit   surface')
    res = ('res_data', 'res_laplace', 'res_kin', 'res_dyn', 'res_bed')
    for samp in sorted({r['sampling'] for r in rows}):
        g = [r for r in rows if r['sampling'] == samp and r['n'] > 0]
        for group in ('steep', 'onset', 'sharp'):
            q = [r for r in g if r['group'] == group]
            if not q:
                continue
            med = lambda k: float(np.median([r[k] for r in q]))          # noqa: E731
            d = np.array([r['B_max'] - r['B_max_true'] for r in q])
            print(' %-8s  %-5s  %4d   %+5.1f%%   %+5.1f%%       %+5.1f%%          %.3f    %.3f   %+.3f (%+.3f to %+.3f)      %5.1f   %4.1f%%'
                  % (samp, group, len(q), 100 * med('err_u'), 100 * med('err_C'), 100 * med('err_u_bar'), med('B_max'), med('B_max_true'),
                     np.median(d), np.percentile(d, 10), np.percentile(d, 90), float(np.median([sum(r[k] for k in res) for r in q])), med('misfit')))
        on, off = [[r for r in g if r['group'] == k] for k in ('onset', 'steep')]
        a_net, a_true = [roc([r[k] for r in on], [r[k] for r in off]) for k in ('B_max', 'B_max_true')]
        if np.isfinite(a_net):
            print(' %-8s  AUC of the largest B, crests with a model onset against steep crests without: network %.2f, known %.2f' % (samp, a_net, a_true))
    print('\nfit: sum of the losses near the crest relative to their tolerances, about 1 to 2 when a potential flow fits the surface.\n'
          'surface: how far the surface of the model itself is from that of an exact potential flow (misfit of the dynamic surface\n'
          'condition over the last second, in % of g H). Where it is large, the network and the known value cannot agree.')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('waves', help='funwave_waves.npz')
    ap.add_argument('--outdir', default=os.path.join('runs', 'funwave'))
    ap.add_argument('--samplings', nargs='*', default=['full', 'lidar'])
    ap.add_argument('--limit', type=int, default=None, help='only the first N fits of the list')
    ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--lbfgs', type=int, default=800)
    ap.add_argument('--lbfgs-rounds', type=int, default=4)
    ap.add_argument('--tol-data', type=float, default=0.01)
    ap.add_argument('--tol-dyn', type=float, default=0.1, help='tolerance of the dynamic surface condition (m2/s2)')
    ap.add_argument('--sigma-eta-x', type=float, default=3.0)
    ap.add_argument('--no-scaling', action='store_true', help='fit in the size of the simulation instead of scaling to 3.5 m of water')
    ap.add_argument('--edge', type=float, default=4.0, help='crest closer than this to the end of the window is flagged (m, at 3.5 m depth)')
    ap.add_argument('--gap-params', type=float, nargs=2, default=[0.1, 0.12],
                    help='mean length of the patches with returns and of the gaps (m); the default leaves about 55%% of the '
                         'points, as near the crests in the field')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--timeout', type=float, default=3600, help='kill a fit that runs longer than this (s)')
    ap.add_argument('--retries', type=int, default=2, help='retry a fit that crashes within a minute (a GPU driver fault)')
    ap.add_argument('--stop-after', type=int, default=5, help='stop after this many fits in a row fail')
    ap.add_argument('--summary-only', action='store_true')
    ap.add_argument('--one', type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--sampling', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.summary_only:
        summarize(a.outdir)
        return
    waves = load_waves(a.waves)
    if a.one is not None:
        fit_one(waves[a.one], a.sampling, a)
        return
    jobs = [(i, s) for i in range(len(waves)) for s in a.samplings]
    np.random.default_rng(12345).shuffle(jobs)
    jobs = [(int(i), str(s)) for i, s in jobs]
    if a.limit:
        jobs = jobs[:a.limit]
    os.makedirs(os.path.join(a.outdir, 'logs'), exist_ok=True)
    name = lambda i, s: '%s_%s' % (waves[i]['label'], s)                 # noqa: E731
    todo = [(i, s) for i, s in jobs if not os.path.exists(os.path.join(a.outdir, name(i, s) + '.json'))]
    print('%d crests, %d fits in the list, %d already done, %d to run -> %s' % (len(waves), len(jobs), len(jobs) - len(todo), len(todo), a.outdir), flush=True)
    passed = ['--outdir', a.outdir, '--steps', str(a.steps), '--lbfgs', str(a.lbfgs), '--lbfgs-rounds', str(a.lbfgs_rounds),
              '--tol-data', str(a.tol_data), '--tol-dyn', str(a.tol_dyn), '--sigma-eta-x', str(a.sigma_eta_x), '--edge', str(a.edge), '--seed', str(a.seed),
              '--gap-params'] + [str(g) for g in a.gap_params] + (['--no-scaling'] if a.no_scaling else [])
    tic, fails = time.time(), 0
    for n, (i, s) in enumerate(todo, 1):
        cmd = [sys.executable, '-u', os.path.abspath(__file__), a.waves, '--one', str(i), '--sampling', s] + passed
        for attempt in range(a.retries + 1):
            t0 = time.time()
            with open(os.path.join(a.outdir, 'logs', name(i, s) + '.log'), 'w') as log:
                try:
                    rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.timeout)
                except subprocess.TimeoutExpired:
                    rc = 'timeout'
            dt = time.time() - t0
            if rc == 0 or rc == 'timeout' or dt > 60 or attempt == a.retries:
                break
            print('  %s: crashed after %.0f s (exit %s), retrying in 30 s' % (name(i, s), dt, rc), flush=True)
            time.sleep(30)
        note = ''
        f = os.path.join(a.outdir, name(i, s) + '.json')
        if rc == 0 and os.path.exists(f):
            fails = 0
            r = row_of(json.load(open(f)))
            note = 'ok   B_max %.3f (true %.3f)' % (r['B_max'], r['B_max_true'])
        else:
            fails += 1
            note = 'FAILED (%s), see logs/%s.log' % (rc, name(i, s))
        left = (time.time() - tic) / n * (len(todo) - n) / 3600
        print('[%d/%d] %s: %s in %.0f s  (about %.1f h left)' % (n, len(todo), name(i, s), note, dt, left), flush=True)
        if fails >= a.stop_after:
            print('%d fits in a row failed: stopping. Finished fits are kept and a rerun goes on from here.' % fails, flush=True)
            break
    summarize(a.outdir)


if __name__ == '__main__':
    main()
