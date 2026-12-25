#!/usr/bin/env python3
"""What a set of FUNWAVE-TVD runs analysed with funwave_b.py shows: a text summary and one figure.

    python3 summarise_funwave_b.py ~/funwave_B
    python3 summarise_funwave_b.py ~/funwave_B --grid-test docs/grid_test.csv

Reads funwave_b_runs.csv (one row per run) and funwave_b_waves.csv (one row per followed crest) from the folder,
prints the summary and writes it to funwave_b_summary.txt there. Unless --no-figure is given it also draws
fig_funwave_sample.pdf and .png in the folder:
(a) the share of crests on which FUNWAVE's breaking viscosity starts against the number of grid cells per
    significant wave height, one point per run;
(b) B at each start against the number of grid cells per wave height there, with the median and the quartiles.
The figure uses the words of the paper: a run is a simulation, and the start of the breaking viscosity on the
front face of a crest is the model onset.

When the tables hold B_pot (funwave_b.py since 25 Dec 2026), B is taken from the crest velocity of the irrotational
flow with the stored surface and flux, and the value from the model's own quadratic profile is shown next to it.
Older tables have the second value only.

--grid-test adds the medians of runs repeated on several grids (columns run, height_over_dx, B_onset, B_pot_onset).
Only the two tables are read. Needs numpy and scipy, and matplotlib for the figure.
"""
import argparse
import csv
import os
from array import array

import numpy as np
from scipy.stats import rankdata, spearmanr

GRAV = 9.81
RUN_COLS = ('Hs', 'Tp', 'dx', 'depth_wk', 'outputs', 'waves', 'starts', 'born_breaking', 'never')
WAVE_COLS = ('breaks', 'born_breaking', 'B_max', 'depth_Bmax', 'height_Bmax', 'Bbar_at_Bmax', 'rate_max', 'gamma_max',
             't_Bmax', 't_onset', 'depth_onset', 'height_onset', 'B_onset', 'B_bar_onset', 'B_alpha_onset',
             'front_rate_onset', 'B_0.5s_before', 'B_1s_before', 'B_2s_before', 'Hs', 'dx')
POT_COLS = ('B_pot_at_Bmax', 'B_pot_onset', 'B_pot_0.5s_before', 'B_pot_1s_before', 'B_pot_2s_before')
HDX_EDGES = (0.2, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)          # wave height at the start over DX
RES_EDGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.7, 2.5, 6.0)   # DX over still-water depth at the start
RUN_HDX_EDGES = (0.0, 0.5, 0.75, 1.0, 1.5, 2.5, 99.0)                # Hs over DX of the run


def read_table(path, numeric, optional=()):
    """Numeric columns of a table written by funwave_b.py as float arrays, and the run label of every row."""
    labels = []
    with open(path, newline='') as fh:
        rd = csv.reader(fh)
        head = next(rd)
        numeric = tuple(numeric) + (tuple(optional) if all(c in head for c in optional) else ())
        cols = {c: array('d') for c in numeric}
        missing = [c for c in numeric if c not in head]
        if missing:
            raise SystemExit(f'{path}: no column {missing[0]}; was it written by an older funwave_b.py?')
        idx = [(c, head.index(c)) for c in numeric]
        irun = head.index('run')
        for row in rd:
            if not row:
                continue
            labels.append(row[irun])
            for c, i in idx:
                v = row[i]
                cols[c].append(float(v) if v else np.nan)
    return {c: np.frombuffer(cols[c], dtype='f8').copy() for c in numeric}, labels


def load(runs_csv, waves_csv, min_depth=0.3):
    """The two tables, with the derived columns used below."""
    R, rlab = read_table(runs_csv, RUN_COLS)
    W, wlab = read_table(waves_csv, WAVE_COLS, POT_COLS)
    pot = 'B_pot_onset' in W
    onset, top, before = ('B_pot_onset', 'B_pot_at_Bmax', POT_COLS[2:]) if pot else ('B_onset', 'B_max', ('B_0.5s_before', 'B_1s_before', 'B_2s_before'))
    W['on'], W['top'] = W[onset], W[top]                           # the value used throughout
    W['before'] = np.stack([W[c] for c in before], axis=1)
    names = sorted(set(rlab) | set(wlab))
    code = {n: i for i, n in enumerate(names)}
    R['run'] = np.array([code[n] for n in rlab])
    W['run'] = np.array([code[n] for n in wlab])
    R['L0'] = wavelength(R['Tp'], R['depth_wk'])
    R['hdx'] = R['Hs'] / R['dx']
    R['share'] = R['starts'] / np.maximum(R['waves'], 1)
    W['start'] = (W['breaks'] == 1) & (W['born_breaking'] == 0)
    W['never'] = W['breaks'] == 0
    W['used'] = W['start'] & np.isfinite(W['on']) & (W['depth_onset'] > min_depth)
    with np.errstate(divide='ignore', invalid='ignore'):
        W['res'] = W['dx'] / W['depth_onset']
        W['hdx'] = W['height_onset'] / W['dx']
        W['gam'] = W['height_onset'] / W['depth_onset']
        W['gB'] = W['height_Bmax'] / W['depth_Bmax']
        W['resB'] = W['dx'] / W['depth_Bmax']
    return dict(R=R, W=W, names=names, min_depth=min_depth, pot=pot, sets=[n.rsplit('_tri_', 1)[0] for n in rlab])


def wavelength(T, h):
    """Wavelength of linear theory for period T in depth h (Newton iteration on the dispersion relation)."""
    T, h = np.asarray(T, 'f8'), np.asarray(h, 'f8')
    w2 = (2 * np.pi / T) ** 2
    k = w2 / GRAV / np.sqrt(np.tanh(w2 * h / GRAV))
    for _ in range(40):
        th = np.tanh(k * h)
        k = k - (GRAV * k * th - w2) / (GRAV * th + GRAV * k * h * (1 - th ** 2))
    return 2 * np.pi / k


def roc(pos, neg):
    """Probability that a value of pos exceeds a value of neg (ties count half); nan for fewer than five of either."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size < 5 or neg.size < 5:
        return np.nan
    rk = rankdata(np.r_[pos, neg])
    return float((rk[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def q(v, p):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, p)) if v.size else np.nan


def rank_corr(a, b):
    g = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[g], b[g])[0]) if g.sum() > 5 else np.nan


def binned(x, y, edges, min_n=20):
    """Rows (lower edge, upper edge, n, 25%, median, 75%) of y in bins of x with min_n values or more."""
    rows = []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        g = (x >= a0) & (x < a1) & np.isfinite(y)
        if g.sum() >= min_n:
            rows.append((a0, a1, int(g.sum()), q(y[g], 25), q(y[g], 50), q(y[g], 75)))
    return rows


def matched_roc(A, B, keys, edges, value='top', min_n=20):
    """ROC area of `value` within cells of the grid `edges` over the columns `keys`, weighted by n_a n_b / (n_a + n_b)."""
    def cell(D):
        c = np.zeros(D[keys[0]].size, dtype=np.int64)
        ok = np.ones(c.size, dtype=bool)
        for k_, e in zip(keys, edges):
            i = np.searchsorted(e, D[k_], side='right') - 1
            ok &= np.isfinite(D[k_]) & (i >= 0) & (i < len(e) - 1)
            c = c * len(e) + np.clip(i, 0, len(e) - 2)
        return np.where(ok, c, -1)
    ca, cb = cell(A), cell(B)
    tot = wsum = 0.0
    used = 0
    for c in np.unique(ca[ca >= 0]):
        a, b = A[value][ca == c], B[value][cb == c]
        if a.size < min_n or b.size < min_n:
            continue
        w = a.size * b.size / (a.size + b.size)
        tot += roc(a, b) * w
        wsum += w
        used += 1
    return (tot / wsum if wsum else np.nan), used


def take(D, mask):
    return {k_: v[mask] for k_, v in D.items()}


def summary_lines(D):
    R, W, md = D['R'], D['W'], D['min_depth']
    L = []
    n = R['Hs'].size
    sets = {}
    for s_ in D['sets']:
        sets[s_] = sets.get(s_, 0) + 1
    L.append(f"{n} runs ({', '.join(f'{k_} {v}' for k_, v in sorted(sets.items()))}), {int(R['waves'].sum())} followed crests")
    L.append(f"Hs {R['Hs'].min():.2f} to {R['Hs'].max():.2f} m (median {q(R['Hs'], 50):.2f}); Tp {R['Tp'].min():.1f} to {R['Tp'].max():.1f} s; "
             f"DX {R['dx'].min():.2f} to {R['dx'].max():.2f} m (median {q(R['dx'], 50):.2f}); depth at the wavemaker {R['depth_wk'].min():.2f} to {R['depth_wk'].max():.2f} m")
    r70 = R['L0'] / R['dx']
    L.append(f"peak wavelength at the wavemaker over DX: median {q(r70, 50):.1f} (1-99% {q(r70, 1):.1f} to {q(r70, 99):.1f}); "
             f"Hs over that wavelength: median {q(R['Hs'] / R['L0'], 50):.4f}; grid cells per Hs: median {q(R['hdx'], 50):.2f} (10-90% {q(R['hdx'], 10):.2f} to {q(R['hdx'], 90):.2f})")
    none = R['starts'] == 0
    L.append('')
    L.append(f"runs in which the breaking viscosity never starts on a followed crest: {int(none.sum())} of {n} ({100 * none.mean():.0f}%)")
    L.append("   Hs over DX        runs   none        median share of crests on which it starts")
    for a0, a1 in zip(RUN_HDX_EDGES[:-1], RUN_HDX_EDGES[1:]):
        g = (R['hdx'] >= a0) & (R['hdx'] < a1)
        if g.any():
            hi = f"{a1:4.2f}" if a1 < 50 else "more"
            L.append(f"   {a0:4.2f} to {hi}   {int(g.sum()):5d}   {int((none & g).sum()):4d} ({100 * none[g].mean():3.0f}%)      {100 * q(R['share'][g], 50):6.2f}%")

    S = take(W, W['used'])
    N = take(W, W['never'])
    st = take(W, W['start'])
    ns = S['B_onset'].size
    L.append('')
    L.append(f"breaking viscosity starts on {int(W['start'].sum())} crests ({100 * W['start'].mean():.2f}%), already on when first seen on "
             f"{int(((W['breaks'] == 1) & (W['born_breaking'] == 1)).sum())}, never on {int(W['never'].sum())}")
    L.append(f"starts with B in more than {md:g} m of still water: {ns}, from {np.unique(S['run']).size} runs")
    if ns == 0:
        return L
    levels = [('velocity at z_alpha (what FUNWAVE writes out)', 'B_alpha_onset'), ('depth-averaged velocity', 'B_bar_onset'),
              ("crest, FUNWAVE's quadratic profile", 'B_onset')]
    if D['pot']:
        levels.append(('crest, irrotational flow', 'B_pot_onset'))
    for name, col in levels:
        L.append(f"   B at the start, {name:46s} median {q(S[col], 50):.3f} (10-90% {q(S[col], 10):.3f} to {q(S[col], 90):.3f})")
    L.append('')
    L.append(f"B below is the value with the crest velocity {'of the irrotational flow' if D['pot'] else 'of the quadratic profile'}")
    L.append(f"   below 0.85: {100 * (S['on'] < 0.85).mean():.1f}%; at or above: {int((S['on'] >= 0.85).sum())} in "
             f"{np.unique(S['run'][S['on'] >= 0.85]).size} runs")
    L.append(f"   still-water depth at the start: median {q(S['depth_onset'], 50):.2f} m (10-90% {q(S['depth_onset'], 10):.2f} to {q(S['depth_onset'], 90):.2f}); "
             f"wave height over depth: median {q(S['gam'], 50):.2f}; wave height over DX: median {q(S['hdx'], 50):.2f}")
    L.append(f"   FUNWAVE's test value on the front at the start (it starts at 0.65): median {q(S['front_rate_onset'], 50):.3f}")
    L.append("   B 0.5, 1 and 2 s before the start: median " + ', '.join('%.3f' % q(S['before'][:, j], 50) for j in range(3)))
    L.append(f"   rank correlation of B at the start with wave height over DX {rank_corr(S['hdx'], S['on']):.2f}, with DX over depth "
             f"{rank_corr(S['res'], S['on']):.2f}, with depth {rank_corr(S['depth_onset'], S['on']):.2f}, with DX {rank_corr(S['dx'], S['on']):.2f}, "
             f"with wave height over depth {rank_corr(S['gam'], S['on']):.2f}")

    for title, key, edges in (('wave height at the start over DX', 'hdx', HDX_EDGES), ('DX over still-water depth at the start', 'res', RES_EDGES)):
        L.append('')
        L.append(f"   {title:40s} starts   runs    B at the start: 25%   median   75%    quadratic profile   depth-averaged   below 0.85   height/depth")
        for a0, a1, m, p25, p50, p75 in binned(S[key], S['on'], edges):
            g = (S[key] >= a0) & (S[key] < a1)
            L.append(f"   {a0:5.2f} to {a1:5.2f}                           {m:6d}  {np.unique(S['run'][g]).size:5d}                    {p25:.3f}   {p50:.3f}   {p75:.3f}"
                     f"         {q(S['B_onset'][g], 50):.3f}            {q(S['B_bar_onset'][g], 50):.3f}         {100 * (S['on'][g] < 0.85).mean():5.1f}%        {q(S['gam'][g], 50):.2f}")

    L.append('')
    L.append("   median B at the start by depth at the start (rows) and DX (columns); bins with 15 starts or more")
    dxe = (0.3, 0.9, 1.2, 1.4, 1.6, 2.3)
    L.append("   depth (m)        " + ''.join(f"DX {a0:.1f}-{a1:.1f} m    " for a0, a1 in zip(dxe[:-1], dxe[1:])))
    for d0, d1 in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 12.0)):
        row = f"   {d0:4.1f} to {d1:4.1f}     "
        for a0, a1 in zip(dxe[:-1], dxe[1:]):
            g = (S['depth_onset'] >= d0) & (S['depth_onset'] < d1) & (S['dx'] >= a0) & (S['dx'] < a1)
            row += (f"{q(S['on'][g], 50):.3f} ({int(g.sum()):4d})     " if g.sum() >= 15 else "    -            ")
        L.append(row)

    L.append('')
    hi = N['top'] >= 0.85
    deep = N['depth_Bmax'] >= 0.5
    where = ' (at the output where the quadratic profile gives the largest value)' if D['pot'] else ''
    L.append(f"crests on which the viscosity never starts: largest B{where} median {q(N['top'], 50):.3f}, 95% {q(N['top'], 95):.3f}; reaching 0.85: {int(hi.sum())} of {hi.size} "
             f"({100 * hi.mean():.3f}%), of which {int((hi & deep).sum())} have that B in 0.5 m of still water or more")

    L.append('')
    L.append("ROC areas, crests on which the viscosity starts against those on which it never does")
    L.append(f"   largest B up to the start: {roc(st['top'], N['top']):.3f}; B 0.5, 1 and 2 s before the start: "
             + ', '.join('%.3f' % roc(st['before'][:, j], N['top']) for j in range(3)))
    L.append(f"   largest wave height over depth: {roc(st['gamma_max'], N['gamma_max']):.3f}; depth-averaged ratio where B is largest: {roc(st['Bbar_at_Bmax'], N['Bbar_at_Bmax']):.3f}; "
             f"FUNWAVE's own test value: {roc(st['rate_max'], N['rate_max']):.3f}")
    A = take(W, W['start'] & np.isfinite(W['top']) & (W['depth_Bmax'] >= 0.5))
    Bn = take(W, W['never'] & np.isfinite(W['top']) & (W['depth_Bmax'] >= 0.5))
    ge = np.round(np.arange(0.2, 1.31, 0.1), 2)
    m1, n1 = matched_roc(A, Bn, ('gB',), (ge,))
    m2, n2 = matched_roc(A, Bn, ('gB', 'resB'), (ge, np.array([0.1, 0.3, 0.5, 0.8, 1.3, 3.0])))
    L.append(f"   with the largest B in 0.5 m of still water or more ({A['top'].size} against {Bn['top'].size}): B {roc(A['top'], Bn['top']):.3f}; "
             f"wave height over depth at that place {roc(A['gB'], Bn['gB']):.3f}")
    L.append(f"   B among crests of the same height over depth (bins of 0.1, {n1} bins): {m1:.3f}; of the same height over depth and the same DX over depth ({n2} bins): {m2:.3f}")
    lead = A['t_onset'] - A['t_Bmax']
    L.append(f"   time from the largest B to the start: median {q(lead, 50):.2f} s")

    L.append('')
    L.append("runs with 30 starts or more whose median DX over depth at the start is 0.35 or less (candidates for a test of the network)")
    L.append("   run                    starts   B at start   DX/depth   depth (m)   height/DX     Hs     Tp     DX")
    cand = []
    for r in np.unique(S['run']):
        g = S['run'] == r
        if g.sum() >= 30 and q(S['res'][g], 50) <= 0.35:
            j = int(np.nonzero(R['run'] == r)[0][0])
            cand.append((q(S['res'][g], 50), f"   {D['names'][r]:22s} {int(g.sum()):6d}      {q(S['on'][g], 50):.3f}      {q(S['res'][g], 50):.3f}      {q(S['depth_onset'][g], 50):5.2f}       "
                                             f"{q(S['hdx'][g], 50):5.2f}    {R['Hs'][j]:5.2f}  {R['Tp'][j]:5.1f}  {R['dx'][j]:5.2f}"))
    L.extend(line for _, line in sorted(cand)[:25])
    L.append(f"   {len(cand)} of {n} runs")
    return L


def draw_figure(D, grid_test=None, floor=0.06):
    """The two-panel figure. Call figstyle.use() first. Returns the figure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R, W = D['R'], D['W']
    S = take(W, W['used'])
    none = R['starts'] == 0
    blue, orange = '#0072BD', '#D95319'
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.3), constrained_layout=True)

    ax = axs[0]
    ax.plot(R['hdx'][~none], 100 * R['share'][~none], 'o', ms=5.5, mfc=blue, mec='none', alpha=0.65, rasterized=True)
    ax.plot(R['hdx'][none], np.full(int(none.sum()), floor), 'o', ms=5.5, mfc='none', mec=blue, mew=0.9, alpha=0.8, rasterized=True)
    ax.axvline(1.0, color='k', ls=':', lw=1.2, zorder=0)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.8 * float(R['hdx'].min()), 1.25 * float(R['hdx'].max()))
    ax.set_ylim(0.04, 70)
    ax.set_yticks([floor, 0.1, 1, 10])
    ax.set_yticklabels(['0', '0.1', '1', '10'])
    xt = [t for t in (0.1, 0.2, 0.5, 1, 2, 5) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(xt)
    ax.set_xticklabels([f'{t:g}' for t in xt])
    ax.minorticks_off()
    ax.set_xlabel(r'grid cells per significant wave height, $H_s/\Delta x$')
    ax.set_ylabel(r'crests with a model onset (\%)')
    ax.set_title('(a) one point per simulation', loc='left')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=7, mfc=blue, mec='none', label='simulation with model breaking away from the shoreline'),
                       Line2D([], [], marker='o', ls='', ms=7, mfc='none', mec=blue, mew=1.0, label=f'simulation with none ({int(none.sum())} of {none.size})'),
                       Line2D([], [], color='k', ls=':', lw=1.2, label='one grid cell per significant wave height')],
              loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=1, handletextpad=0.4)

    ax = axs[1]
    rows = binned(S['hdx'], S['on'], HDX_EDGES)
    bc = np.array([np.sqrt(r[0] * r[1]) for r in rows])
    bbar = np.array([q(S['B_bar_onset'][(S['hdx'] >= r[0]) & (S['hdx'] < r[1])], 50) for r in rows])
    ax.plot(S['hdx'], S['on'], '.', ms=2.5, color='#8C8C8C', alpha=0.35, rasterized=True, zorder=1)
    if rows:
        ax.fill_between(bc, [r[3] for r in rows], [r[5] for r in rows], color='k', alpha=0.18, lw=0, zorder=2)
        ax.plot(bc, [r[4] for r in rows], 'k-', lw=2.2, zorder=3)
        ax.plot(bc, bbar, 'k:', lw=1.8, zorder=3)
        if D['pot']:
            prof = [q(S['B_onset'][(S['hdx'] >= r[0]) & (S['hdx'] < r[1])], 50) for r in rows]
            ax.plot(bc, prof, 'k-.', lw=1.8, zorder=3)
    hand = [Line2D([], [], marker='.', ls='', ms=9, color='#8C8C8C', label='model onset'),
            Line2D([], [], color='k', lw=2.2, label='median and quartiles'),
            Line2D([], [], color='k', lw=1.8, ls=':', label='median with the depth-averaged velocity')]
    if D['pot']:
        hand.append(Line2D([], [], color='k', lw=1.8, ls='-.', label="median with the model's own profile"))
    if grid_test:
        for mk, (name, pts) in zip('sD^v', sorted(grid_test.items())):
            g = np.asarray([(p[0], p[2] if D['pot'] else p[1]) for p in pts], float)
            ax.plot(g[:, 0], g[:, 1], mk + '-', ms=9, mfc='white', mec=orange, mew=2.0, color=orange, lw=1.5, zorder=4)
            hand.append(Line2D([], [], marker=mk, ms=9, mfc='white', mec=orange, mew=2.0, color=orange, lw=1.5, label='%s on %d grids' % (name, len(pts))))
    ax.axhline(0.85, color='k', ls='--', lw=1.2, zorder=0)
    ax.set_xscale('log')
    lo, hi = float(np.nanmin(S['hdx'])), float(np.nanmax(S['hdx']))
    ax.set_xlim(0.8 * lo, 1.6 * hi)
    ax.set_ylim(np.floor(float(np.nanmin(S['on'])) * 10) / 10 - 0.02, max(np.ceil(float(np.nanmax(S['on'])) * 10) / 10, 0.9) + 0.02)
    xt = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(xt)
    ax.set_xticklabels([f'{t:g}' for t in xt])
    ax.minorticks_off()
    ax.set_xlabel(r'grid cells per wave height at the model onset, $H/\Delta x$')
    ax.set_ylabel(r'$B$ at the model onset')
    ax.text(0.03, 0.85 + 0.012, r'$B = 0.85$', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=14)
    ax.set_title('(b) one point per model onset', loc='left')
    ax.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, handletextpad=0.4, columnspacing=1.2)
    return fig


def read_grid_test(path):
    """{name: [(height_over_dx, B_onset, B_pot_onset), ...]} from a small table: one row per run and grid."""
    out = {}
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r.get('run') or 'one simulation', []).append((float(r['height_over_dx']), float(r['B_onset']), float(r.get('B_pot_onset') or 'nan')))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='the --out folder of funwave_b.py')
    ap.add_argument('--min-depth', type=float, default=0.3, help='leave out starts in still water shallower than this (m)')
    ap.add_argument('--grid-test', help='table of runs repeated on several grids, drawn in panel (b)')
    ap.add_argument('--no-figure', action='store_true', help='print the summary only')
    a = ap.parse_args()
    folder = os.path.expanduser(a.folder)
    D = load(os.path.join(folder, 'funwave_b_runs.csv'), os.path.join(folder, 'funwave_b_waves.csv'), a.min_depth)
    lines = summary_lines(D)
    print('\n'.join(lines))
    with open(os.path.join(folder, 'funwave_b_summary.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\nwritten', os.path.join(folder, 'funwave_b_summary.txt'))
    if a.no_figure:
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import figstyle
    except ImportError as err:
        print(f'no figure: {err}')
        return
    figstyle.use()
    fig = draw_figure(D, read_grid_test(a.grid_test) if a.grid_test else None)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(folder, 'fig_funwave_sample.' + ext), dpi=200)
    plt.close(fig)
    print('written', os.path.join(folder, 'fig_funwave_sample.pdf'))


if __name__ == '__main__':
    main()
