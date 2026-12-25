#!/usr/bin/env python3
"""B at every crest of a few FUNWAVE-TVD runs against the still-water depth, from the files funwave_b.py writes.

    python3 plot_funwave_b.py ~/funwave_B exp2_tri_00152 exp2_tri_00256

One panel per run: every crest (grey), crests with FUNWAVE's breaking viscosity on the front face (plus signs) and
the first such output of each wave (diamonds). Writes fig_funwave_b.pdf and fig_funwave_b.png into the folder.
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', help='the --out folder of funwave_b.py')
    ap.add_argument('runs', nargs='+', help='run labels, e.g. exp2_tri_00152')
    ap.add_argument('--min-depth', type=float, default=0.3, help='leave out crests in still-water depth below this (m)')
    a = ap.parse_args()
    figstyle.use()
    with open(os.path.join(a.folder, 'funwave_b_waves.csv')) as fh:
        waves = list(csv.DictReader(fh))
    n = len(a.runs)
    fig, axs = plt.subplots(1, n, figsize=(7 * n, 6.3), sharey=True, constrained_layout=True, squeeze=False)
    lo, hi = 0.0, 1.0
    for ax, label, letter in zip(axs[0], a.runs, 'abcdefgh'):
        z = np.load(os.path.join(a.folder, label + '_crests.npz'))
        at = json.loads(str(z['attrs']))
        B, dep, nub = z['B'], z['depth'], z['nubrk_front']
        g = np.isfinite(B) & (dep >= a.min_depth)
        brk = g & (nub > 0)
        ax.plot(dep[g & ~brk], B[g & ~brk], '.', ms=2.0, color='#8C8C8C', alpha=0.35, rasterized=True, zorder=1)
        ax.plot(dep[brk], B[brk], '+', ms=4.5, mew=0.8, color=figstyle.COLORS['plunging'], alpha=0.8, rasterized=True, zorder=2)
        on = np.array([(float(w['depth_onset']), float(w['B_onset'])) for w in waves
                       if w['run'] == label and w['breaks'] == '1' and w['born_breaking'] == '0'] or np.zeros((0, 2)))
        on = on[np.isfinite(on).all(axis=1) & (on[:, 0] >= a.min_depth)] if on.size else on
        if on.size:
            ax.plot(on[:, 0], on[:, 1], 'D', ms=6.5, mfc='white', mec='k', mew=1.3, zorder=3)
            print(f'{label}: {int(g.sum())} crests, breaking viscosity starts on {len(on)} waves, median B there {np.median(on[:, 1]):.3f}')
        ax.axhline(0.85, color='k', ls='--', lw=1.2, zorder=0)
        ax.set_xscale('log')
        ax.set_xlim(max(10.5, 1.15 * float(np.nanmax(dep[g]))), 0.93 * a.min_depth)
        ticks = [t for t in (16, 8, 4, 2, 1, 0.5, 0.25) if a.min_depth <= t <= np.nanmax(dep[g]) * 1.1]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f'{t:g}' for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel('still-water depth at the crest (m)')
        ax.set_title(rf"({letter}) {label.replace('_', ' ')}, $H_s = {float(at.get('Hs', np.nan)):.2f}$ m, "
                     rf"$T_p = {float(at.get('PeakPeriod', np.nan)):.1f}$ s", loc='left')
        lo, hi = min(lo, float(np.nanmin(B[g]))), max(hi, float(np.nanmax(B[g])))
    axs[0, 0].set_ylim(np.floor(lo * 10) / 10 - 0.05, np.ceil(hi * 10) / 10 + 0.05)
    axs[0, 0].set_ylabel(r'$B = u_{\rm s}/C$ at the crest')
    hand = [Line2D([], [], marker='.', ls='', ms=10, color='#8C8C8C', label='crest without breaking viscosity'),
            Line2D([], [], marker='+', ls='', ms=9, mew=1.4, color=figstyle.COLORS['plunging'], label='breaking viscosity on the front'),
            Line2D([], [], marker='D', ls='', ms=6.5, mfc='white', mec='k', mew=1.3, label='start of the breaking viscosity')]
    fig.legend(handles=hand, loc='lower center', ncol=3, handletextpad=0.3, columnspacing=2.0, bbox_to_anchor=(0.5, -0.08))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(a.folder, 'fig_funwave_b.' + ext), dpi=200)
    print('written', os.path.join(a.folder, 'fig_funwave_b.pdf'))


if __name__ == '__main__':
    main()
