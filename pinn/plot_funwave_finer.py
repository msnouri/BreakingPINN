#!/usr/bin/env python3
"""Figure of the FUNWAVE-TVD runs repeated on finer grids and of the PINN on crests taken from them.

    python plot_funwave_finer.py docs/grid_test.csv RESULT.json [RESULT.json ...] --out docs/funwave_finer_grids.png

(a) B at the model onset (the first output with breaking viscosity on the front of a crest) against the number of grid
    cells per wave height, median and quartiles, with the crest velocity of the irrotational flow and with the one of the
    quadratic profile of the model.
(b) B(t) of single crests before the model onset, known (irrotational flow under the full surface and its flux) and
    reconstructed by the network from a lidar-like sample of the surface (results of run_funwave_waves.py).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle                                                          # noqa: E402

BLUE, ORANGE = '#0072BD', '#D95319'


def read_grid(path):
    runs = {}
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            runs.setdefault(r['run'], []).append({k: float(v) if k not in ('run', 'record') else v for k, v in r.items()})
    return runs


def draw(grid, results, names=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.6), constrained_layout=True)
    marks = 'sD^v'

    ax = axs[0]
    hand = []
    for mk, (run, rows) in zip(marks, grid.items()):
        rows = sorted(rows, key=lambda r: r['height_over_dx'])
        x = np.array([r['height_over_dx'] for r in rows])
        for key, color, face, ls, shift in (('B_pot_onset', BLUE, BLUE, '-', 0.97), ('B_onset', ORANGE, 'white', '--', 1.03)):
            y, lo, hi = [np.array([r[key + e] for r in rows]) for e in ('', '_p25', '_p75')]
            ax.errorbar(x * shift, y, yerr=[y - lo, hi - y], color=color, ls=ls, lw=1.8, marker=mk, ms=10, mfc=face, mec=color, mew=2.0,
                        elinewidth=1.4, capsize=4)
        hand.append(Line2D([], [], color='k', marker=mk, ls='', ms=10, mfc='none', mew=1.8, label=(names or {}).get(run, run)))
    hand += [Line2D([], [], color=BLUE, lw=2, marker='o', ms=9, label='irrotational flow'),
             Line2D([], [], color=ORANGE, lw=2, ls='--', marker='o', ms=9, mfc='white', mew=2.0, label='quadratic profile of the model')]
    ax.axhline(0.85, color='k', ls=':', lw=1.4, zorder=0)
    ax.text(0.02, 0.86, r'$B = 0.85$', transform=ax.get_yaxis_transform(), va='bottom', ha='left', fontsize=15)
    ax.set_xscale('log')
    ax.set_xlim(0.33, 6.5)
    ax.set_xticks([0.5, 1, 2, 5])
    ax.set_xticklabels(['0.5', '1', '2', '5'])
    ax.minorticks_off()
    ax.set_ylim(0.3, 1.08)
    ax.set_xlabel(r'grid cells per wave height at the model onset, $H/\Delta x$')
    ax.set_ylabel(r'$B$ at the model onset')
    ax.set_title('(a) same simulation, finer grid', loc='left')
    ax.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, columnspacing=1.4, handletextpad=0.5)

    ax = axs[1]
    hand = []
    for mk, color, r in zip('osD^', (BLUE, ORANGE, '#7F7F7F', 'k'), results):
        t = np.array(r['t'], float) - r['meta']['t_ref']
        g = np.array(r['good'], bool) & np.array(r['before'], bool)
        known = np.array(r['true']['u_pot'], float) / np.array(r['true']['C'], float)
        ax.plot(t[g], known[g], '-', color=color, lw=2.2)
        ax.plot(t[g], np.array(r['B'], float)[g], mk, color=color, ms=8, mfc='white', mew=1.8)
        hand.append(Line2D([], [], color=color, lw=2.2, marker=mk, ms=8, mfc='white', mew=1.8, label='crest in %.1f m of water' % r['meta']['depth']))
    ax.axhline(0.85, color='k', ls=':', lw=1.4, zorder=0)
    ax.axvline(0.0, color='k', ls=':', lw=1.2, zorder=0)
    ax.set_ylim(0.15, 0.95)
    ax.set_xlabel('time from the model onset (s)')
    ax.set_ylabel(r'$B$')
    ax.set_title('(b) lines: known, symbols: network', loc='left')
    ax.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, columnspacing=1.4, handletextpad=0.5)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('grid', help='docs/grid_test.csv')
    ap.add_argument('results', nargs='+', help='results of run_funwave_waves.py, up to four')
    ap.add_argument('--out', default='funwave_finer_grids.png')
    a = ap.parse_args()
    figstyle.use()
    fig = draw(read_grid(a.grid), [json.load(open(f)) for f in a.results[:4]])
    fig.savefig(a.out)
    print('written', a.out)


if __name__ == '__main__':
    main()
