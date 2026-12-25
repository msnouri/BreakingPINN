#!/usr/bin/env python3
"""The approach of the paper as a diagram: three kinds of data, one reconstruction, two tests.

    python3 plot_overview.py [folder]

Writes fig_overview.pdf and fig_overview.png into the folder (default: the current one).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import figstyle

BLUE, GREEN, ORANGE, GREY = '#DCE9F5', '#E8F3E0', '#FBE8D3', '#F2F2F2'
FIGSIZE = (11.83, 4.98)
# boxes as (left, top, right, bottom) in fractions of the figure, measured from the top left corner
PARTS = (
    ((0.018, 0.049, 0.307, 0.320), BLUE, 'Part 1: field',
     'Duck 2016 lidar, one cross-shore line,\n5.2 Hz; breaking labelled\nin infrared imagery'),
    ((0.018, 0.368, 0.307, 0.638), GREEN, 'Part 2: synthetic twin',
     'Simulated waves shoaling to breaking;\ntrue $B(t)$ known; sampled\nlike the lidar (line, rate, gaps)'),
    ((0.018, 0.684, 0.307, 0.956), ORANGE, 'Part 3: model data',
     'FUNWAVE-TVD simulations;\nvelocity beneath every crest known;\nbreaking imposed by the model'),
)
FLOW = (
    ((0.372, 0.344, 0.575, 0.653), 'PINN',
     'surface $\\eta(x,t)$ and potential\n$\\phi(x,z,t)$ from the observed\nsurface, potential-flow physics'),
    ((0.628, 0.344, 0.792, 0.653), '$B(t) = u_c/C$', 'at the crest,\nup to onset'),
    ((0.838, 0.344, 0.982, 0.653), 'Prediction', 'breaks if $B$\nexceeds a\nthreshold'),
)
TESTS = ('Test: does $B$ separate waves that break from steep waves that do not?\n'
         '(area under the ROC curve; 0.5 = no skill, 1 = perfect)\n'
         'With known velocities (Parts 2 and 3): does the reconstruction return $u_c$?')


def box(ax, rect, colour, title, body, title_size, body_size):
    x0, y0, x1, y1 = rect
    pad, aspect = 0.012, FIGSIZE[0] / FIGSIZE[1]           # the pad of the rounded box is taken off, so that its outline is rect
    ax.add_patch(FancyBboxPatch((x0 + pad, y0 + pad * aspect), x1 - x0 - 2 * pad, y1 - y0 - 2 * pad * aspect,
                                boxstyle=f'round,pad={pad},rounding_size=0.02', fc=colour, ec='k', lw=1.6, mutation_aspect=aspect))
    xm = 0.5 * (x0 + x1)
    ax.text(xm, y0 + 0.22 * (y1 - y0), title, ha='center', va='center', fontsize=title_size)
    ax.text(xm, y0 + 0.64 * (y1 - y0), body, ha='center', va='center', fontsize=body_size, linespacing=1.0)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='->', mutation_scale=20, lw=2.0, color='k', shrinkA=0, shrinkB=2))


def draw(title_size=16, body_size=12.5):
    """The diagram. Call figstyle.use() first. Returns the figure."""
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.axis('off')
    for rect, colour, title, body in PARTS:
        box(ax, rect, colour, title, body, title_size, body_size)
    for rect, title, body in FLOW:
        box(ax, rect, GREY, title, body, title_size, body_size)
    pinn = FLOW[0][0]
    target = (pinn[0], 0.5 * (pinn[1] + pinn[3]))
    for rect, *_ in PARTS:
        arrow(ax, (rect[2], 0.5 * (rect[1] + rect[3])), target)
    for a, b in zip(FLOW[:-1], FLOW[1:]):
        arrow(ax, (a[0][2], target[1]), (b[0][0], target[1]))
    ax.text(0.5 * (FLOW[0][0][0] + FLOW[-1][0][2]), 0.815, TESTS, ha='center', va='center', fontsize=body_size + 0.5, linespacing=1.15)
    return fig


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else '.'
    figstyle.use()
    matplotlib.rcParams['savefig.bbox'] = 'standard'
    fig = draw()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(folder, 'fig_overview.' + ext), dpi=200)
    plt.close(fig)
    print('written', os.path.join(folder, 'fig_overview.pdf'))


if __name__ == '__main__':
    main()
