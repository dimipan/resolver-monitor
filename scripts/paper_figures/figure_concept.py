#!/usr/bin/env python3
"""Figure 1: repetition is not stalling. A generic two-by-two picture, drawn at the 5.5 in text width.

Rows separate repeated from new behaviour, and columns separate observations that carry information
about the answer from observations that do not. In each cell a small diagram shows what the agent does,
and stacked bars show its belief over four candidate answers after each step. The beliefs are exact
Bayesian updates (an unreliable source is correct with probability 0.75). The bottom strip summarises
the monitor.

    python scripts/paper_figures/figure_concept.py
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
import numpy as np
from common import TEXT_WIDTH, PALETTE, save_figure
from stalllearn import envs as E

Q = 0.75
B0 = np.array([0.0, 1 / 3, 1 / 3, 1 / 3])          # candidate A already ruled out
SEG = ['#0F4D92', '#3775BA', '#7FA8D6', '#C2D6EC']  # candidates A to D
GOOD, BAD = '#2E7D32', PALETTE['red_strong']

# (row, col): observations as (candidate, reading, noisy), behaviour sketch, monitor verdicts
CELLS = {
    (0, 0): dict(obs=[(2, E.R_KEY, True), (2, E.R_EMPTY, True), (2, E.R_KEY, True)], sketch='loop', node='C',
                 noisy=True, verdicts=[('repetition monitor', 'false alarm', BAD), ('resolver', 'no alarm', GOOD)]),
    (0, 1): dict(obs=[(0, E.R_EMPTY, False)] * 3, sketch='loop', node='A', ruled=True,
                 verdicts=[('repetition monitor', 'detects stall', GOOD), ('resolver', 'detects stall', GOOD)]),
    (1, 0): dict(obs=[(1, E.R_EMPTY, False), (2, E.R_EMPTY, True), (3, E.R_KEY, False)], sketch='chain',
                 node=['B', 'C', 'D'], noisy_idx=1,
                 verdicts=[('both monitors', 'quiet', GOOD), ('resolver', 'no alarm', GOOD)]),
    (1, 1): dict(obs=[(0, E.R_EMPTY, False)] * 3, sketch='chain', node=['A', 'A', 'A'], ruled=True,
                 verdicts=[('novelty monitor', 'missed stall', BAD), ('resolver', 'detects stall', GOOD)]),
}


def run_beliefs(obs):
    b, out, bits = B0.copy(), [B0.copy()], 0.0
    for room, reading, noisy in obs:
        if b[room] == 0:
            nb = b.copy()
        else:
            nb = E.bayes_update(b, E.likelihood(reading, room, dim=noisy, q=Q))
        bits += E.kl_bits(nb, b); out.append(nb); b = nb
    return out, bits


def node(ax, x, y, label, ruled=False, noisy=False):
    ax.add_patch(Circle((x, y), .17, facecolor='#EDEDED' if ruled else '#FFFFFF',
                        edgecolor=PALETTE['teal'] if noisy else '#4D4D4D', lw=.9,
                        ls=(0, (2, 1.2)) if noisy else '-', zorder=3))
    ax.text(x, y, label, ha='center', va='center', fontsize=6.5, weight='bold',
            color='#9A9A9A' if ruled else '#272727', zorder=4)


def sketch(ax, c):
    ax.set_xlim(0, 1.6); ax.set_ylim(0, 1); ax.axis('off'); ax.patch.set_alpha(0)
    if c.get('ruled'):
        ax.add_patch(FancyBboxPatch((.08, .2), 1.44, .6, boxstyle='round,pad=0,rounding_size=.12',
                                    facecolor='#F4F4F4', edgecolor='#BDBDBD', lw=.6, ls=(0, (3, 2))))
        ax.text(.8, .08, 'ruled out', ha='center', fontsize=5.5, color='#767676')
    if c['sketch'] == 'loop':
        node(ax, .8, .5, c['node'], c.get('ruled'), c.get('noisy'))
        ax.add_patch(FancyArrowPatch((.66, .62), (.94, .62), connectionstyle='arc3,rad=-1.6', arrowstyle='-|>',
                                     mutation_scale=5, lw=.7, color='#272727', zorder=2))
        ax.text(1.12, .5, '×3', fontsize=6, va='center', color='#272727')
    else:
        xs = [.3, .8, 1.3]
        for k, (x, lab) in enumerate(zip(xs, c['node'])):
            node(ax, x, .5, lab, c.get('ruled'), k == c.get('noisy_idx'))
        for xa, xb in zip(xs[:-1], xs[1:]):
            ax.add_patch(FancyArrowPatch((xa + .18, .5), (xb - .18, .5), arrowstyle='-|>', mutation_scale=5,
                                         lw=.7, color='#272727'))


def stacks(ax, beliefs, bits):
    n = len(beliefs)
    for k, b in enumerate(beliefs):
        y = n - 1 - k; left = 0.0
        for z in range(4):
            if b[z] > 0:
                ax.barh(y, b[z], left=left, height=.62, color=SEG[z], edgecolor='white', lw=.4)
                if b[z] >= .16:
                    ax.text(left + b[z] / 2, y, 'ABCD'[z], ha='center', va='center', fontsize=5,
                            color='white' if z < 2 else '#0F2E55')
            left += b[z]
    ax.set_xlim(0, 1); ax.set_ylim(-.6, n - .4); ax.patch.set_alpha(0)
    ax.set_yticks(range(n), ['step 3', 'step 2', 'step 1', 'before'])
    ax.tick_params(axis='y', length=0, labelsize=5.5, pad=1.5); ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(.5, -1.15, f'belief change {bits:.2f} bits', ha='center', va='center', fontsize=6, weight='bold',
            color=PALETTE['blue_main'] if bits > 1e-9 else '#767676')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', default='paper_figures')
    p.add_argument('--format', choices=['pdf', 'png', 'svg'], default='pdf')
    args = p.parse_args()
    fig = plt.figure(figsize=(TEXT_WIDTH, 2.55))
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis('off')
    L, R, T, Bm = .055, .995, .9, .19          # grid area in figure coordinates
    cw, ch = (R - L) / 2, (T - Bm) / 2
    heads = ['observations carry information', 'observations carry no information']
    for col in range(2):
        fig.text(L + cw * (col + .5), T + .045, heads[col], ha='center', va='center', fontsize=7.5, weight='bold')
    for row, lab in enumerate(['repeated\nbehaviour', 'new\nbehaviour']):
        fig.text(.024, T - ch * (row + .5), lab, ha='center', va='center', rotation=90, fontsize=7.5, weight='bold',
                 linespacing=1.1)
    for (row, col), c in CELLS.items():
        x0, y0 = L + cw * col, T - ch * (row + 1)
        stall = col == 1
        bg.add_patch(FancyBboxPatch((x0 + .006, y0 + .01), cw - .012, ch - .02,
                                    boxstyle='round,pad=0,rounding_size=.012',
                                    facecolor='#FBEDEC' if stall else '#EEF6EE', edgecolor='#D9D9D9', lw=.5))
        sketch(fig.add_axes([x0 + .01, y0 + .07, .155, ch - .14]), c)
        beliefs, bits = run_beliefs(c['obs'])
        stacks(fig.add_axes([x0 + .222, y0 + .105, .11, ch - .17]), beliefs, bits)
        for k, (who, what, color) in enumerate(c['verdicts']):
            yy = y0 + ch * .7 - k * .095
            fig.text(x0 + .343, yy, who, fontsize=6, color='#4D4D4D', va='center')
            fig.text(x0 + .343, yy - .04, what, fontsize=6.5, weight='bold', color=color, va='center')
    y, h = .015, .1
    specs = [(.01, .205, 'past runs labelled\nwith the final answer', '#F2F2F2', '#767676'),
             (.255, .2, 'resolver predicts the\nanswer step by step', '#D7E3F1', PALETTE['blue_main']),
             (.5, .215, 'change in prediction\nmeasures information', '#D7E3F1', PALETTE['blue_main']),
             (.76, .23, 'low total over a window,\nanswer still open: alarm', PALETTE['red_1'], PALETTE['red_strong'])]
    for x0, w, t, f, e in specs:
        fig.patches.append(FancyBboxPatch((x0, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012',
                                          transform=fig.transFigure, facecolor=f, edgecolor=e, lw=.7))
        fig.text(x0 + w / 2, y + h / 2, t, ha='center', va='center', fontsize=6.5, linespacing=1.1)
    for (xa, wa, *_), (xb, *_) in zip(specs[:-1], specs[1:]):
        fig.add_artist(FancyArrowPatch((xa + wa + .006, y + h / 2), (xb - .006, y + h / 2),
                                       transform=fig.transFigure, arrowstyle='-|>', mutation_scale=6, lw=.7,
                                       color='#4D4D4D'))
    out = Path(args.out_dir); save_figure(fig, out / f'concept.{args.format}'); plt.close(fig)


if __name__ == '__main__':
    main()
