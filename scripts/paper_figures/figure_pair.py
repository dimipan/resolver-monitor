#!/usr/bin/env python3
"""Compact two-case figure for the main text, drawn at the 5.5 in text width.

Left: repeated probing of the noisy room (informative repetition). Right: held-out wandering in an
eliminated room (futile novelty). Each column shows the logged path, the 12-step window sums of exact
expected gain (evaluator only) and learned KL, and alarm strips at the frozen validation thresholds.
Episodes come from the selection rule in figure_trajectory.select_segment, which never reads monitor output.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import TEXT_WIDTH, locate_seed, frozen_signals, save_figure, save_manifest
from figure_trajectory import draw_map, select_segment, render_frames

BLUE, ORANGE, RED, GREY = '#2672b4', '#d28132', '#bb3547', '#e2e2e2'
ROWS = [('truth', 'exact stall*'), ('revisit', 'revisit'), ('etd_novelty', 'ETD novelty'),
        ('resolver_yield_lf', 'resolver, label-free'), ('resolver_yield', 'resolver, label-cal.')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root', default='runs')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--min-steps', type=int, default=16)
    p.add_argument('--out-dir', default='paper_figures')
    p.add_argument('--format', choices=['pdf', 'png', 'svg'], default='pdf')
    p.add_argument('--render-env', action='store_true', help='MiniGrid RGB frames instead of the pose diagram')
    args = p.parse_args()
    run = locate_seed(args.runs_root, args.seed)
    s = frozen_signals(run, compute_etd=True)
    d = s['data']; W = int(d['window']); eps = float(d['eps_window'])
    tau = -float(s['threshold']['resolver_yield_lf'])
    segs = [select_segment(d, mode, args.min_steps) for mode in ('probe_dim', 'wander_elim')]
    fig = plt.figure(figsize=(TEXT_WIDTH, 3.9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.75, 1.15, 1.0], left=.20, right=.99, top=.95, bottom=.09,
                          wspace=.42, hspace=.32)
    for col, seg in enumerate(segs):
        ei = seg['episode']; a = int(d['ep_offsets'][ei]); b = int(d['ep_offsets'][ei + 1])
        lo, hi = seg['local_start'], seg['local_end']; tmid = (lo + hi - 1) // 2
        ax = fig.add_subplot(gs[0, col])
        if args.render_env:
            ax.imshow(render_frames(d, ei, [tmid], args.seed)[tmid]); ax.axis('off')
        else:
            draw_map(ax, d, ei, tmid)
        ax.set_title(('(a) Informative repetition' if col == 0 else '(b) Futile novelty')
                     + f'  (q = {d["ep_noise_q"][ei]:.2f})', weight='bold')
        view_lo, view_hi = max(0, lo - W // 2), min(b - a, hi + W // 2)
        ids = np.flatnonzero((d['win_end'] >= a + view_lo) & (d['win_end'] < a + view_hi))
        tt = d['win_end'][ids] - a + 1
        ax = fig.add_subplot(gs[1, col])
        ax.plot(tt, s['exact_sum'][ids], color=BLUE, lw=1.1, label='exact expected gain*')
        ax.plot(tt, s['learned_sum'][ids], color=ORANGE, lw=1.1, label='learned KL sum')
        ax.axhline(eps, color=BLUE, ls='--', lw=.6); ax.axhline(tau, color=ORANGE, ls=':', lw=.8)
        ax.axvspan(lo + 1, hi, color=BLUE, alpha=.07, lw=0)
        ax.set_xlim(view_lo + .5, view_hi + .5); ax.set_ylim(bottom=-.02); ax.tick_params(labelbottom=False)
        ax.spines[['top', 'right']].set_visible(False)
        if col == 0:
            ax.set_ylabel(f'bits / {W} steps')
        else:
            ax.legend(frameon=False, loc='upper right')
        ax = fig.add_subplot(gs[2, col])
        for k, (key, _) in enumerate(ROWS):
            flag = d['win_label'][ids] == 1 if key == 'truth' else s['alarms'][key][ids]
            avail = d['win_label'][ids] >= 0 if key == 'truth' else np.ones(len(ids), bool)
            y = len(ROWS) - 1 - k
            ax.scatter(tt[avail], np.full(avail.sum(), y), s=5, c=GREY, marker='s', lw=0)
            ax.scatter(tt[avail & flag], np.full((avail & flag).sum(), y), s=7, c=RED, marker='s', lw=0)
        ax.axvspan(lo + 1, hi, color=BLUE, alpha=.07, lw=0)
        ax.set_ylim(-.6, len(ROWS) - .4); ax.set_xlim(view_lo + .5, view_hi + .5)
        ax.set_yticks(range(len(ROWS)), [lab for _, lab in ROWS][::-1] if col == 0 else [])
        ax.tick_params(axis='y', length=0); ax.set_xlabel('episode step')
        ax.spines[['top', 'right', 'left']].set_visible(False)
    out = Path(args.out_dir); save_figure(fig, out / f'trajectory_pair.{args.format}'); plt.close(fig)
    save_manifest(out / 'trajectory_pair_selection.json', dict(seed=args.seed, source=str(run), examples=[
        dict(**seg, episode_id=str(d['ep_id'][seg['episode']]), q=float(d['ep_noise_q'][seg['episode']]))
        for seg in segs], notes='illustrative cases chosen by a fixed rule, not performance estimates'))


if __name__ == '__main__':
    main()
