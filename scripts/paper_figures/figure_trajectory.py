from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from common import locate_seed, frozen_signals, finish_axes, save_figure, save_manifest
from stalllearn import envs as E

METHODS = [('win_label', 'Exact stall label'), ('revisit', 'Revisit'),
           ('etd_novelty', 'ETD novelty'), ('resolver_yield_lf', 'Resolver (label-free)')]


def select_segment(d, mode, min_steps, q_holdout=(0.75, 0.85)):
    """Predeclared illustrative mechanism examples, never selected by resolver output.

    Require Z open at segment start; a productive-probe interval has >=0.1 bits
    exact expected information with revisit >=0.5; a futile-wander interval has
    <=0.02 bits with revisit <=0.4. These exact quantities are evaluator-only
    criteria identifying *types of cases*, not a selection of successful forecasts.
    The longest eligible segment is taken, without examining the learned monitor.
    """
    off = d['ep_offsets']
    candidates = []
    for ei in range(len(off) - 1):
        if not np.any(np.isclose(d['ep_noise_q'][ei], q_holdout)):
            continue
        a, b = map(int, (off[ei], off[ei+1]))
        modes = d['step_mode_eff'][a:b]
        changes = np.r_[0, np.flatnonzero(modes[1:] != modes[:-1])+1, len(modes)]
        for lo, hi in zip(changes[:-1], changes[1:]):
            if modes[lo] != mode or hi-lo < min_steps:
                continue
            st, en = a+lo, a+hi
            task_open = (int(d['step_key_open_before'][st]) == 1 and
                         float(d['step_prior_entropy'][st]) > 0.05)
            exact_gain = float(d['step_eig'][st:en].sum())
            revisit = float(d['step_revisit'][st:en].mean())
            if mode == 'probe_dim':
                illustrative = exact_gain >= 0.1 and revisit >= 0.5
            else:
                illustrative = exact_gain <= 0.02 and revisit <= 0.4
            if task_open and illustrative:
                candidates.append((int(hi-lo), ei, int(lo), int(hi)))
    if not candidates:
        raise RuntimeError(f'No {mode!r} segment >= {min_steps} steps with held-out q. '
                           'Try --min-steps 12 or inspect the test split.')
    # Longest eligible segment (ties: lowest episode index), so that the trailing window clears
    # readings taken before the segment and most of the segment's windows show the behaviour itself.
    # Prefer segments that start after the first full window, so every plotted step has a window.
    late = [c for c in candidates if c[2] >= int(d['window'])]
    candidates = late or candidates
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    n, ei, lo, hi = candidates[0]
    return dict(mode=mode, episode=ei, local_start=lo, local_end=hi,
                duration=n, eligible_segments=len(candidates),
                selection='longest eligible segment; test episodes, q in {0.75,0.85}, fixed min length; no monitor-output filtering')


def draw_map(ax, d, ei, timestep):
    off = d['ep_offsets']
    a, b = int(off[ei]), int(off[ei+1]); t = a + timestep
    # Actual occupied cells from the fixed HiddenKeyRooms map, not a learned spatial model.
    floor = set((x, E.CORRIDOR_Y) for x in range(E.CORRIDOR_X[0], E.CORRIDOR_X[1]+1))
    for room in range(E.N_ROOMS):
        for x in range(E.ROOM_X[room][0], E.ROOM_X[room][1]+1):
            for y in range(E.ROOM_Y[room][0], E.ROOM_Y[room][1]+1):
                floor.add((x,y))
        floor.add(E.DOORWAYS[room])
    floor.add(E.DOOR_POS); floor.add(E.GOAL_POS)
    for x in range(E.WIDTH):
        for y in range(E.HEIGHT):
            color = '#f8f8f7' if (x,y) in floor else '#353738'
            ax.add_patch(Rectangle((x-.5,y-.5), 1,1, facecolor=color, edgecolor='#ccccca', linewidth=.25))
    for room, (x,y) in enumerate(E.CENTRES):
        ax.text(x,y, 'ABCD'[room], ha='center',va='center',fontsize=11, weight='bold',color='#666')
    dim=int(d['ep_dim_room'][ei]); dx,dy=E.CENTRES[dim]
    ax.add_patch(Rectangle((dx-1.48,dy-1.48),2.96,2.96,fill=False,edgecolor='#d78322',linestyle='--',lw=1.6))
    ax.text(11,5,'D',ha='center',va='center',color='#8a7e24',fontsize=8)
    ax.text(12,5,'G',ha='center',va='center',color='#328e62',fontsize=8)
    xs=d['step_x'][a:t+1]; ys=d['step_y'][a:t+1]
    ax.plot(xs,ys,color='#b7bfc6',lw=1.6,alpha=.9)
    ax.plot(xs[-min(12,len(xs)):],ys[-min(12,len(ys)):],color='#2b78b8',lw=2.0,alpha=.8)
    x,y=int(d['step_x'][t]),int(d['step_y'][t]); direction=int(d['step_direction'][t])
    ax.scatter([x],[y],s=65,c='#cd434c',zorder=4,edgecolor='white',linewidth=.8)
    vx,vy=E.DIR_VEC[direction]
    ax.arrow(x,y,vx*.53,vy*.53,head_width=.28,head_length=.24,color='#cd434c',length_includes_head=True,zorder=5)
    ax.set_xlim(-.6, E.WIDTH-.4);ax.set_ylim(E.HEIGHT-.4,-.6)
    ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)


def render_frames(d, ei, ts, seed):
    """Optional genuine MiniGrid frames, obtained by replaying logged actions.

    The raw RGB renders show the full environment (including hidden world objects)
    for VISUAL CONTEXT ONLY; no monitor sees the rendered frames. The replay
    verifies episode-level ground truth and each logged pose to prevent drift.
    """
    from importlib.util import find_spec
    if find_spec('minigrid') is None:
        raise ImportError('Install minigrid to use --render-env; otherwise use the default top-down frames.')
    a = int(d['ep_offsets'][ei]); b = int(d['ep_offsets'][ei+1])
    env = E.env_class()(noise_levels=(0.7,0.75,0.8,0.85), max_steps=120, render_mode='rgb_array')
    result = {}
    try:
        env.reset(seed=300_000 + 1_000_000*seed + ei)
        u = env.unwrapped
        if (int(u.key_room) != int(d['ep_key_room'][ei]) or
            int(u.dim_room) != int(d['ep_dim_room'][ei]) or
            not np.isclose(float(u.noise_q),float(d['ep_noise_q'][ei]))):
            raise RuntimeError('Replay metadata does not match logged episode. Use top-down reconstruction instead.')
        for t in range(0,max(ts)+1):
            _, _, _, _, info = env.step(int(d['step_action'][a+t]))
            pos = tuple(map(int,u.agent_pos))
            if pos != (int(d['step_x'][a+t]),int(d['step_y'][a+t])):
                raise RuntimeError(f'Replay pose mismatch at t={t}: {pos}, expected log. '
                                   'Check custom collection seeds/noise levels; use schematic frames instead.')
            if (int(info['reading']) != int(d['step_reading'][a+t]) or
                int(info['observed_room']) != int(d['step_observed_room'][a+t])):
                raise RuntimeError(f'Replay observation mismatch at step {t}; '
                                   'world rendering must not be represented as the recorded episode.')
            if t in ts:
                result[t] = env.render().copy()
    finally:
        env.close()
    return result
