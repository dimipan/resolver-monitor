"""Shared, read-only helpers for figures using frozen Resolver run artifacts.

Copy the paper_figures directory to <resolver_repo>/scripts/ and execute
from the repo root. Nothing here trains, calibrates, or writes inside runs/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

# Sized for a 5.5 in text block: figures are drawn at final width, so fonts print as set here.
TEXT_WIDTH = 5.5
PALETTE = {'blue_main': '#0F4D92', 'blue_secondary': '#3775BA', 'red_1': '#F6CFCB', 'red_2': '#E9A6A1',
           'red_strong': '#B64342', 'neutral': '#CFCECE', 'grey_dark': '#4D4D4D', 'teal': '#42949E'}
matplotlib.rcParams.update({'font.family': 'serif',
                            'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'TeX Gyre Termes', 'DejaVu Serif'],
                            'mathtext.fontset': 'stix', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.5, 'xtick.labelsize': 6.5,
                            'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                            'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from stalllearn import baselines as B
from stalllearn import resolver as R
from stalllearn.evaluation import (carrying_from_features, deployment_scores, gate_for,
                                   gated_scores, load_monitor_config)


def locate_seed(runs_root, seed):
    """runs_root is runs/ for HiddenKeyRooms or runs_ogb/<dataset>/ for an OGBench maze."""
    run = Path(runs_root) / f"seed_{seed}"
    req = (run / "data" / "test.npz", run / "artifacts" / "resolver.pt",
           run / "artifacts" / "thresholds.json")
    missing = [str(p) for p in req if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing run inputs: " + ", ".join(missing) +
                                ". Run the repository's training/evaluation pipeline first.")
    return run


def frozen_signals(run, compute_etd=False, compute_ast=False):
    """Exactly reuse runtime KL/gating/validation thresholds in stalllearn."""
    run = Path(run)
    d = dict(np.load(run / 'data' / 'test.npz', allow_pickle=False))
    art = run / 'artifacts'
    th = json.loads((art / 'thresholds.json').read_text())
    cfg = load_monitor_config(art)
    model, meta = R.load(art / 'resolver.pt')
    beliefs = R.predict_beliefs(model, d, drop=tuple(meta.get('drop', ())))
    learned = R.learned_yield(beliefs, d)
    gate = gate_for(cfg, 'resolver.pt', 'labelfree')
    opened = R.gate_open(beliefs, carrying_from_features(d), gate)
    ends, W = d['win_end'], int(d['window'])
    exact = B.window_sum(d['step_eig'], ends, W)
    estimate = B.window_sum(learned, ends, W)
    revisit = B.window_mean(d['step_revisit'].astype(float), ends, W)
    # Same frozen resolver at its two operating points: label-free and label-calibrated gate/threshold.
    opened_cal = R.gate_open(beliefs, carrying_from_features(d), gate_for(cfg, 'resolver.pt', 'supervised'))
    scores = {'revisit': revisit, 'resolver_yield_lf': gated_scores(estimate, opened[ends]),
              'resolver_yield': gated_scores(estimate, opened_cal[ends])}
    if compute_etd:
        f = art / 'etd.pt'
        if not f.exists():
            raise FileNotFoundError(f'{f}: required for the ETD panel; use --no-etd for timeline.')
        from stalllearn import etd as T
        net, emeta = T.load(f)
        novelty = T.novelty(net, d, drop=tuple(emeta.get('drop', ())))
        scores['etd_novelty'] = -B.window_mean(novelty, ends, W)
    if compute_ast:
        # 'AST, rooms' in the paper is the open/resolved-indicator variant (ast_si_rooms_ind).
        ast, _ = B.ast_si_scores(d, history=None, binding='rooms', factor='indicator')
        scores['ast_si_rooms_ind'] = B.window_mean(ast, ends, W)
    alarms = {}
    for method, score in scores.items():
        if method not in th:
            raise ValueError(f'Validation threshold {method} absent from {art / "thresholds.json"}')
        alarms[method] = deployment_scores(d, score) >= float(th[method])
    return dict(data=d, beliefs=beliefs, learned_step=learned, learned_entropy=R.belief_entropy_bits(beliefs),
                exact_sum=exact, learned_sum=estimate, revisit=revisit, scores=scores,
                alarms=alarms, threshold=th, gate=gate, opened=opened)


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {'Creator': None, 'Producer': None, 'CreationDate': None} if path.suffix == '.pdf' else {}
    fig.savefig(path, bbox_inches='tight', dpi=180, metadata=metadata)
    print(f'Wrote {path}')


def save_manifest(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Wrote {path}')


def finish_axes(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
