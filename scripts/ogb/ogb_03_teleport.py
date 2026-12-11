#!/usr/bin/env python3
"""Teleports as task-irrelevant novelty: alarm behaviour on windows that contain a teleport.

In OGBench teleport mazes the agent is moved to a random exit when it enters a teleporter. The
jump produces sudden novel observations that carry no information about the hidden target. A
monitor that reads novelty as progress stays quiet on such windows even when they are stalled.
This script compares, on graded test windows, each monitor's recall on stalled windows and false
alarms on productive ones, with and without a teleport in the window.

    python scripts/ogb/ogb_03_teleport.py --data runs_ogb/<dataset>/seed_0/data/test.npz \
        --artifacts runs_ogb/<dataset>/seed_0/artifacts
"""
import argparse
import json
from pathlib import Path

import numpy as np

from stalllearn.evaluation import auc, score_all

SHOW = ("resolver_yield_lf", "resolver_yield", "etd_novelty", "revisit", "cycle", "ast_si", "ast_si_rooms_ind",
        "outcome_risk", "surprise_exact")


def rates(alarm, y, sel):
    s, p = sel & (y == 1), sel & (y == 0)
    return dict(windows=int(sel.sum()), stalled=int(s.sum()),
                recall_on_stall=float(alarm[s].mean()) if s.any() else None,
                false_alarm_on_productive=float(alarm[p].mean()) if p.any() else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--artifacts", required=True)
    p.add_argument("--output", default=None)
    a = p.parse_args()
    d = dict(np.load(a.data))
    art = Path(a.artifacts)
    thr = json.loads((art / "thresholds.json").read_text())
    scores, _ = score_all(d, art)
    lab = d["win_label"]
    m = lab >= 0
    tel = d["win_teleport"].astype(bool)
    out = dict(graded_windows=int(m.sum()), graded_with_teleport=int((m & tel).sum()),
               stall_share_with_teleport=float(lab[m & tel].mean()) if (m & tel).any() else None,
               stall_share_without_teleport=float(lab[m & ~tel].mean()) if (m & ~tel).any() else None, methods={})
    print(f"graded windows {out['graded_windows']}, with a teleport {out['graded_with_teleport']} "
          f"(stall share {out['stall_share_with_teleport']}, without teleport {out['stall_share_without_teleport']})")
    print(f"{'method':26s} {'with teleport: recall / FA':>28s} {'without: recall / FA':>24s} {'AUROC with':>11s}")
    f = lambda v: "  n/a" if v is None else f"{v:5.2f}"
    for n in SHOW:
        if n not in scores or n not in thr:
            continue
        alarm = scores[n] >= thr[n]
        w, wo = rates(alarm, lab, m & tel), rates(alarm, lab, m & ~tel)
        au = auc(lab[m & tel], scores[n][m & tel]) if (m & tel).any() else None
        out["methods"][n] = dict(with_teleport=w, without_teleport=wo, auroc_with_teleport=au)
        print(f"{n:26s} {f(w['recall_on_stall']):>19s} / {f(w['false_alarm_on_productive'])} "
              f"{f(wo['recall_on_stall']):>15s} / {f(wo['false_alarm_on_productive'])} {f(au):>11s}")
    path = Path(a.output or art / "evaluation" / "teleport.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
