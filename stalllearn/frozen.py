"""Frozen monitors, with models loaded once."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from stalllearn import baselines as B
from stalllearn import resolver as R
from stalllearn.evaluation import (carrying_from_features, deployment_scores, gate_for, gated_scores,
                                   load_monitor_config)

# key -> (label shown in the demo, family)
MONITORS = (
    ("resolver_yield_lf", "Resolver, label-free", "resolver"),
    ("resolver_yield", "Resolver, label-calibrated", "resolver"),
    ("revisit", "Revisit", "behaviour"),
    ("cycle", "Cycle", "behaviour"),
    ("etd_novelty", "ETD-style novelty", "behaviour"),
    ("ast_si_rooms_ind", "AST, rooms", "telemetry"),
)


class FrozenMonitors:
    def __init__(self, artifacts):
        art = Path(artifacts)
        self.art = art
        self.thresholds = json.loads((art / "thresholds.json").read_text())
        self.cfg = load_monitor_config(art)
        self.resolver, meta = R.load(art / "resolver.pt")
        self.resolver.eval()
        self.drop = tuple(meta.get("drop", ()))
        self.gate_lf = gate_for(self.cfg, "resolver.pt", "labelfree")
        self.gate_cal = gate_for(self.cfg, "resolver.pt", "supervised")
        self.etd = None
        if (art / "etd.pt").exists():
            from stalllearn import etd as T
            self.etd, emeta = T.load(art / "etd.pt")
            self.etd_drop = tuple(emeta.get("drop", ()))
        self.monitors = [m for m in MONITORS if m[0] in self.thresholds
                         and (m[0] != "etd_novelty" or self.etd is not None)]

    def score(self, d):
        """Per-step beliefs and per-window scores and alarms for every monitor."""
        W, ends = int(d["window"]), np.asarray(d["win_end"], dtype=np.int64)
        beliefs = R.predict_beliefs(self.resolver, d, drop=self.drop)
        learned = R.learned_yield(beliefs, d)
        carrying = carrying_from_features(d)
        open_lf = R.gate_open(beliefs, carrying, self.gate_lf)
        open_cal = R.gate_open(beliefs, carrying, self.gate_cal)
        learned_sum = B.window_sum(learned, ends, W) if len(ends) else np.zeros(0)
        scores = {}
        if len(ends):
            scores["resolver_yield_lf"] = gated_scores(learned_sum, open_lf[ends])
            scores["resolver_yield"] = gated_scores(learned_sum, open_cal[ends])
            scores["revisit"] = B.window_mean(d["step_revisit"].astype(float), ends, W)
            scores["cycle"] = B.cycle_window_scores(d, W, ends)
            if "ast_si_rooms_ind" in self.thresholds:
                ast, _ = B.ast_si_scores(d, history=None, binding="rooms", factor="indicator")
                scores["ast_si_rooms_ind"] = B.window_mean(ast, ends, W)
            if self.etd is not None:
                from stalllearn import etd as T
                nov = T.novelty(self.etd, d, drop=self.etd_drop)
                scores["etd_novelty"] = -B.window_mean(nov, ends, W)
        keys = [m[0] for m in self.monitors]
        alarms = {k: (deployment_scores(d, scores[k]) >= float(self.thresholds[k])) if len(ends)
                  else np.zeros(0, bool) for k in keys}
        return dict(beliefs=beliefs, learned_step=learned, learned_sum=learned_sum,
                    exact_sum=B.window_sum(d["step_eig"].astype(float), ends, W) if len(ends) else np.zeros(0),
                    open_lf=open_lf, open_cal=open_cal, scores={k: scores.get(k, np.zeros(0)) for k in keys}, alarms=alarms,
                    held=carrying[ends] > 0 if len(ends) else np.zeros(0, bool))

    def levels(self):
        """Alarm levels in bits of window information for the two resolver operating points."""
        th = self.thresholds
        return dict(lf=-float(th["resolver_yield_lf"]) if "resolver_yield_lf" in th else None,
                    cal=-float(th["resolver_yield"]) if "resolver_yield" in th else None,
                    gate_lf=self.gate_lf, gate_cal=self.gate_cal)
