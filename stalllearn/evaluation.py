"""Window-level scores for every monitor, and the metrics used to compare them.

Per-step signals are computed once (`step_signals`); window scores for any window
length are then cheap (`window_scores`), which is what the window-length curves use.

The proposed monitor (`resolver_yield_lf`) is gated by its own belief: a window whose last step
has resolver entropy <= gate_entropy_bits (artifacts/monitor_config.json), or where the key
is held, gets the lowest possible stall score. Metrics are reported on graded windows and,
in a `deploy` block, on all windows under the deployment protocol (every monitor is silent
while the key is held; windows after Z is settled are negatives).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from stalllearn import baselines as B
from stalllearn.features import CELLS, FEATURE_SLICES, REGIMES, window_matrix

METHODS = (
    "revisit", "cycle", "etd_novelty", "ast_si", "ast_si_rooms_ind",
    "outcome_risk", "prover_adv_learned", "surprise_exact", "ton_exact",
    "ton_learned", "entropy_drop_exact", "entropy_drop_learned",
    "resolver_yield_allz", "resolver_yield_ungated", "resolver_yield", "resolver_yield_lf",
)
AST_VARIANTS = dict(ast_si=(None, "milestone", "volume"),
                    ast_si_rooms_ind=(None, "rooms", "indicator"))
# method -> (model file, calibration of its entropy gate: None = no gate, "supervised", "labelfree")
RESOLVERS = dict(resolver_yield_lf=("resolver.pt", "labelfree"),             # proposed: no stall labels anywhere
                 resolver_yield=("resolver.pt", "supervised"),               # same model, label-calibrated
                 resolver_yield_ungated=("resolver.pt", None),               # ablation: no entropy gate
                 resolver_yield_allz=("resolver_allz.pt", None))
LABELFREE_METHODS = tuple(n for n, (_, g) in RESOLVERS.items() if g == "labelfree")
LF_ACCURACY = 0.99   # label-free gate: shut only where the resolver's top answer is right >= 99% (hindsight Z)
LF_QUANTILE = 0.95   # label-free tau: 95th percentile of window information on windows with no reading
GATE_OFFSET = 1e3  # bits; larger than any window sum, so gated windows rank below every open one
GATE_GRID = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)  # bits; candidates for the entropy gate
MONITOR_CONFIG = "monitor_config.json"
TREE_METHODS = ("outcome_risk",)
DESCRIPTIONS = dict(
    revisit="episodic novelty: share of window poses seen before (task-agnostic)",
    cycle="local loop detector: 1 - distinct poses / window",
    etd_novelty="ETD-style episodic novelty: learned temporal-distance embedding (symmetric metric), task-agnostic",
    ast_si="AST SI-perp, milestone binding (KEY resolves only at pickup), unbounded history",
    ast_si_rooms_ind="AST SI-perp, room binding, open/resolved indicator instead of (1 - v); deployable",
    outcome_risk="learned prefix monitor trained on episode failure (PrefixGuard-style, not PrefixGuard)",
    prover_adv_learned="PAV-style progress: GRU-predicted value of a belief-greedy prover; minus value gained in window",
    ton_learned="answer-conditioned gain (Ton et al., 2025) from the resolver's beliefs: window sum of "
                 "log2 b_t(z*) - log2 b_{t-1}(z*); needs the true Z at test time",
    ton_exact="answer-conditioned gain from the exact posterior; needs Z and the observation model",
    surprise_exact="exact Bayesian surprise KL(b*_t || b*_{t-1}) summed over the window; needs the observation model",
    entropy_drop_learned="entropy reduction H(b_{t-1}) - H(b_t) of the resolver's beliefs summed over the window "
                          "(the per-turn gain of entropy-based progress measures); no Z needed",
    entropy_drop_exact="entropy reduction of the exact posterior summed over the window; needs the observation model",
    resolver_yield_lf="PROPOSED: minus summed learned surprise, silent while the resolver's own belief entropy "
                       "<= gate or the key is held; resolver trained on the key room only, on episodes whose log "
                       "records it, no action inputs; gate and threshold set without stall labels",
    resolver_yield="resolver_yield_lf with the gate and threshold set on validation stall labels "
                    "(supervised calibration reference)",
    resolver_yield_ungated="ABLATION: resolver_yield without the entropy gate",
    resolver_yield_allz="ABLATION: resolver trained on every episode's key room (including episodes that never "
                         "reveal it), no entropy gate",
)
ORACLE_OR_LABEL_METHODS = ("ton_learned", "ton_exact", "surprise_exact", "entropy_drop_exact")


def env_of(d):
    """Environment a dataset was built from ('hiddenkeyrooms' unless the file says otherwise)."""
    return str(d["env"]) if "env" in d else "hiddenkeyrooms"


def load_monitor_config(artifacts_dir):
    """Gate settings saved by 03_train.py. Missing file -> no entropy gate."""
    path = Path(artifacts_dir) / MONITOR_CONFIG
    if path.exists():
        return json.loads(path.read_text())
    return dict(gate_entropy_bits=0.0, note="no monitor_config.json: entropy gate disabled")


def carrying_from_features(d):
    """Key-held flag exactly as the monitor sees it (first task-frame feature)."""
    return d["step_X"][:, FEATURE_SLICES["task_frame"].start]


def gated_scores(window_sums, open_at_end):
    """Stall score = minus window information; windows the monitor itself considers settled
    are pushed below every open window (they can never alarm)."""
    return -np.asarray(window_sums, float) - GATE_OFFSET * (~np.asarray(open_at_end, bool))


def gate_for(cfg, fname, mode):
    """Entropy gate (bits) of a model file under a calibration mode, from monitor_config.json."""
    g = cfg.get("gates", {}).get(fname, {}).get(mode)
    if g is None and fname == "resolver.pt" and mode == "supervised":
        g = cfg.get("gate_entropy_bits")
    return float(g or 0.0)


def step_signals(d, artifacts_dir, with_resolver=True, gate_bits=None):
    """Per-step quantities every window score is built from.

    gate_bits: override every entropy gate; None reads monitor_config.json."""
    from stalllearn import resolver as R
    s = dict(revisit=d["step_revisit"].astype(float))
    for name, (hist, binding, factor) in AST_VARIANTS.items():
        s[name], rank = B.ast_si_scores(d, history=hist, binding=binding, factor=factor)
        if name == "ast_si":
            s["ast_rank_frac"] = rank
    if with_resolver:
        art = Path(artifacts_dir)
        cfg = load_monitor_config(art)
        carrying = carrying_from_features(d)
        cache = {}
        for name, (fname, gated) in RESOLVERS.items():
            if not (art / fname).exists():
                continue
            if fname not in cache:
                model, meta = R.load(art / fname)
                beliefs = R.predict_beliefs(model, d, drop=tuple(meta.get("drop", ())))
                cache[fname] = (beliefs, R.learned_yield(beliefs, d))
            beliefs, y = cache[fname]
            s[name] = y
            s[f"{name}_beliefs"] = beliefs
            # per-step "Z still open" according to the monitor itself
            g = gate_bits if gate_bits is not None else (gate_for(cfg, fname, gated) if gated else None)
            s[f"{name}_open"] = (R.gate_open(beliefs, carrying, g) if gated
                                 else np.ones(len(y), dtype=bool))
        if "resolver.pt" in cache:
            # answer-conditioned references (Ton et al., 2025): need the true Z at test time
            s["ton_learned"] = R.answer_log_gain(cache["resolver.pt"][0], d)
            s["entropy_drop_learned"] = R.entropy_drop_steps(cache["resolver.pt"][0], d)
    s["ton_exact"] = R.answer_log_gain(d["step_belief"].astype(float), d)
    s["surprise_exact"] = d["step_kl"].astype(float)
    s["entropy_drop_exact"] = d["step_net"].astype(float)
    from stalllearn import prover as P
    art = Path(artifacts_dir)
    if with_resolver and (art / "prover_value.pt").exists():
        from stalllearn import resolver as R
        model, meta = R.load(art / "prover_value.pt")
        s["prover_l_after"], s["prover_l_before"] = P.predict_value(model, d, drop=tuple(meta.get("drop", ())))
    if with_resolver and (art / "etd.pt").exists():
        from stalllearn import etd as T
        net, meta = T.load(art / "etd.pt")
        s["etd_novelty"] = T.novelty(net, d, drop=tuple(meta.get("drop", ())))
    return s


def window_scores(d, steps, ends, window, artifacts_dir=None, trees=True):
    """Dict method -> score per window (higher = more stalled)."""
    ends = np.asarray(ends)
    out = dict(revisit=B.window_mean(steps["revisit"], ends, window),
               cycle=B.cycle_window_scores(d, window, ends))
    for name in AST_VARIANTS:
        out[name] = B.window_mean(steps[name], ends, window)
    for name in RESOLVERS:
        if name in steps:
            # gated variants are silent where the monitor itself says Z is settled
            out[name] = gated_scores(B.window_sum(steps[name], ends, window), steps[f"{name}_open"][ends])
    from stalllearn import prover as P
    for name in ("ton_learned", "ton_exact", "surprise_exact", "entropy_drop_learned", "entropy_drop_exact"):
        if name in steps:
            out[name] = -B.window_sum(steps[name], ends, window)
    if "prover_l_after" in steps:
        out["prover_adv_learned"] = -P.window_progress(steps["prover_l_after"], steps["prover_l_before"], ends, window)
    if "etd_novelty" in steps:
        out["etd_novelty"] = -B.window_mean(steps["etd_novelty"], ends, window)
    primary = int(d["window"]) == window and len(ends) == len(d["win_end"]) and np.array_equal(ends, d["win_end"])
    if trees and primary and artifacts_dir is not None:
        Xw = window_matrix(d)
        for name in TREE_METHODS:
            path = Path(artifacts_dir) / f"{name}.joblib"
            if path.exists():
                out[name] = joblib.load(path).predict_proba(Xw)[:, 1]
    return out


def score_all(d, artifacts_dir):
    steps = step_signals(d, artifacts_dir)
    return window_scores(d, steps, d["win_end"], int(d["window"]), artifacts_dir), steps


def _resolver_beliefs(d, artifacts_dir, fname):
    from stalllearn import resolver as R
    model, meta = R.load(Path(artifacts_dir) / fname)
    beliefs = R.predict_beliefs(model, d, drop=tuple(meta.get("drop", ())))
    return beliefs, R.learned_yield(beliefs, d)


def calibrate_labelfree(d, artifacts_dir, fname="resolver.pt", grid=GATE_GRID):
    """Set the entropy gate and alarm threshold on a validation split without stall labels.

    Gate: the largest candidate such that, on validation steps with the key not yet held and
    resolver entropy at or below it, the resolver's top answer equals the hindsight Z in at
    least LF_ACCURACY of steps (only Z is used). Threshold: the LF_QUANTILE quantile of the
    window information on windows that contain no reading at all (zero information by
    construction, identified from the observation features) while the gate is open."""
    from stalllearn import resolver as R
    beliefs, y = _resolver_beliefs(d, artifacts_dir, fname)
    H = R.belief_entropy_bits(beliefs)
    z = np.repeat(d["ep_key_room"], np.diff(d["ep_offsets"]))
    right = beliefs.argmax(1) == z
    open_q = d["step_key_open_before"] == 1
    gate, table = 0.0, {}
    for g in sorted(grid):
        sel = open_q & (H <= g)
        acc = float(right[sel].mean()) if sel.sum() >= 50 else None
        table[str(g)] = dict(steps=int(sel.sum()), accuracy=acc)
        if g == 0.0 or acc is None:
            continue
        if acc < LF_ACCURACY:
            break
        gate = float(g)
    ends, W = d["win_end"], int(d["window"])
    no_reading = d["step_X"][:, FEATURE_SLICES["observed_room"].start] == 1
    no_ev = B.window_sum(no_reading.astype(float), ends, W) >= W - 1e-9
    sel = no_ev & R.gate_open(beliefs, carrying_from_features(d), gate)[ends]
    sums = B.window_sum(y, ends, W)
    tau = float(np.quantile(sums[sel], LF_QUANTILE)) if sel.sum() >= 30 else None
    return dict(gate=gate, tau=tau, no_reading_windows=int(sel.sum()), gate_table=table,
                accuracy_target=LF_ACCURACY, quantile=LF_QUANTILE)


def select_gate(d, artifacts_dir, grid=GATE_GRID, fname="resolver.pt"):
    """Choose the resolver's entropy gate on a validation split.

    For each candidate gate, the alarm threshold is set as for every monitor (F1 on graded
    windows); the gate is the one with the best F1 on all windows under the deployment
    protocol, since it only acts once Z may be settled. Ties go to the smaller gate."""
    from stalllearn import resolver as R
    beliefs, y = _resolver_beliefs(d, artifacts_dir, fname)
    sums = B.window_sum(y, d["win_end"], int(d["window"]))
    carrying = carrying_from_features(d)
    lab = d["win_label"]
    m = lab >= 0
    table = {}
    for g in grid:
        sc = gated_scores(sums, R.gate_open(beliefs, carrying, g)[d["win_end"]])
        thr, f1g = best_f1_threshold(lab[m], sc[m])
        dep = deployment_scores(d, sc)
        table[str(g)] = dict(threshold=thr, f1_graded=f1g, auroc_all_windows=auc(d["win_label_deploy"], dep),
                             f1_all_windows=float(f1_score(d["win_label_deploy"], dep >= thr, zero_division=0)))
    best = max(grid, key=lambda g: (round(table[str(g)]["f1_all_windows"], 4), -g))
    return float(best), table


def best_f1_threshold(y, score):
    qs = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 197)))
    f1 = [f1_score(y, score >= q, zero_division=0) for q in qs]
    return float(qs[int(np.argmax(f1))]), float(max(f1))


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def ap(y, s):
    y = np.asarray(y)
    return float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else None


def method_metrics(d, score, threshold, holdout_modes=()):
    lab = d["win_label"]
    m = lab >= 0
    y, sc = lab[m], score[m]
    rec = d["win_recurrent"][m].astype(bool)
    cell = d["win_cell"][m]
    mode = d["win_mode_eff"][m]
    alarm = sc >= threshold
    out = dict(auroc=auc(y, sc), auprc=ap(y, sc),
               auroc_within_recurrent=auc(y[rec], sc[rec]),
               auroc_within_novel=auc(y[~rec], sc[~rec]),
               f1_at_val_threshold=float(f1_score(y, alarm, zero_division=0)),
               alarm_rate_by_cell={c: (float(alarm[cell == i].mean()) if (cell == i).any() else None)
                                   for i, c in enumerate(CELLS)},
               alarm_rate_by_mode={})
    for md in np.unique(mode):
        k = mode == md
        out["alarm_rate_by_mode"][str(md)] = dict(
            windows=int(k.sum()), held_out=str(md) in holdout_modes,
            stall_share=float(y[k].mean()),
            recall_on_stall=(float(alarm[k & (y == 1)].mean()) if (k & (y == 1)).any() else None),
            false_alarm_on_productive=(float(alarm[k & (y == 0)].mean()) if (k & (y == 0)).any() else None))
    # graded-window operating point
    out["recall_on_stall"] = float(alarm[y == 1].mean()) if (y == 1).any() else None
    out["false_alarm_on_productive"] = float(alarm[y == 0].mean()) if (y == 0).any() else None
    if "win_regime" in d:
        out["deploy"] = deploy_metrics(d, score, threshold)
    return out


def deployment_scores(d, score):
    """Deployment protocol shared by every monitor: no alarm while the key is held (an
    observable task-frame input). Applied on top of each monitor's own score."""
    held = carrying_from_features(d)[d["win_end"]] > 0
    return np.asarray(score, float) - GATE_OFFSET * held


def deploy_metrics(d, score, threshold):
    """Score every window, as a deployed monitor would be.

    Every monitor follows the deployment protocol (silent while the key is held). Windows
    outside the epistemic regime are negatives, since an epistemic-stall monitor should be
    quiet once Z is settled. Reports AUROC on all windows, alarm rates per regime, the
    false-alarm rate once the key room is settled but the key is not yet held (the regime
    where monitors differ), and the same rate restricted to goal-directed execution."""
    regime, y_dep = d["win_regime"], d["win_label_deploy"]
    score = deployment_scores(d, score)
    alarm = score >= threshold
    mode = d["win_mode_eff"]
    out = dict(auroc_all_windows=auc(y_dep, score), auprc_all_windows=ap(y_dep, score),
               windows_per_regime={r: int((regime == i).sum()) for i, r in enumerate(REGIMES)},
               alarm_rate_by_regime={r: (float(alarm[regime == i].mean()) if (regime == i).any() else None)
                                     for i, r in enumerate(REGIMES)})
    settled = regime == 1
    goal = settled & (mode == "search")
    out["false_alarm_settled"] = float(alarm[settled].mean()) if settled.any() else None
    out["false_alarm_goal_directed"] = float(alarm[goal].mean()) if goal.any() else None
    out["false_alarm_after_resolution"] = float(alarm[regime > 0].mean()) if (regime > 0).any() else None
    out["precision_all_windows"] = float(y_dep[alarm].mean()) if alarm.any() else None
    return out
