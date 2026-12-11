#!/usr/bin/env python3
"""Check A (results/checks/PREREG.md): non-negative divergence comparison for the Resolver.

For one testbed and one frozen predictor seed, computes per-step statistics from successive beliefs
(b_{t-1} -> b_t, uniform before the first step), sums them over the dataset's own windows, and scores
them with the existing masks and helpers:
  kl      KL(b_t || b_{t-1}) in bits (the existing statistic)
  js      Jensen-Shannon divergence, base 2, in bits
  netdh   H(b_{t-1}) - H(b_t), signed (regression test only: "entropy reduction")
  loggain log2 b_t(z*) - log2 b_{t-1}(z*), signed, needs z* (regression test only)
Belief sources: learned (frozen resolver.pt) and, in HiddenKeyRooms, exact (step_belief).
Metrics on graded test windows: fidelity (Spearman with exact expected information), AUROC (low sum ranks
stalled first), bits error (mean |sum - exact expected information|). HiddenKeyRooms also: thresholds by F1
on graded validation windows without gate, and the false-alarm rate on the 1,142 productive windows of the
`contradicting` controlled scenario of 06_controlled_tests.py.

Usage (repository root, PYTHONPATH=.):
  python scripts/checks/check_a.py --testbed hkr --seed 0 --out results/checks/check_a/hkr_seed0.json
  python scripts/checks/check_a.py --testbed antmaze --seed 0 --out results/checks/check_a/antmaze_seed0.json
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from stalllearn import baselines as B
from stalllearn import resolver as R
from stalllearn.evaluation import auc, best_f1_threshold
from stalllearn.features import build_split

ROOT = Path(__file__).resolve().parents[2]
RUN_DIRS = dict(hkr=ROOT / "runs", antmaze=ROOT / "runs_ogb" / "antmaze-medium-navigate-v0")
STATS = ("kl", "js", "netdh", "loggain")
EPS = 1e-12


def _prev_beliefs(beliefs, d):
    """b_{t-1} for every step, uniform at the first step of each episode."""
    prev = np.empty_like(beliefs, dtype=float)
    prev[1:] = beliefs[:-1]
    prev[d["ep_offsets"][:-1]] = 1.0 / beliefs.shape[1]
    return prev


def _kl_rows(p, q):
    p = np.clip(p, EPS, 1)
    q = np.clip(q, EPS, 1)
    return np.sum(p * (np.log2(p) - np.log2(q)), axis=1)


REGRESSION = ("kl", "netdh", "loggain")
ONLY = None  # set by --regression-only: restrict to the Table S2 statistics


def step_stats(beliefs, d):
    """Per-step statistics from the same successive beliefs (clipping as in resolver.learned_yield)."""
    out = _step_stats(beliefs, d)
    return {k: v for k, v in out.items() if ONLY is None or k in ONLY}


def _step_stats(beliefs, d):
    b = np.asarray(beliefs, float)
    prev = _prev_beliefs(b, d)
    m = 0.5 * (b + prev)
    return dict(kl=_kl_rows(b, prev),
                js=0.5 * _kl_rows(b, m) + 0.5 * _kl_rows(prev, m),
                netdh=R.entropy_drop_steps(b, d),
                loggain=R.answer_log_gain(b, d))


def learned_beliefs(art, d):
    model, meta = R.load(art / "resolver.pt")
    return R.predict_beliefs(model, d, drop=tuple(meta.get("drop", ())))


def graded_metrics(d, stats):
    W = int(d["window"])
    lab = d["win_label"]
    g = lab >= 0
    ends, y = d["win_end"][g], lab[g]
    exact = B.window_sum(d["step_eig"].astype(float), ends, W)
    out = {}
    for name, s in stats.items():
        sums = B.window_sum(s, ends, W)
        out[name] = dict(fidelity=float(spearmanr(sums, exact).statistic), auroc=auc(y, -sums),
                         bits_error=float(np.mean(np.abs(sums - exact))))
    return out, int(g.sum())


def val_thresholds(d, stats):
    W = int(d["window"])
    g = d["win_label"] >= 0
    ends, y = d["win_end"][g], d["win_label"][g]
    return {n: best_f1_threshold(y, -B.window_sum(s, ends, W))[0] for n, s in stats.items()}


def contradicting_split(window=12):
    """The `contradicting` episodes of 06_controlled_tests.py, regenerated with its code and seeds."""
    spec = importlib.util.spec_from_file_location("controlled", ROOT / "scripts" / "06_controlled_tests.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    k = ct.SCENARIOS.index("contradicting")
    rows = ct.run_scenario("contradicting", 60, 24, 1000 * k)
    return build_split(rows, window=window, quantity="eig")


def contradicting_fa(dc, stats, thresholds, window=12):
    ends = dc["win_end"]
    in_probe = (dc["step_mode"][ends] == "probe") & (dc["win_label"] >= 0)
    y = dc["win_label"][in_probe]
    prod = y == 0
    out = {}
    for n, s in stats.items():
        score = -B.window_sum(s, ends, window)[in_probe]
        out[n] = float((score[prod] >= thresholds[n]).mean())
    return out, int(prod.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--testbed", choices=sorted(RUN_DIRS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--regression-only", action="store_true",
                   help="compute only KL, entropy reduction and log-gain (the Table S2 regression test)")
    args = p.parse_args()
    global ONLY
    if args.regression_only:
        ONLY = REGRESSION
    t0 = time.time()
    run = RUN_DIRS[args.testbed] / f"seed_{args.seed}"
    art = run / "artifacts"
    te = dict(np.load(run / "data" / "test.npz"))
    res = dict(testbed=args.testbed, seed=args.seed, window=int(te["window"]))
    sources = dict(learned=learned_beliefs(art, te))
    if args.testbed == "hkr":
        sources["exact"] = te["step_belief"].astype(float)
    step = {src: step_stats(b, te) for src, b in sources.items()}
    # sanity: the KL here is the existing statistic
    if "exact" in sources:
        # the stored exact KL (float64, as used by 04_evaluate.py) next to the one recomputed from the
        # float32 step_belief; both are reported in the regression test
        st = dict(kl_stored=te["step_kl"].astype(float))
        res["graded_exact_kl_stored"], _ = graded_metrics(te, st)
    res["kl_matches_existing"] = dict(
        learned=float(np.max(np.abs(step["learned"]["kl"] - R.learned_yield(sources["learned"], te)))))
    if "exact" in step:
        res["kl_matches_existing"]["exact_vs_step_kl"] = float(np.max(np.abs(step["exact"]["kl"] - te["step_kl"])))
    res["graded"] = {}
    for src, st in step.items():
        res["graded"][src], res["graded_windows"] = graded_metrics(te, st)
    if args.testbed == "hkr":
        va = dict(np.load(run / "data" / "val.npz"))
        val_step = dict(learned=step_stats(learned_beliefs(art, va), va),
                        exact=step_stats(va["step_belief"].astype(float), va))
        thr = {src: val_thresholds(va, st) for src, st in val_step.items()}
        stored = json.loads((art / "thresholds.json").read_text())
        res["thresholds"] = thr
        res["stored_thresholds"] = {k: stored.get(v) for k, v in (
            ("learned_kl", "resolver_yield_ungated"), ("learned_netdh", "entropy_drop_learned"),
            ("learned_loggain", "ton_learned"), ("exact_kl", "surprise_exact"),
            ("exact_netdh", "entropy_drop_exact"), ("exact_loggain", "ton_exact"))}
        dc = contradicting_split(int(te["window"]))
        c_step = dict(learned=step_stats(learned_beliefs(art, dc), dc),
                      exact=step_stats(dc["step_belief"].astype(float), dc))
        res["contradicting_fa"] = {}
        for src in c_step:
            res["contradicting_fa"][src], res["contradicting_windows"] = contradicting_fa(
                dc, c_step[src], thr[src], int(te["window"]))
    res["seconds"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("thresholds", "stored_thresholds")}, indent=1))


if __name__ == "__main__":
    main()
