import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from stalllearn import baselines as B
from stalllearn import resolver as R
from stalllearn.evaluation import (DESCRIPTIONS, METHODS, ORACLE_OR_LABEL_METHODS, auc, load_monitor_config, method_metrics, step_signals,
                                   window_scores)
from stalllearn.features import CELLS, REGIMES, make_windows
from stalllearn.policies import DEFAULT_HOLDOUT

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CURVE_WINDOWS = (8, 12, 16, 20)
MODEL_KEYS = ("resolver_yield", "resolver_yield_allz")
FIDELITY = (("kl_learned", "resolver_yield"),
            ("ton_learned", "ton_learned"), ("entropy_drop_learned", "entropy_drop_learned"),
            ("kl_exact", "surprise_exact"), ("ton_exact", "ton_exact"), ("entropy_drop_exact", "entropy_drop_exact"))


def epistemic_steps(d, eps=0.01):
    return (d["step_key_open_before"] == 1) & (d["step_prior_entropy"] > eps)


def posterior_quality(d, beliefs, episode_mask=None):
    """CE of the resolver on the true key room vs the exact-posterior floor; calibration.

    episode_mask: restrict to some test episodes (e.g. those whose log records Z)."""
    off = d["ep_offsets"]
    z = np.repeat(d["ep_key_room"], np.diff(off))
    m = d["step_key_open_before"] == 1
    if episode_mask is not None:
        m = m & np.repeat(np.asarray(episode_mask, bool), np.diff(off))
    if not m.any():
        return None
    idx = np.where(m)[0]
    p_true = np.clip(beliefs[idx, z[idx]], 1e-12, 1)
    b_true = np.clip(d["step_belief"][idx, z[idx]].astype(float), 1e-12, 1)
    conf = beliefs[idx].max(1)
    correct = beliefs[idx].argmax(1) == z[idx]
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (conf > lo) & (conf <= hi)
        if k.any():
            ece += k.mean() * abs(conf[k].mean() - correct[k].mean())
    return dict(steps=int(m.sum()), resolver_ce_nats=float(-np.log(p_true).mean()),
                exact_posterior_ce_nats=float(-np.log(b_true).mean()),
                uniform_ce_nats=float(np.log(beliefs.shape[1])),
                expected_calibration_error=float(ece))


def resolver_fidelity(d, beliefs, y_hat, train_noise):
    ep = epistemic_steps(d)
    b = d["step_belief"].astype(float)
    p = np.clip(beliefs, 1e-12, 1)
    kl_b_p = np.sum(np.where(b > 0, b * (np.log2(np.clip(b, 1e-12, 1)) - np.log2(p)), 0), axis=1)
    q_step = np.repeat(d["ep_noise_q"], np.diff(d["ep_offsets"]))
    lab = d["win_label"] >= 0
    W = int(d["window"])
    ends = d["win_end"][lab]
    out = dict(window_spearman_learned_vs_exact_eig=float(spearmanr(
        B.window_sum(y_hat, ends, W), B.window_sum(d["step_eig"], ends, W)).statistic))
    for name, mask in (("all_epistemic", ep),
                       ("seen_noise", ep & np.isin(q_step, train_noise)),
                       ("unseen_noise", ep & ~np.isin(q_step, train_noise))):
        if mask.sum() < 10:
            continue
        out[name] = dict(
            steps=int(mask.sum()),
            spearman_learned_surprise_vs_exact_surprise=float(spearmanr(y_hat[mask], d["step_kl"][mask]).statistic),
            spearman_learned_surprise_vs_exact_eig=float(spearmanr(y_hat[mask], d["step_eig"][mask]).statistic),
            mean_kl_exact_posterior_to_resolver_bits=float(kl_b_p[mask].mean()))
    return out


def curves(d, steps):
    """AUROC (overall, within recurrent) per method, window length and label quantity."""
    eps = float(d["eps_window"])
    out = {}
    for q in ("eig",):
        out[q] = {}
        for W in CURVE_WINDOWS:
            w = make_windows(d, W, q, eps)
            m = w["label"] >= 0
            sc = window_scores(d, steps, w["end"][m], W, trees=False)
            y, rec = w["label"][m], w["recurrent"][m].astype(bool)
            out[q][str(W)] = dict(stall_share=float(y.mean()), windows=int(m.sum()), methods={
                n: dict(auroc=auc(y, s), auroc_within_recurrent=auc(y[rec], s[rec])) for n, s in sc.items()})
    return out


def estimator_fidelity(d, steps):
    """Window-level Spearman of each per-step information estimate with exact expected gain
    (graded windows), and the same on the contradicting-evidence stretches of the noisy room."""
    W = int(d["window"])
    lab = d["win_label"] >= 0
    ends = d["win_end"][lab]
    exact = B.window_sum(d["step_eig"], ends, W)
    out = {}
    for key, name in FIDELITY:
        if name in steps:
            out[key] = float(spearmanr(B.window_sum(steps[name], ends, W), exact).statistic)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/test.npz")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--output-dir", default="artifacts/evaluation")
    p.add_argument("--holdout-modes", default=",".join(DEFAULT_HOLDOUT))
    p.add_argument("--noise-train", default="0.7,0.8")
    p.add_argument("--skip-curves", action="store_true")
    args = p.parse_args()
    d = dict(np.load(args.data))
    art = Path(args.artifacts)
    thresholds = json.loads((art / "thresholds.json").read_text())
    holdout = tuple(m for m in args.holdout_modes.split(",") if m)
    steps = step_signals(d, art)
    scores = window_scores(d, steps, d["win_end"], int(d["window"]), art)
    names = [n for n in METHODS if n in scores and n in thresholds]
    metrics = {n: method_metrics(d, scores[n], thresholds[n], holdout) for n in names}
    ep = epistemic_steps(d)
    train_noise = [float(q) for q in args.noise_train.split(",")]
    result = dict(
        descriptions=DESCRIPTIONS, label_quantity=str(d["label_quantity"]), window=int(d["window"]),
        eps_window_bits=float(d["eps_window"]), labelled_windows=int((d["win_label"] >= 0).sum()),
        cell_counts={c: int((d["win_cell"] == i).sum()) for i, c in enumerate(CELLS)},
        label_agreement={q: float(np.mean(d[f"win_label_{q}"][d["win_label"] >= 0] == d["win_label"][d["win_label"] >= 0]))
                         for q in ("eig", "kl", "net")},
        methods=metrics,
        monitor_config=load_monitor_config(art),
        posterior_quality={n: dict(all_test_episodes=posterior_quality(d, steps[f"{n}_beliefs"]),
                                   revealed_test_episodes=posterior_quality(d, steps[f"{n}_beliefs"],
                                                                            d["ep_revealed_pickup"] == 1),
                                   unrevealed_test_episodes=posterior_quality(d, steps[f"{n}_beliefs"],
                                                                              d["ep_revealed_pickup"] == 0))
                           for n in MODEL_KEYS if f"{n}_beliefs" in steps},
        resolver_fidelity={n: resolver_fidelity(d, steps[f"{n}_beliefs"], steps[n], train_noise)
                           for n in MODEL_KEYS if n in steps},
        test_windows_per_regime={r: int((d["win_regime"] == i).sum()) for i, r in enumerate(REGIMES)},
        test_share_revealed_pickup=float(d["ep_revealed_pickup"].mean()),
        estimator_fidelity=estimator_fidelity(d, steps),
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_curves:
        result["curves"] = curves(d, steps)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))

    print(f"Labels: {result['label_quantity']} over {result['window']} steps; labelled test windows "
          f"{result['labelled_windows']}; agreement with other quantities {result['label_agreement']}")
    print(f"{'method':24s} {'AUROC':>6s} {'in-rec':>6s} {'in-nov':>6s}  " + "  ".join(f"{c[:12]:>12s}" for c in CELLS))
    f = lambda v: "  n/a " if v is None else f"{v:6.3f}"
    for n in names:
        m = metrics[n]
        cells = "  ".join(f"{(m['alarm_rate_by_cell'][c] or 0):12.2f}" for c in CELLS)
        star = " *" if n in ORACLE_OR_LABEL_METHODS else ""
        print(f"{(n + star):24s} {f(m['auroc'])} {f(m['auroc_within_recurrent'])} {f(m['auroc_within_novel'])}  {cells}")
    print("(* uses oracle information or stall labels)")
    print("Estimator fidelity (window Spearman with exact expected gain):",
          json.dumps({k: round(v, 3) for k, v in result["estimator_fidelity"].items()}))
if __name__ == "__main__":
    main()
