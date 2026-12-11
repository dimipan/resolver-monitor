import argparse
import glob
import json
from pathlib import Path

import numpy as np

CURVE = ("resolver_yield_lf", "ast_si")


def agg(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return dict(mean=None, sd=None, n=0, values=vals)
    return dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, n=len(v), values=vals)


def fmt(a, sd=True):
    if a is None or a["mean"] is None:
        return "n/a"
    return f"{a['mean']:.3f}±{(a['sd'] or 0):.3f}" if sd else f"{a['mean']:.3f}"


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args()
    per = []
    for a in sorted(glob.glob(f"{args.runs}/seed_*/artifacts")):
        m = load(f"{a}/evaluation/metrics.json")
        if m is not None:
            per.append(dict(seed=a, metrics=m, config=load(f"{a}/monitor_config.json")))
    if not per:
        raise SystemExit(f"No metrics.json under {args.runs}/seed_*/artifacts/evaluation")
    summary = dict(seeds=[Path(p["seed"]).parent.name for p in per])
    print(f"{len(per)} seeds: {', '.join(summary['seeds'])}")
    gates = sorted({p["config"].get("gate_entropy_bits") for p in per if p["config"]})
    reveal = [p["config"]["reveal"] for p in per if p["config"] and "reveal" in p["config"]]
    if reveal:
        summary["reveal"] = dict(rule=reveal[0]["rule"],
                                 train_share_pickup=agg([r["train_share_pickup"] for r in reveal]),
                                 train_used=[r["train_used"] for r in reveal],
                                 train_total=[r["train_total"] for r in reveal])
        print(f"entropy gate {gates} bits; resolver trained on episodes revealed by '{reveal[0]['rule']}' "
              f"({fmt(summary['reveal']['train_share_pickup'])} of training episodes)")

    # per-method metrics ----------------------------------------------------------------
    keys = dict(
        auroc=lambda v: v["auroc"], auroc_within_recurrent=lambda v: v["auroc_within_recurrent"],
        auroc_within_novel=lambda v: v["auroc_within_novel"],
        recall_graded=lambda v: v.get("recall_on_stall"),
        false_alarm_graded=lambda v: v.get("false_alarm_on_productive"),
        fa_probe_dim=lambda v: v["alarm_rate_by_mode"].get("probe_dim", {}).get("false_alarm_on_productive"),
        recall_wander_elim=lambda v: v["alarm_rate_by_mode"].get("wander_elim", {}).get("recall_on_stall"),
        fa_wander_elim=lambda v: v["alarm_rate_by_mode"].get("wander_elim", {}).get("false_alarm_on_productive"),
        auroc_all_windows=lambda v: v.get("deploy", {}).get("auroc_all_windows"),
        fa_settled=lambda v: v.get("deploy", {}).get("false_alarm_settled"),
        fa_goal_directed=lambda v: v.get("deploy", {}).get("false_alarm_goal_directed"))
    methods = {}
    for p in per:
        for name, v in p["metrics"]["methods"].items():
            for k, fn in keys.items():
                methods.setdefault(name, {}).setdefault(k, []).append(fn(v))
    summary["methods"] = {n: {k: agg(vs) for k, vs in d.items()} for n, d in methods.items()}
    M = summary["methods"]

    print("\n1. Stall detection on graded windows")
    print(f"{'method':24s} {'AUROC':>12s} {'repeated':>8s} {'novel':>7s} {'FA probe':>8s} {'wander R/FA':>11s}")
    for n, d in M.items():
        rw, fw = d["recall_wander_elim"]["mean"], d["fa_wander_elim"]["mean"]
        wander = f"{rw:.2f}/{fw:.2f}" if rw is not None and fw is not None else "n/a"
        print(f"{n:24s} {fmt(d['auroc']):>12s} {fmt(d['auroc_within_recurrent'], False):>8s} "
              f"{fmt(d['auroc_within_novel'], False):>7s} {fmt(d['fa_probe_dim'], False):>8s} {wander:>11s}")

    print("\n2. Deployment: all windows, every monitor silent while the key is held")
    print(f"{'method':24s} {'AUROC all':>12s} {'FA settled':>10s} {'FA goal-directed':>16s}")
    for n, d in M.items():
        print(f"{n:24s} {fmt(d['auroc_all_windows']):>12s} {fmt(d['fa_settled'], False):>10s} "
              f"{fmt(d['fa_goal_directed'], False):>16s}")

    print("\n5. Posterior quality (CE nats on open steps vs exact-posterior floor; ECE) and fidelity")
    pq = {}
    for p in per:
        for model, parts in p["metrics"].get("posterior_quality", {}).items():
            for part, q in parts.items():
                if q is None:
                    continue
                for k in ("resolver_ce_nats", "exact_posterior_ce_nats", "uniform_ce_nats", "expected_calibration_error"):
                    pq.setdefault(model, {}).setdefault(part, {}).setdefault(k, []).append(q[k])
    summary["posterior_quality"] = {m: {pt: {k: agg(v) for k, v in d.items()} for pt, d in parts.items()}
                                    for m, parts in pq.items()}
    for m, parts in summary["posterior_quality"].items():
        for pt, d in parts.items():
            print(f"  {m:24s} {pt:26s} CE {fmt(d['resolver_ce_nats'])}  floor {fmt(d['exact_posterior_ce_nats'], False)}"
                  f"  ECE {fmt(d['expected_calibration_error'], False)}")
    fid = {}
    for p in per:
        for model, v in p["metrics"].get("resolver_fidelity", {}).items():
            fid.setdefault(model, {}).setdefault("window", []).append(v.get("window_spearman_learned_vs_exact_eig"))
            fid[model].setdefault("step", []).append(
                v.get("all_epistemic", {}).get("spearman_learned_surprise_vs_exact_eig"))
    summary["fidelity"] = {m: {k: agg(v) for k, v in d.items()} for m, d in fid.items()}
    for m, d in summary["fidelity"].items():
        print(f"  {m:24s} Spearman with exact expected gain: window {fmt(d['window'])}, step {fmt(d['step'])}")
    curves = [p["metrics"].get("curves", {}).get("eig") for p in per if p["metrics"].get("curves")]
    if curves:
        print("\n7. AUROC against window length (all graded windows / within repeated windows)")
        summary["window_length"] = {}
        for n in CURVE:
            row = {}
            for W in curves[0]:
                row[W] = dict(all=agg([c[W]["methods"].get(n, {}).get("auroc") for c in curves]),
                              repeated=agg([c[W]["methods"].get(n, {}).get("auroc_within_recurrent") for c in curves]))
            summary["window_length"][n] = row
            print(f"  {n:22s} " + "  ".join(f"W{W}: {fmt(r['all'], False)}/{fmt(r['repeated'], False)}"
                                            for W, r in row.items()))

    out = Path(args.runs) / "summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
