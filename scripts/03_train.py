import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from stalllearn import envs as E
from stalllearn import etd as T
from stalllearn import prover as P
from stalllearn import resolver as R
from stalllearn.evaluation import (LABELFREE_METHODS, MONITOR_CONFIG, METHODS, RESOLVERS, auc,
                                   best_f1_threshold, calibrate_labelfree, score_all, select_gate)
from stalllearn.features import REVEAL_RULES, revealed_episodes, window_matrix


ALL_MODELS = ("resolver", "resolver_allz", "etd", "outcome_risk", "prover")


def trees(seed):
    return ExtraTreesClassifier(n_estimators=200, max_depth=16, min_samples_leaf=3,
                                class_weight="balanced", random_state=seed, n_jobs=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")

    p.add_argument("--reveal-rule", choices=REVEAL_RULES, default="pickup",
                   help="Episodes the resolver may train on: pickup (key picked up, default), "
                        "evidence (pickup or evidence settled Z; testbed-only reference), all")

    p.add_argument("--gate-entropy", type=float, default=None,
                   help="Bits: the monitor stays silent once its own belief entropy is at or below this "
                        "(0 disables the entropy gate). Default: chosen on the validation split.")
    p.add_argument("--models", default=",".join(ALL_MODELS),
                   help=f"Comma list of models to train (default all): {','.join(ALL_MODELS)}")
    p.add_argument("--calibrate-only", action="store_true",
                   help="Skip training; choose the gate and thresholds for the models already in --output-dir")
    args = p.parse_args()
    data, out = Path(args.data_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    va = dict(np.load(data / "val.npz"))
    old_cfg = json.loads((out / MONITOR_CONFIG).read_text()) if (out / MONITOR_CONFIG).exists() else {}
    old_rep = (json.loads((out / "validation_report.json").read_text())
               if (out / "validation_report.json").exists() else {})
    if args.calibrate_only:
        calibrate(va, out, args.gate_entropy, old_cfg.get("reveal"), old_rep.get("resolvers", {}))
        return
    models = [m for m in args.models.split(",") if m]
    unknown = set(models) - set(ALL_MODELS)
    if unknown:
        p.error(f"Unknown models: {sorted(unknown)}")
    tr = dict(np.load(data / "train.npz"))
    metas, reveal = train_models(args, tr, va, out, models, dict(old_rep.get("resolvers", {})))
    calibrate(va, out, args.gate_entropy, reveal, metas)


def train_models(args, tr, va, out, models, metas):
    # which episodes may supervise the resolver
    tr_eps, va_eps = revealed_episodes(tr, args.reveal_rule), revealed_episodes(va, args.reveal_rule)
    n_tr, n_va = len(tr["ep_offsets"]) - 1, len(va["ep_offsets"]) - 1
    reveal = dict(rule=args.reveal_rule,
                  train_used=int(len(tr_eps)), train_total=int(n_tr),
                  val_used=int(len(va_eps)), val_total=int(n_va),
                  train_share_pickup=float(tr["ep_revealed_pickup"].mean()),
                  train_share_evidence=float(tr["ep_revealed_evidence"].mean()))
    print(f"== reveal rule '{args.reveal_rule}': training on {len(tr_eps)}/{n_tr} train and "
          f"{len(va_eps)}/{n_va} val episodes (key picked up in {reveal['train_share_pickup']:.0%} of train; "
          f"settled by pickup or evidence in {reveal['train_share_evidence']:.0%})")
    variants = [("resolver", "resolver.pt", ("action",), tr_eps, va_eps),
                ("resolver_allz", "resolver_allz.pt", ("action",), None, None)]
    for key, fname, drop, te, ve in variants:
        if key not in models:
            continue
        used = "all episodes" if te is None else f"{args.reveal_rule}-revealed episodes"
        print(f"== resolver {fname}: GRU -> hidden key room (no information or stall labels); drop={list(drop)}; {used}")
        model, meta = R.train(tr, va, n_classes=E.N_ROOMS, hidden=args.hidden, epochs=args.epochs,
                              seed=args.seed, device=args.device, drop=drop, train_episodes=te, val_episodes=ve)
        meta["reveal_rule"] = "all" if te is None else args.reveal_rule
        R.save(model, meta, out / fname)
        metas[fname] = meta
        print(f"   best val CE {meta['val_ce_nats']:.4f} nats on {meta['val_episodes']} val episodes")

    if "prover" in models:
        train_prover(args, tr, va, out, metas)
    if "etd" in models:
        print("== ETD-style temporal-distance embedding (task-agnostic)")
        enet, emeta = T.train(tr, va, seed=args.seed, log=lambda m: print("  ", m))
        T.save(enet, emeta, out / "etd.pt")
        metas["etd.pt"] = emeta
    if "outcome_risk" in models:
        print("== outcome-risk monitor: windows -> episode failure")
        fail = 1 - tr["win_success"]
        if len(np.unique(fail)) < 2:
            raise RuntimeError("All training episodes share one outcome; collect more episodes")
        joblib.dump(trees(args.seed).fit(window_matrix(tr), fail), out / "outcome_risk.joblib")
    return metas, reveal


def train_prover(args, tr, va, out, metas):
    print("== prover-advantage baseline: GRU -> exact value of the belief-greedy prover (no actions)")
    v_tr, _ = P.exact_values(tr)
    v_va, _ = P.exact_values(va)
    pmodel, pmeta = P.train_value(tr, va, v_tr, v_va, hidden=args.hidden, seed=args.seed,
                                  log=lambda m: print("  ", m) if m.startswith("epoch") and int(m.split()[1]) % 10 == 0 else None)
    R.save(pmodel, pmeta, out / "prover_value.pt")
    metas["prover_value.pt"] = pmeta
    print(f"   best val MSE {pmeta['val_mse']:.5f}")


def calibrate(va, out, gate_entropy, reveal, metas):
    """Choose the entropy gates and every method's alarm threshold on the validation split.

    Label-free calibration (proposed monitor): gate and threshold from hindsight Z and from
    windows without any reading. Supervised calibration (reference): gate by F1 on all
    windows, threshold by F1 on graded windows, as for every other monitor."""
    gates, labelfree, tables = {}, {}, {}
    for fname in sorted({f for f, g in RESOLVERS.values() if g}):
        if not (out / fname).exists():
            continue
        if gate_entropy is None:
            g, tables[fname] = select_gate(va, out, fname=fname)
        else:
            g = float(gate_entropy)
        gates.setdefault(fname, {})["supervised"] = g
        if any(RESOLVERS[n][0] == fname for n in LABELFREE_METHODS):
            lf = calibrate_labelfree(va, out, fname)
            labelfree[fname] = lf
            gates[fname]["labelfree"] = lf["gate"]
            tau = "n/a" if lf["tau"] is None else f"{lf['tau']:.3f}"
            print(f"== {fname}: label-free gate {lf['gate']} bits (top answer right >= {lf['accuracy_target']:.0%}), "
                  f"tau {tau} bits ({lf['quantile']:.0%} quantile on {lf['no_reading_windows']} no-reading windows); "
                  f"supervised gate {g} bits")
    monitor_config = dict(
        gate_entropy_bits=gates.get("resolver.pt", {}).get("supervised", 0.0), gates=gates, labelfree=labelfree,
        gate_selection=("supervised: F1 on all validation windows under the deployment protocol"
                        if gate_entropy is None else "supervised: fixed by --gate-entropy"),
        gate_validation=tables, reveal=reveal,
        note="gated resolvers alarm only while the key is not held and resolver entropy > their gate")
    (out / MONITOR_CONFIG).write_text(json.dumps(monitor_config, indent=2))

    print("== thresholds on validation")
    scores, _ = score_all(va, out)
    y = va["win_label"]
    m = y >= 0
    thresholds, report = {}, {}
    for name in METHODS:
        if name not in scores:
            continue
        thr, f1 = best_f1_threshold(y[m], scores[name][m])
        how = "F1 on graded windows"
        if name in LABELFREE_METHODS:
            tau = labelfree.get(RESOLVERS[name][0], {}).get("tau")
            if tau is not None:
                thr, how = -tau, "label-free"
        thresholds[name] = thr
        report[name] = dict(threshold=thr, threshold_rule=how, val_f1_graded=f1,
                            val_auroc=auc(y[m], scores[name][m]))
        print(f"  {name:28s} val AUROC {report[name]['val_auroc']:.3f}  threshold {thr:.3f} ({how})")
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (out / "validation_report.json").write_text(json.dumps(dict(
        resolvers=metas, monitor_config=monitor_config, label_quantity=str(va["label_quantity"]),
        methods=report), indent=2))
    print(f"Saved models and thresholds in {out}")


if __name__ == "__main__":
    main()
