#!/usr/bin/env python3
"""Check A regression test: 5-seed means of KL, entropy reduction and log-gain against Table S2
of the Resolver supplement (tolerance +-0.01 fidelity/AUROC, +-2 points contradicting FA).

Usage: python scripts/checks/regression_a.py results/checks/regression_a results/checks/regression_a.json
"""
import json
import sys
from pathlib import Path

import numpy as np

# Table S2 (papers/resolver_letter/resolver_supplement.tex, tab:statfull)
TABLE = {
    ("hkr", "learned", "kl"): dict(fidelity=0.83, auroc=0.960, cfa=0.01),
    ("hkr", "exact", "kl"): dict(fidelity=0.99, auroc=1.000, cfa=0.00),
    ("hkr", "learned", "netdh"): dict(fidelity=0.77, auroc=0.935, cfa=0.49),
    ("hkr", "exact", "netdh"): dict(fidelity=0.93, auroc=0.977, cfa=0.85),
    ("hkr", "learned", "loggain"): dict(fidelity=0.60, auroc=0.830, cfa=0.80),
    ("hkr", "exact", "loggain"): dict(fidelity=0.91, auroc=0.965, cfa=0.97),
    ("antmaze", "learned", "kl"): dict(fidelity=0.78, auroc=0.962),
    ("antmaze", "learned", "netdh"): dict(fidelity=0.72, auroc=0.923),
    ("antmaze", "learned", "loggain"): dict(fidelity=0.47, auroc=0.774),
}
TOL = dict(fidelity=0.01, auroc=0.01, cfa=0.02)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    runs = {tb: [json.loads((src / f"{tb}_seed{s}.json").read_text()) for s in range(5)] for tb in ("hkr", "antmaze")}
    rows, ok_all = [], True
    for (tb, bs, st), want in TABLE.items():
        for metric, target in want.items():
            if metric == "cfa":
                vals = [r["contradicting_fa"][bs][st] for r in runs[tb]]
            else:
                vals = [r["graded"][bs][st][metric] for r in runs[tb]]
            mean, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
            ok = abs(mean - target) <= TOL[metric] + 1e-9
            ok_all &= ok
            rows.append(dict(testbed=tb, beliefs=bs, statistic=st, metric=metric, table=target, mean=mean, sd=sd,
                             diff=mean - target, tolerance=TOL[metric], ok=bool(ok)))
    # the stored float64 exact KL, as used by 04_evaluate.py (reported alongside, see PREREG Part 2)
    stored = {m: float(np.mean([r["graded_exact_kl_stored"]["kl_stored"][m] for r in runs["hkr"]]))
              for m in ("fidelity", "auroc", "bits_error")}
    thr = []
    for r in runs["hkr"]:
        for key, v in r["stored_thresholds"].items():
            bs, st = key.split("_", 1)
            thr.append(abs(r["thresholds"][bs][st] - v))
    res = dict(rows=rows, all_within_tolerance=bool(ok_all), exact_kl_from_stored_step_kl=stored,
               max_abs_threshold_diff_vs_stored=float(max(thr)))
    out.write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"{r['testbed']:8s} {r['beliefs']:8s} {r['statistic']:8s} {r['metric']:9s} table {r['table']:.3f}  "
              f"recomputed {r['mean']:.3f} +- {r['sd']:.3f}  diff {r['diff']:+.3f}  {'OK' if r['ok'] else 'FAIL'}")
    print("exact KL from stored step_kl (float64):", {k: round(v, 4) for k, v in stored.items()})
    print("max |recomputed - stored| validation threshold:", res["max_abs_threshold_diff_vs_stored"])
    print("ALL WITHIN TOLERANCE" if ok_all else "REGRESSION FAILED")


if __name__ == "__main__":
    main()
