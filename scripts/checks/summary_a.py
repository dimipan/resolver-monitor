#!/usr/bin/env python3
"""Check A summary and outcome (results/checks/PREREG.md, Part 1 outcome table and Part 2 decisions).

Usage: python scripts/checks/summary_a.py results/checks/check_a results/checks/check_a_summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np

STATS = ("kl", "js")


def ms(v):
    v = [x for x in v if x is not None]
    return dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), per_seed=v)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    runs = {tb: [json.loads((src / f"{tb}_seed{s}.json").read_text()) for s in range(5)] for tb in ("hkr", "antmaze")}
    table = {}
    for tb, rs in runs.items():
        for bs in rs[0]["graded"]:
            for st in STATS:
                row = {m: ms([r["graded"][bs][st][m] for r in rs]) for m in ("fidelity", "auroc", "bits_error")}
                if st == "tv":
                    row["bits_error"] = None  # unitless (PREREG Part 1)
                if "contradicting_fa" in rs[0]:
                    row["contradicting_fa"] = ms([r["contradicting_fa"][bs][st] for r in rs])
                table[f"{tb}/{bs}/{st}"] = row
    out.write_text(json.dumps(dict(table=table), indent=1))
    f = lambda x: "n/a" if x is None else f"{x['mean']:.3f} ± {x['sd']:.3f}"
    for k, r in table.items():
        print(f"{k:22s} fid {f(r['fidelity'])}  auroc {f(r['auroc'])}  bits {f(r['bits_error'])}"
              + (f"  cFA {f(r['contradicting_fa'])}" if "contradicting_fa" in r else ""))


if __name__ == "__main__":
    main()
