#!/usr/bin/env python3
"""Build step arrays and causal window labels per split. Episodes are never split."""
import argparse
import csv
from pathlib import Path

import numpy as np

from stalllearn.features import CELLS, REGIMES, build_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--eps-window", type=float, default=0.02,
                   help="Bits below which a window counts as stalled")
    p.add_argument("--label-quantity", choices=["eig", "kl", "net"], default="eig",
                   help="eig: expected information gain (default); kl: Bayesian surprise; net: entropy reduction")
    p.add_argument("--input-dir", default="data")
    p.add_argument("--output-dir", default="data")
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with (Path(args.input_dir) / f"{split}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        d = build_split(rows, window=args.window, quantity=args.label_quantity, eps_window=args.eps_window)
        path = out / f"{split}.npz"
        np.savez_compressed(path, **d)
        lab, cell = d["win_label"], d["win_cell"]
        cells = ", ".join(f"{c}={int((cell == i).sum())}" for i, c in enumerate(CELLS))
        agree = {q: float(np.mean(d[f"win_label_{q}"][lab >= 0] == lab[lab >= 0])) for q in ("eig", "kl", "net")}
        print(f"{split}: label agreement with {args.label_quantity}: " + ", ".join(f"{q} {v:.3f}" for q, v in agree.items()))
        print(f"{split}: {len(d['ep_id'])} episodes, {len(d['step_X'])} steps, {len(lab)} windows, "
              f"{int((lab >= 0).sum())} labelled ({int((lab == 1).sum())} stalled) | {cells} -> {path}")
        # why windows are not graded, and how many episodes reveal Z
        reg = ", ".join(f"{r}={int((d['win_regime'] == i).sum())}" for i, r in enumerate(REGIMES))
        print(f"{split}: window regimes {reg}; key picked up in {d['ep_revealed_pickup'].mean():.0%} of episodes, "
              f"Z settled by pickup or evidence in {d['ep_revealed_evidence'].mean():.0%}")


if __name__ == "__main__":
    main()
