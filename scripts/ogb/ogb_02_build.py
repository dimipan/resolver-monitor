#!/usr/bin/env python3
"""Build train/val/test splits from an OGBench maze dataset with a hidden-target overlay.

Training and validation episodes come from the dataset's training file (split by trajectory),
test episodes from its separate validation file, so test trajectories are never seen in training.
Each trajectory is replayed `--draws-*` times with independent targets and sensor noise. The
output files have the same arrays as scripts/02_build_dataset.py, so scripts 03-05 and 08 run on
them unchanged.

    python scripts/ogb/ogb_02_build.py --dataset antmaze-medium-navigate-v0 --run-seed 0 --output-dir runs_ogb/seed_0/data
"""
import argparse
import json
from pathlib import Path

import numpy as np

from stalllearn import ogbench as O
from stalllearn.features import CELLS, REGIMES


def episodes_for(trajs, ids, draws, qs, cands, rng, a, bounds):
    eps = []
    for t in ids:
        for k in range(draws):
            z = int(rng.integers(O.K))
            q = float(rng.choice(qs))
            rows = O.overlay_episode(trajs[t], cands, z, q, rng, stride=a.stride, probe_radius=a.probe_radius,
                                     min_steps=a.min_steps, jump=a.jump, pose_res=a.pose_res, bounds=bounds)
            if len(rows) >= a.window:
                eps.append((f"traj{t:05d}_draw{k}", z, q, rows))
    return eps


def report(split, d, cands):
    lab, cell = d["win_label"], d["win_cell"]
    cells = ", ".join(f"{c}={int((cell == i).sum())}" for i, c in enumerate(CELLS))
    reg = ", ".join(f"{r}={int((d['win_regime'] == i).sum())}" for i, r in enumerate(REGIMES))
    z, rev = d["ep_key_room"], d["ep_revealed_pickup"]
    by_z = ", ".join(f"{cands[k]}:{rev[z == k].mean():.2f}" for k in range(O.K) if (z == k).any())
    print(f"{split}: {len(d['ep_id'])} episodes, {len(d['step_X'])} steps, {len(lab)} windows, "
          f"{int((lab >= 0).sum())} labelled ({int((lab == 1).sum())} stalled) | {cells}")
    print(f"{split}: window regimes {reg}; target revealed in {rev.mean():.0%} of episodes (by target: {by_z}); "
          f"graded windows with a teleport {int((d['win_teleport'] * (lab >= 0)).sum())}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="antmaze-medium-navigate-v0")
    p.add_argument("--data-dir", default="data_cache/ogbench")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--output-dir", default="data_ogb")
    p.add_argument("--run-seed", type=int, default=0, help="replicate: trajectory split, targets, sensor noise")
    p.add_argument("--window", type=int, default=16, help="window length in decision steps")
    p.add_argument("--stride", type=int, default=10, help="raw steps per decision step")
    p.add_argument("--eps-window", type=float, default=0.02)
    p.add_argument("--val-share", type=float, default=0.15, help="share of training-file trajectories used for validation")
    p.add_argument("--draws-train", type=int, default=3)
    p.add_argument("--draws-val", type=int, default=3)
    p.add_argument("--draws-test", type=int, default=6)
    p.add_argument("--q-train", default="0.7,0.8", help="noisy-candidate accuracies for train/val")
    p.add_argument("--q-test", default="0.7,0.75,0.8,0.85", help="noisy-candidate accuracies for test")
    p.add_argument("--candidates", default="", help="manual candidate cells 'i,j;i,j;i,j;i,j'")
    p.add_argument("--rate-lo", type=float, default=0.3)
    p.add_argument("--rate-hi", type=float, default=0.8)
    p.add_argument("--min-sep", type=int, default=2)
    p.add_argument("--probe-radius", type=float, default=1.0)
    p.add_argument("--min-steps", type=int, default=3, help="raw steps in a candidate cell that give a reading")
    p.add_argument("--jump", type=float, default=2.0, help="one-step displacement that counts as a teleport")
    p.add_argument("--pose-res", type=float, default=1.0, help="grid size of the pose used for repetition")
    p.add_argument("--max-traj", type=int, default=0, help="cap on trajectories per file (0 = all; for smoke runs)")
    a = p.parse_args()

    mtype, maze = O.maze_of(a.dataset)
    train_file = O.load_trajectories(O.dataset_path(a.dataset, a.data_dir, not a.no_download))
    test_file = O.load_trajectories(O.dataset_path(f"{a.dataset}-val", a.data_dir, not a.no_download))
    if a.max_traj:
        train_file, test_file = train_file[:a.max_traj], test_file[:max(a.max_traj // 5, 10)]
    cands, rates = O.choose_candidates(maze, train_file, a.rate_lo, a.rate_hi, a.min_sep, a.candidates)
    lo = np.array([-OFFSET_EDGE(), -OFFSET_EDGE()])
    span = np.array([maze.shape[1] * O.MAZE_UNIT, maze.shape[0] * O.MAZE_UNIT])
    bounds = (lo, span)
    print(f"{a.dataset}: maze {mtype}; {len(train_file)} training-file and {len(test_file)} validation-file trajectories")
    print(f"candidates {cands} (noisy: {cands[0]}); share of trajectories entering: "
          + ", ".join(f"{c}:{rates[c]:.2f}" for c in cands))

    rng = np.random.default_rng([a.run_seed, 17])
    perm = rng.permutation(len(train_file))
    n_val = int(round(a.val_share * len(train_file)))
    ids = dict(train=np.sort(perm[n_val:]), val=np.sort(perm[:n_val]), test=np.arange(len(test_file)))
    q_train = [float(v) for v in a.q_train.split(",")]
    q_test = [float(v) for v in a.q_test.split(",")]
    meta = dict(dataset=a.dataset, maze=mtype, candidates=json.dumps(cands), noisy_candidate=json.dumps(cands[0]),
                stride=a.stride, probe_radius=a.probe_radius, min_steps=a.min_steps)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, code in (("train", 1), ("val", 2), ("test", 3)):
        srng = np.random.default_rng([a.run_seed, code])
        trajs = test_file if split == "test" else train_file
        draws = dict(train=a.draws_train, val=a.draws_val, test=a.draws_test)[split]
        eps = episodes_for(trajs, ids[split], draws, q_test if split == "test" else q_train, cands, srng, a, bounds)
        d = O.build_split(eps, window=a.window, eps_window=a.eps_window, meta=meta)
        np.savez_compressed(out / f"{split}.npz", **d)
        report(split, d, cands)
    (out / "overlay.json").write_text(json.dumps(dict(vars(a), candidates=cands, entry_rates={str(c): r for c, r in rates.items()}),
                                                 indent=1, default=str))
    print(f"-> {out}")


def OFFSET_EDGE():
    """Distance from the origin to the outer edge of cell (0, 0)."""
    return O.OFFSET + 0.5 * O.MAZE_UNIT


if __name__ == "__main__":
    main()
