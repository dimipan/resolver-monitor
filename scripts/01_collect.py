#!/usr/bin/env python3
"""Collect HiddenKeyRooms trajectories with exact epistemic ground truth.

Each row is one step. Ground-truth columns (posterior, expected gain, Bayesian surprise,
net entropy change, key room, mode)
are logged for evaluation only; features.step_vector never reads them.
No AST score is computed here or used for any label.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from stalllearn import envs as E
from stalllearn.policies import ALL_MODES, DEFAULT_HOLDOUT, SegmentScheduler
from stalllearn.rollout import FIELDS, run_episode

SEED_OFFSET = dict(train=100_000, val=200_000, test=300_000)


def collect_episode(episode_number, split, rng, allowed, noise_levels, max_steps=120, run_seed=0):
    env = E.make_env(noise_levels=noise_levels, max_steps=max_steps)
    seed = SEED_OFFSET[split] + 1_000_000 * run_seed + episode_number
    holder = {}

    def controller(u, ctx):
        if "sched" not in holder:
            holder["sched"] = SegmentScheduler(rng, allowed)
        sched = holder["sched"]
        action = sched.act(u, ctx)
        return action, sched.mode.name, sched.mode.effective, sched.segment

    rows = run_episode(env, seed, controller, f"{split}_{episode_number:06d}", split, max_steps)
    env.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val", "test"], required=True)
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--holdout-modes", default=",".join(DEFAULT_HOLDOUT),
                   help="Behaviour modes used ONLY in the test split (comma list; empty for none)")
    p.add_argument("--noise-train", default="0.7,0.8", help="Dim-room accuracies for train/val")
    p.add_argument("--noise-test", default="0.7,0.75,0.8,0.85", help="Dim-room accuracies for test")
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=41, help="Behaviour-sampling seed")
    p.add_argument("--run-seed", type=int, default=0,
                   help="Replicate index: shifts environment seeds AND behaviour sampling")
    args = p.parse_args()
    if args.episodes <= 0:
        p.error("--episodes must be positive")
    holdout = tuple(m for m in args.holdout_modes.split(",") if m)
    unknown = set(holdout) - set(ALL_MODES)
    if unknown:
        p.error(f"Unknown modes: {sorted(unknown)}")
    allowed = ALL_MODES if args.split == "test" else tuple(m for m in ALL_MODES if m not in holdout)
    noise = tuple(float(q) for q in (args.noise_test if args.split == "test" else args.noise_train).split(","))
    rng = np.random.default_rng(args.seed + 7919 * args.run_seed + dict(train=0, val=1000, test=2000)[args.split])
    output = Path(args.output or f"data/{args.split}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    n_steps = n_success = 0
    with output.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i in range(args.episodes):
            rows = collect_episode(i, args.split, rng, allowed, noise, args.max_steps, args.run_seed)
            writer.writerows(rows)
            n_steps += len(rows)
            n_success += rows[-1]["success"]
    print(f"{args.split}: {args.episodes} episodes, {n_steps} steps, success {n_success / args.episodes:.0%}, "
          f"modes {list(allowed)}, dim accuracy {list(noise)} -> {output}")


if __name__ == "__main__":
    main()
