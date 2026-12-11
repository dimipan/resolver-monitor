"""Controlled sequences used by the conflicting-readings comparison."""
from collections import deque

import numpy as np

from stalllearn import envs as E
from stalllearn.policies import DONE, look_pose, plan, pose
from stalllearn.rollout import run_episode

SCENARIOS = ("converging", "contradicting", "uninformative", "late_probe")
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def corridor_pose_below(room):
    x, y = E.DOORWAYS[room]
    return {(x, E.CORRIDOR_Y, d) for d in range(4)}


def scripted(phases):
    """phases: list of (name, kind, arg). kind 'go' -> target poses, 'noop' -> count."""
    state = dict(i=0, done=0)

    def controller(u, ctx):
        while state["i"] < len(phases):
            name, kind, arg = phases[state["i"]]
            if kind == "go":
                targets = arg(u) if callable(arg) else arg
                if pose(u) in targets:
                    state["i"] += 1
                    state["done"] = 0
                    continue
                a = plan(u, targets)
                if a is None:
                    return None
                return a, name, name, state["i"]
            if kind == "noop":
                if state["done"] >= arg:
                    state["i"] += 1
                    state["done"] = 0
                    continue
                state["done"] += 1
                return DONE, name, name, state["i"]
        return None

    return controller


def scenario_phases(name, n_probe, u):
    dim = int(u.dim_room)
    if name in ("converging", "contradicting"):
        return [("travel", "go", look_pose(dim)), ("probe", "noop", n_probe)]
    if name == "uninformative":
        clear = [r for r in range(E.N_ROOMS) if r not in (dim, int(u.key_room))]
        r = clear[0]
        return [("travel", "go", look_pose(r)), ("probe", "noop", n_probe)]
    if name == "late_probe":
        return [("travel", "go", look_pose(dim)), ("saturate", "noop", 14),
                ("away", "go", corridor_pose_below(dim)), ("away", "noop", 4),
                ("return", "go", look_pose(dim)), ("probe", "noop", n_probe)]
    raise ValueError(name)


def run_scenario(name, n_episodes, n_probe, seed0):
    rows = []
    for i in range(n_episodes):
        env = E.make_env(noise_levels=(0.75,), max_steps=200)
        seed = 900_000 + seed0 + i
        env.reset(seed=seed)
        phases = scenario_phases(name, n_probe, env.unwrapped)

        def prepare(u, name=name):
            if name == "contradicting":
                u.forced_dim_readings = deque([E.R_KEY, E.R_EMPTY] * 100)
            else:
                u.forced_dim_readings = deque([E.R_EMPTY] * 200)

        rows += run_episode(env, seed, scripted(phases), f"{name}_{i:04d}", "test", 200, prepare)
        env.close()
    return rows
