"""Run one HiddenKeyRooms episode with any controller and log one row per step.

Shared by the collector (behaviour-mode scheduler) and the controlled tests
(scripted controllers with forced dim-room readings). Ground-truth columns are
logged for evaluation only; features.step_vector never reads them.
"""
from __future__ import annotations

from stalllearn import envs as E
from stalllearn.features import tcr_label
from stalllearn.policies import pose

FIELDS = (["episode_id", "split", "seed", "step", "mode", "mode_effective", "segment", "action",
           "x", "y", "direction", "region", "observed_room", "observed_dim", "reading",
           "carrying", "door_open", "key_open_before", "key_open", "gain", "reward",
           "terminated", "truncated", "dim_room", "key_room", "noise_q", "kl_bits",
           "eig_bits", "net_entropy_bits", "entropy_bits", "prior_entropy_bits"]
          + [f"belief_{k}" for k in range(E.N_ROOMS)]
          + ["revisit", "unit_new", "tcr_label", "success"])


def make_row(info, action, reward, terminated, truncated, visited, meta):
    """One logged step from env.step's info. Updates `visited` (the set of poses seen)."""
    p = (info["x"], info["y"], info["direction"])
    revisit = p in visited
    visited.add(p)
    row = dict(meta)
    row.update(action=int(action),
               x=p[0], y=p[1], direction=p[2], region=E.region_of(p[0], p[1]),
               observed_room=info["observed_room"],
               observed_dim=int(info["observed_room"] == info["dim_room"]),
               reading=info["reading"], carrying=1 - info["key_open"],
               door_open=info["door_open"], key_open_before=info["key_open_before"],
               key_open=info["key_open"], gain=info["gain"], reward=float(reward),
               terminated=int(terminated), truncated=int(truncated),
               dim_room=info["dim_room"], key_room=info["key_room"], noise_q=info["noise_q"],
               kl_bits=info["kl_bits"], eig_bits=info["eig_bits"],
               net_entropy_bits=info["net_entropy_bits"], entropy_bits=info["entropy_bits"],
               prior_entropy_bits=info["prior_entropy_bits"],
               revisit=int(revisit), unit_new=info["unit_new"], success=0)
    for k in range(E.N_ROOMS):
        row[f"belief_{k}"] = float(info["belief"][k])
    row["tcr_label"] = tcr_label(row)
    return row


def run_episode(env, seed, controller, episode_id, split="test", max_steps=120, prepare=None):
    """controller(u, ctx) -> (action, mode, mode_effective, segment) or None to stop early.

    prepare(u) runs right after reset (e.g. to queue forced readings)."""
    env.reset(seed=seed)
    u = env.unwrapped
    if prepare is not None:
        prepare(u)
    visited = {pose(u)}
    rows = []
    for t in range(max_steps):
        decision = controller(u, dict(visited=visited, t=t))
        if decision is None:
            break
        action, mode, mode_eff, segment = decision
        _, reward, terminated, truncated, info = env.step(action)
        row = make_row(info, action, reward, terminated, truncated, visited,
                       dict(episode_id=episode_id, split=split, seed=seed, step=t, mode=mode,
                            mode_effective=mode_eff, segment=segment))
        rows.append(row)
        if terminated or truncated:
            break
    ok = int(bool(rows) and rows[-1]["terminated"])
    for r in rows:
        r["success"] = ok
    return rows
