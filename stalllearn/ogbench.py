"""Hidden-target overlay on OGBench maze datasets.

Logged OGBench trajectories (PointMaze, AntMaze, HumanoidMaze) are replayed with a hidden task
variable Z: one of K candidate cells of the maze holds a target. The behaviour in the logs never
depended on Z, so the logging policy carries no information about it beyond the observations.

Observation model, per decision step (a block of `stride` raw steps):
  * a block in which the agent stays in a candidate cell for at least `min_steps` raw steps gives
    one reading of that candidate: deterministic for clear candidates, correct with probability q
    for the single noisy candidate;
  * if the agent comes within `probe_radius` of the cell's centre the reading is a deterministic
    probe, and probing the true cell reveals Z (the log records it; the counterpart of picking up
    the key in HiddenKeyRooms).
The exact posterior, expected information gain, Bayesian surprise and entropy change follow from
this model, and every step is encoded in the HiddenKeyRooms feature layout (candidates in place
of rooms, the noisy candidate in place of the dim room), so training and evaluation run unchanged.

Only numpy is needed. Dataset files are read from the OGBench data directory and fetched from the
OGBench server when missing.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from stalllearn import envs as E
from stalllearn.features import FEATURE_SLICES, FEATURES_PER_STEP, LABEL_QUANTITIES, TCR_CODES, make_windows

MAZE_UNIT, OFFSET = 4.0, 4.0  # OGBench geometry: cell (i, j) is centred at (4j - 4, 4i - 4)
MAZES = {
    "arena": ["11111111", "10000001", "10000001", "10000001", "10000001", "10000001", "10000001", "11111111"],
    "medium": ["11111111", "10011001", "10010001", "11000111", "10010001", "10100101", "10001001", "11111111"],
    "large": ["111111111111", "100001000001", "101101010101", "100000010001", "101111011101",
              "100101000001", "110101010111", "100100010001", "111111111111"],
    "giant": ["1111111111111111", "1010000001100001", "1010110101001101", "1000100100010001",
              "1011101111110101", "1000100010000101", "1110101001010111", "1000100100010001",
              "1010101111110101", "1011100010001101", "1000001000100001", "1111111111111111"],
    "teleport": ["111111111111", "100000101001", "110100010011", "110111000001", "100001010101",
                 "101101010101", "101101010101", "100001000101", "111111111111"],
}
TELEPORT_CELLS = [(4, 6), (5, 1), (1, 7), (6, 1), (6, 10)]
K = E.N_ROOMS  # candidates take the place of the four rooms
ACTION_STILL = 6  # the HiddenKeyRooms "done" action stands for staying in place


# ----------------------------------------------------------------------------- maze geometry
def maze_of(name):
    for t in ("medium", "large", "giant", "teleport", "arena"):
        if f"-{t}-" in name:
            return t, np.array([[int(c) for c in r] for r in MAZES[t]])
    raise ValueError(f"{name}: not an OGBench maze dataset")


def xy_to_ij(xy):
    i = np.floor((xy[:, 1] + OFFSET + 0.5 * MAZE_UNIT) / MAZE_UNIT).astype(int)
    j = np.floor((xy[:, 0] + OFFSET + 0.5 * MAZE_UNIT) / MAZE_UNIT).astype(int)
    return i, j


def ij_to_xy(i, j):
    return np.array([j * MAZE_UNIT - OFFSET, i * MAZE_UNIT - OFFSET], dtype=float)


def free_neighbours(maze, i, j):
    return [(i + a, j + b) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= i + a < maze.shape[0] and 0 <= j + b < maze.shape[1] and maze[i + a, j + b] == 0]


def maze_distance(maze, src):
    dist, q = {src: 0}, deque([src])
    while q:
        c = q.popleft()
        for n in free_neighbours(maze, *c):
            if n not in dist:
                dist[n] = dist[c] + 1
                q.append(n)
    return dist


# ----------------------------------------------------------------------------- data
def dataset_path(name, data_dir, download=True):
    path = Path(data_dir).expanduser() / f"{name}.npz"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        from ogbench.utils import download_datasets

        download_datasets([name.removesuffix("-val")], str(path.parent))
    return path


def load_trajectories(path):
    """Agent x, y per raw step, one array per logged trajectory."""
    f = np.load(path)
    obs = f["observations"]
    xy = obs[:, :2] if obs.ndim == 2 else f["qpos"][:, :2]
    xy = np.asarray(xy, dtype=np.float64)
    ends = np.flatnonzero(f["terminals"] > 0)
    starts = np.concatenate([[0], ends[:-1] + 1])
    return [xy[s:e + 1] for s, e in zip(starts, ends)]


def choose_candidates(maze, trajs, rate_lo=0.3, rate_hi=0.8, min_sep=2, manual=""):
    """K candidate cells entered by a similar share of trajectories, at least min_sep cells apart.
    The noisy candidate is the most-entered one (index 0 of the returned list)."""
    free = [(i, j) for i in range(maze.shape[0]) for j in range(maze.shape[1]) if maze[i, j] == 0]
    walkable = [c for c in free if free_neighbours(maze, *c) and c not in TELEPORT_CELLS]
    count = {c: 0 for c in free}
    for xy in trajs:
        ii, jj = xy_to_ij(xy)
        for c in set(zip(ii.tolist(), jj.tolist())):
            if c in count:
                count[c] += 1
    rate = {c: v / len(trajs) for c, v in count.items()}
    if manual:
        cands = [tuple(int(v) for v in s.split(",")) for s in manual.split(";")]
    else:
        band = sorted([c for c in walkable if rate_lo <= rate[c] <= rate_hi], key=lambda c: -rate[c])
        rest = sorted([c for c in walkable if c not in band], key=lambda c: -rate[c])
        cands = []
        for c in band + rest:
            if len(cands) == K:
                break
            if all(maze_distance(maze, c).get(o, np.inf) >= min_sep for o in cands):
                cands.append(c)
    if len(cands) != K:
        raise ValueError(f"need exactly {K} candidates, got {cands}")
    cands = sorted(cands, key=lambda c: -rate[c])
    return cands, {c: rate[c] for c in cands}


# ----------------------------------------------------------------------------- information
def entropy_bits(b):
    p = b[b > 0]
    return float(-(p * np.log2(p)).sum())


def kl_bits(p, q):
    m = p > 0
    return float((p[m] * (np.log2(p[m]) - np.log2(np.maximum(q[m], 1e-300)))).sum())


# ----------------------------------------------------------------------------- overlay
def overlay_episode(xy, cands, z, q, rng, stride=10, probe_radius=1.0, min_steps=3, jump=2.0,
                    pose_res=1.0, bounds=None):
    """Step rows (one per block of `stride` raw steps) with exact ground truth for one target z."""
    noisy = 0  # the most-entered candidate is the noisy one
    ii, jj = xy_to_ij(xy)
    cand_index = {c: k for k, c in enumerate(cands)}
    k_raw = np.array([cand_index.get((a, b), -1) for a, b in zip(ii.tolist(), jj.tolist())])
    centres = np.array([ij_to_xy(*c) for c in cands])
    lo, span = bounds
    nb = len(xy) // stride
    b = np.full(K, 1.0 / K)
    revealed, heading, seen_pose, seen_unit = False, 0, set(), set()
    rows = []
    for n in range(nb):
        seg = slice(n * stride, (n + 1) * stride)
        p0, p1 = xy[n * stride], xy[(n + 1) * stride - 1]
        disp = p1 - p0
        still = float(np.linalg.norm(disp)) < 0.5
        if not still:
            ang = np.arctan2(disp[1], disp[0])
            heading = int(np.round(ang / (np.pi / 2))) % 4  # 0 east, 1 north, 2 west, 3 south
        teleport = bool((np.linalg.norm(np.diff(xy[seg], axis=0), axis=1) > jump).any()) if stride > 1 else False
        ks = k_raw[seg]
        k, reading, acc, probe = -1, E.R_NONE, 1.0, False
        if (ks >= 0).sum() >= min_steps:
            k = int(np.bincount(ks[ks >= 0]).argmax())
            dmin = float(np.linalg.norm(xy[seg][ks == k] - centres[k], axis=1).min())
            probe = dmin <= probe_radius
            acc = 1.0 if (probe or k != noisy) else q
        b_before, h_before, key_open_before = b.copy(), entropy_bits(b), int(not revealed)
        eig, gain = 0.0, 0
        if k >= 0:
            truth = k == z
            if probe:
                reading = E.R_PICKED if truth else E.R_TOUCH_EMPTY
                positive = truth
            else:
                positive = truth if rng.random() < acc else (not truth)
                reading = E.R_KEY if positive else E.R_EMPTY
            if not revealed:
                eig = E.expected_gain(b, k, deterministic=acc == 1.0, q=acc if acc < 1.0 else 1.0)
                b = E.bayes_update(b, E.likelihood(reading, k, dim=(acc < 1.0), q=acc, n=K))
            if probe and truth and not revealed:
                revealed, gain = True, 1
        pose = (int(np.floor((p1[0] - lo[0]) / pose_res)), int(np.floor((p1[1] - lo[1]) / pose_res)))
        revisit = pose in seen_pose
        seen_pose.add(pose)
        unit = (k, reading)
        unit_new = k >= 0 and unit not in seen_unit
        if k >= 0:
            seen_unit.add(unit)
        if k < 0:
            mode = "travel"
        elif k == noisy and not probe:
            mode = "probe_dim"
        elif b_before[k] < 1e-9:
            mode = "recheck"
        else:
            mode = "search"
        rows.append(dict(
            x=(p1[0] - lo[0]) / span[0], y=(p1[1] - lo[1]) / span[1], pose_x=pose[0], pose_y=pose[1],
            direction=heading, action=ACTION_STILL if still else heading,
            region=k + 1 if k >= 0 else 0, observed_room=k, reading=reading,
            observed_dim=int(k == noisy and k >= 0), dim_room=noisy, noise_q=q,
            carrying=int(revealed), door_open=0, key_open=int(not revealed), gain=gain,
            key_open_before=key_open_before, prior_entropy=h_before, entropy=entropy_bits(b),
            eig=eig, kl=kl_bits(b, b_before), net=h_before - entropy_bits(b), belief=b.copy(),
            revisit=int(revisit), unit_new=int(unit_new), mode=mode, teleport=int(teleport)))
    return rows


def step_vector(r):
    v = np.zeros(FEATURES_PER_STEP, dtype=np.float32)
    F = FEATURE_SLICES
    v[F["pos"]] = [r["x"], r["y"]]
    v[F["direction"].start + r["direction"]] = 1
    v[F["action"].start + r["action"]] = 1
    v[F["region"].start + r["region"]] = 1
    v[F["observed_room"].start + r["observed_room"] + 1] = 1
    v[F["reading"].start + r["reading"]] = 1
    v[F["observed_dim"]] = r["observed_dim"]
    v[F["dim_room"].start + r["dim_room"]] = 1
    v[F["noise_q"]] = r["noise_q"]
    v[F["task_frame"]] = [r["carrying"], r["door_open"], r["key_open"], r["gain"]]
    return v


def tcr_code(r):
    if r["gain"]:
        return TCR_CODES["productive"]
    if r["observed_room"] >= 0 and r["key_open_before"]:
        return TCR_CODES["exploring"] if r["unit_new"] else TCR_CODES["circling"]
    return TCR_CODES["off_task"]


def build_split(episodes, window=16, quantity="eig", eps_window=0.02, eps_entropy=0.01, recurrent_frac=0.5, meta=None):
    """Same arrays as stalllearn.features.build_split, from overlaid episodes.

    episodes: list of (episode_id, z, q, rows)."""
    cols = dict(kl="kl", eig="eig", net="net", entropy="entropy", prior_entropy="prior_entropy",
                key_open_before="key_open_before", carrying="carrying", gain="gain", revisit="revisit",
                action="action", x="pose_x", y="pose_y", direction="direction", reading="reading",
                observed_room="observed_room", observed_dim="observed_dim", teleport="teleport")
    out = {k: [] for k in cols}
    out.update(tcr=[], mode=[], mode_eff=[])
    X, belief, ep_ids, offsets = [], [], [], [0]
    key_room, success, dim_room, noise_q, rev_pickup, rev_evidence = [], [], [], [], [], []
    for eid, z, q, rows in episodes:
        for r in rows:
            X.append(step_vector(r))
            belief.append(r["belief"])
            for k, src in cols.items():
                out[k].append(r[src])
            out["tcr"].append(tcr_code(r))
            out["mode"].append(r["mode"])
            out["mode_eff"].append(r["mode"])
        offsets.append(offsets[-1] + len(rows))
        ep_ids.append(eid)
        key_room.append(z)
        dim_room.append(0)
        noise_q.append(q)
        picked = any(r["carrying"] for r in rows)
        success.append(int(picked))
        rev_pickup.append(int(picked))
        rev_evidence.append(int(picked or rows[-1]["entropy"] <= eps_entropy))
    d = {f"step_{k}": np.asarray(v) for k, v in out.items()}
    for k in ("kl", "eig", "net", "entropy", "prior_entropy"):
        d[f"step_{k}"] = d[f"step_{k}"].astype(float)
    d["step_X"] = np.asarray(X, dtype=np.float32)
    d["step_belief"] = np.asarray(belief, dtype=np.float32)
    d.update(ep_id=np.asarray(ep_ids), ep_offsets=np.asarray(offsets, dtype=np.int64),
             ep_key_room=np.asarray(key_room), ep_success=np.asarray(success),
             ep_dim_room=np.asarray(dim_room), ep_noise_q=np.asarray(noise_q),
             ep_revealed_pickup=np.asarray(rev_pickup, dtype=np.int64),
             ep_revealed_evidence=np.asarray(rev_evidence, dtype=np.int64),
             window=np.asarray(window), eps_window=np.asarray(eps_window), label_quantity=np.asarray(quantity),
             env=np.asarray("ogbench"))
    for k, v in (meta or {}).items():
        d[f"meta_{k}"] = np.asarray(v)
    for k, v in make_windows(d, window, quantity, eps_window, eps_entropy, recurrent_frac).items():
        d[f"win_{k}"] = v
    for qn in LABEL_QUANTITIES:
        if qn != quantity:
            d[f"win_label_{qn}"] = make_windows(d, window, qn, eps_window, eps_entropy, recurrent_frac)["label"]
    d[f"win_label_{quantity}"] = d["win_label"]
    c = np.concatenate([[0], np.cumsum(d["step_teleport"])])
    e = d["win_end"]
    d["win_teleport"] = ((c[e + 1] - c[e + 1 - window]) > 0).astype(np.int64)
    return d
