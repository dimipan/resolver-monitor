"""What a monitor may see, and how windows and labels are built.

Monitor input at step t (the evidence channel plus the task frame):
pose, action, map region, which room was observed and the reading obtained,
whether the observed room is the dim one, the static dim-room assignment, the
dim sensor's specified accuracy q (a known measurement model, not task state),
and the task frame (key carried, door open, KEY still open, gain).

Never in the monitor input: the posterior, any information quantity, the hidden
key room, the behaviour mode, or any label. The unit tests check this.

Every window also carries a regime (0 epistemic: graded; 1 key room settled but key not yet
held; 2 key held) and a deployment label `win_label_deploy` (the stall label in regime 0,
0 elsewhere), so alarms raised after Z is settled count as false alarms. Every episode
carries `ep_revealed_pickup` (the key was picked up, so a log records Z) and
`ep_revealed_evidence` (pickup, or the observations alone settled Z).
"""
from __future__ import annotations

import numpy as np

from stalllearn import envs as E

_BLOCKS = (("pos", 2), ("direction", 4), ("action", 7), ("region", E.N_REGIONS),
           ("observed_room", E.N_ROOMS + 1), ("reading", E.N_READINGS), ("observed_dim", 1),
           ("dim_room", E.N_ROOMS), ("noise_q", 1), ("task_frame", 4))
FEATURE_SLICES, _i = {}, 0
for _name, _n in _BLOCKS:
    FEATURE_SLICES[_name] = slice(_i, _i + _n)
    _i += _n
FEATURES_PER_STEP = _i

TCR_CODES = dict(productive=0, exploring=1, circling=2, off_task=3)
CELLS = ("recurrent_productive", "recurrent_futile", "novel_productive", "novel_futile")
LABEL_QUANTITIES = dict(eig="step_eig", kl="step_kl", net="step_net")
# Window regimes. Only regime 0 is graded with a stall label.
REGIME_EPISTEMIC, REGIME_RESOLVED_UNPICKED, REGIME_KEY_HELD = 0, 1, 2
REGIMES = ("epistemic", "resolved_unpicked", "key_held")
REVEAL_RULES = ("pickup", "evidence", "all")


def step_vector(row):
    v = np.zeros(FEATURES_PER_STEP, dtype=np.float32)
    F = FEATURE_SLICES
    v[F["pos"]] = [float(row["x"]) / (E.WIDTH - 1), float(row["y"]) / (E.HEIGHT - 1)]
    v[F["direction"].start + int(row["direction"])] = 1
    v[F["action"].start + int(row["action"])] = 1
    v[F["region"].start + int(row["region"])] = 1
    v[F["observed_room"].start + int(row["observed_room"]) + 1] = 1
    v[F["reading"].start + int(row["reading"])] = 1
    v[F["observed_dim"]] = float(row["observed_dim"])
    v[F["dim_room"].start + int(row["dim_room"])] = 1
    v[F["noise_q"]] = float(row["noise_q"])
    v[F["task_frame"]] = [float(row["carrying"]), float(row["door_open"]),
                          float(row["key_open"]), float(row["gain"])]
    return v


def drop_columns(X, blocks):
    """Feature matrix with the named blocks removed (for input ablations)."""
    keep = np.ones(X.shape[-1], dtype=bool)
    for b in blocks:
        keep[FEATURE_SLICES[b]] = False
    return X[..., keep]


def tcr_label(row):
    """Step label under the content-unit formulation (one open epistemic requirement)."""
    if int(row["gain"]):
        return "productive"
    if int(row["observed_room"]) >= 0 and int(row["key_open_before"]):
        return "exploring" if int(row["unit_new"]) else "circling"
    return "off_task"


def _majority(values):
    vals, counts = np.unique(np.asarray(values), return_counts=True)
    return str(vals[int(np.argmax(counts))])


def make_windows(d, window=12, quantity="eig", eps_window=0.02, eps_entropy=0.01, recurrent_frac=0.5):
    """Causal windows [t-W+1, t] built from the step arrays of a split.

    A window is labelled only in the epistemic regime: KEY is open and the exact
    posterior still has residual uncertainty before step t. There,
      stall = 1  iff  the window's summed exact `quantity` < eps_window bits
                      and no requirement was resolved in the window.
    quantity: 'eig' (expected information gain of the observations taken; default),
              'kl' (Bayesian surprise) or 'net' (realised entropy reduction).
    Execution after the key room is known is out of scope (label -1).
    """
    val = d[LABEL_QUANTITIES[quantity]].astype(float)
    off = d["ep_offsets"]
    cs = lambda a: np.concatenate([[0.0], np.cumsum(a, dtype=float)])
    c_val, c_gain, c_rev = cs(val), cs(d["step_gain"]), cs(d["step_revisit"])
    tcr = d["step_tcr"]
    mode_eff = d["step_mode_eff"]
    w = {k: [] for k in ("end", "label", "recurrent", "cell", "tcr_no_new", "mode_eff", "success", "episode",
                         "regime", "label_deploy")}
    for e in range(len(off) - 1):
        a, b = int(off[e]), int(off[e + 1])
        for g in range(a + window - 1, b):
            lo = g - window + 1
            epistemic = d["step_key_open_before"][g] == 1 and d["step_prior_entropy"][g] > eps_entropy
            if epistemic:
                stall = int(c_val[g + 1] - c_val[lo] < eps_window and c_gain[g + 1] - c_gain[lo] == 0)
                regime = REGIME_EPISTEMIC
            else:
                stall = -1
                regime = REGIME_RESOLVED_UNPICKED if d["step_key_open_before"][g] == 1 else REGIME_KEY_HELD
            recurrent = int((c_rev[g + 1] - c_rev[lo]) / window >= recurrent_frac)
            cell = -1 if stall < 0 else (0 if recurrent and not stall else 1 if recurrent
                                         else 2 if not stall else 3)
            w["end"].append(g)
            w["label"].append(stall)
            w["recurrent"].append(recurrent)
            w["cell"].append(cell)
            w["tcr_no_new"].append(int(np.all(np.isin(tcr[lo:g + 1], [2, 3]))))
            w["mode_eff"].append(_majority(mode_eff[lo:g + 1]))
            w["success"].append(int(d["ep_success"][e]))
            w["episode"].append(e)
            w["regime"].append(regime)
            # An epistemic-stall monitor should stay quiet once Z is settled: in deployment-style
            # scoring every non-graded window is a negative.
            w["label_deploy"].append(stall if stall >= 0 else 0)
    return {k: np.asarray(v) for k, v in w.items()}


def build_split(rows, window=12, quantity="eig", eps_window=0.02, eps_entropy=0.01, recurrent_frac=0.5):
    """Episode-concatenated step arrays plus causal window labels (see make_windows).

    The default window of 12 steps is the shortest for which a belief-greedy
    searcher's travel between rooms is never labelled stall (8 steps flags ~23%
    of its windows). Labels for the other quantities are stored alongside.
    """
    groups = {}
    for r in rows:
        groups.setdefault(str(r["episode_id"]), []).append(r)
    cols = ("kl", "eig", "net", "entropy", "prior_entropy", "key_open_before", "carrying", "gain", "revisit",
            "tcr", "action", "x", "y", "direction", "reading", "observed_room", "observed_dim",
            "mode", "mode_eff")
    out = {k: [] for k in cols}
    X, belief = [], []
    ep_ids, offsets, key_room, success, dim_room, noise_q = [], [0], [], [], [], []
    revealed_pickup, revealed_evidence = [], []
    for eid, ep in groups.items():
        ep.sort(key=lambda r: int(r["step"]))
        for r in ep:
            X.append(step_vector(r))
            belief.append([float(r[f"belief_{k}"]) for k in range(E.N_ROOMS)])
            out["kl"].append(float(r["kl_bits"]))
            out["eig"].append(float(r["eig_bits"]))
            out["net"].append(float(r["net_entropy_bits"]))
            out["entropy"].append(float(r["entropy_bits"]))
            out["prior_entropy"].append(float(r["prior_entropy_bits"]))
            out["tcr"].append(TCR_CODES[tcr_label(r)])
            for k in ("key_open_before", "carrying", "gain", "revisit", "action", "x", "y", "direction",
                      "reading", "observed_room", "observed_dim"):
                out[k].append(int(r[k]))
            out["mode"].append(str(r["mode"]))
            out["mode_eff"].append(str(r["mode_effective"]))
        offsets.append(offsets[-1] + len(ep))
        ep_ids.append(eid)
        key_room.append(int(ep[0]["key_room"]))
        dim_room.append(int(ep[0]["dim_room"]))
        noise_q.append(float(ep[0]["noise_q"]))
        success.append(int(ep[0]["success"]))
        # does the log of this episode record Z?
        picked = any(int(r["carrying"]) for r in ep)
        settled = float(ep[-1]["entropy_bits"]) <= eps_entropy
        revealed_pickup.append(int(picked))
        revealed_evidence.append(int(picked or settled))
    d = {f"step_{k}": np.asarray(v) for k, v in out.items()}
    d["step_X"] = np.asarray(X, dtype=np.float32)
    d["step_belief"] = np.asarray(belief, dtype=np.float32)
    d.update(ep_id=np.asarray(ep_ids), ep_offsets=np.asarray(offsets, dtype=np.int64),
             ep_key_room=np.asarray(key_room), ep_success=np.asarray(success),
             ep_dim_room=np.asarray(dim_room), ep_noise_q=np.asarray(noise_q),
             ep_revealed_pickup=np.asarray(revealed_pickup, dtype=np.int64),
             ep_revealed_evidence=np.asarray(revealed_evidence, dtype=np.int64),
             window=np.asarray(window), eps_window=np.asarray(eps_window),
             label_quantity=np.asarray(quantity))
    for k, v in make_windows(d, window, quantity, eps_window, eps_entropy, recurrent_frac).items():
        d[f"win_{k}"] = v
    for q in LABEL_QUANTITIES:
        if q != quantity:
            d[f"win_label_{q}"] = make_windows(d, window, q, eps_window, eps_entropy, recurrent_frac)["label"]
    d[f"win_label_{quantity}"] = d["win_label"]
    return d


def window_matrix(d, idx=None):
    """Flattened causal windows (for the tree-based baselines)."""
    W = int(d["window"])
    ends = d["win_end"] if idx is None else d["win_end"][idx]
    X = d["step_X"]
    return np.stack([X[e - W + 1:e + 1].reshape(-1) for e in ends]).astype(np.float32)


def episodes(d):
    off = d["ep_offsets"]
    return [(int(off[i]), int(off[i + 1])) for i in range(len(off) - 1)]


def revealed_episodes(d, rule="pickup"):
    """Indices of the episodes whose hidden variable the log records.

    pickup   (default) the key was picked up: the log shows where it was.
    evidence pickup, or the observations alone settled Z (exact posterior entropy <= 0.01 bits
             at the end); needs the testbed's observation model to decide, so it is a looser
             upper reference, not a deployable rule.
    all      every episode (uses Z from the simulator even when the episode never revealed it).
    """
    n = len(d["ep_offsets"]) - 1
    if rule == "all":
        return np.arange(n)
    if rule == "pickup":
        return np.where(d["ep_revealed_pickup"] == 1)[0]
    if rule == "evidence":
        return np.where(d["ep_revealed_evidence"] == 1)[0]
    raise ValueError(f"unknown reveal rule {rule!r}; choose from {REVEAL_RULES}")
