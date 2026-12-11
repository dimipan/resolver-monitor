"""Advantage under a prover (PAV-style progress), for the HiddenKeyRooms task.

Progress of a step = change in the prover's value: how much closer the step left a
fixed competent policy (the prover) to resolving the KEY requirement. Following
"Rewarding Progress" (Setlur et al.), this is the step-level advantage under a prover
distinct from the monitored agent.

Prover: the belief-greedy `Search` policy. Its decisions depend only on which rooms are
still possible (the support of the belief), the agent's pose and the true key room; the
dim room is always resolved by touching it, so noisy readings never change what it does.
Its time to pick up the key from any state is therefore deterministic and computed
exactly here from shortest-path tables (no Monte Carlo noise); `validate_against_rollouts`
checks this against real rollouts of the policy.

Value: V = gamma ** T, T = prover steps until the key is picked up (V = 1 once carried).

Two monitors are built from it:
  * prover_adv_exact    uses the true key room and the simulator map: a DIAGNOSTIC upper
                        reference for the prover-advantage family (not deployable).
  * prover_adv_learned  a GRU trained to regress V from the monitor's evidence stream
                        (V needs the key room at training time only, like the resolver).
Window stall score = minus the value gained over the window, V(end) - V(before start).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from stalllearn import envs as E
from stalllearn.features import drop_columns

GAMMA = 0.95
_TABLES = {}


def _passable(x, y, key_room):
    if (x, y) == E.CENTRES[key_room]:
        return False  # the key occupies the centre of its room
    if E.room_interior_of(x, y) is not None:
        return True
    if (x, y) in E.DOORWAYS:
        return True
    return y == E.CORRIDOR_Y and E.CORRIDOR_X[0] <= x <= E.CORRIDOR_X[1]


def _tables(key_room):
    """All-pairs shortest left/right/forward distances over poses, with the key cell blocked."""
    if key_room in _TABLES:
        return _TABLES[key_room]
    nodes = [(x, y, d) for x in range(E.WIDTH) for y in range(E.HEIGHT) for d in range(4)
             if _passable(x, y, key_room)]
    index = {p: i for i, p in enumerate(nodes)}
    nbrs = []
    for (x, y, d) in nodes:
        dx, dy = E.DIR_VEC[d]
        out = [index[(x, y, (d - 1) % 4)], index[(x, y, (d + 1) % 4)]]
        if (x + dx, y + dy, d) in index:
            out.append(index[(x + dx, y + dy, d)])
        nbrs.append(out)
    n = len(nodes)
    dist = np.full((n, n), 10 ** 6, dtype=np.int32)
    for s in range(n):
        dist[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                if dist[s, v] > dist[s, u] + 1:
                    dist[s, v] = dist[s, u] + 1
                    q.append(v)
    _TABLES[key_room] = (index, dist)
    return _TABLES[key_room]


_NEAREST = {}


def _nearest(pose, targets, key_room):
    """First target reached by the same breadth-first search as policies.plan
    (neighbour order forward, left, right), and its distance. Cached."""
    key = (pose, targets, key_room)
    if key in _NEAREST:
        return _NEAREST[key]
    if pose in targets:
        _NEAREST[key] = (pose, 0)
        return _NEAREST[key]
    seen = {pose: 0}
    q = deque([pose])
    found = None
    while q and found is None:
        x, y, d = q.popleft()
        dx, dy = E.DIR_VEC[d]
        for nxt in ((x + dx, y + dy, d), (x, y, (d - 1) % 4), (x, y, (d + 1) % 4)):
            if nxt in seen:
                continue
            if nxt[2] == d and not _passable(nxt[0], nxt[1], key_room):
                continue
            seen[nxt] = seen[(x, y, d)] + 1
            if nxt in targets:
                found = (nxt, seen[nxt])
                break
            q.append(nxt)
    _NEAREST[key] = found
    return found


def _touch(r):
    cx, cy = E.CENTRES[r]
    return [(cx, cy + 1, 3), (cx, cy - 1, 1), (cx - 1, cy, 0), (cx + 1, cy, 2)]


def _look(r):
    x, y = E.DOORWAYS[r]
    return [(x, y, E.INTO_ROOM_DIR[r])]


def prover_time(pose, candidates, certain, key_room, dim_room):
    """Steps for the belief-greedy prover to pick up the key.

    candidates: rooms still possible but not certain; certain: room known to hold the key or None."""
    if not _passable(pose[0], pose[1], key_room):
        return None
    cur = pose
    cand = set(candidates)
    t = 0
    for _ in range(2 * E.N_ROOMS + 2):
        if certain is not None:
            hit = _nearest(cur, frozenset(p for p in _touch(certain) if _passable(p[0], p[1], key_room)), key_room)
            return None if hit is None else t + hit[1] + 1  # walk, then pick up
        owner = {}
        for r in cand:
            for p in (_touch(r) if r == dim_room else _look(r)):
                if _passable(p[0], p[1], key_room):
                    owner[p] = r
        hit = _nearest(cur, frozenset(owner), key_room)
        if hit is None:
            return None
        cur, steps = hit
        r = owner[cur]
        touch = r == dim_room
        t += steps
        if touch:
            t += 1  # pick-up attempt
            if r == key_room:
                return t
            cand.discard(r)
        elif r == key_room:
            certain = r
            continue
        else:
            cand.discard(r)
        if len(cand) == 1:
            certain = next(iter(cand))
    return None


def exact_values(d, gamma=GAMMA):
    """Per-step prover value after each step, and the value before each step."""
    off = d["ep_offsets"]
    n = len(d["step_X"])
    v_after = np.ones(n)
    v_before = np.ones(n)
    for e in range(len(off) - 1):
        z, dim = int(d["ep_key_room"][e]), int(d["ep_dim_room"][e])
        prev = None
        for t in range(off[e], off[e + 1]):
            if t == off[e]:
                prev = _initial_value(d, t, z, dim, gamma)
            v_before[t] = prev
            if d["step_key_open_before"][t] == 0 or d["step_gain"][t] and d["step_key_open_before"][t]:
                v = 1.0
            else:
                b = d["step_belief"][t]
                support = [r for r in range(E.N_ROOMS) if b[r] > 1e-9]
                certain = support[0] if len(support) == 1 else None
                cand = [] if certain is not None else support
                pose = (int(d["step_x"][t]), int(d["step_y"][t]), int(d["step_direction"][t]))
                T = prover_time(pose, cand, certain, z, dim)
                v = gamma ** T if T is not None else prev
            v_after[t] = v
            prev = v
    return v_after, v_before


def _initial_value(d, t, z, dim, gamma):
    """Value before the first step: reconstruct the start pose from the first action."""
    x, y, r = int(d["step_x"][t]), int(d["step_y"][t]), int(d["step_direction"][t])
    a = int(d["step_action"][t])
    if a == 0:
        r = (r + 1) % 4
    elif a == 1:
        r = (r - 1) % 4
    elif a == 2:
        dx, dy = E.DIR_VEC[r]
        if (x - dx, y - dy) != (x, y) and _passable(x - dx, y - dy, z):
            x, y = x - dx, y - dy
    T = prover_time((x, y, r), list(range(E.N_ROOMS)), None, z, dim)
    return gamma ** T if T is not None else 0.0


def window_progress(v_after, v_before, ends, window):
    ends = np.asarray(ends)
    return v_after[ends] - v_before[ends - window + 1]


# --------------------------------------------------------------------------- learned value
def train_value(train_d, val_d, v_train, v_val, hidden=128, epochs=40, batch=64, lr=3e-3, patience=6,
                seed=0, drop=("action",), log=print):
    """GRU regressing the exact prover value from the evidence stream (sigmoid output, MSE)."""
    import torch
    from stalllearn.resolver import _pad, build_model
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def seqs(d, v):
        off = d["ep_offsets"]
        X = drop_columns(d["step_X"], drop) if drop else d["step_X"]
        m = d["step_key_open_before"].astype(np.float32)
        return ([X[off[i]:off[i + 1]] for i in range(len(off) - 1)],
                [v[off[i]:off[i + 1]].astype(np.float32) for i in range(len(off) - 1)],
                [m[off[i]:off[i + 1]] for i in range(len(off) - 1)])

    xs, ys, ms = seqs(train_d, v_train)
    vx, vy, vm = seqs(val_d, v_val)
    model = build_model(xs[0].shape[1], 1, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def loss(X, Y, M, idx):
        Xp, mask = _pad([X[i] for i in idx])
        Yp = _pad([Y[i][:, None] for i in idx])[0][..., 0]
        Mp = _pad([M[i][:, None] for i in idx])[0][..., 0] * mask
        Xp, Yp, Mp = (torch.tensor(a) for a in (Xp, Yp, Mp))
        pred = torch.sigmoid(model(Xp)[..., 0])
        return (((pred - Yp) ** 2) * Mp).sum() / Mp.sum().clamp_min(1.0)

    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(xs))
        for k in range(0, len(order), batch):
            l_ = loss(xs, ys, ms, order[k:k + batch])
            opt.zero_grad()
            l_.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([float(loss(vx, vy, vm, np.arange(k, min(k + batch, len(vx)))))
                                for k in range(0, len(vx), batch)]))
        log(f"epoch {ep + 1:3d}  val MSE {vl:.5f}")
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, dict(val_mse=best, hidden=hidden, n_in=int(xs[0].shape[1]), n_classes=1, drop=list(drop))


def predict_value(model, d, drop=("action",), batch=128):
    """Learned V per step (after the step) and before the step (previous prediction; first = sigmoid at h0)."""
    import torch
    from stalllearn.resolver import _pad
    off = d["ep_offsets"]
    X = drop_columns(d["step_X"], drop) if drop else d["step_X"]
    seqs = [X[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    out = []
    model.eval()
    with torch.no_grad():
        for k in range(0, len(seqs), batch):
            chunk = seqs[k:k + batch]
            Xp, _ = _pad(chunk)
            p = torch.sigmoid(model(torch.tensor(Xp))[..., 0]).numpy()
            out.extend(p[i, :len(s)] for i, s in enumerate(chunk))
    v_after = np.concatenate(out).astype(float)
    v_before = np.empty_like(v_after)
    for i in range(len(off) - 1):
        a, b = off[i], off[i + 1]
        v_before[a] = v_after[a]  # no pre-step prediction; first step contributes no progress
        v_before[a + 1:b] = v_after[a:b - 1]
    return v_after, v_before
