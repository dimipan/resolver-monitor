"""ETD-style episodic novelty through learned temporal distance (Jiang et al., ICLR 2025).

An embedding phi is trained contrastively so that distance in embedding space reflects
temporal distance: positives are (s_t, s_{t+k}) from the same episode with k drawn from a
geometric distribution, negatives are the other positives in the batch, and the energy is
the negative embedding distance. ETD's quasimetric parameterisation is replaced by a
symmetric Euclidean metric (a simplification, stated wherever results are reported).

Episodic novelty at step t = min over earlier steps j of the same episode of
||phi(s_t) - phi(s_j)||. It is task-agnostic: the strongest learned form of "have we been
here before?" in the comparison. Window stall score = minus the mean novelty in the window.
"""
from __future__ import annotations

import numpy as np

from stalllearn.features import drop_columns


def _model(n_in, dim=32, hidden=128):
    import torch
    nn = torch.nn
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, dim))


def _pairs(off, rng, n, p_geom):
    eps = rng.integers(0, len(off) - 1, size=n)
    a, b = [], []
    for e in eps:
        lo, hi = int(off[e]), int(off[e + 1])
        if hi - lo < 2:
            continue
        t = int(rng.integers(lo, hi - 1))
        k = int(rng.geometric(p_geom))
        a.append(t)
        b.append(min(t + k, hi - 1))
    return np.array(a), np.array(b)


def train(train_d, val_d, drop=("action",), dim=32, steps=3000, batch=256, lr=1e-3, p_geom=0.1, seed=0, log=print):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.tensor(drop_columns(train_d["step_X"], drop) if drop else train_d["step_X"])
    Xv = torch.tensor(drop_columns(val_d["step_X"], drop) if drop else val_d["step_X"])
    net = _model(X.shape[1], dim)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def loss(Xs, off, r):
        a, b = _pairs(off, r, batch, p_geom)
        za, zb = net(Xs[a]), net(Xs[b])
        logits = -torch.cdist(za, zb)
        return torch.nn.functional.cross_entropy(logits, torch.arange(len(a)))

    for it in range(steps):
        l_ = loss(X, train_d["ep_offsets"], rng)
        opt.zero_grad()
        l_.backward()
        opt.step()
        if (it + 1) % 500 == 0:
            with torch.no_grad():
                vl = float(np.mean([float(loss(Xv, val_d["ep_offsets"], np.random.default_rng(k))) for k in range(5)]))
            log(f"step {it + 1:5d}  train {float(l_):.3f}  val InfoNCE {vl:.3f}")
    return net, dict(dim=dim, n_in=int(X.shape[1]), drop=list(drop), p_geom=p_geom, steps=steps)


def novelty(net, d, drop=("action",)):
    """Episodic novelty per step: min embedding distance to earlier steps of the same episode."""
    import torch
    X = torch.tensor(drop_columns(d["step_X"], drop) if drop else d["step_X"])
    with torch.no_grad():
        Z = net(X).numpy()
    off = d["ep_offsets"]
    nov = np.zeros(len(Z))
    for e in range(len(off) - 1):
        a, b = int(off[e]), int(off[e + 1])
        Ze = Z[a:b]
        D = np.sqrt(((Ze[:, None, :] - Ze[None, :, :]) ** 2).sum(-1))
        for i in range(1, b - a):
            nov[a + i] = D[i, :i].min()
        nov[a] = np.nan
    first = np.isnan(nov)
    nov[first] = np.nanmax(nov) if np.isfinite(np.nanmax(nov)) else 1.0  # first step is maximally novel
    return nov


def save(net, meta, path):
    import torch
    torch.save(dict(state=net.state_dict(), meta=meta), path)


def load(path):
    import torch
    blob = torch.load(path, weights_only=True)
    m = blob["meta"]
    net = _model(m["n_in"], m["dim"])
    net.load_state_dict(blob["state"])
    net.eval()
    return net, m
