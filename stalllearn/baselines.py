"""Revisit, cycle and AST scores for recorded episodes.

The reported comparison uses the room-based resolution rules. The window-length
sweep uses the milestone rule, which marks the key resolved at pickup.
"""
from __future__ import annotations

import numpy as np

AST_PARAMS = dict(lam=5.0, d_min=0.2)


def window_mean(per_step, ends, window):
    c = np.concatenate([[0.0], np.cumsum(per_step, dtype=float)])
    ends = np.asarray(ends)
    return (c[ends + 1] - c[ends + 1 - window]) / window


def window_sum(per_step, ends, window):
    return window_mean(per_step, ends, window) * window


def revisit_scores(d):
    return d["step_revisit"].astype(float)


def cycle_window_scores(d, window, ends=None):
    """1 - (#distinct poses in window) / window, per window end."""
    x, y, r = d["step_x"], d["step_y"], d["step_direction"]
    out = []
    for e in (d["win_end"] if ends is None else ends):
        poses = set(zip(x[e - window + 1:e + 1], y[e - window + 1:e + 1], r[e - window + 1:e + 1]))
        out.append(1.0 - len(poses) / window)
    return np.asarray(out)


class _Basis:
    """Orthonormal basis of the span of past evidence vectors (SVD-truncation equivalent)."""

    def __init__(self, dim, tol=1e-5):
        self.Q = np.zeros((dim, 0))
        self.tol = tol

    def residual(self, r):
        return r - self.Q @ (self.Q.T @ r)

    def add(self, r):
        res = self.residual(r)
        n = np.linalg.norm(res)
        if n > self.tol:
            self.Q = np.column_stack([self.Q, res / n])


def _novelty(history, r, bounded):
    if bounded is None:
        res = history.residual(r)
        return float(np.clip(np.linalg.norm(res), 0, 1)), history.Q.shape[1]
    if len(history) == 0:
        return 1.0, 0
    V = np.column_stack(history)
    U, s, _ = np.linalg.svd(V, full_matrices=False)
    keep = s > 1e-5 * s.max()
    Uk = U[:, keep]
    res = r - Uk @ (Uk.T @ r)
    return float(np.clip(np.linalg.norm(res), 0, 1)), int(keep.sum())


def key_resolution(d, binding):
    """Instantaneous resolution s_KEY(t) in [0, 1] under a task binding."""
    n = len(d["step_X"])
    if binding == "milestone":
        return d["step_gain"].astype(float)
    if binding == "oracle_entropy":
        n_rooms = d["step_belief"].shape[1]
        return np.clip(1.0 - d["step_entropy"] / np.log2(n_rooms), 0, 1)
    if binding == "rooms":
        s = np.zeros(n)
        off = d["ep_offsets"]
        n_rooms = d["step_belief"].shape[1]
        for i in range(len(off) - 1):
            settled, located = set(), False
            for t in range(off[i], off[i + 1]):
                r, rd = int(d["step_observed_room"][t]), int(d["step_reading"][t])
                deterministic = rd in (3, 4) or (r >= 0 and d["step_observed_dim"][t] == 0 and rd in (1, 2))
                if r >= 0 and deterministic:
                    if rd in (1, 4):
                        located = True
                    else:
                        settled.add(r)
                if len(settled) >= n_rooms - 1:
                    located = True
                s[t] = 1.0 if located else len(settled) / (n_rooms - 1)
        return s
    raise ValueError(binding)


def ast_si_scores(d, history=None, binding="milestone", factor="volume"):
    """Per-step SI-perp. Exchanges are attributed to the open requirement
    (KEY while the key is not carried, then EXIT). Returns (scores, rank_frac).

    factor='volume' is the paper's (1 - upsilon_prev) unresolved-volume term;
    factor='indicator' replaces it with 1[upsilon_prev < 1] (open / resolved only).
    The two coincide for the milestone binding."""
    X = d["step_X"].astype(float)
    dim = X.shape[1]
    scores = np.zeros(len(X))
    rank_frac = np.zeros(len(X))
    off = d["ep_offsets"]
    s_key = None if binding == "milestone" else key_resolution(d, binding)
    for i in range(len(off) - 1):
        hist = {0: _Basis(dim) if history is None else [], 1: _Basis(dim) if history is None else []}
        ups = 0.0  # attained KEY resolution (running max), for partial bindings
        for t in range(off[i], off[i + 1]):
            r = X[t] / max(np.linalg.norm(X[t]), 1e-12)
            coord = 0 if d["step_key_open_before"][t] else 1
            h = hist[coord]
            first = (h.Q.shape[1] == 0) if history is None else (len(h) == 0)
            eta, rank = _novelty(h, r, history)
            mu = 1.0 - eta
            if s_key is None or coord == 1:
                rho = float(d["step_gain"][t])  # milestone: gain only when a requirement resolves
                upsilon_prev = 0.0
            else:
                upsilon_prev = ups
                ups = max(ups, float(s_key[t]))
                rho = max(ups - upsilon_prev, float(d["step_gain"][t]))
            D = max(AST_PARAMS["d_min"], 1.0 - AST_PARAMS["lam"] * rho)
            open_term = (1 - upsilon_prev) if factor == "volume" else float(upsilon_prev < 1)
            scores[t] = 0.0 if first else float(np.clip(D * mu * (1 - eta) * open_term, 0, 1))
            rank_frac[t] = rank / dim
            if history is None:
                h.add(r)
            else:
                h.append(r)
                if len(h) > history:
                    h.pop(0)
    return scores, rank_frac
