"""Privileged-information resolver: the proposed estimator of epistemic yield.

A GRU reads the monitor's evidence stream and predicts the hidden task variable
(the key room) at every step. It is trained ONLY on the key room, which is known
at training time; it never sees information-gain values, stall labels, or the
posterior. At run time it needs nothing privileged.

Learned yield at step t = KL( p_theta(Z | h_t) || p_theta(Z | h_{t-1}) ), in bits,
with p_theta(Z | h_0) = uniform: the resolver's Bayesian surprise. If the resolver
matches the Bayes posterior this equals the exact surprise, and its sum over a
window is an unbiased estimate of the window's expected information gain (the
label quantity), since E[KL(posterior || prior)] = expected information gain.

The resolver drops the action feature block. Training uses episodes whose logs
record the answer, except in the privileged-answer comparison.
At run time the monitor uses its own belief entropy and the key-held flag.
"""
from __future__ import annotations

import numpy as np

from stalllearn.features import drop_columns


def _torch():
    import torch
    return torch


def build_model(n_in, n_classes, hidden=64):
    torch = _torch()
    nn = torch.nn

    class Resolver(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(n_in, hidden, batch_first=True)
            self.head = nn.Linear(hidden, n_classes)

        def forward(self, x):
            h, _ = self.gru(x)
            return self.head(h)

    return Resolver()


def _pad(seqs):
    T = max(len(s) for s in seqs)
    X = np.zeros((len(seqs), T, seqs[0].shape[1]), dtype=np.float32)
    M = np.zeros((len(seqs), T), dtype=np.float32)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
        M[i, :len(s)] = 1
    return X, M


def sequences(d, drop=(), episodes=None):
    """Per-episode inputs, open-question masks and hidden variable.

    episodes: optional index array; None keeps every episode."""
    off = d["ep_offsets"]
    X = drop_columns(d["step_X"], drop) if drop else d["step_X"]
    idx = np.arange(len(off) - 1) if episodes is None else np.asarray(episodes, dtype=np.int64)
    seqs = [X[off[i]:off[i + 1]] for i in idx]
    masks = [d["step_key_open_before"][off[i]:off[i + 1]].astype(np.float32) for i in idx]
    return seqs, masks, d["ep_key_room"].astype(np.int64)[idx]


def _loss(model, seqs, masks, z, idx, device):
    torch = _torch()
    X, M = _pad([seqs[i] for i in idx])
    K = _pad([masks[i][:, None] for i in idx])[0][..., 0]
    M = M * K  # train while the key room is still an open question
    X, M = torch.tensor(X, device=device), torch.tensor(M, device=device)
    Z = torch.tensor(z[idx], device=device)[:, None].expand(-1, X.shape[1])
    logits = model(X)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), Z.reshape(-1),
                                           reduction="none").reshape(M.shape)
    return (ce * M).sum() / M.sum().clamp_min(1.0)


def train(train_d, val_d, n_classes, hidden=128, epochs=60, batch=64, lr=3e-3, patience=8,
          seed=0, device="cpu", log=print, drop=(), train_episodes=None, val_episodes=None):
    """train_episodes / val_episodes: which episodes may be used; None = all."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    s_tr, m_tr, z_tr = sequences(train_d, drop, train_episodes)
    s_va, m_va, z_va = sequences(val_d, drop, val_episodes)
    if not s_tr or not s_va:
        raise RuntimeError("No training or validation episodes left after the reveal rule; collect more episodes")
    model = build_model(s_tr[0].shape[1], n_classes, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(s_tr))
        for k in range(0, len(order), batch):
            loss = _loss(model, s_tr, m_tr, z_tr, order[k:k + batch], device)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([float(_loss(model, s_va, m_va, z_va, np.arange(k, min(k + batch, len(s_va))), device))
                                for k in range(0, len(s_va), batch)]))
        log(f"epoch {ep + 1:3d}  val CE {vl:.4f} nats")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, dict(val_ce_nats=best, hidden=hidden, n_in=int(s_tr[0].shape[1]), n_classes=n_classes,
                       drop=list(drop), train_episodes=len(s_tr), val_episodes=len(s_va))


def predict_beliefs(model, d, device="cpu", batch=128, drop=()):
    """Per-step predicted distribution over the hidden variable, concatenated like step_X."""
    torch = _torch()
    seqs, _, _ = sequences(d, drop)
    out = []
    model.eval()
    with torch.no_grad():
        for k in range(0, len(seqs), batch):
            chunk = seqs[k:k + batch]
            X, _ = _pad(chunk)
            p = torch.softmax(model(torch.tensor(X, device=device)), -1).cpu().numpy()
            out.extend(p[i, :len(s)] for i, s in enumerate(chunk))
    return np.concatenate(out).astype(np.float64)


def learned_yield(beliefs, d):
    """KL(p_t || p_{t-1}) in bits per step; p_{-1} is uniform."""
    off = d["ep_offsets"]
    n = beliefs.shape[1]
    y = np.zeros(len(beliefs))
    for i in range(len(off) - 1):
        prev = np.full(n, 1.0 / n)
        for t in range(off[i], off[i + 1]):
            p = np.clip(beliefs[t], 1e-12, 1)
            y[t] = float(np.sum(p * (np.log2(p) - np.log2(np.clip(prev, 1e-12, 1)))))
            prev = p
    return y


def belief_entropy_bits(beliefs):
    """Entropy (bits) of each row of a belief matrix."""
    p = np.clip(np.asarray(beliefs, dtype=float), 1e-12, 1)
    return -(p * np.log2(p)).sum(-1)


def gate_open(beliefs, carrying, gate_bits):
    """The monitor's own judgement that Z is still open at each step.

    Open iff the key is not held (an observable task-frame input) and the resolver's belief
    entropy exceeds gate_bits. gate_bits <= 0 disables the entropy part."""
    open_ = np.asarray(carrying) == 0
    if gate_bits > 0:
        open_ = open_ & (belief_entropy_bits(beliefs) > gate_bits)
    return open_


def answer_log_gain(beliefs, d, base_prior=None):
    """Answer-conditioned gain per step (Ton et al., 2025): log2 b_t(z*) - log2 b_{t-1}(z*), with z*
    the episode's true Z and b_{-1} uniform. Needs Z, so it is a privileged reference; averaging it
    over z* ~ b_t gives the belief KL used by the monitor."""
    off = d["ep_offsets"]
    n = beliefs.shape[1]
    out = np.zeros(len(beliefs))
    for i in range(len(off) - 1):
        z = int(d["ep_key_room"][i])
        prev = 1.0 / n
        for t in range(off[i], off[i + 1]):
            cur = float(np.clip(beliefs[t, z], 1e-12, 1))
            out[t] = np.log2(cur) - np.log2(prev)
            prev = cur
    return out


def entropy_drop_steps(beliefs, d):
    """H(b_{t-1}) - H(b_t) per step, with b_{-1} uniform; can be negative."""
    off = d["ep_offsets"]
    H = belief_entropy_bits(beliefs)
    out = np.zeros(len(H))
    for i in range(len(off) - 1):
        prev = np.log2(beliefs.shape[1])
        for t in range(off[i], off[i + 1]):
            out[t] = prev - H[t]
            prev = H[t]
    return out


def save(model, meta, path):
    torch = _torch()
    torch.save(dict(state=model.state_dict(), meta=meta), path)


def load(path, device="cpu"):
    torch = _torch()
    blob = torch.load(path, map_location=device, weights_only=True)
    m = blob["meta"]
    model = build_model(m["n_in"], m["n_classes"], m["hidden"]).to(device)
    model.load_state_dict(blob["state"])
    return model, m
