"""GRU-LM baseline (Candidate A) — spec v1.3.5 cell semantics, single layer.

Standard GRU cell on token embeddings with tied-embedding output head.
Implements the exact same window interface as DFN-1 so the trainer, optimizer,
clipping, accounting and tests are shared. State: h_t (d scalars) — bounded.

Frozen equations (docs/MATHEMATICAL_FOUNDATIONS.md Section 2):
    r = sigma(W_r a + U_r h_prev + b_r)
    z = sigma(W_z a + U_z h_prev + b_z)
    n = tanh (W_n a + U_n (r . h_prev) + b_n)
    h = (1 - z) . n + z . h_prev
Note: this z convention retains the previous state when z -> 1 (the Stage 2.6
v1.0 spec's declared convention).
"""
from __future__ import annotations

import numpy as np

from .ops import OpsCounter


def init_params(V: int, d: int, seed: int) -> dict:
    """Frozen initialization; same provenance scheme as DFN (spec C.5)."""
    p = {}
    rngE = np.random.default_rng(10000 * seed + 0)
    rng0 = np.random.default_rng(10000 * seed + 1)
    rng1 = np.random.default_rng(10000 * seed + 2)
    rng2 = np.random.default_rng(10000 * seed + 3)
    rng3 = np.random.default_rng(10000 * seed + 4)
    rng4 = np.random.default_rng(10000 * seed + 5)
    rng5 = np.random.default_rng(10000 * seed + 6)
    p["E"] = rngE.normal(0.0, 0.02, size=(V, d)).astype(np.float32)
    lim = np.sqrt(3.0 / d)
    for name, rng in (("Wr", rng0), ("Wz", rng1), ("Wn", rng2),
                      ("Ur", rng3), ("Uz", rng4), ("Un", rng5)):
        p[name] = rng.uniform(-lim, lim, size=(d, d)).astype(np.float32)
    for name in ("br", "bz", "bn"):
        p[name] = np.zeros((d,), dtype=np.float32)
    return p


def zero_state(B: int, d: int) -> dict:
    return {"h": np.zeros((B, d), dtype=np.float32)}


def state_size(d: int) -> int:
    return d


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward_window(params, tokens, state, ops: OpsCounter):
    p = params
    B, T = tokens.shape
    d = p["E"].shape[1]
    h = state["h"]
    E, Wr, Wz, Wn, Ur, Uz, Un, br, bz, bn = (
        p["E"], p["Wr"], p["Wz"], p["Wn"], p["Ur"], p["Uz"], p["Un"],
        p["br"], p["bz"], p["bn"])

    h_list = [h]
    tok_l, r_l, z_l, n_l, x_l = [], [], [], [], []

    for t in range(T):
        tok = tokens[:, t]
        x = E[tok]                                      # gather
        a = x
        pre_r = a @ Wr.T + h @ Ur.T + br                # mm 2d^2, ew_add 2d
        r = _sigmoid(pre_r)                             # nl d
        pre_z = a @ Wz.T + h @ Uz.T + bz                # mm 2d^2, ew_add 2d
        z = _sigmoid(pre_z)                             # nl d
        rh = r * h                                      # ew_mul d
        pre_n = a @ Wn.T + rh @ Un.T + bn               # mm 2d^2, ew_add 2d
        n = np.tanh(pre_n)                              # nl d
        h = (1.0 - z) * n + z * h                       # ew_add 2d, ew_mul 2d
        ops.add(mm_mac=B * 6 * d * d, ew_add=B * 6 * d, ew_mul=B * 3 * d,
                nl=B * 3 * d)
        h_list.append(h)
        tok_l.append(tok); r_l.append(r); z_l.append(z); n_l.append(n); x_l.append(x)

    h_seq = np.stack(h_list[1:], axis=1)
    cache = dict(tokens=tokens, h_list=h_list, r=r_l, z=z_l, n=n_l, x=x_l)
    return h_seq, cache


def backward_window(params, gl, cache, ops: OpsCounter, head_grad=False):
    p = params
    E, Wr, Wz, Wn, Ur, Uz, Un = p["E"], p["Wr"], p["Wz"], p["Wn"], p["Ur"], p["Uz"], p["Un"]
    B, T, V = gl.shape
    d = E.shape[1]
    tokens = cache["tokens"]

    grads = {k: np.zeros_like(v) for k, v in p.items()}
    G_h = np.zeros((B, d), dtype=params["E"].dtype)

    for t in range(T - 1, -1, -1):
        tok = tokens[:, t]
        x = cache["x"][t]
        r = cache["r"][t]; z = cache["z"][t]; n = cache["n"][t]
        h_prev = cache["h_list"][t]
        gl_t = gl[:, t, :]

        if head_grad:
            dh = gl_t + G_h                             # ew_add d
            ops.add(ew_add=B * d)
        else:
            dh = gl_t @ E + G_h                         # mm V*d, ew_add d
            grads["E"] += gl_t.T @ cache["h_list"][t + 1]  # mm V*d
            ops.add(mm_mac=2 * B * V * d, ew_add=B * d)

        # h = (1-z) n + z h_prev
        one_m_z = 1.0 - z                               # ew_add d
        G_n = dh * one_m_z                              # ew_mul d
        G_z_h = dh * (h_prev - n)                       # ew_mul d, ew_add d
        ops.add(ew_add=2 * B * d, ew_mul=2 * B * d)

        # z gate
        G_z = G_z_h * z * (1.0 - z)                     # ew_mul 2d
        grads["Wz"] += G_z.T @ x                        # mm d^2
        grads["Uz"] += G_z.T @ h_prev                   # mm d^2
        grads["bz"] += G_z.sum(axis=0)                  # ew_add d
        G_hprev = G_z @ Uz                              # mm d^2  (Uz^T G_z)
        ops.add(mm_mac=3 * B * d * d, ew_mul=B * 2 * d, ew_add=B * d)

        # n gate (tanh)
        G_n = G_n * (1.0 - n * n)                       # ew_mul 2d, ew_add d
        grads["Wn"] += G_n.T @ x                        # mm d^2
        rh = r * h_prev
        grads["Un"] += G_n.T @ rh                       # mm d^2
        grads["bn"] += G_n.sum(axis=0)                  # ew_add d
        G_rh = G_n @ Un                                 # mm d^2
        ops.add(mm_mac=3 * B * d * d, ew_mul=3 * B * d, ew_add=2 * B * d)

        # r gate: rh = r * h_prev
        G_r = G_rh * h_prev                             # ew_mul d
        G_hprev += G_rh * r                             # ew_mul d  (carry through h_prev in rh)
        G_r = G_r * r * (1.0 - r)                       # ew_mul 2d, ew_add d
        grads["Wr"] += G_r.T @ x                        # mm d^2
        grads["Ur"] += G_r.T @ h_prev                   # mm d^2
        grads["br"] += G_r.sum(axis=0)                  # ew_add d
        G_hprev += G_r @ Ur                             # mm d^2
        # carry from z * h_prev
        G_hprev += dh * z                               # ew_mul d
        ops.add(mm_mac=3 * B * d * d, ew_mul=B * 5 * d, ew_add=B * 2 * d)

        # input path: pre_r/pre_z/pre_n each take a = x
        G_a = G_n @ Wn + G_z @ Wz + G_r @ Wr            # mm 3d^2
        np.add.at(grads["E"], tok, G_a)                 # scatter: ew_add d
        ops.add(mm_mac=3 * B * d * d, ew_add=B * d)

        G_h = G_hprev

    return grads
