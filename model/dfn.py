"""DFN-1: Gated delta-rule fast-weight network LM (WU4 frozen spec v1.0).

Micro-scale instantiation of the Gated DeltaNet family (Yang et al.,
arXiv:2412.06464; TTT arXiv:2407.04620; Titans arXiv:2501.00663; fast-weight
programmers, Schlag et al. arXiv:2102.11174). No novelty claim. Exact frozen
equations: docs/ARCHITECTURE_SPECIFICATION.md Part C and
docs/MATHEMATICAL_FOUNDATIONS.md Section 3.

Bounded causal state: (S_t, h_t) of size d*d + d, independent of sequence
length. Strictly causal. All arithmetic float32.

Every operation site carries an exact OpsCounter increment; tests/test_e0.py
asserts site totals == analytic totals from model/ops.py.
"""
from __future__ import annotations

import numpy as np

from .ops import OpsCounter, CATEGORIES

EPS_NORM = 1e-6  # frozen in spec C.3


def init_params(V: int, d: int, seed: int) -> dict:
    """Frozen initialization (spec C.5). Deterministic given (V, d, seed)."""
    p = {}
    # child streams in the frozen draw order: E, Wq, Wk, Wv, wb, wl, Wz, Wh, Uh
    rngE = np.random.default_rng(10000 * seed + 0)
    rngQ = np.random.default_rng(10000 * seed + 1)
    rngK = np.random.default_rng(10000 * seed + 2)
    rngV = np.random.default_rng(10000 * seed + 3)
    rngB = np.random.default_rng(10000 * seed + 4)
    rngL = np.random.default_rng(10000 * seed + 5)
    rngZ = np.random.default_rng(10000 * seed + 6)
    rngH = np.random.default_rng(10000 * seed + 7)
    rngU = np.random.default_rng(10000 * seed + 8)
    p["E"] = (rngE.normal(0.0, 0.02, size=(V, d))).astype(np.float32)
    lim = np.sqrt(3.0 / d)
    p["Wq"] = rngQ.uniform(-lim, lim, size=(d, d)).astype(np.float32)
    p["Wk"] = rngK.uniform(-lim, lim, size=(d, d)).astype(np.float32)
    p["Wv"] = rngV.uniform(-lim, lim, size=(d, d)).astype(np.float32)
    p["wb"] = rngB.normal(0.0, 0.01, size=(d,)).astype(np.float32)
    p["bb"] = np.array([-2.0], dtype=np.float32)
    p["wl"] = rngL.normal(0.0, 0.01, size=(d,)).astype(np.float32)
    p["bl"] = np.array([2.0], dtype=np.float32)
    limz = np.sqrt(2.0 / d)
    p["Wz"] = rngZ.uniform(-limz, limz, size=(d, 2 * d)).astype(np.float32)
    p["Wh"] = rngH.uniform(-lim, lim, size=(d, d)).astype(np.float32)
    p["Uh"] = rngU.uniform(-lim, lim, size=(d, d)).astype(np.float32)
    p["bh"] = np.zeros((d,), dtype=np.float32)
    return p


def zero_state(B: int, d: int) -> dict:
    return {"S": np.zeros((B, d, d), dtype=np.float32),
            "h": np.zeros((B, d), dtype=np.float32)}


def state_size(d: int) -> int:
    """Persistent causal state size in scalars (bounded, t-independent)."""
    return d * d + d


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward_window(params, tokens, state, ops: OpsCounter):
    """tokens: (B, T) int32. state: zero_state-shaped. Returns (h_seq, cache)."""
    p = params
    B, T = tokens.shape
    d = p["E"].shape[1]
    S = state["S"]
    h = state["h"]
    E, Wq, Wk, Wv, wb, bb, wl, bl, Wz, Wh, Uh, bh = (
        p["E"], p["Wq"], p["Wk"], p["Wv"], p["wb"], p["bb"],
        p["wl"], p["bl"], p["Wz"], p["Wh"], p["Uh"], p["bh"])

    S_list = [S]
    h_list = [h]
    khat_l, q_l, u_l, r_l, m_l, beta_l, lam_l, z_l, y_l = [], [], [], [], [], [], [], [], []

    for t in range(T):
        tok = tokens[:, t]
        x = E[tok]                                     # (B, d) gather: 1 row read/token
        q = x @ Wq.T                                   # mm d^2
        k = x @ Wk.T                                   # mm d^2
        v = x @ Wv.T                                   # mm d^2
        ops.add(mm_mac=3 * B * d * d)

        m2 = np.sum(k * k, axis=1)                     # ew_mul d, ew_add d
        m = np.sqrt(m2)                                # nl 1 (sqrt), ctl 1
        m = np.maximum(m, np.float32(EPS_NORM))        # ctl 1
        khat = k / m[:, None]                          # div d
        ops.add(ew_mul=B * d, ew_add=B * d, div=B * d, nl=B, ctl=2 * B)

        pb = x @ wb + bb                               # ew_mul d, ew_add d (+b: 1)
        beta = _sigmoid(pb)                            # nl 1
        pl = x @ wl + bl                               # ew_mul d, ew_add d (+b: 1)
        lam = _sigmoid(pl)                             # nl 1
        ops.add(ew_mul=2 * B * d, ew_add=2 * B * (d + 1), nl=2 * B)

        r = np.matmul(S, khat[:, :, None])[:, :, 0]    # mm d^2
        ops.add(mm_mac=B * d * d)

        lamr = lam[:, None] * r                        # ew_mul d
        u = v - lamr                                   # ew_add d
        bu = beta[:, None] * u                         # ew_mul d
        ops.add(ew_mul=2 * B * d, ew_add=B * d)

        write = bu[:, :, None] * khat[:, None, :]      # rank1 d^2 (outer)
        lamS = lam[:, None, None] * S                  # rank1 d^2 (scalar*matrix)
        S = lamS + write                               # ew_add d^2
        ops.add(rank1=2 * B * d * d, ew_add=B * d * d)

        y = np.matmul(S, q[:, :, None])[:, :, 0]       # mm d^2
        ops.add(mm_mac=B * d * d)

        xy = np.concatenate([x, y], axis=1)            # (B, 2d)
        zpre = xy @ Wz.T                               # mm 2d^2
        z = np.tanh(zpre)                              # nl d
        ops.add(mm_mac=B * 2 * d * d, nl=B * d)

        hpre = z @ Wh.T + h @ Uh.T + bh                # mm 2d^2, ew_add d
        h = np.tanh(hpre)                              # nl d
        ops.add(mm_mac=B * 2 * d * d, ew_add=B * d, nl=B * d)

        S_list.append(S)
        h_list.append(h)
        khat_l.append(khat); q_l.append(q); u_l.append(u); r_l.append(r)
        m_l.append(m); beta_l.append(beta); lam_l.append(lam); z_l.append(z)
        y_l.append(y)

    h_seq = np.stack(h_list[1:], axis=1)               # (B, T, d)
    cache = dict(tokens=tokens, S_list=S_list, h_list=h_list,
                 khat=khat_l, q=q_l, u=u_l, r=r_l, m=m_l,
                 beta=beta_l, lam=lam_l, z=z_l, y=y_l)
    return h_seq, cache


def backward_window(params, gl, cache, ops: OpsCounter, head_grad=False):
    """gl: (B, T, V) gradient at logits (already masked/scaled by trainer), OR
    with head_grad=True: (B, T, d) gradient at h_seq (head backward already
    applied by the trainer's alternative head, e.g. sampled softmax).
    Returns grads dict (E receives head part + scatter when head_grad=False)."""
    p = params
    E, Wq, Wk, Wv, wb, wl, Wz, Wh, Uh = (
        p["E"], p["Wq"], p["Wk"], p["Wv"], p["wb"], p["wl"], p["Wz"], p["Wh"], p["Uh"])
    B, T, V = gl.shape
    d = E.shape[1]
    tokens = cache["tokens"]

    grads = {k: np.zeros_like(v) for k, v in params.items()}

    S_prev_list = cache["S_list"][:-1]                 # S_{t-1} for t=0..T-1
    h_prev_list = cache["h_list"][:-1]

    pdt = params["E"].dtype
    G_S = np.zeros((B, d, d), dtype=pdt)
    G_h = np.zeros((B, d), dtype=pdt)

    for t in range(T - 1, -1, -1):
        tok = tokens[:, t]
        x = E[tok]
        khat = cache["khat"][t]; q = cache["q"][t]; u = cache["u"][t]
        r = cache["r"][t]; m = cache["m"][t]
        beta = cache["beta"][t]; lam = cache["lam"][t]; z = cache["z"][t]
        S_prev = S_prev_list[t]; h_prev = h_prev_list[t]
        gl_t = gl[:, t, :]
        h_t = cache["h_list"][t + 1]
        if head_grad:
            # alternative head (e.g. sampled softmax) already did its backward:
            # gl is dL/dh_t directly (B, d); no E matmuls here
            dh = gl_t + G_h                            # ew_add d
            ops.add(ew_add=B * d)
        else:
            dh = gl_t @ E + G_h                        # head: mm V*d ; carried: ew_add d
            grads["E"] += gl_t.T @ h_t                 # E grad from head (mm V*d)
            ops.add(mm_mac=2 * B * V * d, ew_add=B * d)
        one_m_h2 = 1.0 - h_t * h_t                     # ew_mul d, ew_add d
        G_hpre = dh * one_m_h2                         # ew_mul d
        G_z_full = G_hpre @ Wh                         # mm d^2  (hpre = z @ Wh.T)
        grads["Wh"] += G_hpre.T @ z                    # mm d^2
        G_hprev = G_hpre @ Uh                          # mm d^2  (hpre = h @ Uh.T)
        grads["Uh"] += G_hpre.T @ h_prev               # mm d^2
        grads["bh"] += G_hpre.sum(axis=0)              # ew_add d
        ops.add(ew_mul=2 * B * d, ew_add=2 * B * d, mm_mac=4 * B * d * d)

        # z = tanh(xy @ Wz^T)
        Gz = G_z_full * (1.0 - z * z)                  # ew_mul 2d, ew_add d
        y_t = cache["y"][t]                            # stored (no recompute)
        xy = np.concatenate([x, y_t], axis=1)
        G_xy = Gz @ Wz                                 # mm 2d^2 (zpre = xy @ Wz.T)
        grads["Wz"] += Gz.T @ xy                       # mm 2d^2
        ops.add(ew_mul=2 * B * d, ew_add=B * d, mm_mac=4 * B * d * d)

        G_y = G_xy[:, d:]
        G_x = G_xy[:, :d].copy()

        # y = S_t q
        G_q = np.matmul(cache["S_list"][t + 1].transpose(0, 2, 1), G_y[:, :, None])[:, :, 0]
        G_S = G_S + (G_y[:, :, None] * q[:, None, :])  # rank1 d^2
        ops.add(mm_mac=B * d * d, rank1=B * d * d, ew_add=B * d * d)

        # S_t = lam * S_prev + beta * u * khat^T ; u = v - lam * r ; r = S_prev khat
        GSu = np.matmul(G_S, khat[:, :, None])[:, :, 0]        # mm d^2
        G_u = beta[:, None] * GSu                              # ew_mul d
        dlam_write = -np.sum(G_u * r, axis=1)                  # ew_mul d, ew_add d
        G_r = (-lam)[:, None] * G_u                            # ew_mul d
        ops.add(mm_mac=B * d * d, ew_mul=3 * B * d, ew_add=B * d)

        dlam_decay = np.sum(S_prev * G_S, axis=(1, 2))         # ew_mul d^2, ew_add d^2
        GSprev_decay = lam[:, None, None] * G_S                # rank1 d^2
        ops.add(ew_mul=B * d * d, ew_add=B * d * d, rank1=B * d * d)

        G_khat = np.matmul(S_prev.transpose(0, 2, 1), G_r[:, :, None])[:, :, 0]   # mm d^2
        G_khat += beta[:, None] * np.matmul(G_S.transpose(0, 2, 1), u[:, :, None])[:, :, 0]  # mm d^2, ew_mul d
        GSprev_r = G_r[:, :, None] * khat[:, None, :]          # rank1 d^2
        ops.add(mm_mac=2 * B * d * d, ew_mul=B * d, rank1=B * d * d)

        G_S = GSprev_decay + GSprev_r                          # ew_add d^2
        ops.add(ew_add=B * d * d)

        # khat = k / m  ->  G_k = (G_khat - khat * <khat, G_khat>) / m
        dot = np.sum(khat * G_khat, axis=1)                    # ew_mul d, ew_add d
        G_k = (G_khat - khat * dot[:, None]) / m[:, None]      # ew_mul d, ew_add d, div d
        ops.add(ew_mul=2 * B * d, ew_add=2 * B * d, div=B * d)

        # q/k/v projections
        grads["Wq"] += G_q.T @ x                               # mm d^2
        G_x += G_q @ Wq                                        # mm d^2   (Wq^T G_q)
        grads["Wk"] += G_k.T @ x                               # mm d^2
        G_x += G_k @ Wk                                        # mm d^2
        G_v = G_u
        grads["Wv"] += G_v.T @ x                               # mm d^2
        G_x += G_v @ Wv                                        # mm d^2
        ops.add(mm_mac=6 * B * d * d)

        # gates
        dbeta = np.sum(u * GSu, axis=1)                        # ew_mul d, ew_add d
        gbeta_pre = dbeta * beta * (1.0 - beta)                # ew_mul 2, ew_add 1
        grads["wb"] += (gbeta_pre[:, None] * x).sum(axis=0)    # ew_mul d (outer accumulate)
        grads["bb"] += gbeta_pre.sum()                         # ew_add B (scalar bias, sum)
        G_x += wb * gbeta_pre[:, None]                         # ew_mul d
        ops.add(ew_mul=3 * B * d + 2 * B, ew_add=B * d + 2 * B)

        dlam = dlam_decay + dlam_write                         # ew_add 1
        glam_pre = dlam * lam * (1.0 - lam)                    # ew_mul 2, ew_add 1
        grads["wl"] += (glam_pre[:, None] * x).sum(axis=0)     # ew_mul d
        grads["bl"] += glam_pre.sum()                          # ew_add B (scalar bias, sum)
        G_x += wl * glam_pre[:, None]                          # ew_mul d
        ops.add(ew_mul=2 * B * d + 2 * B, ew_add=3 * B)

        # scatter G_x into E grad rows (d adds per token, honest count)
        np.add.at(grads["E"], tok, G_x)
        ops.add(ew_add=B * d, ctl=B)

        # carry adjoints to t-1
        G_h = G_hprev

    return grads
