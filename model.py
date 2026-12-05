#!/usr/bin/env python3
"""LNS-1 model families, composed from the measured winners of the prototype
fleet (see ARCHITECTURE_AND_SELECTION.md):

  Family SSM — diagonal state-space backbone (experiment_2, LEARNING DEMONSTRATED)
      s_t = a_t * s_{t-1} + (1 - a_t) * u_t,   a_t = sigmoid(gamma + Wg x_t),
      u_t = Win x_t,   y_t = tanh(C * s_t),   stacked L layers.
    Lever B (R04/E3-family + exp2 documented lever): gate_mode="diag"  -> Wg = diag(wg), O(d).
    Lever C (R05-E2 winner adaptation):        head_mode="lowrank" -> logits = Wu(Wd h) + b2.

  Family GRU — conventional recurrent baseline (WU4 strongest measured system).
    Cho GRU, dense head, byte embedding.

Shared properties (both families, test-enforced):
  * byte-level V=256 (no tokenizer, tiny head/embedding);
  * fixed-size bounded recurrent state (size independent of T; magnitude bounded);
  * strictly causal prediction; training from random init; pure NumPy float32.

Training: exact truncated BPTT over the window. SSM uses the O(d) diagonal
adjoint recurrence; GRU uses full adjoint backprop. Both verified by finite
differences in tests/test_core.py.

Implementation style (R04-E1/E2 levers, credited): batched (B*T)-row GEMMs for
all non-recurrent work (chunk-offload), fused elementwise updates; only the
recurrence itself is a Python loop over T.
"""
import numpy as np

V = 256
SIGMOID_CLIP = 15.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -SIGMOID_CLIP, SIGMOID_CLIP)))


def softmax_xent(logits, targets):
    """logits (N,V) float32, targets (N,) int -> mean nats, dlogits (N,V)."""
    lg = logits.astype(np.float64)
    m = lg.max(axis=1, keepdims=True)
    lse = m + np.log(np.exp(lg - m).sum(axis=1, keepdims=True))
    logp = lg - lse
    n = logits.shape[0]
    nll = -logp[np.arange(n), targets].mean()
    dlogits = (np.exp(logp) / n).astype(logits.dtype)
    dlogits[np.arange(n), targets] -= 1.0 / n
    return float(nll), dlogits


# ----------------------------------------------------------------------------
class SSM:
    """Diagonal state-space LM. gate_mode: dense | diag.  head_mode: dense | lowrank."""

    def __init__(self, d=128, d_mix=128, n_layers=2, seed=0, gamma_init=1.5,
                 gate_mode="dense", head_mode="dense", head_rank=32):
        self.d, self.d_mix, self.L = int(d), int(d_mix), int(n_layers)
        self.gate_mode, self.head_mode, self.head_rank = gate_mode, head_mode, int(head_rank)
        rng = np.random.default_rng(seed)
        p = {}
        p["E"] = (rng.standard_normal((V, d)) * 0.05).astype(np.float32)
        for l in range(1, self.L + 1):
            p[f"Win{l}"] = (rng.standard_normal((d, d)) / np.sqrt(d)).astype(np.float32)
            if gate_mode == "dense":
                p[f"Wg{l}"] = (rng.standard_normal((d, d)) / np.sqrt(d)).astype(np.float32)
            elif gate_mode == "diag":
                p[f"wg{l}"] = (rng.standard_normal(d) / np.sqrt(d)).astype(np.float32)
            else:
                raise ValueError(gate_mode)
            p[f"gamma{l}"] = np.full(d, float(gamma_init), np.float32)
            p[f"C{l}"] = np.ones(d, np.float32)
        fin = d * (1 + self.L)
        lim1 = np.sqrt(6.0 / (fin + self.d_mix))
        p["W1"] = rng.uniform(-lim1, lim1, (self.d_mix, fin)).astype(np.float32)
        p["b1"] = np.zeros(self.d_mix, np.float32)
        if head_mode == "dense":
            lim2 = np.sqrt(6.0 / (self.d_mix + V))
            p["W2"] = rng.uniform(-lim2, lim2, (V, self.d_mix)).astype(np.float32)
        elif head_mode == "lowrank":
            limd = np.sqrt(6.0 / (self.d_mix + self.head_rank))
            limu = np.sqrt(6.0 / (V + self.head_rank))
            p["Wd"] = rng.uniform(-limd, limd, (self.head_rank, self.d_mix)).astype(np.float32)
            p["Wu"] = rng.uniform(-limu, limu, (V, self.head_rank)).astype(np.float32)
        else:
            raise ValueError(head_mode)
        p["b2"] = np.zeros(V, np.float32)
        self.p = p
        self.names = list(p.keys())

    # ----- bookkeeping -----
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def weight_bytes(self):
        return int(sum(v.nbytes for v in self.p.values()))

    def init_state(self, batch=1):
        return [np.zeros((batch, self.d), np.float32) for _ in range(self.L)]

    def state_nbytes(self):
        return int(self.d * 4 * self.L)

    def save(self, path):
        np.savez(path, meta=np.array([0]), **self.p)

    @classmethod
    def load(cls, path, **kw):
        m = cls(**kw)
        with np.load(path) as z:
            for k in m.names:
                if k not in z:
                    raise KeyError(f"checkpoint missing param {k}")
                arr = z[k].astype(np.float32)
                if arr.shape != m.p[k].shape:
                    raise ValueError(f"shape mismatch {k}")
                m.p[k] = arr
        return m

    # ----- inference (batch=1 streaming step) -----
    def step(self, byte, state):
        p = self.p
        X = p["E"][byte]
        e = X
        ys, new_state = [], []
        for l in range(1, self.L + 1):
            U = X @ p[f"Win{l}"].T
            if self.gate_mode == "dense":
                A = sigmoid(X @ p[f"Wg{l}"].T + p[f"gamma{l}"])
            else:
                A = sigmoid(p[f"wg{l}"] * X + p[f"gamma{l}"])
            S = A * state[l - 1] + (1.0 - A) * U
            Y = np.tanh(p[f"C{l}"] * S)
            ys.append(Y.reshape(-1))
            new_state.append(S)
            X = Y
        hin = np.concatenate([e] + ys)
        h = np.tanh(p["W1"] @ hin + p["b1"])
        if self.head_mode == "dense":
            logits = p["W2"] @ h + p["b2"]
        else:
            logits = p["Wu"] @ (p["Wd"] @ h) + p["b2"]
        return logits, new_state

    # ----- training forward (chunk-offload: all GEMMs batched over B*T) -----
    def forward_window(self, xb, s0):
        B, T = xb.shape
        p = self.p
        ent = {"xb": xb, "B": B, "T": T}
        Xin_all = p["E"][xb]  # (B,T,d); dtype follows params (float64 under FD)
        cd = Xin_all.dtype  # cache dtype
        for l in range(1, self.L + 1):
            if l > 1:
                Xin_all = ent[f"Y{l-1}_all"]
            ent[f"Xin{l}_all"] = Xin_all
            U_all = Xin_all.reshape(B * T, self.d) @ p[f"Win{l}"].T  # chunk-offload GEMM
            if self.gate_mode == "dense":
                G_all = Xin_all.reshape(B * T, self.d) @ p[f"Wg{l}"].T
            else:
                G_all = Xin_all * p[f"wg{l}"]  # broadcast (B,T,d)
            G_all = G_all.reshape(B, T, self.d) + p[f"gamma{l}"]
            A_all = sigmoid(G_all)
            S_all = np.empty((B, T, self.d), cd)
            s = s0[l - 1].copy()
            for t in range(T):  # only the recurrence is sequential
                S = A_all[:, t] * s + (1.0 - A_all[:, t]) * U_all.reshape(B, T, self.d)[:, t]
                S_all[:, t] = S
                s = S
            Y_all = np.tanh(p[f"C{l}"] * S_all)
            ent[f"U{l}_all"], ent[f"G{l}_all"], ent[f"A{l}_all"] = U_all.reshape(B, T, self.d), G_all, A_all
            ent[f"S{l}_all"], ent[f"Y{l}_all"] = S_all, Y_all
        Hin_all = np.concatenate([ent["Xin1_all"]] + [ent[f"Y{l}_all"] for l in range(1, self.L + 1)], axis=2)
        ent["Hin_all"] = Hin_all
        Hm = np.tanh(Hin_all.reshape(B * T, -1) @ p["W1"].T + p["b1"])
        ent["Hm"] = Hm
        if self.head_mode == "dense":
            logits = Hm @ p["W2"].T + p["b2"]
        else:
            ent["Z"] = Hm @ p["Wd"].T
            logits = ent["Z"] @ p["Wu"].T + p["b2"]
        ent["logits"] = logits  # (B*T, V)
        return ent

    def loss_and_softmax(self, ent, tb):
        ent["nll"], ent["dlogits"] = softmax_xent(ent["logits"], tb.reshape(-1))
        return ent["nll"]

    # ----- training backward (batched except the O(d) adjoint loop) -----
    def backward_window(self, ent, tb):
        p = self.p
        B, T, d, L = ent["B"], ent["T"], self.d, self.L
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dlog = ent["dlogits"]  # (B*T, V)
        # head + mixer (batched)
        if self.head_mode == "dense":
            grads["W2"] += dlog.T @ ent["Hm"]
        else:
            grads["Wu"] += dlog.T @ ent["Z"]
            dZ = dlog @ p["Wu"]
            grads["Wd"] += dZ.T @ ent["Hm"]
            dHm = dZ @ p["Wd"]
        grads["b2"] += dlog.sum(axis=0)
        if self.head_mode == "dense":
            dHm = dlog @ p["W2"]
        dHm_pre = dHm * (1.0 - ent["Hm"] ** 2)
        grads["W1"] += dHm_pre.T @ ent["Hin_all"].reshape(B * T, -1)
        grads["b1"] += dHm_pre.sum(axis=0)
        dHin_all = (dHm_pre @ p["W1"]).reshape(B, T, -1)
        dE_mixer_all = dHin_all[:, :, :d]  # (B,T,d) mixer path grad on embedding rows
        # layers top-down; per-layer dXin feeds the next-lower layer's Y grad
        dY_all = None
        for l in range(L, 0, -1):
            dy = dHin_all[:, :, l * d:(l + 1) * d].copy()
            if dY_all is not None:
                dy += dY_all
            dY_all = dy
            Xin_all = ent[f"Xin{l}_all"]  # (B,T,d)
            U_all, G_all, A_all = ent[f"U{l}_all"], ent[f"G{l}_all"], ent[f"A{l}_all"]
            S_all, Y_all = ent[f"S{l}_all"], ent[f"Y{l}_all"]
            Sp_all = np.empty_like(S_all)
            Sp_all[:, 1:] = S_all[:, :-1]
            Sp_all[:, 0] = 0.0  # window state is zero-initialized
            dC_l = (dY_all * (1.0 - Y_all * Y_all) * S_all)
            grads[f"C{l}"] += dC_l.sum(axis=(0, 1))
            dd = ent["logits"].dtype  # follows param dtype (float64 under FD)
            s_adj = np.zeros((B, d), dd)
            dU_all = np.empty((B, T, d), dd)
            dG_all = np.empty((B, T, d), dd)
            Cfac = p[f"C{l}"] * (1.0 - Y_all * Y_all)  # (B,T,d)
            for t in range(T - 1, -1, -1):
                dS = dY_all[:, t] * Cfac[:, t] + s_adj
                da = dS * (Sp_all[:, t] - U_all[:, t])
                dG_all[:, t] = da * A_all[:, t] * (1.0 - A_all[:, t])
                dU_all[:, t] = dS * (1.0 - A_all[:, t])
                s_adj = dS * A_all[:, t]
            dUf = dU_all.reshape(B * T, d)
            dGf = dG_all.reshape(B * T, d)
            Xf = Xin_all.reshape(B * T, d)
            grads[f"Win{l}"] += dUf.T @ Xf
            if self.gate_mode == "dense":
                grads[f"Wg{l}"] += dGf.T @ Xf
                dX_all = dU_all @ p[f"Win{l}"] + dG_all @ p[f"Wg{l}"]
            else:
                grads[f"wg{l}"] += (dG_all * Xin_all).sum(axis=(0, 1))
                dX_all = dU_all @ p[f"Win{l}"] + dG_all * p[f"wg{l}"]
            grads[f"gamma{l}"] += dG_all.sum(axis=(0, 1))
            dY_all = dX_all  # becomes extra grad for layer l-1's output
            if l == 1:
                np.add.at(grads["E"], ent["xb"].reshape(-1), dX_all.reshape(-1, d) + dE_mixer_all.reshape(-1, d))
        return grads

    def op_counts(self):
        """ANALYTIC batch-1 inference MACs (+elementwise adds), formula shown."""
        d, L, dm, r = self.d, self.L, self.d_mix, self.head_rank
        gate = (d if self.gate_mode == "diag" else d * d)
        layer = d * d + gate
        head = (dm * V if self.head_mode == "dense" else dm * r + r * V)
        mixer = (d * (1 + L)) * dm
        macs = L * layer + mixer + head
        elem = L * (9 * d + V * 0) + 3 * dm + 2 * V  # gates/updates/tanh + softmax-ish
        return {"macs_per_token_inference": int(macs), "elementwise_adds_inference": int(elem),
                "formula": f"{L}*(d^2 { '+' + str(gate) if gate else ''}) + mixer({(d*(1+L))}*{dm}) + head({head})"}

    def traffic_bytes_per_token(self):
        """ANALYTIC weight bytes read per token at batch-1 inference (fp32)."""
        touched = 4 * self.d  # embedding row read
        for l in range(1, self.L + 1):
            touched += 4 * self.d * self.d + (4 * self.d if self.gate_mode == "diag" else 4 * self.d * self.d)
            touched += 8 * self.d  # gamma + C
        touched += 4 * self.d_mix * self.d * (1 + self.L) + 4 * self.d_mix
        if self.head_mode == "dense":
            touched += 4 * V * self.d_mix
        else:
            touched += 4 * (self.d_mix * self.head_rank + V * self.head_rank)
        touched += 4 * V
        return int(touched + self.state_nbytes() * 2)


# ----------------------------------------------------------------------------
class GRU:
    """Cho GRU byte-LM: conventional recurrent baseline (WU4 strongest system)."""

    def __init__(self, d=64, seed=0):
        self.d = int(d)
        rng = np.random.default_rng(seed)
        p = {}
        p["E"] = (rng.standard_normal((V, d)) * 0.05).astype(np.float32)
        lim = np.sqrt(6.0 / (2 * d))
        for g in ("ir", "iz", "in"):
            p[f"W{g}"] = rng.uniform(-lim, lim, (d, d)).astype(np.float32)
            p[f"b{g}"] = np.zeros(d, np.float32)
        for g in ("hr", "hz", "hn"):
            p[f"W{g}"] = rng.uniform(-lim, lim, (d, d)).astype(np.float32)
            p[f"b{g}"] = np.zeros(d, np.float32)
        lim2 = np.sqrt(6.0 / (d + V))
        p["W2"] = rng.uniform(-lim2, lim2, (V, d)).astype(np.float32)
        p["b2"] = np.zeros(V, np.float32)
        self.p = p
        self.names = list(p.keys())

    n_params = SSM.n_params
    weight_bytes = SSM.weight_bytes
    save = SSM.save

    @classmethod
    def load(cls, path, **kw):
        m = cls(**kw)
        with np.load(path) as z:
            for k in m.names:
                if k not in z:
                    raise KeyError(f"checkpoint missing param {k}")
                arr = z[k].astype(np.float32)
                if arr.shape != m.p[k].shape:
                    raise ValueError(f"shape mismatch {k}")
                m.p[k] = arr
        return m

    def init_state(self, batch=1):
        return [np.zeros((batch, self.d), np.float32)]

    def state_nbytes(self):
        return int(self.d * 4)

    def step(self, byte, state):
        p = self.p
        x = p["E"][byte]
        h = state[0].reshape(-1)  # batch-1: (d,)
        r = sigmoid(x @ p["Wir"].T + p["bir"] + h @ p["Whr"].T + p["bhr"])
        z = sigmoid(x @ p["Wiz"].T + p["biz"] + h @ p["Whz"].T + p["bhz"])
        n = np.tanh(x @ p["Win"].T + p["bin"] + r * (h @ p["Whn"].T + p["bhn"]))
        h_new = (1.0 - z) * n + z * h
        logits = p["W2"] @ h_new + p["b2"]
        return logits, [h_new.reshape(1, -1)]

    # training forward
    def forward_window(self, xb, s0):
        B, T = xb.shape
        p = self.p
        d = self.d
        ent = {"xb": xb, "B": B, "T": T}
        X_all = p["E"][xb]  # (B,T,d)
        ent["X_all"] = X_all
        # chunk-offload: all input-side GEMMs in one shot (R04-E2 lever)
        GI = np.empty((B, T, 3 * d), X_all.dtype)
        GI[:, :, :d] = (X_all.reshape(B * T, d) @ p["Wir"].T + p["bir"]).reshape(B, T, d)
        GI[:, :, d:2 * d] = (X_all.reshape(B * T, d) @ p["Wiz"].T + p["biz"]).reshape(B, T, d)
        GI[:, :, 2 * d:] = (X_all.reshape(B * T, d) @ p["Win"].T + p["bin"]).reshape(B, T, d)
        ent["GI"] = GI
        H_all = np.empty((B, T, d), X_all.dtype)
        R_all = np.empty((B, T, d), X_all.dtype)
        Z_all = np.empty((B, T, d), X_all.dtype)
        N_all = np.empty((B, T, d), X_all.dtype)
        Hn_in_all = np.empty((B, T, d), X_all.dtype)  # (Whn h + bhn) cache
        h = s0[0].copy()
        for t in range(T):
            git, giz, gin = GI[:, t, :d], GI[:, t, d:2 * d], GI[:, t, 2 * d:]
            Wh_h = h @ np.stack([p["Whr"], p["Whz"]]).reshape(2 * d, d).T + np.concatenate([p["bhr"], p["bhz"]])
            r = sigmoid(git + Wh_h[:, :d])
            z = sigmoid(giz + Wh_h[:, d:])
            hn_in = h @ p["Whn"].T + p["bhn"]
            n = np.tanh(gin + r * hn_in)
            h = (1.0 - z) * n + z * h
            R_all[:, t], Z_all[:, t], N_all[:, t] = r, z, n
            Hn_in_all[:, t] = hn_in
            H_all[:, t] = h
        ent["R_all"], ent["Z_all"], ent["N_all"], ent["Hn_in_all"], ent["H_all"] = R_all, Z_all, N_all, Hn_in_all, H_all
        ent["Hm"] = H_all.reshape(B * T, d)
        ent["logits"] = ent["Hm"] @ p["W2"].T + p["b2"]
        return ent

    def loss_and_softmax(self, ent, tb):
        ent["nll"], ent["dlogits"] = softmax_xent(ent["logits"], tb.reshape(-1))
        return ent["nll"]

    def backward_window(self, ent, tb):
        p = self.p
        B, T, d = ent["B"], ent["T"], self.d
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dlog = ent["dlogits"]
        grads["W2"] += dlog.T @ ent["Hm"]
        grads["b2"] += dlog.sum(axis=0)
        dH = (dlog @ p["W2"]).reshape(B, T, d)
        dh_next = np.zeros((B, d), ent["H_all"].dtype)
        dGI = np.empty((B, T, 3 * d), ent["H_all"].dtype)
        for t in range(T - 1, -1, -1):
            dh = dH[:, t] + dh_next
            h_prev = ent["H_all"][:, t - 1] if t > 0 else np.zeros((B, d), ent["H_all"].dtype)
            h = ent["H_all"][:, t]
            r, z, n = ent["R_all"][:, t], ent["Z_all"][:, t], ent["N_all"][:, t]
            hn_in = ent["Hn_in_all"][:, t]
            # h = (1-z)*n + z*h_prev
            dn = dh * (1.0 - z)
            dz = dh * (h_prev - n)
            # n = tanh(gin + r*hn_in)
            dpre_n = dn * (1.0 - n * n)
            dGI[:, t, 2 * d:] = dpre_n
            dr_from_n = dpre_n * hn_in
            dhn_in = dpre_n * r
            dr = dr_from_n  # r only enters through the n-gate in this GRU form
            dz_pre = dz * z * (1.0 - z)
            dr_pre = dr * r * (1.0 - r)
            dGI[:, t, :d] = dr_pre
            dGI[:, t, d:2 * d] = dz_pre
            # hidden-side grads
            grads["Whr"] += dr_pre.T @ h_prev
            grads["bhr"] += dr_pre.sum(axis=0)
            grads["Whz"] += dz_pre.T @ h_prev
            grads["bhz"] += dz_pre.sum(axis=0)
            grads["Whn"] += (dhn_in).T @ h_prev
            grads["bhn"] += (dhn_in).sum(axis=0)
            # adjoint into h_prev
            dh_next = (dz_pre @ p["Whz"]) + (dr_pre @ p["Whr"]) + (dhn_in @ p["Whn"]) + dh * z
        GIf = ent["GI"]
        grads["Wir"] += dGI[:, :, :d].reshape(B * T, d).T @ ent["X_all"].reshape(B * T, d)
        grads["Wiz"] += dGI[:, :, d:2 * d].reshape(B * T, d).T @ ent["X_all"].reshape(B * T, d)
        grads["Win"] += dGI[:, :, 2 * d:].reshape(B * T, d).T @ ent["X_all"].reshape(B * T, d)
        grads["bir"] += dGI[:, :, :d].sum(axis=(0, 1))
        grads["biz"] += dGI[:, :, d:2 * d].sum(axis=(0, 1))
        grads["bin"] += dGI[:, :, 2 * d:].sum(axis=(0, 1))
        np.add.at(grads["E"], ent["xb"].reshape(-1),
                  (dGI[:, :, :d] @ p["Wir"] + dGI[:, :, d:2 * d] @ p["Wiz"] + dGI[:, :, 2 * d:] @ p["Win"]).reshape(-1, d))
        return grads

    def op_counts(self):
        d = self.d
        macs = 3 * d * d + 3 * d * d + d * V  # input gates + hidden gates + head
        elem = 12 * d + 2 * V
        return {"macs_per_token_inference": int(macs), "elementwise_adds_inference": int(elem),
                "formula": f"6*d^2 + d*V = {3*d*d}+{d*V}+{d*d*(0)}+{3*d*d}"}

    def traffic_bytes_per_token(self):
        touched = 4 * self.d  # embedding row
        for g in ("ir", "iz", "in", "hr", "hz", "hn"):
            touched += 4 * self.d * self.d + 4 * self.d
        touched += 4 * V * self.d + 4 * V + self.state_nbytes() * 2
        return int(touched)


# ----------------------------------------------------------------------------
class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, clip=1.0):
        gn = np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads.values()))
        if clip and gn > clip:
            sc = np.float32(clip / gn)
            grads = {k: g * sc for k, g in grads.items()}
        self.t += 1
        b1t = 1.0 - self.b1 ** self.t
        b2t = 1.0 - self.b2 ** self.t
        lr = self.lr
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            mhat = self.m[k] / np.float32(b1t)
            vhat = self.v[k] / np.float32(b2t)
            params[k] -= (lr * mhat / (np.sqrt(vhat) + np.float32(self.eps))).astype(np.float32)
        return float(gn)


# ----------------------------------------------------------------------------
def stream_nll(model, data):
    """Evaluate as a STREAM over contiguous bytes, carrying state; reset state at
    document boundaries (b'\n\n' immediately before the fed byte). Returns
    (mean nats/byte, list of per-byte NLLs)."""
    s = model.init_state(1)
    nlls = []
    logits = None
    for j in range(len(data)):
        if j >= 2 and data[j - 2:j] == b"\n\n":
            s = model.init_state(1)
        logits, s = model.step(int(data[j]), s)
        if j + 1 < len(data):
            m = float(logits.max())
            lse = m + np.log(np.exp(logits - m).sum())
            nlls.append(float(lse - logits[data[j + 1]]))
    return float(np.mean(nlls)), nlls


def make_model(cfg):
    if cfg["family"] == "ssm":
        return SSM(d=cfg["d"], d_mix=cfg.get("d_mix", cfg["d"]), n_layers=cfg.get("n_layers", 2),
                   seed=cfg["seed"], gamma_init=cfg.get("gamma_init", 1.5),
                   gate_mode=cfg.get("gate_mode", "dense"), head_mode=cfg.get("head_mode", "dense"),
                   head_rank=cfg.get("head_rank", 32))
    if cfg["family"] == "gru":
        return GRU(d=cfg["d"], seed=cfg["seed"])
    raise ValueError(cfg["family"])


def load_model(path, cfg):
    if cfg["family"] == "ssm":
        return SSM.load(path, d=cfg["d"], d_mix=cfg.get("d_mix", cfg["d"]), n_layers=cfg.get("n_layers", 2),
                        seed=cfg["seed"], gamma_init=cfg.get("gamma_init", 1.5),
                        gate_mode=cfg.get("gate_mode", "dense"), head_mode=cfg.get("head_mode", "dense"),
                        head_rank=cfg.get("head_rank", 32))
    return GRU.load(path, d=cfg["d"], seed=cfg["seed"])
