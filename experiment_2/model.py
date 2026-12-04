#!/usr/bin/env python3
"""Experiment 2 - Diagonal state-space byte LM (S4D/LRU-style).

Mechanism (per layer l, hidden state s in R^d, batched over B):
    u_t  = W_in^l x_t                          # d x d input matvec
    a_t  = sigmoid(gamma_l + W_g^l x_t)        # INPUT-DEPENDENT per-channel decay, a_t in (0,1)
    s_t  = a_t * s_{t-1} + (1 - a_t) * u_t     # gated one-step input (convex combination => bounded state)
    y_t  = tanh(C^l * s_t)                     # learned per-channel output scale + squashing act

Stacked L=2 layers: x^(1)_t = E[byte_t] (learned 256->d embedding);
x^(l)_t = y^(l-1)_t for l >= 2 ("stacked", i.e. layer l consumes previous layer output).
Mixer: h_t = tanh(W1 [x_t ; y1_t ; y2_t] + b1); logits = W2 h_t + b2 (-> 256). Softmax CE.

Bounded state guarantee: because a_t in (0,1), s_t is a per-channel convex combination
of s_{t-1} and u_t, hence |s_t| <= max_k |u_k| forever - state cannot blow up and its
size is O(d), independent of sequence length. No attention, no KV cache, no ring buffer.

Exact truncated BPTT over the 64-step window using the diagonal adjoint recursion
    S_t = dY_t * C * (1 - y_t^2) + a_{t+1} * S_{t+1}          (O(d) per channel per step)
All pure NumPy, float32, CPU only.
"""
import numpy as np

V = 256  # byte vocabulary
SIGMOID_CLIP = 15.0  # sigmoid arg clip: a in [3.06e-7, 1-3.06e-7], strictly inside (0,1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -SIGMOID_CLIP, SIGMOID_CLIP)))


class Model:
    def __init__(self, d=128, d_mix=128, n_layers=2, seed=0, gamma_init=1.5):
        self.d, self.d_mix, self.n_layers = int(d), int(d_mix), int(n_layers)
        rng = np.random.default_rng(seed)
        p = {}
        p["E"] = (rng.standard_normal((V, d)) * 0.05).astype(np.float32)
        for l in range(1, self.n_layers + 1):
            p[f"Win{l}"] = (rng.standard_normal((d, d)) / np.sqrt(d)).astype(np.float32)
            p[f"Wg{l}"] = (rng.standard_normal((d, d)) / np.sqrt(d)).astype(np.float32)
            p[f"gamma{l}"] = np.full(d, float(gamma_init), np.float32)  # baseline decay sigmoid(1.5)~0.82
            p[f"C{l}"] = np.ones(d, np.float32)
        fin = d * (1 + self.n_layers)  # mixer input: [E-row, y1..yL]
        lim1 = np.sqrt(6.0 / (fin + self.d_mix))
        p["W1"] = rng.uniform(-lim1, lim1, (self.d_mix, fin)).astype(np.float32)
        p["b1"] = np.zeros(self.d_mix, np.float32)
        lim2 = np.sqrt(6.0 / (self.d_mix + V))
        p["W2"] = rng.uniform(-lim2, lim2, (V, self.d_mix)).astype(np.float32)
        p["b2"] = np.zeros(V, np.float32)
        self.p = p
        self.names = list(p.keys())

    # ---------- bookkeeping ----------
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def weight_bytes(self):
        return int(sum(v.nbytes for v in self.p.values()))

    def init_state(self, batch=1):
        return [np.zeros((batch, self.d), np.float32) for _ in range(self.n_layers)]

    def state_nbytes(self):  # per-stream recurrent state, sequence-length independent
        return int(self.d * 4 * self.n_layers)

    def save(self, path):
        np.savez(path, **self.p)

    @classmethod
    def load(cls, path, d=128, d_mix=128, n_layers=2, seed=0, gamma_init=1.5):
        m = cls(d=d, d_mix=d_mix, n_layers=n_layers, seed=seed, gamma_init=gamma_init)
        with np.load(path) as z:
            for k in m.names:
                if k not in z:
                    raise KeyError(f"checkpoint missing param {k}")
                arr = z[k].astype(np.float32)
                if arr.shape != m.p[k].shape:
                    raise ValueError(f"shape mismatch {k}: {arr.shape} vs {m.p[k].shape}")
                m.p[k] = arr
        return m

    # ---------- inference (batch=1 streaming step) ----------
    def step(self, byte, state):
        """One token step. byte: int 0..255, state: list of (1,d) arrays.
        Returns (logits (V,) float32, new_state)."""
        p = self.p
        e = p["E"][byte]
        X = e
        ys, new_state = [], []
        for l in range(1, self.n_layers + 1):
            U = X @ p[f"Win{l}"].T
            A = sigmoid(X @ p[f"Wg{l}"].T + p[f"gamma{l}"])
            S = A * state[l - 1] + (1.0 - A) * U
            Y = np.tanh(p[f"C{l}"] * S)
            ys.append(Y.reshape(-1))
            new_state.append(S)
            X = Y
        hin = np.concatenate([e] + ys)  # (fin,)
        h = np.tanh(p["W1"] @ hin + p["b1"])
        logits = p["W2"] @ h + p["b2"]
        return logits, new_state

    def decay_stats(self, data, max_bytes=4096):
        """MEASURED decay statistics on a real byte stream: mean/min/max a_t."""
        s = self.init_state(1)
        amin, amax, asum, an = 1.0, 0.0, 0.0, 0
        for j in range(min(len(data), max_bytes)):
            p = self.p
            X = p["E"][data[j]]
            for l in range(1, self.n_layers + 1):
                A = sigmoid(X @ p[f"Wg{l}"].T + p[f"gamma{l}"])
                amin = min(amin, float(A.min())); amax = max(amax, float(A.max()))
                asum += float(A.sum()); an += A.size
                S = A * s[l - 1] + (1.0 - A) * (X @ p[f"Win{l}"].T)
                X = np.tanh(p[f"C{l}"] * S)
                s[l - 1] = S
        return {"a_min": amin, "a_max": amax, "a_mean": asum / an}

    # ---------- training: forward window with cache ----------
    def forward_window(self, xb, s0):
        """xb: (B,T) uint8/int inputs. s0: list of (B,d) initial states.
        Returns per-timestep cache list."""
        p = self.p
        cache = []
        s = [s0[l].copy() for l in range(self.n_layers)]
        for t in range(xb.shape[1]):
            ent = {"byte": xb[:, t]}
            Xin = p["E"][xb[:, t]]
            for l in range(1, self.n_layers + 1):
                if l > 1:
                    Xin = ent[f"Y{l-1}"]
                ent[f"Xin{l}"] = Xin
                U = Xin @ p[f"Win{l}"].T
                A = sigmoid(Xin @ p[f"Wg{l}"].T + p[f"gamma{l}"])
                Sp = s[l - 1]
                S = A * Sp + (1.0 - A) * U
                Y = np.tanh(p[f"C{l}"] * S)
                s[l - 1] = S
                ent[f"U{l}"], ent[f"A{l}"], ent[f"Sp{l}"], ent[f"Y{l}"], ent[f"S{l}"] = U, A, Sp, Y, S
            Hin = np.concatenate([ent["Xin1"]] + [ent[f"Y{l}"] for l in range(1, self.n_layers + 1)], axis=1)
            ent["Hin"] = Hin
            Hm = np.tanh(Hin @ p["W1"].T + p["b1"])
            ent["Hm"] = Hm
            ent["logits"] = Hm @ p["W2"].T + p["b2"]
            cache.append(ent)
        return cache

    def loss_and_softmax(self, cache, tb):
        """Mean CE nats/token over the (B,T) window. Stores P (softmax prob) in cache."""
        B = cache[0]["Xin1"].shape[0]
        T = len(cache)
        idx = np.arange(B)
        total = 0.0
        for t, ent in enumerate(cache):
            logits = ent["logits"].astype(np.float64)
            m = logits.max(axis=1, keepdims=True)
            lse = m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True))
            logp = logits - lse
            total += -logp[idx, tb[:, t]].sum()
            ent["P"] = np.exp(logp).astype(np.float32)
        return total / (B * T)

    # ---------- training: exact truncated BPTT (diagonal adjoint) ----------
    def backward_window(self, cache, tb):
        p = self.p
        B, T = cache[0]["Xin1"].shape[0], len(cache)
        d, L = self.d, self.n_layers
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        s_adj = [np.zeros((B, d), np.float32) for _ in range(L)]  # adjoint carried from later steps
        scale = 1.0 / (B * T)
        idx = np.arange(B)
        for t in range(T - 1, -1, -1):
            ent = cache[t]
            # readout
            dlog = ent["P"].copy()
            dlog[idx, tb[:, t]] -= 1.0
            dlog *= scale
            grads["W2"] += dlog.T @ ent["Hm"]
            grads["b2"] += dlog.sum(axis=0)
            dHm = dlog @ p["W2"]
            dHm *= (1.0 - ent["Hm"] ** 2)
            grads["W1"] += dHm.T @ ent["Hin"]
            grads["b1"] += dHm.sum(axis=0)
            dHin = dHm @ p["W1"]
            dE_mixer = dHin[:, :d]               # mixer path grad wrt embedding row x_t
            dXin_next = None
            # layers, top-down
            for l in range(L, 0, -1):
                dY = dHin[:, l * d:(l + 1) * d].copy()  # from mixer slice
                if dXin_next is not None:
                    dY += dXin_next                # xin of layer l+1 == y of layer l
                Sp, U, A, Y, S = ent[f"Sp{l}"], ent[f"U{l}"], ent[f"A{l}"], ent[f"Y{l}"], ent[f"S{l}"]
                Xin = ent[f"Xin{l}"]
                # y = tanh(C * s): dC = sum_B dY*(1-y^2)*s ; dS through C path
                grads[f"C{l}"] += (dY * (1.0 - Y * Y) * S).sum(axis=0)
                dS = dY * (p[f"C{l}"] * (1.0 - Y * Y)) + s_adj[l - 1]
                da = dS * (Sp - U)                       # ds_t/da_t = s_{t-1} - u_t
                dG = da * A * (1.0 - A)
                grads[f"Wg{l}"] += dG.T @ Xin
                grads[f"gamma{l}"] += dG.sum(axis=0)
                dU = dS * (1.0 - A)
                grads[f"Win{l}"] += dU.T @ Xin
                dXin_next = dU @ p[f"Win{l}"] + dG @ p[f"Wg{l}"]
                s_adj[l - 1] = dS * A                    # carry: s_{t-1} adjoint gets a_t * dS
            np.add.at(grads["E"], ent["byte"], dE_mixer + dXin_next)
        return grads


# ---------- streaming evaluation (shared by evaluate.py / verify / tests) ----------
def stream_nll(model, data):
    """Evaluate as a STREAM over contiguous bytes, carrying state; reset state at
    document boundaries (byte pair b'\\n\\n' immediately before the fed byte).
    Returns list of per-byte NLLs (nats), one per predicted byte (len(data)-1 max)."""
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
    return nlls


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
