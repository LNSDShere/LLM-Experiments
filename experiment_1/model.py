#!/usr/bin/env python3
"""Experiment 1: Delta-rule fast-weight linear state (byte LM, no attention, no KV cache).

Architecture (spec-exact):
    x_t = E[byte_t]                       embedding 256 -> d
    k_t = tanh(Wk x_t)  in R^r
    v_t = tanh(Wv x_t)  in R^d
    q_t = tanh(Wq x_t)  in R^r
    M_t = M_{t-1} - beta * (M_{t-1} k_t - v_t) k_t^T        (DELTA RULE)
    y_t = M_t q_t          (retrieval, uses POST-update M_t)
    h_t = tanh(W1 [x_t ; y_t])             (2d -> d)
    logits_t = W2 h_t + b2                 (d -> 256)

beta = sigmoid(b_raw) in (0,1); b_raw init 0 => beta = 0.5 (learned scalar).

Persistent per-stream state = M in R^{d x r}  (d*r floats, sequence-length independent).
h_t is a per-token transient: it is NOT carried across tokens (documented deviation from
the brief's "d*r*4 + h*4" state formula -- here h is not recurrent, so state = d*r*4 bytes).

All arithmetic is dtype-generic (float32 for training/inference, float64 for the
finite-difference gradient check in tests/test_core.py).
"""
import json
import os
import numpy as np

PARAM_NAMES = ["E", "Wk", "Wv", "Wq", "W1", "W2", "b1", "b2", "b_raw"]
V = 256


class DeltaLM:
    def __init__(self, d=128, r=32, seed=17, dtype=np.float32):
        self.d, self.r, self.dtype = int(d), int(r), dtype
        rng = np.random.default_rng(seed)
        dt = dtype

        def n(shape, std):
            return (rng.standard_normal(shape) * std).astype(dt)

        self.params = {
            "E":  n((V, d), 0.25),                    # byte embedding
            "Wk": n((r, d), 1.0 / np.sqrt(d)),        # key proj   d -> r
            "Wv": n((d, d), 1.0 / np.sqrt(d)),        # value proj d -> d
            "Wq": n((r, d), 1.0 / np.sqrt(d)),        # query proj d -> r
            "W1": n((d, 2 * d), 1.0 / np.sqrt(2 * d)),# hidden     2d -> d
            "W2": n((V, d), 1.0 / np.sqrt(d)),        # readout    d -> 256
            "b1": np.zeros(d, dt),
            "b2": np.zeros(V, dt),
            "b_raw": np.zeros(1, dt),                 # beta = sigmoid(b_raw[0]) = 0.5 at init
        }

    # ------------------------------------------------------------------ scalars
    def beta(self):
        b = float(self.params["b_raw"][0])
        return 1.0 / (1.0 + np.exp(-b))

    def num_params(self):
        return int(sum(self.params[k].size for k in PARAM_NAMES))

    def weight_bytes(self):
        return int(sum(self.params[k].nbytes for k in PARAM_NAMES))

    def state_bytes(self):
        """Persistent per-stream state: M (d*r) floats. Sequence-length independent."""
        itemsize = np.dtype(self.dtype).itemsize
        return self.d * self.r * itemsize

    def init_state(self, batch=1):
        return np.zeros((batch, self.d, self.r), dtype=self.dtype)

    # -------------------------------------------------- single-stream inference
    def step(self, xb, M):
        """One token for one stream. xb: int byte; M: (d, r) state.
        Returns (logits (256,), new M (d, r)). No state growth, ever."""
        p = self.params
        x = p["E"][xb]                                  # (d,)
        k = np.tanh(x @ p["Wk"].T)                      # (r,)
        v = np.tanh(x @ p["Wv"].T)                      # (d,)
        q = np.tanh(x @ p["Wq"].T)                      # (r,)
        b = float(self.beta())
        err = M @ k - v                                 # (d,)
        M = M - b * np.outer(err, k)                    # DELTA RULE, (d, r)
        y = M @ q                                       # (d,)
        a = np.concatenate([x, y])                      # (2d,)
        h = np.tanh(p["W1"] @ a + p["b1"])              # (d,)
        logits = p["W2"] @ h + p["b2"]                  # (256,)
        return logits, M

    def stream_nll(self, data, reset_sep=False):
        """Stream over `data` (bytes): NLL of data[t+1] given data[:t+1], for all t.
        State carried across the whole stream; optional reset at b"\n\n"."""
        M = self.init_state(1)[0]
        sep = b"\n\n"
        nlls = []
        for t in range(len(data) - 1):
            if reset_sep and t >= 2 and data[t - 1:t + 1] == sep:
                M = np.zeros_like(M)
            logits, M = self.step(int(data[t]), M)
            m = logits.max()
            lse = m + np.log(np.exp(logits - m).sum())
            nlls.append(float(lse - logits[data[t + 1]]))
        return nlls

    def generate(self, prompt, n_new, deterministic=True, seed=0):
        """Greedy (argmax) generation, batch 1. Returns bytes."""
        M = self.init_state(1)[0]
        out = bytearray(prompt)
        for _ in range(n_new):
            logits, M = self.step(int(out[-1]), M)
            out.append(int(np.argmax(logits)))
        return bytes(out)

    # ------------------------------------------------- training: fwd + BPTT bwd
    def forward_backward(self, inputs, targets, M_init):
        """Truncated BPTT over one window.
        inputs, targets: (B, T) int arrays of byte ids (targets = next byte).
        M_init: (B, d, r) carried state, treated as a constant leaf (no gradient
        flows before the window -- gradient truncation at 64 steps).
        Returns (loss (float, mean nats/byte over B*T), grads dict, M_final (B,d,r)).
        """
        p = self.params
        B, T = inputs.shape
        d, r = self.d, self.r
        b = float(self.beta())
        dt = self.dtype

        M = M_init
        X_all = p["E"][inputs]                          # (B, T, d) single gather
        cache = []
        loss_sum = 0.0
        for t in range(T):
            X = X_all[:, t]                             # (B, d)
            K = np.tanh(X @ p["Wk"].T)                  # (B, r)
            Vv = np.tanh(X @ p["Wv"].T)                 # (B, d)
            Q = np.tanh(X @ p["Wq"].T)                  # (B, r)
            Mk = np.matmul(M, K[..., None])[..., 0]     # (B, d)
            Err = Mk - Vv                               # (B, d)
            M = M - b * Err[:, :, None] * K[:, None, :]  # delta rule, (B, d, r)
            Y = np.matmul(M, Q[..., None])[..., 0]      # (B, d) retrieval
            A = np.concatenate([X, Y], axis=1)          # (B, 2d)
            H = np.tanh(A @ p["W1"].T + p["b1"])        # (B, d)
            logits = H @ p["W2"].T + p["b2"]            # (B, 256)
            Z = logits - logits.max(axis=1, keepdims=True)
            lse = np.log(np.exp(Z).sum(axis=1))
            tgt = targets[:, t]
            loss_sum += float((lse - Z[np.arange(B), tgt]).mean())
            cache.append((X, K, Vv, Q, Err, M, A, H, logits))

        loss = loss_sum / T

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        d_beta = 0.0
        dM = np.zeros((B, d, r), dtype=dt)              # dL/dM flowing from above
        idx = np.arange(B)
        for t in reversed(range(T)):
            X, K, Vv, Q, Err, M_t, A, H, logits = cache[t]
            tgt = targets[:, t]
            Z = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(axis=1, keepdims=True)
            dz2 = P
            dz2[idx, tgt] -= 1.0
            dz2 /= (B * T)                              # loss is mean over B*T
            grads["W2"] += dz2.T @ H
            grads["b2"] += dz2.sum(axis=0)
            dH = dz2 @ p["W2"]                          # (B, d)
            dz1 = dH * (1.0 - H * H)
            grads["W1"] += dz1.T @ A
            grads["b1"] += dz1.sum(axis=0)
            dA = dz1 @ p["W1"]                          # (B, 2d)
            dX = dA[:, :d].copy()
            dY = dA[:, d:]                              # (B, d)
            # retrieval: y = M_t q
            dM += dY[:, :, None] * Q[:, None, :]        # outer(dY, Q)
            dQ = np.matmul(M_t.transpose(0, 2, 1), dY[..., None])[..., 0]  # M_t^T dY
            # delta rule: M_t = M_prev - beta * outer(err, k);  err = M_prev k - v
            de = -b * np.matmul(dM, K[..., None])[..., 0]              # (B, d)
            dk_out = -b * np.matmul(dM.transpose(0, 2, 1), Err[..., None])[..., 0]
            dv = -de
            gM_prev = dM + de[:, :, None] * K[:, None, :]              # outer(de, k)
            M_prev = M_t + b * Err[:, :, None] * K[:, None, :]         # exact recompute
            dk_mk = np.matmul(M_prev.transpose(0, 2, 1), de[..., None])[..., 0]
            dk = dk_out + dk_mk
            d_beta += -float(np.sum(dM * (Err[:, :, None] * K[:, None, :])))
            dM = gM_prev                                # pass to step t-1
            # tanh backwards on k, v, q
            dkpre = dk * (1.0 - K * K)
            grads["Wk"] += dkpre.T @ X
            dX += dkpre @ p["Wk"]
            dvpre = dv * (1.0 - Vv * Vv)
            grads["Wv"] += dvpre.T @ X
            dX += dvpre @ p["Wv"]
            dqpre = dQ * (1.0 - Q * Q)
            grads["Wq"] += dqpre.T @ X
            dX += dqpre @ p["Wq"]
            np.add.at(grads["E"], inputs[:, t], dX)     # embedding scatter-add

        grads["b_raw"] = np.asarray([d_beta * b * (1.0 - b)], dtype=dt)
        return loss, grads, M                           # M returned detached (plain array)

    # ------------------------------------------------------------------- checkpoint
    def save(self, path, meta=None):
        meta = meta or {}
        arrs = {k: self.params[k] for k in PARAM_NAMES}
        arrs["_meta"] = np.frombuffer(
            json.dumps({"d": self.d, "r": self.r, **meta}).encode(), dtype=np.uint8)
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(bytes(z["_meta"]).decode()) if "_meta" in z else {}
        m = cls(d=meta.get("d", 128), r=meta.get("r", 32),
                seed=meta.get("seed", 0))
        for k in PARAM_NAMES:
            if k in z:
                m.params[k] = z[k].astype(np.float32)
        return m, meta


# --------------------------------------------------------------------- optimizer
class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, lr=None, clip_norm=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        if clip_norm is not None and clip_norm > 0:
            nrm = np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2))
                              for g in grads.values()))
            if nrm > clip_norm:
                s = clip_norm / nrm
                grads = {k: g * s for k, g in grads.items()}
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for k, p in params.items():
            g = grads[k].astype(np.float64)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mh = self.m[k] / bc1
            vh = self.v[k] / bc2
            p -= (lr * mh / (np.sqrt(vh) + self.eps)).astype(p.dtype)


# --------------------------------------------------------- analytic op accounting
def op_table(d=128, r=32):
    """ANALYTIC per-token inference op counts (MACs = multiply-accumulate; the outer
    product row counts one mult + one add per element, i.e. 2 raw ops per entry)."""
    rows = [
        ("embed lookup E[byte]",              "1 gather",                0,        "gather (0 MAC)"),
        ("k proj  k=tanh(Wk x)",              "d*r",                     d * r,    "MACs"),
        ("v proj  v=tanh(Wv x)",              "d*d",                     d * d,    "MACs"),
        ("q proj  q=tanh(Wq x)",              "d*r",                     d * r,    "MACs"),
        ("delta rule: err = M k - v",         "d*r",                     d * r,    "MACs"),
        ("delta rule: M -= beta*outer(err,k)","d*r mult + d*r add",      2 * d * r,"raw ops"),
        ("retrieval y = M q",                 "d*r",                     d * r,    "MACs"),
        ("hidden  h=tanh(W1[x;y])",           "2d*d",                    2 * d * d,"MACs"),
        ("readout logits = W2 h",             "d*256",                   d * 256,  "MACs"),
    ]
    total = sum(x[2] for x in rows)
    return rows, total


def attention_compare(d=128, r=32, C=64):
    """ANALYTIC mixer-level comparison vs hypothetical softmax attention at context C.
    Both sides EXCLUDE the shared h/readout (identical for both)."""
    att_qkv = 3 * d * d                       # Q,K,V projections
    att_scores = C * d                        # q.K over C positions
    att_attend = C * d                        # weighted sum over C positions
    att_softmax = 5 * C                       # exp+add+div etc.
    att_total = att_qkv + att_scores + att_attend
    att_state = 2 * C * d * 4                 # KV cache bytes (float32)

    dl_proj = d * r + d * d + d * r           # Wk, Wv, Wq
    dl_core = 4 * d * r                       # err(1) + outer(2) + retrieval(1)
    dl_total = dl_proj + dl_core
    dl_state = d * r * 4
    return {
        "attention_total": att_total, "attention_state": att_state,
        "attention_softmax_ops": att_softmax,
        "delta_total": dl_total, "delta_state": dl_state,
        "op_ratio_C64": att_total / dl_total,
        "state_ratio_C64": att_state / dl_state,
        "crossover_context": (dl_total - att_qkv) / (2 * d) if 2 * d else 0,
    }


if __name__ == "__main__":
    m = DeltaLM()
    rows, total = op_table(m.d, m.r)
    for name, formula, n, unit in rows:
        print(f"{name:38s} {formula:24s} {n:8d} {unit}")
    print(f"{'TOTAL inference ops/token':38s} {'':24s} {total:8d}")
    print("params:", m.num_params(), " weight bytes:", m.weight_bytes(),
          " state bytes:", m.state_bytes())
    c = attention_compare(m.d, m.r, 64)
    print({k: round(v, 2) for k, v in c.items()})
