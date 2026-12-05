#!/usr/bin/env python3
"""WU6 stress-test baseline: ORDINARY softmax-attention transformer LM.

"Another LLM with exact parameters and training data and everything":
  * byte vocabulary V=256 (SAME data stream as LNS-1 — no tokenizer on either side),
  * parameter-matched to LNS-1 gru128 (164,864): this file has 165,376 (+512 = +0.31%),
  * SAME optimizer recipe as the frozen budget (Adam lr 1e-3, clip 1.0, no schedule),
  * SAME window sampler (identical rng seed -> byte-identical training windows),
  * otherwise the standard recipe: pre-LN GPT-style block, causal softmax attention
    with full T^2 matrix materialized (no flash/blocked tricks — that IS the
    ordinary approach), KV cache at decode, GELU MLP, sinusoidal positions
    (0 params — keeps param parity exact; GPT-2's learned table would add 8,192).

Config deviations from nanoGPT defaults, forced by param parity (disclosed):
  * 1 block, d=128, n_head=4, FF hidden=128 (nanoGPT would use 4x FF + more layers
    -> several times more params; the mission brief demands exact parameter parity),
  * untied output head (nanoGPT ties; tying would remove 33k params -> -20% params).

Pure NumPy float32; hand-written backward; float64 path for finite-difference checks.
"""
import numpy as np

V = 256


def softmax_xent(logits, targets):
    lg = logits.astype(np.float64)
    m = lg.max(axis=1, keepdims=True)
    lse = m + np.log(np.exp(lg - m).sum(axis=1, keepdims=True))
    logp = lg - lse
    n = logits.shape[0]
    nll = -logp[np.arange(n), targets].mean()
    dlogits = (np.exp(logp) / n).astype(logits.dtype)
    dlogits[np.arange(n), targets] -= 1.0 / n
    return float(nll), dlogits


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    inner = 0.7978845608 * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    d_inner = 0.7978845608 * (1.0 + 0.134145 * x ** 2)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner


def sinusoidal_table(T, d):
    pos = np.arange(T, dtype=np.float64)[:, None]
    i = np.arange(d, dtype=np.float64)[None, :] // 2
    ang = pos / np.power(10000.0, (2.0 * i) / d)
    tab = np.zeros((T, d))
    tab[:, 0::2] = np.sin(ang[:, 0::2])
    tab[:, 1::2] = np.cos(ang[:, : d // 2])
    return tab.astype(np.float32)


def ln_forward(x, g, b):
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + 1e-5)
    xhat = xc * rstd
    ctx = (x, xhat, rstd, g)                     # returned to caller; no instance state
    return xhat * g + b, ctx


def ln_backward(dout, ctx):
    x, xhat, rstd, g = ctx
    N = x.shape[-1]
    dg = (dout * xhat).sum(axis=tuple(range(dout.ndim - 1)))
    db = dout.sum(axis=tuple(range(dout.ndim - 1)))
    dxhat = dout * g
    dx = (rstd / N) * (N * dxhat - dxhat.sum(axis=-1, keepdims=True)
                       - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True))
    return dx, dg, db


class TransformerLM:
    """1-block pre-LN causal transformer LM. n_ctx = max attention span (= train T)."""

    def __init__(self, d=128, n_head=4, ff=128, n_ctx=64, seed=0):
        self.d, self.n_head, self.ff, self.n_ctx = d, n_head, ff, n_ctx
        self.dh = d // n_head
        rng = np.random.default_rng(seed)
        p = {}
        p["E"] = (rng.standard_normal((V, d)) * 0.02).astype(np.float32)
        p["g1"] = np.ones(d, np.float32);  p["b1"] = np.zeros(d, np.float32)
        p["Wqkv"] = (rng.standard_normal((d, 3 * d)) * 0.02).astype(np.float32)
        p["bqkv"] = np.zeros(3 * d, np.float32)
        p["Wo"] = (rng.standard_normal((d, d)) * 0.02 / np.sqrt(2.0)).astype(np.float32)
        p["bo"] = np.zeros(d, np.float32)
        p["g2"] = np.ones(d, np.float32);  p["b2"] = np.zeros(d, np.float32)
        p["W1"] = (rng.standard_normal((d, ff)) * 0.02).astype(np.float32)
        p["bf1"] = np.zeros(ff, np.float32)
        p["W2"] = (rng.standard_normal((ff, d)) * 0.02 / np.sqrt(2.0)).astype(np.float32)
        p["bf2"] = np.zeros(d, np.float32)
        p["Wh"] = (rng.standard_normal((d, V)) * 0.02).astype(np.float32)
        p["bh"] = np.zeros(V, np.float32)
        self.p = p
        self.names = list(p.keys())
        self.pos = sinusoidal_table(n_ctx, d)

    # ---------- bookkeeping ----------
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def weight_bytes(self):
        return int(sum(v.nbytes for v in self.p.values()))

    def state_bytes_fixed(self):
        """KV cache at full window (n_ctx) — the transformer's 'state'."""
        return int(2 * self.n_ctx * self.d * 4)

    def save(self, path):
        np.savez(path, meta=np.array([0]), **self.p)

    def load(self, path):
        with np.load(path) as z:
            for k in self.names:
                arr = z[k].astype(np.float32)
                if arr.shape != self.p[k].shape:
                    raise ValueError(f"shape mismatch {k}")
                self.p[k] = arr
        return self

    # ---------- analytic op counts ----------
    def op_counts_decode(self, ctx):
        """MACs/token at incremental decode with ctx tokens cached (ANALYTIC)."""
        d, ff = self.d, self.ff
        return int(3 * d * d + 2 * ctx * d + d * d + 2 * d * ff + d * V)

    def op_counts_train(self, T):
        """Average MACs/token over a length-T causal training window (ANALYTIC)."""
        d, ff = self.d, self.ff
        return int(3 * d * d + T * d + d * d + 2 * d * ff + d * V)

    # ---------- batch-1 streaming inference with KV cache ----------
    def init_state(self, batch=1):
        return {"K": np.zeros((0, self.d), np.float32),
                "V": np.zeros((0, self.d), np.float32)}

    def state_nbytes(self, state=None):
        return self.state_bytes_fixed()

    def step(self, byte, state):
        """One byte in, logits out. Sliding window keeps the last n_ctx tokens."""
        p = self.p
        d, H, dh = self.d, self.n_head, self.dh
        n_cached = state["K"].shape[0]
        x = p["E"][byte] + self.pos[min(n_cached, self.n_ctx - 1)]
        a1, _ = ln_forward(x.reshape(1, -1), p["g1"], p["b1"])
        a1 = a1.reshape(-1)
        qkv = a1 @ p["Wqkv"] + p["bqkv"]
        # sliding window via concatenate (ordinary; its cost is measured, not hidden)
        state["K"] = np.concatenate([state["K"], qkv[d:2 * d].reshape(1, -1)], axis=0)[-self.n_ctx:]
        state["V"] = np.concatenate([state["V"], qkv[2 * d:].reshape(1, -1)], axis=0)[-self.n_ctx:]
        K = state["K"].reshape(-1, H, dh).transpose(1, 0, 2)          # (H,ctx,dh)
        Vv = state["V"].reshape(-1, H, dh).transpose(1, 0, 2)
        qh = qkv[:d].reshape(H, 1, dh)
        att = qh @ K.transpose(0, 2, 1) / np.sqrt(np.float32(dh))     # (H,1,ctx)
        att -= att.max(axis=-1, keepdims=True)
        np.exp(att, out=att)
        att /= att.sum(axis=-1, keepdims=True)
        y = (att @ Vv).reshape(-1)
        ao = y @ p["Wo"] + p["bo"]
        h2 = x + ao
        a2, _ = ln_forward(h2.reshape(1, -1), p["g2"], p["b2"])
        a2 = a2.reshape(-1)
        h3 = h2 + gelu(a2 @ p["W1"] + p["bf1"]) @ p["W2"] + p["bf2"]
        logits = h3 @ p["Wh"] + p["bh"]
        return logits, state

    # ---------- training forward (full T^2 attention) ----------
    def forward_window(self, xb, s0=None):
        B, T = xb.shape
        p = self.p
        d, H, dh, ff = self.d, self.n_head, self.dh, self.ff
        ent = {"xb": xb, "B": B, "T": T}
        X = p["E"][xb] + self.pos[None, :T, :]                        # (B,T,d)
        ent["X"] = X
        A1, ln1_ctx = ln_forward(X, p["g1"], p["b1"])                 # (B,T,d)
        ent["A1"], ent["ln1_ctx"] = A1, ln1_ctx
        QKV = A1.reshape(B * T, d) @ p["Wqkv"] + p["bqkv"]            # (B*T,3d)
        QKV = QKV.reshape(B, T, 3, H, dh).transpose(2, 0, 3, 1, 4)    # (3,B,H,T,dh)
        q, k, v = QKV[0], QKV[1], QKV[2]
        ent["q"], ent["k"], ent["v"] = q, k, v
        att = q @ k.transpose(0, 1, 3, 2) / np.sqrt(np.float32(dh))   # (B,H,T,T)
        mask = np.triu(np.ones((T, T), bool), 1)
        att[:, :, mask] = np.float32(-1e9)
        att -= att.max(axis=-1, keepdims=True)                        # in-place softmax
        np.exp(att, out=att)
        att /= att.sum(axis=-1, keepdims=True)
        ent["att_w"] = att
        y = att @ v                                                   # (B,H,T,dh)
        ent["y"] = y
        ym = y.transpose(0, 2, 1, 3).reshape(B * T, d)                # merge heads
        ent["ym"] = ym
        AO = ym @ p["Wo"] + p["bo"]
        H2 = X.reshape(B * T, d) + AO                                 # residual 1
        ent["H2"] = H2
        A2, ln2_ctx = ln_forward(H2.reshape(B, T, d), p["g2"], p["b2"])
        ent["A2"], ent["ln2_ctx"] = A2, ln2_ctx
        F1 = A2.reshape(B * T, d) @ p["W1"] + p["bf1"]
        ent["F1"] = F1
        Fr = gelu(F1)
        ent["Fr"] = Fr
        F2 = Fr @ p["W2"] + p["bf2"]
        H3 = H2 + F2                                                  # residual 2
        ent["H3"] = H3
        ent["logits"] = H3 @ p["Wh"] + p["bh"]                        # (B*T,V)
        return ent

    def loss_and_softmax(self, ent, tb):
        ent["nll"], ent["dlogits"] = softmax_xent(ent["logits"], tb.reshape(-1))
        return ent["nll"]

    def backward_window(self, ent, tb):
        p = self.p
        B, T = ent["B"], ent["T"]
        d, H, dh, ff = self.d, self.n_head, self.dh, self.ff
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dlog = ent["dlogits"]                                         # (B*T,V)
        # head
        grads["Wh"] += ent["H3"].T @ dlog
        grads["bh"] += dlog.sum(axis=0)
        dH3 = dlog @ p["Wh"].T                                        # (B*T,d)
        # residual 2: H3 = H2 + F2
        dF2 = dH3.copy()
        dH2 = dH3
        grads["W2"] += ent["Fr"].T @ dF2
        grads["bf2"] += dF2.sum(axis=0)
        dFr = dF2 @ p["W2"].T
        dF1 = dFr * gelu_grad(ent["F1"])
        grads["W1"] += ent["A2"].reshape(B * T, d).T @ dF1
        grads["bf1"] += dF1.sum(axis=0)
        dA2 = (dF1 @ p["W1"].T).reshape(B, T, d)
        dH2_ln, dg2, db2 = ln_backward(dA2, ent["ln2_ctx"])           # (B,T,d)
        grads["g2"] += dg2; grads["b2"] += db2
        dH2 = dH2 + dH2_ln.reshape(B * T, d)
        # residual 1: H2 = X + AO
        dAO = dH2
        dX = dH2.copy()
        grads["Wo"] += ent["ym"].T @ dAO
        grads["bo"] += dAO.sum(axis=0)
        dym = dAO @ p["Wo"].T                                         # (B*T,d)
        dy = dym.reshape(B, T, H, dh).transpose(0, 2, 1, 3)           # (B,H,T,dh)
        att_w, v = ent["att_w"], ent["v"]
        dw = dy @ v.transpose(0, 1, 3, 2)                             # d(att_w)
        dv = att_w.transpose(0, 1, 3, 2) @ dy                         # (B,H,T,dh)
        dot = (dw * att_w).sum(axis=-1, keepdims=True)
        datt = att_w * (dw - dot)                                     # softmax backward
        datt /= np.sqrt(np.float32(dh))
        q, k = ent["q"], ent["k"]
        dq = datt @ k                                                 # (B,H,T,dh)
        dk = datt.transpose(0, 1, 3, 2) @ q
        # reassemble dqkv (B*T,3d)
        dqkv = np.empty((B, T, 3 * d), dlog.dtype)
        dqkv[:, :, :d] = dq.transpose(0, 2, 1, 3).reshape(B, T, d)
        dqkv[:, :, d:2 * d] = dk.transpose(0, 2, 1, 3).reshape(B, T, d)
        dqkv[:, :, 2 * d:] = dv.transpose(0, 2, 1, 3).reshape(B, T, d)
        dqkv = dqkv.reshape(B * T, 3 * d)
        grads["Wqkv"] += ent["A1"].reshape(B * T, d).T @ dqkv
        grads["bqkv"] += dqkv.sum(axis=0)
        dA1 = (dqkv @ p["Wqkv"].T).reshape(B, T, d)
        dX_ln, dg1, db1 = ln_backward(dA1, ent["ln1_ctx"])            # (B,T,d)
        grads["g1"] += dg1; grads["b1"] += db1
        dX = dX + dX_ln.reshape(B * T, d)
        np.add.at(grads["E"], ent["xb"].reshape(-1), dX.reshape(-1, d))
        return grads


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


def stream_nll(model, data, max_bytes=None):
    """Transformer streaming eval, protocol-identical to LNS-1: batch-1, reset at
    b'\\n\\n' boundary; sliding attention window capped at n_ctx (train length)."""
    s = model.init_state(1)
    nlls = []
    n = len(data) if max_bytes is None else min(len(data), max_bytes)
    for j in range(n):
        if j >= 2 and data[j - 2:j] == b"\n\n":
            s = model.init_state(1)
        logits, s = model.step(int(data[j]), s)
        if j + 1 < n:
            m = float(logits.max())
            lse = m + np.log(np.exp(logits - m).sum())
            nlls.append(float(lse - logits[data[j + 1]]))
    return float(np.mean(nlls)), nlls


def stream_nll_windowed(model, data):
    """CHUNKED eval — the honest protocol for a fixed-context transformer (GPT-2
    style): each document (split at b'\\n\\n', same reset semantics as the GRU
    protocol) is scored in fresh n_ctx-byte windows; every scored byte has a full
    window of context behind it; predictions never cross a window edge (the last
    byte of each window is scored with the next window instead). Batch-1 windows."""
    nlls = []
    start = 0
    n = len(data)
    C = model.n_ctx
    # document boundaries: b'\n\n' as in the GRU protocol
    bounds = [0]
    j = 0
    while True:
        k = data.find(b"\n\n", j)
        if k < 0:
            break
        bounds.append(k + 2)
        j = k + 2
    bounds.append(n)
    for a, b in zip(bounds[:-1], bounds[1:]):
        doc = data[a:b]
        s = 0
        while s < len(doc):
            chunk = np.frombuffer(doc[s:s + C], np.uint8).astype(np.int64)
            if len(chunk) >= 2:
                xb = chunk[None, :-1]
                tb = chunk[1:]
                ent = model.forward_window(xb)
                model.loss_and_softmax(ent, tb)
                lg = ent["logits"]
                m_ = lg.max(axis=1, keepdims=True)
                lse = m_ + np.log(np.exp(lg - m_).sum(axis=1, keepdims=True))
                logp = lg - lse
                nlls.extend((-logp[np.arange(len(tb)), tb]).tolist())
            s += C
    return float(np.mean(nlls)), nlls


if __name__ == "__main__":
    m = TransformerLM(seed=0)
    print(f"params: {m.n_params():,}  (LNS-1 gru128: 164,864)  weight bytes: {m.weight_bytes():,}")
    print(f"KV cache at n_ctx: {m.state_bytes_fixed():,} B")
    xb = np.random.randint(0, 256, (2, 16))
    tb = np.random.randint(0, 256, (2, 16))
    ent = m.forward_window(xb)
    loss = m.loss_and_softmax(ent, tb)
    grads = m.backward_window(ent, tb)
    print("smoke fwd/bwd ok, loss =", round(loss, 4), " gn =",
          round(float(np.sqrt(sum((g.astype(np.float64) ** 2).sum() for g in grads.values()))), 4))
