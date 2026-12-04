#!/usr/bin/env python3
"""Experiment 3 (SPARSE): k-WTA top-k activation sparsity + activity-gated sparse updates.

Byte LM over a CONSTANT-SIZE 64-byte window (bounded state; this is a windowed
model, not a recurrent memory -- honestly disclosed).

Architecture. All executed compute follows ACTIVE INDICES, not layer width:

  input   x in {0,1}^{W*V}  (W=64, V=256 -> 16384 dims), exactly W=64 nonzeros:
          for each window position p (0=oldest .. 63=last byte), one-hot of the
          byte at p, flattened. Row id r_p = p*256 + byte_p  (64 DISTINCT rows).
  L1      z1 = sum_{r in idx_in} W1[r] + b1        (GATHER matvec; executed
          ops = 64*d1, NOT 16384*d1 -- the one-hot entries are exactly 1.0, so
          gather+sum IS the matvec restricted to active rows)
          h1 = k-WTA(z1, K1): keep the K1=32 of d1=256 coordinates with the
          LARGEST |z1| (signed values kept), zero the rest (np.argpartition).
  L2      z2 = sum_j h1v[j] * W2[idx1[j]] + b2     (executed ops = K1*d2)
          h2 = k-WTA(z2, K2), K2=32 of 256.
  readout logits = sum_j h2v[j] * W3[idx2[j]] + b3 (executed ops = K2*256)
  loss    256-way softmax cross-entropy.

Straight-through top-k gradient is EXACT here, not an approximation: the gate
is a hard multiplicative mask h = mask * z with mask held constant in backward.
Zeroed coordinates multiply every downstream contribution by 0, so their
gradient is exactly 0; the kept coordinates' gradient equals the gradient of
the masked network. (This differs from e.g. ReLU straight-through where the
gate itself is an approximation of a smooth nonlinearity.)

Activity-gated updates: gradients for W1 rows whose (position,byte) pair is
inactive are EXACTLY zero by construction; likewise W2/W3 rows of k-WTA
losers. The optimizer (Adam) is applied ONLY to rows with nonzero gradient,
so optimizer work scales with co-active synapses, not parameter count.

Everything is pure NumPy (no torch/jax), CPU only, float32 weights.
"""
import json
import numpy as np

PAD_BYTE_DEFAULT = 32  # b' ' used to pad the window at stream starts


# ----------------------------------------------------------------------------- helpers
def input_row_ids(windows):
    """(B, W) uint8 windows -> (B, W) int64 row ids r = p*256 + byte.

    Positions p are distinct, hence the W row ids per example are distinct:
    exactly W=64 active rows, no dedup needed for forward gathering."""
    B, W = windows.shape
    return windows.astype(np.int64) + (np.arange(W, dtype=np.int64) * 256)[None, :]


def kwta_idx(z, K):
    """Top-K indices by magnitude |z| (per row, unordered) via np.argpartition.

    Keeps EXACTLY K entries when K < d. O(d) selection, O(1) extra memory."""
    return np.argpartition(np.abs(z), -K, axis=1)[:, -K:]


def grouped_rows(rows, vals):
    """Sum `vals` rows that share the same `rows` id.

    Returns (uniq_rows, summed_vals). Used to accumulate batch gradients over
    repeated active rows (sparse scatter-add, sort + reduceat, no O(P) arrays)."""
    order = np.argsort(rows, kind="stable")
    rs = rows[order]
    vs = vals[order]
    first = np.ones(len(rs), dtype=bool)
    first[1:] = rs[1:] != rs[:-1]
    starts = np.flatnonzero(first)
    acc = np.add.reduceat(vs, starts, axis=0)
    return rs[starts], acc


def softmax_ce(logits, targets):
    """Per-example NLL (nats) and log-probabilities. logits (B,V), targets (B,)."""
    m = logits.max(axis=1, keepdims=True)
    z = logits - m
    logZ = np.log(np.exp(z).sum(axis=1, keepdims=True))
    logp = z - logZ
    nll = -logp[np.arange(len(targets)), targets]
    return nll, logp


# ----------------------------------------------------------------------------- model
class KWTANet:
    """k-WTA sparse 2-hidden-layer byte LM over a constant 64-byte window."""

    STATE_PERSISTENT_BYTES = 64   # the window buffer only (W bytes)
    # per-token transient workspace (constant, does NOT grow with sequence len):
    # idx1(32*4) + h1v(32*4) + idx2(32*4) + h2v(32*4) + logits(256*4)
    STATE_TRANSIENT_BYTES = 32 * 4 * 4 + 256 * 4
    STATE_TOTAL_BYTES = STATE_PERSISTENT_BYTES + STATE_TRANSIENT_BYTES  # 1600

    def __init__(self, cfg, seed=0, init_weights=True):
        self.cfg = dict(cfg)
        self.W = int(cfg["window"])
        self.d1 = int(cfg["d1"]); self.d2 = int(cfg["d2"])
        self.K1 = int(cfg["K1"]); self.K2 = int(cfg["K2"])
        self.V = int(cfg["V"])
        self.pad_byte = int(cfg.get("pad_byte", PAD_BYTE_DEFAULT))
        n_in = self.W * self.V
        self.P = {}
        if init_weights:
            g = np.random.default_rng(seed)
            self.P["W1"] = (g.standard_normal((n_in, self.d1)) * cfg["init_std_w1"]).astype(np.float32)
            self.P["b1"] = np.zeros(self.d1, np.float32)
            self.P["W2"] = (g.standard_normal((self.d1, self.d2)) * cfg["init_std_w2"]).astype(np.float32)
            self.P["b2"] = np.zeros(self.d2, np.float32)
            self.P["W3"] = (g.standard_normal((self.d2, self.V)) * cfg["init_std_w3"]).astype(np.float32)
            self.P["b3"] = np.zeros(self.V, np.float32)
        self.total_params = int(sum(p.size for p in self.P.values()))
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.adam_t = 0

    # ------------------------------------------------------------- forward
    def forward(self, windows, need_cache=False):
        """Batched forward. windows (B,W) uint8. Returns logits (B,V) [+ cache]."""
        idx_in = input_row_ids(windows)                       # (B, W) active rows
        W1g = self.P["W1"][idx_in]                            # GATHER (B,W,d1)
        z1 = W1g.sum(axis=1) + self.P["b1"]                   # (B,d1)  executed: W*d1 MACs
        idx1 = kwta_idx(z1, self.K1)                          # (B,K1) top-K by |z1|
        h1v = np.take_along_axis(z1, idx1, axis=1)            # (B,K1) signed winners
        W2g = self.P["W2"][idx1]                              # GATHER (B,K1,d2)
        z2 = (W2g * h1v[:, :, None]).sum(axis=1) + self.P["b2"]   # executed: K1*d2 MACs
        idx2 = kwta_idx(z2, self.K2)                          # (B,K2)
        h2v = np.take_along_axis(z2, idx2, axis=1)            # (B,K2)
        W3g = self.P["W3"][idx2]                              # GATHER (B,K2,V)
        logits = (W3g * h2v[:, :, None]).sum(axis=1) + self.P["b3"]  # executed: K2*V MACs
        if not need_cache:
            return logits, None
        cache = dict(idx_in=idx_in, W1g=W1g, z1=z1, idx1=idx1, h1v=h1v,
                     W2g=W2g, z2=z2, idx2=idx2, h2v=h2v, W3g=W3g)
        return logits, cache

    def forward_logits(self, windows):
        return self.forward(windows, need_cache=False)[0]

    def forward_forced(self, windows, idx1, idx2):
        """Forward with FIXED k-WTA winner indices (frozen-mask network).

        This is the exact differentiable function whose gradient the backward
        pass computes (straight-through = gradient of the masked network with
        the gate held constant). Used for finite-difference verification."""
        idx_in = input_row_ids(windows)
        W1g = self.P["W1"][idx_in]
        z1 = W1g.sum(axis=1) + self.P["b1"]
        h1v = np.take_along_axis(z1, idx1, axis=1)
        W2g = self.P["W2"][idx1]
        z2 = (W2g * h1v[:, :, None]).sum(axis=1) + self.P["b2"]
        h2v = np.take_along_axis(z2, idx2, axis=1)
        W3g = self.P["W3"][idx2]
        logits = (W3g * h2v[:, :, None]).sum(axis=1) + self.P["b3"]
        cache = dict(idx_in=idx_in, W1g=W1g, idx1=idx1, h1v=h1v,
                     W2g=W2g, idx2=idx2, h2v=h2v, W3g=W3g)
        return logits, cache

    def forward_dense_execution(self, windows):
        """DENSE execution of the SAME masked function (for correctness + timing).

        Builds the full one-hot X (B, 16384) and uses dense matmuls; the k-WTA
        masks are computed from the dense pre-activations, exactly as the sparse
        path computes them. Result must match forward() to fp32 round-off."""
        B, Ww = windows.shape
        rows = input_row_ids(windows)
        X = np.zeros((B, Ww * self.V), np.float32)
        X[np.arange(B)[:, None], rows] = 1.0
        z1 = X @ self.P["W1"] + self.P["b1"]                  # dense: 16384*d1 MACs
        idx1 = kwta_idx(z1, self.K1)
        h1v = np.take_along_axis(z1, idx1, axis=1)
        H1 = np.zeros((B, self.d1), np.float32)
        H1[np.arange(B)[:, None], idx1] = h1v                 # sparse activation, dense storage
        z2 = H1 @ self.P["W2"] + self.P["b2"]                 # dense: d1*d2 MACs
        idx2 = kwta_idx(z2, self.K2)
        h2v = np.take_along_axis(z2, idx2, axis=1)
        H2 = np.zeros((B, self.d2), np.float32)
        H2[np.arange(B)[:, None], idx2] = h2v
        logits = H2 @ self.P["W3"] + self.P["b3"]             # dense: d2*V MACs
        return logits, idx1, idx2

    # ------------------------------------------------------------- backward
    def loss_and_grads(self, windows, targets):
        """Forward + backward for a batch. Returns (loss, grads).

        grads[name] = (rows, vals): sparse row-wise gradients; rows of k-WTA
        losers / inactive inputs are EXACTLY absent (their grad is zero by
        construction). Backward executes only over co-active rows."""
        logits, c = self.forward(windows, need_cache=True)
        targets = np.asarray(targets)
        nll, logp = softmax_ce(logits, targets)
        loss = float(nll.mean())
        B = len(targets)
        dlogits = (np.exp(logp) - _onehot(targets, self.V)).astype(np.float32) / B  # (B,V)

        # readout W3 (d2,V): dW3[idx2[j]] = h2v[j] * dlogits
        g3e = c["h2v"][:, :, None] * dlogits[:, None, :]      # (B,K2,V)
        rows3, acc3 = grouped_rows(c["idx2"].ravel(), g3e.reshape(-1, self.V))
        # backprop into h2 (straight-through mask2: zero off winners)  K2*V MACs
        dh2v = np.einsum("bkd,bd->bk", c["W3g"], dlogits)     # (B,K2)
        dz2 = np.zeros((B, self.d2), np.float32)
        dz2[np.arange(B)[:, None], c["idx2"]] = dh2v

        # layer 2 W2 (d1,d2): dW2[idx1[j]] = h1v[j] * dz2
        g2e = c["h1v"][:, :, None] * dz2[:, None, :]          # (B,K1,d2)
        rows2, acc2 = grouped_rows(c["idx1"].ravel(), g2e.reshape(-1, self.d2))
        # backprop into h1 (mask1)  K1*d2 MACs
        dh1v = np.einsum("bjd,bd->bj", c["W2g"], dz2)         # (B,K1)
        dz1 = np.zeros((B, self.d1), np.float32)
        dz1[np.arange(B)[:, None], c["idx1"]] = dh1v

        # layer 1 W1 (W*V, d1): each active input row r has x[r]=1 -> dW1[r] = dz1[e]
        vals1 = np.repeat(dz1, self.W, axis=0)                # (B*W, d1)
        rows1, acc1 = grouped_rows(c["idx_in"].ravel(), vals1)

        db3 = dlogits.sum(axis=0)
        db2 = dz2.sum(axis=0)
        db1 = dz1.sum(axis=0)
        grads = {
            "W1": (rows1, acc1),
            "W2": (rows2, acc2),
            "W3": (rows3, acc3),
            "b1": (np.nonzero(db1)[0], db1[np.nonzero(db1)[0]]),
            "b2": (np.nonzero(db2)[0], db2[np.nonzero(db2)[0]]),
            "b3": (np.arange(self.V), db3),
        }
        return loss, grads

    # ------------------------------------------------------------- optimizer
    def adam_step(self, grads):
        """Adam applied ONLY to rows with nonzero gradient (activity-gated).

        Returns (frac_updated, frac_grad_nonzero): fraction of ALL parameters
        whose Adam update was nonzero this step / whose gradient was nonzero."""
        cfg = self.cfg
        lr = float(cfg["lr"]); beta1, beta2 = cfg["betas"]; eps = float(cfg["eps"])
        self.adam_t += 1
        bc1 = 1.0 - beta1 ** self.adam_t
        bc2 = 1.0 - beta2 ** self.adam_t
        moved = 0
        gradnz = 0
        for k, (rows, g) in grads.items():
            m, v, P = self.m[k], self.v[k], self.P[k]
            m[rows] = beta1 * m[rows] + (1.0 - beta1) * g
            v[rows] = beta2 * v[rows] + (1.0 - beta2) * (g * g)
            upd = lr * (m[rows] / bc1) / (np.sqrt(v[rows] / bc2) + eps)
            P[rows] -= upd
            moved += int(np.count_nonzero(upd))
            gradnz += int(np.count_nonzero(g))
        return moved / self.total_params, gradnz / self.total_params

    def train_step(self, windows, targets):
        loss, grads = self.loss_and_grads(windows, targets)
        frac_upd, frac_grad = self.adam_step(grads)
        return loss, frac_upd, frac_grad

    # ------------------------------------------------------------- stateful API
    def init_state(self):
        """Persistent per-token state: ONLY the 64-byte window. Constant size."""
        return {"window": np.full(self.W, self.pad_byte, np.uint8)}

    def step_token(self, state, byte):
        """Observe `byte` (append it to the sliding window), then return logits
        for the NEXT byte given the updated 64-byte window.

        State size is invariant in sequence length by construction."""
        w = state["window"]
        new_w = np.empty_like(w)
        new_w[:-1] = w[1:]
        new_w[-1] = np.uint8(byte)
        state["window"] = new_w
        return self.forward_logits(new_w[None, :])[0]

    def state_bytes(self, state):
        """Persistent state bytes (sequence-length independent): 64."""
        assert set(state.keys()) == {"window"}
        return int(state["window"].nbytes)

    # ------------------------------------------------------------- eval / io
    def stream_eval(self, data, pad_byte=None, batch=256):
        """Mean NLL (nats/byte) over `data`, predicting every byte from its
        64-byte history (constant-size window; left-padded with pad_byte)."""
        pad = self.pad_byte if pad_byte is None else pad_byte
        buf = np.frombuffer(data, np.uint8)
        L = len(buf)
        padded = np.concatenate([np.full(self.W, pad, np.uint8), buf])
        sw = np.lib.stride_tricks.sliding_window_view(padded, self.W)[:L]
        nlls = np.empty(L, np.float64)
        for i in range(0, L, batch):
            wl = np.ascontiguousarray(sw[i:i + batch])
            logits = self.forward_logits(wl)
            nll, _ = softmax_ce(logits, buf[i:i + batch])
            nlls[i:i + batch] = nll
        return float(nlls.mean()), nlls

    def save(self, path, meta=None):
        meta = dict(meta or {})
        meta["config"] = json.dumps(self.cfg)
        arrs = {k: v for k, v in self.P.items()}
        arrs["_meta"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        meta = json.loads(str(data["_meta"]))
        cfg = json.loads(meta["config"])
        model = cls(cfg, init_weights=False)
        for k in ["W1", "b1", "W2", "b2", "W3", "b3"]:
            model.P[k] = np.ascontiguousarray(data[k], dtype=np.float32)
        model.total_params = int(sum(p.size for p in model.P.values()))
        model.m = {k: np.zeros_like(v) for k, v in model.P.items()}
        model.v = {k: np.zeros_like(v) for k, v in model.P.items()}
        return model, meta


def _onehot(targets, V):
    out = np.zeros((len(targets), V), np.float32)
    out[np.arange(len(targets)), targets] = 1.0
    return out
