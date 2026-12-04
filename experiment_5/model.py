#!/usr/bin/env python3
"""Experiment 5: Surprise/error-gated sparse updates.

Architecture (deliberately ORDINARY so the measured effect isolates the gating):
  Byte-level LM, V=256, standard GRU cell, d hidden units.
    x_t     = E[byte_t]                       E: (256, d)
    [r_pre; z_pre] = x_t @ Wxz + h_{t-1} @ Uxz + bxz      (2d)
    r = sigmoid(r_pre), z = sigmoid(z_pre)
    n_pre   = x_t @ Wn + (r . h_{t-1}) @ Un + bn          (d)
    n       = tanh(n_pre)
    h_t     = z . h_{t-1} + (1 - z) . n
    logits  = h_t @ Wout + bout                        (256)
    NLL_t   = logsumexp(logits) - logits[y_t]

The MECHANISM lives in the training loop, not the architecture:
  A streaming window (deque, capacity W) of recent per-token training NLLs.
  threshold = (1 - q)-quantile of the window  =>  ~q fraction of recent tokens
  lie above it.  A token is SELECTED for backward iff NLL_t > threshold.
  Unselected tokens contribute EXACTLY ZERO gradient that step (their loss is
  still logged for the curve).  Structurally-skipped computations (true row
  slicing, not zero-masking):
    * output-layer backward  dWout/bout  -- only selected rows are gathered
    * embedding backward     dE          -- only selected rows are gathered and
                                             scatter-added; sparse Adam touches
                                             only those rows (no momentum drift)
  The recurrent-through-time backward (dh propagation, dWxz/dUxz/dWn/dUn) is
  dense: gradient flows through h_t to every earlier timestep whenever ANY
  later token in that row was selected, so it cannot be skipped per token.
  ANALYTIC: at q=0.25 the expected fraction of (row, t) cells with nonzero
  incoming gradient is 1 - (1-q)^(remaining steps), averaging ~95% over a
  64-step window -- compaction there would save ~5% at large gather/scatter
  overhead, so it is deliberately left dense (honest, stated choice).

State: recurrent state is the vector h (d floats) only -- bounded, independent
of sequence length.  The NLL window is a TRAINING-LOOP statistic, not part of
inference state; inference state is h alone.
"""
import json
import numpy as np

V = 256


# --------------------------------------------------------------------------
# Streaming NLL window: the surprise gate's statistic
# --------------------------------------------------------------------------
class StreamingQuantile:
    """Deque (capacity C) of recent per-token NLLs; threshold(q) returns the
    (1-q)-quantile so that ~q fraction of tokens in the window exceed it.

    NOTE on spec interpretation: the task text says "SELECTED iff NLL exceeds
    the q-quantile (q=0.25 -> ~25% of tokens trigger)".  Exceeding the plain
    0.25-quantile would select 75% of tokens, so to match the stated INTENT
    (~25% selected) the threshold is the (1-q)-quantile (upper-q quantile).
    q is therefore "fraction of tokens selected for backward".
    """

    def __init__(self, capacity=4096):
        from collections import deque
        self.buf = deque(maxlen=int(capacity))

    def extend(self, values):
        self.buf.extend(np.asarray(values, dtype=np.float64).ravel().tolist())

    def threshold(self, q):
        a = np.asarray(list(self.buf), dtype=np.float64)
        return float(np.quantile(a, 1.0 - q))

    def naive_recompute(self, q):
        """Reference implementation (identical semantics to threshold())."""
        return float(np.quantile(list(self.buf), 1.0 - q))

    def __len__(self):
        return len(self.buf)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def _glorot(rng, fan_in, fan_out, dtype):
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=(fan_in, fan_out)).astype(dtype)


class GRULM:
    PARAM_NAMES = ["E", "Wxz", "Uxz", "Wn", "Un", "bxz", "bn", "Wout", "bout"]

    def __init__(self, d=128, seed=1234, dtype=np.float32):
        self.d = int(d)
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        d = self.d
        self.params = {
            "E":    _glorot(rng, V, d, dtype),        # 256 x d
            "Wxz":  _glorot(rng, d, 2 * d, dtype),    # r,z gates
            "Uxz":  _glorot(rng, d, 2 * d, dtype),
            "Wn":   _glorot(rng, d, d, dtype),
            "Un":   _glorot(rng, d, d, dtype),
            "bxz":  np.zeros(2 * d, dtype=dtype),
            "bn":   np.zeros(d, dtype=dtype),
            "Wout": _glorot(rng, d, V, dtype),        # d x 256
            "bout": np.zeros(V, dtype=dtype),
        }
        self.h = np.zeros((1, d), dtype=dtype)  # bounded recurrent state

    # ---------------- basic plumbing ----------------
    def num_params(self):
        return int(sum(p.size for p in self.params.values()))

    def weight_bytes(self):
        return int(sum(p.nbytes for p in self.params.values()))

    def state_bytes(self):
        """Bounded recurrent state in bytes (sequence-length independent)."""
        return int(self.h.nbytes)

    def reset_state(self):
        self.h = np.zeros((1, self.d), dtype=self.dtype)

    def zero_grads(self):
        return {k: np.zeros_like(v) for k, v in self.params.items()}

    # ---------------- forward ----------------
    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

    def step(self, byte, h, want_cache=False):
        """One timestep for a batch of B byte values.
        Returns (h_new, logits, cache_tuple_or_None)."""
        P = self.params
        x = P["E"][byte]                       # (B,d)
        g = x @ P["Wxz"] + h @ P["Uxz"] + P["bxz"]
        r = self._sigmoid(g[:, :self.d])
        z = self._sigmoid(g[:, self.d:])
        rh = r * h
        n_pre = x @ P["Wn"] + rh @ P["Un"] + P["bn"]
        n = np.tanh(n_pre)
        h_new = z * h + (1.0 - z) * n
        logits = h_new @ P["Wout"] + P["bout"]
        cache = None
        if want_cache:
            amax = logits.max(axis=1, keepdims=True)
            e = np.exp(logits - amax)
            p = e / e.sum(axis=1, keepdims=True)
            cache = (byte, x, h, r, z, rh, n, h_new, p)
        return h_new, logits, cache

    def nll_from_logits(self, logits, target):
        amax = logits.max(axis=1, keepdims=True)
        lse = np.log(np.exp(logits - amax).sum(axis=1)) + amax[:, 0]
        return lse - logits[np.arange(len(target)), target]

    def batch_forward(self, xb, yb, h0, need_cache=False):
        """xb, yb: (B,L) uint8.  Teacher-forced next-byte NLL.
        Returns nll (B,L) float64, caches (list of per-t tuples), h_end."""
        B, L = xb.shape
        h = h0
        nll = np.empty((B, L), dtype=np.float64)
        caches = []
        for t in range(L):
            h, logits, cache = self.step(xb[:, t], h, want_cache=need_cache)
            if need_cache:
                caches.append(cache)
            nll[:, t] = self.nll_from_logits(logits, yb[:, t])
        return nll, caches, h

    def stream_nll(self, data, reset_at=b"\n\n"):
        """Stream-evaluate contiguous bytes, batch 1, carrying h across the
        whole stream; resets state right after consuming a b"\n\n" boundary.

        FIX (finisher, 2025 session): this scorer previously fed data[i] as the
        input AND scored NLL against data[i] itself -- predicting the current
        byte from itself, an impossible task the model was never trained for
        (training predicts NEXT byte: yb = xb shifted by 1).  That inflated the
        reported val loss of the sharp control model to ~uniform (5.57) and made
        the less-sharp gated model look artificially good (3.66).  Correct
        semantics: byte i is the input, byte i+1 is the target, so the returned
        array holds len(data)-1 next-byte NLLs (the first byte has no predictor).
        """
        self.reset_state()
        h = self.h
        n = len(data)
        nlls = np.empty(max(n - 1, 0), dtype=np.float64)
        tail = b""
        for i in range(n - 1):
            x = int(data[i])
            y = int(data[i + 1])
            h, logits, _ = self.step(np.array([x], dtype=np.int64), h)
            nlls[i] = self.nll_from_logits(logits, np.array([y], dtype=np.int64))[0]
            tail = (tail + bytes([x]))[-2:]
            if reset_at is not None and tail == reset_at:
                self.reset_state()
                h = self.h
        self.h = h
        return nlls

    # ---------------- backward (truncated BPTT over the 64-step window) ------
    def batch_backward(self, caches, yb, mask, norm):
        """mask: (B,L) {0,1}; 1 = token triggers full backward.
        norm: scalar divisor (n_selected for gated, n_tokens for control).
        Returns grads dict.

        Structural skips (true row slicing, NOT zero-masking):
          * dWout/bout: only selected tokens' rows are gathered -> matmul.
          * dE:         only selected tokens' (dx) rows -> scatter-add.
        Dense (zero-mask-equivalent): dh-through-time, dWxz/dUxz/dWn/dUn --
        every h_t can receive gradient from later selected tokens in its row.
        """
        P = self.params
        d = self.d
        B, L = yb.shape
        grads = self.zero_grads()
        dE = grads["E"]
        W_allT = np.concatenate([P["Wxz"], P["Wn"]], axis=1).T.copy()  # (3d, d)
        dh_next = np.zeros((B, d), dtype=P["Wout"].dtype)
        onehot = np.zeros((B, V), dtype=P["Wout"].dtype)
        rows = np.arange(B)

        for t in range(L - 1, -1, -1):
            byte, x, h_prev, r, z, rh, n, h_t, p = caches[t]
            m_t = mask[:, t]
            onehot[:] = 0
            onehot[rows, yb[:, t]] = 1.0
            dlogits = (p - onehot) * (m_t / norm)[:, None]      # (B,256); 0 if unselected

            sel = np.nonzero(m_t > 0)[0]
            if sel.size:
                dlogits_sel = dlogits[sel]                       # (n_sel,256)
                h_sel = h_t[sel]                                 # (n_sel,d)
                grads["Wout"] += h_sel.T @ dlogits_sel           # (d,256) selected-only
                grads["bout"] += dlogits_sel.sum(axis=0)
                dh = dlogits @ P["Wout"].T                       # dense through Wout
            else:
                dh = np.zeros((B, d), dtype=P["Wout"].dtype)
            dh_total = dh + dh_next

            # ---- GRU cell backward (dense through time) ----
            dz = dh_total * (h_prev - n)
            dn = dh_total * (1.0 - z)
            dh_prev = dh_total * z
            dn_pre = dn * (1.0 - n * n)
            d_rh = dn_pre @ P["Un"].T
            dh_prev += d_rh * r
            dr = d_rh * h_prev
            dr_pre = dr * r * (1.0 - r)
            dz_pre = dz * z * (1.0 - z)
            dgxz = np.concatenate([dr_pre, dz_pre], axis=1)      # (B,2d)

            grads["Un"] += rh.T @ dn_pre
            grads["Wn"] += x.T @ dn_pre
            grads["Uxz"] += h_prev.T @ dgxz
            grads["Wxz"] += x.T @ dgxz
            grads["bxz"] += dgxz.sum(axis=0)
            grads["bn"] += dn_pre.sum(axis=0)
            dh_prev += dgxz @ P["Uxz"].T

            # ---- structurally skipped input/embedding backward ----
            if sel.size:
                dg_all = np.concatenate([dgxz, dn_pre], axis=1)  # (B,3d)
                dx_sel = dg_all[sel] @ W_allT                    # (n_sel,d)
                np.add.at(dE, byte[sel], dx_sel)  # scatter at INPUT byte rows

            dh_next = dh_prev

        return grads

    # ---------------- convenience ----------------
    def loss_and_grads(self, xb, yb, h0, mask=None, grad_norm_denominator=None):
        """Forward + backward in one call.  mask=None -> all tokens selected.
        Returns (nll (B,L), grads, h_end, n_selected)."""
        B, L = xb.shape
        if mask is None:
            mask = np.ones((B, L), dtype=np.int8)
        n_sel = int(mask.sum())
        denom = float(grad_norm_denominator if grad_norm_denominator is not None else n_sel)
        nll, caches, h_end = self.batch_forward(xb, yb, h0, need_cache=True)
        grads = self.batch_backward(caches, yb, mask.astype(np.int8), denom)
        return nll, grads, h_end, n_sel


# --------------------------------------------------------------------------
# Save / load
# --------------------------------------------------------------------------
def save_checkpoint(model, path, meta=None):
    arrs = {f"p_{k}": v for k, v in model.params.items()}
    arrs["meta"] = np.frombuffer(json.dumps(meta or {}).encode(), dtype=np.uint8)
    np.savez(path, **arrs)


def load_checkpoint(path, dtype=np.float32):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(z["meta"]).decode()) if "meta" in z.files else {}
    d = int(meta.get("d", z["p_E"].shape[1]))
    m = GRULM(d=d, seed=0, dtype=dtype)
    for k in GRULM.PARAM_NAMES:
        m.params[k] = z[f"p_{k}"].astype(dtype)
    m.reset_state()
    return m, meta
