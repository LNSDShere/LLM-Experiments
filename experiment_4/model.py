#!/usr/bin/env python3
"""Experiment 4 - TERNARY WEIGHTS {-1,0,+1} byte-level language model.

Mechanism: TWN-style ternary quantization of ALL weight matrices in the forward
pass. Every matvec becomes add/sub-over-skip: y_r = alpha_r * SUM_{j: s_rj != 0}
s_rj * v_j with s_rj in {-1,0,+1}, i.e. ZERO multiplies in the accumulation and
exactly one scalar scale per output row. Storage = 2 bits/param packed + fp16
per-row scale (16x byte cut vs fp32).

Architecture (1-layer gated RNN, d=128, byte vocab V=256):
    x_t      : one-hot byte (256)
    e_t      = Wx[:, x_t]                    # embedding = TERNARY table lookup
    eg_t     = Wg[:, x_t]                    # gate input = TERNARY table lookup
    g_t      = sigmoid(Wg x_t + Ug h_{t-1} + bg)
    z_t      = tanh   (Wx x_t + Wr h_{t-1} + bz)
    h_t      = z_t + g_t * (h_{t-1} - z_t)   # == g*h_{t-1} + (1-g)*z_t (1 mult + 2 adds/dim)
    logits_t = Wout h_t + bout               # predict byte x_{t+1}; softmax CE

Design decisions (documented per spec):
  * The "embedding" IS the input matrix Wx (128x256) read as a lookup table; it
    is ternary-quantized like everything else (choice allowed by the spec, and
    it keeps the whole model multiply-free).
  * The recommended sigmoid gate is included; the mix is computed in the
    algebraically identical 2-op form h = z + g*(h - z).
  * Training = "train at deploy precision": latent fp32 weights updated by Adam,
    forward uses W_q(W) recomputed EVERY step, straight-through estimator
    (gradient wrt W_q flows to latent W unchanged; alpha is treated as constant).
  * NumPy executes the ternary matvec in dense vectorized form
    (alpha[:,None]*S as a float32 matrix). The literal add/skip kernel is
    implemented in reference_ternary_matvec() and unit-tested to be numerically
    identical; a scalar C kernel on the target laptop would execute exactly that.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import json
import math
import numpy as np

DTYPE = np.float32
MAT_NAMES = ("Wx", "Wg", "Wr", "Ug", "Wout")
BIAS_NAMES = ("bg", "bz", "bout")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def log_softmax(logits):
    mx = logits.max(axis=-1, keepdims=True)
    lse = mx + np.log(np.exp(logits - mx).sum(axis=-1, keepdims=True))
    return logits - lse


# ----------------------------------------------------------------------------
# Ternary quantization (TWN) + 2-bit packing
# ----------------------------------------------------------------------------
def twn_quantize(W, delta_coef=0.7):
    """Per-row TWN quantization.

    delta_r = delta_coef * mean_j |W_rj|
    S_rj    = sign(W_rj) * (|W_rj| > delta_r)        in {-1,0,+1}
    alpha_r = mean(|W_rj| : |W_rj| > delta_r)         (0.0 if the row is empty)

    Returns (S int8 (m,n), alpha float32 (m,)). Hand-checked in tests/test_core.py.
    """
    A = np.abs(W)
    delta = float(delta_coef) * A.mean(axis=1, keepdims=True)
    mask = A > delta
    S = np.where(mask, np.sign(W), 0.0).astype(np.int8)
    cnt = mask.sum(axis=1)
    ssum = (mask * A).sum(axis=1)
    alpha = np.where(cnt > 0, ssum / np.maximum(cnt, 1), 0.0).astype(DTYPE)
    return S, alpha


def pack_ternary(S):
    """Pack int8 codes {-1,0,1} -> 2 bits/param (stored codes 0,1,2 = S+1),
    4 codes per byte. Returns uint8 array of ceil(m*n/4) bytes."""
    c = (S.astype(np.uint8) + 1).ravel()
    n = c.size
    pad = (-n) % 4
    if pad:
        c = np.concatenate([c, np.zeros(pad, dtype=np.uint8)])
    c = c.reshape(-1, 4)
    return (c[:, 0] | (c[:, 1] << np.uint8(2)) |
            (c[:, 2] << np.uint8(4)) | (c[:, 3] << np.uint8(6))).astype(np.uint8)


def unpack_ternary(packed, shape):
    """Exact inverse of pack_ternary (lossless roundtrip, unit-tested)."""
    total = int(np.prod(shape))
    bits = ((packed[:, None] >> np.uint8(np.array([0, 2, 4, 6], dtype=np.uint8))[None, :]) & 3)
    S = (bits.astype(np.int8).ravel()[:total] - 1).reshape(shape)
    return S


def reference_ternary_matvec(S, alpha, v):
    """LITERAL add/skip kernel: what a scalar CPU executes for one ternary matvec.
    Accumulation loop uses ONLY additions/subtractions/skips (zero multiplies);
    one scalar scale per output row. Pure-Python loops on purpose: this is the
    semantic reference for the vectorized path and the honest 'simulated scalar
    kernel' in the wall-clock benchmark."""
    m, n = S.shape
    y = np.zeros(m, dtype=np.float64)
    for r in range(m):
        acc = 0.0
        Sr = S[r]
        for j in range(n):
            s = Sr[j]
            if s == 1:
                acc += float(v[j])   # float() keeps the accumulator float64
            elif s == -1:            # (NumPy-2 weak promotion would otherwise
                acc -= float(v[j])   #  downgrade Python float + float32 to f32)
            # s == 0 -> skip (no arithmetic, weight not even fetched from a
            # sparse representation; a packed 2-bit scan still reads the bits)
        y[r] = float(alpha[r]) * acc   # the single per-row scale
    return y


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class Model:
    """Gated RNN byte LM with ternary-quantized forward pass."""

    def __init__(self, d=128, V=256, delta_coef=0.7, seed=1234):
        self.d = int(d)
        self.V = int(V)
        self.delta_coef = float(delta_coef)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.shapes = {"Wx": (self.d, self.V), "Wg": (self.d, self.V),
                       "Wr": (self.d, self.d), "Ug": (self.d, self.d),
                       "Wout": (self.V, self.d)}
        self.fan_in = {"Wx": self.V, "Wg": self.V, "Wr": self.d,
                       "Ug": self.d, "Wout": self.d}
        # latent fp32 weights (the ONLY trainable tensors)
        self.W = {k: (rng.standard_normal(self.shapes[k]) /
                      math.sqrt(self.fan_in[k])).astype(DTYPE) for k in MAT_NAMES}
        self.b = {k: np.zeros(self.shapes["Wx"][0] if k != "bout" else self.V,
                              dtype=DTYPE) for k in BIAS_NAMES}
        self.step = 0
        self.quantize_forward = True   # False = fp32-forward control (same arch/seed)
        self.packed = None        # deploy blobs (present after load or save)
        self.alpha_saved = None
        self.meta = {}

    # ---------------- quantization helpers ----------------
    def quantize_all(self):
        return {k: twn_quantize(self.W[k], self.delta_coef) for k in MAT_NAMES}

    @staticmethod
    def materialize(Q):
        """Dense float32 matrices alpha[:,None]*S - the NumPy execution form of
        the ternary weights (vectorization favors dense; see FAILURES_OR_LIMITS)."""
        return {k: (Q[k][1][:, None].astype(DTYPE) * Q[k][0].astype(DTYPE))
                for k in MAT_NAMES}

    def forward_matrices(self, mode="auto"):
        """Matrices used by the forward pass.
        mode: 'latent'  -> raw fp32 W (for the quantization-gap measurement)
              'saved'   -> deploy ternary blobs loaded from checkpoint
              'now'     -> quantize current latent weights (training path)
              'auto'    -> 'saved' if available else 'now'
        """
        if mode == "latent":
            return {k: self.W[k].astype(DTYPE) for k in MAT_NAMES}
        if mode == "latent_scaled":
            # full-precision entries, calibrated to the quantization magnitudes
            if self.alpha_saved is not None:
                alphas = self.alpha_saved
            else:
                alphas = {k: self.quantize_all()[k][1] for k in MAT_NAMES}
            return {k: (alphas[k][:, None].astype(DTYPE) * self.W[k].astype(DTYPE))
                    for k in MAT_NAMES}
        if mode == "now":
            return self.materialize(self.quantize_all())
        if mode == "saved":
            if self.packed is None:
                raise RuntimeError("no saved deploy blobs; load a checkpoint first")
            Q = {}
            for k in MAT_NAMES:
                S = unpack_ternary(self.packed[k], self.shapes[k])
                Q[k] = (S, self.alpha_saved[k].astype(DTYPE))
            return self.materialize(Q)
        return self.forward_matrices("saved" if self.packed is not None else "now")

    # ---------------- forward cell (batched over B) ----------------
    def cell(self, h, xb, M, cache=None):
        """One recurrent step. h (B,d) float32, xb (B,) int byte indices.
        M: dict of (256x128 / 128x128) forward matrices. Returns (h_new, logits)."""
        e = M["Wx"][:, xb].T                       # (B,d) ternary table lookup
        eg = M["Wg"][:, xb].T                      # (B,d) gate table lookup
        ag = eg + h @ M["Ug"].T + self.b["bg"]     # (B,d)
        g = sigmoid(ag)
        az = e + h @ M["Wr"].T + self.b["bz"]      # (B,d)
        z = np.tanh(az)
        h_new = z + g * (h - z)                    # gated mix, 1 mult + 2 adds per dim
        logits = h_new @ M["Wout"].T + self.b["bout"]   # (B,256)
        if cache is not None:
            cache.append((xb, h.copy(), h_new, g, z, logits))
        return h_new, logits

    # ---------------- training fwd/bwd (truncated BPTT) ----------------
    def loss_and_grads(self, X, Y, h0, clip=5.0):
        """X (B,T) uint8 inputs, Y (B,T) uint8 targets (X shifted by 1).
        Forward with CURRENT quantization (recomputed here), backward via STE.
        Returns (mean_loss_nats, grads_dict, h_final)."""
        B, T = X.shape
        M = self.forward_matrices("now" if self.quantize_forward else "latent")
        cache = []
        h = h0.astype(DTYPE)
        for t in range(T):
            h, _ = self.cell(h, X[:, t], M, cache)
        # backward
        dW = {k: np.zeros_like(self.W[k]) for k in MAT_NAMES}
        db = {k: np.zeros_like(self.b[k]) for k in BIAS_NAMES}
        dh_next = np.zeros((B, self.d), dtype=DTYPE)
        Yoh = np.zeros((B, self.V), dtype=DTYPE)
        rows = np.arange(B)
        inv = np.float32(1.0 / (B * T))
        nll_sum = 0.0
        xb_list, daz_list, dag_list = [], [], []
        for t in range(T - 1, -1, -1):
            xb, h_prev, h_new, g, z, logits = cache[t]
            logp = log_softmax(logits)
            nll_sum += float(-logp[rows, Y[:, t]].sum())
            p = np.exp(logp)
            Yoh[:] = 0
            Yoh[rows, Y[:, t]] = 1
            dlogits = (p - Yoh) * inv                                  # (B,256)
            dh = dlogits @ M["Wout"] + dh_next                         # (B,d)
            dg = dh * (h_prev - z)
            dz = dh * (1.0 - g)
            daz = dz * (1.0 - z * z)
            dag = dg * g * (1.0 - g)
            dW["Wout"] += dlogits.T @ h_new
            db["bout"] += dlogits.sum(axis=0)
            dW["Wr"] += daz.T @ h_prev
            db["bz"] += daz.sum(axis=0)
            dW["Ug"] += dag.T @ h_prev
            db["bg"] += dag.sum(axis=0)
            xb_list.append(xb)
            daz_list.append(daz)
            dag_list.append(dag)
            dh_next = dh * g + daz @ M["Wr"] + dag @ M["Ug"]
        # scatter-add the per-timestep column gradients in ONE ufunc.at each
        idx = np.concatenate(xb_list)
        np.add.at(dW["Wx"].T, idx, np.concatenate(daz_list, axis=0))
        np.add.at(dW["Wg"].T, idx, np.concatenate(dag_list, axis=0))
        # straight-through estimator: latent grad = grad wrt W_q (identity STE)
        grads = {**dW, **db}
        nrm = math.sqrt(float(sum(float(np.square(g).sum()) for g in grads.values())))
        if clip and nrm > clip:
            s = np.float32(clip / (nrm + 1e-12))
            for k in grads:
                grads[k] = grads[k] * s
        return nll_sum / (B * T), grads, h

    # ---------------- streaming evaluation ----------------
    def stream_nll(self, data, mode="auto", reset_blank_line=True):
        """Nats/byte over a contiguous byte stream, batch=1, recurrent state
        carried across the whole stream; state reset to zero right before the
        second b'\\n' of a blank-line document boundary if reset_blank_line."""
        M = self.forward_matrices(mode)
        d = self.d
        h = np.zeros(d, dtype=DTYPE)
        total = 0.0
        n = 0
        one = np.zeros(1, dtype=np.int64)
        for i in range(1, len(data)):
            if reset_blank_line and i >= 2 and data[i - 2] == 10 and data[i - 1] == 10:
                h[:] = 0.0
            one[0] = data[i - 1]
            h, logits = self.cell(h, one, M)
            logp = log_softmax(logits[0])
            total += float(-logp[data[i]])
            n += 1
        return total / max(n, 1)

    # ---------------- generation ----------------
    def generate(self, prompt, n_bytes, mode="auto"):
        """Greedy generation, batch=1. Prompt: bytes. Returns generated bytes."""
        M = self.forward_matrices(mode)
        h = np.zeros(self.d, dtype=DTYPE)
        one = np.zeros(1, dtype=np.int64)
        out = bytearray()
        cur = prompt[0]
        for b in prompt[1:]:
            one[0] = cur
            h, _ = self.cell(h, one, M)
            cur = b
        for _ in range(n_bytes):
            one[0] = cur
            h, logits = self.cell(h, one, M)
            cur = int(np.argmax(logits[0]))
            out.append(cur)
        return bytes(out)

    # ---------------- accounting ----------------
    def state_bytes(self):
        """Recurrent state carried between tokens: h (d,) float32. The state is
        a FIXED-size vector - identical for any sequence length (tested)."""
        return 4 * self.d

    def op_stats(self, mode="auto"):
        """ANALYTIC executed-op accounting from the actual quantized weights.

        Ternary matvec (m x n, weight row r = alpha_r * s_r, s in {-1,0,1}^n):
          y_r = alpha_r * SUM_{j: s_rj != 0} s_rj * v_j
          -> ZERO multiplies in the accumulation, nnz adds/subs, 1 scale/row.
        Lookup matrices (Wx, Wg consumed via one-hot byte index): a single row
          gather per token, ZERO adds; gathered entries scaled (m scales).
        """
        Q = self.quantize_all() if mode != "saved" else None
        if Q is None:
            Q = {k: (unpack_ternary(self.packed[k], self.shapes[k]),
                     self.alpha_saved[k]) for k in MAT_NAMES}
        per, matvec_adds, scales, gathered, tot_nnz, tot_params = {}, 0, 0, 0, 0, 0
        for k in MAT_NAMES:
            S, alpha = Q[k]
            m, n = S.shape
            nnz = int((S != 0).sum())
            role = "lookup" if k in ("Wx", "Wg") else "matvec"
            adds = 0 if role == "lookup" else nnz   # lookup: gather one row, no adds
            gathered += m if role == "lookup" else 0
            matvec_adds += adds
            scales += m                             # 1 scalar scale per output row
            per[k] = {"shape": [m, n], "params": m * n, "nnz": nnz,
                      "nnz_frac": nnz / (m * n), "adds_per_token": adds,
                      "scales_per_token": m, "role": role}
            tot_nnz += nnz
            tot_params += m * n
        dense_macs = tot_params              # dense fp equivalent MACs/token
        # elementwise per token (d = 128): sigmoid(d) + tanh(d) + gate mix
        # h = z + g*(h-z): d mults + 2*d adds
        elem = {"sigmoid": self.d, "tanh": self.d, "gate_mix_mults": self.d,
                "gate_mix_adds": 2 * self.d}
        elem_total = sum(elem.values())
        # memory traffic per token: the three matvecs scan their full packed
        # blobs; the two lookups fetch one packed row each (32 B, column-major
        # packing assumed for Wx/Wg); scales + biases are tiny fp16 vectors.
        scan_bytes = sum((self.shapes[k][0] * self.shapes[k][1]) // 4
                         for k in MAT_NAMES if k not in ("Wx", "Wg"))
        lookup_rows = 2 * (self.d * 2 // 8)          # Wx row + Wg row @ 2 bits/entry
        bias_total = sum(v.size for v in self.b.values())
        traffic_packed = scan_bytes + lookup_rows + 2 * 768 + 2 * bias_total
        traffic_fp32 = 4 * (tot_params + bias_total)
        arith = matvec_adds + scales + elem_total
        return {"per_matrix": per, "ternary_params": tot_params,
                "nnz": tot_nnz, "nnz_frac": tot_nnz / tot_params,
                "matvec_adds_per_token": matvec_adds,
                "row_scales_per_token": scales,
                "gathered_entries_per_token": gathered,
                "elementwise": elem,
                "total_arith_ops_token": arith,
                "dense_macs_token": dense_macs,
                "dense_flops_token": 2 * dense_macs,   # MAC = mult + add
                "ops_vs_dense_flops_frac": arith / (2 * dense_macs),
                "memory_traffic_bytes_packed": int(traffic_packed),
                "memory_traffic_bytes_fp32": int(traffic_fp32)}

    def byte_stats(self):
        """Deploy bytes (2 bits/param packed + fp16 per-row scale + fp16 biases)
        vs dense fp32 / fp16, computed from the ACTUAL arrays."""
        tern_params = sum(int(np.prod(self.shapes[k])) for k in MAT_NAMES)
        rows = sum(self.shapes[k][0] for k in MAT_NAMES)
        packed_bytes = sum(pack_ternary(
            (unpack_ternary(self.packed[k], self.shapes[k])
             if self.packed is not None else self.quantize_all()[k][0])
        ).nbytes for k in MAT_NAMES)
        scale_bytes = 2 * rows
        bias_bytes = 2 * sum(v.size for v in self.b.values())
        deploy = packed_bytes + scale_bytes + bias_bytes
        return {"ternary_params": tern_params, "scale_rows": rows,
                "packed_bytes": int(packed_bytes), "scale_bytes": scale_bytes,
                "bias_bytes_fp16": bias_bytes, "deploy_total_bytes": int(deploy),
                "fp32_total_bytes": 4 * (tern_params + sum(v.size for v in self.b.values())),
                "fp16_total_bytes": 2 * (tern_params + sum(v.size for v in self.b.values())),
                "bits_per_param_effective": deploy * 8 / tern_params}

    # ---------------- checkpoint I/O ----------------
    def save(self, path, step=None, extra_meta=None):
        step = self.step if step is None else step
        Q = self.quantize_all()
        arrs = {}
        for k in MAT_NAMES:
            arrs[k] = self.W[k]                       # latent fp32 (trainable)
            arrs["S_" + k] = pack_ternary(Q[k][0])    # deploy blob (2 bits/param)
            arrs["alpha_" + k] = Q[k][1]              # fp32 per-row scale
        for k in BIAS_NAMES:
            arrs[k] = self.b[k]
        meta = {"step": int(step), "d": self.d, "V": self.V,
                "delta_coef": self.delta_coef, "seed": self.seed,
                "quantize_forward": bool(self.quantize_forward)}
        if extra_meta:
            meta.update(extra_meta)
        arrs["meta_json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
        with open(path, "wb") as f:
            np.savez_compressed(f, **arrs)
        return meta

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["meta_json"].tobytes().decode())
            m = cls(d=meta["d"], V=meta["V"], delta_coef=meta["delta_coef"],
                    seed=meta.get("seed", 0))
            for k in MAT_NAMES:
                m.W[k] = z[k].astype(DTYPE)
            for k in BIAS_NAMES:
                m.b[k] = z[k].astype(DTYPE)
            m.packed = {k: z["S_" + k] for k in MAT_NAMES}
            m.alpha_saved = {k: z["alpha_" + k].astype(DTYPE) for k in MAT_NAMES}
            m.step = meta.get("step", 0)
            m.quantize_forward = bool(meta.get("quantize_forward", True))
            m.meta = meta
        return m
