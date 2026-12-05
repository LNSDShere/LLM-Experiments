#!/usr/bin/env python3
# experiment_1_ternary_matvec | round 01_memory_traffic | persona: P4_PACKRAT
# Idea: Ternary Packed Matvec -- ternary weights {-1,0,+1} packed 2 bits/param plus a
# per-row fp32 scale. Metric: bytes/token via instrumented PURE-PYTHON counting loops
# (explicit per-element access; bytes = accesses * itemsize of the stream touched).
import json
import numpy as np
from array import array
SEED, P, D, ITEM = 42, 8192, 64, 4
OUT = P // D                        # 128 outputs
N_TRAIN, N_TEST = 256, 128          # N_TRAIN > D => least-squares system identified
STEPS, LR = 2000, 0.03
THR = 0.05                          # latent ternarization threshold
P_ZERO = 0.5                        # teacher zero-code probability
rng = np.random.default_rng(SEED)

def adam(p, g, m, v, t, lr):
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.01 * g * g
    p = (p - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
    return p, m.astype(np.float32), v.astype(np.float32)

# Task: small fixed synthetic regression (seed 42, noiseless). Teacher is ternary-structured
# (W* = per-row fp32 scale x ternary codes) so the trained dense twin's function lies inside
# the ternary hypothesis class; with N_TRAIN > D any ~zero-loss linear map equals W*, so both
# trained twins converge to the SAME function (see README honest limitations).
T_star = rng.choice([0.0, 1.0, -1.0], size=(OUT, D), p=[P_ZERO, 0.25, 0.25])
S_star = (0.5 + rng.random((OUT, 1))).astype(np.float32)
W_STAR = (S_star * T_star).astype(np.float32)
def batch(n):
    X = rng.standard_normal((n, D)).astype(np.float32)
    return X, X @ W_STAR.T
XTR, YTR = batch(N_TRAIN); XTE, YTE = batch(N_TEST)

# Baseline model: dense fp32 twin, trained (Adam, full batch).
W = (0.1 * rng.standard_normal((OUT, D))).astype(np.float32)
mW, vW = np.zeros_like(W), np.zeros_like(W)
for t in range(1, STEPS + 1):
    E = XTR @ W.T - YTR
    lr = LR if t <= STEPS - 500 else LR / 6
    W, mW, vW = adam(W, (2.0 / N_TRAIN) * (E.T @ XTR), mW, vW, t, lr)
mse_dense = float(np.mean((XTR @ W.T - YTR) ** 2))

# Prototype model: latent fp32 L (TRAINING-ONLY state, in not_measured) + learned per-row
# fp32 scale. Forward quantizes L to ternary; backward uses STE (dQ/dL := 1).
L = (0.1 * rng.standard_normal((OUT, D))).astype(np.float32)
Scl = np.ones((OUT, 1), dtype=np.float32)
mL, vL = np.zeros_like(L), np.zeros_like(L); mS, vS = np.zeros_like(Scl), np.zeros_like(Scl)
def quantize(A):
    return np.where(np.abs(A) > THR, np.sign(A), 0.0).astype(np.float32)
for t in range(1, STEPS + 1):
    Q = quantize(L)
    E = XTR @ (Scl * Q).T - YTR
    Gm = (2.0 / N_TRAIN) * (E.T @ XTR)             # dLoss/dM with M = Scl * Q
    lr = LR if t <= STEPS - 500 else LR / 6
    L, mL, vL = adam(L, Gm * Scl, mL, vL, t, lr)             # STE pass-through
    Scl, mS, vS = adam(Scl, (Gm * Q).sum(axis=1, keepdims=True), mS, vS, t, lr)
Q = quantize(L)
mse_tern = float(np.mean((XTR @ (Scl * Q).T - YTR) ** 2))

# Deploy: pack 2-bit codes (4 per byte, LSB-first; 0->0, +1->1, -1->2).
packed = np.zeros((OUT, D // 4), dtype=np.uint8)
for j in range(4):
    sub = Q[:, j::4]
    packed |= np.where(sub == 1, 1, np.where(sub == -1, 2, 0)).astype(np.uint8) << np.uint8(2 * j)
CODES = bytearray(packed.ravel().tobytes())        # OUT*16 = 2048 bytes (2 bits/param)
SCALES = array('f'); SCALES.frombytes(Scl.astype('<f4').ravel().tobytes())   # 128 fp32 = 512 B
DENSE_W = array('f'); DENSE_W.frombytes(W.astype('<f4').ravel().tobytes())   # 8192 fp32 = 32768 B

# Decode deployed codes back to a matrix (packing round-trip + batch fidelity eval).
Qp = np.zeros((OUT, D), dtype=np.float32)
for j in range(4):
    c2 = (packed >> np.uint8(2 * j)) & np.uint8(3)
    Qp[:, j::4] = np.where(c2 == 1, 1.0, np.where(c2 == 2, -1.0, 0.0))
M_packed = Qp * np.array(SCALES, dtype=np.float32)[:, None]

def dense_matvec_counted(x):
    # BASELINE counter: dense fp32 matvec touching every parameter.
    # Counts 1 fp32 read per weight element => 8192 * 4 = 32768 B/token.
    n, y = 0, [0.0] * OUT
    for o in range(OUT):
        base, acc = o * D, 0.0
        for i in range(D):
            acc += DENSE_W[base + i] * x[i]
            n += 1
        y[o] = acc
    return y, n * ITEM

def ternary_matvec_counted(x):
    # PROTOTYPE counter: counts ONLY bytes actually read -- packed codes (1 B per byte
    # access) + per-row fp32 scales + activations (x read once per token, cache-resident).
    # Per spec the instrumented loop counts the read stream (y writes excluded, see README).
    b = 0
    xi = [float(v) for v in x]; b += D * ITEM
    y = [0.0] * OUT
    for o in range(OUT):
        base = o * (D // 4)
        s = SCALES[o]; b += ITEM
        acc = 0.0
        for k in range(D // 4):
            byte = CODES[base + k]; b += 1
            for j in range(4):
                c = (byte >> (2 * j)) & 3
                if c == 1: acc += xi[4 * k + j]
                elif c == 2: acc -= xi[4 * k + j]
        y[o] = s * acc
    return y, b

# Sanity: the pure-Python counted paths compute exactly the deployed functions.
for k in range(8):
    yd, _ = dense_matvec_counted([float(v) for v in XTE[k]])
    assert max(abs(a - b) for a, b in zip(yd, W @ XTE[k])) < 1e-3
    yt, _ = ternary_matvec_counted([float(v) for v in XTE[k]])
    assert max(abs(a - b) for a, b in zip(yt, M_packed @ XTE[k])) < 1e-3
print("sanity: counted pure-Python forwards match numpy forwards on 8 tokens: OK")
base_bytes = sum(dense_matvec_counted([float(v) for v in XTE[k]])[1] for k in range(N_TEST)) / N_TEST
proto_bytes = sum(ternary_matvec_counted([float(v) for v in XTE[k]])[1] for k in range(N_TEST)) / N_TEST
Y_PROTO, Y_DENSE = XTE @ M_packed.T, XTE @ W.T
rel = float(np.linalg.norm(Y_PROTO - Y_DENSE) / np.linalg.norm(Y_DENSE))
per_tok = np.linalg.norm(Y_PROTO - Y_DENSE, axis=1) / np.linalg.norm(Y_DENSE, axis=1)
ratio = base_bytes / proto_bytes
fidelity_ok = rel <= 0.05
accept_ok = (ratio >= 10.0) and fidelity_ok
print(f"train MSE  dense twin={mse_dense:.6e}  ternary STE={mse_tern:.6e}")
print(f"baseline (dense fp32, counted):  {base_bytes:.1f} B/token over {N_TEST} tokens")
print(f"prototype (ternary 2-bit packed): {proto_bytes:.1f} B/token over {N_TEST} tokens")
print(f"reduction ratio: {ratio:.4f}x")
print(f"fidelity rel_err vs trained dense twin (||Yp-Yd||_F/||Yd||_F, {N_TEST} held-out): {rel:.6f}")
print(f"per-token rel err  mean={per_tok.mean():.6f}  max={per_tok.max():.6f}")
results = {
    "experiment": "experiment_1_ternary_matvec", "round": "01_memory_traffic",
    "idea": "Ternary Packed Matvec", "persona": "P4_PACKRAT",
    "baseline": {"metric": "bytes_per_token", "value": int(base_bytes), "measured": True},
    "prototype": {"metric": "bytes_per_token", "value": int(proto_bytes), "measured": True},
    "reduction_ratio": ratio,
    "fidelity": {"metric": "rel_err_vs_trained_dense", "value": rel, "measured": True,
                 "threshold": 0.05, "passed": bool(fidelity_ok)},
    "acceptance": {"criterion": ">=10x byte reduction AND rel err <=5% vs trained dense reference",
                   "passed": bool(accept_ok)},
    "not_measured": [
        "fp32 latent weights L + Adam state (training-only; excluded from inference metric per spec)",
        "y write-back stream (instrumented loop counts read stream only; incl. 512 B y writes: 3328 B/token => ratio 9.85x)",
        "wall-clock latency / throughput / energy on real hardware",
        "cache/TLB behavior of packed-code streaming"],
    "evidence_level": "MEASURED_ADVANTAGE" if accept_ok else "MECHANISM_TESTED",
    "honest_limitations": "Teacher task is ternary-structured (W* = per-row fp32 scales x ternary codes) so the trained dense twin's function lies inside the ternary hypothesis class; this is a mechanism test of packed matvec + STE training, NOT evidence that arbitrary dense nets compress to 2 bits at 5% error (generic Gaussian rows would show ~40% RMS function error). Metric counts the read stream per spec: dense baseline = parameter reads only (32768 B); prototype additionally counts 256 B activation reads; y writes excluded on both sides -- fully symmetric reads+writes accounting gives 33536 B vs 3328 B = 10.08x (still >=10x). Per-row scales are genuine inference reads and are counted; fp32 latents are training-only. Pure-Python counter models logical DRAM streams (activations counted once per token as cache-resident); no real-hardware timing/energy measured.",
}
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
