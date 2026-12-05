#!/usr/bin/env python3
# PR4-1b experiment_1_fused_step (P4_PACKRAT, round 04_serial_wall_clock): minimal-call fused recurrent
# GRU step. Baseline = naive per-token numpy loop (fresh temporaries); prototype = identical math with preallocated buffers, fused calls, 1-thread BLAS.
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np; import json
from time import perf_counter; from statistics import median; from collections import Counter

D, T, RUNS, WARMUP = 128, 4000, 5, 1
rng = np.random.default_rng(0)
X = rng.standard_normal((T, D))
def blk(s): return rng.standard_normal((D, D)) * s
W_ir, W_iz, W_in = blk(1.0 / D**0.5), blk(1.0 / D**0.5), blk(1.0 / D**0.5)
W_hr, W_hz, W_hn = blk(0.3 / D**0.5), blk(0.3 / D**0.5), blk(0.3 / D**0.5)
b_ir, b_iz, b_in, b_hr, b_hz, b_hn = (rng.standard_normal(D) * 0.05 for _ in range(6))

def base_step(x, h):  # 29 numpy dispatches/token; every op allocates a fresh temporary
    t0 = np.dot(W_ir, x); t1 = np.dot(W_hr, h)
    t2 = np.add(t0, t1); t3 = np.add(t2, b_ir); t4 = np.add(t3, b_hr)
    t5 = np.negative(t4); t6 = np.exp(t5); t7 = np.add(1.0, t6); r = np.reciprocal(t7)
    u0 = np.dot(W_iz, x); u1 = np.dot(W_hz, h)
    u2 = np.add(u0, u1); u3 = np.add(u2, b_iz); u4 = np.add(u3, b_hz)
    u5 = np.negative(u4); u6 = np.exp(u5); u7 = np.add(1.0, u6); z = np.reciprocal(u7)
    v0 = np.dot(W_in, x); v1 = np.add(v0, b_in); v2 = np.dot(W_hn, h); v3 = np.add(v2, b_hn)
    v4 = np.multiply(r, v3); v5 = np.add(v1, v4); n = np.tanh(v5)
    w0 = np.subtract(1.0, z); w1 = np.multiply(w0, n); w2 = np.multiply(z, h); return np.add(w1, w2)
# --- prototype: bias folded into augmented [W|b] gemv rows; all buffers preallocated once ---
Wx_aug = np.empty((3 * D, D + 1)); Wx_aug[:, :D] = np.vstack([W_ir, W_iz, W_in]); Wx_aug[:, D] = np.concatenate([b_ir, b_iz, b_in])
Wh_aug = np.empty((3 * D, D + 1)); Wh_aug[:, :D] = np.vstack([W_hr, W_hz, W_hn]); Wh_aug[:, D] = np.concatenate([b_hr, b_hz, b_hn])
XA = np.empty((T, D + 1)); XA[:, :D] = X; XA[:, D] = 1.0  # ones column pre-augmented outside timed loop
xg = np.empty(3 * D); xgV = xg.reshape(3, D); rp_zp = xgV[:2]; a_row = xgV[2]
hg = np.empty(3 * D); hgV = hg.reshape(3, D); c_row = hgV[2]
t2 = np.empty((2, D)); zc = np.empty(D); hz = np.empty(D)
h_aug = np.zeros(D + 1); h_aug[D] = 1.0; h = h_aug[:D]

def proto_step(xa):  # 13 dispatches/token: 2 fused gemv + 11 chained out= ufuncs
    np.dot(Wx_aug, xa, out=xg)                # [W_ir|b_ir; W_iz|b_iz; W_in|b_in] @ [x;1]
    np.dot(Wh_aug, h_aug, out=hg)             # [W_hr|b_hr; W_hz|b_hz; W_hn|b_hn] @ [h;1]
    np.add(rp_zp, hgV[:2], out=rp_zp)         # both gate pre-activations, one call
    np.exp(rp_zp, out=rp_zp)                  # sigmoid(x) = e^x/(1+e^x)
    np.add(1.0, rp_zp, out=t2)
    np.divide(rp_zp, t2, out=rp_zp)           # r = row0, z = row1
    np.multiply(rp_zp[0], c_row, out=c_row)   # r*(W_hn h + b_hn)
    np.add(a_row, c_row, out=a_row)           # n pre-activation
    np.tanh(a_row, out=a_row)                 # n
    np.subtract(1.0, rp_zp[1], out=zc)
    np.multiply(zc, a_row, out=zc)
    np.multiply(rp_zp[1], h, out=hz)
    np.add(zc, hz, out=h)                     # h' written back into h_aug

def run_base():
    hb = np.zeros(D)
    for t in range(T): hb = base_step(X[t], hb)
    return hb
def run_proto():
    h_aug[:D] = 0.0
    for t in range(T): proto_step(XA[t])
    return h_aug[:D].copy()
def timeit(fn, runs=RUNS):
    for _ in range(WARMUP): fn()
    ts = []
    for _ in range(runs):
        t0 = perf_counter(); fn(); ts.append(perf_counter() - t0)
    return median(ts), ts
def floor_time(fn, runs=5):  # min-of-5: least-noise estimate of the per-variant floor
    for _ in range(2): fn()
    ts = []
    for _ in range(runs):
        t0 = perf_counter(); fn(); ts.append(perf_counter() - t0)
    return min(ts)
def gemv_only():  # irreducible BLAS floor: 2 fused gemv/token
    h_aug[:D] = 0.0
    for t in range(T): np.dot(Wx_aug, XA[t], out=xg); np.dot(Wh_aug, h_aug, out=hg)

def elem_only():  # elementwise floor: 11 chained out= ufuncs/token
    for t in range(T):
        np.add(rp_zp, hgV[:2], out=rp_zp); np.exp(rp_zp, out=rp_zp); np.add(1.0, rp_zp, out=t2)
        np.divide(rp_zp, t2, out=rp_zp); np.multiply(rp_zp[0], c_row, out=c_row)
        np.add(a_row, c_row, out=a_row); np.tanh(a_row, out=a_row)
        np.subtract(1.0, rp_zp[1], out=zc); np.multiply(zc, a_row, out=zc)
        np.multiply(rp_zp[1], h, out=hz); np.add(zc, hz, out=h)
tb, tsb = timeit(run_base); tp, tsp = timeit(run_proto)
bps, pps, ratio = T / tb, T / tp, tb / tp
hb_f, hp_f = run_base(), run_proto()
err = float(np.max(np.abs(hb_f - hp_f))); ok_fin = bool(np.isfinite(hp_f).all())
tg, te = floor_time(gemv_only), floor_time(elem_only)
ceiling = tb / (tg + te)
# numpy-dispatch counting (monkey-patched, untimed, restored afterwards)
_names = ("dot", "add", "subtract", "multiply", "divide", "negative", "exp", "reciprocal", "tanh", "copyto")
_orig = {n: getattr(np, n) for n in _names}; _c = Counter()
def _wrap(n, f):
    def w(*a, **k): _c[n] += 1; return f(*a, **k)
    return w
for n in _names: setattr(np, n, _wrap(n, _orig[n]))
_c.clear(); base_step(X[0], np.zeros(D)); cb = sum(_c.values()); _c.clear()
h_aug[:D] = 0.0; proto_step(XA[0]); cp = sum(_c.values())
for n in _names: setattr(np, n, _orig[n])
ops_b = 6 * D * D + 23 * D          # 6 matvec MACs + elementwise (exp/tanh counted once per element)
ops_p = 6 * D * (D + 1) + 15 * D    # bias folded into gemv (+6d MACs), separate bias adds dropped (-8d)
year = 365.25 * 86400.0
print(f"numpy {np.__version__} | d={D} T={T} | median of {RUNS} runs (warmup {WARMUP}) | BLAS threads=1")
print(f"run times ms baseline/prototype: {[round(x * 1e3, 1) for x in tsb]} / {[round(x * 1e3, 1) for x in tsp]}")
print(f"baseline : {bps:11,.0f} tokens/s  {tb / T * 1e6:6.1f} us/token  {cb} numpy calls/token  {ops_b} analytic ops/token")
print(f"prototype: {pps:11,.0f} tokens/s  {tp / T * 1e6:6.1f} us/token  {cp} numpy calls/token  {ops_p} analytic ops/token")
print(f"analytic ops: MACs identical (6d^2); bias-fold moves +6d MACs into gemv, drops 8d separate adds ({ops_p - ops_b:+d} ops)")
print(f"floors (min-of-5): gemv {tg / T * 1e6:.1f} + elementwise {te / T * 1e6:.1f} = {(tg + te) / T * 1e6:.1f} us/token")
print(f"reduction_ratio = {ratio:.3f}x   acceptance >=5x tokens/sec: {'PASS' if ratio >= 5 else 'FAIL'}")
print(f"fidelity max|diff| final state = {err:.3e} (threshold 1e-8) -> {'PASS' if err <= 1e-8 else 'FAIL'}; finite={ok_fin}")
print(f"amdhahl ceiling estimate (baseline / (gemv+elementwise floors)) = {ceiling:.2f}x")
print("analytical estimate: years to train a 1e25-FLOP frontier run on a 5e9-FLOP/s Pentium")
for cut in (1e-2, 1e-4, 1e-6, 1e-8):
    print(f"  constant-factor cut {cut:g}: {1e25 * cut / 5e9 / year:,.1f} years")
res = {
    "experiment": "experiment_1_fused_step", "round": "04_serial_wall_clock",
    "idea": "Minimal-call Fused Recurrent Step", "persona": "P4_PACKRAT",
    "baseline": {"metric": "tokens_per_sec", "value": round(bps, 2), "measured": True},
    "prototype": {"metric": "tokens_per_sec", "value": round(pps, 2), "measured": True},
    "reduction_ratio": round(ratio, 4),
    "fidelity": {"metric": "max_abs_diff_final_state", "value": err, "measured": True, "threshold": 1e-08, "passed": bool(err <= 1e-8)},
    "acceptance": {"criterion": ">=5x tokens/sec at identical ops/token", "passed": bool(ratio >= 5)},
    "extra": {"calls_per_token_baseline": cb, "calls_per_token_prototype": cp, "amdhahl_ceiling_estimate": round(ceiling, 3),
              "ops_per_token_baseline": ops_b, "ops_per_token_prototype": ops_p,
              "us_per_token_baseline": round(tb / T * 1e6, 2), "us_per_token_prototype": round(tp / T * 1e6, 2),
              "runs": RUNS, "d": D, "T": T, "blas_threads": 1},
    "not_measured": ["C-compiled kernel variant", "multithreaded BLAS", "other hosts/BLAS libraries", "backward/training pass", "inter-host variance"],
    "evidence_level": "measured_single_machine_numpy_1thread_median_of_5_plus_microbench_floor",
    "honest_limitations": ("Constant-factor mechanism only: fused bias-folded gemv + chained out= ufuncs cut numpy dispatches 29 -> 13 per token "
        "(fresh temporaries eliminated); the dgemv math is the irreducible floor (measured Amdahl ceiling approx %.2fx) so >=5x is unreachable in "
        "eager numpy - a C/CFFI kernel would amplify the same idea. Literal '<=4 numpy API calls/token' is not expressible in eager numpy (sigmoid "
        "alone needs >=3 ufunc dispatches); implemented as 2 fused gemv + 11 chained out= ufuncs. Bias folding changes summation association at ulp "
        "level (measured final diff %.1e, well under 1e-8). sigmoid via e^x/(1+e^x) overflows for pre-activations above ~709 (safe at these scales). "
        "Inputs pre-augmented with a ones column outside the timed loop.") % (round(ceiling, 2), err),
}
with open("results.json", "w") as f: json.dump(res, f, indent=2)
print("results.json written")
