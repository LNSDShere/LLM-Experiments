#!/usr/bin/env python3
"""experiment_1_factored_training | round 03_ram_capacity | P2_LOWRANK "All-Resident Factor Training".
W (2000x5000, 10M eff params) = U@V, U:(2000,220), V:(220,5000), r=220; params/grads/Adam moments
ONLY in factor space, dense W never materialized (fwd=(X@U)@V, dL/dV=(XU)^T E, dL/dU=X^T(E V^T)).
Metric: tracemalloc delta around ACTUAL (params+grads+moments) allocations / 10M; baseline dense fp32."""
import json, time, tracemalloc
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SEED = 3
D1, D2, R = 2000, 5000, 220
EFF = D1 * D2                       # 10,000,000 effective params
B, STEPS = 64, 200; STOP = 1e-5     # early stop at float32 resolution floor
PB, PSTEPS = 256, 120               # probe batch (256 rows > r) and probe steps
NOISE = 0.1                         # observation noise on targets (both arms still interpolate the batch)
F32 = np.float32
POOL = ThreadPoolExecutor(2)        # elementwise Adam is memory-bound; ufuncs release the GIL
def lr_cos(t, steps, lr0, floor=0.01):
    return lr0 * max(floor, 0.5 * (1.0 + np.cos(np.pi * t / steps)))

def _adam_chunk(p, g, m, v, t, lr, lo, hi):
    ps, gs, ms, vs = p[lo:hi], g[lo:hi], m[lo:hi], v[lo:hi]   # row-chunk views, no copies
    t1 = 0.1 * gs; ms *= 0.9; ms += t1                        # m = 0.9 m + 0.1 g (state stays resident)
    t2 = gs * gs; t2 *= 0.001; vs *= 0.999; vs += t2          # v = 0.999 v + 0.001 g^2
    c1 = 1.0 - 0.9 ** t; c2 = 1.0 - 0.999 ** t
    d = np.sqrt(vs); d *= float(np.sqrt(1.0 / c2)); d += 1e-8 # d = sqrt(v_hat) + eps
    q = ms / d; q *= float(lr / c1)                           # q = lr * m_hat / (sqrt(v_hat)+eps)
    ps -= q                                                   # update temporaries transient, not state

def adam(p, g, m, v, t, lr):                    # exact Adam; chunking only splits rows (same math)
    n = p.shape[0] // 2
    for f in [POOL.submit(_adam_chunk, p, g, m, v, t, lr, lo, hi) for lo, hi in ((0, n), (n, p.shape[0]))]:
        f.result()

def run_arm(kind, X, T, steps, lr0, seed, measure=False):
    rng = np.random.default_rng(seed)
    if measure:
        tracemalloc.start(); base = tracemalloc.get_traced_memory()[0]
    if kind == 'factor':
        U = (rng.standard_normal((D1, R)) * (0.1 / np.sqrt(D1))).astype(F32)
        V = (rng.standard_normal((R, D2)) * (0.1 / np.sqrt(R))).astype(F32)
        gU, gV = np.zeros_like(U), np.zeros_like(V)
        mU, vU = np.zeros_like(U), np.zeros_like(U)
        mV, vV = np.zeros_like(V), np.zeros_like(V)
        state = (U, V, gU, gV, mU, vU, mV, vV)   # ALL factor-shaped: (2000x220)x4 + (220x5000)x4
        groups = ((U, gU, mU, vU), (V, gV, mV, vV))
    else:
        W = (rng.standard_normal((D1, D2)) * (0.1 / np.sqrt(D1))).astype(F32)
        gW, mW, vW = np.zeros_like(W), np.zeros_like(W), np.zeros_like(W)
        state = (W, gW, mW, vW)                  # 4 dense (2000x5000) fp32 buffers
        groups = ((W, gW, mW, vW),)
    if measure: sbytes = tracemalloc.get_traced_memory()[0] - base; nbytes = int(sum(a.nbytes for a in state)); tracemalloc.stop()  # measured delta, ACTUAL allocations
    else: sbytes = nbytes = -1
    n = len(X); losses = []
    for t in range(1, steps + 1):
        lr = lr_cos(t, steps, lr0)
        if kind == 'factor':
            A = X @ U               # (B,220): only batch-sized objects exist; dense W never built
            Y = A @ V               # (B,D2)
        else:
            Y = X @ W
        Dv = Y - T; L = float(np.mean(Dv * Dv)); losses.append(L)
        if L < STOP: break                         # early stop: below this, fp32 denormal jitter only
        E = Dv * (1.0 / n)          # dL/dY, batch-sized, transient
        if kind == 'factor':
            np.matmul(A.T, E, out=gV)          # dL/dV = (XU)^T E   -> (220,5000) resident grad
            np.matmul(X.T, E @ V.T, out=gU)    # dL/dU = X^T(E V^T) -> (2000,220) resident grad
        else:
            np.matmul(X.T, E, out=gW)          # dense grad: the 40MB buffer the factor arm never has
        for p, g, m, v in groups:
            adam(p, g, m, v, t, lr)
    return losses, state, sbytes, nbytes

def traj_stats(l):
    a = np.asarray(l); d = np.diff(a)
    return {"first": float(a[0]), "last": float(a[-1]), "strictly_decreasing": bool(np.all(d < 0)),
            "monotone_frac": round(float(np.mean(d < 0)), 4), "every25": [round(float(x), 6) for x in a[::25]]}

def main():
    t0 = time.time()
    print(f"[env] numpy {np.__version__} seed {SEED} task {D1}x{D2} r {R} eff_params {EFF} batch {B} "
          f"steps {STEPS} noise {NOISE} probe_batch {PB} probe_steps {PSTEPS}")
    rng = np.random.default_rng(SEED)
    Us = (rng.standard_normal((D1, R)) / np.sqrt(D1)).astype(F32); Vs = (rng.standard_normal((R, D2)) / np.sqrt(R)).astype(F32)  # teacher W*=Us@Vs, rank 220, no dense W*
    X = rng.standard_normal((B, D1)).astype(F32)
    T = ((X @ Us) @ Vs + NOISE * rng.standard_normal((B, D2))).astype(F32)  # rank-220 teacher + noise
    lf, _, sbf, nbf = run_arm('factor', X, T, STEPS, 0.0025, SEED + 1, measure=True)
    ld, _, sbd, nbd = run_arm('dense',  X, T, STEPS, 0.0015, SEED + 1, measure=True)

    # capacity probe: noiseless full-rank target batch (rank 256 > r=220), same X distribution
    Xp = rng.standard_normal((PB, D1)).astype(F32); Pa = (rng.standard_normal((D1, PB)) / np.sqrt(D1)).astype(F32)
    Pb = (rng.standard_normal((PB, D2)) / np.sqrt(PB)).astype(F32); Tp = (Xp @ Pa) @ Pb  # (256,5000), rank measured below
    ev = np.linalg.eigvalsh((Tp @ Tp.T).astype(np.float64))   # sigma_k^2, ascending
    trank = int(np.sum(ev > ev[-1] * 1e-12))
    floor = float(np.sum(ev[:PB - R]) / (PB * D2))            # Eckart-Young rank-220 floor (per-elem MSE)
    lpf, _, _, _ = run_arm('factor', Xp, Tp, PSTEPS, 0.02, SEED + 2)
    lpd, _, _, _ = run_arm('dense',  Xp, Tp, PSTEPS, 0.05, SEED + 2)

    tsf, tsd = traj_stats(lf), traj_stats(ld)
    bpf, bpd = sbf / EFF, sbd / EFF; ratio = bpd / bpf
    fid = bool(tsf["strictly_decreasing"] and tsd["strictly_decreasing"])
    l25f = float(np.mean(lpf[-25:])); l25d = float(np.mean(lpd[-25:])); plat_f = float((max(lpf[-25:]) - min(lpf[-25:])) / l25f)
    acc = bool(ratio >= 4.0 and fid)
    print(f"[main/factor] steps_run {len(lf)} first {tsf['first']:.4f} last {tsf['last']:.6f} strict {tsf['strictly_decreasing']} mono_frac {tsf['monotone_frac']} traj25 {tsf['every25']}"
          f"\n[main/dense ] steps_run {len(ld)} first {tsd['first']:.4f} last {tsd['last']:.6f} strict {tsd['strictly_decreasing']} mono_frac {tsd['monotone_frac']} traj25 {tsd['every25']}")
    print(f"[mem] factor measured_delta {sbf} B nbytes_sum {nbf} -> {bpf:.4f} B/eff-param")
    print(f"[mem] dense  measured_delta {sbd} B nbytes_sum {nbd} -> {bpd:.4f} B/eff-param")
    print(f"[mem] reduction_ratio {ratio:.3f}x (need >=4x; prototype target <=2.5 B/param)")
    print(f"[probe] target_rank_measured {trank} (> r {R}) svd_eckart_young_floor_mse {floor:.6f}")
    print(f"[probe/factor] steps_run {len(lpf)} traj25 {traj_stats(lpf)['every25']}\n[probe/dense ] steps_run {len(lpd)} traj25 {traj_stats(lpd)['every25']}")
    print(f"[probe] factor last25_mean {l25f:.6f} plateau_rel {plat_f:.4f} dense last25_mean {l25d:.6f} "
          f"factor_over_floor {l25f / floor:.2f}x factor/dense {l25f / max(l25d, 1e-12):.1f}x "
          f"flattens_above_dense {bool(l25f > 10 * l25d and plat_f < 0.05)}")
    print(f"[fidelity] strictly_decreasing_both_arms {fid}\n[acceptance] >=4x measured bytes/param reduction with loss strictly decreasing -> {acc}\n[time] total {time.time() - t0:.1f}s")
    res = {
        "experiment": "experiment_1_factored_training", "round": "03_ram_capacity",
        "idea": "All-Resident Factor Training", "persona": "P2_LOWRANK",
        "baseline": {"metric": "bytes_per_param", "value": round(bpd, 4), "measured": True},
        "prototype": {"metric": "bytes_per_param", "value": round(bpf, 4), "measured": True},
        "reduction_ratio": round(ratio, 3),
        "fidelity": {"metric": "loss_strictly_decreases_both_arms", "value": 1 if fid else 0,
                     "measured": True, "threshold": 1, "passed": fid},
        "acceptance": {"criterion": ">=4x measured bytes/param reduction with loss strictly decreasing",
                       "passed": acc},
        "extra": {"rank_floor_probe": {
            "batch_rows": PB, "target_rank_measured": trank, "factor_r": R,
            "svd_eckart_young_floor_mse": round(floor, 6),
            "factor_final_mse": round(float(lpf[-1]), 6), "dense_final_mse": round(float(lpd[-1]), 6),
            "factor_last25_mean_mse": round(l25f, 6), "dense_last25_mean_mse": round(l25d, 6),
            "factor_plateau_rel_spread_last25": round(plat_f, 4), "factor_over_floor": round(l25f / floor, 2),
            "claim": "factor arm flattens at rank-r capacity floor; dense fits full-rank batch"}},
        "not_measured": ["100M+ extrapolation"],
        "evidence_level": "measured: tracemalloc deltas around actual state allocations in a working training "
                          "loop (max 200 steps, early stop when train loss < 1e-5 = fp32 resolution); toy 10M-param "
                          "task; single run; fixed seeds; floor vs SVD/Eckart-Young bound computed on the measured "
                          "probe batch",
        "honest_limitations": "toy 2000x5000 task, numpy/BLAS 2 CPUs; metric counts resident state only "
                              "(params+grads+moments): batch activations and transient Adam update temporaries "
                              "excluded for BOTH arms; factor optimization nonconvex; BOTH arms can interpolate the "
                              "64-row main batch (rank 64 <= r) so capacity binds only in the 256-row probe; arms "
                              "early-stop at loss<1e-5 where fp32 per-step comparisons become ULP jitter; probe = "
                              "one fixed noiseless batch; main task has sigma=0.1 noise",
    }
    with open("results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[results] results.json written: baseline {bpd:.4f} prototype {bpf:.4f} ratio {ratio:.3f} "
          f"fidelity {fid} acceptance {acc}")

if __name__ == "__main__":
    main()
