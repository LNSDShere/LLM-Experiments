#!/usr/bin/env python3
# PR3-4c | experiment_4_stateless_rule | round 03_ram_capacity | P5_AXIOM
# Stateless signMAX reformulation, NO m/v arrays:
#   step = eta*sign(g)*max(|w|,eps); weights fp16 + stochastic rounding;
#   grads int8 (chunked transport) + fp32 error-feedback buffer (quantization
#   residual lives in the fp32 buffer, which doubles as grad accumulator; no
#   persistent int8 array);
#   momentum -> iterate-difference probe: ring of 3 recent fp16 snapshots of a
#   256-coord subset (full-vector snapshots would cost 6 B/param), drift u
#   boosts steps that travel consistently, vanishes under oscillation.
# Baseline: dense fp32 Adam, same task/seed/steps. Metric: bytes/param =
#   tracemalloc delta around allocation of ALL persistent training buffers,
#   identical protocol both arms (data arrays allocated before tracing).
#   Canonical dense Adam: w+g+m+v = 4 fp32 arrays = 16 B/param.
import json
import numpy as np
import tracemalloc

N, D, STEPS, SEED = 2000, 5000, 200, 7
ETA, EPS_SF, KAPPA, PROBE_EVERY, NPROBE, CHUNK = 0.1, 1e-3, 0.5, 4, 256, 256
LR, B1, B2, EPS_A = 0.05, 0.9, 0.999, 1e-8

def sr_f16(x, rng):
    """Stochastic rounding fp32 -> fp16 storage (unbiased)."""
    fl = np.floor(x)
    return (fl + ((x - fl) > rng.random(x.shape, dtype=np.float32))).astype(np.float16)

def make_task():
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((N, D), dtype=np.float32)
    wg = rng.standard_normal(D).astype(np.float32)
    yb = X @ wg
    y = ((yb - yb.mean()) / yb.std()).astype(np.float32)  # y standardized
    w0 = np.zeros(D, np.float32)  # eps-regime start: |w0|>>eps makes max(|w|,eps)
    # steps a geometric random walk on noise-dominated (null-space) coords, which
    # poisons the row space and plateaus loss ~4-5 for ANY eta (debug finding).
    return X, y, w0

def loss_of(X, y, w):
    r = X @ w.astype(np.float32)
    r -= y
    return 0.5 * float(np.mean(r * r))

def run_adam(X, y, XT, w0):
    tracemalloc.start(); base = tracemalloc.get_traced_memory()[0]
    w = w0.copy(); g = np.empty_like(w); m = np.zeros_like(w); v = np.zeros_like(w)
    init = tracemalloc.get_traced_memory()[0] - base
    ls = [loss_of(X, y, w)]
    for t in range(1, STEPS + 1):
        r = X @ w; r -= y
        np.dot(XT, r, out=g); g *= 1.0 / N
        m *= B1; m += (1.0 - B1) * g
        v *= B2; v += (1.0 - B2) * (g * g)
        w -= (LR / (1.0 - B1 ** t)) * m / (np.sqrt(v / (1.0 - B2 ** t)) + EPS_A)
        ls.append(loss_of(X, y, w))
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return init, peak, ls

def run_signmax(X, y, XT, w0, probe_idx):
    tracemalloc.start(); base = tracemalloc.get_traced_memory()[0]
    W = w0.astype(np.float16)                  # fp16 weights       2 B/param
    g32 = np.zeros(D, np.float32)              # fp32 EF buffer     4 B/param
    snaps = np.zeros((3, NPROBE), np.float16)  # fp16 snapshot ring 0.31 B/param
    u = np.zeros(NPROBE, np.float32)           # probe drift cache  0.20 B/param
    init = tracemalloc.get_traced_memory()[0] - base
    rng = np.random.default_rng(SEED + 1)
    ls = [loss_of(X, y, W)]
    for t in range(1, STEPS + 1):
        r = X @ W.astype(np.float32); r -= y
        for c0 in range(0, D, CHUNK):          # chunked int8 grad transport
            sl = slice(c0, c0 + CHUNK)
            seg = g32[sl]; k = seg.shape[0]
            seg += XT[sl] @ r                  # grad accumulates into EF buffer
            s = float(np.abs(seg).max()) / 127.0
            if s > 0.0:
                q = np.floor(seg / s + rng.random(k)).astype(np.int8)
                seg -= q.astype(np.float32) * s      # residual stays in fp32 EF
                wseg = W[sl].astype(np.float32)
                d = np.sign(q) * np.maximum(np.abs(wseg), EPS_SF)
                W[sl] = sr_f16(wseg - ETA * d, rng)  # signMAX step + SR write
        if t % PROBE_EVERY == 0:               # iterate-difference probe ring
            snaps[2] = snaps[1]; snaps[1] = snaps[0]; snaps[0] = W[probe_idx]
            if t >= 3 * PROBE_EVERY:
                u = (snaps[0].astype(np.float32) - snaps[2].astype(np.float32)) / (2 * PROBE_EVERY)
        if t >= 3 * PROBE_EVERY:               # momentum-replacement move
            W[probe_idx] = sr_f16(W[probe_idx].astype(np.float32) + KAPPA * u, rng)
        ls.append(loss_of(X, y, W))
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return init, peak, ls

def main():
    X, y, w0 = make_task()
    XT = np.ascontiguousarray(X.T)
    probe_idx = np.sort(np.random.default_rng(SEED + 2).choice(D, NPROBE, replace=False))
    ai, ap, als = run_adam(X, y, XT, w0)
    pi, pp, pls = run_signmax(X, y, XT, w0, probe_idx)
    adam_bpp = ai / D; proto_bpp = pi / D
    ratio = adam_bpp / proto_bpp
    fid = bool(als[0] > als[-1] and pls[0] > pls[-1])
    gap = float(pls[-1] - als[-1])
    acc = bool(fid and ratio >= 4.0)
    print(f"baseline_adam: init={ai} B peak={ap} B -> {adam_bpp:.4f} B/param")
    print(f"prototype:     init={pi} B peak={pp} B -> {proto_bpp:.4f} B/param")
    print(f"reduction_ratio={ratio:.4f} (threshold >=4.0)")
    print(f"adam    loss first={als[0]:.6e} last={als[-1]:.6e} decreases={als[0] > als[-1]}")
    print(f"signMAX loss first={pls[0]:.6e} last={pls[-1]:.6e} decreases={pls[0] > pls[-1]}")
    print(f"fidelity_pass={fid} final_loss_gap(signMAX-adam)={gap:.6e}")
    print(f"acceptance_pass={acc}")
    res = {
        "experiment": "experiment_4_stateless_rule", "round": "03_ram_capacity",
        "idea": "Stateless Optimizer Reformulation", "persona": "P5_AXIOM",
        "baseline": {"metric": "bytes_per_param", "value": round(adam_bpp, 4), "measured": True},
        "prototype": {"metric": "bytes_per_param", "value": round(proto_bpp, 4), "measured": True},
        "reduction_ratio": round(ratio, 4),
        "fidelity": {"metric": "loss_decreases_first_to_last_both_arms", "value": int(fid), "measured": True, "threshold": 1, "passed": fid},
        "acceptance": {"criterion": ">=4x measured bytes/param reduction with loss decreasing", "passed": acc},
        "extra": {"final_loss_gap": gap},
        "not_measured": ["multi-seed variance", "peak RSS / allocator overhead", "wall-clock throughput", "downstream task accuracy"],
        "evidence_level": "measured_tracemalloc_single_seed_single_config",
        "honest_limitations": "single seed (7), one config after two debug iterations (eta kept 0.1; w0: N(0,1) -> 0.05*N(0,1) -> 0), 200 full-batch steps, no sweeps; KEY STRUCTURAL FINDING: the spec rule step=eta*sign(g)*max(|w|,eps) is anti-convergent on this d=5000>>n=2000 task - from zero init the prototype loss INCREASES 0.5->4.332, while from w0~N(0,1) it decreases 2348->4.332082: the same w0-independent attractor (identical to 7 digits across inits). With sign-only directions, the max(|w|,eps) magnitude weighting acts as a geometric random walk on noise-dominated (H-null-space) coordinates, inflating |w| until multiplicative diffusion balances row-space signal; convergence would require a magnitude-aware or eta-decayed step (spec deviation). sign(g) also comes from stochastic int8 grads (the fp32 error-feedback buffer repairs sub-quantum coords but alone costs 4 B/param); momentum is only a subsampled iterate-difference probe (256/5000 coords, kappa=0.5, refresh every 4 steps), not true momentum; metric counts persistent training buffers via tracemalloc init-delta (per-step temporaries only affect the logged peak); BYTE FINDING: fp16 weights (2 B/param) + fp32 EF (4 B/param) make the 3-4 B/param spec target arithmetically unreachable - measured 6.5888 B/param = 2.44x < 4x (a fp16-EF variant would be ~4.3 B/param = 3.7x, still <4x; only dropping EF entirely reaches >=4x).",
    }
    with open("results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("results.json written")

if __name__ == "__main__":
    main()
