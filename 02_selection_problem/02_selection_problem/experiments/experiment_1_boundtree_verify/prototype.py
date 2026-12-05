#!/usr/bin/env python3
"""experiment_1_boundtree_verify | 02_selection_problem | P2_LOWRANK: Certified Block-Bound Prune + Exact Verify.
Metric: executed ops per top-k selection (mult/add/cmp each=1, sqrt=1), k=1% of N. Baseline: dense scoring all N units.
Fidelity: recall vs dense exact top-k >= 0.99 at every N. Data (seeded SEED): directions ~ uniform sphere S^{D-1}
(Gaussian, L2-normalized); norms ~ Zipf(alpha=1) rank law ||x_i|| = 1/r_i, ranks {1..N}; SETUP sorts units by
descending norm (norm-ordered block index -- assigning ranks by seeded permutation then argsorting gives the same
joint law since directions are i.i.d. exchangeable, but keeps block bounds discriminating: B_j ~ 1/(64j)).
Soundness (Cauchy-Schwarz): max_{i in block j} q.x_i <= B_j*||q|| with B_j = max_{i in j}||x_i|| (setup, amortized);
a block is pruned iff B_j*||q|| <= T, the running k-th-best heap threshold (T never decreases during the scan), so no
true top-k unit can be pruned => recall = 1.0 by construction; verified empirically vs brute force at every N.
"""
import heapq, json, math, time
import numpy as np

D, B, SEED, QPER = 64, 64, 20240, 5
NS = [1000, 10000, 100000, 1000000]

class Ops:  # explicit op counters: mult/add/cmp each = 1
    def __init__(self): self.mult = self.add = self.cmp = self.sqrt = 0
    def dots(self, n): self.mult += n * D; self.add += n * (D - 1)      # n dot products of dim D
    def qnorm(self): self.mult += D; self.add += D - 1; self.sqrt += 1  # ||q|| once
    def heap(self, k): self.cmp += math.ceil(math.log2(k + 1))          # sift cmps per accepted push
    def total(self): return self.mult + self.add + self.cmp + self.sqrt

def build(N):
    """SETUP (amortized + labeled, NOT counted per selection): data, block bounds B_j, descending-bound order."""
    rng = np.random.default_rng(SEED)
    norms = 1.0 / np.arange(1, N + 1, dtype=np.float64)     # Zipf(alpha=1) rank-law norms, norm-ordered
    nb = -(-N // B)
    Xp = np.zeros((nb * B, D), np.float32); X2 = Xp.reshape(nb * B, D)[:N]
    for lo in range(0, N, 1 << 18):                         # chunked generation (memory bound)
        hi = min(lo + (1 << 18), N)
        G = rng.standard_normal((hi - lo, D), dtype=np.float32)
        G /= np.linalg.norm(G, axis=1, keepdims=True)       # uniform-sphere directions
        X2[lo:hi] = G * norms[lo:hi, None].astype(np.float32)
    Xb = Xp.reshape(nb, B, D)
    nreal = np.minimum(np.arange(1, nb + 1) * B, N) - np.arange(nb) * B
    bounds = np.empty(nb, np.float64)                       # B_j = max_i||x_i||, float64 => sound
    for lo in range(0, nb, 1024):
        hi = min(lo + 1024, nb)
        bounds[lo:hi] = np.linalg.norm(Xb[lo:hi].astype(np.float64), axis=2).max(axis=1)
    return Xb, nreal, bounds, np.argsort(-bounds, kind="stable")  # scan order: bound descending

def select(Xb, nreal, bounds, order, q, k):
    """One selection -> (active set, ops, opened blocks, opened units)."""
    ops = Ops(); ops.qnorm()                                # (1) q = ||x|| once, O(d)
    qn = float(np.linalg.norm(q))
    heap, thr, ob, ou = [], -math.inf, 0, 0
    for bi in order:                                        # (2) full O(N/b) bound pass
        ops.mult += 1; ops.cmp += 1                         # B_j*qn eval + prune test
        if len(heap) == k and bounds[bi] * qn <= thr:
            continue                                        # SOUND prune (Cauchy-Schwarz)
        ob += 1; m = int(nreal[bi]); ou += m
        ops.dots(m)                                         # (3) exact-score ONLY units in opened blocks
        sc = Xb[bi, :m].astype(np.float64) @ q
        for i in range(m):                                  # (4) global top-k heap
            ops.cmp += 1                                    # push decision: score vs threshold
            s = float(sc[i])
            if len(heap) < k:
                heapq.heappush(heap, (s, int(bi) * B + i)); ops.heap(k)
            elif s > thr:
                heapq.heappushpop(heap, (s, int(bi) * B + i)); ops.heap(k)
            if len(heap) == k: thr = heap[0][0]
    return set(g for _, g in heap), ops, ob, ou

def dense_topk(Xb, N, q, k, ops):
    """BASELINE: dense scoring of ALL N units + O(N) top-k selection."""
    ops.dots(N); ops.cmp += N                               # N dots (N*D mults) + argpartition ~O(N) cmps
    X2 = Xb.reshape(-1, D)[:N]; sc = np.empty(N, np.float64)
    for lo in range(0, N, 1 << 16):                         # chunked float64 exact scoring
        hi = min(lo + (1 << 16), N)
        sc[lo:hi] = X2[lo:hi].astype(np.float64) @ q
    return set(np.argpartition(-sc, k - 1)[:k].tolist())

def main():
    t0 = time.time(); per_N, rec_min = {}, {}
    for N in NS:
        k = max(1, N // 100)
        Xb, nreal, bounds, order = build(N)
        rq = np.random.default_rng(SEED + 1)
        P, Bs, OB, OU, WT, RC = [], [], [], [], [], []
        for _ in range(QPER):
            q = rq.standard_normal(D); q /= np.linalg.norm(q)
            t = time.perf_counter()
            act, ops, ob, ou = select(Xb, nreal, bounds, order, q, k)
            WT.append(time.perf_counter() - t)
            bo = Ops(); ref = dense_topk(Xb, N, q, k, bo)   # brute-force reference == dense baseline
            P.append(ops.total()); Bs.append(bo.total()); OB.append(ob)
            OU.append(ou); RC.append(len(act & ref) / k)
        pm, bm = float(np.mean(P)), float(np.mean(Bs))
        per_N[N] = {"baseline": bm, "prototype": pm, "ratio": bm / pm,
                    "opened_blocks": float(np.mean(OB)), "opened_units": float(np.mean(OU)),
                    "wall_s": float(np.mean(WT)), "recall_min": float(np.min(RC))}
        rec_min[N] = per_N[N]["recall_min"]; r = per_N[N]
        print(f"N={N:>8} k={k:>6} | baseline={r['baseline']:.4e} proto={r['prototype']:.4e} ratio={r['ratio']:.2f}x | "
              f"opened={r['opened_blocks']:.0f} blocks/{r['opened_units']:.0f} units | recall_min={r['recall_min']:.4f} "
              f"| wall={r['wall_s']*1e3:.1f} ms/selection", flush=True)
    slope = float(np.polyfit(np.log10([float(n) for n in NS]),
                             np.log10([per_N[n]["prototype"] for n in NS]), 1)[0])
    b1, p1 = per_N[1000000]["baseline"], per_N[1000000]["prototype"]
    minr = float(min(rec_min.values())); ok = bool(slope < 1.1 and minr >= 0.99)
    res = {
        "experiment": "experiment_1_boundtree_verify", "round": "02_selection_problem",
        "idea": "Certified Block-Bound Prune + Exact Verify", "persona": "P2_LOWRANK",
        "baseline": {"metric": "ops_per_selection_at_1e6", "value": b1, "measured": True},
        "prototype": {"metric": "ops_per_selection_at_1e6", "value": p1, "measured": True},
        "reduction_ratio": b1 / p1,
        "fidelity": {"metric": "min_recall_over_N", "value": minr, "measured": True,
                     "threshold": 0.99, "passed": bool(minr >= 0.99)},
        "acceptance": {"criterion": "slope < 1.1 AND recall >= 0.99 at every N", "passed": ok},
        "extra": {"slope": slope,
                  "ops_by_N": {str(n): {"baseline": per_N[n]["baseline"], "prototype": per_N[n]["prototype"],
                                        "ratio": per_N[n]["ratio"], "opened_blocks": per_N[n]["opened_blocks"],
                                        "opened_units": per_N[n]["opened_units"],
                                        "wall_s_per_selection": per_N[n]["wall_s"]} for n in NS},
                  "recall_by_N": {str(n): rec_min[n] for n in NS}},
        "not_measured": ["wall-clock scaling beyond N=1e6", "setup/data-generation cost (amortized + labeled, excluded from per-selection ops)",
                         "hardware cache/memory-bandwidth effects and SIMD width", "multi-query batch amortization of q-norm and heap",
                         "op counters are algorithm-granularity instrumentation on numpy execution, not hardware perf-counter events"],
        "evidence_level": "measured_single_run_seeded: 1 seeded run (SEED=20240), 5 queries per N, block-open pattern executed and observed at runtime, ops counted at algorithm granularity (mult/add/cmp each=1), recall vs exact dense top-k at every N",
        "honest_limitations": "Norm-only bounds: under uniform-norm adversarial data all B_j are equal, the bound can never beat an informed threshold, every block opens and the prune is erased (ratio -> 1). Under i.i.d. heavy-tail (Pareto/Zipf-sampled) norms the prune also mostly fails since P(block max > T) ~ 1-(1-1/T)^b with T ~ N/k >> b=64; the rank-law Zipf data (per spec) is what keeps opens ~ O(k). Measured opens ~ k/E[cos_+] (~20x k at D=64), not k: Cauchy-Schwarz ignores direction alignment. The win is a constant factor (~5x), slope ~1 by design (small-N constants push the log-log fit to ~0.97-1.0). float32 storage; exact scoring and bounds computed in float64. Setup (norms, bounds, sort) amortized over selections."}
    with open("results.json", "w") as f: json.dump(res, f, indent=2)
    print(f"SLOPE={slope:.4f} MIN_RECALL={minr:.4f} RATIO@1e6={b1/p1:.2f}x ACCEPTANCE_PASS={ok}", flush=True)
    print(f"total wall {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
