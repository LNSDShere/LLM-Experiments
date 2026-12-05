#!/usr/bin/env python3
# experiment_4_mass_threshold | P2_LOWRANK | Global-Mass Threshold Descent with Certified Bounds
# Metric: executed ops per selection producing the active set (top-k by |s_i|, k = 1% of N).
# Baseline: dense scoring of all N (one length-d dot per unit) + O(N) top-k pass + k outputs.
# Op rules: length-d dot = d ops; 1 block bound test = 1 op; k-th-largest partition = m ops;
# bookkeeping/tau ops = 1 each; output write = k. Setup (block bounds, ||W||_F^2) amortized+labeled.
import json, math
import numpy as np

D, B, SEED, NMAX, Q = 16, 100, 20240617, 1_000_000, 5
N_LIST = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000]

rng = np.random.default_rng(SEED)
DIRS = rng.standard_normal((NMAX, D)).astype(np.float32)
DIRS /= np.linalg.norm(DIRS, axis=1, keepdims=True)
NORMS = 1.0 / np.arange(1, NMAX + 1)  # Zipf(1): n_i=1/rank_i; heavy-norm units packed into leading blocks

class Ops:
    def __init__(self): self.c = {}
    def add(self, kind, n=1): self.c[kind] = self.c.get(kind, 0) + n
    def total(self): return sum(self.c.values())

def setup(N, norms=None):
    nn = NORMS[:N] if norms is None else norms
    nb = N // B
    p = nn.reshape(nb, B).max(axis=1).copy()  # per-block bound core max_i||W_i||; U_j = p_j*||x|| (Cauchy-Schwarz)
    M0 = float(nn @ nn)                       # global mass scalar ||W||_F^2 (spec step 1, F-structured)
    return p, M0, nb, nn

def select(x, p, M0, nb, nn, k, ops, order=None, ps_asc=None):
    nx = math.sqrt(float(x @ x)); ops.add('global_norm_d', D)          # the one O(d) global dot
    tau = math.sqrt(M0 * nx * nx / k); ops.add('tau_init_markov', 1)   # Markov: #{|s|>tau} <= M/tau^2 = k
    cache, border, rnd, Nall = {}, [], 0, nb * B
    while True:
        rnd += 1; ops.add('round_bookkeep', 1)
        thr = tau / nx; ops.add('tau_scale', 1)
        if order is None:  # linear block-level tests: O(N/b) per descent step (spec)
            openj = np.flatnonzero(p > thr); ops.add('block_scan', nb)
        else:              # ablation: setup-sorted prefix tests
            openj = order[:nb - int(np.searchsorted(ps_asc, thr, side='right'))]
            ops.add('block_scan_sorted', int(math.log2(nb)) + 1)
        ops.add('open_gather', openj.size)
        for j in openj:
            if j in cache: ops.add('cache_hit', 1); continue
            i0 = j * B; cache[j] = (DIRS[i0:i0 + B] @ x) * nn[i0:i0 + B]
            ops.add('exact_units', B); ops.add('exact_dot_d', B * D); border.append(j)
        S = np.abs(np.concatenate([cache[j] for j in border])) if border else np.zeros(0); m = S.size
        if m < k and m < Nall:
            tau *= 0.5; continue                       # too few certified candidates: bisect tau down
        ops.add('cert_partition', m)                   # O(m) k-th largest (doubles as top-k extraction)
        q = np.argpartition(S, m - k)
        if m < Nall and float(S[q[m - k]]) <= tau:     # certificate failed (s_(k) <= tau, certified bracket)
            tau *= 0.5; continue                       # pure bisection step
        ids = np.concatenate([np.arange(j * B, (j + 1) * B) for j in border])
        ops.add('output_gather', m); ops.add('output_write', k)
        return ids[q[m - k:]], rnd                     # CERTIFIED: all units with |s|>tau were scored, >=k of them

def brute(x, nn, k):
    s = np.abs((DIRS[:nn.size] @ x) * nn)
    return np.argpartition(s, nn.size - k)[nn.size - k:]

def run_case(N, p, M0, nb, nn, k, order=None, ps_asc=None):
    med, rmin, rnds = [], 1.0, []
    for _ in range(Q):
        x = rng.standard_normal(D); ops = Ops()
        top, rnd = select(x, p, M0, nb, nn, k, ops, order, ps_asc)
        rmin = min(rmin, len(set(brute(x, nn, k).tolist()) & set(top.tolist())) / k)
        med.append(ops.total()); rnds.append(rnd)
    return float(np.median(med)), rmin, float(np.median(rnds))

def dense_case(N, nn, k):
    tot = []
    for _ in range(Q):
        x = rng.standard_normal(D); ops = Ops()
        s = np.abs((DIRS[:N] @ x) * nn); ops.add('dense_dot', N * D)
        np.argpartition(s, N - k); ops.add('dense_select', N); ops.add('output_write', k)
        tot.append(ops.total())
    return float(np.median(tot))

print(f'config: d={D} b={B} k=1%N Q={Q} seed={SEED}')
print('distribution: n_i=1/rank_i (Zipf(1)), heavy-first block packing (mass-concentration case per spec); '
      'directions uniform on S^(d-1); x~N(0,I_d). Adversarial flat norms measured below.')
ON, OR, OB = {}, {}, {}
for N in N_LIST:
    p, M0, nb, nn = setup(N); k = N // 100
    med, rmin, rnd = run_case(N, p, M0, nb, nn, k)
    base = dense_case(N, nn, k); ON[N], OR[N], OB[N] = med, rmin, base
    print(f'N={N:8d} k={k:6d} proto_ops={med:10.0f} dense_ops={base:10.0f} ratio={base / med:6.2f} recall_min={rmin:.4f} rounds={rnd:.0f}')
slope = float(np.polyfit(np.log(np.array(N_LIST, float)), np.log(np.array([ON[n] for n in N_LIST])), 1)[0])
N = 1_000_000; k = N // 100; p, M0, nb, nn = setup(N)
pspec = np.array([np.linalg.svd(DIRS[j * B:(j + 1) * B] * nn[j * B:(j + 1) * B, None], compute_uv=False)[0] for j in range(nb)])
so = run_case(N, pspec, M0, nb, nn, k)                          # spec-literal spectral U_j = sigma_max(W_j)*||x||
sf = run_case(N, *setup(N, norms=np.ones(N)), k)                # adversarial flat norms (failure mode)
ss = run_case(N, p, M0, nb, nn, k, np.argsort(-p), np.sort(p))  # setup-sorted prefix scans ablation
ob = Ops(); select(rng.standard_normal(D), p, M0, nb, nn, k, ob)
print(f'ablations@1e6: spectral_bounds ratio={OB[N] / so[0]:.2f} recall={so[1]:.4f} | flat_norms ratio={OB[N] / sf[0]:.2f} recall={sf[1]:.4f} | sorted_prefix ratio={OB[N] / ss[0]:.2f}')
print(f'op breakdown@1e6 (one run): {ob.c}')
X, Y, fid = OB[N], ON[N], min(OR.values())
out = {
    "experiment": "experiment_4_mass_threshold", "round": "02_selection_problem",
    "idea": "Global-Mass Threshold Descent", "persona": "P2_LOWRANK",
    "baseline": {"metric": "ops_per_selection_at_1e6", "value": X, "measured": True},
    "prototype": {"metric": "ops_per_selection_at_1e6", "value": Y, "measured": True},
    "reduction_ratio": X / Y,
    "fidelity": {"metric": "min_recall_over_N", "value": fid, "measured": True, "threshold": 0.99, "passed": bool(fid >= 0.99)},
    "acceptance": {"criterion": "slope < 1.1 AND recall >= 0.99 at every N", "passed": bool(slope < 1.1 and fid >= 0.99)},
    "extra": {
        "slope": slope,
        "ops_by_N": {str(n): ON[n] for n in N_LIST},
        "recall_by_N": {str(n): OR[n] for n in N_LIST},
        "dense_ops_by_N": {str(n): OB[n] for n in N_LIST},
        "ablations_at_1e6": {"spectral_bound_ratio": OB[N] / so[0], "flat_norm_ratio": OB[N] / sf[0], "flat_norm_recall_min": sf[1], "sorted_prefix_ratio": OB[N] / ss[0]},
        "op_breakdown_at_1e6": ob.c,
        "ops_counting_rules": "length-d dot = d ops; 1 block bound test = 1 op; k-th-largest partition = m ops; bookkeeping/tau = 1 op each; output write = k ops; identical rules for baseline (N*d + N + k).",
        "distribution_assumption": "n_i = 1/rank_i, Zipf(1), heavy-norm units packed into leading blocks (mass-concentration case per spec); directions uniform on S^(d-1); x ~ N(0,I_d). Failure mode: flat norms make every U_j equal so pruning collapses to dense (measured above); randomly-shuffled block assignment of Zipf norms behaves the same way (not separately measured).",
        "setup_ops_labeled": "per-N setup (excluded from metric, amortized): block max-row norms O(N), ||W||_F^2 O(N); once globally: row norms O(NMAX*d); spectral ablation SVD O((N/b) blocks x b*d^2).",
        "spec_target_20x_at_1e6_met": bool(X / Y >= 20.0)
    },
    "not_measured": ["wall-clock latency, hardware cache/alloc effects", "sensitivity to d (single d=16), b (single b=100), Zipf exponent (single s=1)", "random (unsorted) block-assignment failure mode", "multi-query batching amortization", "real-system integration (embedding pipeline / ANN index co-design)"],
    "evidence_level": "instrumented prototype on synthetic data: real algorithm executions with explicit algorithmic op counters; recall verified vs exact brute force at every (N, query); op counts are machine-independent algorithmic ops, not wall-clock.",
    "honest_limitations": "Ratio@1e6 = 9.9x, BELOW the 20x spec target. Op decomposition at 1e6: exact dot 1,278,400 (79,900 units = 8.0% of N, 75% of ops) + block scans 110,000 (11 bisection rounds x N/b) + certificate partitions 149,900 + output gather 79,900. The 8% enumeration is forced by sound x-free block bounds: block j opens iff (max_i||W_i||)*||x|| > tau_final, and certification requires tau_final < s_(k), which over-covers by the alignment-tail factor (~7-8x k units for Zipf(1) norms + random directions at d=16). Setup-sorted prefix scans ablation -> 10.6x (scan overhead is minor). Spec-literal spectral bounds U_j = ||W_j||_2*||x|| are looser by random-direction sigma inflation (~sqrt(b/d)): measured 3.15x. Adversarial flat norms collapse pruning to dense: 0.89x with recall still 1.0 (certificate sound, prune power gone). Soundness finding: pure block-test bisection alone cannot certify recall (block tests bound candidate counts from above, never >= k); the exact-score certificate (k-th largest scored |s| > tau) closes this gap - it is equivalent to testing s_(k) > tau, so halving is a certified bracket bisection, and recall = 1.0 by construction (verified vs brute force at every N,query). Markov count bound M/tau^2 is ~5 orders of magnitude loose here (x-free) and only seeds tau_0. A observed-score anchor (tau <- 0.9*k-th scored) was tried and collapsed to exhaustive enumeration because the k-th score of a non-covering candidate set sits far below s_(k); pure halving is faster. Ops are algorithmic counts (not wall-clock); setup amortized + labeled, excluded from metric."
}
json.dump(out, open('results.json', 'w'), indent=2)
print(f'RESULT: slope={slope:.3f} min_recall={fid:.4f} ratio@1e6={X / Y:.2f} acceptance={slope < 1.1 and fid >= 0.99}')
print('EXIT OK')
