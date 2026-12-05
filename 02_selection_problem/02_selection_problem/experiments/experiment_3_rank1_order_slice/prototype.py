# experiment_3_rank1_order_slice | round 02_selection_problem | persona P1_IRONCACHE
# IDEA: Rank-1 Monotone Order Slice.
# LOUD ASSUMPTION (load-bearing wall): EXACT rank-1 score structure
#   score_i = s_i * (w.x),  s_i >= 0 fixed per unit,  c = w.x shared across ALL units.
# => top-k by score == top-k by s_i == contiguous run of a precomputed ascending order
# array. No lookup tables: selection = O(d) salience dot (w.x sign check) + O(log N)
# binary search over the order-maintaining array for the k-th threshold + O(1)
# arithmetic-indexing emit of the contiguous slice descriptor (base, len).
# EMIT CONVENTION: active set emitted as slice descriptor; materializing k ids costs k
# copies, charged downstream, symmetric across arms. Ops counted via explicit counters on
# executed code (vector ops = the elementwise ops numpy executes).
import json, time, numpy as np

D, Q, SEED = 16, 20, 7
SWEEP = [1000, 3162, 10000, 31623, 100000, 316228, 1000000]
rng = np.random.default_rng(SEED)

def build(N):
    s = rng.random(N)                      # distinct s_i ~ U[0,1); ties measure zero
    order = np.argsort(s, kind="stable")   # one-time index build (amortized, not counted)
    return s, order                        # layout: unit ids in ascending-s order

def dot(w, x, ctr):                        # executed op-by-op, counted
    acc = 0.0
    for j in range(D):
        acc += w[j] * x[j]
        ctr[0] += 2                        # 1 mul + 1 add -> 2d ops
    return acc

def select_slice(order, N, k, w, x, ctr):  # PROTOTYPE selection; ops counted explicitly
    c = dot(w, x, ctr)                     # O(d) salience dot: 2d ops (same cost as baseline)
    ctr[0] += 1                            # sign check on c = w.x
    if c == 0:                             # all scores tie: emit top slice arbitrarily
        b0, b1 = N - k, N
    elif c > 0:                            # order preserved: top-k = tail run
        lo, hi = 0, N                      # binary search: smallest b with (N - b) <= k
        while lo < hi:                     # count above b is pure arithmetic: N - b
            mid = (lo + hi) >> 1
            ctr[0] += 1                    # mid arithmetic
            if N - mid <= k: hi = mid
            else: lo = mid + 1
            ctr[0] += 3                    # count-arith + compare + branch
        b0, b1 = lo, N
    else:                                  # order reversed: top-k = head run
        lo, hi = 0, N                      # binary search: smallest b with b >= k
        while lo < hi:
            mid = (lo + hi) >> 1
            ctr[0] += 1
            if mid >= k: hi = mid
            else: lo = mid + 1
            ctr[0] += 3
        b0, b1 = 0, lo
    ctr[0] += 3                            # emit: start + stop + slice-view descriptor
    return order[b0:b1]

def dense_select(s, w, x, k, ctr):         # BASELINE: dense scoring all N + O(N) select
    c = dot(w, x, ctr)                     # 2d
    N = s.shape[0]
    ctr[0] += N                            # N multiplies (vectorized scores = s*c)
    scores = s * c
    ctr[0] += N                            # N compares (avg-case introselect)
    return np.argpartition(scores, N - k)[N - k:]  # emit copies not counted (symmetric)

def recall(s, order, N, k, perturbed):
    rs = []
    for _ in range(Q):
        w = rng.standard_normal(D); x = rng.standard_normal(D)
        c = float(w @ x)
        if perturbed:
            scores = s * c * rng.uniform(0.8, 1.2, N)  # VIOLATED: per-unit c_i +-20%/query
        else:
            scores = s * c                 # assumed rank-1: shared c
        gt = np.argpartition(scores, N - k)[N - k:]    # brute-force exact top-k ids
        pred = order[N - k:] if c > 0 else order[0:k]  # mechanism slice, sign-aware
        m = np.zeros(N, dtype=bool); m[gt] = True
        rs.append(int(m[pred].sum()) / k)
    return float(np.mean(rs))

def measure(N, s, order):
    k = max(1, int(round(0.01 * N)))
    ctr, ctrb = [0], [0]
    for _ in range(Q):
        w = rng.standard_normal(D); x = rng.standard_normal(D)
        select_slice(order, N, k, w, x, ctr)
        dense_select(s, w, x, k, ctrb)
    return k, ctr[0] / Q, ctrb[0] / Q

def main():
    T0 = time.perf_counter()
    print("== experiment_3_rank1_order_slice | round 02_selection_problem | P1_IRONCACHE ==")
    print("ASSUMPTION (load-bearing): score_i = s_i*(w.x); s_i>=0 fixed; c=w.x shared ->")
    print("top-k by score == top-k by s_i == contiguous slice of ascending order array.")
    rows, rec_a, rec_p = [], {}, {}
    for N in SWEEP:
        t0 = time.perf_counter()
        s, order = build(N)
        k, pa, ba = measure(N, s, order)
        ra = recall(s, order, N, k, False)
        rp = recall(s, order, N, k, True)
        el = time.perf_counter() - t0
        rows.append((N, pa, ba)); rec_a[str(N)] = ra; rec_p[str(N)] = rp
        print(f"N={N:>8} k={k:>6} elapsed_s={el:6.2f} proto_ops/sel={pa:8.1f} "
              f"base_ops/sel={ba:10.1f} recall_assumed={ra:.4f} recall_perturbed={rp:.4f}")
    lx = np.log10([r[0] for r in rows])
    slope = float(np.polyfit(lx, np.log10([r[1] for r in rows]), 1)[0])
    bslope = float(np.polyfit(lx, np.log10([r[2] for r in rows]), 1)[0])
    b1e6, p1e6 = rows[-1][2], rows[-1][1]
    min_ra, min_rp = min(rec_a.values()), min(rec_p.values())
    ok = bool(slope < 1.1 and min_ra >= 0.99)
    print(f"slope_prototype={slope:.4f} slope_baseline={bslope:.4f}")
    print(f"ops_at_1e6 baseline={b1e6:.1f} prototype={p1e6:.1f} reduction_ratio={b1e6/p1e6:.1f}")
    print(f"min_recall_assumed={min_ra:.4f} min_recall_perturbed={min_rp:.4f}")
    print(f"total_elapsed_s={time.perf_counter() - T0:.2f}")
    print(f"ACCEPTANCE slope<1.1 AND min_recall_assumed>=0.99: {'PASS' if ok else 'FAIL'}")
    out = {"experiment": "experiment_3_rank1_order_slice", "round": "02_selection_problem",
           "idea": "Rank-1 Monotone Order Slice", "persona": "P1_IRONCACHE",
           "baseline": {"metric": "ops_per_selection_at_1e6", "value": b1e6, "measured": True},
           "prototype": {"metric": "ops_per_selection_at_1e6", "value": p1e6, "measured": True},
           "reduction_ratio": b1e6 / p1e6,
           "fidelity": {"metric": "min_recall_over_N_assumed_model", "value": min_ra, "measured": True, "threshold": 0.99, "passed": bool(min_ra >= 0.99)},
           "acceptance": {"criterion": "slope < 1.1 AND recall >= 0.99 at every N (assumed model)", "passed": ok},
           "extra": {"slope": slope, "recall_by_N": rec_a, "recall_by_N_perturbed": rec_p},
           "not_measured": ["emit materialization (k id copies; charged downstream, symmetric)",
                            "multi-seed variance (single seed)", "cache/memory traffic effects",
                            "one-time order-array build cost (amortized)", "production integration"],
           "evidence_level": "prototype-numeric: explicit op counters on executed code; numpy brute-force ground truth; single seed; assumed-model recall is by-construction and empirically verified on the structured distribution",
           "honest_limitations": "valid ONLY under exact rank-1 monotone score structure; degrades under violation (measured)."}
    print("RESULTS_JSON:" + json.dumps(out))

main()
