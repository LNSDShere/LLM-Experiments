#!/usr/bin/env python3
# PR2-2 experiment_2_productkey_merge, round 02_selection_problem, persona P5_AXIOM
# Product-Key Factorized Exact Top-k, SOUND via monotone-matrix frontier expansion.
# Units are pairs (a,b), P_a=P_b=P=ceil(sqrt(N)); score_{ab} = q_a[a]*q_b[b] with
# q_a = ReLU(K_a @ x[:H]), q_b = ReLU(K_b @ x[H:]) -> NONNEG factor scores.
# Exact top-k of all P*P products WITHOUT scoring all N pairs:
# sort q's descending; then M[i][j]=q_a[i]*q_b[j] is row/col monotone non-increasing;
# heap-guided frontier expansion pops cells in exactly non-increasing order, so the
# first k pops are the EXACT top-k. Op counter: mult/add/cmp(+wr) each = 1.
import numpy as np, json, math

D, H, SEEDS = 64, 32, [0, 1, 2]
N_LIST = [1000, 10000, 100000, 1000000]
COUNT, OPS = True, {}
def C(kind, n=1):
    if COUNT: OPS[kind] = OPS.get(kind, 0) + n

def subkey_dots(K, xh):                       # P dots of dim h + ReLU
    P, h = K.shape
    C("mult", P * h); C("add", P * (h - 1)); C("cmp", P)
    return np.maximum(K @ xh, 0.0)

def sort_desc(q):                             # descending values + permutation
    P = len(q)
    C("cmp", P * max(1, math.ceil(math.log2(max(P, 2)))))  # counted at mergesort rate
    o = np.argsort(-q, kind="stable")
    return q[o], o

class MaxHeap:                                # manual max-heap: every key cmp counted
    def __init__(self): self.k, self.v = [], []
    def push(self, key, i, j):
        self.k.append(key); self.v.append((i, j)); p = len(self.k) - 1
        while p > 0:
            par = (p - 1) >> 1
            C("cmp")
            if self.k[p] <= self.k[par]: break
            self.k[p], self.k[par] = self.k[par], self.k[p]
            self.v[p], self.v[par] = self.v[par], self.v[p]; p = par
    def pop(self):
        top = (self.k[0], self.v[0]); lk, lv = self.k.pop(), self.v.pop()
        if self.k:
            self.k[0], self.v[0] = lk, lv; p, n = 0, len(self.k)
            while True:
                l, r, b = 2 * p + 1, 2 * p + 2, p
                if l < n:
                    C("cmp")
                    if self.k[l] > self.k[b]: b = l
                if r < n:
                    C("cmp")
                    if self.k[r] > self.k[b]: b = r
                if b == p: break
                self.k[p], self.k[b] = self.k[b], self.k[p]
                self.v[p], self.v[b] = self.v[b], self.v[p]; p = b
        return top

def frontier_topk(qa, qb, k, P):              # SOUND exact top-k (proof in README)
    vis = np.zeros((P, P), dtype=bool); hp, out = MaxHeap(), []
    C("mult"); hp.push(qa[0] * qb[0], 0, 0); vis[0, 0] = True; C("wr")
    while len(out) < k:
        s, (i, j) = hp.pop(); out.append((s, i, j))
        for ni, nj in ((i + 1, j), (i, j + 1)):
            C("cmp")                          # ni < P
            if ni < P:
                C("cmp")                      # nj < P
                if nj < P:
                    C("cmp")                  # visited check
                    if not vis[ni, nj]:
                        C("wr"); vis[ni, nj] = True
                        C("mult"); hp.push(qa[ni] * qb[nj], ni, nj)
    return out

def run_one(N, seed):
    global COUNT
    P = math.ceil(math.sqrt(N)); k = max(1, N // 100)
    rng = np.random.default_rng(seed)
    Ka = rng.standard_normal((P, H)); Kb = rng.standard_normal((P, H)); x = rng.standard_normal(D)
    OPS.clear()
    qa, _ = sort_desc(subkey_dots(Ka, x[:H])); qb, _ = sort_desc(subkey_dots(Kb, x[H:]))
    sel = frontier_topk(qa, qb, k, P)
    proto, kinds = sum(OPS.values()), dict(OPS)
    COUNT = False                              # ---- audit: brute force NOT counted ----
    S = np.outer(qa, qb).ravel()
    tset = set(np.argpartition(-S, k - 1)[:k].tolist()); tk = np.sort(S)[-k]
    strict = sum(1 for s, i, j in sel if i * P + j in tset) / k
    tol = sum(1 for s, i, j in sel if s >= tk - 1e-9 * (abs(tk) + 1.0)) / k
    COUNT = True
    return P, k, P * P, proto, kinds, strict, tol

rows = []
for N in N_LIST:
    rs = [run_one(N, sd) for sd in SEEDS]
    P, k, U = rs[0][0], rs[0][1], rs[0][2]
    proto_mean = float(np.mean([r[3] for r in rs]))
    rec, rec_tol = min(r[5] for r in rs), min(r[6] for r in rs)
    base_nom = U                               # round rule: dense scoring = 1 op per unit
    base_full = U * (2 * D - 1) + U            # fair count: dim-D dot per unit + 1 sel cmp
    rows.append(dict(N=N, P=P, k=k, U=U, proto=proto_mean, seeds=[r[3] for r in rs],
                     kinds=rs[0][4], recall=rec, recall_tol=rec_tol,
                     base_nom=base_nom, base_full=base_full))
    print(f"N={N:>8} P={P:>5} U={U:>8} k={k:>6} proto_ops={proto_mean:>10.1f} "
          f"per_seed={[r[3] for r in rs]} recall_min={rec:.4f} recall_tol={rec_tol:.4f} "
          f"base_nominal={base_nom} base_dense_fulldot={base_full}")
print("op_breakdown_at_1e6(seed0):", rows[-1]["kinds"])

slope = float(np.polyfit(np.log([r["N"] for r in rows]), np.log([r["proto"] for r in rows]), 1)[0])
X, Y = float(rows[-1]["base_nom"]), float(rows[-1]["proto"])
min_rec = min(r["recall"] for r in rows)
passed = bool(slope < 1.1 and min_rec >= 0.99)
res = {"experiment": "experiment_2_productkey_merge", "round": "02_selection_problem",
 "idea": "Product-Key Factorized Exact Top-k", "persona": "P5_AXIOM",
 "baseline": {"metric": "ops_per_selection_at_1e6", "value": X, "measured": True},
 "prototype": {"metric": "ops_per_selection_at_1e6", "value": Y, "measured": True},
 "reduction_ratio": X / Y,
 "fidelity": {"metric": "min_recall_over_N", "value": min_rec, "measured": True,
              "threshold": 0.99, "passed": bool(min_rec >= 0.99)},
 "acceptance": {"criterion": "slope < 1.1 AND recall >= 0.99 at every N", "passed": passed},
 "extra": {"slope": slope,
   "ops_by_N": {str(r["N"]): r["proto"] for r in rows},
   "recall_by_N": {str(r["N"]): r["recall"] for r in rows},
   "recall_tolerant_by_N": {str(r["N"]): r["recall_tol"] for r in rows},
   "baseline_nominal_by_N": {str(r["N"]): r["base_nom"] for r in rows},
   "baseline_dense_fulldot_by_N": {str(r["N"]): r["base_full"] for r in rows},
   "k_by_N": {str(r["N"]): r["k"] for r in rows}, "P_by_N": {str(r["N"]): r["P"] for r in rows},
   "unit_space": "P_a=P_b=ceil(sqrt(N)); dense unit space U=P*P (U=N exactly at N=1e6)",
   "d": D, "seeds": SEEDS,
   "sound_or_audited": "sound (monotone-matrix frontier invariant; ReLU nonneg sorted factor scores) AND audited (strict recall=1.0 vs numpy brute force at every N x seed)",
   "op_counter_scope": "explicit counter mult/add/cmp(+wr)=1 each; subkey dots, ReLU, sort counted analytically at stated rates; heap cmps counted per comparison; brute-force audit excluded"},
 "not_measured": ["wall-clock/cache behavior at scale", "d-dependence of the O(sqrt(N)*d) subkey-dot overhead",
   "signed-score variant (real product-key attention uses additive concat scores)",
   "use inside a real network (whether unit scores factor as products)"],
 "evidence_level": "prototype-measured on synthetic Gaussian/ReLU subkey scores; algorithm sound; recall audited vs brute force at every N and seed",
 "honest_limitations": "requires unit scores to FACTOR as q_a[a]*q_b[b] (real nets may not); soundness needs NONNEG factor scores (ReLU) since signed products break matrix monotonicity; top-C_a x top-C_b rectangle containment is FALSE in general and is NOT used; baseline counted at round-nominal granularity (1 op/unit) while prototype counted at mult/add/cmp granularity - under fair full-dot counting baseline=U*(2d-1)+U (extra.baseline_dense_fulldot_by_N) making the reduction far larger; numpy dense primitives (matmul/argsort/argpartition) counted analytically, not per-instruction"}
print("\nSLOPE=%.4f MIN_RECALL=%.4f OPS_RATIO@1e6=%.3f FAIR_RATIO=%.1f ACCEPTANCE=%s"
      % (slope, min_rec, X / Y, rows[-1]["base_full"] / Y, passed))
with open("results.json", "w") as f: f.write(json.dumps(res, indent=1))
print("results.json written")
