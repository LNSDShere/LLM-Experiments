# experiment_4_mass_threshold — Global-Mass Threshold Descent with Certified Bounds (P2_LOWRANK)

Round `02_selection_problem`. Metric: **executed ops per selection** to produce the active set
(top-k by |score|, k = 1% of N), swept N = 1000…1,000,000, log-log slope.
Baseline: **dense scoring of all N** (one length-d dot per unit + O(N) top-k pass + k outputs).

## Model and distribution assumption

- Unit i: row W_i = n_i · u_i, score s_i = ⟨W_i, x⟩; active set = top-k by |s_i|.
- Norms: **Zipf(1)**, n_i = 1/rank_i (seeded), units packed heavy-norm-first into blocks of b = 100,
  so heavy blocks concentrate squared mass (the favorable case the spec assumes).
- Directions u_i uniform on S^(d-1), query x ~ N(0, I_d), d = 16, b = 100, k = N/100.
- **Failure mode (stated + measured):** with flat norms every U_j is equal, no block is heavy,
  pruning collapses to dense scoring (measured 0.89x, recall still 1.0). Randomly shuffling Zipf
  norms across blocks behaves the same way (not separately measured).

## Math spec

1. **Cauchy–Schwarz per-unit block bounds (sound).** |s_i| = |⟨W_i, x⟩| ≤ ||W_i||₂·||x||₂.
   Per block j: U_j = (max_{i∈j} ||W_i||₂)·||x||₂ ⇒ any unit with |s_i| > τ lives in a block with U_j > τ.
   This is strictly tighter than the spec-literal spectral bound σ_max(W_j)·||x|| (σ_max ≥ every row norm;
   for random-direction rows σ_max inflates by ~√(b/d) ≈ 3.5). The spectral variant is implemented and
   measured as an ablation: **3.15x** vs **9.94x** at N=1e6 — the σ-inflation is real cost.
2. **Global mass scalar + Markov count bound (sound).** Σ_{i∈j} s_i² = ||W_j x||₂² ≤ ||W_j||₂²||x||² ≤
   ||W_j||_F²||x||², so with M = ||W||_F²·||x||² (the spec's "||W||_F-structured bound", one O(d) global
   dot per selection since ||W||_F² is precomputed at setup): #{i : |s_i| > τ} ≤ M/τ². τ₀ = √(M/k)
   starts the descent. The bound is x-free and ~5 orders of magnitude loose here; it only seeds τ₀.
3. **Certified descent (bisection on τ).** Each round: O(N/b) block tests (U_j > τ opens the block);
   open blocks' units are exact-scored (d ops each) with a per-selection cache (no re-scoring).
   **Certificate:** let S = scored set, t_k = k-th largest |s| in S. If |S| ≥ k and t_k > τ, then
   ≥ k real units have |s| > τ, all of them are in S (bound 1 is sound), hence the global top-k ⊆ S
   and S's top-k **is** the exact global top-k. On failure the certificate proves s₍ₖ₎ ≤ τ
   (all units above τ are already scored, fewer than k of them), so τ ← τ/2 is a certified bracket
   bisection; if τ < min_j U_j every block opens (exhaustion fallback) and termination is guaranteed.
   **Recall = 1.0 by construction**; verified against brute force at every (N, query): 1.0000 everywhere.
4. **Soundness finding (honest):** the spec's step-2 "estimate count(>τ) via block-level tests" alone
   cannot certify recall — block tests upper-bound candidate counts, never certify count ≥ k. The
   exact-score certificate above is the missing piece. An observed-score anchor (τ ← 0.9·t_k) was also
   tried and **collapsed to exhaustive enumeration**: t_k of a candidate set that does not yet contain
   the top-k sits far below s₍ₖ₎, so the anchor overshoots τ downward. Pure halving is faster.

## Op accounting (explicit counters, identical rules for baseline)

length-d dot = d ops; 1 block bound test = 1 op; k-th-largest partition = m ops; tau/bookkeeping = 1 op;
output write = k ops. Baseline = N·d + N + k. Setup (block max-row norms O(N), ||W||_F² O(N), global row
norms once) is **amortized + labeled, excluded** from the per-selection metric.

## Measured results (run_log.txt; seed 20240617, 5 queries/N, median ops, min recall)

| N | k | prototype ops | dense ops | ratio | min recall | rounds |
|---|---|---|---|---|---|---|
| 1000 | 10 | 2,510 | 17,010 | 6.78 | 1.0 | 6 |
| 2000 | 20 | 4,481 | 34,020 | 7.59 | 1.0 | 6 |
| 5000 | 50 | 8,749 | 85,050 | 9.72 | 1.0 | 7 |
| 10000 | 100 | 21,371 | 170,100 | 7.96 | 1.0 | 8 |
| 20000 | 200 | 31,784 | 340,200 | 10.70 | 1.0 | 8 |
| 50000 | 500 | 94,778 | 850,500 | 8.97 | 1.0 | 9 |
| 100000 | 1000 | 136,629 | 1,701,000 | 12.45 | 1.0 | 9 |
| 200000 | 2000 | 378,482 | 3,402,000 | 8.99 | 1.0 | 10 |
| 500000 | 5000 | 614,894 | 8,505,000 | 13.83 | 1.0 | 10 |
| 1000000 | 10000 | 1,710,542 | 17,010,000 | 9.94 | 1.0 | 11 |

- **slope = 0.933** (log-log OLS) — acceptance: slope < 1.1 **PASS**; recall ≥ 0.99 at every N **PASS**.
- **Ratio @1e6 = 9.94x — below the 20x spec target; reported honestly** (`spec_target_20x_at_1e6_met: false`).
- Op breakdown @1e6: exact dots 1,278,400 (79,900 units = 8.0% of N, 75% of ops) + block scans 110,000
  (11 rounds × N/b) + certificate partitions 149,900 + output gather 79,900 + misc.
- Ablations @1e6: spectral bounds 3.15x · flat norms 0.89x (recall 1.0) · setup-sorted prefix scans 10.63x.

## Why only ~10x (honest diagnosis)

Certification requires τ_final < s₍ₖ₎. With x-free block bounds the enumeration over-covers by the
alignment-tail factor: block j opens iff max_i||W_i||·||x|| > τ_final, so ~8% of N is exact-scored for
k = 1% of N on Zipf(1)+random-direction data at d = 16 (in d=1 the ratio would approach ~90x; f(0) =
1/B(1/2,(d-1)/2) grows with d). The rest is bisection scans + per-round O(|S|) certificate partitions.
Levers for a next round: per-unit row-norm pruning inside open blocks (no gain here — blocks are
norm-sorted), tighter per-block bounds via sampled alignment, or relaxing exactness to recall ≥ 0.99
with a statistical (non-certified) τ.

## Limitations

Ops are machine-independent algorithmic counts, not wall-clock; single (d, b, Zipf exponent) point;
synthetic data only; setup amortized; multi-query batching and real-system integration not measured.
