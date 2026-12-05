# experiment_2_productkey_merge — Product-Key Factorized Exact Top-k (PR2-2, P5_AXIOM)

Round: 02_selection_problem. Metric: executed ops (explicit counter, mult/add/cmp each = 1)
to produce the active set, k = 1% of N, N in {1e3, 1e4, 1e5, 1e6}. Baseline (round rule):
dense scoring of all N units = N ops per selection. Fidelity: recall of exact top-k >= 0.99 at every N.

## Math spec

- Subkey spaces P_a = P_b = P = ceil(sqrt(N)); dense unit space U = P*P (U = N exactly at N = 1e6;
  padded 1024 vs 1000 at N = 1e3).
- Half query x in R^d, d = 64, split x = [x_a; x_b], H = d/2 = 32.
- Subkey scores: q_a = ReLU(K_a x_a) in R^P_+, q_b = ReLU(K_b x_b) in R^P_+ (NONNEG, stated assumption).
- Unit scores (standard product-key form, per spec): score_{ab} = q_a[a] * q_b[b].
- Only dense scoring is over SUBKEYS: 2P dots of dim H = O(sqrt(N) * d) ops, never over the N pairs.

## Containment argument — honest version

The naive claim "top-k product pairs lie in top-C_a x top-C_b" is FALSE in general: a pair with both
factors moderate can beat pairs with one huge factor. It is NOT used anywhere in this prototype.

The sound object used instead is the monotone-matrix frontier invariant:

1. ReLU makes q_a, q_b nonneg; sort each descending (ops P*ceil(log2 P) cmps per side, counted at
   mergesort rate). Then M[i][j] = q_a[i] * q_b[j] is non-increasing along every row and column.
2. Frontier expansion: max-heap seeded with cell (0,0); pop the heap max; on each pop push the right
   and down neighbors if unvisited. Invariant: every unpopped cell c has a pushed-but-unpopped
   (frontier) cell f with M[f] >= M[c]. Proof sketch: if c is unpopped and unpushed, every in-range
   parent (i-1,j),(i,j-1) is unpopped (a parent being popped would have pushed c), and by row/col
   monotonicity each parent dominates c; ascending parent chains strictly decrease i+j, so a chain
   must terminate either at a frontier ancestor (dominating c) or at (0,0) — impossible, since (0,0)
   is popped first and pushes its children. Hence each pop returns a global maximum among unpopped
   cells, pops emerge in exactly non-increasing score order, and the first k pops are the EXACT top-k.
3. Cost: pops = k, pushes <= 2k+1, heap size = frontier width (empirically a few hundred at N = 1e6,
   bounded by P), so heap cmps ~ O(k log P); plus 2*P subkey dots + 2 sorts ~ O(sqrt(N) * d).

LABEL: **sound** (the algorithm is provably exact for nonneg sorted factor scores) **AND audited**
(strict recall measured = 1.0 vs numpy brute force at every N x seed; brute force outside the counter).
Ties: strict recall uses exact index sets; a tie-tolerant recall (score within 1e-9 of the true k-th
score) is also logged — both are 1.0 everywhere, so the top-k boundary never sits on ReLU-zero ties.

## Score-distribution assumption

K_a, K_b, x are seeded standard Gaussians; subkey scores are ReLU'd Gaussians (folded normal, nonneg,
mean ~ 0.8*sigma). Nonnegativity is REQUIRED for monotonicity (signed products break it: negative x
negative = positive). The top-k boundary sits far above 0 at all tested N (k-th best of P^2 products
of folded normals), so zero-ties never straddle the boundary (verified empirically).

## Measured results (from run_log.txt; 3 seeds per N; proto ops = mean over seeds)

| N | P | U | k | proto ops | recall (min, strict) | baseline nominal | baseline fair (full-dot) |
|---|---|---|---|-----------|----------------------|------------------|--------------------------|
| 1e3 | 32 | 1024 | 10 | 4543.3 | 1.0000 | 1024 | 131072 |
| 1e4 | 100 | 10000 | 100 | 15881.3 | 1.0000 | 10000 | 1280000 |
| 1e5 | 317 | 100489 | 1000 | 66278.7 | 1.0000 | 100489 | 12862592 |
| 1e6 | 1000 | 1000000 | 10000 | 380523.7 | 1.0000 | 1000000 | 128000000 |

- log-log slope of ops vs N: **0.6390** (acceptance: < 1.1 PASS)
- min recall over N: **1.0000** (threshold 0.99 PASS); acceptance overall: **PASS**
- ops ratio vs round-rule baseline at N = 1e6: 1e6 / 380523.7 = **2.63x**
- ops ratio vs fair full-dot-counted baseline (U*(2d-1)+U) at N = 1e6: **336x**
- op breakdown at N = 1e6 (seed 0): mult 74390, add 62000, cmp 236328, wr 10390 — heap/selection
  comparisons dominate; subkey dots + sorts are the O(sqrt(N)*d) floor.

## Limitations

- Product-structure assumption: applies only where unit scores factor as q_a[a]*q_b[b]; real networks
  must actually have factorable scores. Real product-key attention (Lample et al.) uses ADDITIVE
  concat-key scores s_a + s_b, where a signed sum-matrix frontier would be sound WITHOUT ReLU; the
  PRODUCT form mandated by this round's spec needs the ReLU nonneg assumption for the proof.
- Baseline counting granularity: the round rule counts the dense baseline as 1 op per unit scored,
  while the prototype is counted at mult/add/cmp granularity; under a fair full-dot count the dense
  baseline is U*(2d-1)+U (logged in results.json extra.baseline_dense_fulldot_by_N).
- numpy-executed dense primitives (matmul, argsort, argpartition) are counted analytically at stated
  rates, not per-instruction; heap comparisons are counted per comparison (manual heap).
- vis scratch is O(P*P) bits per selection (working buffer, not a stored score table; no lookup tables).
- Recall audited on this synthetic Gaussian/ReLU distribution only; wall-clock/cache behavior and the
  d-dependence of the O(sqrt(N)*d) overhead are not measured.

## Files / run

- prototype.py (136 lines), run: `cd <dir> && python3 prototype.py > run_log.txt 2>&1`, exit 0,
  ~10 s. results.json written by the script; all numbers above are from run_log.txt.
