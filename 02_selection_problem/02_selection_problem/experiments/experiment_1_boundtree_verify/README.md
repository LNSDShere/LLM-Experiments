# experiment_1_boundtree_verify — Certified Block-Bound Prune + Exact Verify

Round `02_selection_problem`, persona `P2_LOWRANK`. Metric: **executed ops per top-k selection**
(mult/add/cmp each = 1, sqrt = 1), `k = 1% of N`, swept `N ∈ {1e3, 1e4, 1e5, 1e6}`.
Baseline: dense scoring of all N units. Fidelity: recall vs dense exact top-k ≥ 0.99 at every N.
Acceptance: log-log slope < 1.1 AND recall ≥ 0.99 at every N.

RUN: `cd <this dir> && python3 prototype.py > run_log.txt 2>&1` (exit 0, ~2.5 s wall; N=1e6 selection ≈ 0.11 s ≪ 30 s).

## Data distribution (seeded, SEED=20240)

- Directions: uniform on sphere S^{D−1}, D=64, via Gaussian normalization (seeded).
- Norms: **Zipf(α=1) rank law**: `||x_i|| = 1/r_i` with ranks `{1..N}` (i.i.d. sampling from Zipf α=1 is
  non-normalizable; the finite-corpus rank law is Zipf's law). Unit i = direction × norm.
- Queries: seeded unit-norm Gaussian directions, 5 per N.

## Setup (amortized + labeled, excluded from per-selection ops)

**Norm-ordered block index**: units sorted by descending norm, chunked into blocks of `b = 64`;
`B_j = max_{i∈j} ||x_i||₂` (computed in float64 from stored float32 rows), scan order = blocks by
descending `B_j` (so `B_j ≈ 1/(64j)`). One-time `O(N log N)`; amortized over all selections.

## Sound bound + recall = 1 argument

Cauchy–Schwarz: for every unit `i` in block `j`, `q·x_i ≤ ||q||·||x_i|| ≤ ||q||·B_j`.
Per selection: (1) `q = ||x_query||` once, `O(D)`; (2) full `O(N/b)` bound pass — per block
`B_j·||q||` (1 mult) vs the running k-th-best heap threshold `T` (1 cmp); (3) exact-score
(`D` mults + `D−1` adds each) **only** units in blocks with `B_j·||q|| > T`; (4) global top-k min-heap.

**Soundness ⇒ recall = 1.0**: the threshold `T` (heap min at size k) never decreases during the scan
(replacements only accept scores `> T`). A pruned block satisfies `score_i ≤ B_j·||q|| ≤ T_t ≤ T_final`,
so no pruned unit can belong to the final top-k. The heap therefore ends holding the exact top-k.
Verified empirically vs brute force at every N (5 seeded queries each): **measured min recall = 1.0**.

Baseline accounting: `N·D` mults + `N·(D−1)` adds + `N` selection cmps (argpartition, ~O(N)); no q-norm needed.

## Measured results (run_log.txt; ops = algorithm-granularity counters over the executed open pattern)

| N | k | baseline ops | prototype ops | ratio | opened blocks/units | min recall |
|---|---|---|---|---|---|---|
| 1e3 | 10 | 1.280e5 | 2.646e4 | 4.84× | 3.2 / 205 | 1.0 |
| 1e4 | 100 | 1.280e6 | 2.559e5 | 5.00× | 31 / 1984 | 1.0 |
| 1e5 | 1000 | 1.280e7 | 2.541e6 | 5.04× | 307 / 19648 | 1.0 |
| 1e6 | 10000 | 1.280e8 | 2.573e7 | **4.97×** | 3098 / 198259 | 1.0 |

Slope (log-log fit, prototype ops vs N) = **0.9961** → **acceptance PASS** (slope < 1.1, recall ≥ 0.99 everywhere).

## Why opens ≈ 20·k (measured 19.8k ≈ k/E[cos₊])

The running k-th-best score among ranks ≤ R is `s_k(R) ≈ E[cos₊]/k` (with `E[cos₊] ≈ σ/√2π = 1/(8√2π) ≈ 0.05`
at D=64), independent of R once R ≫ k; block bounds shrink like `1/(64j)`. Opens continue while
`1/(64j) > s_k(64j)`, i.e. until `R* ≈ k/E[cos₊] ≈ 20k` units (≈ 2% of blocks). Cauchy–Schwarz ignores
direction alignment, so opened units are ~20× k, not k — linear by design, the win is the constant factor (~5×).
Small-N constants (q-norm 2D, bound pass 2N/b, heap) pull the log-log fit to ~0.99.

## Honest limitations

1. **Uniform-norm adversarial data erases the prune**: all `B_j` equal ⇒ the bound never beats an informed
   threshold ⇒ every block opens, ratio → 1 (pure overhead).
2. **Random (non norm-ordered) block assignment also erases the prune** — found in debug attempt 1: with ranks
   assigned by permutation, every block's max-norm is ≈ max of 64 random rank samples ⇒ all bounds ≈ 64/(N·ln2)
   with heavy overlap, and `P(block max > T) ≈ 1−exp(−b·P(norm>T)) ≈ 1` for `T ~ N/k`; measured: all 15625
   blocks opened at N=1e6, ratio 0.99×. The norm-ordered index (labeled setup) is what makes bounds discriminating;
   same for i.i.d. Pareto/Zipf-sampled norms — only the rank law + ordering keeps opens ~ O(k).
3. Norm-only bounds ignore query direction; per-block randomized-projection bounds could tighten opens below 20k.
4. Setup (`O(N log N)` sort, bounds) amortized over selections; a cold single selection pays it.
5. float32 storage; exact scoring and bounds in float64. Op counters are algorithm-granularity instrumentation on
   numpy execution, not hardware perf counters; wall-clock measured only to N=1e6.
