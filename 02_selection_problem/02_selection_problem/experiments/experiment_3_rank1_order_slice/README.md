# experiment_3_rank1_order_slice — Rank-1 Monotone Order Slice

Round: `02_selection_problem` · Persona: `P1_IRONCACHE` · Prototype: PR2-3
Metric: executed ops per selection to produce the active set (k = 1% of N), swept N = 1000 → 1,000,000, log-log slope. Baseline = dense scoring all N.

---

## THE ASSUMPTION (load-bearing wall — read this first)

**Scores are assumed to have EXACT rank-1 structure:**

```
score_i = s_i * (w·x),   s_i >= 0 fixed per unit (static norm),   c = w·x shared across ALL units
```

Every claim below is valid **ONLY** under this assumption. It is the mechanism's single point of failure: the moment per-unit factors `c_i` deviate from a shared `c`, the order of scores is no longer the order of `s_i`, and the precomputed slice is no longer the top-k. The degradation under violation is **measured** (§4), not assumed.

## 1. Math spec

**Theorem.** Under the assumption, `argtopk(score) = argtopk(s)`. With `s` laid out once in ascending order (`order = argsort(s)`, a one-time index build, amortized, not charged per selection), the exact top-k set is a contiguous run of that layout:

- `c > 0`: top-k = `order[N-k : N]` (tail run)
- `c < 0`: order reverses; top-k = `order[0 : k]` (head run) — handled by the sign check, no rescoring
- `c = 0`: all scores tie at 0; emit the tail run arbitrarily (measure-zero event)

**Mechanism per selection (no lookup tables — arithmetic indexing, computed):**

1. **O(d) salience dot**: `c = w·x`, executed op-by-op → `2d` ops (d = 16 → 32).
2. **Sign check** on `c` → 1 op; picks head vs tail run.
3. **O(log N) binary search** over the order-maintaining array for the k-th threshold: find smallest `b` with count-above-`b` ≤ k. The count is pure arithmetic (`N − mid` — the order-maintaining property), so each of the `⌈log2 N⌉` iterations costs 4 ops (mid arithmetic, count arithmetic, compare, branch) → `4⌈log2 N⌉`.
4. **O(1) emit**: base + stop + slice-view descriptor (3 ops). The active set *is* the contiguous run `order[b0:b1]`.

**Total:** `2d + 1 + 4⌈log2 N⌉ + 3` = **O(d + log N)**, slope ≈ 0.

**Baseline (dense scoring all N):** `2d` (dot) + `N` (multiplies `s·c`) + `N` (avg-case introselect compares) = `2N + 2d`, slope ≈ 1.

**Op-counting conventions (explicit counters on executed code):** vectorized numpy ops are counted as the elementwise ops they execute; the final materialization of k ids is charged to neither arm (prototype emits a contiguous descriptor; a baseline emit would need k scattered copies — charging k to both leaves the ratio ≈ 2N / 4log N ≈ 19800 at N=1e6, so the conclusion is convention-robust); ties have measure zero (continuous `s_i`).

## 2. Measured results (from run_log.txt; seed 7, Q = 20 queries/N, d = 16)

| N | k | prototype ops/sel | baseline ops/sel | recall (assumed) | recall (perturbed) |
|---|---|---|---|---|---|
| 1000 | 10 | 76.0 | 2032.0 | 1.0000 | 0.6350 |
| 3162 | 32 | 84.0 | 6356.0 | 1.0000 | 0.7656 |
| 10000 | 100 | 92.0 | 20032.0 | 1.0000 | 0.6530 |
| 31623 | 316 | 96.0 | 63278.0 | 1.0000 | 0.6275 |
| 100000 | 1000 | 102.0 | 200032.0 | 1.0000 | 0.6272 |
| 316228 | 3162 | 109.8 | 632488.0 | 1.0000 | 0.5164 |
| 1000000 | 10000 | 116.0 | 2000032.0 | 1.0000 | 0.6237 |

- **slope_prototype = 0.0592** (baseline slope 0.9982) — acceptance needs < 1.1 → PASS.
- **ops at N=1e6: baseline 2,000,032 vs prototype 116 → reduction ratio ≈ 17,242×.**
- Wall clock: whole sweep 0.80 s; N=1e6 segment 0.53 s < 30 s.

## 3. Fidelity on the structured distribution — ASSUMPTION-LADEN

**Label:** recall = 1.0 at every N is a **by-construction** result: the data generator enforces exactly the rank-1 structure the mechanism assumes, so the slice is the ground truth's top-k up to floating-point tie-freeness. It was nonetheless verified empirically against numpy brute force (`argpartition`) per query, per N: `recall_assumed = 1.0000` at all seven N (min 1.0 ≥ 0.99 → fidelity PASS). This number certifies implementation correctness **under the assumed model only** — it is not evidence of robustness.

## 4. Honesty test — perturbed model (structure violated, measured)

`score_i = s_i·c_i` with `c_i = c·u_i`, `u_i ~ U[0.8, 1.2]` iid per query per unit (±20%/query; sign of `c` preserved). The mechanism still emits its fixed order slice.

Measured recall: **0.5164–0.7656, min 0.5164 < 0.99 → mechanism FAILS fidelity under violation, as expected.**

Why it collapses: multiplicative per-unit noise severs the rank-1 link — score rank is no longer determined by `s_i` rank. A unit below the `s`-threshold `t` can invade top-k whenever `s_j·u_j > s_i·u_i` for boundary members (`u` spread 1.5×); with `s ~ U[0,1]`, `t ≈ 0.99`, the invasion band `s ∈ [~0.67·t, t)` is ~1/3 of N competing for 1% of N slots → recall ~0.5–0.7, roughly scale-invariant in N (as observed).

## 5. Acceptance

`slope 0.0592 < 1.1` ✓ AND `min recall (assumed model) 1.0 ≥ 0.99` ✓ → **PASS** (per round rules, on the assumed model). Honest scope: the mechanism is an exact **order-slice selector**; it is valid ONLY under exact rank-1 monotone score structure and degrades to recall ≈ 0.52–0.77 under ±20% multiplicative violation (measured).

## 6. Repro / evidence

```
cd experiments/experiment_3_rank1_order_slice && python3 prototype.py > run_log.txt 2>&1   # exit 0, ~1 s
```

Evidence level: prototype-numeric — explicit op counters on executed code, numpy brute-force ground truth, single seed. `results.json` numbers are copied from `run_log.txt` only. Not measured: emit materialization (k id copies; charged downstream, symmetric), multi-seed variance, cache/memory traffic, one-time order-array build cost (amortized), production integration.
