# EXPERIMENTAL PROTOCOL — WU4 (FROZEN 2026-12-04, before any scored run)

**Status:** FROZEN. This document was completed after the E0 correctness gate passed (12/12) and after a throughput calibration on unscored seed-0 calibration runs, and BEFORE every scored run of this work unit. Thresholds, budgets, seeds, and metrics below may not be changed after results are seen; a failed threshold may be re-negotiated only by a documented protocol revision that preserves the original row untouched (Stage-1 protocol §7 rule, adopted).

**Inherited frozen references (Stage-1 protocol §1, adopted verbatim):**
- Copy-64 family: uniform-65 `acc65 = 0.015385`; 3× chance `0.046154`; **constant-symbol ceiling `0.125`** (values at or below are NOT delayed-recall evidence); **clear marker `0.5`**.
- C2 memory-role invalidation: cannot exceed **0.145 acc65** on Copy-64 at 120k tokens with 3 seeds.
- Equal-budget rule: primary comparison axis = equal trained tokens and identical data; compute compared by the full metric vector (mm-MACs, total arithmetic, wall-clock, peak RSS, traffic, persistent state). Wall-clock is always reported even when the claim is arithmetic-based. Never a single-metric claim.
- Seeds {1,2,3} minimum for every comparison row; single-seed rows marked "pilot — not a comparison".

**WU4-specific frozen ceilings (new tasks, declared pre-run):**
- E2b delayed recall (content = 64 symbols): uniform-chance `acc = 1/64 = 0.015625`; learning signal ≥ **0.0625** (4× uniform); pass (recall) ≥ **0.5** (clear marker transplanted).
- E2c associative recall (16 keys/values): uniform-chance `acc = 1/16 = 0.0625`; learning signal ≥ **0.25** (4× uniform, protocol E2c rule); pass ≥ **0.5**.
- E9a char-LM efficiency claim (charter rule): DFN-1 vs GRU advantage counts only at quality within **0.15 BPB** at equal tokens, ≥3 seeds, and ≥**1.5×** on some single metric; smaller ratios reported as "no advantage demonstrated".
- E1 Markov: pass = held-out accuracy > empirical-transition (order-k, fitted on train) line + 2 sd across 3 seeds.

## 1. Calibration (unscored, seed 0, discarded from comparisons)

Measured 2026-12-04 on the WU4 sandbox (2 vCPU, 4.1 GB RAM, Python 3.12.16, NumPy 2.1.3, float32):
- DFN d=64: **31,217 train tokens/s**, peak RSS 121.1 MB (60k-token calibration run).
- GRU d=64: **150,609 train tokens/s**, peak RSS 53.5 MB.

## 2. Frozen budgets (derived from calibration; binding)

| Experiment | Task | Budget | Batch×Window | Seeds | Systems |
|---|---|---|---|---|---|
| E1 | markov k∈{1,2,4} | 500 updates = 1,024,000 stream tokens | 32×64 | {1,2,3} | DFN-1, GRU |
| E2a | copy64 | **2,000 updates** = ~4.13M stream tokens (~32k episodes) | 16×129 | {1,2,3} | DFN-1, GRU |
| E2b | delayed (D∈{8,16,32,64} interleaved) | **2,000 updates** | 16 (padded episodes) | {1,2,3} | DFN-1, GRU |
| E2c | assoc | **2,000 updates** = ~1.73M stream tokens (~64k episodes) | 32×27 | {1,2,3} | DFN-1, GRU |
| E9a | lm_char (Tiny Shakespeare) | **8,000,000** tokens = 3,906 updates | 32×64 | {1,2,3} | DFN-1 d=64, GRU d=64, **GRU d=78 (matched-mm)** |
| VIII | lm_word V≤4096 | 2,000,000 | 32×64 | {1} pilot | DFN-1 head=full vs head=sampled(K=256) |
| Opt | lm_char | 8,000,000 | 32×64 | {1} pilot | DFN-1 sgd vs adam (adam rows reused from E9a) |
| E10 | lm_char scale | 8,000,000 | 32×64 | {1} pilot | DFN-1 & GRU at d∈{32,96} |

**Budget-unit amendment (declared before any scored run):** the draft table expressed episode-task budgets in stream tokens copied from the Stage-2.6 record (120k). At the WU4 batch shape (16×129) that would be only ~58 optimizer updates, which is not a real optimization run for any system. Episode-task budgets are therefore defined in UPDATES as above (the stream-token equivalent is stated for comparability). This amendment was made before any scored run and does not touch any threshold. The Copy-64 memory-role invalidation bar (0.145 acc65 at 3 seeds, DFN vs GRU at equal budget) applies at the WU4 budget. Both systems always receive identical batch shapes, identical episode streams (paired by seed), and identical budgets.

Adam lr 3e-3 (β 0.9/0.95), SGD-CM lr 3e-3 momentum 0.9; warmup 100 updates; cosine decay to 10%; clip global-norm 1.0; float32; frozen-leaf TBPTT for stream tasks; fresh zero state per window for episode tasks; eval every 200 updates (diagnostics only); checkpoint every 1000 updates.

## 3. Metrics recorded per run (full vector, binding)

Parameters (count, bytes); state scalars; tokens trained; updates; train wall-clock (s, perf_counter); **training tokens/s** (sustained over the whole run, train phases only); **generation tokens/s** (measured separately by benchmarks/bench_generate.py on the final checkpoint); peak RSS (resource.getrusage, MB); site-counted op totals per window (7 categories) during the declared counting windows + analytic per-token formulas (exact); held-out metrics per task (BPB/acc/acc8/pvalid per above); final train loss; environment record. Training tokens/sec and generation tokens/sec are NEVER combined.

## 4. Pre-declared outcome categories

- E2a/E2b rows at or below 0.125 acc65 are reported as *not demonstrating delayed recall* (no euphemisms).
- E9a rows report BPB with mean ± sd over 3 seeds; the equal-quality efficiency verdict uses the GRU d=64 row and the GRU d=78 matched-mm row.
- If the 99.99% compute-reduction target is not reached (it is not expected at this scale), the final report states this plainly and reports the strongest verified ratios with their conditions.
- Any run that crashes or fails to learn is preserved as a failed-experiment record, never deleted.

## 5. Deviations from the Stage-1 protocol (declared)

1. E2d (count-then-emit) is deferred — E2b/E2c cover the long-range ladder within budget; recorded as NOT RUN with reason.
2. E3 (PC settling economics) is not run — Candidate C was not selected (spec Part A); its falsification path is recorded in the spec.
3. E8 compositional instruments are deferred (budget); E2c + held-out LM splits serve as the generalization instruments for WU4. Recorded honestly as incomplete coverage of the charter ladder.
