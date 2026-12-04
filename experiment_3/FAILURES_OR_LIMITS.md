# FAILURES OR LIMITS — Experiment 3 (k-WTA sparse LM)

## Honesty checklist

- **What this does NOT prove.** This is a 4.33M-parameter, 64-byte-window, ~12k-step
  NumPy prototype trained on 852 KB of text. It does NOT demonstrate that k-WTA +
  activity-gated updates scale to real LM sizes, that the 132× forward op cut
  transfers to a GPU/SIMD setting (where dense BLAS matmuls are extremely fast and
  sparse gathers lose their advantage), or that 99.99% arithmetic reduction is
  achievable. It demonstrates the MECHANISM: executed ops track active indices,
  the straight-through gradient is exact for hard top-k, and the optimizer only
  touches co-active rows.
- **Window model, not memory.** The model's entire state is the last 64 bytes
  (64 B persistent + 1600 B constant workspace). It cannot carry information beyond
  64 bytes by construction. We honestly label it a bounded-window model; the
  long-range probe result reflects this (see RESULTS.md).
- **NumPy overhead caveat (both directions).** Wall-clock numbers in this sandbox do
  NOT transfer to the target Pentium-class laptop:
  - Inflating sparse speed: our per-step time is dominated by NumPy call overhead on
    small arrays (gathers of 64–1024 rows, top-k on 256-wide rows). A tuned scalar C
    implementation on the target laptop would make the sparse path MUCH faster
    relative to NumPy.
  - Inflating dense cost: dense matmuls here hit BLAS SIMD that the target laptop
    (SSE-era, no AVX2 assumptions) would not have. The honest comparison is the
    ANALYTIC op table (algorithm-level MACs), with wall-clock as corroboration only.
- **Param budget deviation (disclosed).** Total params = 4,326,144 (17.3 MB fp32),
  which exceeds the brief's ≤1.5M guideline. Cause: the assigned minimal-viable spec
  fixes the input at 64·256 = 16384 dims with hidden width 256 (K=32 of 256), and
  W1[16384×256] alone is 4.19M params. We kept the spec's shapes (changing d1 to
  ~90 would have violated "implement this") and note that per-token ACTIVE params
  are ~33.5K (0.78%) and peak RSS is ~140 MB, far under the 1 GB cap. A 1.5M-compliant
  variant (d1=64, K1=8) was not run for comparability with the spec.
- **Step count deviation (disclosed).** The task suggested ~3000 steps; we trained
  12,000 because wall-clock was far below the 10–12 min cap (see RESULTS.md) and the
  3000-step checkpoint was still above unigram-level loss. The step-3000 checkpoint
  is committed (`model_budget3000.npz`) and its val loss reported alongside, so the
  budget-conformant result is visible.
- **Single domain, real held-out text.** Val/test are the shared positional 90/5/5
  splits of the corpus (real text). No synthetic-task numbers are presented as
  language ability. The model's generations at this scale are babble with local
  structure (see logs/generated.txt) — we do not claim otherwise.
- **Tie-breaking in top-k.** `np.argpartition` breaks magnitude ties arbitrarily but
  deterministically for identical inputs; gradient through the mask is not defined
  at exact ties (measure-zero event, does not occur in our runs' finite-difference
  checks).
- **Fraction-updated measurement.** Counts entries with |Δw|>0 per step (momentum can
  move a few extra entries inside active rows beyond this step's gradient support);
  we also report the gradient-support fraction. Both measured on the running average
  from the training log.
- **Baseline fairness.** Uniform/unigram/bigram numbers come from the SHARED
  `eval_protocol.py` (statistics from train split only, add-α=0.1 smoothing). The
  dense control uses identical shapes, batches (same sampling seed), optimizer and
  lr — only the execution (dense matmuls + ReLU + dense Adam) differs.

## What failed / was adjusted during development

- Initial finite-difference gradient test compared against the FULL loss; near-tie
  k-WTA boundaries can flip the winner set under ±ε perturbation, contaminating the
  numeric gradient. Fix: the straight-through gradient is formally the gradient of
  the FROZEN-mask network, so the test now finite-differences the frozen-mask loss
  in float64 (max rel err 2.2e-6). This is the mathematically correct target.
- First 600-step smoke run: val@4000B ≈ 3.37 nats/byte (worse than unigram 3.2731)
  — insufficient training, not a mechanism failure; motivated the 12k-step schedule.

## Known risks not fully retired

- If a tuned k-WTA implementation on real hardware keeps the same wall-clock
  advantage is unproven; our evidence is analytic op counts + NumPy wall-clock
  corroboration (forward path ~N× faster — see RESULTS.md for the measured factor).
- Activity-gated Adam at row granularity slightly changes optimizer dynamics vs
  dense Adam (untouched rows keep stale moments). We did not observe instability,
  but this is a real semantic difference, disclosed here.
- The long-range probe (filler stretches 64–384 B) is beyond the 64-byte window by
  construction; we report the probe number for completeness, NOT as a success metric.

## Finisher re-verification (Task 4-3f) — new findings, reported honestly

- **Wall-clock speedup is environment-dependent, not a stable number.** The original
  evaluation (run while 5 prototypes trained concurrently) measured the batch-256
  forward at **5.7×** sparse-vs-dense (0.064 s vs 0.366 s). The finisher re-run on the
  now-unloaded sandbox measured **1.1–1.4×** (5 reps, mean 1.2×: sparse 0.0128–0.0144 s
  vs dense 0.0159–0.0176 s). Dense BLAS degrades much more than the sparse gather path
  under core contention. We therefore present the ANALYTIC op table (132×/90.7×/129×)
  as the primary evidence and wall-clock as corroboration only. The training-throughput
  comparison (sparse 714.8 vs dense control 86.3 tok/s = 8.3×, same load conditions,
  identical batch stream) is a MEASURED same-environment fact, but it, too, embeds
  NumPy overhead and contention effects.
- **The spec-budget checkpoint does NOT beat bigram.** `model_budget3000.npz`
  (step 3000, the ~3000-step budget suggested by the task) scores val **2.9266** —
  better than unigram (3.2731) but **worse than bigram (2.6417)**. Learning at the
  budget checkpoint was real but below the success bar; only the final 12,000-step
  model (2.4954) demonstrates learning per the protocol. This required exceeding the
  suggested step count (disclosed above); wall-clock stayed at 4.8 min, inside the
  10–20 min budget.
- **Generation quality is babble.** Greedy decoding (200 bytes, in-domain prompt from
  the train split) produces locally plausible text that degenerates into space runs /
  modal-byte loops (`logs/generated.txt`). Expected for a windowed char-LM with argmax
  decoding; no language ability is claimed.
- **Generation tok/s re-measured.** The committed `gen_stats.json` (20,928 tok/s) came
  from a 200-byte sample with 0.01 s wall — too short to be stable. Finisher re-measure
  over 2,000 bytes: **16,480 tok/s** (batch 1, greedy, per-token path). Both recorded;
  treat 16.5k as the honest sustained figure.
- All deterministic results were reproduced exactly by the finisher: val 2.4954 /
  test 2.5468 / probe 2.7842 / budget3000 2.9266, dense-equivalence max logit diff
  9.5367e-06 with identical masks, and `tests/test_core.py` 8/8 PASS. No code changes
  were needed; no bugs were found in the delivered code.
