# RESULTS — Experiment 3 (k-WTA top-k activation sparsity + activity-gated sparse updates)

Windowed byte LM (V=256, W=64-byte constant window), 2 hidden layers (256→256, k-WTA K=32 of 256
per layer), trained from seeded random init (seed 1337, batch stream 1340), pure NumPy, CPU only.
**This is a WINDOWED model (bounded 64-byte window), not a recurrent memory** — information more
than 64 bytes back is inaccessible by construction.

**Learning demonstrated:** val 2.4954 nats/byte < bigram 2.6417 (shared protocol, held-out val).

All numbers below are MEASURED on this sandbox unless marked **ANALYTIC** (algorithm-level op
counts computed exactly from shapes/formulas). Sources: `logs/eval_results.json`,
`logs/train_summary.json`, `logs/dense_control.json`, `logs/gen_stats.json`,
`logs/finisher_remeasure.json`, `logs/train_log.csv`.

---

## 1. Headline: executed ops per token, sparse vs dense (ANALYTIC, exact from shapes)

| phase | sparse (executed) | dense (same shapes) | cut |
|---|---|---|---|
| forward MACs | 32,768 (L1 gather 64×256 = 16,384; L2 32×256 = 8,192; readout 32×256 = 8,192) | 4,325,376 (64·256·256 + 256·256 + 256·256) | **132.0×** |
| backward MACs | 49,152 (dW1 16,384; dh1/dW2 8,192+8,192; dh2/dW3 8,192+8,192) | 4,456,448 | **90.67×** |
| update ops (7 Adam ops/entry) | 234,752 (33,536 active entries: W1 16,384 + W2 8,192 + W3 8,192 + biases 768) | 30,283,008 (4,326,144 × 7) | **129.0×** |
| **training total/token** | **316,672** | **39,064,832** | **123.36×** |
| **inference total/token** | **32,768** | **4,325,376** | **132.0×** |

Corroborating MEASURED wall-clock numbers (environment-dependent — see §5 caveats):

- Training throughput, same sandbox + concurrent-load conditions, identical batch stream:
  sparse **714.8 tok/s** (12,000 steps × batch 16 in 285.7 s) vs dense width-matched control
  **86.3 tok/s** (1,500 steps in 287.2 s) → **8.3× training wall-clock throughput** (MEASURED).
  The gap between 8.3× wall-clock and 123× executed-op cut is NumPy per-call overhead on the
  sparse path (thousands of tiny gather/top-k calls) — documented honestly below.
- Forward wall-clock, batch 256: original evaluation run (under 5-way concurrent training load):
  sparse 0.064 s vs dense 0.366 s → **5.7×**; finisher re-run on the unloaded sandbox:
  sparse 0.0128–0.0144 s vs dense 0.0159–0.0176 s → **1.1–1.4×** (5 reps, mean 1.2×).
  Dense BLAS degrades far more under core contention than the sparse gather path, so the
  wall-clock *ratio* is load-dependent; the robust claim is the ANALYTIC op table above.
- Sparse == dense execution equivalence (MEASURED): masks identical, max abs logit diff
  **9.5e-06** (fp32 round-off) on a real val batch; gather-matvec z1 diff 5.96e-07 (tests T4b).

## 2. Measurement table (brief §6 format)

| metric | value |
|---|---|
| total params | **4,326,144** (W1 16384×256 = 4,194,304; W2/W3 2×65,536; biases 768) — exceeds brief's 1.5M guideline, cause disclosed in FAILURES_OR_LIMITS.md |
| active params per token | forward-touched weight entries: **32,768 = 0.76%** of total; optimizer-touched entries (incl. biases): 33,536 = 0.78%; measured fraction of ALL params with nonzero weight update per training step (batch 16): **6.76%** (mean of last 500 steps), nonzero-grad fraction 2.22% (row-granular Adam updates whole rows incl. momentum-carryover columns) |
| weight bytes | **17,304,576 B = 16.5 MiB fp32** (32 bits/param, not quantized) |
| state size per token | persistent **64 B** (the window); transient workspace 1,536 B; **total constant 1,600 B**, sequence-length independent (tested at 128/1024/200/2000) |
| training tokens/sec (MEASURED, sustained) | **714.8 tok/s** (192,000 tokens / 285.7 s; batch 16; under concurrent sandbox load) |
| generation tokens/sec (MEASURED, greedy, batch 1) | **16,480 tok/s** over a 2,000-byte re-measure (finisher; short-sample original: 20,928 tok/s @ n=200, wall 0.01 s — noisy); per-token path = full sparse forward + window shift |
| arithmetic ops/token at inference | ANALYTIC, table above: 32,768 MACs sparse vs 4,325,376 dense (**132×**), plus ~256·2 top-k compare ops and ~768 softmax ops (common to both) |
| training ops/token (fwd+bwd+update) | ANALYTIC, table above: **316,672 vs 39,064,832 (123.36×)** |
| memory traffic/token (ANALYTIC, fp32, weights only, 1 pass per touched array) | inference: sparse reads 32,768 entries × 4 B ≈ **128 KiB/token** vs dense 4,325,376 × 4 B ≈ **16.5 MiB/token** (132×). Training: sparse ≈ fwd reads 128 KiB + bwd reads ~128 KiB + grad writes ~128 KiB + Adam read/write m,v,P ≈ 33,536×4 B×6 ≈ 787 KiB → **≈1.1 MiB/token**; dense ≈ 3 weight-matvec passes + 3 grad writes + 4 Adam passes over 4.33M entries × 4 B ≈ **≈135 MiB/token** (≈123×) |
| val loss (MEASURED) | **2.4954 nats/byte** vs uniform 5.5452 / unigram 3.2731 / bigram 2.6417 → beats bigram by 0.146 (5.5%); beats unigram by 0.778 |
| test loss (MEASURED) | **2.5468 nats/byte** (held-out test split, same protocol) |
| spec-budget checkpoint (step 3000) | val **2.9266** — beats unigram, does NOT beat bigram (honest: at the ~3000-step budget learning was real but below the bigram bar; the final 12,000-step model is the headline) |
| long-range probe (secondary) | **2.7842** vs probe bigram 1.7173 — *worse than bigram, as expected*: RECALL targets are 64–384 bytes back, beyond the 64-byte window. Reported as the honest window limitation, NOT a success metric |
| dense width-matched control | ReLU, same shapes/batches/optimizer: val(full) 2.7191 @ 1,500 steps / 287 s; at iso-wall-clock the sparse model (12k steps/286 s) reaches 2.4954. Dense updates 100% of params/step vs sparse 6.76% |
| peak RSS (MEASURED, resource.getrusage ru_maxrss) | training **142,424 KiB = 139.1 MiB** (dense control 187,808 KiB = 183.4 MiB); eval phase 141,092 KiB. Far under the 1 GB cap |
| test hardware | 2 cores (`nproc` = 2), Intel(R) Xeon(R) Processor (sandbox), 4 GB RAM; shared 2-core box, 5 prototypes ran concurrently during original training |

## 3. Learning curve (MEASURED, val 4,000-byte subset every 500 steps)

3.3943 (500) → 2.8607 (3000) → 2.5462 (7500) → 2.4162 (12,000); full val 2.4954, test 2.5468.
Monotone decrease through step ~10,000 with mild noise (2.4687 @ 10,500); 12k steps chosen after
wall-clock came in at 4.8 min (far below the 10–20 min budget); step-3000 checkpoint committed.

## 4. Correctness checks (MEASURED, tests/test_core.py — 8/8 PASS on finisher re-run)

T1 determinism (identical first 100 generated bytes, sampled + greedy) · T2 bounded state
(64 B at lengths 128/1024/200/2000) · T3 checkpoint roundtrip (identical val loss on 2,000 B:
5.542424) · T4a k-WTA keeps exactly K=32 true top-|z| winners · T4b gather == dense-restricted
(z1 diff 5.96e-07, identical masks) · T4c straight-through gradient: 36 frozen-mask finite-
difference checks, max rel err **2.23e-06**; non-winners and inactive rows EXACTLY zero grad ·
T4d activity-gated updates leave inactive rows bitwise unchanged · T4e fraction updated/step
< 20% (measured 2.3% on a fresh step). Fresh-extract verify_checkpoint.py: PASS (determinism,
bounded state, 2,000-byte val 2.3952 vs bigram-on-slice 2.6464).

## 5. MEASURED vs ANALYTIC — explicit separation and caveats

- **MEASURED**: val/test/probe losses, baselines, dense-control losses, tok/s (train/gen),
  wall-clock times, RSS, frac-updated, dense-equivalence diffs, all test outcomes.
- **ANALYTIC**: the op table (§1) and memory-traffic estimates (§2) — computed exactly from
  shapes and formulas at the ALGORITHM level (MACs/adds/compares the algorithm executes), with
  `adam_ops_per_entry = 7` as the declared per-entry Adam cost.
- **NumPy/vectorization honesty (both directions)**: (a) the sparse path is penalized by NumPy
  per-call overhead on small arrays (thousands of gathers/top-k calls on ≤1024-row blocks), so
  its wall-clock *understates* what a tuned scalar C implementation would achieve on the target
  Pentium-class laptop; (b) the dense path benefits from BLAS SIMD (and from an idle machine)
  that the target laptop (SSE-era assumptions) would not have, so dense wall-clock here is
  *faster* than the target's reality. The 132×/90.7×/129× op cuts are the transferable claim;
  wall-clock ratios (5.7× under load, 1.2–1.4× unloaded fwd; 8.3× training throughput under
  load) are corroboration, not proof, and are load-dependent on this shared 2-core sandbox.
