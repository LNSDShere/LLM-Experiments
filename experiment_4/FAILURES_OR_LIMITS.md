# FAILURES, LIMITS, AND HONESTY — Experiment 4 (ternary weights)

## What this does NOT prove

* **No 99.99% claim.** This micro-prototype demonstrates ONE mechanism (ternary weights ⇒
  multiply-free matvecs + ~2 bits/param) at 131K params on 850 KB of text. It does not establish
  anything about large models, long training, or the full arithmetic-reduction program.
* **NumPy wall-clock does not show the mechanism's win.** NumPy vectorization favors dense code:
  ternary-as-dense matvec ≈ dense fp32 matvec (1.7 µs vs 1.9 µs MEASURED — parity, not speedup),
  and the literal add/skip kernel in Python is ~4,700× slower than BLAS (interpreter-bound). The
  win (0 multiplies, 39,201 ops/token = 15.0% of dense flops, 27.7× less weight traffic) is
  ANALYTIC and would need add/skip kernels in scalar C on the target laptop to materialize
  wall-clock. Both sides are quantified in RESULTS.md.
* **No SIMD tricks claimed.** Algorithm assumes SSE-era scalar execution at most; no AVX2/VNNI.
* **Single domain, small corpus.** Trained/evaluated on one ~947 KB English license-text corpus.
  No code/multilingual/structured-text coverage.
* **Short training, micro scale.** 2000 steps ≈ 2.4 epochs, 2.05M tokens, 104 s wall. val loss is
  still improving at the end (val[:2000] 2.0797 and falling); absolute numbers are not comparable
  to real LMs.
* **Generation quality is weak.** Greedy decoding produces repetitive loops ("...conteres on the
  conteres...") — typical for a small RNN under greedy sampling. **Learning is claimed from
  held-out val loss (2.19 < bigram 2.64), not from sample fluency.** No synthetic-task results are
  presented as natural-language ability; the val set is real held-out text from the shared corpus.
* **Bounded-state claim is structural, not long-range proven.** The state is a fixed 512-byte h
  vector (tested equal for seq-len 128 vs 1024), and training carries state across chunks — but
  the long-range probe was NOT run (needs in-domain training on the probe corpus; a main-corpus
  model on probe data would measure domain shift, not state quality).

## Honest findings that a naive reading would miss

* **The latent fp32 tensor is NOT "the fp model".** With train-at-deploy-precision (STE), the
  latent is only the optimizer substrate: evaluated raw in fp it scores 2.79 (worse than the
  quantized 2.19!), and even alpha-rescaled it scores 4.61. The trained *function* lives in the
  ternary pattern. The correct fp reference is the same-seed fp32-forward control (2.03).
* **Post-training ternarization fails badly.** Ternarizing the fp control without QAT costs
  +1.13 nats/byte (3.17). Ternary weights require train-at-deploy-precision — the quantization
  is a constraint to optimize under, not a compression step to apply afterwards.
* **The precision cost is real but modest**: +0.158 nats/byte (7.8% relative) vs the fp control.
* **Backward is NOT multiply-free.** Only inference is. STE backward is dense (131K MACs/token);
  ternary cuts inference arithmetic + storage + traffic, not training compute.

## What failed / deviations

* Initial expectation "nnz fraction 50–60%" held for the recurrent/output matrices (56–59%) but
  the two input lookup tables compressed to 37–42% (overall 48.6%). Not a failure — just where
  the rows' weight distributions landed — but the spec's expected range is reported honestly.
* No training instability was observed (grad clip 5.0 never had to rescue a divergence visibly);
  the clip was kept as cheap insurance.
* Wall-clock measurements were taken while 4 sibling experiments trained/evaluated concurrently
  on the 2-core sandbox: train throughput varies run-to-run (generation 7.7–11.9K tok/s across
  runs). Sustained numbers from the full run are reported; contention is part of the environment.
* The long-range probe was deliberately skipped (reason above) rather than reported misleadingly.

## Honesty checklist (per shared brief §8)

- [x] Micro-scale caveats stated (131K params, 947 KB corpus, 2.4 epochs).
- [x] NumPy/vectorization overhead stated both directions (dense favored; Python kernels misleading).
- [x] No AVX2 assumed; SSE-era scalar design.
- [x] Single-domain caveat stated.
- [x] Short-training caveat stated.
- [x] Model BEATS bigram (2.1884 < 2.6417 val; 2.2437 < 2.6417 test) → "learning demonstrated" is claimed on held-out loss only.
- [x] No synthetic-task results presented as natural-language ability.
- [x] MEASURED vs ANALYTIC separated everywhere (RESULTS.md).
