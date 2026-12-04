# FAILURES OR LIMITS — Experiment 2 (diagonal SSM / S4D-LRU-style)

## Honesty checklist
- **Micro-scale:** 181k params, 2 layers, d=128, 2000 training steps on 852 KB of text.
  This demonstrates that the MECHANISM learns better-than-bigram byte statistics; it does
  NOT demonstrate language ability, long-document coherence, or scaling behavior.
- **NumPy/vectorization honesty:** all wall-clock numbers are NumPy-on-NumPy-Blas on a
  2-core Xeon sandbox shared with 4 concurrent training jobs. A tuned scalar C
  implementation on the target Pentium-class laptop would be SLOWER than this sandbox in
  absolute terms; conversely, our Python-loop overhead (~20 NumPy calls per token step)
  inflates per-token wall-clock vs what a fused C loop would achieve. Op counts are
  algorithm-level (MACs/adds the algorithm executes) and are the honest cross-mechanism
  currency; wall-clock speedups measured here understate neither side fairly — they are
  simply NOT transferable.
- **No AVX2/VNNI tricks:** the algorithm is plain MACs on float32; portable scalar-friendly.
- **Single domain:** one English-ish text corpus (GPL/PG-style) + a synthetic long-range
  probe. No claim about other domains.
- **Short training:** 2000 steps ~ 2.1M tokens seen (~2.5 epochs-equivalent in random-crop
  terms). Loss is still visibly decreasing at stop — undertrained by design (budget).

## What failed / was fixed during development (reported, not hidden)
- Two BPTT gradient bugs caught by finite-difference checking BEFORE training:
  (1) missing gradient for the learnable output scales `C^l` (dC = dY*(1-y^2)*s);
  (2) the mixer path's gradient into the embedding row was being overwritten by layer 1's
  input gradient. Both fixed; post-fix check: all sampled coordinates agree in absolute
  error < 1e-4; worst relative error (1.3e-1) occurs only where the true gradient is ~3e-7.
- `bytes` objects don't support fancy indexing in NumPy — first training launch crashed;
  fixed by converting the corpus to an int array.

## What this does NOT prove
- **99.99% arithmetic cut is NOT proven.** At this scale the measured mechanism-level cut
  vs softmax attention at context 64 is ~2.4x per mixing layer (ANALYTIC, MACs), growing to
  ~9.6x at context 1024; the state-memory cut (fixed 512 B/layer vs a KV cache growing
  linearly) is unbounded. The 99.99% program target needs the whole stack (byte vocab,
  sparsity, precision, training-side cuts) composed — one mechanism contributes its factor.
- **Long-range recall is NOT solved.** The probe's RECALL items sit 64-384 bytes after
  their code. With baseline decay a~0.82-0.85 the per-channel half-life is only ~3.5-4.5
  tokens; input-dependent decay must push `a` toward ~0.99+ (half-life ~70 tokens) to
  bridge a 395-byte gap, and 600 probe continuation steps at d=128 do not establish that
  robustly. The zero-shot probe number and the probe-trained number are both reported in
  RESULTS.md, clearly labeled; neither should be read as "solved long-range modeling".
- **State "bounded" means bounded in SIZE and MAGNITUDE, not that it retains arbitrary
  information for 1000+ bytes.** The convex-combination bound guarantees no blow-up; it
  equally guarantees exponential forgetting when `a<1` — long memory must be earned by the
  learned decay, not granted by the form.
- **Full `W_g` (d x d) is a cost choice,** not a necessity: ~50% of the per-layer MACs go
  to the gating matvec. A diagonal-banded `W_g` (as in LRU) would roughly halve layer cost;
  we kept full-dense at d=128 per the spec and flag the lever.
- **No comparison runs were done against an actual trained attention baseline** at this
  scale; the attention comparison is ANALYTIC op accounting at equal width, not a measured
  quality/speed race.
- **Training-window state is zero-initialized** (random crops). Streaming eval carries
  state properly; but the train/eval state mismatch is a real (if standard) gap.
- **Batch-1 generation speed in NumPy (~1-3k tok/s measured)** is dominated by Python/NumPy
  call overhead, not arithmetic; do not read it as the mechanism's ceiling.

## Micro-scale caveats
- Val loss < bigram (2.6417) is claimed as "learning demonstrated" per protocol; the margin
  at this scale is not evidence of useful language modeling.
- The probe val reset rule (`b"\n\n"`) never fires (probe has no blank-line separators), so
  probe eval carries state across the whole 77 KB stream, including across docs.
- Peak RSS measured via `resource.getrusage(ru_maxrss)` includes the Python + NumPy runtime
  (~80-120 MB floor) — not just model footprint.
