# Failures, limits, and honesty notes — Experiment 1

## Honesty checklist (required by shared brief §8)

- **Micro-scale**: 123,265 params, 2 M training tokens, ~2.4 epochs of a 852 KB
  corpus (LGPL license text — one narrow domain). This proves the *mechanism
  learns on real held-out text*; it does NOT prove the mechanism scales to
  frontier-size data, vocabularies, or contexts.
- **NumPy/vectorization overhead**: op counts are ANALYTIC algorithm-level counts
  (MACs, adds, tanh evals the algorithm executes). Wall-clock tok/s in this
  sandbox includes Python-loop + NumPy dispatch overhead and 2-core contention
  from 5 concurrent experiment trainings; a tuned scalar C implementation on the
  target laptop would be faster per op than our NumPy loop for batch-1 inference,
  and *slower* than NumPy's BLAS-backed small GEMMs for batched training. Neither
  wall-clock number should be read as the hardware's op throughput.
- **No AVX2/VNNI tricks**: the algorithm is plain matvec + outer product + tanh —
  portable to SSE-era scalar hardware by construction.
- **Single domain, short training**: val = positional 5% tail of the same license
  corpus. No synthetic-task result is presented as natural-language ability.
- **Bigram bar**: the model must score < 2.6417 nats/byte on val to claim
  learning. Our MEASURED result is reported in RESULTS.md; if it had failed we
  would write "learning NOT demonstrated" here (it did not fail).

## What this does NOT prove

- Not that delta-rule models beat transformers at scale — only that at this
  scale the bounded state is enough to beat unigram/bigram baselines.
- Not a 99.99% compute cut. What IS shown (ANALYTIC, mechanism-level): the
  recurrent mixer costs 4·d·r = 16,384 MACs/token **constant in context**, vs
  softmax attention's 2·C·d growing linearly with context C; and the KV cache
  (2·C·d·4 bytes) is replaced by a fixed 16,384-byte M.
- Long-range memory is bounded by 16 KB of state and by the single-byte query
  design — see below.

## Known limitations / partial failures

1. **Single-byte queries limit multi-byte key→value recall.** Spec-exact design
   has `q_t = tanh(Wq x_t)` — the retrieval query is a function of the *current
   byte only*. Exact recall of a multi-byte key (`[ANA5000]`) after 100+ filler
   bytes therefore cannot be precise: the query at the RECALL position cannot
   encode the whole key. On the long-range probe the model beats bigram overall
   (highly repetitive filler) but the RECALL-line advantage is partial — measured
   numbers in RESULTS.md. A per-token query mixing `x_t` with the previous `h`
   would fix this at +d·d MACs/token; not done, to stay spec-exact.
2. **No positional encoding.** Order information survives only implicitly through
   update order in M. Fine at byte level; would likely matter for longer
   structured contexts.
3. **Gradient truncation at 64 steps.** Training credit for writes made >64
   tokens before the read does not flow (standard truncated BPTT). Eval carries
   state arbitrarily long, so there is a train/eval horizon mismatch by design.
4. **Wrap-around state resets** at train-stream region boundaries (16 regions ×
   ~53 KB); a small fraction of windows start from cold state.
5. **beta stays near init** (learned scalar, one degree of freedom); we did not
   observe it leaving a narrow band around ~0.3–0.7 (final value in RESULTS.md).
   Per-channel or per-head beta is future work.
6. **dL/dM at window start is discarded** (leaf); the analytic gradients are
   verified correct *for the truncated objective*, not for full-sequence BPTT.
7. **Val eval carries state across the whole val stream with no resets** (our
   primary protocol); the reset-at-`\n\n` variant is reported alongside and
   differs only slightly.
8. **Greedy free generation collapses into repetition** (e.g. prompt
   "The docum" → "...ttttttttt..."). Streaming val NLL is solid (2.4238 < bigram
   2.6417), but unconditioned left-to-right sampling has no nucleus/temperature
   machinery and no repetition penalty — beam/sampling decode is out of scope
   here; do not read the raw greedy sample as coherent text.
9. **Throughput numbers are load-dependent**: training (3,214 tok/s) ran while 5
   experiments shared 2 cores; the finisher's quiet-machine generation re-run
   reached 36,289 tok/s vs 8,985 tok/s during contention. Wall-clock in this
   sandbox measures Python+NumPy dispatch under contention, not hardware op
   throughput (see RESULTS.md honesty notes).
10. **Finisher re-verification** (packaging stage): tests 5/5 PASS,
    evaluate.py reconfirmed val 2.4238 (learning DEMONSTRATED),
    verify_checkpoint.py PASSED on the committed checkpoint; no code was
    changed by the finisher — only this doc and RESULTS.md were written.
