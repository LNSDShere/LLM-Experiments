# FAILURES_OR_LIMITS — LNS-1 (WU5)

## What was attempted and FAILED this session (first-class results, preserved)

1. **Diagonal-gate lever (O(d) gate cost) FAILED quality parity**: +0.132 nats/B vs the
   dense-gate reference (tie band 0.022). experiment_2 flagged this as its "documented
   next lever"; measured here inside a real learning system, the full d x d gate is
   load-bearing at d=128. The 1.28x MAC cut does not pay. Hypothesis for Level 2: the
   lever may pass at larger d (capacity), re-test before retiring.
2. **Low-rank head lever FAILED parity in both forms**: r=32 stacked on the (already
   failing) diag gate: +0.017 (within band but moot); r=16 on the dense gate (clean
   control): +0.058 (outside band). The R05-E2 result (50.6x head-op cut at KL 0.008 at
   V=16,384) does NOT transfer to "learn-from-scratch at V=256": with a byte vocabulary
   the head is small and its full-rank logit structure is worth more than the cut.
3. **GRU-64 FAILED on this corpus** (val 1.939 vs 1.731/1.733 for the d=128 family): at
   1.73 MB of training text the capacity curve has moved up; WU4's d=64-optimal regime
   does not transfer to this corpus size. Not a bug — a data-size finding.
4. **Full long-range recall NOT demonstrated**: the probe's carried-state gain (+0.069
   nats gru128) is real but partial; absolute code-byte NLL ~1.56 nats >> 0. Neither
   family solves the probe at this budget. experiment_2's honest negative stands, now
   with a strictly stronger (positive-direction) partial result.
5. **Catastrophic forgetting on continuation** (probe training): main-corpus val degrades
   1.72 -> 2.96 (gru128) / 3.30 (ssm_dense). No replay/regularization was used; cost
   documented, not hidden.

## Inherited from the fleet (rejected there, still rejected here)

- All R06 training-side accelerators (SVRG/KFAC/error-weighted sampling/surprise gates):
  failed their 1.5x absorption bars in their own prototypes; plain Adam kept.
- R04 cumprod-scan and A^k-jump: slower than the plain loop in numpy; sequential
  recurrence kept.
- R01 coarse-fine tiered reads: certified bounds too loose for i.i.d.-ish weights; failed
  in its own prototype.
- R01 ternary weights: fidelity was only demonstrated against ternary-structured
  teachers; adopting it for a learned LM remains an unmeasured leap and was NOT done.

## Honesty checklist for this session's numbers

- **Micro-scale**: 165k parameters, 2.048M training tokens, ~1.2 epochs-equivalent over a
  1.73 MB corpus. Loss is still visibly decreasing at stop for the winner (2.05 -> 1.72
  val over the run; undertrained by budget design). Nothing here demonstrates language
  ability, coherence, or frontier-adjacent capability. The word-salad samples in
  RESULTS.md are shown at honest quality.
- **Selection on VAL; test reported but never used for decisions** (frozen rule).
- **3 seeds for the ladder**; scaling probe is 1 seed (declared); probe continuation is
  1 seed per finalist (declared).
- **ANALYTIC vs MEASURED labeled everywhere**; the 123x/9.6x attention factors are
  ANALYTIC mechanism accounting at equal width (from the fleet), not a measured race
  against a trained attention model at this scale. The only trained baselines are the
  in-family arms and the n-gram analytic bars (uniform/unigram/bigram/trigram, all
  measured on the actual held-out splits).
- **Batch-1 NumPy wall-clock is call-overhead-dominated** (~10-20 small numpy calls per
  token); generation tok/s numbers are NOT the mechanism's ceiling and are not
  transferable to a fused C implementation on the target laptop.
- **Trigram bar (0.502 nats/B)**: a sparse count table over 1.73 MB of text is a strong
  analytic reference that micro parametric models cannot approach; reported as context,
  not as a competition target (it is also a lookup-table, which the architecture rules
  forbid for the MODEL but not as a measurement baseline).
- **Owner's laptop unavailable**: all wall-clock/RSS numbers are 2-core Xeon VM numbers.
  Target-hardware validation remains NOT VERIFIED (standing limitation since WU4).
- **No pretrained anything**: every parameter originated from the documented seeded
  inits; the only external artifacts are the public-domain corpus files (sha256 recorded)
  and the NumPy runtime.
- **Bugs found and fixed during development** (caught by the E0 gates BEFORE any scored
  run): cache-dtype truncation that would have corrupted float64 FD checking; a
  batch-indexing bug in the SSM adjoint (Cfac[t] vs Cfac[:,t]); a batch-1 shape bug in
  GRU.step; two test-harness bugs (missing import; partial state in the hand-check).
  The FD gate passed at worst_abs ~1e-10 only after these fixes; no scored run predates
  the passing gate.
