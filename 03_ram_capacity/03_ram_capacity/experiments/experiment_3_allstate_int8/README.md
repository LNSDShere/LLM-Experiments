# experiment_3_allstate_int8 — README

Round 03_ram_capacity. Idea: **One-Stack Low-Bit Training State** (P4_PACKRAT). Spec source:
funnel.md top-5 spec #3. Built directly by the orchestrator after three sub-agent timeouts.

## What it is

A 2000x5000 linear regression (10M effective params, seed 7, 120 Adam steps) trained with ALL
persistent optimizer state in low bit-widths: int8 weights + per-block fp32 scales, int8 first
moments, 4-bit-exponent packed second moments (16 doublings per block, nibble-packed), transient int8
gradients with per-block-mean fp32 error feedback, stochastic rounding on every quantized write-back.
Compute dequantizes to fp32 (storage is the metric, not arithmetic).

## Measured result (results.json / run_log.txt)

- Baseline dense fp32 Adam: **16.0768 B/param** (tracemalloc delta around actual allocations).
- Prototype low-bit stack: **2.6936 B/param** -> **5.97x storage reduction** (measured).
- Loss: baseline 2.877 -> 0.000006 (strict, 8 up-steps). Prototype **1.869 -> 1052.7 (DIVERGED)**,
  81 up-steps. Final-loss gap: +1052.7.
- Acceptance: **passed=false**. Evidence level: MECHANISM_TESTED (storage claim measured; learning
  claim not demonstrated).

## Honest findings (three stabilization attempts, all measured)

1. fp32 error feedback was reduced to per-block mean (storage win, kept).
2. Updates clipped to 3x lr (safety rail) — divergence unchanged.
3. Second moments warm-started from the first gradient + relative epsilon
   (0.05*sqrt(block scale)) to remove the early-step amplifier — divergence unchanged
   (deterministic seed reproduces the same failure).

## Conclusion (honest)

A fully-quantized Adam stack with exponent-only second moments **did not train on this toy** at any
attempted stabilization: the m/v ratio computed from two independently-quantized streams is
systematically biased. This is exactly the failure mode the EGC guard exists for: the storage cut is
real (5.97x) but the learning-quality clause fails, so the mechanism cannot be claimed as an advance
without a redesigned quantization scheme (e.g. per-block m scales matched to v scales, or QAT-style
update modeling). The 16 B/param -> 2.69 B/param storage number stands as a measured bound on what the
bit-budget COULD be if the optimizer math is fixed.
