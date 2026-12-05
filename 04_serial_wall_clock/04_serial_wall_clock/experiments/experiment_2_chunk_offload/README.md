# experiment_2_chunk_offload — P1 IRONCACHE "Amdahl-honest Chunk Offload"
Round: 04_serial_wall_clock · Task: PR4-2b

## Mechanism
GRU-style cell, d=128, T=4000 sequential steps, float64, BLAS pinned to 1 thread.
- **Baseline**: naive per-token numpy loop — input transform AND recurrence interleaved per token (natural style).
- **Prototype**: identical math; the whole input-side map `X @ W` (all T steps) is precomputed as ONE batched GEMM outside the loop; the loop keeps ONLY the recurrence (`h@Uz`, `h@Ur`, `(r*h)@Un` + elementwise).

## Amdahl reasoning (measured on this machine)
Per-token executed ops (identical both variants, analytic count = 198,528 FLOPs):
- input side: 3 × 2·D·D = 98,304 FLOPs (≈ **49.5%** of executed ops)
- recurrence: 3 × 2·D·D = 98,304 FLOPs
- elementwise (gates, update): ≈ 15·D = 1,920 FLOPs

By FLOPs the offload can only remove the input side → naive ceiling 1/(1−0.495) ≈ 2.0x.
**But FLOP share ≠ time share**: at d=128 each per-token numpy call costs ~1–3 µs of interpreter/
dispatch overhead regardless of its ~32k FLOPs, so the elementwise+call overhead dominates the loop.
Measured here: baseline 106.8 ms (26.7 µs/token), prototype loop 79.8 ms → the input side is only
~25% of loop *time*. Free-offload ceiling probe measured **1.34x**; paying the real GEMM (8.2 ms)
gives **1.21x**, serial fraction after **0.907**. A prior measured run of this mechanism reported
~1.87x (ceiling ~2.07x) on a setup where the input side carried ~half of loop *time*; on this
machine/implementation the overhead-bound loop shrinks that share, so the FAIL at the ≥5x bar is
even more decisive. Either way the bottleneck is the serial recurrence, not the input map.

## Results (measured, see run_log.txt / results.json)
Baseline 37,465.9 tokens/s vs prototype 45,463.5 tokens/s → **1.213x** (acceptance ≥5x: **FAIL**,
honest). Serial fraction 1.000 → **0.907**; free-offload ceiling **1.338x**. Fidelity
max|diff| = 3.6e-16 ≤ 1e-6 (PASS). HONEST ABSOLUTE TABLE (labeled *analytical estimate*): 1e25 FLOPs
on a 5e9 FLOP/s Pentium uncut ≈ 6.34e7 years; at serial cuts 1e-2 / 1e-4 / 1e-6 / 1e-8 →
6.34e5 / 6.34e3 / 63.4 / 0.634 years — even a 1e-8 serial cut leaves ~0.63 years on that core.

## Honest limitations
- **Generation evaporates the hoist**: in autoregressive decoding `x_t` is the embedding of the
  token emitted at step t−1 — future inputs are *not known ahead*, so the batched GEMM cannot be
  precomputed and the offload collapses back to a per-token matvec.
- Offload covers only ~half the executed ops → Amdahl ceiling ~2x, far under the 5x bar.
- At d=128, per-token Python/numpy call overhead (not FLOPs) dominates; findings are for this
  small-d CPU regime only.
- The absolute-years table is analytical, not measured.

## Run
```
cd experiments/experiment_2_chunk_offload && python3 prototype.py > run_log.txt 2>&1
```
(~2 s; writes results.json from the same medians printed to run_log.txt.)
