# experiment_3_diag_scan — Closed-form Block Scan (Diagonal-gated)

**Persona:** P2_LOWRANK · **Round:** 04_serial_wall_clock · **Task:** PR4-3b

## Idea (variation of constants)

Diagonal-gated linear recurrence, `d=128` features, `T=4000` tokens:

```
s_t = gamma ⊙ s_{t-1} + u_t,   gamma ∈ (0,1)^d fixed per feature
```

Unrolling:

```
s_t = Σ_{k<=t} (Π_{j=k+1..t} gamma) · u_k
```

With prefix product `P_t = Π_{j<=t} gamma = cumprod(gamma)` (= `gamma^t` per feature), this is the classical **variation of constants** form:

```
s_t = P_t ⊙ Σ_{k<=t} u_k / P_k
```

so ALL `T` states come from three vectorized numpy ops — `cumprod`, `divide+cumsum`, hadamard product — instead of `T` strictly sequential steps. Serial depth collapses from O(T) Python-level iterations to O(1) kernel launches; **that collapse of serial depth is the entire mechanism of the speedup**.

## What is measured (run_log.txt / results.json)

- **Baseline:** sequential per-token float64 loop (in-place ufuncs, stores all T states), tokens/sec = median of 5 timed runs, BLAS/OMP pinned to 1 thread before numpy import.
- **Prototype:** closed-form cumprod/cumsum scan, same protocol.
- **Fidelity:** max relative elementwise error vs the sequential float64 reference, threshold `1e-5`.
- **Dead-end controls (both measured slower, reproduced this round):**
  - Hillis–Steele log-depth doubling ("strided") scan — 12 strided combine passes with extra temporaries vs ~6 closed-form passes; measured ~2× slower than the best closed form. Do not pursue strided variants for this class on CPU.
  - `cumprod`/`cumsum` along **axis 0** of a C-order `(T, D)` array — the accumulate walks the sequence axis with a `D*8`-byte stride (cache-hostile, no SIMD); ~25% slower than the contiguous-axis transposed form. Scan along the contiguous axis (`(D, T)` layout, `axis=1`) is the correct numpy formulation.
- **HONEST ABSOLUTE TABLE (analytical estimate):** years for 1e25 FLOPs on a 5e9 FLOP/s Pentium at sustained fractions 1e-2 … 1e-8 of peak. Pure arithmetic, deliberately independent of this machine's measurement.

## Measured outcome (this round, run_log.txt — honest FAIL)

On this CPU (numpy 2.1.3, 1 pinned thread, float64) the tuned in-place sequential loop costs ~1 µs/token (3.98 ms for T=4000 ≈ 1.00M tokens/s), which is *below* the closed form's extra memory traffic (transposes + cumprod/divide/cumsum/mul over ~56 MB): the best closed-form scan measured 12.26 ms ≈ 0.33M tokens/s = **0.32× (slower than the loop)**; axis-0 control 15.39 ms; strided control 24.13 ms. Fidelity is excellent (max rel err 6.7e-10 ≪ 1e-5) but the ≥5× acceptance honestly FAILED. Conclusion for the serial-wall-clock round: at d=128, per-token numpy dispatch (~1 µs) is cheaper than the ~7× extra byte traffic of an all-at-once scan; serial-depth collapse only pays once the loop's per-token overhead is larger (longer T, bigger d, GPU/fused kernels) — or if the baseline is left untuned (a plain allocating loop is ~2× slower, still far from 5×). Prior round's 1.22–1.38× used a log-space `exp` variant.

## Ops accounting (honest)

| path  | scalar ops/token @ d=128                          |
|-------|---------------------------------------------------|
| loop  | 2d = 256 (d gate-mults + d adds)                  |
| scan  | 4d = 512 (cumprod d, divide d, cumsum d, mult d)  |

The scan does **~2× the scalar ops**; the win is collapsing serial depth, not fewer ops. Measured effective FLOP/s (ops/token × tokens/sec) for both paths is printed next to the Pentium-peak cuts in run_log.txt.

## Numerics

float64 throughout. Direct cumprod is underflow-safe while `t·|log gamma| ≪ 709` (here max ≈ 20; a guard line is printed in run_log.txt). If prefix products underflow (very strong decay or much longer T), switch to log-space cumsum (`s_t = exp(log P_t) · cumsum(u_k · exp(−log P_k))`) or a chunked block scan with exact chunk-boundary carry; both cost extra passes (the prior round's log-space `exp` variant measured only 1.22–1.38× because exp per element dominates).

## Honest limitations

- **Class scope:** diagonal-gated linear recurrences only (per-feature scalar gate). No matrix transition / low-rank correction, no nonlinearity, no attention.
- **Generation/streaming:** the closed form needs all `u_k` known ahead. Strict streaming generation requires chunked decoding with exact chunk-boundary carry — **not measured** (`not_measured` in results.json).
- **Dispatch-bound vs traffic-bound — measured both ways:** the naive loop's cost is Python/ufunc dispatch (~1 µs/token here), the scan's cost is memory traffic; at this scale dispatch is the *cheaper* side, so the scan loses. The measured ratio is machine-dependent; whatever run_log.txt measured is the reported result (this round: honest FAIL at 0.32×).
- **Baseline is not a strawman:** real sequential float64 recurrence with in-place ufuncs, all T states stored, median of ≥3 (here 5) runs; untuned `s = gamma*s + u[t]` would only widen the scan's loss.

## Run

```
cd /home/z/my-project/download/bottleneck_sweep/04_serial_wall_clock/experiments/experiment_3_diag_scan
python3 prototype.py > run_log.txt 2>&1
```
