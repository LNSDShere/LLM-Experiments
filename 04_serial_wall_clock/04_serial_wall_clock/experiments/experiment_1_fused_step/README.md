# experiment_1_fused_step — P4_PACKRAT (round 04_serial_wall_clock, task PR4-1b)

## Spec
GRU-style recurrent cell, d=128, T=4000 sequential steps, numpy, BLAS pinned to 1 thread
(env vars set before `import numpy`). Measure tokens/sec = median of 5 `time.perf_counter` runs.

- **BASELINE**: naive per-token loop, natural style — **29 numpy dispatches/token**, every op a
  fresh temporary: 6 matvecs + bias adds + sigmoid `1/(1+exp(-x))` (neg/exp/add/recip) + tanh + h-update.
- **PROTOTYPE**: mathematically identical cell (same weights, same cell-op order r→z→n→h', same
  dtype) restructured for minimal calls: **2 fused bias-folded gemv** (`[W|b]` rows × `[x;1]`,
  `[h;1]`) + **11 chained `out=` ufuncs** on preallocated buffers = **13 dispatches/token**.
- Fidelity: final-state `max|diff| ≤ 1e-8`. Acceptance: ≥5x tokens/sec at identical ops/token.

## Run
`cd experiments/experiment_1_fused_step && python3 prototype.py > run_log.txt 2>&1` (~3 s, exit 0)

## Measured (numbers from run_log.txt)
| variant   | tokens/s | µs/token | numpy calls/token | analytic ops/token |
|-----------|----------|----------|-------------------|--------------------|
| baseline  | 37,581   | 26.6     | 29                | 101,248            |
| prototype | 52,651   | 19.0     | 13                | 100,992            |

- `reduction_ratio = 1.401x`; final-state `max|diff| = 1.9e-16` → fidelity PASS.
- **Acceptance ≥5x tokens/sec: FAIL** (honest outcome; consistent with prior attempt's 1.43x).

## Rationale
- The improvable fraction in the naive loop is numpy dispatch + temporary allocation
  (29 → 13 calls); the dgemv math (6d² MACs ≈ 98k/token) is the irreducible floor.
- Min-of-5 floors: **gemv 11.7 µs/token + chained-elementwise 7.3 µs/token = 19.0 µs/token** —
  the prototype (19.0 µs/token) already sits ON this floor: no call-reduction headroom remains
  in eager numpy, so this mechanism's measured Amdahl ceiling ≈ **1.40x**.
- Even crediting a compiled kernel with ALL elementwise+dispatch cost (26.6/11.7), the bound is
  ≈ 2.3x; 5x would require a single fused C kernel streaming [W|b] once per token.
- Literal "≤4 numpy API calls/token" is not expressible in eager numpy (sigmoid alone needs ≥3
  ufunc dispatches); the design implements the spec's intent as 2 fused gemv + chained ufuncs.

## Design notes
- Bias folding: biases appended as an extra weight column acting on a constant `1.0` slot;
  `XA` (ones column) pre-augmented once outside the timed loop; recurrent state lives in a
  persistent `h_aug = [h; 1]` buffer so write-back feeds the next gemv with zero copies.
- Both gate pre-activations come from one gemv (rows 0–1) and one ufunc pass over stacked (2,d)
  views each; sigmoid via `e^x/(1+e^x)` (3 dispatches vs 4); `h'` written back in-place.
- Op order preserved at cell level; bias-fold shifts summation association by ~ulps only
  (measured 1.9e-16 after 4000 steps; recurrent weights scaled to spectral norm ≈ 0.6 so the
  step map is contractive and the fidelity check is robust).

## Honest limitations
- Constant-factor mechanism only; measured 1.40x ≈ its own Amdahl ceiling in numpy. A C/CFFI
  kernel would amplify (see floors above), but ≥5x is unreachable without fully fusing gemv +
  elementwise into one C kernel.
- `e^x/(1+e^x)` sigmoid overflows for pre-activations ≳ 709 (safe at these scales; baseline
  form is overflow-safe).
- Single host, numpy 2.1.3, 1-thread BLAS, median of 5; not measured: multithreaded BLAS,
  other hosts/BLAS libraries, backward/training pass, inter-host variance.

## Analytical absolute table (from run_log.txt)
Years to train a 1e25-FLOP frontier run on a 5e9-FLOP/s Pentium, at constant-factor cut levels:
- cut 1e-2 → **633,761.8 years**
- cut 1e-4 → **6,337.6 years**
- cut 1e-6 → **63.4 years**
- cut 1e-8 → **0.6 years**

Context: a 1.4x constant-factor numpy win is noise at frontier scale; the 1e-6…1e-8 algorithmic
cuts are what move frontier wall-clock by geological-vs-human margins.
