# experiment_4_lowrank_matvec — P2_LOWRANK "Low-Rank Trained Factors" (round 01_memory_traffic)

PR1-4b prototype. Dense twin (two 64x64 fp32 weights, P = 8192) vs trained rank-r factor twin
`y = B(A x)`, A ∈ R^(r×64), B ∈ R^(64×r). Metric: bytes_read+bytes_written per token via
instrumented **pure-python per-element counting**, `bytes = (n_reads + n_writes) × 4` (fp32).

## Result (all numbers from run_log.txt, seed 42, single run, 9.4 s)

| quantity | value |
|---|---|
| baseline bytes/token (dense, canonical: parameter touches) | **32,768** (8192 elem × 4 B) |
| prototype bytes/token (low-rank, params + activations) | **2,072** (384 param + 134 activation elem) |
| reduction ratio (conservative) | **15.81x** |
| fidelity: rel err vs trained dense, 256 held-out inputs, r=3 | **0.02659** (≤ 0.05 threshold, passed) |
| sigma-tail certificate | tail energy beyond r=3: **0.000675** (0.0675% of output energy) |
| acceptance (>=10x AND rel err <=5%) | **passed** |

Uniform-convention checks (>=10x holds under all three): params-only 32,768/1,536 = **21.33x**;
both sides incl. activations 33,792/2,072 = **16.31x**. The headline charges activation traffic to the
prototype only, i.e. the reported ratio is the conservative one.

## Math spec

- **Task (fixed, seed 42):** x ~ N(0, I_64); ground-truth map M0 = U diag(s) V^T (U, V Haar via QR of
  seeded Gaussians) with s = [16, 12, 9] + tail s_i = 0.25·0.9^(i-3), i = 3..63; y = M0 x + ε,
  ε ~ N(0, 0.1² I). N_train = 2048, N_test = 256 held-out inputs (targets = M0 x).
- **Dense twin (reference):** y = W2 (W1 x), W1, W2 ∈ R^(64×64), trained with plain full-batch GD,
  hand gradients, loss = mean_n ‖x A1 A2 − y‖² (row form A1 = W1^T, A2 = W2^T):
  `dL/dA1 = 2·X^T (R A2^T)/N`, `dL/dA2 = 2·H^T R/N`, R = (Ŷ − Y)/N, H = X A1.
  lr 1.5e-3, 3000 steps (×0.4 decay at 2500), init A1 = random orthogonal, A2 = G A1^T with G random
  Gaussian → composite M_init has an isotropic (full-spectrum) singular spectrum, so no mode starts
  at zero. Convergence certificate: train MSE 0.6425 vs noise floor ≈ 0.620;
  relF(M_dense, M0_designed) = 0.0092; measured top σ = [16.0, 11.998, 8.999, 0.247, …] — the trained
  dense map reproduces the designed spectrum.
- **Low-rank twin:** same data, same loss, factors A = A1r^T (r×64), B = A2r^T (64×r), y = B(A x),
  two small matvecs. Same plain GD with hand gradients (identical formulas, rectangular shapes);
  init = balanced top-r SVD of a seeded random Gaussian (all r modes nonzero → no saddle plateaus).
  lr 1e-2, 2000 steps (×0.4 decay at 1500). No SVD truncation of the trained dense map is used —
  factors are trained from scratch on the task; the truncation only appears as the *floor* below.

## Eckart-Young rationale and certificate

For isotropic inputs, E‖(M − BA)x‖² = ‖M − BA‖_F², so the best any rank-r map can do against the
trained dense reference is the rank-r truncation M_r of M_dense, and the relative error floor is
`floor(r) = sqrt(Σ_{i>r} σ_i² / Σ σ_i²)` (Eckart–Young). Because the metric is exactly an expected
squared output error over isotropic x, the measured held-out error must approach this floor if GD
converged — which it does:

| r | measured rel err (global) | mean per-sample | Eckart–Young floor |
|---|---|---|---|
| 1 | 0.70354 | 0.70848 | 0.68415 |
| 2 | 0.39797 | 0.39044 | 0.41102 |
| **3** | **0.02659** | 0.04060 | **0.02598** |
| 6 | 0.02142 | 0.03296 | 0.01922 |
| 12 | 0.01441 | 0.02150 | 0.01093 |

r=3 sits 0.06 pp above its floor → GD essentially reached the information-theoretic optimum for this
capacity; larger r only buys the residual tail. Sigma-tail certificate: directions beyond rank 3
carry 0.0675% of the trained map's output energy. Acceptance set honestly at the smallest r meeting
5%: **r = 3** (ratio 15.81x ≥ 10x).

## Byte accounting (per token, fp32, per-element instrumented)

- Dense (canonical, per round premise "dense matvec touching every parameter per token"):
  the instrumented forward counts 2 × 64 × 64 = 8192 parameter reads → 32,768 B. Activation traffic
  (x, h, y: ≤ 1 KB) is register/L1-resident and not charged to the baseline.
- Low-rank (conservative): parameters A (3×64) + B (64×3) = 384 elem reads (1,536 B) **plus** all
  activation traffic at first-touch (x 64 read, h 3 write + 3 read, y 64 write = 134 elem, 536 B)
  → **2,072 B/token**. The instrumented forwards were cross-checked against the numpy forwards
  (max |Δy| ≈ 6.6e-7).

## Honest limitations

- **Rank bottleneck = capacity risk, quantified.** The pass is entirely conditional on the trained
  map's spectrum: the 5% bar at r=3 is met only because σ-tail energy beyond rank 3 is 0.0675%
  (floor 2.60%). On a flat-spectrum task — e.g. a random Gaussian map, whose quarter-circle
  spectrum leaves a rank-3 floor ≈ 88% — P2 would fail the 5% bar at any r ≤ 12, and at r = 12 the
  byte ratio would already drop to ~2.7x < 10x. Low-rank P2 is a bet on effective rank, not a
  universal compression.
- **Scope: linear two-matvec map.** This makes the composite M = W2W1 the object being approximated,
  which is what Eckart–Young certifies. A nonlinear (MLP) dense twin is not tested; a linear rank-r
  student cannot certify fidelity for one.
- **Measured error sits slightly above the floor** (0.02659 vs 0.02598) because both twins fit the
  same finite noisy train set (N=2048) slightly differently; noise-fit contributes ~1% of error
  budget. Single seed; no variance estimate.
- **Counting conventions** are documented above; the headline ratio is the conservative mixed one,
  and ≥10x holds under all three conventions tried.
- **Not measured:** wall-clock speedup, backward-pass/optimizer traffic, hardware cache/DRAM
  profiling, nonlinear variants, multi-seed variance, quantization/sparsity.

## Reproduce

`cd` into this directory and run `python3 prototype.py > run_log.txt 2>&1` (exit 0, ~9.4 s,
prototype.py = 120 lines). Outputs `results.json` + `run_log.txt`; all reported numbers are printed
to the log by the same code path that writes the JSON.
