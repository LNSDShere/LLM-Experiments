# experiment_2_lowrank_certified — P2_LOWRANK — round 05_io_thin_waist

Prototype: **"Low-Rank + Certified Tail"** for a tied softmax output layer.
`V=16384, d=256`. Baseline: dense tied softmax, `logits = W h`, `V*d = 4,194,304` MACs/token.

## Spectrum construction (no SVD of W — by design)

`W = U diag(s) Vf^T` where `U (V×256)` and `Vf (256×256)` are random orthogonal
factors (seeded QR of standard Gaussians, seed 20240605) and the singular values
are **geometric**: `s_i = s0 · gamma^i`, `gamma = 0.6`, `s0 = sqrt(V·(1-gamma^2)) = 102.4`.
The `s0` scaling sets mean row energy `Σ_i s_i² / V = 1`, i.e. ~unit-std logits for
unit-variance `h` — a realistic operating point. The top-r singular vectors are
**exactly the first r columns** of `U/Vf` by construction, so the "top-r SVD" the
prototype needs is free; no SVD of W is ever taken.

## Method (per token, op-counted)

1. Approx scores — rank-r truncated SVD applied to `h`:
   `s_app_v = Σ_{i≤r} s_i · U[v,i] · (v_i·h) = (U_r diag(s_r) V_r^T h)_v`
   — `D·r + V·r` MACs. (Note: the spec line `s_v = u_v·(V_f^T h)` is ambiguous; a
   literal *unweighted* `u_v` reading was implemented first and fails hard —
   KL≈0.42 nats, bound violated on all states — because it drops `diag(s_r)`.
   The s-weighted truncation is the only reading consistent with the spec's own
   `resid_v = sqrt(Σ_{i>r} s_i² U[i,v]²)` formula, and is what we use.)
2. Exact rescoring: top-`M=64` candidates chosen by `s_app`, scored with exact
   rows of `W` — `M·D` MACs.
3. Certified tail partition bound:
   `Z_bound = Σ_topM exp(s_exact) + Σ_tail exp(s_app_v + resid_v·||h||)`,
   with `resid_v = sqrt(Σ_{i>r} s_i² U[v,i]²)` computed **exactly from the
   construction** (cheap precomputed vector ops, once per W).
   Validity: `logits_v − s_app_v = (residual row_v)·h ≤ resid_v·||h||` (Cauchy–Schwarz),
   so every tail term of `Z_bound` ≥ its true `exp(logits_v)` → `Z_bound ≥ Z_true`.

Per-token MACs: `D·r + V·r + M·D = 1024 + 65536 + 16384 = 82,944` → **50.57x**
reduction vs 4,194,304 (op-counter measured on 1024 states). Strict count adding
the tail correction (`V` mults) and `||h||` (`D`): 99,584 → 42.12x. The task
parenthetical "r=4, M=64 ≈ 8.3x" is an arithmetic slip; the stated formula gives 50.57x.

## Fidelity metric

`KL(prototype ‖ dense)` in nats, per held-out state, on two sets (512 states each):
(A) seeded-random `h ~ N(0, I_256)` (seed 20240612); (B) held-out states of a
briefly-trained tiny linear model `h = A x` (80 SGD steps, batch 64, CE vs the
dense softmax over W — the construction is the trained-toy set; seed 20240606).
The prototype emits a **self-normalized point-estimate softmax** (exact scores on
top-M, approx scores on tail). The certified bound is reported separately as the
tail-bound gap — mixing an upper-bound `Z` with point numerators is not a
distribution, so the bound is not used as the sampler normalizer.

## Results (from run_log.txt, seed-fixed, wall 3.2 s)

| metric | value |
|---|---|
| chosen r / M | 4 / 64 (no escalation needed) |
| prototype MACs/token | 82,944 → **50.57x** (strict 42.12x) |
| KL set A (random) | **0.007893** nats |
| KL set B (trained) | **0.002628** nats |
| tail-bound gap, mean (bound−true tail)/Z_true, set A | **9.43** (bound valid but conservative) |
| `Z_bound < Z_true` violations | **0** of 1024 states (certification empirically holds; min per-entry slack > 0) |
| acceptance | **PASS** (≥8x AND KL ≤ 0.05 on both sets) |

Interpretation: ~93% of the probability mass lies beyond the top-64 (unit-std
logits over 16384 rows make a flat-ish softmax), so fidelity is carried by the
tail *point estimates* (per-entry error = residual-row·h, std ≈ 0.08–0.13), while
the certified *bound* pays the full Cauchy–Schwarz slack `resid_v·||h|| ≈ 1.9 nats`
per tail entry — valid everywhere, but conservative (gap ≈ 9.4·Z_true).

## Honest limitations

- **The decaying-spectrum assumption is the load-bearing wall.** KL and bound
  tightness scale ~`gamma^(2(r+1))·||h||²/d`. Flat spectra break it: a stress run
  with `gamma = 0.95` (r=4, same construction, seed 20240616) gives
  KL_random = **0.3325 nats** (> threshold) and an astronomically loose bound
  (gap ≈ 4.7e6·Z_true). No full flat-spectrum sweep was run (one stress point).
- Tail bound is Cauchy–Schwarz: loose when `h` has energy along tail directions
  and for rows with fluctuation-inflated `resid_v` (chi-square tails of `U[v,i]²`).
- The prototype reports self-normalized point-estimate softmax; the certified `Z`
  bound is not usable directly as a sampler normalizer (upper-bound Z with point
  numerators does not sum to 1).
- Random-U `W` has near-uniform row norms — real trained heads show outlier rows
  the tail bound would have to handle differently.
- Not measured: wall-clock kernel latency (op counter is analytical MAC
  accounting), real-corpus perplexity, memory traffic of the top-M row gather.

## Repro

```
cd 05_io_thin_waist/experiments/experiment_2_lowrank_certified
python3 prototype.py > run_log.txt 2>&1     # exit 0, ~3 s; writes results.json
```
