# ARCHITECTURE_AND_SELECTION — LNS-1 (WU5)

## Mission context

The owner's program goal is a learning neural system whose capability depends only on
training data and compute, with every fixed cost pushed toward zero, ultimately aiming at
frontier-class capability on a 4 GB DDR3 Pentium-class laptop. Level 1 (this work unit):
**locate the foundation** — combine the measured winners of the prototype fleet (30
prototypes across 6 bottleneck rounds + 1 trained model from the previous session) into ONE
trainable system, train it from random initialization, and test it honestly.

This document records which results were combined, which were rejected, and why. Every
prior number below is MEASURED from the uploaded prototype fleet (results.json files) or
from this session's runs.

## 1. Scorecard of the prototype fleet (input evidence)

### Passed their own acceptance bars (candidates for combination)

| Source | Mechanism | Measured result | Adopted into LNS-1? |
|---|---|---|---|
| experiment_2 | Diagonal SSM byte-LM backbone (S4D/LRU-style), input-dependent gated decay | LEARNING DEMONSTRATED: val 1.684 nats/B vs bigram 2.642; 147,456 MACs/token; 1,024 B fixed state; 21.5k tok/s under contention; 123x mechanism-level cut vs attention at T=16,384 (ANALYTIC) | **YES — the backbone** |
| R01-E2 | Blocked token streaming (amortize weight reads over a batch) | 16x byte cut, bit-exact vs per-token math | **YES (as batched training)** |
| R01-E1 | Ternary packed matvec | 11.6x byte cut vs ternary-structured teacher | NO — fidelity was measured against a ternary-structured teacher; applying to learned LM weights is an unmeasured leap. Documented, not adopted. |
| R01-E4/E5 | Low-rank factors / butterfly transform | ~16x on structured targets; fails on random targets (rel err 0.70 / 0.99) | NO for weights; re-tested as a HEAD parameterization (see §3) |
| R03-E2 | Sparse roster optimizer state (touch-based grads/moments) | 2,264x training-state byte cut (touch-fraction-bound) | NO — byte vocab keeps the embedding table at 256xd (tiny); the win is irrelevant at V=256. Documented for future vocab scaling. |
| R05-E2 | Low-rank factorized output scoring | 50.6x head-op cut, KL 0.0079 PASS at V=16,384/d=256 | **RE-TESTED in a learning system (§3)** |
| R04-E1/E2 | Fused minimal-call step; input-side chunk offload | 1.40x / 1.21x wall-clock | **YES (implementation style)** |

### Failed their own acceptance bars (rejected, preserved)

| Source | Mechanism | Measured failure | Consequence |
|---|---|---|---|
| R06-E1..E5 | SVRG / KFAC / error-weighted sampling / surprise gates / fused-zero-alloc | ALL below the 1.5x absorption bar (KFAC final loss worse: fidelity 1.67) | **Keep plain Adam** — no training-side accelerator adopted |
| R04-E3/E5 | cumprod diag scan / A^k jump operator | SLOWER than the plain loop (0.32x / 0.26x tok/s) | Keep the sequential recurrence loop |
| R01-E3 | Coarse-fine tiered reads | Cauchy-Schwarz bounds too loose: every byte-cut threshold violated 5% fidelity | Not adopted |
| R02 (all) | Selection mechanisms for huge-N output heads | Passed their own bars (exact top-k at N up to 1e6) but target a V=16k+ head; byte vocab (V=256) makes the problem disappear | Not adopted — documented as the vocab-scaling path |
| WU4 session | DFN-1 fast-weight delta-rule state | Falsified by its own criteria; GRU won every axis | Informs the baseline family choice |

## 2. The combination (frozen before training)

**LNS-1 = byte-level causal LM composed of:**

1. **Byte vocabulary V=256** (from experiment_2; the single biggest measured lever in the
   whole program: it shrinks the output head and embedding by ~64x vs a 16k-BPE
   conventional stack and eliminates the tokenizer entirely);
2. **Diagonal-SSM backbone with input-dependent gated decay** (experiment_2, learning
   demonstrated; convex-combination state bound proven: |s_t| <= max|u| forever; state size
   independent of sequence length);
3. **Blocked/batched training** (R01-E2, bit-exact amortization) + **input-side chunk
   offload and fused minimal-call steps** (R04-E1/E2) as the implementation style;
4. **Exact truncated BPTT via the O(d) diagonal adjoint** (experiment_2; re-verified here
   by float64 finite differences to worst_abs ~1e-10);
5. **Plain Adam + global grad-norm clip** (R06's honest negatives justify no exotic
   optimizer);
6. **Training from random initialization only** (seeded, documented; no pretrained
   component anywhere);
7. **Levers under test** (the new combination candidates from the fleet, each with a
   pre-registered retention rule):
   - Lever B: diagonal gate Wg = diag(wg) (O(d) gate cost) — documented in experiment_2's
     own FAILURES_OR_LIMITS as the "next lever";
   - Lever C: low-rank output head logits = Wu(Wd h)+b2 (adaptation of R05-E2's
     factorized scoring, exact — no runtime approximation, KL to the model's own
     distribution is 0 by construction);
   - Conventional baseline family: Cho GRU (the strongest measured system of WU4) at two
     sizes.

**Pre-registered selection rule (frozen in configs/arms.json before any run):** rank arms
by MEAN VAL nats/byte over 3 seeds; test reported but never used for selection; tie band =
max(2 x pooled seed std, 0.02 nats/B); a lever is RETAINED only if its arm's mean val is
within the tie band of the no-lever reference AND its MAC cut is >= 1.25x; if a tie, lower
inference MACs/token wins.

## 3. What the combination measured (the honest answer)

Budget: 2,000 steps x batch 16 x T=64 = 2.048M tokens per run; seeds {1234, 5678, 9012};
identical corpus/split/protocol for every arm (see RESULTS.md for full numbers).

| arm | val nats/B (mean±std) | params | MACs/tok |
|---|---|---|---|
| ssm_dense (experiment_2 replica) | **1.7304 ± 0.0137** | 181,120 | 147,456 |
| ssm_diag (Lever B) | 1.8627 ± 0.0069 | 148,608 | 114,944 |
| ssm_diag_lr (Levers B+C) | 1.8795 ± 0.0054 | 128,128 | 94,464 |
| ssm_dense_lr16 (Lever C alone, r=16 control) | 1.7884 ± 0.0086 | 154,496 | 120,832 |
| gru64 | 1.9386 ± 0.0170 | 57,984 | 40,960 |
| gru128 (param-matched conventional) | **1.7329 ± 0.0076** | 164,864 | **131,072** |

Verdicts under the frozen rule:

- **Lever B (diagonal gate) REJECTED**: +0.132 nats/B vs reference — 6x outside the
  0.022 tie band. The full d x d gate is genuinely load-bearing at this scale. (This
  resolves experiment_2's flagged "documented lever" question with data: the lever does
  not pay.)
- **Lever C (low-rank head) REJECTED in both forms**: stacked on Lever B it is within the
  tie band (+0.017) but the combined arm already fails via B; alone (r=16 control) it
  costs +0.058 — outside the band. At r=32 its MAC cut (1.15x) is below the 1.25x
  retention bar regardless.
- **GRU-128 vs SSM-dense: statistical tie on quality** (Δval 0.0025 << 0.022; test means
  1.7520 vs 1.7524). Tiebreak on inference MACs -> **gru128 wins the frozen selection**.
  The conventional recurrent baseline remains the strongest measured foundation at micro
  scale — now demonstrated on a SECOND corpus and with the SSM family at full strength.
- **Scaling probe (1 seed, full budget)**: SSM d96/d128/d160 = 1.8123/1.7162/1.6934;
  GRU d96/d128 = 1.8062/1.7243. Both families improve monotonically with width and remain
  neck-and-neck (alternating small leads). The WU4 finding that the fast-weight deficit
  widens with scale does NOT replicate for the SSM family; the tie persists across sizes.

## 4. What LNS-1 therefore IS (shipped configuration)

LNS-1 shipped checkpoint = **gru128 seed 1234** (frozen rule outcome): a byte-level Cho
GRU, d=128, 164,864 params (660 KB fp32), 512 B fixed bounded state, 131,072 MACs/token
inference, trained 2.048M tokens from random init with Adam. The equal-quality alternative
(ssm_dense) ships alongside it with its full evidence trail.

**Honest characterization of the combination result:** the best-of-best measured system is
the byte-level bounded-state recurrent LM trained with plain Adam and batched exact BPTT.
Every ADDITIONAL efficiency parameterization from the fleet that we re-tested inside a
real learning system failed its pre-registered quality-parity bar at this scale. That is a
negative result, and it is itself the foundation finding: **at this scale, quality-parity
efficiency must be found in (a) the vocabulary/output-head regime, (b) the state-vs-cache
regime, and (c) the training-side amortization — not in shrinking the learned
parameterization of a working backbone.** All three adopted regimes are exactly where the
fleet's passed evidence lives (byte vocab, fixed O(d) state vs KV cache, blocked streaming).

## 5. Falsifiable hypotheses registered for Level 2 (next work unit)

1. The SSM-vs-GRU tie is expected to break toward the SSM family when long-range
   retention matters (its input-dependent decay is the only learned-timescale lever
   present); the RECALL probe result (RESULTS.md §E3) is the first falsification test.
2. Lever B/C rejected at d=128 may pass at larger d (capacity hypothesis) — re-test at
   d=256+ before permanently retiring.
3. Sparse-roster optimizer state (R03-E2, 2,264x) becomes relevant the moment vocabulary
   grows past ~4k; pair with the R02 selection family at that point.
