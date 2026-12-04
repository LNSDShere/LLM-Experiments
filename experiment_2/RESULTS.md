# RESULTS — Experiment 2: Diagonal State-Space Layer (S4D/LRU-style)

All MEASURED numbers come from the committed run (seed 1234, `logs/train_log.csv`,
`logs/eval_results.json`). ANALYTIC numbers are algorithm-level op counts (MACs = fused
multiply-accumulate, adds, exp/tanh counted as 1 op) with the formula shown. Wall-clock was
measured while 5 prototype jobs trained concurrently on 2 cores — contention included.

## Headline
**Learning demonstrated: val loss 1.6836 nats/byte < bigram 2.6417** (36.3% below bigram,
48.6% below unigram). MEASURED.

## Evaluation (MEASURED, streamed, state carried, reset at b"\n\n")

| eval | nats/byte | bits/byte | vs baseline |
|---|---|---|---|
| main val, `model_final.npz` | **1.6836** | 2.4289 | uniform 5.5452 / unigram 3.2731 / bigram 2.6417 → **beats bigram by 0.958** |
| probe val, `model_final` ZERO-SHOT (never saw probe) | 2.3532 | 3.3950 | probe bigram 1.7173 → worse than bigram (different corpus) |
| probe val, `model_probe.npz` (+600 steps on probe_train) | **0.1735** | 0.2503 | probe bigram 1.7173 → far better |
| main val, `model_probe` (after probe continuation) | 4.1619 | 6.0043 | catastrophic forgetting of main corpus — honest cost of continuation |
| train window loss (last logged, step 2000) | 1.8090 | — | from 5.543 at step 1 |

### Family-specific long-range probe (honest negative detail, MEASURED)
- RECALL-line ablation (13,534 predicted bytes on RECALL lines of probe val,
  `model_probe`): NLL with state **CARRIED across the filler = 0.5557** vs state
  **RESET before each RECALL line = 0.5544** → **NO evidence that the bounded state is
  transporting the code across the 64–384-byte gap** at this scale. The low probe loss is
  dominated by locally-predictable filler/templates, not demonstrated long-range recall.
- Decay is genuinely input-dependent (MEASURED on val stream, 16,384 bytes, both layers):
  `a_mean = 0.400`, `a_max ≈ 0.999999`, fraction of (channel,step) with `a > 0.99` = 1.8%,
  `a > 0.999` = 0.5%. Implied per-channel half-lives range from ~2 tokens up to ≥69 tokens
  (a=0.99 → 69, a=0.999 → 693) — the long-timescale lever EXISTS and is used sparingly,
  but 600 probe steps did not wire it into demonstrable RECALL-through-state behavior.

## Model size and state

| metric | value | MEASURED/ANALYTIC |
|---|---|---|
| total params | **181,120** (E 32,768; per layer 2×16,384 W + 128 gamma + 128 C = 33,024 ×2; W1 49,152 + b1 128; W2 32,768 + b2 256) | MEASURED |
| active params per token | 148,480 (all dense weights; only 1 of 256 embedding rows touched) | ANALYTIC |
| weight bytes (fp32, no quantization) | 724,480 B (724.5 KB) | MEASURED |
| recurrent state bytes | **1024 B** = 2 layers × 128 ch × fp32; identical for seq len 128 vs 1024 (test-verified), sequence-length independent | MEASURED |
| attention-model KV cache at same width (reference) | 2·T·d·4 B = 65,536 B/layer at T=64 → 524,288 B/layer at T=1024 (grows linearly; must be truncated) | ANALYTIC |

## Speed (MEASURED wall-clock, 2-core Xeon, 5 concurrent training jobs)

| metric | value |
|---|---|
| training tokens/sec sustained (main) | **21,531 tok/s** (2,048,000 tokens / 95.1 s; batch 16 × 64) |
| training tokens/sec sustained (probe continuation) | 23,573 tok/s (614,400 / 26.1 s) |
| generation tokens/sec (batch 1, greedy) | 4,624 tok/s (`model_final` run; a second run of the probe model hit 12,964 — contention dominates run-to-run) |
| eval streaming throughput (batch 1) | 23,315 B/s |
| peak RSS training | 66.9 MB |
| peak RSS evaluation | 45.3 MB |
| total training wall-clock | 95.1 s main + 26.1 s probe ≈ 2.0 min (budget ≤ 10–12 min) |
| hardware | `nproc` 2; Intel(R) Xeon(R) Processor; flags include sse2/sse4.2/fma (no AVX2 dependence in algorithm); RAM 4,138,564 kB |

NumPy honesty: per-token Python/NumPy call overhead (~20 small BLAS calls per step at
batch 1) inflates wall-clock; algorithm-level ops are the transferable currency. A fused
scalar-C loop on the target laptop would have far lower overhead but also lower peak
throughput than this Xeon's BLAS.

## Arithmetic ops per token at inference (ANALYTIC, batch 1, d=128, V=256, L=2)

| op | formula | MACs | elementwise |
|---|---|---|---|
| embedding gather | 1 row of E | 0 | 128 reads |
| per layer: u = W_in x | d×d | 16,384 | — |
| per layer: g = W_g x + gamma | d×d | 16,384 | 128 add |
| per layer: a = sigmoid(g) | — | — | ~512 (exp+add+div) |
| per layer: s = a·s + (1−a)·u | — | — | ~640 (sub/mult/add) |
| per layer: y = tanh(C·s) | — | — | ~256 |
| per layer subtotal | 2d² + ~10d | 32,768 | ~1,536 |
| both layers | 4d² | 65,536 | ~3,072 |
| mixer W1 [x;y1;y2]→h, b1, tanh | 384×128 | 49,152 | 256 |
| readout W2 h→256, b2, softmax | 128×256 | 32,768 | ~1,023 |
| **TOTAL** | 2·2d² + 384·128 + 128·256 + ~10d·2 | **147,456 MACs ≈ 294,912 FLOP** | ~4,400 |

≈ **0.15 M MACs / token inference**, independent of sequence length/context.

### Mechanism-level comparison vs softmax attention at equal width (ANALYTIC)
Per mixing layer per token: attention = QKV proj 3d² + output proj d² + scores T·d + value
mix T·d + softmax 3T = 4d² + 2Td + 3T; diagonal SSM = 2d² + ~10d.

| context T | attention MACs/layer | diag-SSM MACs/layer | SSM cut | attention KV-cache bytes/layer | SSM state bytes/layer |
|---|---|---|---|---|---|
| 64 | 81,920 | 34,048 | **2.4×** | 65,536 (grows with T) | 512 (fixed) |
| 1024 | 327,680 | 34,048 | **9.6×** | 524,288 | 512 |
| 16,384 | 4,194,560 | 34,048 | **123×** | 8,388,608 | 512 |

Full-model totals incl. shared mixer+readout (81,920 MAC): SSM LM 150,192 vs attention LM
245,760 MACs/token at T=64 (1.6×), 409,024 at T=1024 (2.7×). The KV-cache memory cut is
unbounded (linear → constant). Attention also requires a hard context truncation; the SSM
state has no length cutoff (but decays exponentially — see probe caveat).

## Training ops per token (ANALYTIC)
| component | formula | MACs/token |
|---|---|---|
| forward | as above | 147,456 |
| backward (adjoint) | wgrad matmuls same shapes as forward + dgrads + O(d) adjoint recurrence ≈ 2× forward | ~295,000 |
| Adam update | ~6 elementwise ops × 181,120 params ÷ 1024 tokens/step | ~1,062 |
| **TOTAL** | | **~443,500 MACs/token ≈ 0.9 M FLOP** (≈ 3× inference) |

## Memory traffic per token at inference (ANALYTIC)
| stream | bytes |
|---|---|
| weights read: E row 512 + 2 layers × 131,072 (Win+Wg fp32) + W1 196,608 + W2 131,072 + biases | ~590 KB |
| state read+write | 2 KB |
| activations (transient, cache-resident at d=128) | < 1 KB |
| **TOTAL** | **≈ 0.59 MB/token** — the honest batch-1 bottleneck on old hardware (weights don't fit Pentium-era cache at fp32; fp8/ternary weight cuts are a separate mechanism family) |

## Val-loss trajectory (MEASURED, from logs/train_log.csv)
step 1: 5.543 → 50: 3.314 → 350: 2.647 (= bigram) → 950: 2.031 → 1250: 1.977 → 1650: 1.805
→ 2000: 1.809. Still descending at stop: undertrained by budget design.

## Test results (all PASS, `tests/test_core.py`)
1. **determinism** PASS — identical first 100 greedy bytes, same seed+checkpoint.
2. **bounded state** PASS — state = 1024 bytes for seq len 128 AND 1024; finite throughout.
3. **checkpoint roundtrip** PASS — val loss on 2000 bytes identical (1.584770) after
   save/load.
4. **mechanism core** PASS — (a) decay stability: all a_t ∈ (0,1) over 512 random steps +
   extreme inputs (sigmoid clip ±15); (b) one-step recurrence matches hand-computed value
   (atol 1e-6); (c) magnitude bound |s_t| ≤ max|u| over 1024 steps; (d) steady state
   s → u under constant input (err 1.4e-06).
Plus finite-difference BPTT gradient check (run during development): all sampled
coordinates match to abs err < 1e-4.
