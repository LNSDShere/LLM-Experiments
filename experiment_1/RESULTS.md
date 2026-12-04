# RESULTS — Experiment 1: Delta-Rule Fast-Weight Linear State (byte LM)

Model: byte-level LM, d=128, r=32; **only** cross-token state is `M ∈ R^{128×32}`
(written by the delta rule, read by a query). No attention, no KV cache, no positional
encoding. Seed 17, trained 2000 steps × B16 × T64 = 2,048,000 tokens (~2.4 epochs).

**MEASURED** = wall-clock / corpus numbers from runs on this sandbox.
**ANALYTIC** = algorithm-level counts derived from `model.py` (op_table / attention_compare).
All rows marked explicitly.

## Main results table (brief §6 format)

| metric | value | kind |
|---|---|---|
| total params | 123,265 (E 32,768 + Wk 4,096 + Wv 16,384 + Wq 4,096 + W1 32,768 + W2 32,768 + b1 128 + b2 256 + b_raw 1) | MEASURED (checkpoint meta) |
| active params per token | 123,265 — dense matvecs, every weight is used on every token; no sparsity/gating | ANALYTIC (from code) |
| weight bytes | 493,060 B (fp32, 32 bits/param, NOT quantized) | MEASURED |
| state size per stream | **16,384 B** (M = d·r·4), sequence-length independent — verified identical after streaming 128 / 1,024 / 4,096 tokens (tests/test_core.py::test_bounded_state) | MEASURED (invariance test) |
| training tokens/sec | **3,214 tok/s sustained** (2,048,000 tokens in 637.2 s), from logs/train_stdout.txt + checkpoint meta (3214.0); measured while 5 experiments trained concurrently on 2 cores | MEASURED (from training logs) |
| generation tokens/sec | **36,289 tok/s** greedy batch-1 (200-byte fresh re-run, finisher); earlier run under 5-way training contention: 8,985 tok/s; batch-1 streaming eval: 34,899 tok/s | MEASURED (fresh re-run) |
| val loss nats/byte | **2.4238** (streamed over full 47,338-byte val, state carried, no resets; reconfirmed 2024 finisher run; reset-at-`\n\n` variant 2.4193) vs uniform **5.5452** / unigram **3.2731** / bigram **2.6417** → beats bigram by 0.218 nats (−8.2%) → **learning DEMONSTRATED** | MEASURED |
| peak RSS | training 65.6 MB (train log ru_maxrss); evaluation 46.4 MB (fresh run ru_maxrss) | MEASURED |
| test hardware | 2 cores (nproc=2), Intel(R) Xeon(R) Processor, 4,138,564 kB (~3.95 GB) RAM, Python 3.12.16, NumPy 2.1.3, offline | MEASURED |

Secondary (long-range probe, `checkpoints/model_probe.npz` fine-tuned 400 steps on probe train):
probe val **1.5209** vs probe bigram **1.7173** (MEASURED). On RECALL-line bytes only
(13,534 bytes): model **2.6425** vs bigram **2.3372** — the model does **worse** than bigram
on the recall lines themselves (honest negative; see FAILURES_OR_LIMITS.md §1: single-byte
queries cannot encode a multi-byte key).

## ANALYTIC: arithmetic ops per token at inference (d=128, r=32)

| op | formula | ops/token |
|---|---|---|
| embed lookup E[byte] | 1 gather | 0 |
| k proj k = tanh(Wk x) | d·r | 4,096 MACs |
| v proj v = tanh(Wv x) | d·d | 16,384 MACs |
| q proj q = tanh(Wq x) | d·r | 4,096 MACs |
| delta rule: err = M k − v | d·r | 4,096 MACs |
| delta rule: M ← M − β·outer(err, k) | d·r mult + d·r add | 8,192 raw ops |
| retrieval y = M q | d·r | 4,096 MACs |
| hidden h = tanh(W1 [x ; y]) | 2d·d | 32,768 MACs |
| readout logits = W2 h + b2 | d·256 | 32,768 MACs |
| **TOTAL inference** | | **106,496 MAC-equivalent ops/token** |

plus 448 tanh evals (k,v,q,h) and softmax over 256 logits (~768 exp/add/div ops).
Counting convention: MACs = multiply-accumulate; the outer-product row is counted as 2 raw
ops per entry. Recurrent-state core only (the part that replaces attention + KV cache:
err + update + retrieval) = **16,384 MACs/token, CONSTANT in context length**; including
the k/v/q projections the recurrent side totals 40,960 MACs/token.

## ANALYTIC: training ops per token (forward + backward + update)

Forward = inference table = 106,496 ops/token. Backward (from `forward_backward`, per
token, B·T-averaged):

| backward op | formula | ops/token |
|---|---|---|
| dW2 = dz2ᵀ H ; dH = dz2·W2 | 2·d·256 | 65,536 |
| dW1 = dz1ᵀ A ; dA = dz1·W1 | 2·2d·d | 65,536 |
| dM += outer(dY, Q) | 2·d·r | 8,192 |
| dQ = Mᵀ dY | d·r | 4,096 |
| de = −β·dM·K | d·r | 4,096 |
| dk_out = −β·dMᵀ·Err | d·r | 4,096 |
| gM_prev = dM + outer(de, K) | 2·d·r | 8,192 |
| dk_mk = M_prevᵀ·de | d·r | 4,096 |
| dβ recompute (outer + mult + sum) | ~4·d·r | 16,384 |
| tanh backward (k,v,q) | 2r+d | 192 |
| dWk + dX (Wk) | 2·d·r | 8,192 |
| dWv + dX (Wv) | 2·d·d | 32,768 |
| dWq + dX (Wq) | 2·d·r | 8,192 |
| embedding scatter-add | d | 128 |
| **backward subtotal** | | **229,696** |

Adam update: 123,265 params × ~7 ops (fp64 m/v update, bias correction, √+÷, subtract)
per step ÷ 1,024 tokens/step ≈ **843 ops/token**. **Training total ≈ 337,000 ops/token
(≈3.2× inference)**. Note: BPTT gradients are verified against float64 central finite
differences (49 entries, rel err < 1e-4) in tests/test_core.py.

## ANALYTIC: memory traffic per token

- **Batch-1 inference ≈ 0.39 MB/token**: every weight is touched each token (dense
  matvecs): weights ≈ 361 KB + state M read+write 2×16 KB + k/v/q/y/h/logits vectors ≈ 3 KB.
- **Training ≈ 26 KB/token** (per step: weights fwd+bwd 2×0.49 MB, grads 0.49 MB, Adam
  fp64 moments ≈ 3.9 MB, cached activations ≈ 21 MB incl. per-step M snapshots → ≈27 MB
  per 1,024-token step). Batching amortizes weight reads: per-token traffic is ~15× lower
  than batch-1 inference. Consequence for the target laptop: at 0.39 MB/token, batch-1
  inference on single-channel DDR3 (~2–4 GB/s) would cap at roughly 5–10k tok/s on
  bandwidth alone; the op count (106k) is not the binding constraint, weight traffic is.

## ANALYTIC: mechanism-level comparison vs softmax attention (same d=128, 1 head;
both sides EXCLUDE the shared h/readout; delta side includes its k/v/q projections)

| quantity | softmax attention @ C | delta-rule fast weights | ratio |
|---|---|---|---|
| ops/token @ C=64 | 3d² + 2Cd = 65,536 MACs (+~320 softmax ops) | d·d + 2d·r + 4d·r = 40,960 MACs | **1.60× fewer ops** |
| ops/token @ C=1024 | 311,296 MACs (+~5,120 softmax) | 40,960 MACs (constant) | **7.60× fewer ops** |
| cross-token state @ C=64 | KV cache 2Cd·4 = 65,536 B (grows ∝ C) | M = 16,384 B (constant) | **4.0× less state** |
| cross-token state @ C=1024 | 1,048,576 B | 16,384 B | **64× less state** |
| mixer core only (no projections) | 2Cd = 16,384 MACs @ C=64 | 4d·r = 16,384 MACs | parity exactly at C=64 (=4r); attention grows ∝ C beyond |
| crossover | attention (3d²+2Cd) exceeds delta total (40,960) at EVERY C ≥ 0 (with projections; negative crossover = never cheaper) | — | delta's low-rank k/q projections (r·d each) already beat attention's d·d Q/K projections at C=0 |

Summary claim (ANALYTIC, mechanism-level, NOT a 99.99% proof): the delta-rule mixer does
constant work per token and holds a constant 16 KB state, while softmax attention costs
grow linearly with context and its KV cache grows linearly with context — at C=64 the
cut is 1.6× ops / 4× state; at C=1024 it is 7.6× ops / 64× state; at C=65,536 the state
ratio alone is 4,096×.

## Honesty notes on the op accounting

- Op counts are ALGORITHM-level (MACs, adds, tanh/softmax evals the code executes); they
  say nothing about NumPy dispatch overhead. Measured batch-1 wall-clock (~28 µs/token at
  ~36k tok/s) works out to ~4 ops/µs — i.e. this sandbox is Python/NumPy-dispatch-bound,
  not arithmetic-bound. A tuned scalar C implementation on the Pentium target would be
  much faster per op than our NumPy loop; conversely NumPy's BLAS-backed GEMMs make our
  batched training faster per op than naive scalar C. Neither wall-clock number should be
  read as hardware op throughput.
- Training tok/s (3,214 sustained) was measured under 5-way concurrent experiment load on
  2 cores; the generation re-run (36,289 tok/s) ran alone. Both are reported.

## Reproduce

```bash
python3 evaluate.py          # val + probe + analytic op tables (writes logs/eval_results.txt)
python3 verify_checkpoint.py # load ckpt, generate 200 bytes, val loss on 2000 bytes
python3 tests/test_core.py   # 5 tests incl. delta-rule hand example + grad check
```
