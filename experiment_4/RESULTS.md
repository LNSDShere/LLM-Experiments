# RESULTS — Experiment 4: Ternary Weights {-1, 0, +1}

All numbers below are **MEASURED** on this sandbox unless explicitly marked **ANALYTIC**.
Hardware: 2× Intel(R) Xeon(R) (sandbox, shared with 4 sibling experiments training/evaluating
concurrently), 4.0 GB RAM, Python 3.12.16, NumPy 2.1.3, threads pinned to 1.
Model: gated RNN d=128, V=256, 131,072 ternary weight params + 512 bias params (fp16 at deploy).
Checkpoint: `checkpoints/model_final.npz` (train-at-deploy-precision, 2000 steps).

## Headline (MEASURED)

| eval | nats/byte |
|---|---|
| uniform baseline | 5.5452 |
| unigram baseline | 3.2731 |
| **bigram baseline** | **2.6417** |
| **THIS MODEL — val, deploy 2-bit ternary (reset@blank-line)** | **2.1884** |
| THIS MODEL — val, deploy 2-bit ternary (state carried, no reset) | 2.1230 |
| THIS MODEL — test, deploy 2-bit ternary (reset) | 2.2437 |

**Learning demonstrated**: quantized deploy model beats bigram by 0.45 nats/byte (17%) on val and
by 0.40 on test, and beats unigram by >1 nats/byte.

## Quantization-gap table (MEASURED, val nats/byte, reset-consistent)

| variant | val nats/byte | what it is |
|---|---|---|
| QAT quantized (deploy, 2-bit) | **2.1884** | the actual artifact; forward = alpha*S every step during training |
| QAT latent, raw fp32 W | 2.7907 | the latent tensor evaluated in fp — **not** a trained fp model (see note) |
| QAT latent, fp32 W × alpha (magnitude-calibrated) | 4.6075 | full-precision entries at quantization magnitudes |
| fp32-forward control (same seed/data/steps, no quantization) | **2.0308** | the correct "what fp buys" reference |
| control post-training ternarized (PTQ, no QAT) | 3.1655 | naive quantize-after-training |
| **precision cost of ternary QAT = quantized − fp control** | **+0.1576** | the honest deploy-precision price |
| **PTQ cost = control-PTQ − control-fp** | **+1.1347** | naive quantization destroys the model |

Note on the latent row (honest interpretation): with train-at-deploy-precision the latent fp32
tensor is the *optimizer substrate*, never used in a forward pass. During QAT the per-row alphas
drift to 1.46–2.25× mean|W| (MEASURED per matrix: Wx 2.25, Wg 2.00, Wr 1.48, Ug 1.48, Wout 1.46)
and the network's gain calibrates to the ternary pattern (≈49% zeros). Evaluating the raw latent
in fp is therefore an *off-distribution* forward — it scores *worse* than the quantized model
(2.79 vs 2.19). The fp32-forward control is the correct reference for "what fp32 precision buys":
**the true precision cost of ternary weights is +0.158 nats/byte (7.8% relative)** — plus the
headline flip side: *post-training* ternarization (PTQ) costs +1.13 nats/byte and is unusable;
ternary works only when trained at deploy precision (the mechanism's central practical finding).

Training trajectory (val[:2000] nll, quantized forward vs control, MEASURED):
| step | 400 | 800 | 1200 | 1600 | 2000 |
|---|---|---|---|---|---|
| QAT quantized | 2.9892 | 2.4537 | 2.2310 | 2.1320 | 2.0797 |
| fp32 control | 2.7023 | 2.3086 | 2.1329 | 2.0196 | 1.9375 |

## Model size / byte accounting (MEASURED from actual arrays)

| metric | value |
|---|---|
| total params | 131,584 (131,072 ternary weights + 512 biases) |
| active params per token | 131,584 (dense RNN — all matrices touched every token) |
| executed adds/subs per token | 37,793 (see op table) |
| deploy bytes: 2-bit packed weights | 32,768 B |
| deploy bytes: fp16 per-row scales (768 rows) | 1,536 B |
| deploy bytes: fp16 biases | 1,024 B |
| **deploy total** | **35,328 B = 34.5 KiB (2.156 bits/param effective)** |
| fp32 total | 526,336 B (514 KiB) → **14.90× cut** |
| fp16 total | 263,168 B → 7.45× cut |
| state size (recurrent h) | **512 B, identical for sequence length 128 and 1024 (TEST PASSED)** |

## Executed ops per token at inference (ANALYTIC, from actual quantized weights)

Ternary matvec y_r = alpha_r · Σ_{j: s_rj≠0} s_rj·v_j ⇒ 0 multiplies, nnz adds, 1 scale/row.
Wx/Wg are consumed as one-hot lookups ⇒ 0 adds, one packed-row gather each.

| op | formula | ops/token |
|---|---|---|
| Wr matvec adds | nnz(Wr) = 9,255 of 16,384 (56.5%) | 9,255 |
| Ug matvec adds | nnz(Ug) = 9,355 of 16,384 (57.1%) | 9,355 |
| Wout matvec adds | nnz(Wout) = 19,183 of 32,768 (58.5%) | 19,183 |
| Wx, Wg lookups | 2 × 128 gathered entries, 0 adds | 0 adds (256 gathers) |
| per-row scalar scales | 768 output rows | 768 mults |
| gate mix h = z + g·(h−z) | d = 128 | 128 mults + 256 adds |
| sigmoid + tanh | d each | 256 (LUT-able) |
| **total arithmetic ops** | | **39,201** |
| dense fp32 equivalent | Wx+Wg+Wr+Ug+Wout = 131,072 MACs | 262,144 flops |
| **ternary vs dense** | | **15.0% of fp32 flops (29.9% counting 1 MAC = 1 op)** |

nnz fraction overall: **48.6%** (spec expected 50–60%: recurrent/output matrices land in 56–59%,
the two 256-wide input lookup tables compress further to 37–42%).

Memory traffic per token (ANALYTIC): packed blobs + scales + biases scanned per token
= **19,008 B** (matvecs scan full packed rows; lookups fetch one 32-B packed row per byte,
column-major packing assumed for Wx/Wg) vs **526,336 B** fp32 → **27.7× cut**. On a DDR3-era
laptop this traffic cut, not the arithmetic, is likely the dominant real-world win.

## Training ops per token (ANALYTIC)

| phase | ops/token | note |
|---|---|---|
| forward (quantized, multiply-free) | 39,201 | as above |
| backward, data grads (dlogits@Wout, daz@Wr, dag@Ug) | 65,536 MACs | **NOT multiply-free**: STE backward multiplies dense gradients by (quantized) weight values |
| backward, weight grads (dlogits.T@h, daz.T@h, dag.T@h) | 65,536 MACs | dense by construction |
| scatter dWx, dWg | 2×128 column writes | |
| requantize W → W_q every step | ~1M ops / 1024 tokens ≈ 1,000 | O(P) elementwise per step |
| Adam update | ~10 ops/param / 1024 tokens ≈ 1,285 | O(P) |
| **training total** | **≈ 173K op-equiv/token** | ≈ 66% of a fully fp32 dense fwd+bwd step |

Honest conclusion: **ternary cuts INFERENCE arithmetic and bytes, not training cost** — the STE
backward is dense and dominates. NumPy confirms: QAT training throughput (19,692 tok/s MEASURED)
≈ fp32-control throughput (19,207 tok/s MEASURED).

## Wall-clock (MEASURED, with the mandatory caveat)

| metric | value |
|---|---|
| training throughput (QAT, sustained over 2000 steps, 104.0 s wall) | 19,692 tok/s |
| training throughput (fp32 control, 106.6 s wall) | 19,207 tok/s |
| generation (greedy, batch 1, deploy precision) | 7,738 tok/s (last run; 11,875 in a less-contended run) |
| full-val stream eval (47,338 B, batch 1) | 4.9 s |
| peak RSS training | 47.7 MiB (ru_maxrss 48,888 KB) |
| peak RSS eval | 40.2 MiB; generation 35.9 MiB |
| val2000 eval used by verify_checkpoint | < 1 s |

**Caveat, both sides (quantified):** NumPy vectorization favors dense code, so the ternary path is
NOT faster wall-clock here. One (128×128) matvec (MEASURED): dense fp32 BLAS 1.9 µs; ternary-as-
dense 1.7 µs (parity — the zeros are not exploited); a semi-sparse gather-add kernel 752 µs and the
literal Python add/skip kernel 9.0 ms — the latter two are Python-interpreter-bound and prove
*numerical equivalence* (exact match), not speed. A tuned scalar C add/skip kernel on the target
Pentium-class CPU (ANALYTIC estimate: ~17.8K adds at ~1/cycle + 2-bit decodes ≈ 18–40 µs) vs a
scalar fp32 dense matvec (~32K MACs ≈ 60–130 µs) would be **~2–4× faster wall-clock**, and would
read **27.7× fewer weight bytes** per token — likely memory-bound on DDR3, where the traffic cut
dominates. Conversely, NumPy understates dense-BLAS speed on SIMD-capable hardware. Both
directions are stated; no SIMD (AVX2/VNNI) tricks are assumed by the algorithm (SSE-era at most).

## Tests (all PASS — `python3 tests/test_core.py`)

| test | result |
|---|---|
| TWN hand-computed 3×3 quantization == exact expected S and alpha | PASS |
| 2-bit pack/unpack roundtrip lossless (3×3, 128×256, 256×128) | PASS |
| literal add/skip kernel == vectorized ternary matvec (exact) | PASS |
| determinism: same seed/checkpoint → identical first 100 generated bytes | PASS |
| bounded state: 512 B for seq-len 128 AND 1024 | PASS |
| checkpoint save/load roundtrip: identical val[:2000] loss (2.079676) | PASS |

Long-range probe (`probe_longrange_val.txt`): **not run** — it requires training on
`probe_longrange_train.txt` (different domain with `[K####]`/RECALL format); evaluating a
main-corpus model on it would measure domain shift, not long-range state. Scoped out honestly;
the bounded-state property itself is covered by the state-size test + carried-state training.
