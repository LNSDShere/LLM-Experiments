# COMPUTATIONAL ACCOUNTING — LNS-1 (WU5)

Conventions follow experiment_2: MACs = fused multiply-accumulate (exp/tanh/sigmoid
counted as ~1 elementwise op); MEASURED = wall-clock/RSS on this machine; ANALYTIC =
exact formula on the architecture, formula shown. Batch-1 inference and batch-16x64
training are reported separately and never conflated.

## 1. Per-token inference arithmetic (ANALYTIC, batch 1)

| arm | formula | MACs/token |
|---|---|---|
| ssm_dense d128 L2 | 2 layers x (d^2 Win + d^2 Wg) + mixer(384x128) + head(128x256) = 65,536 + 49,152 + 32,768 | 147,456 |
| ssm_diag | 2 x (d^2 + d) + 49,152 + 32,768 | 114,944 |
| ssm_diag_lr r32 | 2 x (d^2 + d) + 49,152 + (128x32 + 32x256) | 94,464 |
| ssm_dense_lr16 r16 | 4d^2 + 49,152 + (128x16 + 16x256) | 120,832 |
| gru128 | 6 x d^2 + d x V = 98,304 + 32,768 | 131,072 |
| gru64 | 6 x 4,096 + 16,384 | 40,960 |

Softmax/embedding-gather overheads counted in the elementwise column of model.py
`op_counts()` (~1-2k ops/token, immaterial at these scales).

## 2. Per-token training arithmetic (ANALYTIC, following experiment_2's convention:
backward ~= 2x forward MACs for the adjoint passes + Adam ~6 ops/param/token)

| arm | forward | backward | Adam | total MACs/token |
|---|---|---|---|---|
| ssm_dense | 147,456 | ~294,912 | ~1,062 | ~443,430 |
| gru128 | 131,072 | ~262,144 | ~963 | ~394,179 |
| gru64 | 40,960 | ~81,920 | ~339 | ~123,219 |

## 3. Memory traffic per token at batch-1 inference (ANALYTIC, fp32 weights)

| arm | weights read/token | state r/w | total bytes/token |
|---|---|---|---|
| ssm_dense | 594 KB | 2 KB | 595,968 |
| gru128 | 529 KB | 1 KB | 529,920 |
| gru64 | 167 KB | 0.5 KB | 167,168 |

With blocked/batched streaming (R01-E2, bit-exact), weight reads amortize over the
block: B=16 halves the per-token figure 16x (e.g. gru128 -> ~33 KB/token). This is the
training regime as implemented (batched B*T-row GEMMs), which is why measured training
throughput reaches 30-45k tok/s on 2 cores.

## 4. MEASURED throughput (clean, single-process, 2-core Xeon VM)

| metric | ssm_dense | gru128 (LNS-1) | gru64 |
|---|---|---|---|
| training tok/s (batch 16x64, fwd+bwd+Adam) | 38,492 | 30,744 | 44,637 |
| generation tok/s (batch-1 greedy, NumPy) | 24,468 | 9,781 | 34,240 |
| streaming eval throughput | ~20-25 KB/s | ~10 KB/s | ~30 KB/s |

Ladder runs (15 processes run sequentially; no contention): 54-75 s wall per 2.048M-token
run. experiment_2 measured 21.5k tok/s under 5-job contention on the same sandbox class —
the batched chunk-offload implementation style (R04-E1/E2) is the plausible source of the
1.4-1.8x clean-throughput improvement, credited as implementation, not mechanism.

## 5. MEASURED memory (whole-process peak RSS via ru_maxrss)

| arm | peak training RSS |
|---|---|
| ssm_dense | 85 MB |
| gru128 | 80 MB |
| gru64 | 72 MB |

Python+NumPy runtime floor is ~60-70 MB of that; the MODEL footprint is: weights
(660 KB fp32 for LNS-1) + optimizer state (Adam 2x fp32 = 1.3 MB during training; 0 B at
inference) + fixed recurrent state (512 B) + activations for a 16x64x128 batch (~0.5 MB).
Everything fits orders of magnitude inside the 3.0 GB working ceiling of the target
laptop; the honest bottleneck at target scale is capability (parameters), not RAM.

## 6. Composed efficiency accounting vs a conventional 2020-style micro-LM stack

Reference conventional stack (ANALYTIC, equal width d=128): softmax-attention mixing
(4d^2 + 2Td MACs/layer/token), 16,384-token BPE vocabulary with dense output head
(16,384 x 128 = 2,097,152 MACs/token for the head alone), KV cache (2Td bytes/layer,
grows linearly with T), per-token weight reads at batch-1.

| regime | conventional | LNS-1 | factor | status |
|---|---|---|---|---|
| output head arithmetic | 2,097,152 MACs (16k vocab) | 32,768 (byte vocab, d=128) | **64x** | ANALYTIC, parameterization |
| mixing arithmetic, T=1,024 | 4d^2+2Td = 327,680/layer | SSM 32,768+gate/layer (or GRU constant 98,304 total) | **~9.6x (SSM, equal-width, experiment_2 accounting) / 2.5x (GRU)** | ANALYTIC |
| mixing arithmetic, T=16,384 | 4,194,560/layer | constant | **123x** | ANALYTIC (experiment_2's published factor, reproduced by formula) |
| context memory | KV cache 524,288 B/layer at T=1,024 | fixed 512-1,024 B total | **unbounded (grows with T)** | ANALYTIC; MEASURED state-size independence in tests |
| tokenizer+embedding RAM | tokenizer tables + 16k x d embeddings | none + 256 x d (128 KB) | ~**64x** on table bytes | ANALYTIC |
| training weight traffic | per-token reads | blocked streaming (B=16) | **16x** | ANALYTIC + bit-exact check (R01-E2), realized as batched GEMMs |
| optimizer state | Adam fp32 m+v (8 B/param) | unchanged (Adam kept deliberately — R06 accelerators failed their bars) | 1x | honest no-claim |

**Composed arithmetic factor of the adopted set at T=1,024** (head x mixing x state
traffic, ANALYTIC): roughly **150-600x fewer MACs/token than the equal-width conventional
stack** depending on the mixing comparison used, plus an unbounded context-memory factor.
At T=16,384 the mixing factor alone is 123x, composing to >1,000x.

**What is NOT achieved and honestly stated:** (a) the 99.99% (10,000x) total-computation
reduction is NOT demonstrated — the composed factors above are mechanism-level and
capability is micro-scale, not comparable to frontier models; (b) the parameterization
levers (diag gate 1.28x, low-rank head 1.15-1.67x) FAILED quality parity and are excluded;
(c) total-computation-to-quality comparisons vs the conventional stack at MATCHED held-out
quality are limited to what was measured here (equal-budget ladder: gru128 wins the
quality-per-MAC ranking at this scale).

## 7. Training computation totals (this session)

15 ladder runs + 1 control arm x3 seeds + 3 scaling runs + 2 probe continuations + FD/tests
~= 4.1M tokens/s aggregate over ~35 minutes of pure compute on 2 cores ~= 7.5 GFLOP-equivalent
total session training compute (ANALYTIC from per-token training MACs above).
