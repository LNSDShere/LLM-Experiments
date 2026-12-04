# RESULTS — Experiment 5: surprise/error-gated sparse updates on a standard GRU byte-LM

Task 4-5f (finisher session). All numbers below are labeled **MEASURED** (from run logs,
wall-clock, shared eval protocol) or **ANALYTIC** (op-accounting formulas, no measurement).

## 0. Evaluation-scorer incident (read first)

The scorer used for the in-training val probe (`GRULM.stream_nll`) had a genuine bug: it fed
byte `i` as input and scored the NLL against **byte `i` itself** (self-prediction) instead of
the next byte `i+1` the model is trained to predict. The bug was in the EVALUATION path only —
training (`xb`/`yb` shifted by one) was always correct, so **both checkpoints are valid** and
**no retraining was needed**. With the buggy scorer, the well-trained control probed at
5.5745 ("worse than uniform", because a sharp model confidently predicts next-byte-like
distributions that are anticorrelated with the current byte) and the less-sharp gated model at
3.6646. After the fix (returns `len(data)-1` next-byte NLLs; verified against `batch_forward`
on identical contiguous bytes), the corrected probes are 1.6540 (control) and 2.8744 (gated).
The stale `val_probe_loss` fields inside `logs/train_meta_*.json` are superseded by
`logs/eval_results.json` and `logs/val_probe_postfix.json` and are retained unmodified for
auditability. The `final_threshold: NaN` in the control meta is **by design** (control mode has
no gate; mask ≡ 1) — confirmed by `logs/train_log_control.csv` (frac_selected = 1.000 at all
2500 steps, train NLL 5.55 → 1.53), so hypothesis "control used the gated path / never learned"
is refuted.

## 1. REQUIRED comparison — gated vs control (2500 steps each, identical seed/init, data
order, lr, clip; only the gate differs)

| metric | control (all tokens update) | gated q=0.25 | source |
|---|---|---|---|
| val loss (MEASURED, full 47338-B val split, streamed) | **1.7235** nats/byte | **2.8718** nats/byte | eval_protocol |
| test loss (MEASURED, 47339 B) | 1.7530 nats/byte | 2.8751 nats/byte | eval_protocol |
| val probe 8000 B, post-fix (MEASURED) | 1.6540 | 2.8744 | logs/val_probe_postfix.json |
| beats bigram 2.6417? | **YES** → learning demonstrated | **NO** → learning NOT demonstrated at equal steps | — |
| train sec/step (MEASURED, all 2500 steps) | 0.1917 | 0.1692 (ratio **0.882**, −11.8%) | train_meta |
| train wall-clock (MEASURED) | 479.2 s | 423.1 s (ratio 0.883) | train_meta |
| training tokens/sec (MEASURED, sustained) | 5342 | 6051 (ratio 1.132) | train_meta |
| fraction selected (MEASURED) | 1.0000 | 0.2361 mean (first-20% 0.2023, last-20% 0.2457, median 0.2363) | gate_fraction CSV |
| training-compute ratio, **ANALYTIC** ideal per-token `f + frac·2f` vs `f + 1.0·2f` | 1.000 (by definition) | **0.4907** at frac=0.2361 | op accounting |
| training-compute ratio, **ANALYTIC** this implementation (dense-through-time BPTT; only output-layer + embedding backward and their Adam updates skipped): `f + BWD_DENSE + frac·BWD_SKIPPABLE + u_dense + frac·u_emb` vs `f + 2f + u` | 1.000 | **0.8410** (332,047 vs 394,822 ops/token) | op accounting |
| wall-clock ratio vs **ANALYTIC** op ratio | — | MEASURED 0.882–0.883 vs ANALYTIC 0.841: consistent given fixed per-step Python/NumPy dispatch overhead that gating cannot remove | — |
| peak RSS (MEASURED) | 49.2 MB | 54.6 MB | ru_maxrss |

**Honest reading of the trade:** at equal steps the gate cuts wall-clock by ~12% (ANALYTIC op
cut for this GRU implementation: ~16%) but costs **+1.15 nats/byte** on val (2.8718 vs 1.7235),
because ~76% of tokens get zero gradient per step. The idealized per-token cost model
(`f + q·2f + q·u`, ratio 0.49) is NOT achieved by an RNN trained with BPTT — gradient reach
through the recurrent state makes the through-time backward effectively dense (ANALYTIC: a
(row,t) cell has nonzero incoming gradient with probability `1-(1-q)^(T-t)`; average ~95% at
q=0.25 over 64 steps). See FAILURES_OR_LIMITS.md §7.

## 2. Baselines and success bar (MEASURED via data/eval_protocol.py on the val split)

| model | val nats/byte | beats bigram 2.6417? |
|---|---|---|
| uniform | 5.5452 | – |
| unigram | 3.2731 | – |
| bigram (success bar) | 2.6417 | – |
| **control GRU (all-token updates)** | **1.7235** (test 1.7530) | **YES — learning demonstrated** |
| **gated GRU q=0.25 (this experiment's mechanism)** | **2.8718** (test 2.8751) | **NO — learning NOT demonstrated** at q=0.25 / 2500 equal steps (beats unigram 3.2731, not bigram) |

Gate-transfer (MEASURED): 34.62% of held-out val tokens exceed the gated run's final training
threshold 2.8278 — more than the train-time 25% target, i.e. the val stream is relatively
"more surprising" than late training data under this model.

## 3. Required measurements table (brief §6)

| metric | value | kind |
|---|---|---|
| total params | 164,480 (E 32,768; Wxz/Uxz 32,768 ea; Wn/Un 16,384 ea; bxz 256; bn 128; Wout 32,768; bout 256) | ANALYTIC (architecture) |
| active params per token at inference | 164,480 (dense GRU; nothing dropped at inference) | ANALYTIC |
| weight bytes | 657,920 B (fp32, **32 bits/param**, not quantized) | ANALYTIC |
| state size per token | **512 B** (h: 128 × fp32) — sequence-length independent; test 2 verifies identical state bytes at L=128 vs L=1024. The NLL window (deque ≤4096 f64) is a TRAINING-LOOP statistic, not inference state | ANALYTIC + MEASURED test |
| training tokens/sec, sustained | control 5342, gated 6051 (MEASURED wall-clock incl. 5-run concurrent contention) | MEASURED |
| generation tokens/sec (greedy, batch 1) | control 31,382 B/s, gated 32,316 B/s (4000-byte run) | MEASURED |
| streaming eval rate | ~26.6–27.1 KB/s batch 1 | MEASURED |
| val loss vs baselines | see §2 | MEASURED |
| peak RSS | control 49.2 MB, gated 54.6 MB (limit < 1 GB) | MEASURED |
| test hardware | 2 cores (`nproc`), Intel(R) Xeon(R) Processor, RAM 4,138,564 kB (~3.95 GB), numpy 2.1.3, Python 3 | MEASURED |

### Arithmetic ops per token at inference (ANALYTIC, MACs + elementwise, d=128, V=256)

| op | MACs |
|---|---|
| x@Wxz (d×2d) | 32,768 |
| h@Uxz (d×2d) | 32,768 |
| x@Wn (d×d) | 16,384 |
| (r⊙h)@Un (d×d) | 16,384 |
| h@Wout (d×V) | 32,768 |
| **total MACs (f)** | **131,072** |
| sigmoid×2, tanh, gating blends, softmax-256, argmax/softmax exp | ~3,100 elementwise |
| **inference total** | **~134,200 ops/token ≈ 0.13 MFLOP** |

### Training ops per token (ANALYTIC; forward + backward + optimizer, measured fraction q=0.2361)

| component | control | gated (this impl) |
|---|---|---|
| forward (f) | 131,072 | 131,072 |
| backward through-time (dense; dWxz/Uxz/Wn/Un, dh chain) | 180,224 | 180,224 |
| backward skippable (dWout accum 32,768 + dx/E-scatter 49,152) | 81,920 | ×q → 19,341 |
| Adam + clip (u: dense 1,350 + emb 256 per-token equiv.) | 1,606 | 1,350 + q·256 = 1,410 |
| **total** | **394,822** | **332,047 (0.841×)** |
| idealized per-token-local (NOT this GRU): f + q·2f + q·u | — | 193,341 (0.490×) |

The dWout/dE backward and the embedding Adam updates are true structural skips (row gathers /
scatter-adds on selected rows only; sparse Adam leaves unselected rows bit-exactly unchanged —
unit-tested). The through-time backward is deliberately dense (see README §"Which backward
work is structurally skipped").

### Memory traffic per token (ANALYTIC estimate, fp32, algorithm level)

- Inference: every weight read once per token → 657,920 B weights + h/logits r/w ≈ **0.66 MB/token**.
- Training (control): weights read ~2× (fwd+bwd) + grads write + Adam (m,v read+write) + params
  read+write ≈ 657,920 × ~9 ≈ **5.9 MB/token** (+ ~7 KB activations r/w).
- Gated saves only the embedding-side slice for unselected tokens: E is 4.98% of params →
  param-side traffic reduction ≈ (1−q)·4.98% ≈ **3.8%** — memory traffic is dominated by the
  recurrent+output weights, which stay dense. Honest conclusion: at this scale the gate is a
  compute-side mechanism, not a memory-traffic mechanism.

NumPy honesty note: op counts are algorithm-level (MACs/adds/comparisons the algorithm
executes). Wall-clock in this sandbox includes large fixed Python/NumPy dispatch overhead per
step; a tuned scalar C implementation on the target Pentium-class laptop would shift ratios in
BOTH directions (smaller fixed overhead → the 0.841 op ratio would show up more fully in
wall-clock; but also slower SSE-era MACs). No AVX2/VNNI assumptions anywhere.

## 4. Conclusions (honest)

1. **Control: learning demonstrated.** 1.7235 nats/byte val, 32% below the bigram bar, from
   random init, weights-only, bounded 512-B state, shared protocol.
2. **Gated q=0.25: learning NOT demonstrated** at equal steps (2.8718 > 2.6417). The mechanism
   trains stably (selection fraction converges to ~q: 0.2457 over the last 20% of steps;
   gate-transfer on held-out data 34.6%) and saves ~12% wall-clock, but at 2500 equal steps it
   sees ~4× fewer gradient tokens, and the quality cost dominates. Fair tests that are NOT
   reported here and would be needed before claiming usefulness: equal-gradient-token budget
   (gated ~10,000 steps vs control 2500), larger q sweep (0.1/0.5), or per-token-local
   architectures where the idealized 0.49× op ratio is actually reachable.
3. The eval-scorer incident (§0) is itself a lesson recorded in FAILURES_OR_LIMITS.md: an
   evaluation path bug made a healthy control look broken and a weaker model look better;
   train/val consistency checks (here: control train-NLL 1.53 vs probe 5.57 — an impossible
   gap) are what surfaced it.
