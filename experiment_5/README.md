# Experiment 5 — Surprise/Error-Gated Sparse Updates (Task 4-5, PULSE)

## What the mechanism is

The mechanism lives entirely in the **training loop**: skip the backward pass for
predictable tokens. On natural text a large fraction of bytes are trivially
predictable (spaces after letters, common bigrams); spending full backprop on
them wastes compute. The architecture is deliberately **ordinary** — a standard
GRU byte-LM — so that any measured effect isolates the gating mechanism, not the
backbone.

**Gate.** During training we keep a streaming window (a `deque` with capacity
4096) of the most recent per-token NLLs from the forward pass. Before each
batch's backward pass:

```
threshold = (1 - q)-quantile of the streaming window        # q = 0.25 -> ~25% selected
mask[b,t] = 1  iff  NLL[b,t] > threshold                    # "surprising" token
```

*Interpretation note:* the task text says "SELECTED iff NLL exceeds the q-quantile
(q=0.25 -> ~25% of tokens trigger)". Exceeding the plain 0.25-quantile would
select 75% of tokens, so to match the stated *intent* (~25% selected) the
threshold is the **(1−q)-quantile** (upper-q quantile). `q` = fraction of tokens
that trigger a full backward. The window is updated with ALL token NLLs of the
current batch after selection (strictly-past statistic, no self-inclusion).

Unselected tokens contribute **exactly zero gradient** that step. Their loss is
still computed and logged (so the loss curve is comparable to control).

## Architecture (ordinary by design)

Byte-level, V=256, standard GRU, d=128:

```
x_t      = E[byte_t]                              E: (256,128)
[rp; zp] = x_t @ Wxz + h_{t-1} @ Uxz + bxz        Wxz,Uxz: (128,256)
r = sigmoid(rp)   z = sigmoid(zp)
n_pre    = x_t @ Wn + (r ⊙ h_{t-1}) @ Un + bn     Wn,Un: (128,128)
n        = tanh(n_pre)
h_t      = z ⊙ h_{t-1} + (1 - z) ⊙ n
logits   = h_t @ Wout + bout                      Wout: (128,256)
NLL_t    = logsumexp(logits_t) - logits_t[y_t]
```

164,480 params (float32, 657,920 bytes). Inference state = `h` (128 float32 =
**512 bytes**, sequence-length independent). The NLL window is a
TRAINING-LOOP statistic only — it is NOT part of inference state; inference is
a pure bounded-state GRU stream.

## Training

- seq len 64, batch 16, truncated BPTT 64 (= detach every batch; recurrent
  state `h` carried across batch boundaries, reset at epoch wrap), Adam lr 1e-3,
  grad-clip global norm 5.0, 2500 steps (2.56 M tokens ≈ 3 epochs of the 852 KB
  train split), seeded init (seed 1234), deterministic positional data order
  (no shuffling).
- Gated run: loss normalized by the number of SELECTED tokens, so each selected
  token contributes a control-comparable gradient; Adam's scale-normalization
  makes the remaining difference second-order.
- Control run (required control): identical GRU, identical seed, identical data
  order, identical steps/lr/clip; every token updates.

## Which backward work is structurally skipped (vs zero-masked)

True structural skips (row slicing, not zero-masking):
1. **Output-layer backward** `dWout, dbout`: only selected tokens' rows are
   gathered → `h_sel.T @ dlogits_sel` (n_sel×128×256 instead of 1024×128×256).
2. **Embedding backward + update** `dE`: only selected tokens' rows are
   gathered, scatter-added, and Adam-updated (sparse Adam on selected rows
   only — untouched rows are bit-exactly unchanged, so there is no stale-
   momentum drift and the update cost scales with the selection fraction).

Dense (zero-mask-equivalent, NOT skippable per token):
3. **Recurrent-through-time backward** (`dh` propagation, `dWxz/dUxz/dWn/dUn`):
   in an RNN the gradient of any selected token at (row, t) flows back through
   `h_{t-1}, h_{t-2}, ...` to every earlier step of that row, so almost every
   (row, t) cell has nonzero incoming gradient whenever ANY later token in the
   row was selected. ANALYTIC: at selection fraction q, the expected fraction of
   cells with nonzero gradient is `1-(1-q)^(T-t)`; averaged over a 64-step
   window this is ~95% at q=0.25 — compaction there would save ~5% of the
   backward at heavy gather/scatter overhead, so it is deliberately dense.
   Consequence: for an RNN the idealized per-token cost model
   `f + q·(2f) + q·u` overstates the saving; the honest measured ratio is
   reported in RESULTS.md.

## How to run

```bash
./run.sh          # trains control + gated (~10-20 min on 2 cores), tests, evals, generates
# or individually:
python3 train.py --mode control --tag control
python3 train.py --mode gated   --tag final
python3 tests/test_core.py
python3 evaluate.py --checkpoint checkpoints/model_final.npz
python3 generate.py --checkpoint checkpoints/model_final.npz
python3 verify_checkpoint.py
```

The zip ships pre-trained checkpoints (`model_final.npz` = gated q=0.25, byte-identical copy of
`model_q025_scratch.npz`; `model_control.npz` = control); `verify_checkpoint.py` only needs
NumPy.

## Finisher-session fixes (important)

- **Evaluation-scorer bug fixed in `model.py::stream_nll`**: it previously scored byte `i`
  against ITSELF (self-prediction) instead of the next byte. Training was always correct, so
  the shipped checkpoints are valid — only eval numbers changed. Corrected val losses (full
  47338-byte split, shared protocol): control **1.7235**, gated q=0.25 **2.8718** nats/byte
  (baselines: uniform 5.5452, unigram 3.2731, bigram 2.6417). Details: RESULTS.md §0,
  FAILURES_OR_LIMITS.md.
- Checkpoint tags: control run → `checkpoints/model_control.npz`; gated run →
  `checkpoints/model_q025_scratch.npz` (= `model_final.npz`). Run-gated with `--tag final` to
  write `model_final.npz` directly.
- `summarize.py` tags updated to the actual runs; `evaluate.py` gained `--json` (writes
  `logs/eval_results.json`).

## Results snapshot

Control: learning demonstrated (1.7235 < bigram 2.6417). Gated q=0.25: learning NOT
demonstrated at equal steps (2.8718 > 2.6417), while saving ~12% wall-clock (0.169 vs
0.192 s/step) at measured selection fraction 0.2361. Full tables: RESULTS.md.

## Family-specific measurements (see RESULTS.md)

- Fraction of tokens triggering updates over training → `logs/gate_fraction.csv`
  (per-step CSV; summarized in RESULTS.md).
- Val loss gated vs control vs uniform/unigram/bigram (shared eval protocol,
  streamed batch-1, reset at document boundaries).
- Wall-clock sec/step gated vs control (MEASURED; structural skip = items 1-2).
- State bytes for sequence length 128 vs 1024 (test 2 in tests/test_core.py).
- Streaming NLL percentile unit test: window statistic == naive recomputation
  (test 4a in tests/test_core.py).
