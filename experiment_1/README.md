# Experiment 1 — Delta-Rule Fast-Weight Linear State (byte LM)

Mechanism family: bounded associative memory replacing attention AND the KV cache.
Ranked #3 of 20 (score 4.450), the only mechanism with 5/5 cross-bot consensus.

## What it is

A byte-level LM whose **only** cross-token state is a fast-weight matrix
`M ∈ R^{d×r}` (d=128, r=32). No attention, no KV cache, no ring buffer, no
positional encoding. `M` is written by the **delta rule** — an online
least-squares error-correcting write — and read by a query vector:

```
x_t = E[byte_t]                                   # embedding 256 -> d (learned table)
k_t = tanh(Wk x_t)          in R^r                # write key
v_t = tanh(Wv x_t)          in R^d                # write value
q_t = tanh(Wq x_t)          in R^r                # read query
err_t = M_{t-1} k_t - v_t
M_t = M_{t-1} - beta * err_t k_t^T                # DELTA RULE (d×r, FOREVER)
y_t = M_t q_t                                     # retrieval (post-update M)
h_t = tanh(W1 [x_t ; y_t])                        # 2d -> d
logits_t = W2 h_t + b2                            # d -> 256, softmax CE
beta = sigmoid(b_raw) ∈ (0,1), b_raw init 0 => beta = 0.5 (learned scalar)
```

The delta rule makes `M` a self-correcting associative memory: at each token it
moves the stored `k→v` map so that `M k_t` is closer to `v_t`, scaled by `beta`.
Because `k, v` are tanh-bounded, `M` is norm-bounded (online ridge-regression
tracker) — the state **never grows**: 16,384 bytes regardless of sequence length.

## How to run

```bash
bash run.sh        # train (2000 steps) -> probe fine-tune -> evaluate -> generate -> tests
python3 train.py              # training only
python3 evaluate.py           # val split + probe eval + analytic op tables
python3 generate.py --n 200   # greedy generation, batch 1
python3 tests/test_core.py    # 5 unit tests (incl. delta-rule hand example + grad check)
```

## Design decisions

1. **Spec-exact core; small documented additions.** Architecture, dims (d=128,
   r=32), delta-rule form, post-update retrieval `y_t = M_t q_t`, and learned
   scalar `beta` follow the assigned spec exactly. Additions: global grad-norm
   clip 1.0, linear lr decay 1e-3 → 1e-4, Adam.
2. **Truncated BPTT through the delta rule** (it is differentiable): 64-step
   windows, gradients truncated at window start, but **state M is carried across
   windows** (detached) — matching how the model is evaluated (state persists for
   the whole val stream). Wrap-around at stream-region end resets M to zeros.
   Backward math is verified against central finite differences (float64, 49
   param entries, rel err < 1e-4) in `tests/test_core.py`.
3. **State accounting**: persistent per-stream state = `M` only = `d*r*4 =
   16,384 B`. `h_t` is a per-token transient (h = f(x_t, y_t) is not recurrent),
   so the brief's `d*r*4 + h*4` formula applies only if h were carried; we carry
   strictly less state than the spec formula assumes. `beta` is a weight, not
   per-stream state.
4. **Batching**: 16 parallel streams walk 16 contiguous regions of the 852 KB
   train split; 2000 steps × 64 tokens × 16 streams = 2.05 M tokens (~2.4 epochs).
5. **Queries are functions of the current byte only** (spec: `q_t = tanh(Wq x_t)`).
   This limits exact multi-byte key→value recall (see FAILURES_OR_LIMITS.md) but
   keeps per-token cost minimal.
6. float32 throughout; float64 only inside the gradient-check test. No BLAS tricks
   beyond what NumPy matmul does on 2 cores; portable scalar-friendly op profile
   (all hot ops are matvecs, outer products, elementwise tanh).

## Files

- `model.py` — DeltaLM (forward, BPTT backward, Adam, op tables), single source of truth for the math.
- `train.py` — streaming truncated-BPTT training, CSV log, checkpoint save.
- `probe_finetune.py` — short fine-tune on the long-range probe corpus (secondary eval).
- `evaluate.py` — shared-protocol eval (val + probe), RECALL-line breakdown, analytic op tables.
- `generate.py` — greedy batch-1 generation + tok/s.
- `verify_checkpoint.py` — loads `checkpoints/model_final.npz`, generates 200 bytes, prints val loss on 2000 bytes.
- `tests/test_core.py` — 5 tests: delta-rule hand example, BPTT gradient check, bounded state (128 vs 1024 vs 4096), determinism, checkpoint roundtrip.
- `configs/config.json` — all hyperparameters.
- `checkpoints/model_final.npz`, `checkpoints/model_probe.npz`, `logs/train_log.csv`.
