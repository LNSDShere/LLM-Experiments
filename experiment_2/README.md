# Experiment 2 — Diagonal State-Space Layer (S4D/LRU-style) Byte LM

**Family:** bounded-state rival backbone. Per-channel linear recurrence, O(d) state and
O(d) recurrence ops per token — replaces softmax attention AND the KV cache entirely.

## Mechanism

Byte-level LM (V=256, no tokenizer). Learned embedding table `E: 256 -> d=128`,
`x_t = E[byte_t]`. Two STACKED diagonal SSM layers (layer l>1 consumes the previous
layer's output `y^(l-1)_t`):

```
u_t = W_in^l x_t                        # d x d input matvec
a_t = sigmoid(gamma_l + W_g^l x_t)      # INPUT-DEPENDENT per-channel decay, a_t in (0,1)
s_t = a_t * s_{t-1} + (1 - a_t) * u_t   # gated one-step input (per-channel convex combination)
y_t = tanh(C^l * s_t)                   # learned per-channel output scale + squashing act
```

Mixer: `h_t = tanh(W1 [x_t ; y1_t ; y2_t] + b1)`, readout `logits = W2 h_t + b2` (-> 256),
softmax CE.

**Why the state is bounded:** for every channel, `s_t` is a convex combination of
`s_{t-1}` and `u_t` (weights `a_t` and `1-a_t`, both in (0,1) because the sigmoid argument
is clipped to +-15). Hence `|s_t| <= max_k |u_k|` for the whole stream — the state cannot
blow up, and its size is exactly `n_layers * d` floats = **1024 bytes**, independent of
sequence length. No attention, no KV cache, no ring buffer.

**Why input-dependent decay matters:** `a_t = sigmoid(gamma + W_g x_t)` lets the model
hold a channel near `a ~ 1` (long integration timescale, half-life `ln 2 / (-ln a)`) when
the input says "remember", and flush it toward `a ~ 0` when the input says "overwrite".
This is the S4D/LRU lever: timescales become a learned, input-conditioned function.

## Design decisions (documented deviations from the minimal spec)
- Layer stacking: layer 2 consumes `y1` (the spec's `W_in^l x_t` is read generically with
  `x_t` = the layer's input). The mixer still sees `[x_t; y1_t; y2_t]` as specified.
- Sigmoid argument clipped to +-15 so `a_t` stays strictly inside (0,1) even for extreme
  inputs (guarantees the bounded-state property unconditionally).
- Small biases `b1` (128), `b2` (256) on mixer/readout (negligible params, standard).
- `W_g` is FULL `d x d` (spec allows this at d=128). A diagonal/banded `W_g` would save
  ~16k MACs/token per layer — documented as a lever in FAILURES_OR_LIMITS.
- `C^l` is learnable (init 1.0); `gamma_l` init 1.5 (baseline decay a~0.82, half-life ~3.5
  tokens) — short-range structure dominates byte text, input dependence raises `a` when
  useful.
- Training windows are random 64-byte crops with zero-initialized state each window
  (honest: no state carried from unrelated positions); evaluation streams contiguous
  bytes WITH state carried across the stream (protocol), resetting at `b"\n\n"`.
- Adam with global grad-norm clip 1.0 (stabilizes recurrent training).
- Extra artifact: after main training we CONTINUE training 600 steps on the probe's own
  train split (`probe_longrange_train.txt`) and save `checkpoints/model_probe.npz`, so the
  family-specific long-range claim is tested in-distribution (probe has its own val split
  and baselines). The main `model_final.npz` is never trained on probe data.

## Exact training (truncated BPTT)
The diagonal recurrence has an O(d)-per-channel adjoint, so BPTT-64 is exact inside the
window at the same cost class as the forward pass:
```
S_t = dY_t * C * (1 - y_t^2) + a_{t+1} * S_{t+1}        # state adjoint, O(d) per step
da_t = S_t * (s_{t-1} - u_t);  dG_t = da_t * a_t(1-a_t)  # through the sigmoid gate
dU_t = S_t * (1 - a_t)                                   # through the input gate
dW_in += dU_t^T x_t;  dW_g += dG_t^T x_t;  dgamma += dG_t
```
Verified against finite differences (all sampled coordinates match; worst absolute error
< 1e-4, worst relative error only on coordinates whose true gradient is ~1e-7).

## How to run
```
bash run.sh            # train (+probe continuation) -> evaluate -> generate -> tests
python3 train.py       # training only
python3 evaluate.py    # main val + probe val vs baselines, writes logs/eval_results.json
python3 generate.py --prompt "the " --n 200
python3 tests/test_core.py
python3 verify_checkpoint.py   # standalone: loads checkpoint, generates 200 B, val loss on 2000 B
```

## Hyperparameters (configs/config.json)
d=128, d_mix=128, layers=2, seq_len=64, BPTT=64, batch=16, Adam lr=1e-3, 2000 main steps
+ 600 probe steps, seed=1234, float32. Total params **181,120** (724 KB fp32), state
**1024 bytes**.

## Files
- `model.py` — model, exact BPTT, Adam, streaming eval (`stream_nll`)
- `train.py` / `generate.py` / `evaluate.py` / `verify_checkpoint.py`
- `tests/test_core.py` — determinism, bounded state, roundtrip, decay-stability +
  hand-computed recurrence + magnitude bound + steady state
- `RESULTS.md` (measured numbers) · `FAILURES_OR_LIMITS.md` (honest limits)
- `configs/config.json` · `checkpoints/model_final.npz` (+`model_probe.npz`) · `logs/`
