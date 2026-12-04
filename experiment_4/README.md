# Experiment 4 — Ternary Weights {-1, 0, +1} (multiply-free forward)

Mechanism family: **weight precision** (TWN-style ternary quantization, rank 9 overall, 4/5 cross-bot
consensus). All five weight matrices are quantized to three levels in the forward pass, so every
matvec becomes **add / subtract / skip — zero multiplies** — and weights store at **~2 bits/param**.

## Math spec

Byte-level LM (V = 256, no tokenizer), 1-layer gated RNN, d = 128:

```
x_t       : one-hot byte (256)
e_t       = Wx[:, x_t]                     # embedding = TERNARY table lookup (d = 128)
eg_t      = Wg[:, x_t]                     # gate input lookup
g_t       = sigmoid(Wg x_t + Ug h_{t-1} + bg)      # recommended sigmoid gate (included)
z_t       = tanh   (Wx x_t + Wr h_{t-1} + bz)
h_t       = z_t + g_t * (h_{t-1} - z_t)    # == g*h_{t-1} + (1-g)*z_t, 1 mult + 2 adds/dim
logits_t  = Wout h_t + bout                # predict byte x_{t+1}, softmax CE
```

Ternary quantization (TWN), applied **per output row** to Wx, Wg, Wr, Ug, Wout:

```
delta_r = 0.7 * mean_j |W_rj|
S_rj    = sign(W_rj) * (|W_rj| > delta_r)     in {-1, 0, +1}        (2 bits packed)
alpha_r = mean(|W_rj| : |W_rj| > delta_r)     per-row fp16 scale
W_q     = alpha_r * S_r                       (forward uses W_q)
```

Forward matvec with ternary weights (`v` = dense activation vector):

```
y_r = alpha_r * SUM_{j : s_rj != 0} s_rj * v_j
```

The sum accumulates **only additions/subtractions and skips** (s_rj ∈ {-1,0,+1}); the single scalar
scale per row is the only multiply. Hand-verified against a literal Python add/skip kernel in
`tests/test_core.py` (exact match).

Training = **train-at-deploy-precision**: latent fp32 weights updated by Adam; the forward pass
re-quantizes W → W_q **every step**; straight-through estimator (gradient w.r.t. W_q flows to the
latent W unchanged; alpha is treated as constant). Truncated BPTT over T = 64, batch 16, with the
recurrent state **carried across chunks** (detached) over 16 disjoint sequential streams of the
train split.

## Design decisions (documented per spec)

1. **The embedding IS the input matrix Wx (128×256), ternary-quantized, read as a lookup table.**
   The spec allowed fp16 or ternary for the embedding; ternary was chosen because a one-hot input
   turns the input transform into a free row-gather, keeping the whole model multiply-free and the
   storage uniform. The gate's input projection Wg (128×256) is the same kind of lookup.
2. **The recommended sigmoid gate is included** (`h_t = g_t*h_{t-1} + (1-g_t)*z_t`), computed in the
   algebraically identical 2-op form `h = z + g*(h - z)`.
3. **`grad_clip = 5.0`** (global norm) is a small defensive addition beyond the minimal spec —
   STE gradients through the ternarizer are noisy; clipping kept Adam stable (no overflow observed).
4. **Biases stay fp16 at deploy** (512 params = 0.4% of all params; not worth ternarizing).
5. **Stream-eval state resets** right before the second `b"\n"` of a blank-line boundary
   (`b"\n\n"`); a no-reset variant is also measured (see RESULTS.md). Training carries state across
   chunk boundaries, so the model handles both.
6. **NumPy executes ternary matvecs in dense vectorized form** (`alpha[:,None]*S` as float32).
   Vectorization favors dense code, so NumPy wall-clock does NOT show the mechanism's win — the win
   is in ANALYTIC op counts, memory traffic, and bytes, and would be realized by add/skip kernels on
   the target scalar CPU (quantified on both sides in RESULTS.md).
7. **A same-seed fp32-forward control model** (`train.py --control`, identical arch/data/steps) was
   trained to measure the true precision cost of ternary QAT, and its post-training ternarization
   (PTQ) to show why train-at-deploy-precision is required.

## Files / how to run

```
run.sh                     # one command: unit tests -> train -> evaluate -> generate -> verify
python3 train.py           # trains the ternary (QAT) model  -> checkpoints/model_final.npz
python3 train.py --control # trains the fp32-forward control -> checkpoints/model_control.npz
python3 evaluate.py        # val/test losses, quantization-gap table, ops+bytes accounting, microbench
python3 generate.py        # greedy generation (batch 1, deploy precision)
python3 verify_checkpoint.py
python3 tests/test_core.py # determinism, bounded state, roundtrip, hand-computed TWN 3x3
```

Hyperparameters in `configs/config.json`: d=128, seq 64, BPTT 64, batch 16, Adam lr 1e-3,
2000 steps (2.05M tokens ≈ 2.4 epochs), delta_coef 0.7, seed 0, threads pinned to 1 (determinism +
fair sharing of the 2-core sandbox).

## Results summary (see RESULTS.md for the full MEASURED table)

* val **2.1884 nats/byte** (deploy 2-bit ternary) vs bigram 2.6417 — **learning demonstrated**.
* Precision cost vs same-seed fp32 control: **+0.158 nats/byte**; post-training ternarization of
  the control without QAT is catastrophic (**+1.13**) — ternary needs train-at-deploy-precision.
* 131,072 weight params in **35,328 bytes** (2.16 bits/param effective), 14.9× vs fp32.
* ANALYTIC inference cost: **39,201 arithmetic ops/token** = 15.0% of dense fp32 flops; weight
  memory traffic 19.0 KB/token = 3.6% of fp32 (27.7× cut). State: 512 bytes, sequence-length-free.
