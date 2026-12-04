# Experiment 3 — k-WTA top-k activation sparsity + activity-gated sparse updates

Agent: Engineer Bot 3 "SPARSE", Task ID 4-3. Family: **execution sparsity** — compute
follows the ACTIVE INDICES, not the layer width: forward matvecs execute only over
active rows, backward and weight updates touch only co-active rows.

## Mechanism

Two proposed-together levers from the Phase-3 ranking (k-WTA rank ~25, 5/5 consensus;
activity-gated updates rank 11), combined so that BOTH forward and backward executed
ops are cut:

1. **k-WTA (k-winner-take-all) activation sparsity.** Every hidden layer keeps its
   K=32 largest-magnitude pre-activations (of 256 units) and zeroes the rest:
   `h = mask(z) * z`, `mask = topK(|z|)` via `np.argpartition` (O(d), no sort).
   ~12.5% of units active per layer.
2. **Activity-gated sparse updates.** Because losers are exactly zero, their weight
   gradients are exactly zero by construction; the optimizer is applied ONLY to rows
   with nonzero gradient, so Adam's per-step work scales with co-active synapses
   (measured ~2–7% of parameters per step), not with parameter count.

## Math spec

Byte LM, V=256, constant window W=64 bytes (bounded state; **this is a windowed
model, not a recurrent memory** — honest disclosure). Input x ∈ {0,1}^{64·256} =
one-hot of each of the 64 window positions flattened: exactly 64 nonzeros, row id
`r_p = p·256 + byte_p` (64 DISTINCT rows — positions are distinct, so the model sees
byte identity AND relative position).

| layer | sparse execution | executed MACs/token | dense equivalent |
|---|---|---|---|
| L1 | `z1 = Σ_{r∈idx_in} W1[r] + b1` (gather 64 rows of W1[16384×256]; one-hot entries are exactly 1.0, so gather+sum IS the matvec restricted to active rows) | 64×256 = 16,384 | 16384×256 = 4,194,304 |
| k-WTA1 | keep top-32 of 256 by \|z1\| | ~256 compare ops | (ReLU-equiv ~256) |
| L2 | `z2 = Σ_j h1v[j]·W2[idx1[j]] + b2` | 32×256 = 8,192 | 256×256 = 65,536 |
| k-WTA2 | keep top-32 of 256 by \|z2\| | ~256 | ~256 |
| readout | `logits = Σ_j h2v[j]·W3[idx2[j]] + b3` | 32×256 = 8,192 | 256×256 = 65,536 |
| loss | 256-way softmax CE | ~768 | ~768 |

Forward total: **32,768 MACs vs 4,325,376 → 132.0× executed-op cut** (ANALYTIC,
exact from shapes). Backward: 49,152 vs 4,456,448 MACs → 90.7×. Update: ~33k
entries touched/token × ~7 Adam ops vs 4,326,144 × 7 → ~131×.

**Straight-through top-k gradient is EXACT here, not an approximation:** the gate is
a hard multiplicative mask with the mask held constant in backward. Zeroed
coordinates multiply every downstream contribution by 0, so their gradient is
exactly 0; kept coordinates' gradient equals the gradient of the masked network
(verified by float64 finite differences of the frozen-mask loss, max rel err 2.2e-6
— see tests/test_core.py T4c). This differs from ReLU-style straight-through, where
the gate approximates a smooth nonlinearity.

## How to run

```
bash run.sh          # tests -> train -> dense control -> evaluate -> generate
# or individually:
python3 tests/test_core.py
python3 train.py                 # trains (12k steps), saves checkpoints/model_budget3000.npz (step 3000) + model_final.npz
python3 dense_control.py         # dense width-matched control (same shapes, ReLU, dense Adam)
python3 evaluate.py              # val/test/probe losses vs baselines + op table + timing
python3 generate.py              # 200 greedy bytes + gen tok/s
python3 verify_checkpoint.py     # fresh-extract verification
```

Pure Python 3.12 + NumPy 2.1.3, CPU only, offline. No retrieval, no pretrained
weights; trained from seeded random init (seed 1337, batch stream seed 1340).

## Design decisions

- **Window, not recurrence.** The 64-byte sliding window is the entire per-token
  state (64 B persistent; 1600 B constant workspace incl. transient logits/indices).
  State size is sequence-length independent (tested at 128/1024/200/2000). We do NOT
  claim recurrent memory; information beyond 64 bytes back is inaccessible by
  construction.
- **Positional one-hot input (per the assigned spec).** Encoding (position, byte)
  pairs keeps order information: the position-63 rows can implement an exact bigram
  predictor, other positions add skip-gram context. Cost: W1 is 16384×256 = 4.19M
  params — this is why total params (4.33M) exceed the brief's 1.5M guideline (see
  FAILURES_OR_LIMITS.md; accepted because the assigned minimal-viable spec fixes
  these shapes; per-token ACTIVE params are ~33.5K = 0.78%).
- **Sparse Adam at row granularity.** Adam moments updated only on rows appearing in
  the gradient; entries with never-nonzero gradient have m=v=0 → Δw=0 exactly.
  "Fraction updated" counts entries with |Δw|>0 (momentum may move a few extra
  entries inside active rows); "fraction grad-nonzero" counts gradient entries.
- **Sparse scatter-add via sort+reduceat** (`grouped_rows`), never allocating the
  full 16384×256 gradient matrix (peak RSS ~140 MB).
- Batch-stream seed fixed (seed+1) so the dense control sees IDENTICAL batches —
  the control isolates execution sparsity, not data order.
- Evaluation streams the full val/test with the same window rule as training
  (left-pad with b' ' at stream start; affects 64 of 47,338 predictions = 0.14%).

## Files

- `model.py` — k-WTA gather net, exact-ST backward, sparse Adam, state API, dense-execution twin
- `train.py` — training + logging (loss, tok/s, frac updated, RSS, periodic val)
- `evaluate.py` — val/test/probe vs baselines; sparse==dense equivalence; wall-clock; ANALYTIC op table
- `dense_control.py` — dense width-matched control (quality + wall-clock corroboration)
- `generate.py` — greedy/sampled generation, gen tok/s at batch 1
- `verify_checkpoint.py` — fresh-extract verification (load, generate 200, val loss on 2000)
- `tests/test_core.py` — determinism, bounded state, roundtrip, k-WTA exactness,
  gather==dense, finite-difference grad check, update gating, frac-updated < 20%
- `configs/config.json` — all hyperparameters
- `checkpoints/` — `model_budget3000.npz` (spec-budget step 3000), `model_final.npz` (step 12000)
- `logs/` — `train_log.csv`, `train_summary.json`, `eval_results.json`, `dense_control.json`, `gen_stats.json`, `generated.txt`
