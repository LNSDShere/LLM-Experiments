# experiment_5_layer_stream — P1_IRONCACHE "Layer-Phase Disk-Streamed Residency"
Round: 03_ram_capacity · Task ID PR3-5b · metric: **resident bytes/param** (tracemalloc peak of in-RAM buffers ÷ 2M params)

## Idea
The training state (weights + Adam moments) never lives in RAM. Masters live in an on-disk binary file as
**int8 weights + int8 first moments + int8 second moments + per-block fp32 scales**; training sweeps blocks:
`load block → dequant fp32 → grad + Adam moments fp32 (that block only) → update → quantize back int8
(stochastic rounding) → write`. Exactly **one 250k-param block** is resident during an update.

## Toy setup (seed 7)
Linear regression, 2,000,000 params: `W ∈ R^{2000×1000}`, 8 row-blocks of 250×1000. Train N=512 (16 minibatches
of 32), fixed eval set 128 samples. Schedule: 25 sweeps × 8 block-updates = **200 block-updates**; minibatch
`r % 16` → ~1.5 epochs. Baseline arm: same task/seed/schedule, dense fp32 Adam fully resident.

## Math spec
- Master record (block b): `qw, qm : int8[250000]`, `qv : uint8[250000]`, `(sw, sm, sv) : fp32` = 750,012 B.
  Whole master = 6.0 MB on disk vs 24 MB dense fp32 (W+m+v); 3.000006 B/param vs 16 B/param RAM floor.
- Per-block symmetric quantization, scale `s = max|x| / 127`; **stochastic rounding** `q = floor(x/s + u)`,
  `u ~ U(0,1)` → unbiased, so sub-quantum Adam steps accumulate instead of vanishing.
- Adam per block: `m_t = β1 m + (1-β1) g`, `v_t = β2 v + (1-β2) g²` (fp32 in RAM), update
  `Δw = lr · (m_t/(1-β1^t)) / (√(v_t/(1-β2^t)) + ε)`, β1=0.9, β2=0.999, ε=1e-8, lr=5e-3; then m, v, w are
  SR-quantized back and written. Residual `e = (X·W − y)/32` is recomputed once per sweep by streaming all 8
  blocks (stale within the sweep — disclosed).
- **Numerical safeguard (required)**: per-block max-scaled int8 can round a small entry's `v` to exactly 0 while
  its `m` ≠ 0, making `m̂/√v̂ = m̂/ε ≈ 10⁸` — training diverges (observed ratio up to 7×10⁵, loss → 4×10¹⁰).
  Fix: floor dequantized `v` at one quantum (`v ← max(v, s_v)`) before the update. Bound:
  `|m̂| ≤ max|g|·(1-β1^t)^-1` and `√v̂ ≥ √(s_v·(1-β2^t)^-1) ≈ max|g|·√((1-β2^t)/127)` → ratio ≤ ~3.6 for all t.
  Only sub-quantum entries are touched; healthy entries get exact Adam.
- Residency math (prototype): peak = one block fp32 (w,m,v,g = 4 MB) + int8 staging (0.75 MB) + SR/Adam temps
  (~2 MB) + fp16 data staging + residual (~0.6 MB) + eval buffers (~2.5 MB) ≈ **7.78 MB → 3.889 B/param**.
  Baseline peak = W+m+v+grad+Adam-scratch (40 MB) + data/eval buffers ≈ **48.5 MB → 24.259 B/param**.

## Measured results (from run_log.txt, single run, wall 2.5 s)
| arm | resident B/param | eval loss first → last |
|---|---|---|
| baseline (dense fp32 Adam) | 24.259 | 9.9632 → 8.1004 (monotone ↓) |
| prototype (disk-streamed int8) | 3.889 | 9.9646 → 8.1277 (monotone ↓) |

Reduction ratio **6.238×** (vs the 16 B/param theoretical anchor still 4.11×) · disk bytes touched **473,846,496**
(~474 MB) · final-loss gap (proto − base) **+0.0273** (quantize-back + staleness drift) · acceptance **passed**.

## Rationale
Residency is the bottleneck; int8 SR masters shrink the *persisted* state 3 B/param and block-streaming caps
*resident* state at one block, so RAM cost is O(block) not O(model). Disk I/O is the mechanism and is reported
separately, not charged to RAM.

## Honest limitations
- Disk I/O time: 200 block-visits × 750 KB read+write plus streamed forwards/evals/fp16 data = 474 MB traffic;
  a DDR3-era 7200 rpm HDD (~100 MB/s) adds ~5 s wall here — the trade is RAM for I/O time and it scales with
  model size and visit count.
- Quantize-back drift is real: final gap +0.0273 vs dense fp32 (also includes initial int8 quantization of W0
  and the within-sweep stale residual).
- Spec listed only int8 weights + first moments as masters; **v (second moment) is also persisted int8**
  (+1 B/param on disk, RAM peak unchanged) because vanilla Adam needs v across visits.
- The v-floor safeguard above modifies the update for sub-quantum entries (conservative direction).
- Dataset/W0 generation is untraced setup; both arms load identical disk state inside their traced regions.
- Measured baseline peak (24.26 B/param) exceeds the 16 B/param theoretical floor (grad buffer + Adam scratch).
- Not measured: 10M-param extrapolation.

## Run
`cd <dir> && python3 prototype.py > run_log.txt 2>&1` (exit 0, ~2.5 s). Writes `results.json`, cleans up binaries.
