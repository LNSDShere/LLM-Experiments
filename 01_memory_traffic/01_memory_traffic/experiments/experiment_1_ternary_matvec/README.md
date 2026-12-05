# experiment_1_ternary_matvec — round 01_memory_traffic — P4_PACKRAT

**Idea: Ternary Packed Matvec.** All weights live in `{-1, 0, +1}` and are packed at
2 bits/parameter plus one fp32 scale per output row. Per-token inference traffic is
counted by an instrumented **pure-Python** loop with explicit per-element access
counting (`bytes = accesses × itemsize` of the stream touched).

## Math spec

**Deployment format** (per output row `o`, `D = 64` inputs, `OUT = 128` rows, `P = 8192`):

- Codes `c_oi ∈ {0,1,2}` ≡ `{0, +1, −1}`, packed 4 codes/byte, 2 bits each, LSB-first:
  byte `b` of row `o` holds codes for columns `4b+j` in bits `[2j, 2j+1]`, `j = 0..3`.
  Total code stream: `OUT × D/4 = 128 × 16 = 2048 B` (= `P × 2 bit`).
- Per-row fp32 scale `s_o`: `128 × 4 = 512 B`.
- Forward: `y_o = s_o · Σ_i q_oi · x_i` where `q = decode(codes)`.

**Training (STE, seed 42).** Latent fp32 `L` (TRAINING-ONLY state, listed in
`not_measured`) + learned fp32 row scales `s`:

- Quantize in forward: `q_oi = sign(L_oi) · 1[|L_oi| > τ]`, `τ = 0.05`.
- Straight-through estimator in backward: `∂L/∂L := ∂L/∂q` (identity pass-through).
- Effective weights `M = s ⊙ q`; full-batch MSE on 256 fixed samples; Adam
  (lr 0.03, ×1/6 tail decay, 2000 steps). Scale gradient: `∂L/∂s_r = Σ_i (∂L/∂M_ri)·q_ri`.

**Task.** Fixed synthetic regression, noiseless: `y = W* x` with
`W* = diag(s*) · T*`, `T*` ternary codes (`p_0 = 0.5`), `s*_r ~ U[0.5, 1.5)`. With
`N_train = 256 > D = 64` the least-squares system is identified, so any ~zero-loss
linear map equals `W*`; the trained dense fp32 twin and the STE-trained ternary net
therefore converge to the **same function**, which lies inside the ternary class.

## Metric & measured results (from run_log.txt)

| stream | dense fp32 (baseline) | ternary packed (prototype) |
|---|---|---|
| weights / packed codes | 8192 × 4 B = 32768 B | 2048 B (2 bit/param, read per byte) |
| per-row scales | — | 512 B |
| activations `x` | (not counted in baseline def.) | 256 B, read once/token (cache-resident) |
| **bytes/token (counted)** | **32768** | **2816** |

- Reduction ratio: **32768 / 2816 = 11.64×** (≥10× ✓).
- Fidelity vs **trained dense fp32 twin** on 128 held-out tokens:
  `rel_err = ‖Y_proto − Y_dense‖_F / ‖Y_dense‖_F = 1.43e-06` (≤5% ✓; per-token max 3e-06).
- Train MSE: dense twin 2.68e-11, ternary STE 1.71e-12 — both twins recover the teacher.
- Sanity: counted pure-Python forwards match numpy forwards on 8 tokens (<1e-3).
- Runtime: full script ≈ 1.6 s.

## Rationale

Weight traffic dominates per-token memory in inference matvecs; 2-bit packing shrinks
the dominant stream ~16×, and the two small auxiliary streams (scales, activations)
leave the end-to-end ratio at 11.64×. Error control for every byte saved: STE training
aligns the ternary function to the dense twin's task, and fidelity is *measured* on
held-out data against the trained twin, not assumed.

## Honest limitations

1. The teacher is ternary-structured by construction, so this is a **mechanism test**
   (packing correctness + STE-trained ternary ≈ dense twin), **not** evidence that
   arbitrary dense nets compress to 2 bits at 5% error — generic Gaussian rows would
   show ~40% RMS function error after ternarization.
2. Metric counts the read stream per the spec's instrumented loop ("ONLY bytes actually
   read"); `y` write-back is excluded on both sides. Fully symmetric reads+writes
   accounting: dense 33536 B vs ternary 3328 B = 10.08× (still ≥10×, thinner margin).
3. fp32 latents + Adam state exist only at training time (not_measured); per-row scales
   are genuine inference reads and are counted.
4. Pure-Python counter models logical DRAM streams (activations counted once per token
   as cache-resident); no real-hardware latency/energy/cache behavior measured.
