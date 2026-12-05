# experiment_4_stateless_rule — round 03_ram_capacity (PR3-4c, persona P5_AXIOM)

**Verdict: ACCEPTANCE FAILED — honestly, on both criteria.** Bytes/param ratio 2.44x (< 4x required),
and the prototype arm's loss *increases* from the standard zero init (structural flaw in the spec's rule).

## Math spec

Task (seed 7): `X ∈ R^{2000×5000}` iid N(0,1); `w_gen ~ N(0,1)`; `y = standardize(X w_gen)` (noiseless);
`L(w) = ½·mean((Xw−y)²)`; P = 5000 params; 200 full-batch steps; both arms share X, y, w0.

**Baseline arm** — dense fp32 Adam: lr 0.05, β1 0.9, β2 0.999, ε 1e-8; buffers w, g, m, v all fp32.

**Prototype arm** — stateless signMAX, NO m/v arrays:
- weights stored fp16, every write stochastic-rounded: `W ← sr(w32 − Δw)`, `sr(x)=⌊x⌋+Bernoulli(frac x)` (unbiased);
- gradient path: one fp32 error-feedback buffer (4 B/param) doubles as gradient accumulator. Per 256-coord chunk:
  `g32[c] += (Xᵀr)[c]`; per-chunk scale `s = max|g32[c]|/127`; `q = stoch-round-int8(g32[c]/s)`; `g32[c] −= q·s`
  (quantization residual persists in fp32 → error feedback). No persistent int8 array (chunked transport), no separate fp32 grad copy.
- update: `Δw = η·sign(q)·max(|W|, ε_sf)`, η=0.1, ε_sf=1e-3 (sign is scale-invariant; int8 quantization only risks
  sign flips / zero-outs on sub-quantum coords — exactly what the EF buffer repairs);
- momentum replacement: every 4 steps push `W[probe]` (256 seeded coords) into a 3-deep fp16 snapshot ring;
  drift `u = (snap_newest − snap_oldest)/8`; probe coords get extra `Δw += κ·u`, κ=0.5. `u≈±η·max(|w|,ε)` when the
  iterate travels consistently (boost), ≈0 under oscillation.

**Metric** — bytes/param = tracemalloc delta around allocation of ALL persistent training buffers
(weights + grad/optimizer state), identical protocol both arms; dataset arrays (X, XT, y, w0, probe tables)
allocated before tracing. Canonical dense Adam = w+g+m+v = 16 B/param (measured 16.0832 incl. 4×104 B ndarray headers).

## Measured (run_log.txt, single run, seed 7, 2.6 s wall)

| arm | persistent | peak | B/param | loss first → last |
|---|---|---|---|---|
| Adam fp32 | 80,416 B | 155,676 B | **16.0832** | 0.500 → 6.81e-08 ✓ decreases |
| signMAX | 32,944 B | 79,926 B | **6.5888** | 0.500 → **4.332** ✗ INCREASES |

- reduction_ratio = 16.0832 / 6.5888 = **2.441x** (< 4x) — prototype footprint: W fp16 10,000 B (2.0 B/p)
  + fp32 EF 20,000 B (4.0) + snapshot ring 1,536 B (0.31) + drift cache 1,024 B (0.20) + 4 ndarray headers.
- final_loss_gap (signMAX − adam) = **+4.3321** (signMAX catastrophically worse).

## Why it failed — two independent root causes

**1. Bytes (arithmetic, unfixable within spec).** fp16 weights (2 B/param) + the spec-mandated fp32 EF buffer
(4 B/param) already exceed the 3–4 B/param target before the int8 transport or probe storage. Measured spec-faithful
floor 6.59 B/param → 2.44x. Even an fp16-EF variant (~4.3 B/param) gives only 3.7x; only dropping EF entirely
(~2.3 B/param, 6.9x) reaches 4x. The EF buffer is the blocking component.

**2. Fidelity (structural, the important finding).** `step = η·sign(g)·max(|w|,ε)` is **anti-convergent** on this
d=5000 ≫ n=2000 task. H = XᵀX/n has rank 2000 → 3000 exact null-space directions where the gradient is pure
cross-talk noise. With sign-only directions, the max(|w|,ε) magnitude weighting makes each coordinate's step a
**geometric random walk**: noise-dominated coordinates inflate |w| multiplicatively with no restoring force, and their
ever-larger noise steps poison the row space. Evidence: from w0~N(0,1) the loss decreases 2348 → 4.332082; from
0.05·N(0,1) it stalls 6.43 → 5.35 (η=0.03); from **zero init it increases 0.500 → 4.332082** — the same
w0-independent attractor to 7 significant digits. Convergence would require a magnitude-aware or η-decayed step
(spec deviation). The zero-init run is shipped as the honest default (standard unbiased init).

## Honest limitations
- Single seed (7), single config after two debug iterations (η kept 0.1; w0: N(0,1) → 0.05·N(0,1) → 0), 200 steps, no sweeps.
- sign(g) comes from stochastic int8 grads; per-chunk scale means sub-quantum coords move stochastically (EF repairs bias, adds variance).
- Momentum is NOT reproduced: the probe covers 5.1% of coords (full-vector fp16 snapshots would cost 6 B/param and make the ratio ~1.3x), refresh every 4 steps, κ=0.5 — a mild drift booster, not momentum.
- Metric counts persistent buffers (tracemalloc init-delta); per-step temporaries appear only in the logged peak; BLAS-internal buffers not fully visible to tracemalloc.
- Not measured: multi-seed variance, peak RSS/allocator overhead, wall-clock throughput, downstream task accuracy.

## Files
`prototype.py` (129 lines) — run: `python3 prototype.py > run_log.txt 2>&1` (exit 0, ~2.5 s).
Outputs: `run_log.txt`, `results.json` (all numbers from run_log.txt).
