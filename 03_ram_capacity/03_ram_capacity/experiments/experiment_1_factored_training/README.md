# experiment_1_factored_training — P2_LOWRANK — "All-Resident Factor Training"

Round `03_ram_capacity`. Train a 2000×5000 linear regressor (10M **effective** params) whose
weights, gradients and Adam moments are stored **only in factor space**; the dense matrix W is
never materialized. Measured metric: tracemalloc delta around the actual allocations of
(params + grads + moments), divided by effective param count 10M. Baseline arm: dense fp32
W+grad+m+v on the same task/seed.

## Setup
- Main task: one fixed batch of B=64 rows; targets T = (X·Us)·Vs + ε, ε ~ 0.1·N(0,1) (teacher W* = Us·Vs,
  Us:(2000,220)~N(0,1/D1), Vs:(220,5000)~N(0,1/r), rank 220; the dense W* is never formed — targets are
  computed as (X·Us)·Vs + ε). Loss = mean((Ŷ−T)²) over B·D2 elements; ε is part of the fixed targets and
  both arms can interpolate the whole batch (64 rows ≤ r), so train loss decays to the fp32 floor → early stop.
  NOTE honestly: the batch has only 64 rows, so rank ≤ 64 ≤ r=220 — BOTH arms can represent this batch;
  capacity only binds in the dedicated rank-floor probe below.
- Factor model: W = U·V, U ∈ R^{2000×220}, V ∈ R^{220×5000}, r = 220.
- Optimizer: fp32 Adam (m, v) per arm; max 200 steps, cosine lr decay (lr0 0.0025 factor / 0.0015 dense,
  floor 1% of lr0), EARLY STOP when train loss < 1e-5 (float32 resolution: below this, per-step comparisons
  are ULP jitter — both arms can interpolate the 64-row batch, so dense train loss decays into the fp32
  floor); steps_run reported per arm. Seeds fixed (SEED=3 + fixed arm offsets). Elementwise Adam runs on
  2 row-chunk threads (identical per-element math; numpy ufuncs release the GIL) — speed detail only.
- Capacity probe: ONE fixed noiseless batch of PB=256 rows (rank 256 > r), targets Tp = (Xp·Pa)·Pb with
  Pa:(2000,256), Pb:(256,5000); 120 Adam steps (lr0 0.02 factor / 0.05 dense, same cosine decay).

## Math spec (identities implemented)
Forward (dense W never exists):
  A = X·U                (B×220, batch-sized)
  Ŷ = A·V                (B×5000)

With L = (1/(B·D2))·Σ(Ŷ−T)² and E := ∂L/∂Ŷ = (Ŷ−T)/B  (B×5000, batch-sized, transient):
1. ∂L/∂V = Aᵀ·E                    → gV (220×5000) — resident factor-shaped grad
2. ∂L/∂U = Xᵀ·(E·Vᵀ)               → gU (2000×220) — resident factor-shaped grad
3. Chain-rule identity: ∂L/∂W = Xᵀ·E (2000×5000 dense) satisfies
   ∂L/∂U = (∂L/∂W)·Vᵀ and ∂L/∂V = Uᵀ·(∂L/∂W);
   the factor arm computes these WITHOUT ever forming the dense ∂L/∂W buffer — that 40 MB
   allocation (plus its Adam moments) is exactly what the factor arm never pays for.
4. Adam on (U,V) with resident moments mU,vU,mV,vV — all factor-shaped; update temporaries
   (m̂, v̂, g·g) are transient and not part of resident state (same treatment both arms).

## Memory accounting (measured, tracemalloc deltas around actual allocations)
- Factor state: 4 arrays of 2000·220 + 4 arrays of 220·5000 fp32
  = 4·1,760,000 B + 4·4,400,000 B = 24,640,000 B → **2.464 B/effective-param**
- Dense baseline: W + gW + m + v = 4·40,000,000 B = 160,000,000 B → **16.0 B/param**
- Ratio ≈ 6.49× (target ≥4×; prototype ≤2.5 B/param). Cross-check printed: Σ a.nbytes.

## Rationale
Resident slots: dense = 4·D1·D2; factor = 4·(D1+D2)·r → speedup D1·D2/((D1+D2)·r) ≈ 6.49 at r=220
(r is ~4.4% of D2 but also costs the U side). Forward/backward cost also drops ~6.5× on this task.

## Fidelity (MEASURED — see run_log.txt)
1. Factor arm: strictly decreasing at EVERY recorded step (mono_frac 1.0; steps_run 101;
   loss 1.0067 → 9e-6).
2. Dense arm: strictly decreasing at every logged checkpoint and ~5 orders overall
   (1.0159 → 0.0069 → 0.0017 → 1.0e-4 → 9e-6; steps_run 98), BUT the per-step strict check flags
   ~22 mid-descent steps as non-monotone (mono_frac 0.7835) — Adam m̂/v̂-lag oscillation on the dense
   quadratic. Per-step strict decrease is therefore measured FALSE for dense → fidelity flag honestly
   false, acceptance false. The ≥4× memory result does not depend on this clause.
3. Honest capacity probe (the EGC concern, quantified): a batch of 256 rows whose target matrix
   has measured rank 256 > r=220. Any factor prediction (X·U)·V has rank ≤ 220, so by
   Eckart–Young the best possible per-element MSE is
   floor = Σ_{k>220} σ_k(T)² / (256·5000) = 0.001860 (computed on the actual probe batch);
   measured: factor arm flattens at 0.003205 (1.72× floor, plateau_rel 0.026) while dense fits the
   batch to 5.6e-5 → 57.7× gap. flattens_above_dense = True.

## Honest limitations
- ACCEPTANCE MEASURED FAIL: dense-arm per-step strict loss decrease not achieved (Adam oscillation,
  mono_frac 0.7835) although dense loss decreases ~5 orders overall; memory clause passed (6.493×).
- Rank cap r=220 is real but binds only when the batch has > 220 rows: on batches with ≤ 220 rows the
  factor arm can interpolate anything (measured floor above uses 256 rows). Multi-row/multi-batch
  capacity behavior beyond this probe is not characterized.
- Factor optimization is nonconvex; no optimality guarantee (on the main task the batch is in-class;
  on the probe the measured plateau sits at/above the information-theoretic floor).
- Metric counts resident state only (params+grads+moments); batch activations (B×5000) and
  transient Adam update temporaries are excluded for BOTH arms.
- Toy 10M-param task, numpy/BLAS on 2 CPUs, single run, fixed seeds; 100M+ regime not run
  (no extrapolation measured). Probe plateau is measured under cosine-decayed lr.
