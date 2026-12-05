# experiment_3_coarse_fine_tiers — P1_IRONCACHE "Coarse-Fine Tiered Reads"
Round: `01_memory_traffic` (metric: weight-element bytes/token, pure-python instrumented per-element counting, `bytes = (n_reads+n_writes) * 4`, fp32). Activations are excluded on **both** sides, matching the fixed dense baseline definition: dense matvec touches all P=8192 params → **32768 B/token** (measured: 8192 weight reads × 4 B).

## Setup
- `y = W x`, `W ∈ R^{128×64}` flattened row-major (P = 8192, d = 64). Fine block `b` = 8 rows × 64 cols = 512 contiguous params; NB = 16 blocks.
- **Coarse grid**: every s-th param, always read (P/s params → `4·P/s` bytes). **Fine blocks**: read only when opened by the gate; else contribute 0.
- **Cauchy–Schwarz block bound** (O(d) per block, coarse-only data, never a scan of all N): `‖W_b x‖ ≤ ‖W_b‖_F · ‖x‖`, with `‖x‖` computed once per token.
- **Coarse-only energy estimator**: `ŝ_b² = s · Σ_{j ∈ coarse(b)} w_j²` — unbiased for `‖W_b‖_F²` under i.i.d.-within-block (sampling rate 1/s); relative std ≈ `sqrt(2s/512)` (17.7% at s=8 … 70% at s=128).
- **Gate**: open block b iff `sqrt(ŝ_b²)·‖x‖ > θ`.
- **Certified skipped-energy share**: `φ = Σ_closed ŝ_b² / Σ_all ŝ_b²` (`‖x‖²` cancels). If `φ > 5%` the token **falls back to dense** and honestly pays `4·(P/s + P)` bytes (coarse already spent + all fine re-read).
- **Bytes/token**: `4·(P/s + 512·#opened)`; all-open ≡ fallback bytes = `4·(P/s + P)`.

## Why i.i.d. weights kill this mechanism (feasibility math)
1. **Bound looseness ≈ sqrt(d)**: `E‖W_b x‖² = 8σ²‖x‖²` (8 rows) vs bound² `= 512σ²‖x‖²` → rms gap `sqrt(512/8) = sqrt(d) = 8×`, plus estimator noise up to 70%.
2. **Flat-norm data erases the win**: every block holds ≈ 1/16 ≈ 6.25% of output energy, and for incoherent (random-sign) contributions `rel_err ≈ sqrt(skipped energy share)`. Fidelity 5% ⇒ skipped share ≤ 0.25% ⇒ effectively **zero** blocks skippable; a 10× byte cut ⇒ ~14 of 16 blocks skipped ⇒ err ≈ `sqrt(14/16)` ≈ 94%.
3. The spec's 5% skipped-energy-share fallback valve implicitly assumes *linear* error accumulation; on random data error scales with `sqrt(share)`, so the valve is ~100× too loose for the 5% fidelity target.

## Calibration (measured; 200 i.i.d. tokens, θ = c·22.63, sweep s ∈ {8,16,32,64,128} × c ∈ {0.02,1,6,8})
```
s    c     bytes/tok   ratio  max_err  mean_err  fallback  open_mean
8    0.02    36864.0   0.889   0.0000    0.0000    0.000    16.00   <- open-everything floor
8    1.00    36536.3   0.897   0.3705    0.0386    0.810     7.76   <- real gating: err 37%, fb 81%
8    6.00    36864.0   0.889   0.0000    0.0000    1.000     0.00   <- all-closed -> fallback, err 0
...
128  0.02    33024.0   0.992   0.0000    0.0000    0.000    16.00
128  1.00    33024.0   0.992   0.0000    0.0000    1.000     6.53
128  6.00    33024.0   0.992   0.0000    0.0000    1.000     0.00
128  8.00    33024.0   0.992   0.0000    0.0000    1.000     0.00
```
(full table in `run_log.txt`). Three regimes, no escape: (i) θ small → open-everything, coarse grid is pure overhead; (ii) θ in the gating regime → max rel err 31–44% ≫ 5% and/or fallback fires 81–99% of tokens (which reads all fine params anyway); (iii) θ large → 100% fallback, err 0, same bytes as (i). The byte floor on i.i.d. data is `coarse + full-fine ≥ 32768` B.

**Chosen config** (min bytes among max-err ≤ 5%, 16/20 compliant): `s=128, c=0.02 (θ=0.453)`, confirmed on 200 **fresh** tokens:
- bytes/token = **33024.0** (baseline 32768) → ratio **0.9922×** (< 1: the always-read coarse grid is a net 256 B overhead)
- max rel err = **0.000000**, mean 0.000000; fallback fraction **0.000**; gate-open distribution: **16:200** (all 16 blocks on every token)

**HONEST NEGATIVE (acceptance FAIL)**: no calibration on i.i.d. weights reaches BOTH ≥10× bytes and ≤5% rel err. Best err-compliant ratio = 0.992×.

## Positive control (mechanism viability condition)
Same 20-point sweep on weights with ~**99.99%** of energy in block 0 (block 0 std 8σ, other 15 blocks 0.02σ). Best compliant config `s=128, c=1.0 (θ=22.63)`:
- bytes/token = **2304.0** → **14.222×** reduction, max rel err **0.0260** ≤ 5%, fallback **0.000**, gate opens **exactly 1 block on all 200 tokens** (distribution `1:200`).
- Sensitivity: a 99.94%-concentrated variant (weak std 0.05σ) also hit 14.2× but worst-token err 6.5% (> 5%) — the dominant 8-row block's norm fluctuates χ²₈ and dips `‖y‖`, so holding 5% at 200-token worst case needs ≳99.99% concentration. Mechanism is viable **only** for block-concentrated weights with per-regime recalibration of θ.

## Honest limitations
- Pure-python synthetic prototype; no real-model weights, no hardware timing.
- The certificate `φ` is a coarse-data surrogate (unbiased estimate, **not** a rigorous upper bound of true skipped energy); true error is always measured against the dense reference.
- Element-wise max rel err would be 100% on any skipped row; we report vector-norm rel err `‖Δy‖/‖y_dense‖` (the stricter-plausible interpretation is even harsher for this mechanism).
- Coarse elements re-read inside opened blocks are double-counted (conservative against the prototype). Gate arithmetic bytes/FLOPs not charged.
- not_measured list in `results.json`.

## Run
`cd <this dir> && python3 prototype.py > run_log.txt 2>&1` (exit 0, ~1.4 s). Outputs: `run_log.txt`, `results.json`.
