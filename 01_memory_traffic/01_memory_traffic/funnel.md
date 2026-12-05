# funnel.md — Round 01_memory_traffic (RECONSTRUCTED)

> RECONSTRUCTION NOTICE: the original funnel.md produced by funnel-master F-R1 was lost in a sandbox
> state rollback. This document is rebuilt by the orchestrator from the funnel-master's verbatim report
> (in conversation record). The full 500-idea corpus survives in ideas_raw/; the cluster-level analysis
> below reflects the funnel-master's reported statistics and final specs, not a re-run.

## Phase 2 — deduplication (mechanism level)

- Input: 500 raw ideas (5 personas x 100, all files verified 100/100 lines).
- Clustering: 500 raw -> 80 persona-level clusters -> **44 global unique mechanisms** (U01-U44).
- Hard filter rejections: **0** (R1-R7 + section-4 checked per cluster; gray areas ruled with one-line
  reasons: hash-binding = computed routing, legal; self-witness = internal, not distillation, legal).
- Honest tier arithmetic: 44 unique < 100 target, so tiers ran **44 -> 20 -> 5**
  (21 cut + 3 folded at tier 2; 15 cut at tier 3; one-line reasons were recorded per cut in the lost
  original; criteria: brief section 7, scores a-e).

## Phase 3 — TOP-5 implementable specs

Round spec: metric = bytes_read+bytes_written per token, instrumented pure-Python counting,
P=8192 params, d=64, fp32; dense baseline = 32,768 B/token. Acceptance: >=10x measured byte reduction
AND toy-task output relative error <=5% vs dense reference (EGC guard: every mechanism carries an
explicit error-control mechanism).

1. **experiment_1_ternary_matvec** — P4_PACKRAT (P4_004) — Ternary Packed Matvec: ternary {-1,0,+1}
   weights packed 2 bits/param + per-row fp32 scale, straight-through-estimator trained; bytes/token =
   codes 2048 + scales 256 + x 512 + y 256 = 3,072 B/token (~10.7x); fidelity: rel err <=5% vs trained
   dense twin.
2. **experiment_2_blocked_streaming** — P1_IRONCACHE (P1_001) — Blocked Token Streaming: B=16 tokens
   per weight pass, weights read once per block; 8192*4/16 = 2,048 B/token (16x); mathematically
   identical to per-token matvec (bit-exact); limitation: requires tokens available together (prefill).
3. **experiment_3_coarse_fine_tiers** — P1_IRONCACHE (P1_040) — Coarse-Fine Tiered Reads: always-read
   coarse grid + conditional fine blocks opened by a computed norm-bound gate (O(d), never O(N));
   calibrated so opened blocks + coarse <= 1/10 of dense reads; fallback when bound exceeded.
4. **experiment_4_lowrank_matvec** — P2_LOWRANK (P2_001) — Low-Rank Trained Factors: rank-r factors
   replace each dense matrix, forward y = B(Ax), bytes 2*d*r*4; Eckart-Young sigma-tail certificate
   controls the error; target 10.7x at r=3.
5. **experiment_5_butterfly_matvec** — P2_LOWRANK (P2_027) — Butterfly Trained Transform: L learned
   butterfly stages (512 params at L=4), forward = staged 2x2 block products; trained-in-class fidelity
   <=5% vs trained dense twin; target 16x.

Diversity: precision (E1) / amortization (E2) / hierarchy (E3) / factorization (E4) / transform (E5).
