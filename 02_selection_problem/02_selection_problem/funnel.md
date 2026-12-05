# funnel.md — Round 02_selection_problem (RECONSTRUCTED)

> RECONSTRUCTION NOTICE: the original funnel.md produced by funnel-master F-R2 was lost in a sandbox
> state rollback. Rebuilt by the orchestrator from the funnel-master's verbatim report. The full
> 500-idea corpus survives in ideas_raw/.

## Phase 2 — deduplication (mechanism level)

- Input: 500 raw ideas (verified 100/100 per persona).
- Hard filter rejections: **64** (19 section-4 all-N packed scans; 25 bytes/latency-only without
  selection semantics; 14 update-side ideas belonging to round 06; 4 content-free addressing = R1;
  3 plumbing; 1 wrong fidelity target).
- 436 surviving instances -> **32 unique mechanism clusters** (honest, no padding; cross-persona
  merges documented in the lost original).
- Tier arithmetic: 32 -> 20 -> 8 -> 5 (stated honestly; criteria per brief section 7).

## Phase 3 — TOP-5 implementable specs

Round spec: metric = executed ops to produce the active set (k = 1% of N), N swept 1e3..1e6, log-log
slope fitted; dense baseline = score all N units. Fidelity = recall of exact top-k >= 0.99 at every N.
Acceptance: slope < 1.1 AND recall >= 0.99.

1. **experiment_1_boundtree_verify** — P2_LOWRANK (P2_002; P1/P3/P5 members) — Certified block-bound
   prune & exact verify: sound per-block Cauchy-Schwarz norm bounds prune blocks; exact scoring only on
   survivors; recall 1.0 by construction. Target: slope ~1.0 (<1.1), >=30x ops at N=1e6.
2. **experiment_2_productkey_merge** — P5_AXIOM (P5_006/007) — Product-key factorized exact top-k:
   score 2*sqrt(N) subkeys; exact top-k pairs via monotone-matrix frontier pops + lazy heap merge;
   target slope ~0.64, recall 1.0, >=100x ops at N=1e6.
3. **experiment_3_rank1_order_slice** — P1_IRONCACHE (P1_054/055; P5_008/099) — Rank-1 monotone order
   slice: trained rank-1 score structure makes top-k a binary-searched contiguous slice; O(d + log N);
   target slope <0.5; recall >=0.99 ON THE ASSUMED STRUCTURE (labeled; degrades under violation).
4. **experiment_4_mass_threshold** — P2_LOWRANK (P2_003; P4/P3/P5 members) — Global-mass threshold
   descent: one O(d) global mass dot drives certified Markov-count bisection + block norm bounds;
   enumerate above-threshold only; target slope ~1.0, recall 1.0, >=20x ops at N=1e6.
5. **experiment_5_drift_carry_audit** — P3_SYNAPSE (P3_001/091; P4_028/071/073) — Drift-certificate
   carry-forward: top-k kept in bounded slots, exact Lipschitz drift certificates (linear scores) bound
   between-token changes, frontier-only rescoring, periodic exact audit every M tokens; target recall
   >=0.99 every N, slope <1.1 honestly reported.
