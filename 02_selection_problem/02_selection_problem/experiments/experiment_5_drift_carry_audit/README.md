# experiment_5_drift_carry_audit — README (RECONSTRUCTED)

Round 02_selection_problem. Idea: **Drift-Certificate Carry-Forward** (P3_SYNAPSE, from ideas
P3_001/091 + P4_028/071/073). Spec source: funnel.md top-5 spec #5.

> RECONSTRUCTION NOTICE: the builder bot's narrative was lost to a context timeout; this README is
> written by the orchestrator from the experiment's results.json and run_log.txt (both verified intact).

## What it is

A sequence of T=50 selections per N where queries drift smoothly (bounded step). The current top-k
set is carried in k bounded slots. Between full audits, an exact Lipschitz drift certificate for
linear scores (|w_i·dx| <= ||w_i||·||dx||) bounds how far any unit's score can move; only the
"frontier" (blocks whose bound can reach the k-th slot score, via a provably-safe 2k-pool lower-bound
threshold) is re-scored exactly; a full exact audit every M tokens anchors the state and its cost is
amortized into the per-selection average.

## Measured result (results.json / run_log.txt)

- Ops per selection @ N=1e6: baseline dense 1,000,000 vs prototype 184,856 -> **5.41x reduction**.
- Log-log slope 1.002 (< 1.1 clause met; linear-by-design — win is constant factor via audit
  amortization N/M + block bounds N/b).
- Recall vs brute force: **1.0 at every N and every token** (certificate empirically validated at
  every audit).
- Frontier fraction: 5.87% of units re-scored per token (audit-dominated accounting).
- Acceptance: **passed=true** (slope < 1.1 AND recall >= 0.99 at every N).

## Honest limitations (from results.json)

- Smooth bounded drift is load-bearing: adversarial jumpy queries inflate certificate slack until
  every block survives (degrades to ~(1+1/b)·N ops).
- The naive k-th-slot threshold measurably collapsed under Zipf(1) (slope 1.27 before repair); the
  2k-pool lower-bound threshold is the fix and is provably safe.
- Wall-clock throughput not measured (metric counts logical ops); single seed; per-block max-norm
  bounds loose for mixed-norm blocks.
