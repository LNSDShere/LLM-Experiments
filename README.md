# LNS-1 — Learning Neural System, Level 1 (WU5)

**The foundation is located, trained from random initialization, tested, and packaged.**

This checkpoint answers the Level-1 goal: combine the measured best-of-best results from
the prototype fleet (30 prototypes in 6 bottleneck rounds + the trained experiment_2
model from the last session) into ONE learning neural system, train it, and test it —
fully offline, from random initialization, parametric knowledge only, bounded fixed
state, on ~80 MB of RAM.

## What was combined (all MEASURED in the fleet, see ARCHITECTURE_AND_SELECTION.md)

1. **Byte-level vocabulary V=256** — kills the giant output head and tokenizer (64x head
   arithmetic cut vs a 16k-BPE conventional stack, ANALYTIC).
2. **Bounded fixed-size recurrent state** — 512 B (GRU) / 1 KB (SSM) regardless of
   context length, vs a KV cache that grows linearly and must be truncated.
3. **Diagonal-SSM backbone with input-dependent learned decay timescales**
   (experiment_2) — kept as the equal-quality alternative family; its convex-combination
   state bound |s_t| <= max|u| is proven and test-enforced.
4. **Blocked/batched exact training** (R01-E2 bit-exact 16x traffic amortization) +
   fused minimal-call implementation style (R04-E1/E2).
5. **Plain Adam + grad clip** — every fancy training accelerator in the fleet failed its
   own acceptance bar (R06), so none was adopted.
6. **Exact O(d)-adjoint BPTT**, re-verified this session by float64 finite differences
   (worst_abs ~1e-10, 13/13 E0 gates).

## What the combination MEASURED (the honest headline)

- **Learning demonstrated on all arms**: held-out test 1.75 nats/B vs measured bigram
  baseline 2.37 (26% below) — from pure random init, 2M training tokens, 2 CPU cores.
- **Frozen-rule winner**: `gru128_s1234` — the conventional GRU at param-matched size
  TIES the SSM on quality (Δval 0.0025 << band 0.022) and wins the pre-registered MAC
  tiebreak (131,072 vs 147,456 MACs/token).
- **The fleet's new levers FAILED parity and were rejected with data**: diagonal gate
  +0.132 nats/B; low-rank head +0.058 (r=16 control). This is a first-class negative
  result: at this scale, quality-parity efficiency lives in the vocab/state/training
  regimes, not in shrinking a working backbone's parameterization.
- **First positive bounded-state recall evidence in the program**: after 600 probe
  continuation steps, the GRU predicts hidden 8-hex codes at carried-state NLL 1.557 vs
  1.626 reset (+0.069 nats from state transport across a 64-384 B filler) — partial
  recall, not solved, honest.
- **Scaling tie**: both families improve monotonically d=96 -> 160; tie persists.

## Read next

- `RESULTS.md` — every measured number.
- `ARCHITECTURE_AND_SELECTION.md` — the combination scorecard and frozen rules.
- `ACCOUNTING.md` — op/traffic/RSS accounting and the composed efficiency factors.
- `FAILURES_OR_LIMITS.md` — everything that failed, preserved.
- `REPRODUCIBILITY.md` — exact commands, seeds, provenance.

## Quick start (from this directory)

```bash
python3 tests/test_core.py                    # 13/13 gates
python3 evaluate.py --generate --arm gru128 --seed 1234 --prompt "Elizabeth " --n 300
```
