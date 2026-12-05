# RESULTS — LNS-1 (WU5): combined best-of-best learning neural system, trained and tested

All numbers MEASURED this session unless labeled ANALYTIC. Hardware: 2-core Xeon VM,
4.1 GB RAM (owner's laptop unavailable — target-hardware validation remains NOT VERIFIED,
same standing limitation as WU4). Budget: 2,000 steps x batch 16 x T=64 = 2,048,000
tokens per run, identical for every arm; seeds {1234, 5678, 9012}; selection on VAL only.

## Headline

**LEARNING DEMONSTRATED.** Every arm, trained 100% from random initialization on the
declared corpus, beats the measured held-out bigram baseline by 19-29%:

| baseline (held-out, MEASURED) | val nats/B | test nats/B |
|---|---|---|
| uniform | 5.5452 | 5.5452 |
| unigram | 3.2451 | 3.3441 |
| bigram (order-1 Markov) | 2.4012 | 2.3746 |
| trigram (stupid backoff, not a normalized model; predictive bar only) | 0.5021 | 0.5017 |

**Frozen-rule winner (LNS-1 shipped checkpoint): gru128 seed 1234** — quality tie with the
SSM backbone, wins the pre-registered MAC tiebreak (131,072 < 147,456).

## E2 main ladder (3 seeds/arm, identical budget)

| arm | val nats/B mean±std | test nats/B mean±std | params | MACs/tok infer. | lever verdict |
|---|---|---|---|---|---|
| ssm_dense (experiment_2 replica) | 1.7304 ± 0.0137 | 1.7524 ± 0.0150 | 181,120 | 147,456 | reference |
| ssm_diag (diag gate) | 1.8627 ± 0.0069 | 1.8669 ± 0.0068 | 148,608 | 114,944 | REJECTED (+0.132 > band 0.022) |
| ssm_diag_lr (diag gate + low-rank head r32) | 1.8795 ± 0.0054 | 1.8783 ± 0.0011 | 128,128 | 94,464 | REJECTED (inherits B) |
| ssm_dense_lr16 (low-rank head r16 control) | 1.7884 ± 0.0086 | 1.7992 ± 0.0103 | 154,496 | 120,832 | REJECTED (+0.058 > band 0.022) |
| gru64 | 1.9386 ± 0.0170 | 1.9316 ± 0.0182 | 57,984 | 40,960 | capacity-limited on this corpus |
| gru128 | **1.7329 ± 0.0076** | **1.7520 ± 0.0089** | 164,864 | **131,072** | **WINNER (tie → MAC tiebreak)** |

Tie band (frozen rule): max(2 x pooled seed std, 0.02) = 0.022 nats/B. Δ(gru128, ssm_dense)
= 0.0025 on val; test means differ by 0.0004. Statistical tie.

## E5 scaling probe (single seed 1234, full budget)

| config | val nats/B | params | MACs/tok |
|---|---|---|---|
| ssm_dense d=96 | 1.8123 | 114,400 | 89,088 |
| ssm_dense d=128 | 1.7162 | 181,120 | 147,456 |
| ssm_dense d=160 | 1.6934 | 262,176 | 220,160 |
| gru d=96 | 1.8062 | 105,280 | 79,872 |
| gru d=128 | 1.7243 | 164,864 | 131,072 |

Both families improve monotonically with width; the quality tie persists at every size
(single alternation at d=128: SSM leads by 0.008 single-seed, reversed over 3-seed means).
The WU4 pattern "efficiency deficit widens with scale" does NOT replicate between these
two bounded-state families at this range.

## E3 long-range RECALL probe (rebuilt deterministically; 120 val episodes; code = 8 hex
bytes after b"RECALL ", filler gap 64-384 B; 600-step continuation on probe-train)

| model | zero-shot carried / reset (nats) | post-continuation carried / reset (nats) | carried-state gain |
|---|---|---|---|
| gru128 s1234 | 6.426 / 6.246 (−0.180) | **1.557 / 1.626** | **+0.069 nats (carried state WINS)** |
| ssm_dense s1234 | 6.696 / 6.932 (+0.236) | 1.601 / 1.614 | +0.012 nats (noise-level) |

- Chance floor for uniform 16-symbol code bytes ≈ ln(16) = 2.77 nats/byte. Both models'
  post-continuation carried NLL (1.56-1.60) is well below chance → PARTIAL state-mediated
  code information is demonstrated; full recall is NOT demonstrated (would require ~0).
- This is a strictly stronger result than experiment_2's own probe (its carried-vs-reset
  delta was noise: 0.5557 vs 0.5544); the GRU's +0.069 nats gain is the first positive
  bounded-state recall evidence in this program. Still micro-scale and probe-specific.
- Catastrophic forgetting of the main corpus after continuation (honest cost):
  gru128 val 1.716 → 2.958; ssm_dense val 1.716 → 3.304.

## Generation samples (temperature 0.8, seed 42, prompt "Elizabeth ")

gru128 (LNS-1):
```
Elizabeth the but and still the would be when I contoing in daye the constorre. He had
some than peremement atcompremed of shise of a and an when no misporsionse of his breased
hope wardy. The some hopes being wheal the passid, but who lighters.
```
ssm_dense:
```
Elizabeth the criseffulned at this come to her man timent than spiried of the and that
sone than man place absting the when but more man a persions the windere to man one we
may frienf alvousion
```
Word-shaped output with plausible punctuation and capitalization; word-form errors
abound — honest micro-scale (165k params, 2M training tokens) quality.

## Clean single-process benchmarks (machine idle)

| metric | ssm_dense | gru128 (LNS-1) | gru64 |
|---|---|---|---|
| training tokens/sec | 38,492 | 30,744 | 44,637 |
| generation tokens/sec (batch-1, NumPy) | 24,468 | 9,781 | 34,240 |
| MACs/token inference (ANALYTIC) | 147,456 | 131,072 | 40,960 |
| weight bytes read/token (ANALYTIC, fp32) | 595,968 | 529,920 | 167,168 |
| recurrent state bytes (FIXED, any T) | 1,024 | 512 | 256 |
| weight bytes fp32 | 724,480 | 659,456 | 231,936 |
| peak training RSS (whole process) | 85 MB | 80 MB | 72 MB |

Note: batch-1 NumPy wall-clock is call-overhead-dominated (experiment_2 documented the
same); the transferable currency is the ANALYTIC op/byte accounting.

## Measured input-dependent decay (ssm_dense, 16,384 bytes of val text)

a_mean = 0.391, a_max = 0.9999994, fraction of (channel,step) with a > 0.99 = 1.98%,
a > 0.999 = 0.51%. Implied per-channel half-lives range from ~1 token to >=693 tokens
(a=0.999) / ~1.1M tokens at the extreme max. The learned-timescale lever EXISTS and is
used, matching experiment_2's independent measurements (a_mean 0.400, 1.8%, 0.5%).

## Acceptance criteria (master directive gates)

| gate | status |
|---|---|
| E0 correctness (FD gradients, causality, bounded state, determinism, roundtrip, hand-check, op-count sanity) | **PASS 13/13** |
| Basic next-token learning from random init, beats analytic trivial baselines | **PASS** (all arms < bigram −19% or better) |
| Generalization (held-out contiguous split, never-seen text) | **PASS** (test split measured, no train contamination; counts for n-gram baselines from train only) |
| Bounded context state, no retrieval, parametric knowledge only, offline | **PASS** (tested exactly; offline generation verified with sockets blocked from fresh extraction) |
| Long-range memory | **PARTIAL** (probe carried-state gain +0.069 nats gru128; full recall NOT demonstrated) |
| Computational advantage vs conventional baseline | **NOT DEMONSTRATED at parity** — the honest outcome: the conventional GRU ties/wins quality per MAC at this scale; the adopted efficiency wins are the byte-vocab head regime, the fixed-state-vs-KV-cache regime, and blocked-training amortization (see ACCOUNTING.md) |
| 99.99% total-computation reduction | **NOT REACHED** (strongest verified composed accounting in ACCOUNTING.md §composed) |
| Target laptop (4 GB DDR3 Pentium) validation | **NOT VERIFIED** (machine unavailable; sandbox used) |
