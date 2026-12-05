# experiment_2_blocked_streaming — P1_IRONCACHE — round 01_memory_traffic

**Idea: Blocked Token Streaming** — amortize parameter reads across a block of B tokens.
Each weight element is read from memory **ONCE per block** and used for all B tokens
(weights outer loop, tokens inner). Per-token math is the same dense matvec (same
products, same per-output accumulation order), so outputs are **bit-identical** to the
per-token baseline — the win is pure amortization of weight traffic.

## Metric (round spec)
`bytes_per_token = (n_weight_reads + n_weight_writes) * 4` (fp32), instrumented
pure-python per-element counting. P=8192 params (W: 128×64), d=64, T=64 tokens/variant.

- Dense baseline (per-token matvec): every parameter read per token → **32,768 B/token**.
- Blocked B: each parameter read once per block → **8192×4/B B/token**.

Model note (two memory tiers): parameters stream off-chip and are counted per element
once per block; activations (B×d×4 = 4 KB at B=16) are assumed on-chip for the block
duration, so only their once-per-block DRAM streaming (d reads + 128 writes = 768
B/token) is counted — identical in every variant, so the dense↔blocked delta is purely
weight amortization. Element-level activation re-reads inside the MAC loop are
register/L1 reuse, not DRAM transactions.

## Results (from run_log.txt, measured)
| variant         | blocks | param B/token | act DRAM B/token | max abs diff | bit-exact |
|-----------------|-------:|--------------:|-----------------:|-------------:|-----------|
| dense_per_token | 64     | 32,768        | 768              | — (ref)      | —         |
| blocked B=1     | 64     | 32,768        | 768              | 0.0          | yes       |
| blocked B=4     | 16     | 8,192         | 768              | 0.0          | yes       |
| blocked B=16    | 4      | **2,048**     | 768              | 0.0          | yes       |
| blocked B=64    | 1      | 512           | 768              | 0.0          | yes       |

- Reduction at B=16: **16.00×** (≥10× required); rel_err vs dense = 0.0 (≤5% threshold).
- Acceptance: **PASS** (16× byte reduction AND bit-exact).
- Even counting activation DRAM traffic, total is 33,536 → 2,816 B/token at B=16 (11.9×).

## Honest limitations
- Requires the B tokens available together (chunked/prefill-style decoding).
  Token-by-token generation (B=1) was measured and recovers **no** amortization:
  32,768 B/token, same as dense.
- Pure-python instrumented simulation of memory traffic; no hardware profiling (see
  `not_measured` in results.json).

## Run
```
cd experiment_2_blocked_streaming && python3 prototype.py > run_log.txt 2>&1
```
Writes `run_log.txt` and `results.json`; all reported numbers come only from the run.
