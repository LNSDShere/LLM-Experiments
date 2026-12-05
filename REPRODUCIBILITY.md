# REPRODUCIBILITY — LNS-1 (WU5)

## Environment

- Python 3.12, NumPy 2.1.3, 2-core x86-64 VM, 4.1 GB RAM, float32 compute.
- No GPU, no external ML frameworks. The ONLY dependency is numpy (+ urllib once, at
  first corpus build, if the corpus files are absent).
- Training and inference are fully OFFLINE: the corpus ships inside this checkpoint; with
  the corpus present, no code path touches the network (verified: generation from the
  extracted copy with sockets blocked).

## Exact reproduction commands (from the extracted root)

```bash
# 0. environment check
python3 -c "import numpy; print(numpy.__version__)"

# 1. E0 correctness gates (13/13 must PASS)
python3 tests/test_core.py

# 2. rebuild the corpus deterministically (skipped if corpus/ ships intact;
#    downloads the 4 PG texts only if raw files are missing)
python3 data_prep.py                      # writes corpus/ + baselines.json

# 3. train any arm x seed (frozen budget 2,000 steps, ~60 s on 2 cores)
python3 train.py --arm gru128  --seed 1234     # LNS-1 shipped checkpoint
python3 train.py --arm ssm_dense --seed 1234   # equal-quality SSM finalist
# full ladder: python3 run_ladder.py

# 4. evaluate (streaming val/test, state carried, reset at \n\n)
#    (train.py already writes logs/<arm>_s<seed>_result.json with val/test nats)

# 5. long-range probe: continuation-train 600 steps + carried-vs-reset RECALL NLL
python3 evaluate.py --arm gru128 --seed 1234 --probe-steps 600

# 6. clean benchmarks (run only when the machine is idle)
python3 bench.py --arms ssm_dense gru128 gru64 --seeds 1234 1234 1234

# 7. generation (seeded, temperature 0.8)
python3 evaluate.py --generate --arm gru128 --seed 1234 --prompt "Elizabeth " --n 300
```

## Random initialization provenance

- Every parameter comes from `np.random.default_rng(seed)` draws documented in
  `model.py` (`SSM.__init__` / `GRU.__init__`): embedding N(0, 0.05^2); Win/Wg
  N(0, (1/sqrt(d))^2); gamma = 1.5; C = 1.0; mixer/head Glorot-uniform; GRU matrices
  Glorot-uniform, biases 0. Seeds: model init uses the run seed; batch sampling uses
  seed+1; probe continuation uses seed+2; generation sampling seed 42 (declared).
- No pretrained weights, embeddings, teachers, or retrieval components exist anywhere in
  the code path (audited: `model.step` consumes only parameter arrays + input byte +
  fixed-size state).

## Determinism

- Same seed + same checkpoint -> bitwise-identical logits (test G2). BLAS reduction
  order is deterministic on a fixed machine/library; cross-machine bitwise equality is
  NOT claimed, cross-machine statistical (loss) reproduction is expected.

## Checkpoint contents

- `checkpoints/<arm>_s<seed>.npz` — all trained parameters (fp32 npz), 15 ladder runs +
  controls/scaling runs. LNS-1 shipped checkpoint: `gru128_s1234.npz`
  (164,864 params, 660 KB; sha256 in MANIFEST.sha256).
- `logs/<arm>_s<seed>_result.json` — per-run val/test nats, throughput, RSS, MACs.
- `logs/ladder_summary.json` — aggregated 3-seed statistics per arm.
- `logs/benchmarks.json`, `logs/probe_*.json`, `logs/sample_*.txt` — bench/probe/sample
  artifacts.
- `corpus/` — the exact corpus (train/val/test splits, probe, MANIFEST.txt with sha256
  of every file, baselines.json).

## Corpus licensing

Project Gutenberg texts #1342, #84, #1661, #11 — public domain in the United States;
redistribution permitted. Boilerplate stripped between the PG START/END markers; splits
are contiguous byte ranges (90/5/5); sha256 of every split recorded in corpus/MANIFEST.txt.

## Known cross-session caveats

- The previous session's corpus and eval_protocol module were lost in a sandbox recycle;
  this session rebuilt the data layer from scratch with full provenance. experiment_2's
  PUBLISHED numbers were produced on its own corpus and remain comparable only at the
  mechanism level (its MAC counts are reproduced exactly by this session's op-count
  formulas: 147,456 MACs/token for the identical dense-gate config).
- Target-laptop (4 GB DDR3 Pentium) validation remains NOT VERIFIED — run
  `python3 tests/test_core.py && python3 train.py --arm gru128 --seed 1234` on the
  laptop to close that gate; expected runtime ~1-3 min/step-thousand on Pentium-class
  scalar hardware (estimate, not measured).
