# LNS Rust Engine (WU7)

Complete Rust rewrite of the Level-1 learning-neural-system foundation
(byte-level Cho GRU, d=128) and the WU6 param-matched ordinary transformer
baseline, plus a numpy-compatible RNG (bit-exact PCG64) and npz checkpoint
I/O. Zero Python in the engine; checkpoints are numpy-compatible both ways.

## Build

```
cargo build --release     # uses .cargo/config.toml: -C target-cpu=native
```

Toolchain lives in `/home/z/my-project/.toolchain/` (persistent across
sandbox recycles). Prepend `~/.toolchain/cargo/bin` (project-relative:
`.toolchain/cargo/bin`) to PATH.

## Correctness gates (run these FIRST)

```
./target/release/parity   # 19/19 bit-exact vs numpy RNG vectors (testdata/)
./target/release/gate     # G1 FD-grad check, G2 KV consistency,
                          # G3 python-checkpoint eval parity (1e-5),
                          # G4 npz roundtrip
```

## Benchmarks (machine idle, sequential)

```
./target/release/race --arm gru --seed 1234
./target/release/race --arm transformer --seed 1234
./target/release/race_long --config L1|L2|L2F|L3|L4 --arm gru|transformer
./target/release/decode
./target/release/profile
```

Logs land in `logs/`, checkpoints (numpy-readable npz) in
`/home/z/my-project/wu6_stress/checkpoints/E1R_*` and `E2R_*`.

## Layout

- `src/rng.rs` — SeedSequence + PCG64 (XSL-RR) + Lemire bounded ints
- `src/npz.rs` — stored-zip npz reader/writer (CRC32, .npy v1.0)
- `src/mat.rs` — GEMM wrappers (matrixmultiply 0.3.11, pure Rust)
- `src/gru.rs` — the foundation model + streaming eval
- `src/transformer.rs` — ordinary baseline + KV-cache decode
- `src/adam.rs`, `src/util.rs` — optimizer, data/window/JSON helpers
- `src/bin/*` — parity, gate, race, race_long, decode, profile
- `examples/*` — activation-level cross-check tools used during debugging
- `testdata/` — numpy parity vectors + Python activation references

See RESULTS.md for the full measured story (E1-E4 + scorecard).
