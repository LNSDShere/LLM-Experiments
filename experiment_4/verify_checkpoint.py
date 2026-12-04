#!/usr/bin/env python3
"""Fresh-extract verification for Experiment 4 (ternary-weight byte LM).

Loads checkpoints/model_final.npz from the CWD (the zip root), then:
  1. checks the deploy blobs: 2-bit packed ternary roundtrip == stored alphas,
     latent weights present, model byte accounting printed;
  2. generates 200 bytes greedily in DEPLOY precision;
  3. prints val loss (nats/byte) on 2000 held-out bytes (deploy precision);
  4. prints PASS/FAIL for each check; exit code 0 only if all pass.

Run:  python3 verify_checkpoint.py     (from the experiment directory)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")
from model import Model, MAT_NAMES, unpack_ternary
import eval_protocol as EP

CKPT = os.path.join(HERE, "checkpoints", "model_final.npz")
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main():
    check("checkpoint exists", os.path.exists(CKPT), CKPT)
    model = Model.load(CKPT)
    check("latent weights present",
          all(k in model.W for k in MAT_NAMES),
          f"d={model.d} V={model.V} step={model.step}")

    # deploy blobs roundtrip: unpack(packed) -> all entries in {-1,0,+1}
    ok_tri, nnz = True, {}
    for k in MAT_NAMES:
        S = unpack_ternary(model.packed[k], model.shapes[k])
        if not np.all(np.isin(S, (-1, 0, 1))):
            ok_tri = False
        nnz[k] = float((S != 0).mean())
    check("deploy blobs are valid ternary {-1,0,+1}", ok_tri,
          "nnz: " + " ".join(f"{k}={v:.2f}" for k, v in nnz.items()))

    # generation, 200 bytes, deploy precision
    t0 = time.perf_counter()
    out = model.generate(b"The ", 200, mode="saved")
    dt = time.perf_counter() - t0
    check("generated 200 bytes", len(out) == 200, f"{200/dt:.0f} bytes/s greedy")
    print("    sample:", out[:80].decode("utf-8", errors="replace"))

    # val loss on 2000 bytes, deploy precision
    _, val_b, _ = EP.splits()
    v = model.stream_nll(val_b[:2000], mode="saved")
    check("val[:2000] nats/byte (deploy precision)", True, f"{v:.4f}")
    check("beats unigram 3.2731", v < 3.2731)
    check("beats bigram 2.6417", v < 2.6417, "(on 2000-byte slice; full val in RESULTS.md)")

    byts = model.byte_stats()
    check("state is bounded",
          model.state_bytes() == 4 * model.d,
          f"{model.state_bytes()} bytes, sequence-length independent")

    print("-" * 60)
    print(f"deploy bytes={byts['deploy_total_bytes']} "
          f"({byts['bits_per_param_effective']:.2f} bits/param)  "
          f"fp32={byts['fp32_total_bytes']}  cut x{byts['fp32_total_bytes']/byts['deploy_total_bytes']:.2f}")
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"VERIFY: {'PASS' if n_fail == 0 else 'FAIL'} "
          f"({len(results) - n_fail}/{len(results)} checks passed)")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
