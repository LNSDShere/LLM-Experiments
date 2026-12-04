#!/usr/bin/env python3
"""Greedy generation from a trained checkpoint. Deterministic (argmax, fixed
prompt, fixed seed-init state). Measures generation tokens/sec (batch 1).
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")

from model import load_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(HERE, "checkpoints", "model_final.npz"))
    ap.add_argument("--bytes", type=int, default=200)
    ap.add_argument("--prompt", default="The ")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, meta = load_checkpoint(args.checkpoint)
    prompt = args.prompt.encode("latin-1", errors="replace")
    model.reset_state()
    h = model.h
    for b in prompt:
        h, _, _ = model.step(np.array([b], dtype=np.int64), h)

    t0 = time.perf_counter()
    out = bytearray()
    for _ in range(args.bytes):
        h, logits, _ = model.step(np.array([int(out[-1]) if out else prompt[-1]],
                                           dtype=np.int64), h)
        out.append(int(np.argmax(logits[0])))
    dt = time.perf_counter() - t0

    text = (args.prompt.encode("latin-1", errors="replace") + bytes(out)).decode("latin-1")
    print(text)
    print(f"\n--- generated {args.bytes} bytes greedy in {dt:.3f}s "
          f"({args.bytes/dt:.0f} bytes/sec, batch 1) ---")
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
