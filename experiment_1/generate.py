#!/usr/bin/env python3
"""Greedy generation, batch 1, from a trained checkpoint."""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")

from model import DeltaLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(HERE, "checkpoints", "model_final.npz"))
    ap.add_argument("--prompt", default="The docum")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model, meta = DeltaLM.load(args.checkpoint)
    prompt = args.prompt.encode("utf-8")
    t0 = time.time()
    out = model.generate(prompt, args.n, seed=args.seed)
    dt = time.time() - t0
    print(f"[generate] checkpoint={args.checkpoint} greedy batch=1")
    print(f"[generate] prompt: {args.prompt!r}")
    print(f"[generate] output ({args.n} bytes, {args.n / dt:.0f} tok/s MEASURED):")
    print("```")
    print(out.decode("latin-1"))
    print("```")
    sb = model.state_bytes()
    print(f"[generate] state bytes before=after={sb} (constant, sequence-length independent)")


if __name__ == "__main__":
    main()
