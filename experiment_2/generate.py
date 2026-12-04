#!/usr/bin/env python3
"""Greedy generation from the trained checkpoint. Deterministic given seed + prompt."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from model import Model


def generate(model, prompt_bytes, n, greedy=True, temperature=1.0, rng=None):
    s = model.init_state(1)
    out = bytearray()
    logits = None
    for j, b in enumerate(prompt_bytes):
        logits, s = model.step(int(b), s)
    out += prompt_bytes
    t0 = time.time()
    for i in range(n):
        if greedy:
            nxt = int(np.argmax(logits))
        else:
            p = np.exp(logits - logits.max())
            p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
        out.append(nxt)
        logits, s = model.step(nxt, s)
    dt = time.time() - t0
    return bytes(out), n / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="the ")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(os.path.join(HERE, "configs", "config.json")) as f:
        cfg = json.load(f)
    ckpt = args.ckpt or os.path.join(HERE, "checkpoints", "model_final.npz")
    model = Model.load(ckpt, d=cfg["d"], d_mix=cfg["d_mix"], n_layers=cfg["n_layers"],
                       seed=cfg["seed"], gamma_init=cfg["gamma_init"])
    prompt = args.prompt.encode("latin-1", "replace")
    text, tps = generate(model, prompt, args.n)
    print("--- generated (greedy) ---")
    print(text.decode("latin-1"))
    print("---")
    print(f"generation: {args.n} bytes in batch-1 greedy at {tps:.0f} tokens/sec")
    if args.out:
        with open(args.out, "wb") as f:
            f.write(text)


if __name__ == "__main__":
    main()
