#!/usr/bin/env python3
"""Greedy generation from the trained ternary-weight checkpoint (Experiment 4).
Batch 1, deploy precision (2-bit packed ternary blobs from the checkpoint).
Reports MEASURED generation tokens/sec and peak RSS."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import json
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Model

CKPT = os.path.join(HERE, "checkpoints", "model_final.npz")


def main():
    n_bytes = 200
    prompt = b"The "
    try:
        with open(os.path.join(HERE, "configs", "config.json")) as f:
            cfg = json.load(f)
        n_bytes = int(cfg.get("gen_bytes", 200))
        prompt = str(cfg.get("gen_prompt", "The ")).encode("utf-8")[:64]
    except Exception:
        pass

    model = Model.load(CKPT)
    t0 = time.perf_counter()
    out = model.generate(prompt, n_bytes, mode="saved")
    dt = time.perf_counter() - t0
    tps = n_bytes / dt
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    print(f"[generate] prompt={prompt!r} n={n_bytes} greedy batch=1 mode=saved(2-bit ternary)")
    print(f"[generate] tokens/sec: {tps:.0f}  wall {dt*1000:.1f} ms  peak RSS {rss/1024:.1f} MiB")
    print(f"[generate] state bytes: {model.state_bytes()}")
    txt = out.decode("utf-8", errors="replace")
    print("---- generated ----")
    print(txt)


if __name__ == "__main__":
    main()
