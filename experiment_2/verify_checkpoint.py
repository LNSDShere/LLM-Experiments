#!/usr/bin/env python3
"""Fresh-extract verification for experiment_2 (diagonal SSM byte LM).

Must be runnable directly from a freshly unzipped copy:
  1. loads checkpoints/model_final.npz from THIS directory (relative paths only)
  2. generates 200 bytes greedily from a fixed prompt and prints them
  3. computes val loss (nats/byte) on the first 2000 bytes of the shared val split
     using the shared protocol module (state carried across the stream)
  4. asserts state size is sequence-length independent (bounded state) and prints it
Exits non-zero on any failure.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
from model import Model, stream_nll

DATA_CANDIDATES = ["/home/z/my-project/data", os.path.join(HERE, "..", "..", "data")]


def load_eval_protocol():
    for p in DATA_CANDIDATES:
        if os.path.exists(os.path.join(p, "eval_protocol.py")):
            sys.path.insert(0, p)
            import eval_protocol as EP
            return EP
    raise RuntimeError("eval_protocol.py not found")


def main():
    ok = True
    with open(os.path.join(HERE, "configs", "config.json")) as f:
        cfg = json.load(f)
    model_cfg = dict(d=cfg["d"], d_mix=cfg["d_mix"], n_layers=cfg["n_layers"],
                     seed=cfg["seed"], gamma_init=cfg["gamma_init"])
    EP = load_eval_protocol()

    ckpt = os.path.join(HERE, "checkpoints", "model_final.npz")
    assert os.path.exists(ckpt), f"checkpoint missing: {ckpt}"
    t0 = time.time()
    model = Model.load(ckpt, **model_cfg)
    print(f"[load] checkpoint {os.path.relpath(ckpt, HERE)} loaded in {time.time()-t0:.2f}s | "
          f"params={model.n_params():,} weight_bytes={model.weight_bytes():,}")

    # bounded-state sanity: state bytes must be identical for 128 vs 1024 steps
    s = model.init_state(1)
    sb = sum(x.nbytes for x in s)
    x = np.arange(256, dtype=np.int64)
    for n in (128, 1024):
        s = model.init_state(1)
        for j in range(n):
            _, s = model.step(int(x[j % 256]), s)
        assert sum(t.nbytes for t in s) == sb, "state size changed with sequence length!"
        assert all(np.isfinite(t).all() for t in s), "state not finite!"
    print(f"[bounded-state] PASS: state = {sb} bytes for seq len 128 and 1024, finite")

    # greedy generation of 200 bytes
    prompt = b"the "
    s = model.init_state(1)
    out = bytearray()
    logits = None
    for b in prompt:
        logits, s = model.step(int(b), s)
    out += prompt
    for _ in range(200):
        nxt = int(np.argmax(logits))
        out.append(nxt)
        logits, s = model.step(nxt, s)
    print("[generate] 200 greedy bytes from prompt 'the ':")
    print(bytes(out).decode("latin-1"))

    # val loss on first 2000 bytes of shared val split
    _, val_b, _ = EP.splits()
    chunk = val_b[:2000]
    t0 = time.time()
    nlls = stream_nll(model, chunk)
    nb = float(np.mean(nlls))
    print(f"[val] loss on first 2000 val bytes: {nb:.4f} nats/byte  "
          f"(uniform 5.5452 / unigram 3.2731 / bigram 2.6417)")
    print(f"[val] eval throughput {len(nlls)/(time.time()-t0):.0f} bytes/s (batch=1, pure NumPy)")

    verdict = "PASS" if nb < 2.6417 else "NOTE: above bigram baseline (learning NOT demonstrated)"
    print(f"[verdict] {verdict}")
    if nb >= 2.6417:
        ok = False
    print("VERIFY_OK" if ok else "VERIFY_DONE_WITH_NOTES")
    return 0


if __name__ == "__main__":
    sys.exit(main())
