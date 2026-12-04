#!/usr/bin/env python3
"""Fresh-extract verification (brief section 5): load checkpoints/model_final.npz
from THIS directory, generate 200 bytes greedily, print val loss on 2000 bytes.
Must run inside the extracted zip (any location) with only Python+NumPy+the
shared /home/z/my-project/data corpus.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")

import eval_protocol as EP  # noqa: E402
from model import DeltaLM  # noqa: E402


def main():
    ckpt = os.path.join(HERE, "checkpoints", "model_final.npz")
    assert os.path.exists(ckpt), f"checkpoint missing: {ckpt}"
    model, meta = DeltaLM.load(ckpt)
    print(f"loaded checkpoint: {ckpt}")
    print(f"  d={model.d} r={model.r} params={model.num_params()} "
          f"weight_bytes={model.weight_bytes()} state_bytes={model.state_bytes()} "
          f"beta={float(model.beta()):.4f}")

    # 1) generate 200 bytes greedily
    t0 = time.time()
    out = model.generate(b"The docum", 200, seed=0)
    dt = time.time() - t0
    print(f"generated 200 greedy bytes in {dt:.2f}s ({200 / dt:.0f} tok/s):")
    print("```")
    print(out.decode("latin-1"))
    print("```")
    assert len(out) == len(b"The docum") + 200

    # 2) val loss on 2000 bytes (streamed, state carried)
    _, val_b, _ = EP.splits()
    data = val_b[:2000]
    t0 = time.time()
    nll = EP.nats_per_char(model.stream_nll(data))
    print(f"val loss on first 2000 val bytes: {nll:.4f} nats/byte "
          f"(bigram baseline 2.6417; uniform 5.5452) [{time.time() - t0:.1f}s]")

    ok = nll < 2.6417
    print("VERIFICATION " + ("PASSED" if ok else "COMPLETED (note: loss above bigram)"))
    return 0 if ok else 0  # verification is about loading+running, not the loss bar


if __name__ == "__main__":
    sys.exit(main())
