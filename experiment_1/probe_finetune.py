#!/usr/bin/env python3
"""Optional secondary eval: fine-tune the trained model on the long-range probe corpus
(probe_longrange_train.txt) for a short run, save checkpoints/model_probe.npz.
The probe is synthetic text where a code [KEY...] is separated from its
'RECALL KEY: ...' sentence by 64-384 filler bytes -- it stress-tests whether the
bounded delta-rule state actually carries information across hundreds of bytes.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")

import eval_protocol as EP  # noqa: E402
from model import DeltaLM, Adam  # noqa: E402


def main():
    cfg = json.load(open(os.path.join(HERE, "configs", "config.json")))
    final = os.path.join(HERE, "checkpoints", "model_final.npz")
    model, meta = DeltaLM.load(final)
    opt = Adam(model.params, lr=cfg["probe_lr"])

    tr = open(EP.PROBE_TR, "rb").read()
    va = open(EP.PROBE_VA, "rb").read()
    tr_arr = np.frombuffer(tr, dtype=np.uint8)

    B, T = cfg["batch"], cfg["seq_len"]
    region = (len(tr_arr) - T - 1) // B
    starts = np.array([b * region for b in range(B)], dtype=np.int64)
    pos = starts.copy()
    M = model.init_state(B)

    steps = cfg["probe_finetune_steps"]
    print(f"[probe-ft] fine-tuning on probe_longrange_train for {steps} steps "
          f"lr={cfg['probe_lr']} (continues from model_final.npz)")
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    for step in range(steps):
        idx = pos[:, None] + np.arange(T)[None, :]
        inputs = tr_arr[idx].astype(np.int64)
        targets = tr_arr[idx + 1].astype(np.int64)
        loss, grads, M_final = model.forward_backward(inputs, targets, M)
        opt.step(model.params, grads, lr=cfg["probe_lr"], clip_norm=cfg["clip_norm"])
        M = M_final
        pos += T
        wrap = np.nonzero(pos + T + 1 > starts + region)[0]
        if wrap.size:
            pos[wrap] = starts[wrap]
            M[wrap] = 0.0
        run_loss += loss * T
        run_n += T
        if step % 100 == 0 or step == steps - 1:
            print(f"[probe-ft] step {step:4d}/{steps} loss {run_loss / run_n:.4f} "
                  f"({(time.time() - t0):.0f}s)", flush=True)
            run_loss, run_n = 0.0, 0

    ckpt = os.path.join(HERE, "checkpoints", "model_probe.npz")
    model.save(ckpt, meta={"fine_tuned_on": "probe_longrange_train",
                           "steps": steps, "parent": "model_final.npz"})
    nlls = model.stream_nll(va[:16384])
    print(f"[probe-ft] saved {ckpt}; quick probe-val loss (16KB slice): "
          f"{EP.nats_per_char(nlls):.4f} (bigram full-probe 1.7173)")


if __name__ == "__main__":
    main()
