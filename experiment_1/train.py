#!/usr/bin/env python3
"""Train Experiment 1: delta-rule fast-weight linear-state byte LM.

Streaming truncated-BPTT: batch=16 parallel streams walk contiguous regions of the
train split; per step each stream consumes 64 bytes; the delta-rule state M is
CARRIED across windows (detached, i.e. gradients truncated at 64 steps -- standard
truncated BPTT with state carry). On region wrap-around the state resets to zeros.
"""
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")

import eval_protocol as EP  # noqa: E402
from model import DeltaLM, Adam  # noqa: E402


def make_streams(train_arr, B, T):
    n = len(train_arr)
    region = (n - T - 1) // B
    starts = np.array([b * region for b in range(B)], dtype=np.int64)
    pos = starts.copy()
    return starts, pos, region


def quick_val(model, val_bytes, nb):
    nlls = model.stream_nll(val_bytes[:nb])
    return EP.nats_per_char(nlls)


def main():
    cfg = json.load(open(os.path.join(HERE, "configs", "config.json")))
    train_b, val_b, _ = EP.splits()
    train_arr = np.frombuffer(train_b, dtype=np.uint8)

    d, r = cfg["d"], cfg["r"]
    B, T = cfg["batch"], cfg["seq_len"]
    model = DeltaLM(d=d, r=r, seed=cfg["seed"])
    opt = Adam(model.params, lr=cfg["lr"], b1=cfg["adam_b1"],
               b2=cfg["adam_b2"], eps=cfg["adam_eps"])

    starts, pos, region = make_streams(train_arr, B, T)
    M = model.init_state(B)

    steps = cfg["steps"]
    print(f"[train] d={d} r={r} params={model.num_params()} "
          f"weight_bytes={model.weight_bytes()} state_bytes/stream={model.state_bytes()}")
    print(f"[train] steps={steps} B={B} T={T} tokens_total={steps*B*T} "
          f"baselines: uniform=5.5452 unigram=3.2731 bigram=2.6417 (val)")

    log_path = os.path.join(HERE, "logs", "train_log.csv")
    with open(log_path, "w") as f:
        f.write("step,loss_train_running,tokens_per_sec,elapsed_s,val_loss_slice\n")

    t0 = time.time()
    tokens = 0
    run_loss, run_n = 0.0, 0
    next_log = 0
    for step in range(steps):
        idx = pos[:, None] + np.arange(T)[None, :]
        inputs = train_arr[idx].astype(np.int64)
        targets = train_arr[idx + 1].astype(np.int64)

        frac = 1.0 - step / steps
        lr = cfg["lr_final"] + (cfg["lr"] - cfg["lr_final"]) * frac

        loss, grads, M_final = model.forward_backward(inputs, targets, M)
        opt.step(model.params, grads, lr=lr, clip_norm=cfg["clip_norm"])
        M = M_final

        # advance streams; wrap -> reset that stream's state
        pos += T
        wrap = np.nonzero(pos + T + 1 > starts + region)[0]
        if wrap.size:
            pos[wrap] = starts[wrap]
            M[wrap] = 0.0

        tokens += B * T
        run_loss += loss * T
        run_n += T

        if step >= next_log:
            el = time.time() - t0
            tps = tokens / el
            msg = (f"step {step:5d}/{steps}  loss {run_loss / run_n:.4f}  "
                   f"tok/s {tps:.0f}  elapsed {el:.0f}s")
            va = ""
            if step > 0 and step % cfg["eval_every"] == 0:
                vl = quick_val(model, val_b, cfg["eval_slice_bytes"])
                va = f"  val(8K slice) {vl:.4f}"
                msg += va
                with open(log_path, "a") as f:
                    f.write(f"{step},{run_loss / run_n:.6f},{tps:.1f},{el:.1f},{vl:.6f}\n")
            else:
                with open(log_path, "a") as f:
                    f.write(f"{step},{run_loss / run_n:.6f},{tps:.1f},{el:.1f},\n")
            print(msg, flush=True)
            run_loss, run_n = 0.0, 0
            next_log = step + cfg["log_every"]

    wall = time.time() - t0
    beta = float(model.beta())
    print(f"[train] done: {tokens} tokens in {wall:.1f}s "
          f"({tokens / wall:.0f} tok/s sustained), beta={beta:.4f}")
    print(f"[train] peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MB")

    ckpt = os.path.join(HERE, "checkpoints", "model_final.npz")
    model.save(ckpt, meta={"steps": steps, "tokens_seen": tokens,
                           "wall_s": wall, "beta": beta,
                           "train_tokens_per_sec": tokens / wall,
                           "seed": cfg["seed"], "d": d, "r": r})
    print(f"[train] saved {ckpt}")

    vl_full_start = time.time()
    vl = quick_val(model, val_b, 16384)
    print(f"[train] val loss on 16384-byte slice: {vl:.4f} nats/byte "
          f"(bigram 2.6417) [{time.time() - vl_full_start:.1f}s]")


if __name__ == "__main__":
    main()
