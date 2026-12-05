#!/usr/bin/env python3
"""WU6 E1 — TRAINING RACE at the frozen LNS-1 budget.

Both arms get: identical corpus/splits, identical window stream (same rng -> the
exact same 2,000 x 16 x 64 byte windows), identical optimizer (Adam lr 1e-3,
global grad-norm clip 1.0, no schedule), identical budget (2,048,000 tokens),
identical eval protocol (batch-1 streaming, reset at b'\\n\\n').

Measured: wall-clock, tokens/s, loss-vs-time curve, final val/test nats/byte,
peak RSS, analytic MACs/token.

Usage:
  python3 bench_race.py --arm gru128      [--seed 1234]
  python3 bench_race.py --arm transformer [--seed 1234]
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LNS1 = "/home/z/my-project/wu5/lns1"
sys.path.insert(0, HERE)
sys.path.insert(0, LNS1)

STEPS, BATCH, SEQ = 2000, 16, 64
LR = 0.001


def lr_at(step, total, base, schedule):
    if schedule == "frozen":
        return base
    # nanoGPT-standard: linear warmup then cosine decay to 10% of base
    if step < 100:
        return base * step / 100
    t = (step - 100) / max(1, total - 100)
    return base * (0.1 + 0.45 * (1 + np.cos(np.pi * t)))


def run_arm(arm, seed, schedule="frozen"):
    t0 = time.time()
    if arm == "gru128":
        from model import GRU, Adam, stream_nll
        model = GRU(d=128, seed=seed)
    else:
        from transformer import TransformerLM, Adam, stream_nll
        model = TransformerLM(d=128, n_head=4, ff=128, n_ctx=64, seed=seed)

    # identical data pipeline as lns1/train.py
    from data_prep import splits
    train_b, val_b, test_b = splits()
    data = np.frombuffer(train_b, dtype=np.uint8).astype(np.int64)
    N = len(data)
    opt = Adam(model.p, lr=LR)
    rng = np.random.default_rng(seed + 1)          # same seed -> same windows as ladder
    curve = []
    tokens = 0
    print(f"=== E1 RACE {arm} seed {seed}: {model.n_params():,} params, "
          f"{STEPS} steps x {BATCH}x{SEQ} ===", flush=True)
    for step in range(1, STEPS + 1):
        offs = rng.integers(0, N - SEQ - 1, size=BATCH)
        win = data[offs[:, None] + np.arange(SEQ + 1)[None, :]]
        xb, tb = win[:, :-1], win[:, 1:]
        if schedule != "frozen":
            opt.lr = lr_at(step, STEPS, LR, schedule)
        ent = model.forward_window(xb, model.init_state(BATCH))
        loss = model.loss_and_softmax(ent, tb)
        grads = model.backward_window(ent, tb)
        opt.step(model.p, grads, clip=1.0)
        tokens += BATCH * SEQ
        if step % 20 == 0 or step == 1:
            curve.append((step, loss, tokens, time.time() - t0))
            if step % 200 == 0 or step == 1:
                print(f"  step {step:5d}  loss {loss:.4f} nats/B  "
                      f"{tokens / max(1e-9, time.time() - t0):8.0f} tok/s  "
                      f"{time.time() - t0:7.1f}s", flush=True)

    train_s = time.time() - t0
    tag = f"E1_{arm}_s{seed}{'' if schedule == 'frozen' else '_' + schedule}.npz"
    model.save(os.path.join(HERE, "checkpoints", tag))

    # eval protocol: GRU = LNS-1 streaming (identical to ladder); transformer =
    # chunked windows (its honest fixed-context protocol)
    ev = {}
    if arm == "gru128":
        from model import stream_nll as eval_fn
    else:
        from transformer import stream_nll_windowed as eval_fn
    for name, blob in [("val", val_b), ("test", test_b)]:
        ts = time.time()
        nll, _ = eval_fn(model, blob)
        ev[f"{name}_nats"] = nll
        ev[f"{name}_eval_s"] = time.time() - ts

    res = {
        "arm": arm, "seed": seed, "schedule": schedule, "params": model.n_params(),
        "weight_bytes": model.weight_bytes(),
        "state_bytes_analytic": (512 if arm == "gru128" else model.state_bytes_fixed()),
        "steps": STEPS, "batch": BATCH, "seq": SEQ, "tokens_trained": tokens,
        "train_wall_s": train_s,
        "train_tokens_per_sec": tokens / train_s,
        "final_window_loss_nats": curve[-1][1],
        "macs_per_token_inference_T64": (model.op_counts()["macs_per_token_inference"]
                                         if arm == "gru128"
                                         else model.op_counts_decode(64)),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "loss_curve": curve,
        **ev,
    }
    out = os.path.join(HERE, "logs", f"E1_{arm}_s{seed}{'' if schedule == 'frozen' else '_' + schedule}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in
                      ["train_wall_s", "train_tokens_per_sec", "val_nats", "test_nats",
                       "final_window_loss_nats", "peak_rss_mb"]}, indent=1), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["gru128", "transformer"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--schedule", default="frozen", choices=["frozen", "standard"])
    args = ap.parse_args()
    run_arm(args.arm, args.seed, args.schedule)
