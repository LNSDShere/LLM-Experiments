#!/usr/bin/env python3
"""Train one LNS-1 arm/seed under the frozen budget, then stream-evaluate on
val+test. Writes checkpoints/<arm>_s<seed>.npz, logs/<arm>_s<seed>_train.csv,
logs/<arm>_s<seed>_result.json.

Usage: python3 train.py --arm ssm_diag_lr --seed 1234 [--steps 2000]
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import Adam, make_model  # noqa: E402
from data_prep import splits  # noqa: E402

SOFT_STOP_S = 900.0  # wall-clock safety stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    with open(os.path.join(HERE, "configs", "arms.json")) as f:
        spec = json.load(f)
    cfg = dict(spec["arms"][args.arm])
    budget = spec["budget_frozen"]
    steps = args.steps or budget["steps"]
    seed = args.seed
    cfg["seed"] = seed

    train_b, val_b, test_b = splits()
    model = make_model(cfg)
    opt = Adam(model.p, lr=budget["lr"])

    data = np.frombuffer(train_b, dtype=np.uint8).astype(np.int64)
    N = len(data)
    T, B = budget["seq_len"], budget["batch"]
    rng = np.random.default_rng(seed + 1)

    csv_path = os.path.join(HERE, "logs", f"{args.arm}_s{seed}_train.csv")
    tokens_total = 0
    t0 = time.time()
    last = (0.0, 0)
    log_rows = []
    print(f"=== {args.arm} seed {seed}: {model.n_params():,} params, "
          f"state {model.state_nbytes()} B, {steps} steps x {B}x{T} ===", flush=True)
    for step in range(1, steps + 1):
        offs = rng.integers(0, N - T - 1, size=B)
        win = data[offs[:, None] + np.arange(T + 1)[None, :]]
        xb, tb = win[:, :-1], win[:, 1:]
        ent = model.forward_window(xb, model.init_state(B))
        loss = model.loss_and_softmax(ent, tb)
        grads = model.backward_window(ent, tb)
        opt.step(model.p, grads, clip=1.0)
        tokens_total += B * T
        elapsed = time.time() - t0
        if step % 100 == 0 or step == 1 or step == steps:
            tps = (tokens_total - last[1]) / max(1e-9, elapsed - last[0])
            log_rows.append((step, loss, tps, elapsed))
            print(f"step {step:5d}  loss {loss:.4f} nats/B  {tps:8.0f} tok/s  {elapsed:6.1f}s", flush=True)
            last = (elapsed, tokens_total)
        if elapsed > SOFT_STOP_S:
            print(f"soft wall-clock stop at step {step}", flush=True)
            break

    ckpt = os.path.join(HERE, "checkpoints", f"{args.arm}_s{seed}.npz")
    model.save(ckpt)
    train_s = time.time() - t0

    # stream evaluation (batch-1, state carried, reset at \n\n)
    from model import stream_nll
    ev = {}
    for name, blob in [("val", val_b), ("test", test_b)]:
        ts = time.time()
        nll, _ = stream_nll(model, blob)
        ev[f"{name}_nats"] = nll
        ev[f"{name}_bps"] = nll / np.log(2.0)
        ev[f"{name}_eval_s"] = time.time() - ts

    res = {
        "arm": args.arm, "seed": seed, "label": cfg.get("label", ""),
        "family": cfg["family"], "gate_mode": cfg.get("gate_mode"), "head_mode": cfg.get("head_mode"),
        "params": model.n_params(), "weight_bytes": model.weight_bytes(),
        "state_bytes": model.state_nbytes(),
        "steps_run": len(log_rows) and log_rows[-1][0],
        "tokens_trained": tokens_total, "train_wall_s": train_s,
        "train_tokens_per_sec": tokens_total / train_s,
        "final_window_loss_nats": log_rows[-1][1],
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "macs_per_token_inference": model.op_counts()["macs_per_token_inference"],
        "traffic_bytes_per_token": model.traffic_bytes_per_token(),
        "checkpoint": os.path.relpath(ckpt, HERE),
        **ev,
    }
    with open(os.path.join(HERE, "logs", f"{args.arm}_s{seed}_result.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(csv_path, "w") as f:
        f.write("step,loss_nats_per_byte,tokens_per_sec,elapsed_s\n")
        for r in log_rows:
            f.write(f"{r[0]},{r[1]:.5f},{r[2]:.0f},{r[3]:.1f}\n")
    print(json.dumps({k: res[k] for k in
                      ["val_nats", "test_nats", "train_tokens_per_sec", "peak_rss_mb",
                       "macs_per_token_inference"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
