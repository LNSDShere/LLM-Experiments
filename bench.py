#!/usr/bin/env python3
"""Clean single-process benchmarks: training throughput, batch-1 generation
throughput, and decay statistics for the shipped model. Run only when no other
compute is active (the ladder must be finished).

Usage: python3 bench.py --arm ssm_diag_lr --seed <median-seed> [--arm2 ...]
"""
import argparse
import json
import os
import sys
import time
import resource

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import make_model, load_model  # noqa: E402
from data_prep import splits  # noqa: E402
import evaluate as EV  # noqa: E402


def bench_train(model_ctor, steps=200, batch=16, T=64, seed=99):
    model = model_ctor()
    data = np.random.default_rng(seed).integers(0, 256, size=200_000)
    from model import Adam
    opt = Adam(model.p, lr=1e-3)
    rng = np.random.default_rng(seed + 1)
    N = len(data)
    # warmup
    for _ in range(10):
        offs = rng.integers(0, N - T - 1, size=batch)
        win = data[offs[:, None] + np.arange(T + 1)[None, :]]
        ent = model.forward_window(win[:, :-1], model.init_state(batch))
        model.loss_and_softmax(ent, win[:, 1:])
        grads = model.backward_window(ent, win[:, 1:])
        opt.step(model.p, grads)
    t0 = time.time()
    toks = 0
    for _ in range(steps):
        offs = rng.integers(0, N - T - 1, size=batch)
        win = data[offs[:, None] + np.arange(T + 1)[None, :]]
        ent = model.forward_window(win[:, :-1], model.init_state(batch))
        model.loss_and_softmax(ent, win[:, 1:])
        grads = model.backward_window(ent, win[:, 1:])
        opt.step(model.p, grads)
        toks += batch * T
    return {"train_tokens_per_sec_clean": toks / (time.time() - t0)}


def bench_generate(model, n=400, warm=50):
    data = np.random.default_rng(7).integers(0, 256, size=64)
    s = model.init_state(1)
    logits = None
    for j in range(63):
        logits, s = model.step(int(data[j]), s)
    t0 = time.time()
    for j in range(n):
        nxt = int(np.argmax(logits))
        logits, s = model.step(nxt, s)
    return {"generate_tokens_per_sec_batch1": n / (time.time() - t0)}


def decay_stats(model, data, max_bytes=16384):
    """SSM only: measured input-dependent decay statistics on real text."""
    if not hasattr(model, "L") or not hasattr(model, "gate_mode"):
        return None
    s = model.init_state(1)
    amin, amax, asum, an, f99, f999 = 1.0, 0.0, 0.0, 0, 0, 0
    for j in range(min(len(data), max_bytes)):
        X = model.p["E"][int(data[j])]
        for l in range(1, model.L + 1):
            if model.gate_mode == "dense":
                A = 1.0 / (1.0 + np.exp(-np.clip(X @ model.p[f"Wg{l}"].T + model.p[f"gamma{l}"], -15, 15)))
            else:
                A = 1.0 / (1.0 + np.exp(-np.clip(model.p[f"wg{l}"] * X + model.p[f"gamma{l}"], -15, 15)))
            amin = min(amin, float(A.min()))
            amax = max(amax, float(A.max()))
            asum += float(A.sum())
            an += A.size
            f99 += float((A > 0.99).sum())
            f999 += float((A > 0.999).sum())
            U = X @ model.p[f"Win{l}"].T
            s[l - 1] = A * s[l - 1] + (1.0 - A) * U
            X = np.tanh(model.p[f"C{l}"] * s[l - 1])
    return {"a_min": amin, "a_max": amax, "a_mean": asum / an,
            "frac_gt_0p99": f99 / an, "frac_gt_0p999": f999 / an}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True, help="median seed per arm, same order")
    args = ap.parse_args()

    with open(os.path.join(HERE, "configs", "arms.json")) as f:
        arms = json.load(f)["arms"]
    _, val_b, _ = splits()
    out = {}
    for arm, seed in zip(args.arms, args.seeds):
        cfg = dict(arms[arm])
        cfg["seed"] = seed
        model = load_model(os.path.join(HERE, "checkpoints", f"{arm}_s{seed}.npz"), cfg)
        ctor = lambda c=cfg: make_model(c)
        r = {"arm": arm, "seed": seed,
             "params": model.n_params(),
             "state_bytes": model.state_nbytes(),
             "weight_bytes_fp32": model.weight_bytes(),
             "macs_per_token_inference": model.op_counts()["macs_per_token_inference"],
             "traffic_bytes_per_token_analytic": model.traffic_bytes_per_token(),
             **bench_train(ctor),
             **bench_generate(model)}
        ds = decay_stats(model, val_b)
        if ds:
            r["decay_stats_on_val"] = ds
        out[arm] = r
        print(json.dumps(r, indent=1), flush=True)
    with open(os.path.join(HERE, "logs", "benchmarks.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"peak RSS bench process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MB")


if __name__ == "__main__":
    main()
