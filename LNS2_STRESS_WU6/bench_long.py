#!/usr/bin/env python3
"""WU6 E2 — PUSH-TO-LIMITS long-context training race.

Configs (tokens matched ACROSS ARMS within a config; both arms see the identical
window stream from the same rng seed):
  L1: T=1024, B=8,  steps=64  (524,288 tokens)  both arms
  L2: T=4096, B=2,  steps=16  (131,072 tokens)  both arms (transformer may OOM ->
                                                that IS the measured wall)
  L3: T=16384, B=1, steps=32  (524,288 tokens)  gru128 only — beyond the wall
  L2F: T=2048, B=4, steps=32  (262,144 tokens)  fallback if L2 transformer OOMs

Usage: python3 bench_long.py --config L1 --arm gru128|transformer [--seed 1234]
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

CONFIGS = {
    "L1": dict(T=1024, B=8, steps=64),
    "L2": dict(T=4096, B=2, steps=16),
    "L2F": dict(T=2048, B=4, steps=32),
    "L3": dict(T=16384, B=1, steps=32),
    "L4": dict(T=8192, B=1, steps=8),
}
LR = 0.001


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--arm", required=True, choices=["gru128", "transformer"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--noeval", action="store_true", help="skip eval (for probes that would OOM in eval)")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    T, B, steps = cfg["T"], cfg["B"], cfg["steps"]
    seed = args.seed
    t0 = time.time()

    if args.arm == "gru128":
        from model import GRU, Adam
        model = GRU(d=128, seed=seed)
    else:
        from transformer import TransformerLM, Adam
        model = TransformerLM(d=128, n_head=4, ff=128, n_ctx=T, seed=seed)

    from data_prep import splits
    train_b, val_b, test_b = splits()
    data = np.frombuffer(train_b, dtype=np.uint8).astype(np.int64)
    N = len(data)
    opt = Adam(model.p, lr=LR)
    rng = np.random.default_rng(seed + 1)

    curve = []
    tokens = 0
    print(f"=== E2 {args.config} {args.arm}: T={T} B={B} steps={steps} "
          f"({B * T * steps:,} tokens), {model.n_params():,} params ===", flush=True)
    try:
        for step in range(1, steps + 1):
            offs = rng.integers(0, N - T - 1, size=B)
            win = data[offs[:, None] + np.arange(T + 1)[None, :]]
            xb, tb = win[:, :-1], win[:, 1:]
            ent = model.forward_window(xb, model.init_state(B))
            loss = model.loss_and_softmax(ent, tb)
            grads = model.backward_window(ent, tb)
            opt.step(model.p, grads, clip=1.0)
            tokens += B * T
            curve.append((step, loss, tokens, time.time() - t0))
            if step % 10 == 0 or step == 1 or step == steps:
                print(f"  step {step:4d}  loss {loss:.4f} nats/B  "
                      f"{tokens / max(1e-9, time.time() - t0):8.0f} tok/s  "
                      f"{time.time() - t0:7.1f}s", flush=True)
    except MemoryError as e:
        res = {"config": args.config, "arm": args.arm, "T": T, "B": B, "steps_planned": steps,
               "steps_completed": len(curve), "tokens_trained": tokens, "OOM": True,
               "wall_s_to_oom": time.time() - t0,
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "loss_curve": curve}
        with open(os.path.join(HERE, "logs", f"E2_{args.config}_{args.arm}_s{seed}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"*** MemoryError at step {len(curve)} — transformer wall recorded ***", flush=True)
        return

    train_s = time.time() - t0
    model.save(os.path.join(HERE, "checkpoints", f"E2_{args.config}_{args.arm}_s{seed}.npz"))

    # eval at the trained context scale (transformer: chunked; gru: streaming)
    ev = {}
    if args.noeval:
        ev["eval_protocol"] = "SKIPPED (--noeval: eval would exceed RAM)"
    elif args.arm == "gru128":
        from model import stream_nll as eval_fn
        sub = val_b[:16384]
        ts = time.time(); ev["val_nats"], _ = eval_fn(model, sub); ev["val_eval_s"] = time.time() - ts
        ts = time.time(); ev["test_nats"], _ = eval_fn(model, test_b[:16384]); ev["test_eval_s"] = time.time() - ts
        ev["eval_protocol"] = "streaming batch-1, reset at \\n\\n, first 16384 bytes"
    else:
        from transformer import stream_nll_windowed as eval_fn
        sub = val_b[:65536]
        ts = time.time(); ev["val_nats"], _ = eval_fn(model, sub); ev["val_eval_s"] = time.time() - ts
        ts = time.time(); ev["test_nats"], _ = eval_fn(model, test_b[:65536]); ev["test_eval_s"] = time.time() - ts
        ev["eval_protocol"] = f"chunked fresh windows T={T}, first bytes as noted"

    res = {"config": args.config, "arm": args.arm, "T": T, "B": B, "steps": steps,
           "params": model.n_params(), "tokens_trained": tokens, "train_wall_s": train_s,
           "train_tokens_per_sec": tokens / train_s,
           "final_window_loss_nats": curve[-1][1],
           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
           "loss_curve": curve, "OOM": False, **ev}
    with open(os.path.join(HERE, "logs", f"E2_{args.config}_{args.arm}_s{seed}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in
                      ["train_wall_s", "train_tokens_per_sec", "val_nats", "test_nats",
                       "peak_rss_mb"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
