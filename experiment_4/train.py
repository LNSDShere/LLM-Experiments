#!/usr/bin/env python3
"""Train the ternary-weight byte LM (Experiment 4).

Train-at-deploy-precision: latent fp32 weights updated by Adam; the forward pass
quantizes W -> W_q (TWN, delta=0.7*mean|row|) EVERY step; straight-through
estimator carries the quantized-forward gradient back to the latent weights.
Truncated BPTT over seq_len=64 with recurrent state CARRIED between chunks
(detached), 16 disjoint sequential streams over the train split.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import csv
import json
import math
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")
import eval_protocol as EP          # shared protocol: splits + baselines
from model import Model, DTYPE


def load_config():
    with open(os.path.join(HERE, "configs", "config.json")) as f:
        return json.load(f)


class Adam:
    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        b1t = 1.0 - self.b1 ** self.t
        b2t = 1.0 - self.b2 ** self.t
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * np.square(g)
            mh = self.m[k] / b1t
            vh = self.v[k] / b2t
            params[k] -= np.float32(self.lr) * mh / (np.sqrt(vh) + np.float32(self.eps))


def make_streams(train_bytes, n_streams):
    """Split the train split into n_streams disjoint sequential streams."""
    L = len(train_bytes) // n_streams
    return [train_bytes[s * L:(s + 1) * L] for s in range(n_streams)]


def next_chunk(stream, ptr, T):
    """Next (inputs, targets) chunk of T tokens; wraps and signals reset."""
    n = len(stream)
    if ptr + T + 1 > n:
        ptr = 0
        reset = True
    else:
        reset = ptr == 0
    chunk = np.frombuffer(stream[ptr:ptr + T + 1], dtype=np.uint8)
    return chunk[:-1].astype(np.int64), chunk[1:].astype(np.int64), ptr + T, reset


def main():
    control = "--control" in sys.argv
    suffix = "_control" if control else ""
    cfg = load_config()
    np.random.seed(cfg["seed"])
    train_b, val_b, _ = EP.splits()
    T, B = cfg["seq_len"], cfg["batch_size"]
    streams = make_streams(train_b, cfg["num_streams"])
    ptrs = [0] * len(streams)
    hs = [np.zeros(cfg["d"], dtype=DTYPE) for _ in streams]

    model = Model(d=cfg["d"], V=256, delta_coef=cfg["delta_coef"], seed=cfg["seed"] + 1)
    model.quantize_forward = not control   # control: plain fp32 forward, no quantization
    params = {**model.W, **model.b}
    opt = Adam(params, cfg["lr"], tuple(cfg["adam_betas"]), cfg["adam_eps"])

    log_path = os.path.join(HERE, "logs", f"train_log{suffix}.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "loss_nats_per_byte", "tokens_per_sec",
                                "elapsed_sec", "val2000_nll"])

    t_start = time.time()
    tok_total = 0
    best_val = float("inf")
    ckpt_path = os.path.join(HERE, "checkpoints", f"model{suffix}.npz")
    print(f"[train{' control' if control else ''}] params={sum(v.size for v in params.values())} "
          f"streams={len(streams)} B={B} T={T} steps={cfg['steps']} "
          f"quantize_forward={not control}", flush=True)

    for step in range(1, cfg["steps"] + 1):
        t0 = time.time()
        X = np.zeros((B, T), dtype=np.int64)
        Y = np.zeros((B, T), dtype=np.int64)
        for s in range(B):
            xs, ys, newptr, reset = next_chunk(streams[s], ptrs[s], T)
            if reset:
                hs[s][:] = 0.0
            ptrs[s] = newptr
            X[s], Y[s] = xs, ys
        h0 = np.stack(hs, axis=0)
        loss, grads, h_final = model.loss_and_grads(X, Y, h0, clip=cfg["grad_clip"])
        opt.step(params, grads)
        for s in range(B):            # carry recurrent state across chunks (detached)
            hs[s] = h_final[s].copy()
        model.step = step
        dt = time.time() - t0
        tok_total += B * T

        if step % cfg["log_every"] == 0 or step == 1:
            tps = B * T / dt
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{loss:.4f}", f"{tps:.0f}",
                                        f"{time.time()-t_start:.1f}", ""])
            if step % (cfg["log_every"] * 5) == 0:
                print(f"[train] step {step:5d}  loss {loss:.4f} nats/byte  "
                      f"{tps:6.0f} tok/s  elapsed {time.time()-t_start:5.1f}s", flush=True)

        if step % cfg["ckpt_every"] == 0 or step == cfg["steps"]:
            model.W.update({k: params[k] for k in model.W})
            model.b.update({k: params[k] for k in model.b})
            v2000 = model.stream_nll(val_b[:2000],
                                     mode="now" if not control else "latent")
            best_val = min(best_val, v2000)
            model.save(ckpt_path, step=step,
                       extra_meta={"val2000_at_ckpt": v2000,
                                   "train_wall_sec": time.time() - t_start})
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{loss:.4f}", "", "", f"{v2000:.4f}"])
            print(f"[train{' control' if control else ''}] step {step:5d}  val[:2000] nll {v2000:.4f} "
                  f"({'quantized' if not control else 'fp32'} forward)", flush=True)

    wall = time.time() - t_start
    meta = {"steps": cfg["steps"], "wall_sec": wall, "control": control,
            "tokens_seen": tok_total,
            "train_tokens_per_sec_sustained": tok_total / wall,
            "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "hardware": {"nproc": os.cpu_count(),
                         "cpu": open("/proc/cpuinfo").read().split("model name\t: ")[1].split("\n")[0]}}
    with open(os.path.join(HERE, "logs", f"train_meta{suffix}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[train{' control' if control else ''}] done: {wall:.1f}s wall, {tok_total/wall:.0f} tok/s sustained, "
          f"peak RSS {meta['peak_rss_kb']/1024:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
