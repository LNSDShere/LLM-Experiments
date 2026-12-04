#!/usr/bin/env python3
"""DENSE width-matched control for Experiment 3.

Same shapes (16384 -> 256 -> 256 -> 256), same optimizer (Adam), same lr, same
batches (identical sampling stream seed), but DENSE execution: full matmuls,
ReLU nonlinearity (the standard dense counterpart of k-WTA selection), dense
gradients, dense Adam (every parameter touched every step).

Purpose: (a) quality comparison -- what does k-WTA sparsity cost vs a dense
net of identical width; (b) wall-clock corroboration of the executed-op table
(dense step time vs sparse step time on identical hardware).

Note: wall-clock in NumPy understates the sparse advantage on weak scalar CPUs
(dense matmuls use BLAS SIMD) and also inflates it via per-call overhead on
tiny gathers; op accounting at the algorithm level is in evaluate.py.
"""
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, "/home/z/my-project/data")
import eval_protocol as EP  # noqa: E402

from model import KWTANet, input_row_ids, softmax_ce, _onehot  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


class DenseControl:
    def __init__(self, cfg, seed):
        g = np.random.default_rng(seed)
        n_in = cfg["window"] * cfg["V"]
        self.P = {
            "W1": (g.standard_normal((n_in, cfg["d1"])) * cfg["init_std_w1"]).astype(np.float32),
            "b1": np.zeros(cfg["d1"], np.float32),
            "W2": (g.standard_normal((cfg["d1"], cfg["d2"])) * cfg["init_std_w2"]).astype(np.float32),
            "b2": np.zeros(cfg["d2"], np.float32),
            "W3": (g.standard_normal((cfg["d2"], cfg["V"])) * cfg["init_std_w3"]).astype(np.float32),
            "b3": np.zeros(cfg["V"], np.float32),
        }
        self.total_params = int(sum(p.size for p in self.P.values()))
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0
        self.cfg = cfg

    def train_step(self, windows, targets):
        B = len(targets)
        rows = input_row_ids(windows)
        X = np.zeros((B, rows.shape[1] * self.cfg["V"]), np.float32)
        X[np.arange(B)[:, None], rows] = 1.0
        P = self.P
        z1 = X @ P["W1"] + P["b1"]; a1 = np.maximum(z1, 0.0)
        z2 = a1 @ P["W2"] + P["b2"]; a2 = np.maximum(z2, 0.0)
        logits = a2 @ P["W3"] + P["b3"]
        nll, logp = softmax_ce(logits, np.asarray(targets))
        loss = float(nll.mean())
        dlogits = (np.exp(logp) - _onehot(targets, self.cfg["V"])).astype(np.float32) / B
        dW3 = a2.T @ dlogits
        dz2 = (dlogits @ P["W3"].T) * (z2 > 0)
        dW2 = a1.T @ dz2
        dz1 = (dz2 @ P["W2"].T) * (z1 > 0)
        dW1 = X.T @ dz1
        grads = {"W1": dW1, "W2": dW2, "W3": dW3,
                 "b1": dz1.sum(0), "b2": dz2.sum(0), "b3": dlogits.sum(0)}
        lr, (b1, b2), eps = self.cfg["lr"], self.cfg["betas"], self.cfg["eps"]
        self.t += 1
        bc1 = 1 - b1 ** self.t; bc2 = 1 - b2 ** self.t
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            P[k] -= lr * (self.m[k] / bc1) / (np.sqrt(self.v[k] / bc2) + eps)
        return loss


def main():
    with open(os.path.join(ROOT, "configs", "config.json")) as f:
        cfg = json.load(f)
    dc_cfg = cfg["dense_control"]
    steps = int(dc_cfg["steps"])
    W, B = int(cfg["window"]), int(cfg["batch"])

    train_b, val_b, _ = EP.splits()
    tr = np.frombuffer(train_b, np.uint8)
    N = len(tr)
    ar = np.arange(W)
    val_subset = val_b[: int(cfg["val_subset_bytes"])]

    net = DenseControl(cfg, seed=int(cfg["seed"]))
    rng = np.random.default_rng(int(cfg["seed"]) + 1)  # SAME batch stream as sparse run

    def eval_subset():
        buf = np.frombuffer(val_subset, np.uint8)
        L = len(buf)
        padded = np.concatenate([np.full(W, cfg.get("pad_byte", 32), np.uint8), buf])
        sw = np.lib.stride_tricks.sliding_window_view(padded, W)[:L]
        tot = 0.0
        for i in range(0, L, 256):
            wl = np.ascontiguousarray(sw[i:i + 256])
            rows = input_row_ids(wl)
            X = np.zeros((len(wl), W * 256), np.float32)
            X[np.arange(len(wl))[:, None], rows] = 1.0
            z1 = X @ net.P["W1"] + net.P["b1"]; a1 = np.maximum(z1, 0.0)
            z2 = a1 @ net.P["W2"] + net.P["b2"]; a2 = np.maximum(z2, 0.0)
            logits = a2 @ net.P["W3"] + net.P["b3"]
            nll, _ = softmax_ce(logits, buf[i:i + 256])
            tot += float(nll.sum())
        return tot / L

    def eval_full():
        buf = np.frombuffer(val_b, np.uint8)
        L = len(buf)
        padded = np.concatenate([np.full(W, cfg.get("pad_byte", 32), np.uint8), buf])
        sw = np.lib.stride_tricks.sliding_window_view(padded, W)[:L]
        tot = 0.0
        for i in range(0, L, 256):
            wl = np.ascontiguousarray(sw[i:i + 256])
            rows = input_row_ids(wl)
            X = np.zeros((len(wl), W * 256), np.float32)
            X[np.arange(len(wl))[:, None], rows] = 1.0
            z1 = X @ net.P["W1"] + net.P["b1"]; a1 = np.maximum(z1, 0.0)
            z2 = a1 @ net.P["W2"] + net.P["b2"]; a2 = np.maximum(z2, 0.0)
            logits = a2 @ net.P["W3"] + net.P["b3"]
            nll, _ = softmax_ce(logits, buf[i:i + 256])
            tot += float(nll.sum())
        return tot / L

    step_times = []
    curve = []
    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        pos = rng.integers(0, N - W, size=B)
        windows = tr[pos[:, None] + ar]
        targets = tr[pos + W]
        t0 = time.perf_counter()
        loss = net.train_step(windows, targets)
        step_times.append(time.perf_counter() - t0)
        if step % 250 == 0:
            v = eval_subset()
            curve.append((step, round(v, 4)))
            print(f"[dense-control] step {step:5d} loss {loss:.4f} val4000 {v:.4f}", flush=True)
    train_wall = time.perf_counter() - t_start

    v_subset = eval_subset()
    v_full = eval_full()

    out = {
        "steps": steps, "params": net.total_params,
        "nonlinearity": dc_cfg["nonlinearity"],
        "val_subset4000_final": round(v_subset, 4),
        "val_full_nats_per_byte": round(v_full, 4),
        "val_subset_curve": curve,
        "train_wall_s": round(train_wall, 2),
        "mean_step_s": round(float(np.mean(step_times)), 5),
        "sustained_tok_per_s": round(steps * B / sum(step_times), 1),
        "frac_params_updated_per_step": 1.0,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    with open(os.path.join(ROOT, "logs", "dense_control.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
