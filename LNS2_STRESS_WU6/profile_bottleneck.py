#!/usr/bin/env python3
"""WU6 E4 — NEXT-BOTTLENECK ATTRIBUTION (robust method).

The `@` operator dispatches inside NumPy's C layer, so wrapping np.matmul cannot
see BLAS calls. Instead we use two decisive measurements:

  1. BATCH SCALING: run the same step at batch 1/8/64/256. If wall-time stays
     ~flat while FLOPs grow 256x, the workload is interpreter/launch-bound, not
     math-bound (the decisive fingerprint for "rewrite in Rust/C helps").
  2. CALIBRATED MATH FLOOR: measure this machine's effective GFLOPS on (a) the
     exact small-matvec shapes used at decode and (b) a large GEMM; compute
     floor_s = 2*MACs/GFLOPS; overhead_share = 1 - floor_s/actual_s.

Workloads: gru train step (16x64), gru decode (batch 1), tf train (16x64),
tf decode (ctx=1024), adam update alone.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LNS1 = "/home/z/my-project/wu5/lns1"
sys.path.insert(0, HERE)
sys.path.insert(0, LNS1)


def bench(fn, iters):
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


def main():
    from model import GRU, Adam
    from transformer import TransformerLM, Adam as AdamT
    from data_prep import splits
    train_b, _, _ = splits()
    data = np.frombuffer(train_b, dtype=np.uint8).astype(np.int64)

    out = {}

    # ---- calibration: math floor ----
    x128 = np.random.randn(128).astype(np.float32)
    W128 = np.random.randn(128, 128).astype(np.float32)
    t_vec = bench(lambda: x128 @ W128, 20000)
    gflops_vec = (2 * 128 * 128) / t_vec / 1e9

    Xg = np.random.randn(2048, 128).astype(np.float32)
    Wg = np.random.randn(128, 384).astype(np.float32)
    t_gemm = bench(lambda: Xg @ Wg, 200)
    gflops_gemm = (2 * 2048 * 128 * 384) / t_gemm / 1e9

    out["calibration"] = {
        "tiny_matvec_128x128_us": t_vec * 1e6,
        "effective_gflops_tiny_matvec": gflops_vec,
        "gemm_2048x128x384_us": t_gemm * 1e6,
        "effective_gflops_large_gemm": gflops_gemm,
    }
    print(f"calibration: tiny 128x128 matvec {t_vec*1e6:.2f} us ({gflops_vec:.2f} GFLOPS) | "
          f"2048x128x384 GEMM {t_gemm*1e6:.0f} us ({gflops_gemm:.1f} GFLOPS)")

    gru = GRU(d=128, seed=1234).load(os.path.join(LNS1, "checkpoints", "gru128_s1234.npz"), d=128)
    tf = TransformerLM(d=128, n_head=4, ff=128, n_ctx=64, seed=1234).load(
        os.path.join(HERE, "checkpoints", "E1_transformer_s1234.npz"))
    rng = np.random.default_rng(99)
    N = len(data)

    # ---- gru decode batch scaling ----
    rows = []
    for B in (1, 8, 64, 256):
        g = gru.init_state(B)
        bb = np.full(B, 101, dtype=int)

        def dec():
            # batched single-token step (same math as step(), vectorized over B)
            x = gru.p["E"][bb]
            h = g[0]
            r = 1 / (1 + np.exp(-(x @ gru.p["Wir"].T + gru.p["bir"] + h @ gru.p["Whr"].T + gru.p["bhr"])))
            z = 1 / (1 + np.exp(-(x @ gru.p["Wiz"].T + gru.p["biz"] + h @ gru.p["Whz"].T + gru.p["bhz"])))
            n = np.tanh(x @ gru.p["Win"].T + gru.p["bin"] + r * (h @ gru.p["Whn"].T + gru.p["bhn"]))
            g[0] = (1 - z) * n + z * h

        t = bench(dec, 2000)
        macs = B * 131072
        rows.append({"batch": B, "us_per_iter": t * 1e6, "tok_per_s": B / t,
                     "macs": macs, "gflops_effective": 2 * macs / t / 1e9,
                     "floor_us_at_tiny": (macs * 2 / (gflops_vec * 1e9)) * 1e6,
                     "floor_us_at_gemm": (macs * 2 / (gflops_gemm * 1e9)) * 1e6})
        print(f"gru decode batch={B:4d}: {t*1e6:8.1f} us/iter = {B/t:9.0f} tok/s "
              f"({2*macs/t/1e9:6.2f} GFLOPS eff; gemm-floor {(macs*2/(gflops_gemm*1e9))*1e6:6.1f} us)", flush=True)
    out["gru_decode_batch_scaling"] = rows

    # ---- gru train step batch scaling (full fwd+bwd+adam) ----
    opt = Adam(gru.p, lr=1e-3)
    rows = []
    for B in (16, 64, 256):
        w = data[rng.integers(0, N - 65, size=B)[:, None] + np.arange(65)[None, :]]
        xb, tb = w[:, :-1], w[:, 1:]

        def step():
            ent = gru.forward_window(xb, gru.init_state(B))
            gru.loss_and_softmax(ent, tb)
            grads = gru.backward_window(ent, tb)
            opt.step(gru.p, grads, clip=1.0)

        t = bench(step, 10)
        macs = B * 64 * 394179
        rows.append({"batch": B, "ms_per_iter": t * 1e3, "tok_per_s": B * 64 / t,
                     "overhead_vs_gemm_floor_pct": 100 * (1 - (macs * 2 / (gflops_gemm * 1e9)) / t)})
        print(f"gru train batch={B:4d}: {t*1e3:8.1f} ms/iter = {B*64/t:9.0f} tok/s "
              f"(gemm-floor overhead {100*(1-(macs*2/(gflops_gemm*1e9))/t):5.1f}%)", flush=True)
    out["gru_train_batch_scaling"] = rows

    # ---- gru decode via the actual step() path (with head + python loop overhead) ----
    g1 = gru.init_state(1)
    t_step = bench(lambda: gru.step(101, g1), 3000)
    out["gru_step_batch1_us"] = t_step * 1e6
    print(f"gru step() path batch-1 (incl head/softmax): {t_step*1e6:.1f} us/iter = {1/t_step:.0f} tok/s")

    # ---- transformer train step ----
    tfopt = AdamT(tf.p, lr=1e-3)
    w = data[rng.integers(0, N - 65, size=16)[:, None] + np.arange(65)[None, :]]
    xb, tb = w[:, :-1], w[:, 1:]

    def tstep():
        ent = tf.forward_window(xb)
        tf.loss_and_softmax(ent, tb)
        grads = tf.backward_window(ent, tb)
        tfopt.step(tf.p, grads, clip=1.0)

    t = bench(tstep, 10)
    macs = 16 * 64 * (139264 + 2 * 139264 + 963)
    out["tf_train_16x64"] = {"ms_per_iter": t * 1e3, "tok_per_s": 16 * 64 / t,
                             "overhead_vs_gemm_floor_pct": 100 * (1 - (macs * 2 / (gflops_gemm * 1e9)) / t)}
    print(f"tf train batch=16: {t*1e3:8.1f} ms/iter = {16*64/t:9.0f} tok/s")

    # ---- transformer decode ctx=1024 with and without KV-concat cost ----
    tfL = TransformerLM(d=128, n_head=4, ff=128, n_ctx=1024, seed=1234).load(
        os.path.join(HERE, "checkpoints", "E1_transformer_s1234.npz"))
    ts = tfL.init_state(1)
    for b in data[:1024]:
        _, ts = tfL.step(int(b), ts)
    last = int(data[1024])
    t = bench(lambda: tfL.step(last, ts), 500)
    out["tf_decode_ctx1024_us"] = t * 1e6
    print(f"tf decode ctx=1024: {t*1e6:.1f} us/iter = {1/t:.0f} tok/s")

    # ---- adam alone ----
    grads = {k: np.zeros_like(v) for k, v in gru.p.items()}
    for g in grads.values():
        g[...] = np.float32(0.01)
    t = bench(lambda: opt.step(gru.p, grads, clip=1.0), 200)
    out["adam_alone_us"] = t * 1e6
    print(f"adam update alone: {t*1e6:.1f} us/iter (pure elementwise/interpreter)")

    with open(os.path.join(HERE, "logs", "E4_profile.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved logs/E4_profile.json")


if __name__ == "__main__":
    main()
