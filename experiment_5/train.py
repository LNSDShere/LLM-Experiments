#!/usr/bin/env python3
"""Experiment 5 training: surprise/error-gated sparse updates vs control.

Modes:
  --mode gated    : tokens are SELECTED for backward iff their NLL exceeds the
                    (1-q)-quantile of a streaming window (deque, capacity 4096)
                    of recent training NLLs.  Unselected tokens contribute zero
                    gradient (embedding rows bit-exactly untouched via sparse
                    Adam; output/embedding backward computed on selected rows
                    only -- structural skip, not zero-masking).
  --mode control  : identical GRU, seed, data order, steps, lr; every token
                    updates (required control).

Both runs share: same seeded init, same deterministic data order, same
hyperparameters, same optimizer.  The ONLY difference is the gate.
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
sys.path.insert(0, "/home/z/my-project/data")

import eval_protocol as EP  # noqa: E402
from model import GRULM, StreamingQuantile, save_checkpoint  # noqa: E402


class Adam:
    """Adam with dense updates for recurrent/output params and SPARSE updates
    for the embedding table (only selected token rows -- untouched rows are
    bit-exactly unchanged, so the gate really removes update work)."""

    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.t = 0

    def step(self, params, grads, sel_rows):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        lr = self.lr
        for k in params:
            g = grads[k]
            if k == "E":
                if sel_rows.size == 0:
                    continue
                gr = g[sel_rows]
                self.m[k][sel_rows] = self.b1 * self.m[k][sel_rows] + (1 - self.b1) * gr
                self.v[k][sel_rows] = self.b2 * self.v[k][sel_rows] + (1 - self.b2) * gr * gr
                mh = self.m[k][sel_rows] / c1
                vh = self.v[k][sel_rows] / c2
                params[k][sel_rows] -= lr * mh / (np.sqrt(vh) + self.eps)
            else:
                self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
                self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
                mh = self.m[k] / c1
                vh = self.v[k] / c2
                params[k] -= lr * mh / (np.sqrt(vh) + self.eps)


def clip_grads(grads, max_norm):
    total = 0.0
    for g in grads.values():
        total += float(np.sum(g.astype(np.float64) ** 2))
    norm = float(np.sqrt(total))
    if norm > max_norm and norm > 0:
        s = max_norm / norm
        for k in grads:
            grads[k] = (grads[k] * s).astype(grads[k].dtype)
    return norm


def train(mode, cfg, tag):
    d = cfg["d"]
    L, B = cfg["seq_len"], cfg["batch"]
    steps = cfg["steps"]
    lr = cfg["lr"]
    q = cfg["q_gate"]
    W = cfg["window"]
    warmup_tokens = cfg["warmup_tokens"]
    warmup_steps = cfg.get("warmup_steps", 0)  # all-token burn-in steps before gating
    clip = cfg["clip"]
    seed = cfg["seed"]
    log_every = cfg["log_every"]

    tr, va, te = EP.splits()
    tr_u8 = np.frombuffer(tr, dtype=np.uint8)
    n_rows = len(tr_u8) // (L + 1)
    grid = tr_u8[: n_rows * (L + 1)].reshape(n_rows, L + 1)

    model = GRULM(d=d, seed=seed)
    opt = Adam(model.params, lr)

    window = StreamingQuantile(capacity=W)
    h = np.zeros((B, d), dtype=np.float32)
    pos = 0

    tag_sfx = "" if tag == "final" else f"_{tag}"
    log_path = os.path.join(HERE, "logs", f"train_log{tag_sfx}.csv")
    gate_path = os.path.join(HERE, "logs", f"gate_fraction{tag_sfx}.csv")
    ckpt_path = os.path.join(HERE, "checkpoints", f"model_{tag}.npz")

    log_f = open(log_path, "w")
    log_f.write("step,nll_mean_all,nll_mean_selected,frac_selected,threshold,sec_per_step_ema,tok_per_sec\n")
    gate_f = open(gate_path, "w")
    gate_f.write("step,frac_selected,threshold,n_selected\n")

    t_prev = time.perf_counter()
    ema_dt = None
    sel_frac_accum, sel_tok_accum, tok_accum = 0.0, 0, 0
    final_threshold = None
    t_train_start = time.perf_counter()

    for step in range(1, steps + 1):
        if pos + B > n_rows:          # epoch wrap: reset carried state
            pos = 0
            h = np.zeros((B, d), dtype=np.float32)
        rows = np.arange(pos, pos + B)
        xb, yb = grid[rows, :-1], grid[rows, 1:]
        pos += B

        t0 = time.perf_counter()
        nll, caches, h_new = model.batch_forward(xb, yb, h, need_cache=True)

        # ---------------- the GATE ----------------
        if (mode == "gated" and len(window) >= warmup_tokens
                and step > warmup_steps):
            thr = window.threshold(q)          # (1-q)-quantile of PAST tokens
            mask = (nll > thr)
        else:
            thr = float("nan")                 # warmup / control: all tokens
            mask = np.ones((B, L), dtype=bool)
        n_sel = int(mask.sum())
        if mode == "gated":
            window.extend(nll.ravel())         # window always sees ALL token NLLs

        denom = float(max(n_sel, 1))
        grads = model.batch_backward(caches, yb, mask.astype(np.int8), denom)
        clip_grads(grads, clip)
        sel_rows = np.unique(xb[mask])   # embedding rows = INPUT bytes of selected tokens
        opt.step(model.params, grads, sel_rows)
        dt = time.perf_counter() - t0
        ema_dt = dt if ema_dt is None else 0.9 * ema_dt + 0.1 * dt
        h = h_new

        frac_sel = n_sel / (B * L)
        sel_frac_accum += frac_sel
        sel_tok_accum += n_sel
        tok_accum += B * L
        final_threshold = thr

        if step % log_every == 0 or step == 1:
            nll_all = float(nll.mean())
            nll_sel = float(nll[mask].mean()) if n_sel else float("nan")
            tps = tok_accum / max(1e-9, time.perf_counter() - t_prev)
            log_f.write(f"{step},{nll_all:.6f},{nll_sel:.6f},{frac_sel:.6f},"
                        f"{thr},{ema_dt:.6f},{tps:.1f}\n")
            log_f.flush()
            print(f"[{mode}/q={q}] step {step:5d}  nll_all {nll_all:.4f}  "
                  f"nll_sel {nll_sel:.4f}  frac_sel {frac_sel:.3f}  "
                  f"{ema_dt*1000:.1f} ms/step  {tps:.0f} tok/s", flush=True)
            t_prev = time.perf_counter()
            tok_accum = 0
        gate_f.write(f"{step},{frac_sel:.6f},{thr},{n_sel}\n")

    t_train = time.perf_counter() - t_train_start
    gate_f.close()
    log_f.close()

    # quick val probe (streamed, batch 1, exact)
    t_probe = time.perf_counter()
    probe_nll = model.stream_nll(va[: cfg["eval_probe_bytes"]])
    probe_secs = time.perf_counter() - t_probe
    probe_loss = float(probe_nll.mean())

    meta = {
        "mode": mode, "q_gate": q, "d": d, "seed": seed, "steps": steps,
        "seq_len": L, "batch": B, "lr": lr, "window": W,
        "warmup_tokens": warmup_tokens, "warmup_steps": warmup_steps,
        "final_threshold": final_threshold,
        "mean_frac_selected": sel_frac_accum / steps,
        "train_seconds": t_train, "train_sec_per_step": t_train / steps,
        "train_tokens_per_sec": steps * B * L / t_train,
        "val_probe_loss": probe_loss, "val_probe_bytes": cfg["eval_probe_bytes"],
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    save_checkpoint(model, ckpt_path, meta=meta)
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"[{mode}] DONE steps={steps}  train_time={t_train:.1f}s  "
          f"sec/step={t_train/steps:.4f}  mean_frac_selected={meta['mean_frac_selected']:.4f}")
    print(f"[{mode}] val probe ({cfg['eval_probe_bytes']} B): {probe_loss:.4f} nats/byte "
          f"(probe eval {probe_secs:.2f}s)")
    print(f"[{mode}] peak RSS: {rss_kb/1024:.1f} MB")
    with open(os.path.join(HERE, "logs", f"train_meta_{tag}.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gated", "control"], required=True)
    ap.add_argument("--tag", default=None, help="checkpoint tag: final|control|q050")
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "config.json"))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--q", type=float, default=None)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.q is not None:
        cfg["q_gate"] = args.q
    tag = args.tag or ("final" if args.mode == "gated" else args.mode)
    train(args.mode, cfg, tag)
