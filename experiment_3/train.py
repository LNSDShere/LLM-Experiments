#!/usr/bin/env python3
"""Train the k-WTA sparse byte LM (Experiment 3).

Sparse execution: forward gathers W rows of W1 / K1 rows of W2 / K2 rows of W3;
backward and Adam updates touch ONLY rows with nonzero gradient.
Logs: step, loss, tokens/sec, fraction of params updated, fraction with nonzero
grad, RSS, periodic val-subset loss. Saves both the spec-budget checkpoint
(step 3000) and the final checkpoint.
"""
import argparse
import csv
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, "/home/z/my-project/data")
import eval_protocol as EP  # noqa: E402

from model import KWTANet  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def rss_kb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.json"))
    ap.add_argument("--steps", type=int, default=None, help="override total steps")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    steps = args.steps or int(cfg["steps"])
    W, B = int(cfg["window"]), int(cfg["batch"])
    seed = int(cfg["seed"])

    train_b, val_b, test_b = EP.splits()
    tr = np.frombuffer(train_b, np.uint8)
    N = len(tr)
    ar = np.arange(W)
    val_subset = val_b[: int(cfg["val_subset_bytes"])]

    model = KWTANet(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)  # batch sampling stream (documented)

    budget_step = min(int(cfg["budget_checkpoint_step"]), steps)
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    log_path = os.path.join(ROOT, "logs", "train_log.csv")

    with open(log_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["step", "loss", "loss_ema50", "tok_per_sec", "frac_updated",
                     "frac_grad_nonzero", "rss_kb", "val_subset_nats"])
        f.flush()

        loss_ema = None
        fu_win, fg_win, t_win = [], [], []
        step_times = []
        val_curve = []

        def eval_val():
            v, _ = model.stream_eval(val_subset, batch=int(cfg["eval_batch"]))
            return v

        t_start = time.perf_counter()
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            pos = rng.integers(0, N - W, size=B)
            windows = tr[pos[:, None] + ar]          # (B, W) uint8
            targets = tr[pos + W]
            loss, frac_upd, frac_grad = model.train_step(windows, targets)
            dt = time.perf_counter() - t0
            step_times.append(dt)
            t_win.append(dt * B)                     # seconds per token
            fu_win.append(frac_upd); fg_win.append(frac_grad)
            loss_ema = loss if loss_ema is None else 0.94 * loss_ema + 0.06 * loss

            if step % 50 == 0 or step == 1:
                tok_s = B * len(t_win) / sum(t_win) if t_win else 0.0
                wr.writerow([step, f"{loss:.4f}", f"{loss_ema:.4f}", f"{tok_s:.1f}",
                             f"{np.mean(fu_win):.5f}", f"{np.mean(fg_win):.5f}",
                             rss_kb(), ""])
                f.flush()
                fu_win, fg_win, t_win = [], [], []

            if step % int(cfg["val_every"]) == 0:
                v = eval_val()
                val_curve.append((step, v))
                wr.writerow([step, f"{loss:.4f}", f"{loss_ema:.4f}", "", "", "",
                             rss_kb(), f"{v:.4f}"])
                f.flush()
                print(f"[train] step {step:6d}  loss_ema {loss_ema:.4f}  "
                      f"val@{len(val_subset)}B {v:.4f} nats/byte", flush=True)

            if step == budget_step:
                model.save(os.path.join(ckpt_dir, "model_budget3000.npz"),
                           meta={"step": step, "tag": "spec-budget(~3000 steps) checkpoint",
                                 "val_subset_nats": eval_val()})

    train_wall = time.perf_counter() - t_start
    sustained_tok_s = steps * B / sum(step_times)

    final_val = eval_val()
    model.save(os.path.join(ckpt_dir, "model_final.npz"),
               meta={"step": steps, "tag": "final",
                     "val_subset_nats": final_val,
                     "train_wall_s": train_wall,
                     "sustained_tok_s": sustained_tok_s})

    summary = {
        "steps": steps,
        "batch": B,
        "tokens_trained": steps * B,
        "train_wall_s": round(train_wall, 2),
        "sustained_tok_per_s": round(sustained_tok_s, 1),
        "final_batch_loss": round(loss, 4),
        "final_loss_ema": round(loss_ema, 4),
        "val_subset_nats_final": round(final_val, 4),
        "val_curve": [[s, round(v, 4)] for s, v in val_curve],
        "frac_updated_mean_last500": None,
        "frac_grad_nonzero_mean_last500": None,
        "peak_rss_kb": rss_kb(),
        "total_params": model.total_params,
        "checkpoint": "checkpoints/model_final.npz",
    }
    # rolling stats from the tail of the CSV
    rows = list(csv.reader(open(log_path)))[1:]
    fu = [float(r[4]) for r in rows if r[4]]
    fg = [float(r[5]) for r in rows if r[5]]
    if fu:
        summary["frac_updated_mean_last500"] = round(float(np.mean(fu[-10:])), 5)
        summary["frac_grad_nonzero_mean_last500"] = round(float(np.mean(fg[-10:])), 5)
    with open(os.path.join(ROOT, "logs", "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
