#!/usr/bin/env python3
"""Run the full frozen ladder: arms x seeds sequentially (2-core box; sequential
keeps wall-clock measurements clean). Aggregates into logs/ladder_summary.json.

Usage: python3 run_ladder.py [--arms ssm_dense ssm_diag ssm_diag_lr gru64 gru128]
                             [--seeds 1234 5678 9012]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["ssm_dense", "ssm_diag", "ssm_diag_lr", "gru64", "gru128"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1234, 5678, 9012])
    args = ap.parse_args()

    results = []
    for arm in args.arms:
        for seed in args.seeds:
            out = os.path.join(HERE, "logs", f"{arm}_s{seed}_result.json")
            if os.path.exists(out):
                print(f"skip {arm} s{seed} (exists)", flush=True)
                with open(out) as f:
                    results.append(json.load(f))
                continue
            t0 = time.time()
            print(f"\n>>> RUN {arm} seed={seed}", flush=True)
            r = subprocess.run([sys.executable, os.path.join(HERE, "train.py"),
                                "--arm", arm, "--seed", str(seed)],
                               capture_output=True, text=True)
            with open(os.path.join(HERE, "logs", f"{arm}_s{seed}_stdout.log"), "w") as f:
                f.write(r.stdout)
                f.write("\n--- stderr ---\n" + r.stderr)
            if r.returncode != 0:
                print(f"FAILED {arm} s{seed}: {r.stderr[-500:]}", flush=True)
                continue
            with open(out) as f:
                res = json.load(f)
            results.append(res)
            print(f"<<< {arm} s{seed}: val={res['val_nats']:.4f} test={res['test_nats']:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # aggregate
    with open(os.path.join(HERE, "configs", "arms.json")) as f:
        spec = json.load(f)
    summary = {"budget": spec["budget_frozen"], "selection_rule": spec["selection_rule_frozen"], "arms": {}}
    import statistics
    for arm in args.arms:
        rows = [r for r in results if r["arm"] == arm]
        if not rows:
            continue
        vals = [r["val_nats"] for r in rows]
        tests = [r["test_nats"] for r in rows]
        summary["arms"][arm] = {
            "label": rows[0].get("label", ""),
            "params": rows[0]["params"],
            "state_bytes": rows[0]["state_bytes"],
            "macs_per_token_inference": rows[0]["macs_per_token_inference"],
            "traffic_bytes_per_token": rows[0]["traffic_bytes_per_token"],
            "n_seeds": len(rows),
            "val_nats_mean": statistics.mean(vals),
            "val_nats_std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "test_nats_mean": statistics.mean(tests),
            "test_nats_std": statistics.stdev(tests) if len(tests) > 1 else 0.0,
            "train_tokens_per_sec_mean": statistics.mean(r["train_tokens_per_sec"] for r in rows),
            "peak_rss_mb_max": max(r["peak_rss_mb"] for r in rows),
            "per_seed": rows,
        }
    with open(os.path.join(HERE, "logs", "ladder_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n=== LADDER SUMMARY (mean val nats/B) ===")
    for arm, a in summary["arms"].items():
        print(f"{arm:12s} val {a['val_nats_mean']:.4f}±{a['val_nats_std']:.4f}  "
              f"test {a['test_nats_mean']:.4f}±{a['test_nats_std']:.4f}  "
              f"params {a['params']:>7,}  MACs/tok {a['macs_per_token_inference']:>7,}  "
              f"train {a['train_tokens_per_sec_mean']:>6,.0f} tok/s  RSS {a['peak_rss_mb_max']:.0f} MB")


if __name__ == "__main__":
    main()
