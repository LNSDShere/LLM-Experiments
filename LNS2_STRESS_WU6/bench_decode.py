#!/usr/bin/env python3
"""WU6 E3 — INFERENCE DECODE RACE vs context length.

For C in {64, 256, 1024, 4096, 8192, 16384}:
  * transformer: same E1 weights, attention cap set to C (sinusoidal pos extends);
    prefill C prompt bytes through step(), then greedy-decode 200 tokens.
  * gru128: same E1 weights; stream C prompt bytes, then greedy-decode 200 tokens.
  (SPEED probe: weights are the T=64-trained pair; decode cost does not depend on
   weight quality. Quality-at-C was covered by E2 train-at-C runs.)

Measured: prefill bytes/s, decode tok/s, KV-cache bytes vs fixed state bytes,
process RSS. Analytic MACs/token table printed alongside.

Usage: python3 bench_decode.py [--ctxs 64,256,1024,4096,8192,16384]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LNS1 = "/home/z/my-project/wu5/lns1"
sys.path.insert(0, HERE)
sys.path.insert(0, LNS1)

N_DECODE = 200


def read_rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctxs", default="64,256,1024,4096,8192,16384")
    args = ap.parse_args()
    ctxs = [int(x) for x in args.ctxs.split(",")]

    from model import GRU
    from transformer import TransformerLM
    from data_prep import splits
    _, val_b, _ = splits()
    prompt = val_b
    assert len(prompt) > max(ctxs) + 8, "val split too short for requested contexts"

    gru = GRU(d=128, seed=1234).load(os.path.join(LNS1, "checkpoints", "gru128_s1234.npz"), d=128)
    tf_w = os.path.join(HERE, "checkpoints", "E1_transformer_s1234.npz")

    rows = []
    for C in ctxs:
        tf = TransformerLM(d=128, n_head=4, ff=128, n_ctx=C, seed=1234)
        tf.load(tf_w)

        # ---- transformer: prefill + decode ----
        s = tf.init_state(1)
        t0 = time.time()
        for b in prompt[:C]:
            _, s = tf.step(int(b), s)
        tf_prefill_s = time.time() - t0
        rss_tf = read_rss_mb()
        t0 = time.time()
        logits = None
        last = int(prompt[C - 1]) if C > 0 else 0
        for _ in range(N_DECODE):
            logits, s = tf.step(last, s)
            last = int(np.argmax(logits))
        tf_decode_s = time.time() - t0

        # ---- gru: prefill + decode ----
        g = gru.init_state(1)
        t0 = time.time()
        for b in prompt[:C]:
            _, g = gru.step(int(b), g)
        gru_prefill_s = time.time() - t0
        rss_gru = read_rss_mb()
        t0 = time.time()
        for _ in range(N_DECODE):
            logits, g = gru.step(last, g)
            last = int(np.argmax(logits))
        gru_decode_s = time.time() - t0

        row = {
            "ctx": C,
            "tf_prefill_bytes_per_s": C / tf_prefill_s,
            "tf_decode_tok_per_s": N_DECODE / tf_decode_s,
            "tf_decode_s": tf_decode_s,
            "tf_rss_mb": rss_tf,
            "tf_kv_cache_bytes": tf.state_bytes_fixed(),
            "gru_prefill_bytes_per_s": C / gru_prefill_s,
            "gru_decode_tok_per_s": N_DECODE / gru_decode_s,
            "gru_decode_s": gru_decode_s,
            "gru_rss_mb": rss_gru,
            "gru_state_bytes": 512,
            "tf_macs_per_token": tf.op_counts_decode(C),
            "gru_macs_per_token": 131072,
        }
        rows.append(row)
        print(f"ctx={C:6d}  tf: prefill {row['tf_prefill_bytes_per_s']:9.0f} B/s "
              f"decode {row['tf_decode_tok_per_s']:8.0f} tok/s | "
              f"gru: prefill {row['gru_prefill_bytes_per_s']:9.0f} B/s "
              f"decode {row['gru_decode_tok_per_s']:8.0f} tok/s | "
              f"kv {row['tf_kv_cache_bytes'] / 1e6:6.2f} MB vs state 512 B", flush=True)

    with open(os.path.join(HERE, "logs", "E3_decode_race.json"), "w") as f:
        json.dump({"rows": rows, "n_decode": N_DECODE}, f, indent=1)
    print("saved logs/E3_decode_race.json")


if __name__ == "__main__":
    main()
