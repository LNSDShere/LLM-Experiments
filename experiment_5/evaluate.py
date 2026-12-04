#!/usr/bin/env python3
"""Evaluate a trained checkpoint as a STREAM over the held-out val/test splits.

Protocol (shared): byte-level, contiguous stream, batch 1, recurrent state h
carried across the whole split, reset right after each b"\n\n" document
boundary.  Reports nats/byte and compares against the shared trivial
baselines (uniform / unigram / bigram) computed by eval_protocol.

Also reports the gate-transfer statistic: the fraction of held-out tokens
whose NLL exceeds the final training threshold -- i.e. what fraction of
tokens the surprise gate would select if this stream were training data.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")

import eval_protocol as EP  # noqa: E402
from model import load_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(HERE, "checkpoints", "model_final.npz"))
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--json", default=None,
                    help="optional path: append per-checkpoint results to a JSON file")
    args = ap.parse_args()

    model, meta = load_checkpoint(args.checkpoint)
    tr, va, te = EP.splits()
    base = EP.baselines(tr, va)
    print(f"checkpoint: {args.checkpoint}")
    print(f"meta: {json.dumps({k: v for k, v in meta.items() if k != 'config'}, default=str)}")
    print(f"params: {model.num_params()}  weight bytes: {model.weight_bytes()}  "
          f"state bytes: {model.state_bytes()}")

    final_thr = meta.get("final_threshold", None)
    data_map = {"val": va, "test": te}
    record = {
        "checkpoint": os.path.basename(args.checkpoint),
        "params": model.num_params(),
        "weight_bytes": model.weight_bytes(),
        "state_bytes": model.state_bytes(),
        "splits": {},
        "baselines_val": {k: float(v) for k, v in base.items()},
        "note": ("streamed batch-1, next-byte NLL (input byte i, target byte i+1), "
                 "state carried across the split, reset right after each b'\\n\\n'; "
                 "scorer fixed 2025 session: previously scored byte i against itself"),
    }
    for name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        data = data_map[name]
        t0 = time.perf_counter()
        nlls = model.stream_nll(data)
        dt = time.perf_counter() - t0
        loss = float(EP.nats_per_char(nlls))
        print(f"\n[{name}] {len(data)} bytes  {len(data)/dt:.0f} bytes/sec (streamed, batch 1)")
        print(f"[{name}] MEASURED val/test loss: {loss:.4f} nats/byte  "
              f"({loss/np.log(2):.4f} bits/byte)")
        rec = {"bytes": len(data), "nll_count": int(nlls.size), "loss_nats_per_byte": loss,
               "stream_bytes_per_sec": float(len(data) / dt)}
        if name == "val":
            print(f"[val] baselines: uniform {base['uniform']:.4f}  "
                  f"unigram {base['unigram']:.4f}  bigram {base['bigram']:.4f}")
            print(f"[val] beats bigram: {loss < base['bigram']}")
            rec["beats_bigram"] = bool(loss < base["bigram"])
            rec["beats_unigram"] = bool(loss < base["unigram"])
            if final_thr is not None and np.isfinite(final_thr):
                frac = float(np.mean(nlls > final_thr))
                print(f"[val] gate-transfer: fraction of held-out tokens above final "
                      f"training threshold ({final_thr:.4f}): {frac:.4f}")
                rec["gate_transfer_frac_above_final_thr"] = frac
                rec["final_training_threshold"] = float(final_thr)
        if name == "test":
            print(f"[test] loss {loss:.4f} nats/byte")
        record["splits"][name] = rec

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        existing = []
        if os.path.exists(args.json):
            try:
                with open(args.json) as f:
                    existing = json.load(f)
                if not isinstance(existing, list):
                    existing = [existing]
            except (json.JSONDecodeError, OSError):
                existing = []
        existing = [e for e in existing
                    if isinstance(e, dict) and e.get("checkpoint") != record["checkpoint"]]
        existing.append(record)
        with open(args.json, "w") as f:
            json.dump(existing, f, indent=2)
        print(f"\nwrote/updated {args.json}")


if __name__ == "__main__":
    main()
