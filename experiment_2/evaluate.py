#!/usr/bin/env python3
"""Evaluate on the shared protocol: main val split (streamed, state carried, reset at b"\n\n")
and the optional long-range probe val split. Compares against uniform/unigram/bigram baselines.
Writes logs/eval_results.json.
"""
import json
import os
import sys
import time
import resource

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")
import numpy as np
import eval_protocol as EP
from model import Model, stream_nll


def eval_stream(model, data, label):
    t0 = time.time()
    nlls = stream_nll(model, data)
    dt = time.time() - t0
    nb = EP.nats_per_char(nlls)
    print(f"[{label}] {len(nlls)} predicted bytes in {dt:.1f}s ({len(nlls)/dt:.0f} B/s) "
          f"-> {nb:.4f} nats/byte ({nb/np.log(2):.4f} bits/byte)")
    return nb, len(nlls) / dt


def recall_ablation(model, data):
    """Mechanism check: NLL restricted to RECALL lines, with state CARRIED from the
    preceding filler vs state RESET right before each RECALL line. If carried-state NLL
    is much lower, the bounded state is genuinely transporting information across the
    64-384 byte filler gap."""
    lines, starts = [], []
    i = 0
    while i < len(data):
        j = data.find(b"\n", i)
        j = len(data) if j < 0 else j
        lines.append((i, j))
        i = j + 1
    recall_spans = [(i, j) for (i, j) in lines if data[i:j].startswith(b"RECALL")]
    prefix = min(i for i, _ in recall_spans) if recall_spans else 0

    def nll_on(spans, reset_before):
        s = model.init_state(1)
        nlls = []
        for k in range(prefix + 1, len(data)):
            at_recall_start = any(k == i for i, _ in spans)
            if reset_before and at_recall_start:
                s = model.init_state(1)
            logits, s = model.step(int(data[k - 1]), s)
            in_span = any(i < k <= j for i, j in spans)
            if in_span:
                m = float(logits.max())
                lse = m + np.log(np.exp(logits - m).sum())
                nlls.append(float(lse - logits[data[k]]))
        return EP.nats_per_char(nlls), len(nlls)

    carried, n1 = nll_on(recall_spans, reset_before=False)
    reset, n2 = nll_on(recall_spans, reset_before=True)
    return carried, reset, n1


def main():
    with open(os.path.join(HERE, "configs", "config.json")) as f:
        cfg = json.load(f)
    model_cfg = dict(d=cfg["d"], d_mix=cfg["d_mix"], n_layers=cfg["n_layers"],
                     seed=cfg["seed"], gamma_init=cfg["gamma_init"])
    train_b, val_b, _ = EP.splits()
    probe_tr = open(EP.PROBE_TR, "rb").read()
    probe_va = open(EP.PROBE_VA, "rb").read()

    base = EP.baselines(train_b, val_b)
    pbase = EP.probe_baselines(probe_tr, probe_va)
    print("main val baselines: " + ", ".join(f"{k}={v:.4f}" for k, v in base.items()))
    print("probe val baselines: " + ", ".join(f"{k}={v:.4f}" for k, v in pbase.items()))

    out = {"baselines_main": base, "baselines_probe": pbase}

    final = Model.load(os.path.join(HERE, "checkpoints", "model_final.npz"), **model_cfg)
    nb, bps = eval_stream(final, val_b, "main val (model_final)")
    out["val_loss_main_final"] = nb
    dec = final.decay_stats(val_b, max_bytes=8192)
    out["decay_stats_main"] = dec
    print(f"decay stats on val stream (first 8192 bytes): {dec}")

    final_nb, _ = eval_stream(final, probe_va, "probe val ZERO-SHOT (model_final)")
    out["val_loss_probe_zeroshot"] = final_nb

    probe_ckpt = os.path.join(HERE, "checkpoints", "model_probe.npz")
    if os.path.exists(probe_ckpt):
        mp = Model.load(probe_ckpt, **model_cfg)
        mpnb, _ = eval_stream(mp, probe_va, "probe val (model_probe, trained on probe_train)")
        out["val_loss_probe_trained"] = mpnb
        mpnb2, _ = eval_stream(mp, val_b, "main val (model_probe)")
        out["val_loss_main_probeckpts"] = mpnb2
        carr, rst, nrec = recall_ablation(mp, probe_va)
        print(f"[RECALL-line ablation, model_probe] {nrec} predicted bytes on RECALL lines: "
              f"state CARRIED {carr:.4f} vs state RESET {rst:.4f} nats/byte "
              f"({'state carries info across fillers' if carr < rst else 'NO evidence of long-range state use'})")
        out["recall_line_nll_carried"] = carr
        out["recall_line_nll_reset"] = rst

    out["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out["eval_bytes_per_sec_batch1"] = bps
    with open(os.path.join(HERE, "logs", "eval_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"peak RSS: {out['peak_rss_MB']:.1f} MB")
    print(f"wrote logs/eval_results.json")


if __name__ == "__main__":
    main()
