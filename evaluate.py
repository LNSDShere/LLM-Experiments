#!/usr/bin/env python3
"""LNS-1 probe experiments + generation.

E3  Long-range RECALL probe: continuation-train a checkpoint on probe_train
    (deterministic synthetic episodes), then measure RECALL-span NLL with the
    state CARRIED across the filler vs RESET just before the RECALL line.
    The carried-reset difference is the honest evidence that the bounded state
    transports the code (experiment_2 protocol, rebuilt deterministically).

G   generate.py functionality: greedy generation from a prompt.

Usage:
  python3 evaluate.py --arm ssm_diag_lr --seed 1234 [--probe-steps 600]
  python3 evaluate.py --generate --arm ssm_diag_lr --seed 1234 --prompt "the " --n 200
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import Adam, make_model, load_model, stream_nll  # noqa: E402
import data_prep as DP  # noqa: E402


def recall_ablation(model, data):
    """NLL on the 8 code bytes after b'RECALL ' with state (a) carried across
    the whole stream, (b) reset right before each b'RECALL' line start."""
    nlls_car, nlls_rst, spans = [], [], 0
    # locate spans
    i = 0
    spans_idx = []
    while True:
        k = data.find(b"RECALL ", i)
        if k < 0:
            break
        spans_idx.append((k, k + 8 + 8))  # prefix end .. +8 code bytes
        i = k + 8
    # (a) carried
    s = model.init_state(1)
    logits = None
    for j in range(len(data) - 1):
        logits, s = model.step(int(data[j]), s)
        for (a0, a1) in spans_idx:
            if a0 <= j < a1 - 1:
                m = float(logits.max())
                lse = m + np.log(np.exp(logits - m).sum())
                nlls_car.append(float(lse - logits[data[j + 1]]))
    # (b) reset before each span
    for (a0, a1) in spans_idx:
        s = model.init_state(1)
        logits = None
        for j in range(a0, a1 - 1):
            logits, s = model.step(int(data[j]), s)
            m = float(logits.max())
            lse = m + np.log(np.exp(logits - m).sum())
            nlls_rst.append(float(lse - logits[data[j + 1]]))
        spans += 1
    return {"recall_nll_carried": float(np.mean(nlls_car)),
            "recall_nll_reset": float(np.mean(nlls_rst)),
            "recall_gain_nats": float(np.mean(nlls_rst) - np.mean(nlls_car)),
            "n_spans": spans, "n_scored_bytes": len(nlls_car)}


def train_probe(model, steps, batch, seq_len, seed, lr=1e-3):
    probe_tr = open(DP.PROBE_TR, "rb").read()
    data = np.frombuffer(probe_tr, dtype=np.uint8).astype(np.int64)
    N = len(data)
    rng = np.random.default_rng(seed + 2)
    opt = Adam(model.p, lr=lr)
    t0 = time.time()
    toks = 0
    for step in range(1, steps + 1):
        offs = rng.integers(0, N - seq_len - 1, size=batch)
        win = data[offs[:, None] + np.arange(seq_len + 1)[None, :]]
        xb, tb = win[:, :-1], win[:, 1:]
        ent = model.forward_window(xb, model.init_state(batch))
        loss = model.loss_and_softmax(ent, tb)
        grads = model.backward_window(ent, tb)
        opt.step(model.p, grads, clip=1.0)
        toks += batch * seq_len
        if step % 100 == 0 or step == 1 or step == steps:
            print(f"probe step {step:4d} loss {loss:.4f} ({(time.time()-t0):.1f}s)", flush=True)
    return toks / (time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--probe-steps", type=int, default=600)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--prompt", default="the ")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    if args.generate:
        import data_prep
        _, _, _ = data_prep.splits()
        cfg = load_cfg(args.arm, args.seed)
        model = load_model(os.path.join(HERE, "checkpoints", f"{args.arm}_s{args.seed}.npz"), cfg)
        out = generate(model, args.prompt, args.n)
        print(out)
        return

    with open(os.path.join(HERE, "configs", "arms.json")) as f:
        arms = json.load(f)["arms"]
    cfg = dict(arms[args.arm])
    cfg["seed"] = args.seed
    path = os.path.join(HERE, "checkpoints", f"{args.arm}_s{args.seed}.npz")
    model = load_model(path, cfg)

    res = {"arm": args.arm, "seed": args.seed, "probe_steps": args.probe_steps}

    # E3a: zero-shot on probe val (never saw probe data)
    probe_va = open(DP.PROBE_VA, "rb").read()
    res["probe_val_zero_shot_recall"] = recall_ablation(model, probe_va)

    # E3b: continuation training on probe train, then re-evaluate
    tps = train_probe(model, args.probe_steps, 16, 64, args.seed)
    res["probe_train_tokens_per_sec"] = tps
    res["probe_val_after_continuation_recall"] = recall_ablation(model, probe_va)
    nll_va, _ = stream_nll(model, probe_va)
    res["probe_val_overall_nats_after"] = nll_va

    # catastrophic-forgetting check on main corpus val (honest cost)
    _, val_b, _ = DP.splits()
    nll_main, _ = stream_nll(model, val_b)
    res["main_val_nats_after_continuation"] = nll_main

    out = os.path.join(HERE, "logs", f"probe_{args.arm}_s{args.seed}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def load_cfg(arm, seed):
    with open(os.path.join(HERE, "configs", "arms.json")) as f:
        arms = json.load(f)["arms"]
    cfg = dict(arms[arm])
    cfg["seed"] = seed
    return cfg


def generate(model, prompt, n, temperature=0.8, seed=42):
    rng = np.random.default_rng(seed)
    s = model.init_state(1)
    out = bytearray(prompt.encode("utf-8", errors="replace"))
    logits = None
    for b in prompt.encode("utf-8", errors="replace")[:-1]:
        logits, s = model.step(int(b), s)
    for _ in range(n):
        logits, s = model.step(int(out[-1]), s)
        if temperature <= 0:
            nxt = int(np.argmax(logits))
        else:
            lg = logits.astype(np.float64) / temperature
            lg -= lg.max()
            p = np.exp(lg)
            p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
        out.append(nxt)
    return out.decode("utf-8", errors="replace")


if __name__ == "__main__":
    main()
