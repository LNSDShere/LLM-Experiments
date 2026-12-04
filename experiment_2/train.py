#!/usr/bin/env python3
"""Train the diagonal-SSM byte LM: truncated BPTT-64, batch 16, Adam lr 1e-3.
Saves checkpoints/model_final.npz + logs/train_log.csv. Then (unless --skip-probe)
continues training briefly on the long-range probe train corpus and saves
checkpoints/model_probe.npz + logs/train_log_probe.csv (probe has its own train/val split).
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
from model import Model, Adam

SOFT_STOP_S = 700.0  # wall-clock safety stop (hard cap 20 min in brief; we stop at ~11.5 min)


def log(line):
    print(line, flush=True)


def train_stream(model, opt, data, steps, batch, seq_len, seed, csv_path, start_step=0, soft_stop_s=SOFT_STOP_S):
    data = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    rng = np.random.default_rng(seed)
    N = len(data)
    T, B = seq_len, batch
    tokens_total = 0
    t0 = time.time()
    last_log = (0, 0.0)
    maxloss = None
    with open(csv_path, "w") as f:
        f.write("step,loss_nats_per_byte,tokens_per_sec,elapsed_s\n")
        for step in range(1, steps + 1):
            offs = rng.integers(0, N - T - 1, size=B)
            win = data[offs[:, None] + np.arange(T + 1)[None, :]].astype(np.int64)
            xb, tb = win[:, :-1], win[:, 1:]
            cache = model.forward_window(xb, model.init_state(B))
            loss = model.loss_and_softmax(cache, tb)
            grads = model.backward_window(cache, tb)
            opt.step(model.p, grads, clip=1.0)
            tokens_total += B * T
            elapsed = time.time() - t0
            if step % 50 == 0 or step == 1 or step == steps:
                tps = (tokens_total - last_log[1]) / max(1e-9, elapsed - last_log[0])
                f.write(f"{start_step+step},{loss:.5f},{tps:.0f},{elapsed:.1f}\n")
                log(f"step {start_step+step:5d}  loss {loss:.4f} nats/byte  "
                    f"window tok/s {tps:8.0f}  elapsed {elapsed:6.1f}s")
                last_log = (elapsed, tokens_total)
            if elapsed > soft_stop_s:
                log(f"soft wall-clock stop at step {start_step+step} after {elapsed:.1f}s")
                break
    elapsed = time.time() - t0
    return tokens_total, elapsed


def main():
    with open(os.path.join(HERE, "configs", "config.json")) as f:
        cfg = json.load(f)
    train_b, _, _ = EP.splits()
    probe_tr = open(EP.PROBE_TR, "rb").read()

    model = Model(d=cfg["d"], d_mix=cfg["d_mix"], n_layers=cfg["n_layers"],
                  seed=cfg["seed"], gamma_init=cfg["gamma_init"])
    log(f"params: {model.n_params():,}  weight bytes: {model.weight_bytes():,}  "
        f"state bytes: {model.state_nbytes()}")
    opt = Adam(model.p, lr=cfg["lr"])

    log(f"=== MAIN training on corpus train split ({len(train_b)} B) ===")
    toks, el = train_stream(model, opt, train_b, cfg["steps"], cfg["batch"], cfg["seq_len"],
                            cfg["seed"] + 1, os.path.join(HERE, "logs", "train_log.csv"))
    model.save(os.path.join(HERE, "checkpoints", "model_final.npz"))
    log(f"main training done: {toks:,} tokens in {el:.1f}s -> {toks/el:.0f} tok/s sustained")

    if "--skip-probe" not in sys.argv:
        log(f"=== PROBE continuation training on probe train split ({len(probe_tr)} B), "
            f"{cfg['probe_steps']} steps ===")
        opt2 = Adam(model.p, lr=cfg["lr"])
        ptoks, pel = train_stream(model, opt2, probe_tr, cfg["probe_steps"], cfg["batch"],
                                  cfg["seq_len"], cfg["seed"] + 2,
                                  os.path.join(HERE, "logs", "train_log_probe.csv"),
                                  start_step=cfg["steps"])
        model.save(os.path.join(HERE, "checkpoints", "model_probe.npz"))
        log(f"probe training done: {ptoks:,} tokens in {pel:.1f}s -> {ptoks/pel:.0f} tok/s sustained")

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    log(f"peak RSS: {rss/1024:.1f} MB")


if __name__ == "__main__":
    main()
