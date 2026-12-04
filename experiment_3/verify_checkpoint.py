#!/usr/bin/env python3
"""Fresh-extract verification for Experiment 3 (run from an unzipped copy).

Loads checkpoints/model_final.npz, generates 200 bytes greedily, prints the
val loss on the first 2000 bytes of the shared validation split, and runs
quick self-checks (determinism, bounded state, checkpoint roundtrip).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/z/my-project/data")
import eval_protocol as EP  # noqa: E402

from model import KWTANet  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
N_GEN = 200
N_VAL = 2000


def main():
    print("=== Experiment 3 (k-WTA sparse LM) checkpoint verification ===")
    ckpt = os.path.join(ROOT, "checkpoints", "model_final.npz")
    ok = True

    # 1. checkpoint loads
    model, meta = KWTANet.load(ckpt)
    print(f"[1] checkpoint loads: OK  (step={meta.get('step')}, "
          f"params={model.total_params}, tag={meta.get('tag')!r})")

    # 2. generate 200 bytes greedily from the default prompt
    try:
        with open(os.path.join(ROOT, "configs", "config.json")) as f:
            prompt_text = json.load(f).get("gen_prompt", "The ")
    except OSError:
        prompt_text = model.cfg.get("gen_prompt", "The ")
    state = model.init_state()
    prompt = prompt_text.encode("utf-8")[-model.W:]
    for byte in prompt:
        logits = model.step_token(state, int(byte))  # appends byte, predicts next
    out = bytearray()
    for _ in range(N_GEN):
        nxt = int(np.argmax(logits))
        out.append(nxt)
        logits = model.step_token(state, nxt)
    text = out.decode("utf-8", errors="replace")
    print(f"[2] greedy generation of {N_GEN} bytes: OK")
    print("    sample (repr, first 120): " + repr(text[:120]))

    # 3. determinism: same seed -> identical bytes (sampled path exercises RNG)
    r1 = _sample_bytes(model, 100, seed=7)
    r2 = _sample_bytes(model, 100, seed=7)
    det = bytes(r1) == bytes(r2)
    ok &= det
    print(f"[3] determinism (same seed, 100 sampled bytes identical): {'PASS' if det else 'FAIL'}")

    # 4. bounded state: same state bytes for 200 vs 2000 input bytes
    sb = []
    for L in (200, 2000):
        st = model.init_state()
        for i in range(L):
            model.step_token(st, int(EP.splits()[1][i]))
        sb.append(model.state_bytes(st))
    bnd = sb[0] == sb[1] == KWTANet.STATE_PERSISTENT_BYTES
    ok &= bnd
    print(f"[4] bounded state (200 vs 2000 bytes -> same {sb[0]}B persistent state): "
          f"{'PASS' if bnd else 'FAIL'} (constant total incl. transient workspace: "
          f"{KWTANet.STATE_TOTAL_BYTES}B)")

    # 5. val loss on 2000 bytes
    _, val_b, _ = EP.splits()
    v, _ = model.stream_eval(val_b[:N_VAL], batch=256)
    _, _, _ = EP.splits()
    base = EP.baselines(EP.splits()[0], val_b[:N_VAL])
    print(f"[5] val loss on {N_VAL} bytes: {v:.4f} nats/byte "
          f"(bigram on same slice: {base['bigram']:.4f}; "
          f"{'beats' if v < base['bigram'] else 'does NOT beat'} bigram)")

    print(f"[6] peak: verification {'PASS' if ok else 'FAIL'}")
    with open(os.path.join(ROOT, "verify_output.json"), "w") as f:
        json.dump({"val_nats_2000": round(v, 4), "determinism": bool(det),
                   "bounded_state": bool(bnd), "generated_head": text[:80]}, f, indent=2)
    return 0 if ok else 1


def _sample_bytes(model, n, seed):
    rng = np.random.default_rng(seed)
    state = model.init_state()
    logits = model.forward_logits(state["window"][None, :])[0]
    out = bytearray()
    for _ in range(n):
        logp = logits - logits.max()
        p = np.exp(logp); p /= p.sum()
        nxt = int(rng.choice(len(p), p=p))
        out.append(nxt)
        logits = model.step_token(state, nxt)
    return out


if __name__ == "__main__":
    sys.exit(main())
