#!/usr/bin/env python3
"""WU6 test gate — the SAME correctness bar LNS-1 was held to (tests/test_core.py):
finite-difference gradient check in float64 (worst_abs target < 1e-8), causality of
the KV-cache decode path (streaming step == window forward at every position), and
mask causality (changing a future byte must not affect earlier logits).

Run: python3 tests/test_grad.py   ->  prints PASS/FAIL lines, exit 1 on any FAIL.
"""
import sys
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from transformer import TransformerLM, softmax_xent  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def fd_grad_check():
    rng = np.random.default_rng(7)
    m = TransformerLM(d=32, n_head=4, ff=24, n_ctx=8, seed=3)
    p64 = {k: v.astype(np.float64) for k, v in m.p.items()}
    m.p = p64
    m.pos = m.pos.astype(np.float64)
    B, T = 2, 8
    xb = rng.integers(0, 256, (B, T))
    tb = rng.integers(0, 256, (B, T))

    def loss():
        ent = m.forward_window(xb)
        return m.loss_and_softmax(ent, tb)

    ent = m.forward_window(xb)
    m.loss_and_softmax(ent, tb)
    grads = m.backward_window(ent, tb)

    h = 1e-6
    worst = 0.0
    worst_k = None
    for k in m.names:
        arr = m.p[k]
        n_coords = min(12, arr.size)
        for idx in [rng.integers(0, arr.size) for _ in range(n_coords)]:
            idx = tuple(np.unravel_index(idx, arr.shape)) if arr.ndim > 1 else (int(idx),)
            orig = arr[idx]
            arr[idx] = orig + h; lp = loss()
            arr[idx] = orig - h; lm_ = loss()
            arr[idx] = orig
            fd = (lp - lm_) / (2 * h)
            err = abs(fd - grads[k][idx])
            if err > worst:
                worst, worst_k = err, f"{k}{idx}"
    check("fd_gradient_check", worst < 1e-8, f"worst_abs={worst:.3e} at {worst_k} (h={h})")


def causality_stream_vs_window():
    rng = np.random.default_rng(11)
    m = TransformerLM(d=32, n_head=4, ff=24, n_ctx=8, seed=5)
    seq = rng.integers(0, 256, 12)
    # window forward
    ent = m.forward_window(seq[None, :8])
    win_logits = ent["logits"]                          # (8,V): row i = position i
    # streaming decode with KV cache
    s = m.init_state(1)
    stream_logits = []
    for b in seq[:10]:
        logits, s = m.step(int(b), s)
        stream_logits.append(logits.copy())
    ok = all(float(np.abs(stream_logits[i] - win_logits[i]).max()) < 2e-5 for i in range(8))
    worst = max(float(np.abs(stream_logits[i] - win_logits[i]).max()) for i in range(8))
    check("kv_stream_matches_window", ok, f"worst logit diff={worst:.2e} over 8 positions")


def mask_causality():
    rng = np.random.default_rng(13)
    m = TransformerLM(d=32, n_head=4, ff=24, n_ctx=8, seed=5)
    xb1 = rng.integers(0, 256, (1, 8))
    xb2 = xb1.copy(); xb2[0, 5] = (xb2[0, 5] + 37) % 256
    l1 = m.forward_window(xb1)["logits"]
    l2 = m.forward_window(xb2)["logits"]
    before_same = float(np.abs(l1[:5] - l2[:5]).max())
    after_diff = float(np.abs(l1[5:] - l2[5:]).max())
    check("causal_mask", before_same < 1e-9 and after_diff > 1e-6,
          f"max diff pre-change={before_same:.2e}, post-change={after_diff:.2e}")


def determinism():
    m = TransformerLM(seed=9)
    s = m.init_state(1)
    out1 = [int(np.argmax(m.step(b, s)[0])) for b in b"hello world"]
    s = m.init_state(1)
    out2 = [int(np.argmax(m.step(b, s)[0])) for b in b"hello world"]
    check("determinism", out1 == out2, "")


if __name__ == "__main__":
    fd_grad_check()
    causality_stream_vs_window()
    mask_causality()
    determinism()
    n = len(FAILURES)
    print(f"\n{4 - n}/4 passed" + ("" if n == 0 else f"  FAILURES: {FAILURES}"))
    sys.exit(1 if n else 0)
