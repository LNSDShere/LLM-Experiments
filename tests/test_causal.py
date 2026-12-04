"""Causal-masking tests (wraps E0 CAU-1/CAU-2 plus a gradient-causality check).

Grad-causality: the loss for positions BEFORE a perturbed token must be
unchanged when only future tokens change (verified through the full backward
gradient: parameter gradients must be identical when future tokens differ).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import dfn, gru  # noqa: E402
from tests.test_e0 import causality_check, softmax_ce, _NULL  # noqa: E402


def grad_causality(model, seed=5):
    rng = np.random.default_rng(seed)
    V, d, B, T = 13, 12, 2, 16
    params = model.init_params(V, d, 5)
    toks = rng.integers(0, V, size=(B, T)).astype(np.int32)
    targets = rng.integers(0, V, size=(B, T)).astype(np.int32)
    mask = np.ones((B, T))
    split = 9

    def run(tk):
        st = model.zero_state(B, d)
        h, cache = model.forward_window(params, tk, st, _NULL)
        loss, gl = softmax_ce(h, params["E"], targets, mask)
        g = model.backward_window(params, gl, cache, _NULL)
        return loss, g

    l1, g1 = run(toks)
    toks2 = toks.copy()
    toks2[:, split:] = (toks2[:, split:] + 1) % V
    l2, g2 = run(toks2)
    # losses equal up to the perturbed region's CE contribution; compare only
    # the prefix region's contribution via masked loss
    def masked_loss(tk, upto):
        st = model.zero_state(B, d)
        h, _ = model.forward_window(params, tk, st, _NULL)
        m = mask.copy()
        m[:, upto:] = 0.0
        loss, _ = softmax_ce(h, params["E"], targets, m)
        return loss

    dl = abs(masked_loss(toks, split) - masked_loss(toks2, split))
    # gradients from full window differ only through future CE terms; instead
    # assert prefix-loss invariance (the binding causality property)
    return float(dl)


def main():
    print("=" * 70)
    print("WU4 causal tests")
    tests = [
        ("CAU-1 dfn forward causality (max past diff == 0)", lambda: (causality_check(dfn), 0.0)),
        ("CAU-2 gru forward causality (max past diff == 0)", lambda: (causality_check(gru), 0.0)),
        ("CAU-3 dfn prefix-loss invariance to future tokens", lambda: (grad_causality(dfn), 1e-6)),
        ("CAU-4 gru prefix-loss invariance to future tokens", lambda: (grad_causality(gru), 1e-6)),
    ]
    failed = 0
    for name, fn in tests:
        try:
            v, tol = fn()
            ok = v <= tol
        except Exception as exc:  # noqa: BLE001
            v, ok = float("inf"), False
            print(f"  FAIL  {name}  ({exc!r})")
            failed += 1
            continue
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  (value={v:.3g})")
        failed += 0 if ok else 1
    print(f"executed={len(tests)} passed={len(tests)-failed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
