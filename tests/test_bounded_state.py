"""Bounded-state tests (state size constant in t; long-stream stability)."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import dfn, gru  # noqa: E402


def bounded_stream(model, params, V, d, steps=40, T=64, B=2, seed=3):
    rng = np.random.default_rng(seed)
    state = model.zero_state(B, d)
    shapes = []
    maxima = []
    for _ in range(steps):
        toks = rng.integers(0, V, size=(B, T)).astype(np.int32)
        _, cache = model.forward_window(params, toks, state, _NULLOPS)
        state = _extract(cache)
        shapes.append(tuple(state[k].shape for k in sorted(state)))
        maxima.append(max(float(np.max(np.abs(v))) for v in state.values()))
    return shapes, maxima


def _extract(cache):
    if "S_list" in cache:
        return {"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
    return {"h": cache["h_list"][-1]}


class _NullOps:
    enabled = False

    def add(self, **kw):
        pass


_NULLOPS = _NullOps()


def main():
    print("=" * 70)
    print("WU4 bounded-state tests")
    tests = []
    for arch_name, mod, d in (("dfn", dfn, 64), ("gru", gru, 64)):
        params = mod.init_params(21, d, 2)
        tests.append((
            f"BST-{arch_name}: state shapes constant over 40 carried windows (d={d})",
            lambda m=mod, p=params, dd=d: _check(m, p, dd)))
    tests.append(("BST-size: dfn state = d^2+d scalars, gru = d",
                  lambda: (0.0 if (dfn.state_size(64) == 64 * 64 + 64 and
                                   gru.state_size(64) == 64) else 1.0, 0.0)))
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


def _check(model, params, d):
    shapes, maxima = bounded_stream(model, params, V=21, d=d, steps=40)
    same = all(s == shapes[0] for s in shapes)
    finite = all(np.isfinite(m) for m in maxima)
    return (0.0 if (same and finite) else 1.0), 0.0


if __name__ == "__main__":
    sys.exit(main())
