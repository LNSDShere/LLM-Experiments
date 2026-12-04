"""Reproducibility tests: seed determinism of parameters AND of a full
mini-training run (bit-identical final parameters for identical seed)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import dfn  # noqa: E402


def mini_run(seed, out_dir):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(out_dir, f"rep_{seed}.json")
    ck = os.path.join(out_dir, f"rep_{seed}.npz")
    lg = os.path.join(out_dir, f"rep_{seed}.jsonl")
    r = subprocess.run([sys.executable, os.path.join(base, "training", "train.py"),
                        "--task", "markov", "--arch", "dfn", "--d", "16",
                        "--seed", str(seed), "--tokens", "51200",
                        "--markov-k", "2", "--markov-train-tokens", "51200",
                        "--eval-every", "25", "--ckpt-path", ck, "--out", out,
                        "--log-path", lg],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-1200:]
    z = np.load(ck)
    return {k: z[k] for k in z.files if k.startswith("p_")}


def main():
    print("=" * 70)
    print("WU4 reproducibility tests")
    tests = []
    # 1) init determinism
    p1 = dfn.init_params(11, 16, 42)
    p2 = dfn.init_params(11, 16, 42)
    same = all(np.array_equal(p1[k], p2[k]) for k in p1)
    tests.append(("REP-1 init byte-identical for equal seed",
                  lambda: (0.0 if same else 1.0, 0.0)))
    # 2) full mini-training determinism (same seed twice)
    with tempfile.TemporaryDirectory() as td:
        a = mini_run(123, td)
        b = mini_run(123, td)
        same_run = all(np.array_equal(a[k], b[k]) for k in a)
        tests.append(("REP-2 identical-seed mini-run byte-identical final params",
                      lambda: (0.0 if same_run else 1.0, 0.0)))
        c = mini_run(124, td)
        diff = any(not np.array_equal(a[k], c[k]) for k in a)
        tests.append(("REP-3 different seed differs",
                      lambda: (0.0 if diff else 1.0, 0.0)))
    failed = 0
    for name, fn in tests:
        v, tol = fn()
        ok = v <= tol
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        failed += 0 if ok else 1
    print(f"executed={len(tests)} passed={len(tests)-failed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
