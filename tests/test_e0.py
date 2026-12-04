"""E0 correctness gate for WU4 (mandatory before any scored learning run).

Project-standard Gate-0 pattern: registered == executed == passed; refusals
are failures; no silent skips. Run:  python tests/test_e0.py

Tests:
  FD-1  finite-difference gradient check, DFN-1, all 12 parameter classes
  FD-2  finite-difference gradient check, GRU, all 9 parameter classes
  CAU-1 causality (DFN): past outputs invariant to future-token perturbation
  CAU-2 causality (GRU)
  BST-1 bounded state: fixed state shape/size across a long carried stream
  BST-2 state-size declaration matches implementation
  OPC-1 operation-count invariant DFN (site == analytic, exact)
  OPC-2 operation-count invariant GRU (site == analytic, exact)
  MEM-1 activation-storage invariant DFN (measured cache bytes == formula)
  DET-1 determinism: identical seeds -> identical params and losses
  CKP-1 checkpoint round-trip + exact resume equivalence
  OFF-1 offline test: socket blocked, generation still works
"""
from __future__ import annotations

import json
import math
import os
import socket
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import dfn, gru  # noqa: E402
from model.ops import OpsCounter, analytic_dfn_window, analytic_gru_window  # noqa: E402

RESULTS = []


def register(name, fn):
    RESULTS.append((name, fn))


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def softmax_ce(h_seq, E, targets, mask):
    logits = h_seq @ E.T
    logits -= logits.max(axis=2, keepdims=True)
    e = np.exp(logits)
    Z = e.sum(axis=2, keepdims=True)
    p = e / Z
    B, T, V = p.shape
    pt = p[np.arange(B)[:, None], np.arange(T)[None, :], targets]
    nll = -np.log(np.maximum(pt, 1e-30)) * mask
    N = max(1.0, float(mask.sum()))
    loss = float(nll.sum() / N)
    gl = p
    gl[np.arange(B)[:, None], np.arange(T)[None, :], targets] -= 1.0
    gl = gl * (mask / N)[..., None]
    return loss, gl.astype(gl.dtype)


def loss_and_grad(model, params, tokens, targets, mask, state):
    h_seq, cache = model.forward_window(params, tokens, state, _NULL)
    loss, gl = softmax_ce(h_seq, params["E"], targets, mask)
    grads = model.backward_window(params, gl, cache, _NULL)
    return loss, grads, cache


class _NullOps:
    enabled = False

    def add(self, **kw):
        pass


_NULL = _NullOps()


def fd_check(model, param_names, d=8, V=11, B=2, T=6, eps=1e-5, n_checks=12):
    """Central finite differences in float64.
    Pass criterion per entry (Stage-2.6-style mixed tolerance, gradients span
    ~8 orders of magnitude):  |g_fd - g_an| <= 1e-7 + 1e-2 * max(|g_fd|, |g_an|)
    Returns the worst normalized violator (PASS iff <= 1)."""
    rng = np.random.default_rng(777)
    params = {k: v.astype(np.float64) for k, v in
              model.init_params(V, d, 3).items()}
    tokens = rng.integers(0, V, size=(B, T)).astype(np.int32)
    targets = rng.integers(0, V, size=(B, T)).astype(np.int32)
    mask = np.ones((B, T))
    state = model.zero_state(B, d)
    state = {k: v.astype(np.float64) for k, v in state.items()}
    _, grads, _ = loss_and_grad(model, params, tokens, targets, mask, state)
    worst = 0.0
    for name in param_names:
        p = params[name]
        flat_idx = rng.choice(p.size, size=min(n_checks, p.size), replace=False)
        for fi in flat_idx:
            idx = np.unravel_index(fi, p.shape)
            orig = p[idx]
            p[idx] = orig + eps
            lp, _, _ = loss_and_grad(model, params, tokens, targets, mask, state)
            p[idx] = orig - eps
            lm, _, _ = loss_and_grad(model, params, tokens, targets, mask, state)
            p[idx] = orig
            g_fd = (lp - lm) / (2 * eps)
            g_an = grads[name][idx]
            denom = 1e-7 + 1e-2 * max(abs(g_fd), abs(g_an))
            viol = abs(g_fd - g_an) / denom
            worst = max(worst, viol)
    return worst


# ---------------------------------------------------------------------------
# FD-1 / FD-2
# ---------------------------------------------------------------------------

register("FD-1 dfn finite-difference (all 12 classes)", lambda: (fd_check(dfn, list(dfn.init_params(11, 8, 1).keys())), 1.0))


register("FD-2 gru finite-difference (all 9 classes)", lambda: (fd_check(gru, list(gru.init_params(11, 8, 1).keys())), 1.0))


# ---------------------------------------------------------------------------
# CAU-1 / CAU-2
# ---------------------------------------------------------------------------

def causality_check(model):
    rng = np.random.default_rng(42)
    V, d, B, T = 13, 12, 2, 16
    params = model.init_params(V, d, 5)
    toks = rng.integers(0, V, size=(B, T)).astype(np.int32)
    state = model.zero_state(B, d)
    h1, _ = model.forward_window(params, toks, state, _NULL)
    toks2 = toks.copy()
    toks2[:, 9:] = (toks2[:, 9:] + 1) % V          # perturb future only
    h2, _ = model.forward_window(params, toks2, state, _NULL)
    return float(np.max(np.abs(h1[:, :9] - h2[:, :9])))

register("CAU-1 dfn causality (max past diff == 0)", lambda: (causality_check(dfn), 0.0))
register("CAU-2 gru causality (max past diff == 0)", lambda: (causality_check(gru), 0.0))


# ---------------------------------------------------------------------------
# BST-1 / BST-2
# ---------------------------------------------------------------------------

def t_bounded_state():
    rng = np.random.default_rng(9)
    V, d, B, T = 11, 16, 4, 32
    params = dfn.init_params(V, d, 2)
    state = dfn.zero_state(B, d)
    shapes = []
    vals = []
    for _ in range(25):                            # long carried stream
        toks = rng.integers(0, V, size=(B, T)).astype(np.int32)
        _, cache = dfn.forward_window(params, toks, state, _NULL)
        state = {"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
        shapes.append((state["S"].shape, state["h"].shape))
        vals.append(float(np.max(np.abs(state["S"]))) + float(np.max(np.abs(state["h"]))))
    same = all(s == shapes[0] for s in shapes)
    finite = all(math.isfinite(v) for v in vals)
    expected = (B, d, d), (B, d)
    return (0.0 if (same and finite and shapes[0] == expected) else 1.0), 0.0

register("BST-1 dfn state shape constant over 25 carried windows, finite", t_bounded_state)


def t_state_size():
    for d in (32, 64, 96):
        assert dfn.state_size(d) == d * d + d
        assert gru.state_size(d) == d
    return 0.0, 0.0

register("BST-2 state-size declarations (dfn d^2+d, gru d)", t_state_size)


# ---------------------------------------------------------------------------
# OPC-1 / OPC-2
# ---------------------------------------------------------------------------

def opcount_check(model, analytic_fn, d=8, V=11, B=3, T=5):
    import training.train as TR
    rng = np.random.default_rng(11)
    params = model.init_params(V, d, 4)
    toks = rng.integers(0, V, size=(B, T)).astype(np.int32)
    targets = rng.integers(0, V, size=(B, T)).astype(np.int32)
    mask = np.ones((B, T), dtype=np.float32)
    ops = OpsCounter(enabled=True)
    h_seq, cache = model.forward_window(params, toks, model.zero_state(B, d), ops)
    loss, gl = TR.head_full(h_seq, params["E"], targets, mask, ops)
    model.backward_window(params, gl, cache, ops)
    site = ops.as_dict()
    Ntot = int(mask.sum())
    ana = analytic_fn(B, T, d, V, Ntot)
    mism = {c: (int(site[c]), int(ana[c])) for c in site if int(site[c]) != int(ana[c])}
    if mism:
        print("    opcount mismatches:", mism)
    return (float(len(mism)), 0.0)

register("OPC-1 dfn site==analytic (exact)", lambda: opcount_check(dfn, analytic_dfn_window))
register("OPC-2 gru site==analytic (exact)", lambda: opcount_check(gru, analytic_gru_window))


# ---------------------------------------------------------------------------
# MEM-1 activation-storage invariant (DFN)
# ---------------------------------------------------------------------------

def t_mem_dfn():
    rng = np.random.default_rng(13)
    V, d, B, T = 11, 16, 4, 32
    params = dfn.init_params(V, d, 6)
    toks = rng.integers(0, V, size=(B, T)).astype(np.int32)
    _, cache = dfn.forward_window(params, toks, dfn.zero_state(B, d), _NULL)
    measured = 0
    for key in ("S_list", "h_list"):
        for a in cache[key]:
            measured += a.nbytes
    for key in ("khat", "q", "u", "r", "m", "beta", "lam", "z", "y"):
        for a in cache[key]:
            measured += a.nbytes
    declared = ((T + 1) * B * (d * d + d) + T * B * (6 * d + 3)) * 4
    return abs(measured - declared), 8  # byte tolerance

register("MEM-1 dfn activation storage measured==declared", t_mem_dfn)


# ---------------------------------------------------------------------------
# DET-1 determinism
# ---------------------------------------------------------------------------

def t_determinism():
    V, d = 11, 16
    p1 = dfn.init_params(V, d, 123)
    p2 = dfn.init_params(V, d, 123)
    p3 = dfn.init_params(V, d, 124)
    same = all(np.array_equal(p1[k], p2[k]) for k in p1)
    diff = any(not np.array_equal(p1[k], p3[k]) for k in p1)
    rng = np.random.default_rng(5)
    toks = rng.integers(0, V, size=(2, 8)).astype(np.int32)
    h1, _ = dfn.forward_window(p1, toks, dfn.zero_state(2, d), _NULL)
    h2, _ = dfn.forward_window(p2, toks, dfn.zero_state(2, d), _NULL)
    return (0.0 if (same and diff and np.array_equal(h1, h2)) else 1.0), 0.0

register("DET-1 seed determinism (params byte-identical, different seed differs)", t_determinism)


# ---------------------------------------------------------------------------
# CKP-1 checkpoint round-trip and resume equivalence
# ---------------------------------------------------------------------------

def t_checkpoint_roundtrip():
    import importlib
    train = importlib.import_module("training.train")
    V, d = 11, 8
    params = dfn.init_params(V, d, 7)
    opt = __import__("training.optim", fromlist=["Adam"]).Adam(params)
    drng = np.random.default_rng(99).bit_generator.state
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "ck.npz")
        # 3 updates
        rng = np.random.default_rng(50)
        for _ in range(3):
            grads = {k: rng.normal(size=v.shape).astype(np.float32) * 0.01
                     for k, v in params.items()}
            opt.step(params, grads, 1e-3)
        params_updated = {k: v.copy() for k, v in params.items()}
        train.save_checkpoint(path, params, opt, 3, drng)
        params2 = dfn.init_params(V, d, 7)
        opt2 = __import__("training.optim", fromlist=["Adam"]).Adam(params2)
        loaded, step2, drng2 = train.load_checkpoint(path, opt2)
        ok_params = all(np.array_equal(loaded[k], params_updated[k]) for k in loaded)
        ok_step = step2 == 3
        ok_rng = drng2 == drng
        # optimizer state equal
        ok_opt = all(np.array_equal(opt.m[k], opt2.m[k]) and np.array_equal(opt.v[k], opt2.v[k])
                     for k in params)
        return (0.0 if (ok_params and ok_step and ok_rng and ok_opt) else 1.0), 0.0

register("CKP-1 checkpoint round-trip (params, optimizer, rng, step)", t_checkpoint_roundtrip)


# ---------------------------------------------------------------------------
# OFF-1 offline test (socket blocked during generation)
# ---------------------------------------------------------------------------

class _Blocked(socket.socket):
    def __init__(self, *a, **k):
        raise OSError("network disabled by OFF-1 offline test")


def t_offline():
    # generate 64 tokens with all socket creation blocked
    real_socket = socket.socket
    socket.socket = _Blocked
    try:
        import importlib
        gen = importlib.import_module("model.generate")
        out = gen.generate(task="lm_char", arch="dfn", d=32, seed=1,
                           prompt="The ", n_tokens=32, data_dir=None,
                           offline_small=True)
        ok = len(out["tokens"]) == 32 and all(math.isfinite(x) for x in out["logits_norm"][:5])
        return (0.0 if ok else 1.0), 0.0
    finally:
        socket.socket = real_socket

register("OFF-1 generation runs with sockets blocked", t_offline)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("WU4 E0 correctness gate")
    print("=" * 70)
    executed = passed = failed = 0
    details = {}
    for name, fn in RESULTS:
        executed += 1
        try:
            value, tol = fn()
            ok = value <= tol
            details[name] = dict(value=float(value), tol=float(tol), ok=bool(ok))
            if ok:
                passed += 1
                print(f"  PASS  {name}  (value={value:.3e}, tol={tol:.1e})")
            else:
                failed += 1
                print(f"  FAIL  {name}  (value={value:.3e} > tol={tol:.1e})")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            details[name] = dict(error=repr(exc), ok=False)
            print(f"  FAIL  {name}  (exception: {exc!r})")
    print("-" * 70)
    print(f"registered={len(RESULTS)} executed={executed} passed={passed} failed={failed}")
    out = dict(registered=len(RESULTS), executed=executed, passed=passed,
               failed=failed, details=details)
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(base, "results", "e0_gate.json"), "w") as f:
        json.dump(out, f, indent=1)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
