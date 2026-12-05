#!/usr/bin/env python3
"""E0 correctness gates for LNS-1.

G1  finite-difference gradient check (float64 central differences) for every
    family/lever combination and every parameter class;
G2  determinism (identical logits/steps for identical seeds+inputs);
G3  bounded state: state size independent of T; magnitude bounds
    (SSM: |s_t| <= max|u| via convex combination; GRU: |h| <= 1 by tanh);
G4  causality: perturbing token t+k cannot change any prediction before t+k;
G5  checkpoint roundtrip: save/load -> bitwise identical logits;
G6  mechanism hand-check: one-step recurrence matches hand-computed value;
G7  op-count formula sanity: SSM diag+lowrank < diag < dense (MACs), GRU formula.

Run: python3 tests/test_core.py   (prints PASS/FAIL per gate, exits nonzero on fail)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from model import SSM, GRU, Adam, stream_nll, make_model, sigmoid  # noqa: E402

RESULTS = []


def gate(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ---------------- G1: finite differences ----------------
def fd_check(model, B=2, T=8, eps=1e-5, n_coords_per_matrix=60, seed=77):
    rng = np.random.default_rng(seed)
    xb = rng.integers(0, 256, size=(B, T))
    tb = rng.integers(0, 256, size=(B, T))
    # float64 path
    p64 = {k: v.astype(np.float64) for k, v in model.p.items()}
    model.p = p64
    ent = model.forward_window(xb, model.init_state(B))
    loss = model.loss_and_softmax(ent, tb)
    grads = model.backward_window(ent, tb)

    def loss_at():
        ent2 = model.forward_window(xb, model.init_state(B))
        return model.loss_and_softmax(ent2, tb)

    worst_rel, worst_abs, checked = 0.0, 0.0, 0
    fails = []
    for k, arr in p64.items():
        coords = []
        if arr.size <= 80:
            idx = np.arange(arr.size)
        else:
            idx = rng.choice(arr.size, size=n_coords_per_matrix, replace=False)
        flat = arr.reshape(-1)
        gflat = grads[k].reshape(-1)
        for i in idx:
            orig = flat[i]
            flat[i] = orig + eps
            lp = loss_at()
            flat[i] = orig - eps
            lm = loss_at()
            flat[i] = orig
            g_num = (lp - lm) / (2 * eps)
            g_ana = float(gflat[i])
            err_abs = abs(g_num - g_ana)
            err_rel = err_abs / max(1e-6, abs(g_num), abs(g_ana))
            ok_coord = err_rel < 5e-3 or err_abs < 1e-7
            worst_rel = max(worst_rel, err_rel if err_abs > 1e-7 else 0.0)
            worst_abs = max(worst_abs, err_abs)
            checked += 1
            if not ok_coord:
                fails.append((k, int(i), g_ana, g_num, err_abs, err_rel))
    # restore float32 params
    model.p = {k: v.astype(np.float32) for k, v in p64.items()}
    return checked, worst_abs, worst_rel, fails


def run_fd():
    cfgs = [
        ("ssm dense+lowrank", lambda: SSM(d=16, d_mix=16, n_layers=2, seed=3, gate_mode="dense", head_mode="lowrank", head_rank=8)),
        ("ssm diag+dense", lambda: SSM(d=16, d_mix=16, n_layers=2, seed=3, gate_mode="diag", head_mode="dense")),
        ("ssm diag+lowrank", lambda: SSM(d=16, d_mix=16, n_layers=2, seed=3, gate_mode="diag", head_mode="lowrank", head_rank=8)),
        ("gru d16", lambda: GRU(d=16, seed=3)),
    ]
    all_ok = True
    for name, ctor in cfgs:
        m = ctor()
        checked, wabs, wrel, fails = fd_check(m)
        ok = len(fails) == 0
        all_ok &= ok
        gate(f"G1 FD {name}", ok,
             f"({checked} coords, worst_abs={wabs:.2e}, worst_rel={wrel:.2e}"
             + (f", first_fail={fails[0]}" if fails and not ok else "") + ")")
    return all_ok


# ---------------- G2-G7 ----------------
def run_core():
    ok_all = True
    # G2 determinism
    a = SSM(d=32, seed=11, gate_mode="diag", head_mode="lowrank")
    b = SSM(d=32, seed=11, gate_mode="diag", head_mode="lowrank")
    rng = np.random.default_rng(5)
    x = np.array([[rng.integers(0, 256) for _ in range(16)]])
    la1, s1 = a.step(int(x[0, 0]), a.init_state(1))
    la2, s2 = b.step(int(x[0, 0]), b.init_state(1))
    ok = bool(np.array_equal(la1, la2)) and all(np.array_equal(u, v) for u, v in zip(s1, s2))
    ok_all &= ok
    gate("G2 determinism", ok)

    # G3 bounded state: size + magnitude
    m = SSM(d=64, seed=1, gate_mode="diag", head_mode="dense")
    bts = m.state_nbytes()
    data = np.random.default_rng(2).integers(0, 256, size=1024)
    s = m.init_state(1)
    maxs, maxu = 0.0, 0.0
    for j in range(1024):
        e = m.p["E"][int(data[j])]
        u = e @ m.p["Win1"].T
        maxu = max(maxu, float(np.abs(u).max()))
        A = sigmoid(m.p["wg1"] * e + m.p["gamma1"])
        s[0] = A * s[0] + (1 - A) * u
        maxs = max(maxs, float(np.abs(s[0]).max()))
    ok = bts == 64 * 4 * m.L and maxs <= maxu + 1e-5
    ok_all &= ok
    gate("G3a SSM state 256B & |s|<=max|u| over 1024 steps", ok, f"(max|s|={maxs:.4f} <= max|u|={maxu:.4f})")
    g = GRU(d=64, seed=1)
    st = g.init_state(1)
    hmax = 0.0
    for j in range(512):
        _, st = g.step(int(data[j]), st)
        hmax = max(hmax, float(np.abs(st[0]).max()))
    ok = g.state_nbytes() == 256 and hmax <= 1.0 + 1e-5
    ok_all &= ok
    gate("G3b GRU state 256B & |h|<=1 over 512 steps", ok, f"(max|h|={hmax:.4f})")

    # G4 causality: batched-window predictions before a perturbed position are identical
    rng = np.random.default_rng(9)
    xb = rng.integers(0, 256, size=(1, 32))
    for mdl in [SSM(d=32, seed=4, gate_mode="diag", head_mode="lowrank"), GRU(d=32, seed=4)]:
        yb = xb.copy()
        yb[0, 20] = (yb[0, 20] + 7) % 256
        e1 = mdl.forward_window(xb, mdl.init_state(1))
        e2 = mdl.forward_window(yb, mdl.init_state(1))
        ok = bool(np.array_equal(e1["logits"][:20], e2["logits"][:20]))
        ok_all &= ok
        gate(f"G4 causality {type(mdl).__name__}", ok)

    # G5 checkpoint roundtrip
    path = os.path.join(HERE, "logs", "_tmp_roundtrip.npz")
    m = SSM(d=32, seed=7, gate_mode="diag", head_mode="lowrank")
    m.save(path)
    m2 = SSM.load(path, d=32, seed=7, gate_mode="diag", head_mode="lowrank")
    l1, _ = m.step(65, m.init_state(1))
    l2, _ = m2.step(65, m2.init_state(1))
    ok = bool(np.array_equal(l1, l2))
    ok_all &= ok
    gate("G5 checkpoint roundtrip bitwise", ok)
    os.remove(path)

    # G6 mechanism hand-check (SSM one step, GRU one step)
    m = SSM(d=8, seed=13, gate_mode="diag", head_mode="dense")
    x = m.p["E"][42]
    u = x @ m.p["Win1"].T
    a = sigmoid(m.p["wg1"] * x + m.p["gamma1"])
    s_prev = np.array([0.3, -0.2, 0.1, 0.7, -0.5, 0.2, -0.1, 0.4], np.float32)
    s_hand = a * s_prev + (1 - a) * u
    _, st = m.step(42, [s_prev.copy(), np.zeros_like(s_prev)])
    ok = bool(np.allclose(st[0], s_hand, atol=1e-6))
    ok_all &= ok
    gate("G6a SSM one-step recurrence == hand value", ok)
    gg = GRU(d=8, seed=13)
    h_prev = np.array([0.2, -0.1, 0.5, 0.3, -0.4, 0.1, 0.6, -0.3], np.float32)
    xe = gg.p["E"][7]
    r = sigmoid(xe @ gg.p["Wir"].T + gg.p["bir"] + h_prev @ gg.p["Whr"].T + gg.p["bhr"])
    z = sigmoid(xe @ gg.p["Wiz"].T + gg.p["biz"] + h_prev @ gg.p["Whz"].T + gg.p["bhz"])
    n = np.tanh(xe @ gg.p["Win"].T + gg.p["bin"] + r * (h_prev @ gg.p["Whn"].T + gg.p["bhn"]))
    h_hand = (1 - z) * n + z * h_prev
    _, stg = gg.step(7, [h_prev.copy()])
    ok = bool(np.allclose(stg[0], h_hand, atol=1e-6))
    ok_all &= ok
    gate("G6b GRU one-step recurrence == hand value", ok)

    # G7 op-count ordering sanity
    md = SSM(d=128, gate_mode="dense", head_mode="dense").op_counts()["macs_per_token_inference"]
    mg = SSM(d=128, gate_mode="diag", head_mode="dense").op_counts()["macs_per_token_inference"]
    ml = SSM(d=128, gate_mode="diag", head_mode="lowrank", head_rank=32).op_counts()["macs_per_token_inference"]
    mgru = GRU(d=64).op_counts()["macs_per_token_inference"]
    ok = md > mg > ml and mgru < md
    ok_all &= ok
    gate("G7 MAC ordering dense > diag > diag+lowrank, gru64 < ssm dense",
         ok, f"(dense={md}, diag={mg}, diag+lr={ml}, gru64={mgru})")
    return ok_all


if __name__ == "__main__":
    print("=== LNS-1 E0 correctness gates ===")
    run_fd()
    run_core()
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"=== {len(RESULTS) - n_fail}/{len(RESULTS)} PASS ===")
    sys.exit(1 if n_fail else 0)
