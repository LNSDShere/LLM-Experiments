"""experiment_2_lowrank_certified | P2_LOWRANK | round 05_io_thin_waist.
Prototype: "Low-Rank + Certified Tail" for a tied softmax, V=16384, d=256.
W construction (NO SVD of W): W = U diag(s) Vf^T with U (Vxd), Vf (dxd) random
orthogonal (seeded QR of Gaussians), geometric singular values s_i = s0*gamma^i
(gamma=0.6), s0 = sqrt(V*(1-gamma^2)) so mean row energy sum_i s_i^2/V = 1
(~unit-std logits for unit-variance h); top-r singular vectors = first r columns.
Per token (op counter): approx scores s_app_v = u_v.(V_r^T h) [D*r+V*r MACs];
rescore top-M=64 by s_app with exact W rows [M*D MACs]; certified tail
Z_bound = sum_topM exp(s_exact) + sum_tail exp(s_app+resid_v*||h||), with
resid_v = sqrt(sum_{i>r} s_i^2 U[v,i]^2) exact from construction (precomputed).
KL(prototype||dense) on (A) seeded-random held-out states, (B) held-out states
of a briefly-trained tiny linear model (h = A x, SGD x-ent; construction = trained-toy).
"""
import json, time
import numpy as np

V, D, M = 16384, 256, 64
R_LIST, GAMMA, SEED, THR, GSTRESS = [4, 8, 16], 0.6, 20240605, 0.05, 0.95
BASE = V * D

def build(gamma, seed):
    rng = np.random.default_rng(seed)
    Uf, _ = np.linalg.qr(rng.standard_normal((V, D)))
    Vf, _ = np.linalg.qr(rng.standard_normal((D, D)))
    s = np.sqrt(V * (1.0 - gamma ** 2)) * gamma ** np.arange(D)
    return np.ascontiguousarray((Uf * s) @ Vf.T), Uf, Vf, s

def lse(x):
    m = x.max(axis=1, keepdims=True)
    return m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))

def run_set(H, W, Uf, Vf, s, r, ops):
    n = H.shape[0]
    Ur, Vr = np.ascontiguousarray(Uf[:, :r]), np.ascontiguousarray(Vf[:, :r])
    resid = np.sqrt(((Uf[:, r:] * s[r:]) ** 2).sum(1))      # exact resid_v, once per W
    ops[0] += n * (D * r + V * r + M * D)                   # spec MAC counter
    ops[1] += n * (D * r + V * r + M * D + V + D)           # strict: +tail corr (V), +||h|| (D)
    ops[2] += n * V * D                                     # dense reference MACs (baseline path)
    hn = np.sqrt((H * H).sum(1)); kl_l, ga_l, gr_l, viol = [], [], [], 0
    for j0 in range(0, n, 128):
        cs, hc = H[j0:j0 + 128], hn[j0:j0 + 128]
        s_app = (cs @ (Vr * s[:r])) @ Ur.T                  # rank-r truncation U_r diag(s_r) V_r^T h
        lg = cs @ W.T                                       # dense reference logits (eval only, uncounted)
        sel = np.argpartition(-s_app, M, axis=1)[:, :M]     # top-M by approx score
        s_hat = s_app.copy(); np.put_along_axis(s_hat, sel, np.take_along_axis(lg, sel, 1), 1)  # exact rescore
        lp, lq = s_hat - lse(s_hat), lg - lse(lg)
        kl_l.append((np.exp(lp) * (lp - lq)).sum(1))        # KL(prototype||dense), per state
        keep = np.ones((cs.shape[0], V), dtype=bool)
        np.put_along_axis(keep, sel, False, 1)              # tail mask
        btail = (np.exp(s_app + resid[None, :] * hc[:, None]) * keep).sum(1)  # certified tail
        el = np.exp(lg); ztrue = el.sum(1)
        ttail = (el * keep).sum(1); ga_l.append(btail - ttail); gr_l.append((btail - ttail) / ztrue)
        zbound = np.take_along_axis(el, sel, 1).sum(1) + btail
        viol += int((zbound < ztrue * (1.0 - 1e-9)).sum())  # certification check
    kl, ga, gr = (np.concatenate(z) for z in (kl_l, ga_l, gr_l))
    return dict(kl_mean=float(kl.mean()), kl_max=float(kl.max()), gap_abs=float(ga.mean()),
                gap_rel=float(gr.mean()), gap_min=float(ga.min()), viol=viol)

def train_toy(W, seed):
    rng = np.random.default_rng(seed)
    W32 = W.astype(np.float32)
    X = rng.standard_normal((512, D)).astype(np.float32)
    y = rng.integers(0, V, 512)
    A = (rng.standard_normal((D, D)) * 0.5 / np.sqrt(D)).astype(np.float32)
    for _ in range(80):                                     # brief SGD, batch 64, CE vs dense softmax
        idx = rng.integers(0, 512, 64)
        lg = (X[idx] @ A.T) @ W32.T
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg); p /= p.sum(1, keepdims=True)
        p[np.arange(64), y[idx]] -= 1.0
        A -= (0.05 / 64) * (p @ W32).T @ X[idx]
    He = (rng.standard_normal((512, D)).astype(np.float32) @ A.T).astype(np.float64)  # held-out
    return He, float(np.linalg.norm(He, axis=1).mean())

def main():
    t0 = time.time()
    W, Uf, Vf, s = build(GAMMA, SEED)
    H_A = np.random.default_rng(SEED + 7).standard_normal((512, D))   # set A: held-out random
    H_B, hnB = train_toy(W, SEED + 1)                                 # set B: held-out trained
    hnA = float(np.linalg.norm(H_A, axis=1).mean())
    res = None
    for r in R_LIST:                                        # r=4 first; escalate only on KL fail
        ops = [0, 0, 0]
        ra = run_set(H_A, W, Uf, Vf, s, r, ops)
        rb = run_set(H_B, W, Uf, Vf, s, r, ops)
        res = (r, ra, rb, ops)
        print("[r=%d] KL_random=%.6f KL_trained=%.6f gap_rel_A=%.4g viol_A+B=%d" % (r, ra["kl_mean"], rb["kl_mean"], ra["gap_rel"], ra["viol"] + rb["viol"]))
        if max(ra["kl_mean"], rb["kl_mean"]) <= THR:
            break
    r, ra, rb, ops = res
    E = max(ra["kl_mean"], rb["kl_mean"])
    Y, Ys = ops[0] / 1024.0, ops[1] / 1024.0                # measured MACs/token (512+512 states)
    Bm = int(round(ops[2] / 1024.0))                        # measured dense baseline MACs/token
    ratio = Bm / Y
    Ws, Ufs, Vfs, ss = build(GSTRESS, SEED + 11)            # flat-spectrum stress (limitation demo)
    st = run_set(H_A[:256], Ws, Ufs, Vfs, ss, 4, [0, 0, 0])
    print("[stress gamma=0.95 r=4] KL_random=%.4f gap_rel=%.4g viol=%d" % (st["kl_mean"], st["gap_rel"], st["viol"]))
    out = {
        "experiment": "experiment_2_lowrank_certified", "round": "05_io_thin_waist",
        "idea": "Low-Rank + Certified Tail", "persona": "P2_LOWRANK",
        "baseline": {"metric": "macs_per_token", "value": Bm, "measured": True},
        "prototype": {"metric": "macs_per_token", "value": Y, "measured": True},
        "reduction_ratio": ratio,
        "fidelity": {"metric": "max_KL_nats_both_sets", "value": E, "measured": True,
                     "threshold": THR, "passed": bool(E <= THR)},
        "acceptance": {"criterion": ">=8x op reduction AND KL <= 0.05 on both sets",
                       "passed": bool(ratio >= 8.0 and E <= THR)},
        "extra": {"chosen_r": r, "chosen_M": M, "KL_random": ra["kl_mean"],
                  "KL_trained": rb["kl_mean"], "tail_bound_gap": ra["gap_rel"]},
        "not_measured": ["wall-clock kernel latency (op counter is analytical MAC accounting)",
                         "real-corpus perplexity or real pretrained LM head spectrum",
                         "memory traffic of top-M row gather; full flat-spectrum sweep (one stress point)"],
        "evidence_level": "synthetic-construction macrobenchmark: seeded op-counter MACs + distributional KL on "
                          "2x512 held-out synthetic states; certified bound verified (violations=%d); no real corpus/model"
                          % (ra["viol"] + rb["viol"]),
        "honest_limitations": ("Decaying geometric spectrum (gamma=0.6) is the load-bearing wall: KL and bound "
            "tightness scale ~ gamma^(2(r+1))*||h||^2/d; flat spectra break both (stress gamma=0.95, r=4: "
            "KL_random=%.4f nats). Tail bound is Cauchy-Schwarz, loose when h aligns with tail directions. "
            "Prototype emits self-normalized point-estimate softmax; the certified Z bound is reported as the "
            "tail gap, not used as sampler normalizer (upper-bound Z with point numerators is not a distribution). "
            "Random-U W has near-uniform row norms (no outlier rows). Spec parenthetical 'r=4,M=64 ~= 8.3x' is an "
            "arithmetic slip: stated formula (D*r+V*r+M*D)/baseline = %d/4194304 = %.2fx; strict count incl. tail "
            "corr + ||h|| = %d MACs -> %.2fx. Z_bound<Z_true violations: %d. mean||h||: A=%.2f B=%.2f.") % (
            st["kl_mean"], Y, ratio, Ys, BASE / Ys, ra["viol"] + rb["viol"], hnA, hnB)}
    print(json.dumps(out, indent=1))
    with open("results.json", "w") as f: json.dump(out, f, indent=1)
    print("[run] wall_s=%.1f chosen_r=%d Y_spec=%d ratio=%.3f maxKL=%.6f pass=%s" % (time.time() - t0, r, Y, ratio, E, out["acceptance"]["passed"]))

if __name__ == "__main__": main()
