#!/usr/bin/env python3
# experiment_3_coarse_fine_tiers | round 01_memory_traffic | persona P1_IRONCACHE
# Metric: weight-element bytes/token = (n_reads+n_writes)*4, counted per element
# touched (pure python). Activations excluded on both sides, matching the dense
# baseline definition (8192 fp32 params = 32768 B/token).
import json, math, random
P, D, ITEM, EPS = 8192, 64, 4, 1e-12
OUT, BLK = P // D, 512
NB, ROWS = P // BLK, BLK // D            # 16 fine blocks x 8 rows x 64 cols
BASE = P * ITEM                          # dense baseline B/token
SIG, FB_SHARE = 1.0 / math.sqrt(D), 0.05 # certified skipped-share fallback gate
TSCALE = math.sqrt(BLK) * SIG * math.sqrt(D)   # typical gate bound ~22.63

def gen_w(rng, mode):
    if mode == "iid":
        return [rng.gauss(0.0, SIG) for _ in range(P)]
    w = [rng.gauss(0.0, SIG * 0.02) for _ in range(P)]      # 15 weak blocks
    w[:BLK] = [rng.gauss(0.0, SIG * 8.0) for _ in range(BLK)]  # ~99.99% energy in block 0
    return w

def dense_mv(W, x):                      # instrumented dense matvec
    y = [0.0] * OUT; n = 0
    for i in range(OUT):
        b = i * D; acc = 0.0
        for j in range(D):
            acc += W[b + j] * x[j]; n += 1
        y[i] = acc
    return y, n * ITEM

def run_cfg(W, xs, yrefs, s, c, tag):
    theta = c * TSCALE
    cidx = [[] for _ in range(NB)]
    for j in range(0, P, s):
        cidx[j // BLK].append(j)
    n = len(xs); tot_b = 0.0; fb = 0; op_sum = 0; errs = []; hist = [0] * (NB + 1)
    for t in range(n):
        x = xs[t]; xn = math.sqrt(sum(v * v for v in x))
        bU = (P // s) * ITEM                # coarse grid: always read
        ess = [0.0] * NB
        for blk in range(NB):
            acc = 0.0
            for j in cidx[blk]:
                acc += W[j] * W[j]
            ess[blk] = acc * s          # unbiased block-energy estimate (iid within block)
        tot = sum(ess)
        op = [b for b in range(NB) if math.sqrt(ess[b]) * xn > theta]
        hist[len(op)] += 1; op_sum += len(op)
        share = (tot - sum(ess[b] for b in op)) / tot if tot > 0 else 0.0
        if share > FB_SHARE or len(op) == NB:   # fallback, or trivially all-open
            fb += share > FB_SHARE
            bU += P * ITEM; y = yrefs[t]    # every fine param read (dense path)
        else:
            y = [0.0] * OUT
            for blk in op:
                for i in range(blk * ROWS, (blk + 1) * ROWS):
                    b = i * D; acc = 0.0
                    for j in range(D):
                        acc += W[b + j] * x[j]
                    y[i] = acc
            bU += len(op) * BLK * ITEM
        yr = yrefs[t]
        dy = math.sqrt(sum((a - b2) ** 2 for a, b2 in zip(y, yr)))
        errs.append(dy / (math.sqrt(sum(v * v for v in yr)) + EPS))
        tot_b += bU
    return {"tag": tag, "s": s, "c": c, "bytes": tot_b / n, "ratio": BASE * n / tot_b,
            "max_err": max(errs), "mean_err": sum(errs) / n, "fb": fb / n,
            "open_mean": op_sum / n, "hist": hist}

def sweep(W, xs, yrefs, ss, cs, label):
    print("-- sweep %s (theta = c*TSCALE, TSCALE=%.2f) --" % (label, TSCALE))
    print("s    c     bytes/tok   ratio  max_err  mean_err  fallback  open_mean")
    out = []
    for s in ss:
        for c in cs:
            r = run_cfg(W, xs, yrefs, s, c, "s%d_c%.2f" % (s, c))
            out.append(r)
            print("%-4d %-5.2f %9.1f  %6.3f  %7.4f  %8.4f  %7.3f  %7.2f" %
                  (s, c, r["bytes"], r["ratio"], r["max_err"], r["mean_err"], r["fb"], r["open_mean"]))
    return out

def pick(res):
    ok = [r for r in res if r["max_err"] <= 0.05]
    return min(ok or res, key=lambda r: (r["bytes"], r["fb"])), len(ok)

def main():
    rng = random.Random(20240117)
    W = gen_w(rng, "iid")
    mk = lambda rg, m: [[rg.gauss(0.0, 1.0) for _ in range(D)] for _ in range(m)]
    _, bm = dense_mv(W, mk(rng, 1)[0])
    print("measured dense baseline: %d weight reads/token -> %d B/token" % (bm // ITEM, bm))
    xs = mk(rng, 200); yrefs = [dense_mv(W, x)[0] for x in xs]
    gs, gc = (8, 16, 32, 64, 128), (0.02, 1.0, 6.0, 8.0)
    res = sweep(W, xs, yrefs, gs, gc, "iid calibration, 200 tokens")
    p, nok = pick(res)
    print("chosen: %s (min bytes among max_err<=5%%; %d/%d configs compliant)" % (p["tag"], nok, len(res)))
    xs2 = mk(rng, 200); yrefs2 = [dense_mv(W, x)[0] for x in xs2]
    fin = run_cfg(W, xs2, yrefs2, p["s"], p["c"], "final_fresh200")
    print("FINAL (200 fresh iid tokens, s=%d c=%.2f theta=%.3f): bytes/tok=%.1f ratio=%.4fx max_rel_err=%.6f mean_rel_err=%.6f fallback=%.3f open_mean=%.2f" %
          (fin["s"], fin["c"], fin["c"] * TSCALE, fin["bytes"], fin["ratio"], fin["max_err"], fin["mean_err"], fin["fb"], fin["open_mean"]))
    print("gate-open distribution (tokens by #blocks opened):",
          " ".join("%d:%d" % (i, h) for i, h in enumerate(fin["hist"]) if h))
    Wp = gen_w(rng, "ctrl"); xsp = mk(rng, 200)
    yrefp = [dense_mv(Wp, x)[0] for x in xsp]
    resp = sweep(Wp, xsp, yrefp, gs, gc, "positive control: ~99.99 percent of weight energy in block 0")
    pp, npok = pick(resp)
    print("pos-control chosen: %s (%d/%d compliant): bytes/tok=%.1f ratio=%.3fx max_rel_err=%.4f fallback=%.3f open_mean=%.2f" %
          (pp["tag"], npok, len(resp), pp["bytes"], pp["ratio"], pp["max_err"], pp["fb"], pp["open_mean"]))
    print("pos-control gate-open distribution:",
          " ".join("%d:%d" % (i, h) for i, h in enumerate(pp["hist"]) if h))
    if fin["ratio"] < 10.0:
        print("HONEST NEGATIVE: no calibration on i.i.d. weights reaches BOTH >=10x bytes and <=5%% rel err (best err-compliant ratio %.3fx)." % fin["ratio"])
    passed = fin["ratio"] >= 10.0 and fin["max_err"] <= 0.05
    out = {
        "experiment": "experiment_3_coarse_fine_tiers", "round": "01_memory_traffic",
        "idea": "Coarse-Fine Tiered Reads", "persona": "P1_IRONCACHE",
        "baseline": {"metric": "bytes_per_token", "value": BASE, "measured": True},
        "prototype": {"metric": "bytes_per_token", "value": round(fin["bytes"], 1), "measured": True},
        "reduction_ratio": round(BASE / fin["bytes"], 4),
        "fidelity": {"metric": "max_rel_err_vs_dense", "value": round(fin["max_err"], 6), "measured": True, "threshold": 0.05, "passed": bool(fin["max_err"] <= 0.05)},
        "acceptance": {"criterion": ">=10x byte reduction AND rel err <=5%", "passed": bool(fin["ratio"] >= 10.0 and fin["max_err"] <= 0.05)},
        "extra": {"fallback_fraction": round(fin["fb"], 4), "positive_control_ratio": round(pp["ratio"], 4)},
        "not_measured": ["activation (x,y) bytes: excluded on both sides per baseline definition", "hardware cache-line granularity / prefetch / TLB effects", "wall-clock latency or speedup; gate-arithmetic byte cost", "real-model (trained) weight distributions"],
        "evidence_level": "instrumented_pure_python_prototype_synthetic_200_tokens_per_condition",
        "honest_limitations": "Pure-python synthetic prototype (no real weights, no hardware timing). Cauchy-Schwarz block bounds exceed typical block contributions by ~sqrt(d)=8x on i.i.d. weights and coarse norm estimates add ~sqrt(2s/512) relative noise; i.i.d. energy is flat (~6.25 percent of output energy per block), so rel err of skipping ~= sqrt(skipped share) means 5 percent fidelity allows skipping essentially nothing, while 10x byte cuts need ~14 of 16 blocks skipped (err ~95 percent). Hence every byte-cutting threshold either violates fidelity (measured 10-30 percent err) or trips the 5 percent certified-share fallback that reads all fine params anyway; the only err-compliant policies are open-everything, where the coarse grid is pure overhead (ratio 0.99x < 1). The win exists only for block-concentrated energy (positive control) with per-regime recalibration of theta, and even there 5 percent err at 200-token worst case forces ~99.99 percent concentration (a 99.94-percent-concentrated variant measured 14.2x but worst-token err 6.5 percent, because the dominant 8-row block's norm fluctuates chi-squared_8 and dips ||y||). Certified skipped-share is a coarse-data surrogate (unbiased estimate, not a rigorous upper bound); true error is measured vs dense. Coarse elements re-read inside opened blocks are double-counted (conservative).",
    }
    json.dump(out, open("results.json", "w"), indent=1)
    print("acceptance:", "PASS" if passed else "FAIL", "- results.json written")

main()
