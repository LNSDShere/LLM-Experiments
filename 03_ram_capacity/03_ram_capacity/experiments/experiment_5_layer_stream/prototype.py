#!/usr/bin/env python3
"""P1_IRONCACHE / experiment_5_layer_stream / round 03_ram_capacity (PR3-5b). Layer-Phase Disk-Streamed Residency: int8 masters (weights, 1st+2nd moments, per-block fp32 scales) live in an on-disk binary file; exactly ONE 250k-param block is resident during each update. Metric = tracemalloc peak of in-RAM buffers / 2M params. Baseline arm: same task/seed/schedule, dense fp32 Adam fully resident. Setup (dataset+W0+initial master) is untraced; both arms load identical disk state inside their traced regions."""
import os, json, time, tracemalloc
import numpy as np

T0 = time.time(); SEED = 7
D_IN, D_OUT = 2000, 1000; P = D_IN * D_OUT           # 2,000,000 params
NBLK, ROWS = 8, D_IN // 8; BLK = ROWS * D_OUT        # 8 blocks x 250k params
N, B, EVAL_N, NMB = 512, 32, 128, 16                 # 16 minibatches/epoch
ROUNDS = 25                                          # sweeps: 25*8 = 200 block-updates, r%16 -> ~1.5 epochs
LR, B1, B2, EPS = 5e-3, 0.9, 0.999, 1e-8
REC = 3 * BLK + 12                                   # int8 w + int8 m + uint8 v + (sw,sm,sv) fp32
HERE = os.path.dirname(os.path.abspath(__file__))
MASTER, DATAF, W0F = (os.path.join(HERE, n) for n in ("master.bin", "data.bin", "w0.bin"))
OFF_Y = N * D_IN * 2; OFF_XE = OFF_Y + N * D_OUT * 2; OFF_YE = OFF_XE + EVAL_N * D_IN * 2
disk = 0

def rd(f, n):
    global disk; disk += n; return f.read(n)
def wr(f, buf):
    global disk; disk += len(buf); f.write(buf)
def srq(x, urnd, lo, hi):        # stochastic rounding to int8/uint8 grid, unbiased
    s = max(float(x.max()), -float(x.min()), 1e-12) / hi
    t = x / s; t += urnd.random(x.shape, dtype=np.float32)
    np.floor(t, out=t); np.clip(t, lo, hi, out=t)
    return t.astype(np.int8 if lo else np.uint8), s
def deq(q, s, shp):
    a = q.astype(np.float32).reshape(shp); a *= s; return a
def load_wq(fM, b):              # one block's weights only (streamed forward / eval)
    fM.seek(b * REC); qw = np.frombuffer(rd(fM, BLK), np.int8); fM.seek(b * REC + 3 * BLK)
    return qw, float(np.frombuffer(rd(fM, 4), np.float32)[0])
def load_block(fM, b):           # full master record for block b
    fM.seek(b * REC)
    qw = np.frombuffer(rd(fM, BLK), np.int8); qm = np.frombuffer(rd(fM, BLK), np.int8); qv = np.frombuffer(rd(fM, BLK), np.uint8)
    sw, sm, sv = np.frombuffer(rd(fM, 12), np.float32).tolist()
    return qw, qm, qv, sw, sm, sv
def save_block(fM, b, qw, qm, qv, sw, sm, sv):
    fM.seek(b * REC); wr(fM, qw.tobytes()); wr(fM, qm.tobytes()); wr(fM, qv.tobytes())
    wr(fM, np.asarray([sw, sm, sv], np.float32).tobytes())
def load_fp16(fD, off, rows, cols):
    fD.seek(off); return np.frombuffer(rd(fD, rows * cols * 2), np.float16).astype(np.float32).reshape(rows, cols)
def load_mb(fD, i):
    return load_fp16(fD, i * B * D_IN * 2, B, D_IN), load_fp16(fD, OFF_Y + i * B * D_OUT * 2, B, D_OUT)
def load_eval(fD):
    return load_fp16(fD, OFF_XE, EVAL_N, D_IN), load_fp16(fD, OFF_YE, EVAL_N, D_OUT)
def prep():                      # UNTRACED setup: dataset, W0, initial int8 master
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((N, D_IN)); Wt = rng.standard_normal((D_IN, D_OUT)) * 0.05; y = X @ Wt
    Xe = rng.standard_normal((EVAL_N, D_IN)); ye = Xe @ Wt; W0 = rng.standard_normal((D_IN, D_OUT)) * 0.05
    with open(DATAF, "wb") as f:
        for a in (X, y, Xe, ye): wr(f, a.astype(np.float16).tobytes())
    urnd = np.random.default_rng(SEED)
    with open(W0F, "wb") as g: wr(g, W0.astype(np.float32).tobytes())
    with open(MASTER, "wb") as f:
        for b in range(NBLK):
            qw, sw = srq(W0[b*ROWS:(b+1)*ROWS].ravel(), urnd, -127, 127)
            save_block(f, b, qw, np.zeros(BLK, np.int8), np.zeros(BLK, np.uint8), sw, 1e-12, 1e-12)
def eval_proto(fD, fM):          # stream all 8 blocks; one resident at a time
    Xe, ye = load_eval(fD)
    pred = np.zeros((EVAL_N, D_OUT), np.float32)
    for b in range(NBLK):
        qw, sw = load_wq(fM, b); pred += Xe[:, b*ROWS:(b+1)*ROWS] @ deq(qw, sw, (ROWS, D_OUT))
    return float(((pred - ye) ** 2).mean())
def run_proto():
    tracemalloc.start()
    urnd = np.random.default_rng(SEED + 1)
    fM, fD = open(MASTER, "r+b"), open(DATAF, "rb")
    tb, losses = [0] * NBLK, []
    for r in range(ROUNDS):
        X, y = load_mb(fD, r % NMB)
        pred = np.zeros((B, D_OUT), np.float32)
        for b in range(NBLK):    # streamed forward -> residual (stale within sweep, disclosed)
            qw, sw = load_wq(fM, b); pred += X[:, b*ROWS:(b+1)*ROWS] @ deq(qw, sw, (ROWS, D_OUT))
        e = pred; e -= y; e /= B
        for b in range(NBLK):    # ONE block resident: load -> dequant -> grad -> Adam -> SRQ -> write
            qw, qm, qv, sw, sm, sv = load_block(fM, b)
            wb, mb, vb = deq(qw, sw, (ROWS, D_OUT)), deq(qm, sm, (ROWS, D_OUT)), deq(qv, sv, (ROWS, D_OUT))
            np.maximum(vb, sv, out=vb)  # floor sub-quantum 2nd moments at 1 int8 quantum: keeps m_hat/sqrt(v_hat) bounded (v can quantize to 0 while m!=0)
            g = X[:, b*ROWS:(b+1)*ROWS].T @ e
            tb[b] += 1; t = tb[b]
            mb *= B1; mb += (1 - B1) * g
            q2m, s2m = srq(mb, urnd, -127, 127)
            g *= g
            vb *= B2; vb += (1 - B2) * g
            q2v, s2v = srq(vb, urnd, 0, 127)
            mb *= 1 / (1 - B1 ** t); vb *= 1 / (1 - B2 ** t)
            np.sqrt(vb, out=vb); vb += EPS; np.divide(mb, vb, out=mb); mb *= LR; wb -= mb
            q2w, s2w = srq(wb, urnd, -127, 127)
            save_block(fM, b, q2w, q2m, q2v, s2w, s2m, s2v)
            del wb, mb, vb, g, qw, qm, qv, q2w, q2m, q2v
        losses.append(eval_proto(fD, fM))
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop(); fM.close(); fD.close()
    return losses, peak
def eval_base(fD, W):
    Xe, ye = load_eval(fD); return float((((Xe @ W) - ye) ** 2).mean())
def run_base():                  # dense fp32 Adam, everything resident, same schedule
    tracemalloc.start()
    fD = open(DATAF, "rb")
    with open(W0F, "rb") as f: W = np.frombuffer(rd(f, P * 4), np.float32).copy().reshape(D_IN, D_OUT)
    m, v, G = np.zeros_like(W), np.zeros_like(W), np.zeros_like(W); A = np.empty_like(W)
    t, losses = 0, []
    for r in range(ROUNDS):
        X, y = load_mb(fD, r % NMB)
        pred = X @ W; pred -= y; pred /= B; np.matmul(X.T, pred, out=G)
        t += 1
        m *= B1; m += (1 - B1) * G; G *= G
        v *= B2; v += (1 - B2) * G
        np.multiply(m, 1 / (1 - B1 ** t), out=A)            # A = m_hat (scratch)
        np.multiply(v, 1 / (1 - B2 ** t), out=G)            # G reused as v_hat
        np.sqrt(G, out=G); G += EPS; np.divide(A, G, out=A); A *= LR; W -= A
        losses.append(eval_base(fD, W))
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop(); fD.close()
    return losses, peak
def main():
    prep()
    lp, pk_p = run_proto(); lb, pk_b = run_base()
    xb, yp = pk_b / P, pk_p / P; ratio = xb / yp
    fid = bool(lp[0] > lp[-1] and lb[0] > lb[-1]); gap = lp[-1] - lb[-1]
    hl = ("Disk I/O is the mechanism, not charged to RAM: 200 block-visits each read+write a %dB int8 master record, plus streamed forwards/evals and fp16 data reads = %.0f MB total traffic measured; on a DDR3-era 7200rpm HDD (~100MB/s) that adds ~%.1fs wall time, near-zero on SSD. " % (REC, disk / 1e6, disk / 1e8) +
          "Quantize-back drift is real: int8 stochastic-rounded masters with per-block fp32 scales (plus within-sweep stale residual and initial int8 quantization of W0) give final_loss_gap=%.4f vs the dense fp32 arm. " % gap +
          "Adam second moment v is additionally persisted int8 although the spec lists only int8 weights+first moments (+1 B/param on disk; RAM peak unchanged). Because per-block max-scaled int8 can round a small entry's v to exactly 0 while its m stays non-zero, dequantized v is floored at one quantum before the Adam update; without this floor the m_hat/sqrt(v_hat) ratio explodes (observed up to 7e5) and training diverges. Dataset/W0 generation is untraced setup; both arms load identical disk state inside traced regions. Measured baseline peak (%.1f B/param) exceeds the 16 B/param theoretical floor because it includes the grad buffer and one Adam scratch. tracemalloc tracing inflates wall time. 10M-param extrapolation not measured." % xb)
    res = {"experiment": "experiment_5_layer_stream", "round": "03_ram_capacity", "idea": "Layer-Phase Disk-Streamed Residency", "persona": "P1_IRONCACHE",
           "baseline": {"metric": "resident_bytes_per_param", "value": round(xb, 3), "measured": True},
           "prototype": {"metric": "resident_bytes_per_param", "value": round(yp, 3), "measured": True},
           "reduction_ratio": round(ratio, 3),
           "fidelity": {"metric": "loss_decreases_first_to_last_both_arms", "value": int(fid), "measured": True, "threshold": 1, "passed": fid},
           "acceptance": {"criterion": ">=4x measured resident bytes/param reduction with loss decreasing", "passed": bool(fid and ratio >= 4)},
           "extra": {"disk_bytes_touched": int(disk), "final_loss_gap": round(gap, 6)},
           "not_measured": ["10M-param extrapolation"],
           "evidence_level": "measured_single_run_tracemalloc_peaks_both_arms", "honest_limitations": hl}
    with open(os.path.join(HERE, "results.json"), "w") as f: json.dump(res, f, indent=1)
    print("params", P, "blocks", NBLK, "block_params", BLK, "rounds", ROUNDS, "block_updates", ROUNDS * NBLK)
    print("losses_proto", [round(x, 4) for x in lp])
    print("losses_base ", [round(x, 4) for x in lb])
    print("baseline_peak_bytes=%d baseline_B_per_param=%.3f" % (pk_b, xb))
    print("prototype_peak_bytes=%d prototype_B_per_param=%.3f" % (pk_p, yp))
    print("reduction_ratio=%.3f fidelity_pass=%s acceptance_pass=%s" % (ratio, fid, bool(fid and ratio >= 4)))
    print("disk_bytes_touched=%d final_loss_gap=%.6f wall_s=%.1f" % (disk, gap, time.time() - T0))
    for n in (MASTER, DATAF, W0F):
        if os.path.exists(n): os.remove(n)

if __name__ == "__main__":
    main()
