#!/usr/bin/env python3
# PR1-2b | experiment_2_blocked_streaming | round 01_memory_traffic | persona P1_IRONCACHE
# Idea "Blocked Token Streaming": process B tokens per weight pass; each weight element
# is read ONCE and used for all B tokens in the block (weights outer, tokens inner).
# Same products and same per-output accumulation order as per-token dense matvec, so
# outputs are bit-identical; the win is pure amortization of weight traffic.
# Metric (round spec): parameter bytes (reads+writes) per token, instrumented
# pure-python per-element counting, bytes=(n_reads+n_writes)*itemsize, fp32=4B.
# P=8192 params, d=64 (W is 128x64), T=64 tokens per variant.
#   dense baseline: 8192*4 = 32768 B/token; blocked B=16: 8192*4/16 = 2048 B/token.
# Tiers: parameters stream off-chip (per-element counted once per block); activations
# (B*d*4 = 4KB at B=16) stay on-chip during a block; their once-per-block DRAM
# streaming (768 B/token) is counted separately and is identical in every variant.
import json, random, time

ITEMSIZE, P, D, T = 4, 8192, 64, 64
OUT = P // D
BLOCK_SIZES = (1, 4, 16, 64)

class Ctr:  # element-level traffic counters (w_* weights, a_* activations)
    __slots__ = ("w_reads", "w_writes", "a_reads", "a_writes")

    def __init__(self):
        self.w_reads = self.w_writes = self.a_reads = self.a_writes = 0

def gen_weights(seed=11):
    rng = random.Random(seed)
    return [rng.uniform(-0.125, 0.125) for _ in range(P)]

def gen_inputs(n, seed=7):
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(n)]

def dense_forward(W, X, B, c):  # baseline: per-token dense matvec (B ignored)
    Y = []
    for x in X:
        c.a_reads += D  # input row streamed from memory once
        y = [0.0] * OUT
        for o in range(OUT):
            acc = 0.0
            for i in range(D):
                acc += W[o * D + i] * x[i]  # one parameter element read
                c.w_reads += 1
            y[o] = acc
        c.a_writes += OUT  # output row written back once
        Y.append(y)
    return Y

def blocked_forward(W, X, B, c):  # weights outer, tokens inner
    Y = []
    for s in range(0, len(X), B):
        blk = X[s:s + B]  # the B tokens are available together
        nb = len(blk)
        c.a_reads += nb * D  # block inputs streamed once per block
        acc = [[0.0] * OUT for _ in range(nb)]
        for o in range(OUT):
            for i in range(D):
                w = W[o * D + i]  # weight read ONCE for the whole block
                c.w_reads += 1
                for b in range(nb):  # tokens inner
                    acc[b][o] += w * blk[b][i]
        for b in range(nb):
            c.a_writes += OUT
            Y.append(acc[b])
    return Y

def compare(A, R):  # max abs diff + relative Frobenius error vs reference
    mad = num = den = 0.0
    for ra, rr in zip(A, R):
        for x, y in zip(ra, rr):
            d = abs(x - y)
            mad = d if d > mad else mad
            num += d * d
            den += y * y
    return mad, (num ** 0.5) / (den ** 0.5 + 1e-30)

def main():
    t0 = time.time()
    W, X = gen_weights(), gen_inputs(T)
    print("=== experiment_2_blocked_streaming | P1_IRONCACHE | round 01_memory_traffic ===")
    print(f"P={P} d={D} OUT={OUT} fp32(itemsize={ITEMSIZE}B) T={T} tokens per variant")
    print("metric: parameter bytes (reads+writes)/token, per-element instrumented")
    ref = dense_forward(W, X, 1, Ctr())  # reference outputs (counters discarded)
    variants = [("dense_per_token", dense_forward, 1)] + [("blocked", blocked_forward, B) for B in BLOCK_SIZES]
    rows = []
    for name, fn, B in variants:
        c = Ctr()
        t1 = time.time()
        Y = fn(W, X, B, c)
        pb = (c.w_reads + c.w_writes) * ITEMSIZE
        ab = (c.a_reads + c.a_writes) * ITEMSIZE
        mad, rerr = compare(Y, ref)
        rows.append({"variant": name, "B": B, "blocks": (T + B - 1) // B,
                     "param_bytes_per_token": pb / T, "act_dram_bytes_per_token": ab / T,
                     "max_abs_diff": mad, "rel_err": rerr, "bit_exact": mad == 0.0})
        print(f"{name}(B={B:<2}) blocks={rows[-1]['blocks']:>2} param={pb / T:>9.1f} B/tok "
              f"act_DRAM={ab / T:>6.1f} B/tok max|diff|={mad:.1e} rel_err={rerr:.1e} "
              f"bit_exact={mad == 0.0} ({time.time() - t1:.2f}s)")
    base_v = rows[0]["param_bytes_per_token"]
    blk = {r["B"]: r for r in rows if r["variant"] == "blocked"}
    proto_v = blk[16]["param_bytes_per_token"]
    ratio = base_v / proto_v
    print(f"\nbaseline dense_per_token: {base_v:.0f} B/token | prototype blocked B=16: "
          f"{proto_v:.0f} B/token | reduction ratio: {ratio:.2f}x")
    for b in (4, 64, 1):
        tag = " (no-amortization case)" if b == 1 else ""
        print(f"blocked B={b:<2}{tag}: {blk[b]['param_bytes_per_token']:.0f} B/token")
    ok_bytes = ratio >= 10.0
    ok_fid = blk[16]["rel_err"] <= 0.05 and blk[16]["bit_exact"]
    passed = ok_bytes and ok_fid
    print(f"acceptance: >=10x byte reduction AND rel err <=5% -> bytes:{ok_bytes} "
          f"fidelity:{ok_fid} => {'PASS' if passed else 'FAIL'}")
    print("HONEST LIMITATION: requires the B tokens available together (chunked/prefill);")
    print(f"token-by-token generation (B=1) measured at no amortization "
          f"({blk[1]['param_bytes_per_token']:.0f} B/token, same as dense).")
    print(f"total wall time: {time.time() - t0:.2f}s")
    iv = lambda v: int(v) if v.is_integer() else v
    res = {
        "experiment": "experiment_2_blocked_streaming", "round": "01_memory_traffic",
        "idea": "Blocked Token Streaming", "persona": "P1_IRONCACHE",
        "baseline": {"metric": "bytes_per_token", "value": iv(base_v), "measured": True},
        "prototype": {"metric": "bytes_per_token", "value": iv(proto_v), "measured": True},
        "reduction_ratio": base_v / proto_v,
        "fidelity": {"metric": "rel_err_vs_dense", "value": blk[16]["rel_err"], "measured": True,
                     "threshold": 0.05, "passed": blk[16]["rel_err"] <= 0.05},
        "acceptance": {"criterion": ">=10x byte reduction AND rel err <=5%", "passed": passed},
        "not_measured": ["real-hardware latency/throughput", "GPU/accelerator memory-system profiling",
                         "silicon SRAM residency of activations"],
        "evidence_level": "instrumented pure-python per-element traffic simulation + bit-exact "
                          "numerical equivalence check (no hardware profiling)",
        "honest_limitations": "requires chunked/prefill decoding; B=1 generation measured "
                              "at no amortization",
    }
    with open("results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("results.json written")

if __name__ == "__main__":
    main()
