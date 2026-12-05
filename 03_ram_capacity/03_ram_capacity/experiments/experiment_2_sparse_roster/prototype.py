#!/usr/bin/env python3
# PR3-2c | experiment_2_sparse_roster | 03_ram_capacity | P3_SYNAPSE
# "Roster-Gated Sparse State + Regenerable Base": no stored embedding table; row vector(i)
# = RandomState(BASE_SEED+i).uniform (regenerable). Touched rows are materialized into a
# bounded LRU roster (cap) with private Adam m/v; eviction loses the trained value (counted).
# Metric: measured bytes/param = tracemalloc delta around actual allocations / 10M params.
import json, time, tracemalloc
from collections import OrderedDict, deque
import numpy as np

ROWS, DIM, STEPS, TOUCH, CAP = 1_000_000, 10, 300, 20, 100
ZIPF_S, BASE_SEED, TGT_SEED, MASTER_SEED, LR = 1.2, 123456, 654321, 7, 0.05
NPARAM = ROWS * DIM
base_row = lambda i: np.random.RandomState(BASE_SEED + int(i)).uniform(-1.0, 1.0, DIM).astype(np.float32)
target_row = lambda i: np.random.RandomState(TGT_SEED + int(i)).uniform(-1.0, 1.0, DIM).astype(np.float32)


def adam(w, m, v, g, t):  # standard Adam, in place, global-step bias correction
    m *= 0.9; m += 0.1 * g
    v *= 0.999; v += 0.001 * (g * g)
    mh = m / (1.0 - 0.9 ** (t + 1)); vh = v / (1.0 - 0.999 ** (t + 1))
    w -= LR * mh / (np.sqrt(vh) + 1e-8)


def stream_ids():  # seeded Zipf(1.2) id stream, identical for both arms
    rng = np.random.RandomState(MASTER_SEED)
    return [((rng.zipf(ZIPF_S, size=TOUCH) - 1) % ROWS) for _ in range(STEPS)]


def new_track():  # [n_first10, sum_first10, last10 ring]
    return [0, 0.0, deque(maxlen=10)]


def track(tr, loss, t):
    if t < 10: tr[0] += 1; tr[1] += loss
    tr[2].append(loss)


def first_last(tr):
    return tr[1] / tr[0], float(np.mean(tr[2]))


def run_baseline(stream):  # dense fp32 table+grads+m+v resident; row-sparse updates
    tracemalloc.start()
    tbl = np.zeros((ROWS, DIM), np.float32)
    grad = np.zeros((ROWS, DIM), np.float32)
    m = np.zeros((ROWS, DIM), np.float32); v = np.zeros((ROWS, DIM), np.float32)
    dense_bytes = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    tr = new_track()
    for t in range(STEPS):
        idx = stream[t]
        P = np.empty((TOUCH, DIM), np.float32); T = np.empty_like(P)
        for j, i in enumerate(idx):
            if not m[i].any(): tbl[i] = base_row(i)  # first touch -> materialize base row
            P[j] = tbl[i]; T[j] = target_row(i)
        track(tr, float(np.mean((P - T) ** 2)), t)
        G = (2.0 / (TOUCH * DIM)) * (P - T)
        for j, i in enumerate(idx):
            grad[i] = G[j]; adam(tbl[i], m[i], v[i], grad[i], t)
    lf, ll = first_last(tr)
    return {"bytes_per_param": dense_bytes / NPARAM, "resident_bytes": dense_bytes,
            "loss_first": lf, "loss_last": ll}


def run_roster(stream, cap):  # no dense state: LRU roster of materialized rows + private m/v
    roster, evictions, tr = OrderedDict(), 0, new_track()  # row_id -> [w, m, v] fp32
    tracemalloc.start()
    for t in range(STEPS):
        idx = stream[t]
        P = np.empty((TOUCH, DIM), np.float32); T = np.empty_like(P)
        for j, i in enumerate(idx):
            key = int(i); ent = roster.get(key)
            if ent is None:  # cache miss -> regenerate base, admit; evict LRU if over cap
                ent = [base_row(i), np.zeros(DIM, np.float32), np.zeros(DIM, np.float32)]
                roster[key] = ent
                if len(roster) > cap: roster.popitem(last=False); evictions += 1
            else:
                roster.move_to_end(key)
            P[j] = ent[0]; T[j] = target_row(i)
        track(tr, float(np.mean((P - T) ** 2)), t)
        G = (2.0 / (TOUCH * DIM)) * (P - T)
        for j, i in enumerate(idx):
            ent = roster[int(i)]; adam(ent[0], ent[1], ent[2], G[j], t)
        del P, T, G
    proto_bytes = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    lf, ll = first_last(tr)
    return {"bytes_per_param": proto_bytes / NPARAM, "roster_bytes": proto_bytes,
            "loss_first": lf, "loss_last": ll, "evictions": evictions, "cap": cap}


def main():
    t0 = time.time()
    stream = stream_ids()  # built before tracing: input data, not model state
    base, proto, cap25 = run_baseline(stream), run_roster(stream, CAP), run_roster(stream, 25)
    touch_fraction = len({int(i) for s in stream for i in s}) / ROWS
    ratio = base["bytes_per_param"] / proto["bytes_per_param"]
    fid = bool(base["loss_last"] < base["loss_first"] and proto["loss_last"] < proto["loss_first"])
    print("baseline      :", base); print("prototype100  :", proto); print("prototype25   :", cap25)
    print("touch_fraction:", touch_fraction, "reduction_ratio:", ratio, "fidelity:", fid)
    res = {
        "experiment": "experiment_2_sparse_roster", "round": "03_ram_capacity",
        "idea": "Roster-Gated Sparse State + Regenerable Base", "persona": "P3_SYNAPSE",
        "baseline": {"metric": "bytes_per_param", "value": base["bytes_per_param"], "measured": True},
        "prototype": {"metric": "bytes_per_param", "value": proto["bytes_per_param"], "measured": True},
        "reduction_ratio": ratio,
        "fidelity": {"metric": "loss_decreases_first_to_last_both_arms", "value": int(fid),
                     "measured": True, "threshold": 1, "passed": fid},
        "acceptance": {"criterion": ">=4x measured bytes/param reduction with loss decreasing",
                       "passed": bool(ratio >= 4.0 and fid)},
        "extra": {"evictions": proto["evictions"], "touch_fraction": touch_fraction,
                  "cap_comparison": {"cap100": proto, "cap25": cap25}},
        "not_measured": ["wall-clock speed / serving latency",
                         "real-corpus quality (real tokenizer stream)",
                         "multi-seed variance (single seed, n=1)",
                         "write-back / residual-delta variants",
                         "baseline untouched-row contents (zeros, never read)"],
        "evidence_level": "measured_end_to_end_toy_single_seed_tracemalloc",
        "honest_limitations": ("Evicted roster updates are permanently lost (no write-back to the "
                               "regenerable base); valid only when touch fraction << 1 and hot rows "
                               "dominate the stream; cold rows always predict the untrainable PRNG "
                               "base (per-dim error floor 2/3); single seed n=1, toy scale, synthetic "
                               "Zipf(1.2) stream; Adam bias correction uses the global step."),
    }
    with open("results.json", "w") as f: json.dump(res, f, indent=2)
    print("results.json written; elapsed_s:", round(time.time() - t0, 2))


if __name__ == "__main__": main()
