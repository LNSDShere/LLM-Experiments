#!/usr/bin/env python3
"""Generate the RESULTS.md numbers from the run logs (no hand transcription).

Reads logs/train_meta_{tag}.json, logs/train_log_{tag}.csv,
logs/gate_fraction_{tag}.csv and prints the measured quantities used in
RESULTS.md, plus the ANALYTIC op accounting at the measured fractions.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = 128
V = 256

# ANALYTIC MAC counts per token (d=128)
F = 3 * 128 * 256 + 2 * 128 * 128            # forward = 131072
BWD_DENSE = 32768 + 16384 + 16384 + 16384 + 32768 + 32768 + 32768  # 180224
#   (dh=dlogits@Wout.T 32768; d_rh=dn_pre@Un.T 16384; Un accum 16384; Wn accum
#    16384; Uxz accum 32768; Wxz accum 32768; dh_prev+=dgxz@Uxz.T 32768)
BWD_SKIPPABLE = 32768 + 49152                # dWout accum + dx = 81920
assert F == 131072 and BWD_DENSE == 180224 and BWD_SKIPPABLE == 81920
U_DENSE = round((131712 * 8) / 1024) + 321   # Adam on recurrent+output (+clip)
U_EMB = round((32768 * 8) / 1024)            # Adam on embedding, all tokens


def load_meta(tag):
    with open(os.path.join(HERE, "logs", f"train_meta_{tag}.json")) as f:
        return json.load(f)


def load_gate(tag):
    sfx = "" if tag == "final" else f"_{tag}"
    fracs, thrs = [], []
    with open(os.path.join(HERE, "logs", f"gate_fraction{sfx}.csv")) as f:
        for row in csv.DictReader(f):
            fracs.append(float(row["frac_selected"]))
            thrs.append(float(row["threshold"]) if row["threshold"] != "nan" else float("nan"))
    return fracs, thrs


def sec_per_step_from_log(tag):
    sfx = "" if tag == "final" else f"_{tag}"
    vals = []
    with open(os.path.join(HERE, "logs", f"train_log{sfx}.csv")) as f:
        for row in csv.DictReader(f):
            vals.append((int(row["step"]), float(row["sec_per_step_ema"])))
    tail = [v for s, v in vals if s > vals[-1][0] - 500]
    return sum(tail) / len(tail)


def main():
    print("=" * 78)
    print("MEASURED (from logs)")
    print("=" * 78)
    tags = ["control", "q025_scratch", "final", "q050"]
    stats = {}
    for tag in tags:
        try:
            meta = load_meta(tag)
        except FileNotFoundError:
            continue
        sps_all = meta["train_sec_per_step"]
        sps_tail = sec_per_step_from_log(tag)
        row = dict(
            steps=meta["steps"], train_s=meta["train_seconds"], sps_all=sps_all,
            sps_tail=sps_tail, tps=meta["train_tokens_per_sec"],
            probe=meta["val_probe_loss"], rss_mb=meta["peak_rss_kb"] / 1024.0,
            mean_frac=meta["mean_frac_selected"], thr=meta.get("final_threshold"),
        )
        if meta["mode"] == "gated":
            fracs, thrs = load_gate(tag)
            n = len(fracs)
            first, last = fracs[: n // 5], fracs[-n // 5:]
            row.update(frac_first=sum(first) / len(first),
                       frac_last=sum(last) / len(last),
                       frac_median=sorted(fracs)[n // 2])
        stats[tag] = row
        print(f"[{tag}] steps={row['steps']}  train={row['train_s']:.1f}s  "
              f"sec/step(all)={row['sps_all']:.4f}  sec/step(last500-ema)={row['sps_tail']:.4f}  "
              f"tok/s={row['tps']:.0f}  probe={row['probe']:.4f}  RSS={row['rss_mb']:.1f}MB")
        if meta["mode"] == "gated":
            print(f"[{tag}] frac_selected: mean={row['mean_frac']:.4f} "
                  f"first20%={row['frac_first']:.4f} last20%={row['frac_last']:.4f} "
                  f"median={row['frac_median']:.4f}  final_thr={row['thr']}")

    if "control" in stats and "final" in stats:
        c, g = stats["control"], stats["final"]
        print("-" * 78)
        print(f"sps ratio gated/control (all):    {g['sps_all']/c['sps_all']:.4f}")
        print(f"sps ratio gated/control (tail):   {g['sps_tail']/c['sps_tail']:.4f}")

    print("=" * 78)
    print("ANALYTIC (op accounting at measured fractions; MACs=d+f elementwise)")
    print("=" * 78)
    for tag in [t for t in ("q025_scratch", "final", "q050") if t in stats]:
        if tag not in stats:
            continue
        qm = stats[tag]["mean_frac"]
        u = U_DENSE + qm * U_EMB
        control = F * 3 + U_DENSE + U_EMB
        gated_impl = F + BWD_DENSE + qm * BWD_SKIPPABLE + U_DENSE + qm * U_EMB
        gated_ideal = F + qm * (2 * F) + qm * (U_DENSE + U_EMB)
        print(f"[{tag}] q_measured={qm:.4f}")
        print(f"  control per-token ops      : f+2f+u = {control:,.0f}")
        print(f"  gated (spec ideal f+2qf+qu): {gated_ideal:,.0f}  ratio={gated_ideal/control:.4f}")
        print(f"  gated (this impl, GRU reach): {gated_impl:,.0f}  ratio={gated_impl/control:.4f}")


if __name__ == "__main__":
    main()
