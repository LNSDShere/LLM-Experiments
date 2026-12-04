"""Aggregate all WU4 run records into comparison tables (results/summary.json + .md).

Every table is computed directly from the run records — no hand-transcribed numbers.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_runs():
    runs = {}
    for f in sorted(glob.glob(os.path.join(BASE, "results", "*.json"))):
        name = os.path.basename(f)[:-5]
        if name.startswith("calib"):
            continue
        runs[name] = json.load(open(f))
    return runs


def mean_sd(vals):
    v = np.array(vals, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(ms, digits=3):
    m, s = ms
    return f"{m:.{digits}f}±{s:.{digits}f}"


def agg(runs, prefix_fn, metric_fn, systems, seeds=(1, 2, 3)):
    """returns {system: (mean, sd)} plus per-seed rows"""
    rows = {}
    for sysname in systems:
        vals = []
        per_seed = {}
        for s in seeds:
            r = runs.get(prefix_fn(sysname, s))
            if r is None:
                continue
            v = metric_fn(r)
            vals.append(v)
            per_seed[s] = v
        rows[sysname] = (mean_sd(vals) if vals else (None, None), per_seed)
    return rows


def main():
    runs = load_runs()
    out = {"n_runs": len(runs), "sections": {}}

    # ---------------- E1: markov ----------------
    e1 = {}
    for k in (1, 2, 4):
        sec = {}
        for arch in ("dfn", "gru"):
            vals, per_seed = [], {}
            for s in (1, 2, 3):
                r = runs.get(f"e1_markov{k}_{arch}_s{s}")
                if r:
                    ev = r["final_eval"]
                    vals.append((ev["bpb"], ev["acc"], ev["baseline_empirical_k_bpb"],
                                 ev["baseline_unigram_bpb"], r["train_tps"], r["peak_rss_mb"]))
                    per_seed[s] = ev["bpb"]
            if vals:
                arr = np.array(vals)
                sec[arch] = dict(
                    bpb=fmt(mean_sd(arr[:, 0])), acc=fmt(mean_sd(arr[:, 1])),
                    baseline_empirical_k_bpb=float(arr[:, 2].mean()),
                    baseline_unigram_bpb=float(arr[:, 3].mean()),
                    train_tps_mean=float(arr[:, 4].mean()),
                    peak_rss_mb=float(arr[:, 5].mean()), per_seed_bpb=per_seed)
        e1[f"k={k}"] = sec
    out["sections"]["E1_markov"] = e1

    # ---------------- E2 tasks ----------------
    for task, key in (("copy64", "E2a_copy64"), ("delayed", "E2b_delayed"),
                      ("assoc", "E2c_assoc")):
        sec = {}
        for arch in ("dfn", "gru"):
            vals, per_seed = [], {}
            for s in (1, 2, 3):
                r = runs.get(f"{task}_{arch}_s{s}" if task != "copy64"
                             else f"e2a_copy64_{arch}_s{s}")
                if r:
                    ev = r["final_eval"]
                    vals.append((ev.get("acc", float("nan")),
                                 ev.get("acc_active", ev.get("acc", float("nan"))),
                                 ev.get("pvalid", float("nan")),
                                 r["train_tps"], r["peak_rss_mb"],
                                 r["ops_tokens_scored"], r["tokens_trained"]))
                    per_seed[s] = ev.get("acc")
            if vals:
                arr = np.array(vals, dtype=np.float64)
                sec[arch] = dict(acc=fmt(mean_sd(arr[:, 0])),
                                 acc_active=fmt(mean_sd(arr[:, 1])),
                                 pvalid=fmt(mean_sd(arr[:, 2])),
                                 train_tps_mean=float(arr[:, 3].mean()),
                                 peak_rss_mb=float(arr[:, 4].mean()),
                                 tokens_trained_mean=float(arr[:, 6].mean()),
                                 per_seed_acc=per_seed)
        out["sections"][key] = sec

    # ---------------- E9a char LM ----------------
    e9 = {}
    for sysname, pat in (("dfn_d64", "e9a_lmchar_d64_dfn_s%d"),
                         ("gru_d64", "e9a_lmchar_d64_gru_s%d"),
                         ("gru_d78_matched", "e9a_lmchar_d78_gru_s%d")):
        vals, per_seed = [], {}
        for s in (1, 2, 3):
            r = runs.get(pat % s)
            if r:
                ev = r["final_eval"]
                vals.append((ev["val_bpb"], ev["test_bpb"], ev["val_acc"],
                             r["train_tps"], r["peak_rss_mb"], r["train_wall_s"],
                             r["tokens_trained"]))
                per_seed[s] = ev["test_bpb"]
        if vals:
            arr = np.array(vals)
            e9[sysname] = dict(
                val_bpb=fmt(mean_sd(arr[:, 0])), test_bpb=fmt(mean_sd(arr[:, 1])),
                val_acc=fmt(mean_sd(arr[:, 2])),
                train_tps_mean=float(arr[:, 3].mean()),
                peak_rss_mb=float(arr[:, 4].mean()),
                train_wall_s_mean=float(arr[:, 5].mean()),
                tokens_mean=float(arr[:, 6].mean()), per_seed_test_bpb=per_seed)
    out["sections"]["E9a_lm_char"] = e9

    # ---------------- output-head study / optimizer / E10 ----------------
    misc = {}
    for name in ("viii_lmword_full_dfn_s1", "viii_lmword_sampled_dfn_s1",
                 "e9a_lmchar_d64_dfn_s1", "opt_lmchar_sgd_dfn_s1",
                 "e10_lmchar_d32_dfn_s1", "e10_lmchar_d96_dfn_s1",
                 "e10_lmchar_d32_gru_s1", "e10_lmchar_d96_gru_s1"):
        r = runs.get(name)
        if r:
            ev = r["final_eval"]
            misc[name] = dict(test_bpb=ev.get("test_bpb"), val_bpb=ev.get("val_bpb"),
                              train_tps=r["train_tps"], peak_rss_mb=r["peak_rss_mb"],
                              tokens=r["tokens_trained"], V=r["V"], d=r["d"],
                              head=r.get("head"), optimizer=r.get("optimizer"),
                              params=r["params"],
                              train_wall_s=r["train_wall_s"])
    out["sections"]["misc_pilots"] = misc

    with open(os.path.join(BASE, "results", "summary.json"), "w") as f:
        json.dump(out, f, indent=1)

    # markdown summary
    lines = ["# WU4 aggregate summary (auto-generated from run records)\n"]
    for key, sec in out["sections"].items():
        lines.append(f"## {key}\n")
        lines.append("```json")
        lines.append(json.dumps(sec, indent=1))
        lines.append("```\n")
    with open(os.path.join(BASE, "results", "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"aggregated {len(runs)} runs -> results/summary.json, results/summary.md")


if __name__ == "__main__":
    main()
