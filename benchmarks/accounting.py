"""Generate COMPUTATIONAL_ACCOUNTING numbers from run records + analytic ops.

Writes results/accounting.json (machine-readable) and prints the tables that
docs/COMPUTATIONAL_ACCOUNTING.md cites. Measured values come from run records;
analytic values from model/ops.py. Measured vs estimated are kept separate.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from model.ops import (analytic_dfn_window, analytic_gru_window,  # noqa: E402
                       analytic_dfn_core_inference, analytic_gru_core_inference)


def load(name):
    p = os.path.join(BASE, "results", name + ".json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def main():
    out = {}
    # ---- inference arithmetic per token (analytic, exact) ----
    V_char = 65
    d = 64
    dfn_mm, dfn_r1 = analytic_dfn_core_inference(d, V_char)
    gru_mm = analytic_gru_core_inference(d, V_char)
    gru_mm78 = analytic_gru_core_inference(78, V_char)
    out["inference_analytic"] = {
        "dfn_d64": {"mm_mac": dfn_mm, "rank1": dfn_r1,
                    "total_mul_ops": dfn_mm + dfn_r1},
        "gru_d64": {"mm_mac": gru_mm, "rank1": 0, "total_mul_ops": gru_mm},
        "gru_d78_matched": {"mm_mac": gru_mm78, "rank1": 0, "total_mul_ops": gru_mm78},
        "ratios": {"dfn/gru_d64_mm": dfn_mm / gru_mm,
                   "dfn/gru_d64_incl_rank1": (dfn_mm + dfn_r1) / gru_mm,
                   "dfn/gru_d78_mm": dfn_mm / gru_mm78},
        "note": "analytic, exact; site-verified by OPC-1/OPC-2",
    }
    # output-head cost at V in {4096, 8192, 16384}
    out["output_head_cost"] = {}
    for V in (4096, 8192, 16384):
        out["output_head_cost"][f"V={V}"] = {
            "full_tied_softmax_mm_mac": V * d,
            "hierarchical_2level_mm_mac_est": int(2 * d * math_sqrt(V)),
            "ratio_to_dfn_core_mm": (V * d) / dfn_mm,
        }

    # ---- training arithmetic per token (analytic windows at main config) ----
    B, T, N = 32, 64, 2048
    dfn_win = analytic_dfn_window(B, T, d, V_char, N)
    gru_win = analytic_gru_window(B, T, d, V_char, N)
    out["training_window_analytic"] = {
        "dfn_d64_per_window": dfn_win,
        "gru_d64_per_window": gru_win,
        "per_scored_token": {k: dfn_win[k] / N for k in dfn_win},
        "note": f"window B={B}, T={T}, N={N} scored; backward included; optimizer excluded",
    }

    # ---- measured runs ----
    runs = {}
    for f in sorted(glob.glob(os.path.join(BASE, "results", "*.json"))):
        name = os.path.basename(f)[:-5]
        if name.startswith("calib") or "invalidated" in f:
            continue
        runs[name] = json.load(open(f))

    def measured_row(name):
        r = runs.get(name)
        if r is None:
            return None
        opw = r.get("ops_totals_per_window", {})
        windows = r.get("ops_windows", 0)
        toks = r.get("ops_tokens_scored", 1)
        per_tok = {k: opw[k] / toks for k in opw} if toks else {}
        return {
            "tokens_trained": r["tokens_trained"],
            "updates": r["updates"],
            "train_wall_s": r["train_wall_s"],
            "train_tps": r["train_tps"],
            "peak_rss_mb": r["peak_rss_mb"],
            "params": r["params"],
            "param_bytes": r["param_bytes"],
            "state_scalars": r["state_scalars"],
            "ops_per_token_measured": {k: round(v, 1) for k, v in per_tok.items()},
            "ops_windows_counted": windows,
            "environment": r["environment"],
        }

    for name in ("e9a_lmchar_d64_dfn_s1", "e9a_lmchar_d64_gru_s1",
                 "e9a_lmchar_d78_gru_s1", "viii_lmword_full_dfn_s1",
                 "viii_lmword_sampled_dfn_s1", "opt_lmchar_sgd_dfn_s1",
                 "e10_lmchar_d32_dfn_s1", "e10_lmchar_d96_dfn_s1",
                 "e10_lmchar_d32_gru_s1", "e10_lmchar_d96_gru_s1"):
        row = measured_row(name)
        if row:
            out.setdefault("measured_runs", {})[name] = row

    with open(os.path.join(BASE, "results", "accounting.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["inference_analytic"], indent=1))
    print(json.dumps(out["output_head_cost"], indent=1))
    print("WROTE results/accounting.json")


def math_sqrt(x):
    return float(x) ** 0.5


if __name__ == "__main__":
    main()
