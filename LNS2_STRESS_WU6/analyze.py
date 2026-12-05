#!/usr/bin/env python3
"""WU6 — read every experiment log, compute the percentage scorecard, emit
logs/E6_scorecard.json. Every number here is derived from measured JSONs."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BIGRAM_VAL = 2.4012  # held-out bigram baseline from lns1 corpus/baselines.json


def load(name):
    with open(os.path.join(HERE, "logs", name)) as f:
        return json.load(f)


def main():
    e1_gru = load("E1_gru128_s1234.json")
    e1_tf = load("E1_transformer_s1234.json")            # frozen schedule
    e1_tf_std = load("E1_transformer_s1234_standard.json")
    l1_gru = load("E2_L1_gru128_s1234.json")
    l1_tf = load("E2_L1_transformer_s1234.json")
    l2_gru = load("E2_L2_gru128_s1234.json")
    l2_tf = load("E2_L2_transformer_s1234.json")
    l4_gru = load("E2_L4_gru128_s1234.json")
    l4_tf = load("E2_L4_transformer_s1234.json")          # --noeval probe
    l3_gru = load("E2_L3_gru128_s1234.json")
    e3 = load("E3_decode_race.json")
    e4 = load("E4_profile.json")

    sc = {}

    # ---- E1 race ----
    sc["E1"] = {
        "gru": {k: e1_gru[k] for k in ("train_wall_s", "train_tokens_per_sec", "val_nats",
                                       "test_nats", "peak_rss_mb", "val_eval_s", "test_eval_s")},
        "tf_frozen": {k: e1_tf[k] for k in ("train_wall_s", "train_tokens_per_sec", "val_nats",
                                            "test_nats", "peak_rss_mb")},
        "tf_standard": {k: e1_tf_std[k] for k in ("train_wall_s", "val_nats")},
        "pct": {
            "train_time_reduction_pct": 100 * (1 - e1_gru["train_wall_s"] / e1_tf["train_wall_s"]),
            "speedup_x": e1_tf["train_wall_s"] / e1_gru["train_wall_s"],
            "throughput_gain_pct": 100 * (e1_gru["train_tokens_per_sec"] / e1_tf["train_tokens_per_sec"] - 1),
            "val_nll_reduction_pct": 100 * (1 - e1_gru["val_nats"] / e1_tf["val_nats"]),
            "rss_reduction_pct": 100 * (1 - e1_gru["peak_rss_mb"] / e1_tf["peak_rss_mb"]),
            "bigram_margin_gru_pct": 100 * (1 - e1_gru["val_nats"] / BIGRAM_VAL),
            "bigram_margin_tf_pct": 100 * (1 - e1_tf["val_nats"] / BIGRAM_VAL),
        },
    }

    # ---- E2 long-context training ----
    def pair(cfg, gru, tf):
        return {
            cfg: {
                "gru_tps": gru["train_tokens_per_sec"], "tf_tps": tf["train_tokens_per_sec"],
                "speedup_x": gru["train_tokens_per_sec"] / tf["train_tokens_per_sec"],
                "time_reduction_pct": 100 * (1 - gru["train_wall_s"] / tf["train_wall_s"]),
                "gru_rss_mb": gru["peak_rss_mb"], "tf_rss_mb": tf["peak_rss_mb"],
                "rss_ratio_x": tf["peak_rss_mb"] / gru["peak_rss_mb"],
                "gru_val": gru.get("val_nats"), "tf_val": tf.get("val_nats"),
            }}
    sc["E2_L1"] = pair("T1024", l1_gru, l1_tf)
    sc["E2_L2"] = pair("T4096", l2_gru, l2_tf)
    sc["E2_L4"] = {"T8192": {"gru_tps": l4_gru["train_tokens_per_sec"], "gru_rss_mb": l4_gru["peak_rss_mb"],
                             "tf_tps": l4_tf["train_tokens_per_sec"], "tf_rss_mb": l4_tf["peak_rss_mb"],
                             "tf_status": "training only; eval pass OOM-killed on 4 GB; full pipeline infeasible",
                             "speedup_x": l4_gru["train_tokens_per_sec"] / l4_tf["train_tokens_per_sec"]}}
    sc["E2_L3"] = {"T16384": {"gru_tps": l3_gru["train_tokens_per_sec"], "gru_rss_mb": l3_gru["peak_rss_mb"],
                              "gru_val": l3_gru["val_nats"], "tf_status": "IMPOSSIBLE: attention workspace "
                                                                    "48*T^2 bytes = 12.2 GB > machine RAM"}}

    # ---- E3 decode ----
    dec = []
    for r in e3["rows"]:
        dec.append({"ctx": r["ctx"],
                    "gru_tok_s": round(r["gru_decode_tok_per_s"]),
                    "tf_tok_s": round(r["tf_decode_tok_per_s"]),
                    "speedup_x": round(r["gru_decode_tok_per_s"] / r["tf_decode_tok_per_s"], 2),
                    "prefill_speedup_x": round(r["gru_prefill_bytes_per_s"] / r["tf_prefill_bytes_per_s"], 1),
                    "tf_kv_bytes": r["tf_kv_cache_bytes"],
                    "tf_macs": r["tf_macs_per_token"], "gru_macs": r["gru_macs_per_token"],
                    "macs_advantage_x": round(r["tf_macs_per_token"] / r["gru_macs_per_token"], 2)})
    sc["E3_decode"] = dec

    # ---- E4 profile ----
    sc["E4"] = e4

    with open(os.path.join(HERE, "logs", "E6_scorecard.json"), "w") as f:
        json.dump(sc, f, indent=1)
    print(json.dumps(sc["E1"]["pct"], indent=1))
    print("saved logs/E6_scorecard.json")


if __name__ == "__main__":
    main()
