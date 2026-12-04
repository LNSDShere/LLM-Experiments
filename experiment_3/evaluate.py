#!/usr/bin/env python3
"""Evaluate the trained k-WTA sparse LM (Experiment 3).

- val/test loss (nats/byte) vs uniform/unigram/bigram baselines (shared protocol)
- long-range probe (optional secondary) vs its bigram baseline
- sparse-vs-dense execution equivalence check (gather == dense restricted to rows)
- wall-clock corroboration: sparse forward vs dense forward, batch 256
- writes logs/eval_results.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/z/my-project/data")
import eval_protocol as EP  # noqa: E402

from model import KWTANet  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = "/home/z/my-project/data"


def time_forward(fn, iters):
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


def main():
    ckpt = os.path.join(ROOT, "checkpoints", "model_final.npz")
    model, meta = KWTANet.load(ckpt)
    cfg = model.cfg

    train_b, val_b, test_b = EP.splits()
    base = EP.baselines(train_b, val_b)
    batch = int(cfg["eval_batch"])

    res = {"checkpoint": os.path.relpath(ckpt, ROOT), "meta": {k: v for k, v in meta.items() if k != "config"}}

    # ---- main val / test (streamed, constant 64B window, left-padded once) ----
    v_loss, _ = model.stream_eval(val_b, batch=batch)
    t_loss, _ = model.stream_eval(test_b, batch=batch)
    res["val_nats_per_byte"] = round(v_loss, 4)
    res["test_nats_per_byte"] = round(t_loss, 4)
    res["baselines_val"] = {k: round(v, 4) for k, v in base.items()}
    res["beats_bigram"] = bool(v_loss < base["bigram"])

    # ---- spec-budget checkpoint (step ~3000) ----
    b3 = os.path.join(ROOT, "checkpoints", "model_budget3000.npz")
    if os.path.exists(b3):
        m3, meta3 = KWTANet.load(b3)
        v3, _ = m3.stream_eval(val_b, batch=batch)
        res["val_nats_per_byte_budget3000"] = round(v3, 4)
        res["budget3000_meta_step"] = meta3.get("step")

    # ---- long-range probe (optional secondary) ----
    try:
        ptr = open(f"{DATA}/probe_longrange_train.txt", "rb").read()
        pva = open(f"{DATA}/probe_longrange_val.txt", "rb").read()
        pbase = EP.baselines(ptr, pva)
        pv, _ = model.stream_eval(pva, batch=batch)
        res["probe_val_nats_per_byte"] = round(pv, 4)
        res["probe_baselines"] = {k: round(v, 4) for k, v in pbase.items()}
    except OSError as e:
        res["probe_error"] = str(e)

    # ---- sparse == dense-execution equivalence on a real val batch ----
    vb = np.frombuffer(val_b[:512 * 65], np.uint8)
    pos = np.arange(512)
    win = np.lib.stride_tricks.sliding_window_view(vb, cfg["window"])[:512]
    tgt = vb[64:64 + 512]
    logits_s, _ = model.forward(np.ascontiguousarray(win))
    logits_d, idx1_d, idx2_d = model.forward_dense_execution(np.ascontiguousarray(win))
    logits_s2, c = model.forward(np.ascontiguousarray(win), need_cache=True)
    res["dense_equiv_max_abs_logit_diff"] = float(np.abs(logits_s2 - logits_d).max())
    res["dense_equiv_masks_identical"] = bool(np.array_equal(np.sort(c["idx1"], 1), np.sort(idx1_d, 1))
                                              and np.array_equal(np.sort(c["idx2"], 1), np.sort(idx2_d, 1)))

    # ---- wall-clock: sparse vs dense forward, batch 256 ----
    wb = np.frombuffer(val_b[:256 * 65], np.uint8)
    win256 = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(wb, cfg["window"])[:256])
    t_sparse = time_forward(lambda: model.forward_logits(win256), 30)
    t_dense = time_forward(lambda: model.forward_dense_execution(win256)[0], 10)
    res["fwd_batch256_sparse_s"] = round(t_sparse, 6)
    res["fwd_batch256_dense_s"] = round(t_dense, 6)
    res["fwd_wallclock_speedup_x"] = round(t_dense / t_sparse, 1)
    res["fwd_sparse_tok_per_s"] = round(256 / t_sparse, 1)
    res["fwd_dense_tok_per_s"] = round(256 / t_dense, 1)

    # ---- analytic op accounting (per token, single example) ----
    W, d1, d2, V, K1, K2 = model.W, model.d1, model.d2, model.V, model.K1, model.K2
    sparse_fwd = {"L1 gather-matvec": W * d1, "L2": K1 * d2, "readout": K2 * V}
    dense_fwd = {"L1 dense": W * V * d1, "L2": d1 * d2, "readout": d2 * V}
    sparse_bwd = {"dW1": W * d1, "dh1 (W2 rows)": K1 * d2, "dW2": K1 * d2,
                  "dh2 (W3 rows)": K2 * V, "dW3": K2 * V}
    dense_bwd = {"dW1": W * V * d1, "dh1": d1 * d2, "dW2": d1 * d2, "dh2": d2 * V, "dW3": d2 * V}
    upd_entries = {"W1": W * d1, "W2": K1 * d2, "W3": K2 * V, "biases": d1 + d2 + V}
    upd_ops = {k: v * int(cfg.get("adam_ops_per_entry", 7)) for k, v in upd_entries.items()}
    dense_upd_entries = model.total_params
    dense_upd_ops = dense_upd_entries * int(cfg.get("adam_ops_per_entry", 7))
    sf, df = sum(sparse_fwd.values()), sum(dense_fwd.values())
    sb, db_ = sum(sparse_bwd.values()), sum(dense_bwd.values())
    su, du = sum(upd_ops.values()), dense_upd_ops
    res["op_accounting_per_token"] = {
        "MACs_forward_sparse": sf, "MACs_forward_dense": df, "forward_cut_x": round(df / sf, 2),
        "MACs_backward_sparse": sb, "MACs_backward_dense": db_, "backward_cut_x": round(db_ / sb, 2),
        "update_ops_sparse": su, "update_ops_dense": du, "update_cut_x": round(du / su, 2),
        "train_ops_total_sparse": sf + sb + su, "train_ops_total_dense": df + db_ + du,
        "train_cut_x": round((df + db_ + du) / (sf + sb + su), 2),
        "inference_MACs_total_sparse": sf, "inference_MACs_total_dense": df,
        "inference_cut_x": round(df / sf, 2),
        "detail_sparse_fwd": sparse_fwd, "detail_sparse_bwd": sparse_bwd, "detail_upd": upd_ops,
    }
    # active params per token (forward-touched weights)
    res["active_weight_entries_per_token"] = W * d1 + K1 * d2 + K2 * V
    res["total_params"] = model.total_params
    res["weight_bytes_fp32"] = int(sum(p.nbytes for p in model.P.values()))
    res["state_bytes"] = {"persistent_window": KWTANet.STATE_PERSISTENT_BYTES,
                          "transient_workspace": KWTANet.STATE_TRANSIENT_BYTES,
                          "total_constant": KWTANet.STATE_TOTAL_BYTES}

    with open(os.path.join(ROOT, "logs", "eval_results.json"), "w") as f:
        json.dump(res, f, indent=2)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
