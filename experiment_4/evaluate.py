#!/usr/bin/env python3
"""Evaluate the trained ternary-weight LM (Experiment 4).

Produces logs/eval.json with:
  * val loss nats/byte, QUANTIZED deploy precision (the headline number)
  * val loss nats/byte, LATENT fp32 (quantization-gap table)
  * test loss (quantized), shared baselines (uniform/unigram/bigram)
  * nnz fraction + ANALYTIC executed-op accounting per token
  * deploy byte accounting (2-bit packed + fp16 scales vs fp32/fp16)
  * wall-clock microbenchmark: dense fp32 vs ternary-as-dense vs literal
    add/skip kernel (the honest NumPy caveat)
All numbers are MEASURED unless marked ANALYTIC in RESULTS.md.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import json
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/z/my-project/data")
import eval_protocol as EP
from model import Model, twn_quantize, reference_ternary_matvec, MAT_NAMES

CKPT = os.path.join(HERE, "checkpoints", "model_final.npz")
OUT = os.path.join(HERE, "logs", "eval.json")


def microbench(d=128, iters=2000, seed=7):
    """Wall-clock of ONE (d,d) matvec, three execution modes (same machine)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(d).astype(np.float32)
    W = (rng.standard_normal((d, d)) / np.sqrt(d)).astype(np.float32)
    S, alpha = twn_quantize(W, 0.7)
    Wq = alpha[:, None].astype(np.float32) * S.astype(np.float32)

    t0 = time.perf_counter()
    for _ in range(iters):
        y1 = v @ W.T
    t_dense = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        y2 = v @ Wq.T
    t_tern_dense = (time.perf_counter() - t0) / iters

    # semi-sparse: gather-add per row (closer to a real add/skip kernel)
    idx = [np.flatnonzero(S[r]).astype(np.int64) for r in range(d)]
    sgn = [S[r][idx_r].astype(np.float32) for r, idx_r in enumerate(idx)]
    t0 = time.perf_counter()
    reps = 200
    for _ in range(reps):
        y3 = np.empty(d, dtype=np.float32)
        for r in range(d):
            y3[r] = alpha[r] * float((v[idx[r]] * sgn[r]).sum())
    t_sparse = (time.perf_counter() - t0) / reps

    # literal scalar add/skip kernel (reference_ternary_matvec), few reps
    t0 = time.perf_counter()
    for _ in range(20):
        y4 = reference_ternary_matvec(S, alpha, v)
    t_scalar = (time.perf_counter() - t0) / 20

    ok1 = np.allclose(y2, y4, rtol=1e-4, atol=1e-4)
    ok2 = np.allclose(y3, y4, rtol=1e-5, atol=1e-5)
    return {"d": d, "iters": iters,
            "dense_fp32_s": t_dense, "ternary_dense_s": t_tern_dense,
            "gather_add_kernel_s": t_sparse, "literal_addskip_s": t_scalar,
            "ternary_vs_dense_wallclock_x": t_tern_dense / t_dense,
            "vectorized_matches_literal_kernel": bool(ok1 and ok2),
            "note": "NumPy favors dense vectorized code; the add/skip kernels "
                    "carry Python interpreter overhead a C scalar kernel would not have."}


def main():
    train_b, val_b, test_b = EP.splits()
    base = EP.baselines(train_b, val_b)
    model = Model.load(CKPT)

    t0 = time.perf_counter()
    val_q_reset = model.stream_nll(val_b, mode="saved", reset_blank_line=True)
    t_val = time.perf_counter() - t0
    val_q_noreset = model.stream_nll(val_b, mode="saved", reset_blank_line=False)
    val_latent = model.stream_nll(val_b, mode="latent", reset_blank_line=True)
    val_latent_scaled = model.stream_nll(val_b, mode="latent_scaled", reset_blank_line=True)
    test_q = model.stream_nll(test_b, mode="saved", reset_blank_line=True)

    # alpha vs mean|W| per matrix: how far the quantization magnitudes drift
    # from the raw latent magnitudes (explains the latent-fp eval gap)
    Q = model.quantize_all()
    alpha_ratio = {k: float(Q[k][1].mean() / np.abs(model.W[k]).mean()) for k in MAT_NAMES}
    nnz_per_matrix = {k: float((Q[k][0] != 0).mean()) for k in MAT_NAMES}

    # fp32-forward control (same init/seed, same data order, same steps,
    # no quantization in the forward): the correct reference for precision cost
    control = {}
    control_path = os.path.join(HERE, "checkpoints", "model_control.npz")
    if os.path.exists(control_path):
        ctl = Model.load(control_path)
        control["val_fp32"] = ctl.stream_nll(val_b, mode="latent", reset_blank_line=True)
        control["val_ptq_ternary"] = ctl.stream_nll(val_b, mode="saved", reset_blank_line=True)
        control["test_fp32"] = ctl.stream_nll(test_b, mode="latent", reset_blank_line=True)
        control["nnz_ptq"] = {k: float((ctl.quantize_all()[k][0] != 0).mean()) for k in MAT_NAMES}
    else:
        control["available"] = False

    ops = model.op_stats(mode="saved")
    byts = model.byte_stats()
    bench = microbench()

    out = {
        "checkpoint": CKPT,
        "model_step": model.step,
        "baselines_val": base,
        "val_quantized_reset": val_q_reset,
        "val_quantized_noreset": val_q_noreset,
        "val_latent_fp32": val_latent,
        "val_latent_fp32_alpha_scaled": val_latent_scaled,
        "quantization_gap_val": val_latent - val_q_reset,
        "test_quantized_reset": test_q,
        "alpha_to_mean_abs_ratio": alpha_ratio,
        "nnz_per_matrix": nnz_per_matrix,
        "fp_control": control,
        "val_eval_wall_sec": t_val,
        "ops": ops,
        "bytes": byts,
        "microbench": bench,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)

    print(f"== Experiment 4 (ternary weights) ==")
    print(f"val  QUANTIZED (deploy 2-bit): {val_q_reset:.4f} nats/byte   [reset@blank-line]")
    print(f"val  QUANTIZED (no reset)    : {val_q_noreset:.4f} nats/byte")
    print(f"val  LATENT fp32 (raw W)     : {val_latent:.4f} nats/byte   [optimizer substrate, see README]")
    print(f"val  LATENT fp32 alpha-scaled: {val_latent_scaled:.4f} nats/byte")
    if control.get("val_fp32") is not None:
        print(f"val  FP32-CONTROL (trained fp forward): {control['val_fp32']:.4f} nats/byte")
        print(f"val  FP32-CONTROL post-training ternarized (PTQ): {control['val_ptq_ternary']:.4f} nats/byte")
        print(f"test FP32-CONTROL            : {control['test_fp32']:.4f} nats/byte")
        print(f"precision cost (QAT quantized - fp control)     : {val_q_reset - control['val_fp32']:+.4f} nats/byte")
        print(f"PTQ cost (control PTQ - control fp)             : {control['val_ptq_ternary'] - control['val_fp32']:+.4f} nats/byte")
    print(f"quantization gap (latent-quant): {val_latent - val_q_reset:+.4f} nats/byte")
    print(f"test QUANTIZED               : {test_q:.4f} nats/byte")
    print(f"baselines: uniform {base['uniform']:.4f}  unigram {base['unigram']:.4f}  "
          f"bigram {base['bigram']:.4f}")
    print(f"nnz fraction: {ops['nnz_frac']*100:.1f}%   "
          f"ternary ops/token (ANALYTIC): {ops['matvec_adds_per_token']} matvec adds + "
          f"{ops['row_scales_per_token']} row-scales + {sum(ops['elementwise'].values())} elementwise "
          f"= {ops['total_arith_ops_token']} ops "
          f"({ops['ops_vs_dense_flops_frac']*100:.1f}% of dense {ops['dense_flops_token']} flops)")
    print(f"memory traffic/token (ANALYTIC): {ops['memory_traffic_bytes_packed']} B packed vs "
          f"{ops['memory_traffic_bytes_fp32']} B fp32 "
          f"(x{ops['memory_traffic_bytes_fp32']/ops['memory_traffic_bytes_packed']:.1f} cut)")
    print(f"dense fp equivalent: {ops['dense_macs_token']} MACs/token "
          f"({ops['dense_flops_token']} flops)")
    print(f"deploy bytes: {byts['deploy_total_bytes']} B "
          f"({byts['bits_per_param_effective']:.2f} bits/param eff.)  "
          f"fp32: {byts['fp32_total_bytes']} B  "
          f"cut x{byts['fp32_total_bytes']/byts['deploy_total_bytes']:.2f}")
    print(f"microbench (d=128 matvec): dense {bench['dense_fp32_s']*1e6:.1f} us, "
          f"ternary-as-dense {bench['ternary_dense_s']*1e6:.1f} us, "
          f"gather-add {bench['gather_add_kernel_s']*1e6:.1f} us, "
          f"literal add/skip {bench['literal_addskip_s']*1e6:.1f} us")
    print(f"state bytes: {model.state_bytes()} (sequence-length independent)")


if __name__ == "__main__":
    main()
