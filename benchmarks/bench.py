"""Sustained-throughput and generation benchmarks (directive Part X).

- bench_train: sustained training tokens/s over a declared window (re-run of a
  training run boundary-to-boundary; wall-clock from the run record is the
  binding sustained figure).
- bench_generate: generation tokens/s on a final checkpoint (separate measurement;
  never combined with training throughput).
- bench_memory: peak RSS + analytical memory-traffic-per-token table.

Usage examples:
  python3 benchmarks/bench.py generate --ckpt checkpoints/e9a_lmchar_d64_dfn_s1.npz \
      --arch dfn --n 400 --task lm_char
  python3 benchmarks/bench.py traffic --arch dfn --d 64 --V 65
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import dfn, gru  # noqa: E402
from model.ops import analytic_dfn_window, analytic_gru_window  # noqa: E402


def bench_generate(ckpt, arch, n, task="lm_char", temperature=0.8, seed=1):
    import model.generate as G
    model = dfn if arch == "dfn" else gru
    params = G._load_params(ckpt)
    d = params["E"].shape[1]
    V = params["E"].shape[0]
    tok = G._fit_tokenizer(task, None)
    ids = tok.encode(b"First Citizen:")
    state = model.zero_state(1, d)
    h_seq, cache = model.forward_window(params, ids[None, :], state, _NULL)
    state = _state_from(cache)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    last = h_seq[0, -1] @ params["E"].T
    for _ in range(n):
        logits = last.astype(np.float64)
        logits -= logits.max()
        p = np.exp(logits / temperature)
        p /= p.sum()
        nxt = int(rng.choice(V, p=p))
        h_seq, cache = model.forward_window(
            params, np.array([[nxt]], dtype=np.int32), state, _NULL)
        state = _state_from(cache)
        last = h_seq[0, -1] @ params["E"].T
    wall = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {"arch": arch, "d": int(d), "V": int(V), "n_tokens": n,
            "gen_wall_s": round(wall, 3), "gen_tokens_per_s": round(n / wall, 1),
            "peak_rss_mb": round(rss, 1), "state_scalars": int(model.state_size(d))}


def _state_from(cache):
    if "S_list" in cache:
        return {"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
    return {"h": cache["h_list"][-1]}


class _NullOps:
    enabled = False

    def add(self, **kw):
        pass


_NULL = _NullOps()


def bench_traffic(arch, d, V, B=32, T=64):
    """Analytical memory-traffic-per-token table (declared float32 patterns)."""
    def m(n):
        return n * 4
    if arch == "dfn":
        weights_read = m(9 * d * d + d)          # Wq,Wk,Wv,Wz,Wh,Uh + E row + gates
        state_rw = m(2 * d * d + 2 * d)          # S read + write, h read + write
        head_read = m(V * d)
        params_total = m(V * d + 9 * d * d)
        train_act = m((T + 1) * B * (d * d + d) + T * B * (6 * d + 3)) / (B * T)
    else:
        weights_read = m(6 * d * d + d)
        state_rw = m(2 * d)
        head_read = m(V * d)
        params_total = m(V * d + 6 * d * d)
        train_act = m((T + 1) * B * d) / (B * T)
    out = {
        "arch": arch, "d": d, "V": V,
        "inference_weight_bytes_per_token": weights_read,
        "inference_state_bytes_per_token": state_rw,
        "inference_head_bytes_per_token": head_read,
        "inference_total_bytes_per_token_est": weights_read + state_rw + head_read,
        "persistent_param_bytes": params_total,
        "persistent_state_bytes": m(d * d + d) if arch == "dfn" else m(d),
        "training_activation_bytes_per_token_est": round(train_act, 1),
        "optimizer_state_bytes": 2 * params_total,
        "method": "ANALYTICAL ESTIMATE (declared access patterns, float32); "
                  "not measured with hardware counters",
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--arch", required=True)
    g.add_argument("--n", type=int, default=400)
    g.add_argument("--task", default="lm_char")
    g.add_argument("--out", default=None)
    t = sub.add_parser("traffic")
    t.add_argument("--arch", required=True)
    t.add_argument("--d", type=int, default=64)
    t.add_argument("--V", type=int, default=65)
    t.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "generate":
        res = bench_generate(args.ckpt, args.arch, args.n, args.task)
    else:
        res = bench_traffic(args.arch, args.d, args.V)
    print(json.dumps(res, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
