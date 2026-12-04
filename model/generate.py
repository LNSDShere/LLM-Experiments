"""Autoregressive generation from a trained (or freshly initialized) model.

Runs fully offline: NumPy only, no network access (verified by tests OFF-1).
The recurrent state is bounded (d^2 + d scalars for DFN-1, d for GRU).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import dfn, gru  # noqa: E402


def _load_params(path):
    z = np.load(path, allow_pickle=False)
    return {k[2:]: z[k] for k in z.files if k.startswith("p_")}


def _small_tokenizer():
    """Fallback alphabet for offline smoke tests (no corpus needed)."""
    from model.tokenizer import _SmallTokenizer
    return _SmallTokenizer()


def _fit_tokenizer(task, data_dir):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dd = data_dir or os.path.join(base, "data")
    from model.tokenizer import CharTokenizer, WordTokenizer
    if task == "lm_char":
        with open(os.path.join(dd, "tiny_shakespeare.txt"), "rb") as f:
            raw = f.read()
        return CharTokenizer().fit(raw[:1_107_394])
    if task == "lm_word":
        with open(os.path.join(dd, "tiny_shakespeare.txt"), "rb") as f:
            raw = f.read()
        return WordTokenizer(4096).fit(raw[:1_107_394])
    raise ValueError(f"task {task} has no free-generation mode")


def generate(task="lm_char", arch="dfn", d=64, seed=1, prompt="First Citizen:",
             n_tokens=200, ckpt=None, data_dir=None, temperature=1.0,
             offline_small=False):
    model = dfn if arch == "dfn" else gru
    if offline_small or task not in ("lm_char", "lm_word"):
        tok = _small_tokenizer()
    else:
        tok = _fit_tokenizer(task, data_dir)
    if ckpt is not None and os.path.exists(ckpt):
        params = _load_params(ckpt)
        d = params["E"].shape[1]
        V = params["E"].shape[0]
    else:
        params = model.init_params(tok.vocab, d, seed)
        V = tok.vocab
    ids = tok.encode(prompt.encode() if isinstance(prompt, str) else prompt)
    if len(ids) == 0:
        ids = np.array([1], dtype=np.int32)
    state = model.zero_state(1, d)
    h_seq, cache = model.forward_window(params, ids[None, :], state, _NULLOPS)
    if arch == "dfn":
        state = {"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
    else:
        state = {"h": cache["h_list"][-1]}
    rng = np.random.default_rng(seed)
    out_ids = []
    logits_norm = []
    last_logits = h_seq[0, -1] @ params["E"].T
    for i in range(n_tokens):
        logits = last_logits.astype(np.float64)
        logits -= logits.max()
        if temperature <= 0:
            nxt = int(np.argmax(logits))
        else:
            p = np.exp(logits / temperature)
            p /= p.sum()
            nxt = int(rng.choice(V, p=p))
        out_ids.append(nxt)
        h_seq, cache = model.forward_window(
            params, np.array([[nxt]], dtype=np.int32), state, _NULLOPS)
        if arch == "dfn":
            state = {"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
        else:
            state = {"h": cache["h_list"][-1]}
        last_logits = h_seq[0, -1] @ params["E"].T
        ln = np.linalg.norm(last_logits.astype(np.float64))
        logits_norm.append(float(ln / (np.linalg.norm(last_logits.astype(np.float64)) + 1e-9) * ln))
    text = tok.decode(np.array(out_ids, dtype=np.int32))
    return dict(tokens=out_ids, text=text.decode("utf-8", "replace"),
                logits_norm=logits_norm[:5], vocab=int(V), d=int(d),
                state_scalars=int(model.state_size(d)))


class _NullOps:
    enabled = False

    def add(self, **kw):
        pass


_NULLOPS = _NullOps()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lm_char")
    ap.add_argument("--arch", default="dfn", choices=["dfn", "gru"])
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prompt", default="First Citizen:")
    ap.add_argument("--n-tokens", type=int, default=200)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = generate(task=args.task, arch=args.arch, d=args.d, seed=args.seed,
                   prompt=args.prompt, n_tokens=args.n_tokens, ckpt=args.ckpt,
                   temperature=args.temperature)
    print(res["text"])
    if args.out:
        import json
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
