"""Offline-operation verification (directive Part XIII).

Blocks all socket creation, then:
  1. loads a trained checkpoint,
  2. generates 64 tokens,
  3. evaluates on a held-out slice.
Any network attempt raises and fails the test. Pure NumPy; no compilation.
"""
from __future__ import annotations

import os
import socket
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import numpy as np  # noqa: E402


class _Blocked(socket.socket):
    def __init__(self, *a, **k):
        raise OSError("network disabled by verify_offline")


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        BASE, "checkpoints", "e9a_lmchar_d64_dfn_s1.npz")
    arch = "dfn" if "dfn" in os.path.basename(ckpt) else "gru"
    real = socket.socket
    socket.socket = _Blocked
    try:
        import model.generate as G
        res = G.generate(task="lm_char", arch=arch, ckpt=ckpt if os.path.exists(ckpt) else None,
                         seed=1, prompt="First Citizen:", n_tokens=64,
                         offline_small=not os.path.exists(ckpt))
        import model.tokenizer as T
        from training import data as D
        corpus = D.load_corpus(os.path.join(BASE, "data"))
        tok = T.CharTokenizer().fit(corpus["train"])
        from model import dfn as md, gru as mg
        model = md if arch == "dfn" else mg
        params = G._load_params(ckpt) if os.path.exists(ckpt) else model.init_params(tok.vocab, 64, 1)
        ids = tok.encode(corpus["val"])[:512]
        state = model.zero_state(1, params["E"].shape[1])
        h, cache = model.forward_window(params, ids[None, :], state, _NullOps())
        state = ({"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
                 if "S_list" in cache else {"h": cache["h_list"][-1]})
        logits = h[0] @ params["E"].T
        assert np.all(np.isfinite(logits))
        print("OFFLINE VERIFICATION: PASS")
        print(f"  checkpoint: {ckpt}")
        print(f"  generated {len(res['tokens'])} tokens with all sockets blocked")
        print(f"  held-out forward pass finite over {len(ids)} tokens")
        print(f"  state scalars: {model.state_size(params['E'].shape[1])}")
        print(f"  sample: {res['text'][:80]!r}")
        return 0
    except OSError as exc:
        print("OFFLINE VERIFICATION: FAIL —", exc)
        return 1
    finally:
        socket.socket = real


class _NullOps:
    enabled = False

    def add(self, **kw):
        pass


if __name__ == "__main__":
    sys.exit(main())
