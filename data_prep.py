#!/usr/bin/env python3
"""LNS-1 data layer: corpus build, deterministic splits, synthetic RECALL probe,
and measured n-gram baselines (uniform/unigram/bigram/trigram).

Everything is deterministic and locally reproducible. Source texts: Project
Gutenberg (public domain in the US; redistribution permitted). SHA-256 of every
artifact is recorded in corpus/MANIFEST.txt.

Run:  python3 data_prep.py            # builds corpus/ if missing, then baselines
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")

PG_IDS = [1342, 84, 1661, 11]  # Pride&Prejudice, Frankenstein, Sherlock, Alice
PG_URL = "https://www.gutenberg.org/cache/epub/{eid}/pg{eid}.txt"
SEED = 20261205

TRAIN_FRAC, VAL_FRAC = 0.90, 0.05  # test = remaining 0.05


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_pg(raw: bytes) -> bytes:
    """Strip PG boilerplate: keep text between the START/END markers."""
    s = raw.find(b"*** START OF THE PROJECT GUTENBERG EBOOK")
    e = raw.find(b"*** END OF THE PROJECT GUTENBERG EBOOK")
    if s < 0 or e < 0:
        raise RuntimeError("PG markers not found")
    return raw[s:e]


def build_corpus():
    os.makedirs(CORPUS, exist_ok=True)
    manifest = {"source": "Project Gutenberg (public domain)", "texts": []}
    parts = []
    for eid in PG_IDS:
        dest = os.path.join(CORPUS, f"pg{eid}_raw.txt")
        if not os.path.exists(dest):
            import urllib.request

            urllib.request.urlretrieve(PG_URL.format(eid=eid), dest)
        body = strip_pg(open(dest, "rb").read())
        keep = os.path.join(CORPUS, f"pg{eid}_body.txt")
        with open(keep, "wb") as f:
            f.write(body)
        manifest["texts"].append(
            {"id": eid, "raw_sha256": sha256(dest), "body_bytes": len(body),
             "body_sha256": sha256(keep)}
        )
        parts.append(body)
    full = b"\n\n".join(parts)
    # deterministic contiguous splits (byte-level LM; reset protocol handles boundaries)
    n = len(full)
    i1, i2 = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    for name, seg in [("train.txt", full[:i1]), ("val.txt", full[i1:i2]), ("test.txt", full[i2:])]:
        with open(os.path.join(CORPUS, name), "wb") as f:
            f.write(seg)
    build_probe()
    manifest["full_bytes"] = n
    manifest["splits"] = {
        "train": i1, "val": i2 - i1, "test": n - i2,
        "rule": f"contiguous {TRAIN_FRAC:.2f}/{VAL_FRAC:.2f}/rest of the concatenated stream",
    }
    manifest["sha256"] = {k: sha256(os.path.join(CORPUS, k)) for k in
                          ["train.txt", "val.txt", "test.txt", "probe_train.txt", "probe_val.txt"]}
    with open(os.path.join(CORPUS, "MANIFEST.txt"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest, indent=1))


# ---------------- synthetic long-range RECALL probe ----------------
# Episode:  b"SET " + code(8 hex) + b"\n" + filler(64-384 B) + b"RECALL " + code + b"\n"
# Scored region: the 8 code bytes after b"RECALL " (must be predicted from the
# bounded state carrying the code across the filler gap).

FILLER_WORDS = (
    "the of and to a in that is was he for it with as his on be at by i this had not "
    "are but from or have an they which one you all were her when there if more no "
    "she out do we so what up said about into than them can only other time some new "
    "these two may then do first any my now such like our over man me even most made "
    "after also did many before must through back years where much your way well down"
).split()


def _code(rng):
    return "".join(rng.choice(list("0123456789abcdef"), size=8))


def _episode(rng):
    code = _code(rng)
    nwords = int(rng.integers(14, 70))  # ~64-384 bytes of filler
    filler = " ".join(rng.choice(FILLER_WORDS, size=nwords))
    return (b"SET " + code.encode() + b"\n" + filler.encode() + b"\n"
            + b"RECALL " + code.encode() + b"\n")


def build_probe(n_train=400, n_val=120):
    rng = np.random.default_rng(SEED)
    tr = b"".join(_episode(rng) for _ in range(n_train))
    va = b"".join(_episode(rng) for _ in range(n_val))
    with open(os.path.join(CORPUS, "probe_train.txt"), "wb") as f:
        f.write(tr)
    with open(os.path.join(CORPUS, "probe_val.txt"), "wb") as f:
        f.write(va)
    return tr, va


# ---------------- measured n-gram baselines ----------------
def _nll_bytes(logp_fn, data):
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    tot, n = 0.0, 0
    for k in range(1, len(data)):
        tot -= logp_fn(arr, k)
        n += 1
    return tot / max(n, 1)


def baselines(train_b, val_b, test_b):
    """Empirical unigram; bigram MLE with unigram backoff; trigram MLE with
    stupid-backoff to bigram (-0.5 log penalty). Counts from TRAIN only;
    NLL measured on held-out val/test."""
    train = np.frombuffer(train_b, dtype=np.uint8).astype(np.int64)
    uni_cnt = np.bincount(train, minlength=256).astype(np.float64)
    uni = (uni_cnt + 1e-9) / (uni_cnt.sum() + 1e-9 * 256)
    log_uni = np.log(uni)

    bi_cnt = np.zeros((256, 256))
    np.add.at(bi_cnt, (train[:-1], train[1:]), 1.0)
    bi_hist = bi_cnt.sum(axis=1, keepdims=True)
    log_bi = np.log((bi_cnt + 1e-9) / (bi_hist + 1e-9 * 256))

    tri_cnt = {}
    tri_hist = {}
    for a, b, c in zip(train[:-2], train[1:-1], train[2:]):
        key = (a, b)
        tri_cnt[key] = tri_cnt.get(key, 0) + 1
        tri_hist[key] = tri_hist.get(key, 0) + 1

    def logp_uni(arr, k):
        return float(log_uni[arr[k]])

    def logp_bi(arr, k):
        # back off to unigram when the history pair never occurred in train
        if bi_hist[arr[k - 1], 0] <= 1e-8:
            return float(log_uni[arr[k]])
        return float(log_bi[arr[k - 1], arr[k]])

    def logp_tri(arr, k):
        if k >= 2:
            h = (arr[k - 2], arr[k - 1])
            c = tri_cnt.get(h)
            if c:
                p = c / tri_hist[h]
                return float(np.log(p)) - 0.5  # stupid-backoff penalty
        return logp_bi(arr, k)

    out = {"metric": "nats/byte, held-out, counts from train split only",
           "backoff": "bigram->unigram (unseen history); trigram->bigram (-0.5)"}
    for name, data in [("val", val_b), ("test", test_b)]:
        out[f"{name}_uniform_nats"] = float(np.log(256.0))
        out[f"{name}_unigram_nats"] = _nll_bytes(logp_uni, data)
        out[f"{name}_bigram_nats"] = _nll_bytes(logp_bi, data)
        out[f"{name}_trigram_nats"] = _nll_bytes(logp_tri, data)
    return out


def splits():
    tr = open(os.path.join(CORPUS, "train.txt"), "rb").read()
    va = open(os.path.join(CORPUS, "val.txt"), "rb").read()
    te = open(os.path.join(CORPUS, "test.txt"), "rb").read()
    return tr, va, te


PROBE_TR = os.path.join(CORPUS, "probe_train.txt")
PROBE_VA = os.path.join(CORPUS, "probe_val.txt")


if __name__ == "__main__":
    if not os.path.exists(os.path.join(CORPUS, "MANIFEST.txt")) or "--rebuild" in sys.argv:
        build_corpus()
    tr, va, te = splits()
    res = baselines(tr, va, te)
    with open(os.path.join(CORPUS, "baselines.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
