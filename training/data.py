"""Data pipeline: corpus splits + frozen task generators (WU4).

All generators are deterministic given their declared seeds. Ceilings and
baselines are computed analytically from TRAIN data only (no leakage; tested).

Frozen corpus split (Tiny Shakespeare, 1,115,394 bytes,
SHA-256 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed):
    train = bytes [0, 1,107,394)        (1,107,394 bytes)
    test  = bytes [1,107,394, 1,111,394)  (4,000 bytes)
    val   = bytes [1,111,394, 1,115,394)  (4,000 bytes, the tail)
"""
from __future__ import annotations

import numpy as np

CORPUS_BYTES = 1_115_394
SPLIT_TRAIN_END = 1_107_394
SPLIT_TEST_END = 1_111_394
LM_EVAL_WARMUP = 32  # unscored warmup tokens per eval stream (declared)


def load_corpus(data_dir):
    import os
    path = os.path.join(data_dir, "tiny_shakespeare.txt")
    with open(path, "rb") as f:
        raw = f.read()
    assert len(raw) == CORPUS_BYTES, f"corpus size mismatch: {len(raw)}"
    return {
        "train": raw[:SPLIT_TRAIN_END],
        "test": raw[SPLIT_TRAIN_END:SPLIT_TEST_END],
        "val": raw[SPLIT_TEST_END:],
    }


# ---------------------------------------------------------------------------
# Language-model stream batching
# ---------------------------------------------------------------------------

def lm_train_batch(train_tokens, rng, B, T):
    """(B, T) windows of inputs and next-token targets from the train stream."""
    starts = rng.integers(0, len(train_tokens) - T - 1, size=B)
    idx = starts[:, None] + np.arange(T + 1)[None, :]
    win = train_tokens[idx]                       # (B, T+1)
    return win[:, :-1].astype(np.int32), win[:, 1:].astype(np.int32)


# ---------------------------------------------------------------------------
# E1 — higher-order Markov chains (k in {1,2,4}, 16 symbols)
# ---------------------------------------------------------------------------

MARKOV_SYM = 16


def markov_table(k, gen_seed):
    rng = np.random.default_rng(gen_seed)
    n_ctx = MARKOV_SYM ** k
    counts = rng.gamma(0.3, 1.0, size=(n_ctx, MARKOV_SYM)).astype(np.float64)
    return counts / counts.sum(axis=1, keepdims=True)


def markov_context_id(ctx, k):
    c = 0
    for s in ctx:
        c = c * MARKOV_SYM + int(s)
    return c


def markov_stream(table, k, n_tokens, seed, warmup_tokens=None):
    rng = np.random.default_rng(seed)
    out = np.zeros(n_tokens, dtype=np.int32)
    ctx = [0] * k
    for t in range(n_tokens):
        cid = markov_context_id(ctx, k)
        out[t] = rng.choice(MARKOV_SYM, p=table[cid])
        ctx = ctx[1:] + [int(out[t])]
    return out


def fit_markov_baseline(train_stream, k, sym=MARKOV_SYM, alpha=1e-3):
    """Order-k empirical transition counts with Laplace smoothing."""
    n_ctx = sym ** k
    counts = np.full((n_ctx, sym), alpha, dtype=np.float64)
    ctx = 0
    # rolling context id
    mod = sym ** k
    for t, s in enumerate(train_stream):
        if t >= k:
            counts[ctx, s] += 1.0
        ctx = (ctx * sym + int(s)) % mod
    probs = counts / counts.sum(axis=1, keepdims=True)
    return probs


def markov_eval_probs(probs, k, stream):
    """Per-position next-symbol probabilities under an order-k table."""
    sym = MARKOV_SYM
    mod = sym ** k
    n = len(stream) - k
    out = np.zeros((n, sym), dtype=np.float64)
    ctx = 0
    for t, s in enumerate(stream):
        if t < k:
            ctx = (ctx * sym + int(s)) % mod
            continue
        out[t - k] = probs[ctx]
        ctx = (ctx * sym + int(s)) % mod
    return out, stream[k:]


# ---------------------------------------------------------------------------
# E2a — Copy-64 (frozen spec v1.3.5 definition)
# ---------------------------------------------------------------------------

COPY_EP = 129          # 64 content + 1 delimiter + 64 answer
COPY_V = 65            # IDs 0..7 content, 8 delimiter, 9..64 inactive
COPY_EVAL_EPISODES = 40


def copy64_episode(rng):
    content = rng.integers(0, 8, size=64).astype(np.int32)
    ep = np.concatenate([content, [8], content]).astype(np.int32)
    mask = np.zeros(COPY_EP, dtype=np.float32)
    mask[65:] = 1.0
    return ep, mask


def copy64_train_batch(rng, B):
    rows, masks = [], []
    for _ in range(B):
        ep, mask = copy64_episode(rng)
        rows.append(ep); masks.append(mask)
    toks = np.stack(rows)                          # (B, 129)
    targets = np.stack([np.concatenate([r[1:], rng.integers(0, 8, size=1)])
                        for r in rows])            # last target = next episode's first token (frozen quirk)
    return toks, targets.astype(np.int32), np.stack(masks)


def copy64_eval_batch(rng, n_episodes=COPY_EVAL_EPISODES):
    rows, masks = [], []
    for _ in range(n_episodes):
        ep, mask = copy64_episode(rng)
        rows.append(ep); masks.append(mask)
    toks = np.stack(rows)
    # boundary target: first content token of a fresh episode
    nxt = rng.integers(0, 8, size=n_episodes).astype(np.int32)
    targets = np.stack([np.concatenate([r[1:], [nxt[i]]]) for i, r in enumerate(rows)])
    return toks, targets.astype(np.int32), np.stack(masks)


# ---------------------------------------------------------------------------
# E2b — delayed recall, variable delay (content = 64 symbols)
# ---------------------------------------------------------------------------

DR_CONTENT = 64
DR_SEP = 64
DR_Q0 = 65              # query tokens Q0..Q7 select content positions 0..7
DR_V = 65 + 8           # 73
DR_N_CONTENT = 8        # 8 content symbols per episode
DR_DELAYS = (8, 16, 32, 64)


def dr_episode(rng, delay):
    content = rng.integers(0, DR_CONTENT, size=DR_N_CONTENT).astype(np.int32)
    qi = int(rng.integers(0, DR_N_CONTENT))
    filler = rng.integers(0, DR_CONTENT, size=delay).astype(np.int32)
    ep = np.concatenate([content, [DR_SEP], filler, [DR_Q0 + qi]]).astype(np.int32)
    target = np.concatenate([ep[1:], [content[qi]]]).astype(np.int32)
    mask = np.zeros(len(ep), dtype=np.float32)
    mask[-1] = 1.0                               # scored: the answer position
    return ep, target, mask


def dr_train_batch(rng, B, delays=DR_DELAYS):
    rows, tgts, masks = [], [], []
    for _ in range(B):
        d = int(delays[rng.integers(0, len(delays))])
        ep, tg, mask = dr_episode(rng, d)
        rows.append(ep); tgts.append(tg); masks.append(mask)
    return _pad_stack(rows), _pad_stack(tgts).astype(np.int32), _pad_stack(masks)


def dr_eval_batch(rng, n_per_delay=50):
    rows, tgts, masks, delay_ids = [], [], [], []
    for d_i, d in enumerate(DR_DELAYS):
        for _ in range(n_per_delay):
            ep, tg, mask = dr_episode(rng, d)
            rows.append(ep); tgts.append(tg); masks.append(mask)
            delay_ids.append(d_i)
    return _pad_stack(rows), _pad_stack(tgts).astype(np.int32), _pad_stack(masks), np.array(delay_ids)


# ---------------------------------------------------------------------------
# E2c — associative recall (12 pairs, 16 keys, 16 values)
# ---------------------------------------------------------------------------

AR_KEYS = 16
AR_VALS = 16
AR_SEP = 32
AR_QUERY = 33
AR_V = 34
AR_NPAIRS = 12


def ar_episode(rng):
    keys = rng.choice(AR_KEYS, size=AR_NPAIRS, replace=False).astype(np.int32)
    vals = rng.integers(0, AR_VALS, size=AR_NPAIRS).astype(np.int32)
    qi = int(rng.integers(0, AR_NPAIRS))
    body = np.empty(2 * AR_NPAIRS, dtype=np.int32)
    body[0::2] = keys
    body[1::2] = vals
    ep = np.concatenate([body, [AR_SEP, AR_QUERY, keys[qi]]]).astype(np.int32)
    target = np.concatenate([ep[1:], [vals[qi]]]).astype(np.int32)
    mask = np.zeros(len(ep), dtype=np.float32)
    mask[-1] = 1.0
    return ep, target, mask


def ar_train_batch(rng, B):
    rows, tgts, masks = [], [], []
    for _ in range(B):
        ep, tg, mask = ar_episode(rng)
        rows.append(ep); tgts.append(tg); masks.append(mask)
    return _pad_stack(rows), _pad_stack(tgts).astype(np.int32), _pad_stack(masks)


def ar_eval_batch(rng, n=200):
    rows, tgts, masks = [], [], []
    for _ in range(n):
        ep, tg, mask = ar_episode(rng)
        rows.append(ep); tgts.append(tg); masks.append(mask)
    return _pad_stack(rows), _pad_stack(tgts).astype(np.int32), _pad_stack(masks)


def _pad_stack(rows):
    L = max(len(r) for r in rows)
    out = np.zeros((len(rows), L), dtype=np.int32)
    m = np.zeros((len(rows), L), dtype=np.float32)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def mask_from_rows(rows, L):
    m = np.zeros((len(rows), L), dtype=np.float32)
    for i, r in enumerate(rows):
        m[i, :len(r)] = 1.0
        m[i, len(r) - 1] = 1.0   # answer position stays scored
    return m


# ---------------------------------------------------------------------------
# Analytic baselines for the language model
# ---------------------------------------------------------------------------

def ngram_baselines(train_ids, val_ids, test_ids, V):
    import math
    def unigram_probs(ids):
        c = np.bincount(ids, minlength=V).astype(np.float64) + 1e-9
        return c / c.sum()

    def markov_probs(ids, order, V):
        n_ctx = V ** order
        if n_ctx > 4_000_000:
            return None
        counts = np.full((n_ctx, V), 1e-9)
        ctx = 0
        mod = V ** order
        for t, s in enumerate(ids):
            if t >= order:
                counts[ctx, s] += 1.0
            ctx = (ctx * V + int(s)) % mod
        return counts / counts.sum(axis=1, keepdims=True)

    def score(ids, probs_fn):
        nll, n = 0.0, 0
        acc = 0
        for t in range(1, len(ids)):
            p = probs_fn(ids, t)
            if p is None or p[ids[t]] <= 0:
                return None
            nll -= math.log(p[ids[t]])
            n += 1
            acc += int(int(np.argmax(p)) == ids[t])
        return {"bpb": nll / math.log(2) / n, "acc": acc / n, "scored": n}

    uni = unigram_probs(train_ids)

    def uni_fn(ids, t):
        return uni

    # order-1 (bigram) table
    bg_counts = np.full((V, V), 1e-9)
    for t in range(1, len(train_ids)):
        bg_counts[train_ids[t - 1], train_ids[t]] += 1.0
    bg = bg_counts / bg_counts.sum(axis=1, keepdims=True)

    def bg_fn(ids, t):
        return bg[ids[t - 1]]

    out = {
        "uniform": {"bpb": math.log(V) / math.log(2)},
        "unigram": score(val_ids, uni_fn),
        "bigram_val": score(val_ids, bg_fn),
    }
    # test-tail scoring for the frozen report
    out["unigram_test"] = score(test_ids, uni_fn)
    out["bigram_test"] = score(test_ids, bg_fn)
    return out


OPS_OFF = None  # set by trainer; used only as a disabled counter placeholder


class _DisabledOps:
    enabled = False

    def add(self, **kw):
        pass

    def reset(self):
        pass

    def as_dict(self):
        return {}


OPS_OFF = _DisabledOps()
