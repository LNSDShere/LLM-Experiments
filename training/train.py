"""WU4 trainer — shared by DFN-1 and GRU on all tasks.

Frozen conventions (spec C.6, protocol WU4):
  * frozen-leaf TBPTT for stream tasks (state carried, gradient truncated at
    window boundary); fresh zero state per window for episode tasks
  * Adam (lr 3e-3, beta 0.9/0.95) with 100-update warmup + cosine decay,
    or SGD+CM when --optimizer sgd
  * global-gradient-norm clip at 1.0
  * float32; mean CE over scored positions in the window
  * resumable checkpoints (params + optimizer state + RNG states)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import dfn, gru  # noqa: E402
from model.ops import OpsCounter  # noqa: E402
from training import data as D  # noqa: E402
from training.optim import make_optimizer, clip_grads, lr_schedule  # noqa: E402


# ---------------------------------------------------------------------------
# Head: full tied softmax + CE (shared), and a sampled-softmax variant
# ---------------------------------------------------------------------------

def head_full(h_seq, E, targets, mask, ops):
    """h_seq (B,T,d), E (V,d). Returns loss and gl (B,T,V)."""
    logits = h_seq @ E.T                                  # mm V*d per token
    B, T, V = logits.shape
    logits -= logits.max(axis=2, keepdims=True)
    e = np.exp(logits)                                    # nl V per token
    Z = e.sum(axis=2, keepdims=True)                      # ew_add V per token
    p = e / Z                                             # div V per token
    rows = np.arange(B)[:, None]
    cols = np.arange(T)[None, :]
    pt = p[rows, cols, targets]                           # gather
    nll = -np.log(np.maximum(pt, 1e-30)) * mask           # nl N, ew_mul N
    N = max(1.0, float(mask.sum()))
    loss = float(nll.sum() / N)
    gl = p
    gl[rows, cols, targets] -= 1.0                        # ew_add V per token
    gl *= (mask / N)[..., None]                           # ew_mul V per token
    ops.add(mm_mac=B * T * V * E.shape[1],
            ew_add=B * T * 2 * V, ew_mul=B * T * V + N,
            div=B * T * V, nl=B * T * V + N,
            ctl=B * T)
    return loss, gl.astype(np.float32)


def head_sampled(h_seq, E, targets, mask, sample_k, rng, ops):
    """Sampled-softmax training head (declared Part VIII alternative).
    Loss = -log sigmoid(z_c) - sum_neg log sigmoid(-z_j). Inference always uses
    the full softmax; this is a TRAINING-cost lever only."""
    B, T, d = h_seq.shape
    V = E.shape[0]
    hs = h_seq.reshape(-1, d)
    tg = targets.reshape(-1)
    mk = (mask.reshape(-1) > 0)
    idx = np.nonzero(mk)[0]
    P = len(idx)
    if P == 0:
        return 0.0, np.zeros((B, T, V), dtype=np.float32)
    h = hs[idx]                                           # (P, d)
    tc = tg[idx]
    En_c = E[tc]                                          # (P, d) target class vectors
    z_c = np.einsum('pd,pd->p', h, En_c)                  # mm d per scored
    negs = rng.integers(1, V, size=(P, sample_k))         # UNK excluded (id 0)
    En = E[negs]                                          # (P, K, d)
    z_n = np.einsum('pkd,pd->pk', En, h)                  # mm K*d per scored
    sig_c = 1.0 / (1.0 + np.exp(-z_c))
    sig_n = 1.0 / (1.0 + np.exp(-z_n))
    loss = float((-np.log(np.maximum(sig_c, 1e-30))
                  - np.log(np.maximum(1.0 - sig_n, 1e-30)).sum(axis=1)).mean())
    # gradients (z_c = h . E[t_c], z_j = h . E[n_j]):
    #   dL/dh    = (sig_c - 1) * E[t_c] + sum_j sig_j * E[n_j]
    #   dL/dE[t_c] += (sig_c - 1) * h ;  dL/dE[n_j] += sig_j * h
    gz_h_c = (sig_c - 1.0)[:, None] * En_c                 # (P, d) via E[t_c]
    gz_h_n = (sig_n[..., None] * En).sum(axis=1)  # sum_j sigma_j * E[n_j]
    # mean over scored positions (same 1/P convention as head_full's mask/N)
    Pn = float(P)
    grad_h = np.zeros((B * T, d), dtype=np.float32)
    grad_h[idx] = (gz_h_c + gz_h_n) / Pn
    grad_E = np.zeros_like(E)
    np.add.at(grad_E, tc, ((sig_c - 1.0)[:, None] * h) / Pn)
    np.add.at(grad_E, negs.reshape(-1),
              ((sig_n.reshape(-1))[:, None] * np.repeat(h, sample_k, axis=0)) / Pn)
    ops.add(mm_mac=P * (1 + sample_k) * d, ew_add=P * (1 + sample_k) * d,
            ew_mul=P * (1 + sample_k) * d, nl=P * (1 + sample_k), ctl=P * sample_k)
    return loss, (grad_h.reshape(B, T, d), grad_E)        # special return: dL/dh + dL/dE


# ---------------------------------------------------------------------------
# Task setup
# ---------------------------------------------------------------------------

def setup_task(args):
    task = args.task
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")

    if task in ("lm_char", "lm_word"):
        corpus = D.load_corpus(data_dir)
        if task == "lm_char":
            tok = __import__("model.tokenizer", fromlist=["CharTokenizer"]).CharTokenizer().fit(corpus["train"])
        else:
            tok = __import__("model.tokenizer", fromlist=["WordTokenizer"]).WordTokenizer(args.word_vocab).fit(corpus["train"])
        train_ids = tok.encode(corpus["train"])
        val_ids = tok.encode(corpus["val"])
        test_ids = tok.encode(corpus["test"])
        return dict(
            V=tok.vocab, T=64, B=args.batch, episode_reset=False, kind="lm",
            train_ids=train_ids, val_ids=val_ids, test_ids=test_ids, tok=tok)

    if task == "markov":
        k = args.markov_k
        train_table = D.markov_table(k, 2000 + args.seed)
        # Protocol E1: held-out chains from the SAME generator (same table),
        # different stream realization. (An earlier draft used a different
        # eval table; that design was invalidated and re-run — see
        # FAILURE_ANALYSIS.md.)
        train_stream = D.markov_stream(train_table, k, args.markov_train_tokens, 3000 + args.seed)
        eval_stream = D.markov_stream(train_table, k, 16384, 4000 + args.seed)
        return dict(
            V=D.MARKOV_SYM, T=64, B=args.batch, episode_reset=False, kind="markov",
            k=k, train_table=train_table,
            train_stream=train_stream, eval_stream=eval_stream)

    if task == "copy64":
        return dict(V=D.COPY_V, T=D.COPY_EP, B=args.batch, episode_reset=True,
                    kind="copy64")
    if task == "delayed":
        return dict(V=D.DR_V, T=None, B=args.batch, episode_reset=True, kind="delayed")
    if task == "assoc":
        return dict(V=D.AR_V, T=2 * D.AR_NPAIRS + 3, B=args.batch,
                    episode_reset=True, kind="assoc")
    raise ValueError(task)


def make_batch(task_cfg, rng):
    kind = task_cfg["kind"]
    if kind in ("lm", "markov"):
        toks, tgts = D.lm_train_batch(task_cfg["train_ids" if kind == "lm" else "train_stream"],
                                      rng, task_cfg["B"], task_cfg["T"])
        mask = np.ones(toks.shape, dtype=np.float32)
        return toks, tgts, mask
    if kind == "copy64":
        return D.copy64_train_batch(rng, task_cfg["B"])
    if kind == "delayed":
        return D.dr_train_batch(rng, task_cfg["B"])
    if kind == "assoc":
        return D.ar_train_batch(rng, task_cfg["B"])
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def eval_task(model, params, task_cfg, seed=12345):
    kind = task_cfg["kind"]
    rng = np.random.default_rng(seed)
    if kind == "lm":
        return lm_eval(model, params, task_cfg)
    if kind == "markov":
        return markov_eval(model, params, task_cfg)
    if kind == "copy64":
        toks, tgts, mask = D.copy64_eval_batch(rng)
        return episode_eval(model, params, toks, tgts, mask, task_cfg["V"],
                            active=(0, 8))
    if kind == "delayed":
        toks, tgts, mask, delay_ids = D.dr_eval_batch(rng)
        res = {}
        # per-delay batches (same length per delay bucket)
        accs = []
        for d_i in range(len(D.DR_DELAYS)):
            sel = np.nonzero(delay_ids == d_i)[0]
            r = episode_eval(model, params, toks[sel], tgts[sel], mask[sel],
                             task_cfg["V"])
            res[f"acc_delay{D.DR_DELAYS[d_i]}"] = r["acc"]
            accs.append(r["acc"])
        res["acc"] = float(np.mean(accs))
        res["acc_macro"] = res["acc"]
        return res
    if kind == "assoc":
        toks, tgts, mask = D.ar_eval_batch(rng)
        return episode_eval(model, params, toks, tgts, mask, task_cfg["V"])
    raise ValueError(kind)


def lm_eval(model, params, cfg):
    out = {}
    for split in ("val", "test"):
        ids = cfg[f"{split}_ids"]
        ids = ids.astype(np.int32)
        n_chunks = 4
        chunks = np.array_split(ids, n_chunks)
        state = model.zero_state(n_chunks, cfg["V"] and params["E"].shape[1])
        tot_nll, tot_n, tot_hit = 0.0, 0, 0
        for ci, s in enumerate(chunks):
            state_ci = {k: v[ci:ci + 1] for k, v in state.items()}
            for i in range(0, len(s) - 1, 256):
                L = min(256, len(s) - 1 - i)
                x = s[i:i + L][None, :]
                y = s[i + 1:i + 1 + L]
                h_seq, cache = model.forward_window(params, x, state_ci, _OFF)
                state_ci = extract_state(cache)
                logits = h_seq[0] @ params["E"].T
                logits -= logits.max(axis=1, keepdims=True)
                logZ = np.log(np.exp(logits).sum(axis=1))
                nll = -logits[np.arange(L), y] + logZ
                keep = np.ones(L, dtype=bool)
                if i == 0:
                    keep[:D.LM_EVAL_WARMUP] = False
                tot_nll += float(nll[keep].sum())
                tot_n += int(keep.sum())
                tot_hit += int((np.argmax(logits, axis=1) == y)[keep].sum())
        out[f"{split}_bpb"] = tot_nll / math.log(2) / tot_n
        out[f"{split}_acc"] = tot_hit / tot_n
        out[f"{split}_scored"] = tot_n
    return out


def extract_state(cache):
    """Model-agnostic persistent-state extraction from a forward cache."""
    if "S_list" in cache:
        return {"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
    return {"h": cache["h_list"][-1]}


def markov_eval(model, params, cfg):
    k = cfg["k"]
    stream = cfg["eval_stream"]
    # model: sliding windows with carried state over the held-out stream
    state = model.zero_state(1, params["E"].shape[1])
    s = stream.astype(np.int32)
    tot_nll, tot_n, tot_hit = 0.0, 0, 0
    for i in range(0, len(s) - 1, 256):
        L = min(256, len(s) - 1 - i)
        x = s[i:i + L][None, :]
        y = s[i + 1:i + 1 + L]
        h_seq, cache = model.forward_window(params, x, state, _OFF)
        state = extract_state(cache)
        logits = h_seq[0] @ params["E"].T
        logits -= logits.max(axis=1, keepdims=True)
        logZ = np.log(np.exp(logits).sum(axis=1))
        nll = -logits[np.arange(L), y] + logZ
        keep = np.ones(L, dtype=bool)
        if i == 0:
            keep[:k + D.LM_EVAL_WARMUP] = False    # skip incomplete context
        tot_nll += float(nll[keep].sum())
        tot_n += int(keep.sum())
        tot_hit += int((np.argmax(logits, axis=1) == y)[keep].sum())
    bpb = tot_nll / math.log(2) / tot_n
    acc = tot_hit / tot_n
    # analytic baselines on train stream (train data only); cached per run
    if "baseline_probs" not in cfg:
        cfg["baseline_probs"] = D.fit_markov_baseline(cfg["train_stream"], k)
    probs_k = cfg["baseline_probs"]
    base_uni = np.bincount(cfg["train_stream"], minlength=cfg["V"]).astype(np.float64)
    base_uni = base_uni / base_uni.sum()
    bp, targets = D.markov_eval_probs(probs_k, k, stream)
    base_bpb = float(-(np.log(np.maximum(bp[np.arange(len(targets)), targets], 1e-30)).sum()
                       / math.log(2) / len(targets)))
    base_acc = float((np.argmax(bp, axis=1) == targets).mean())
    uni_bp = np.log(base_uni[targets]) / math.log(2)
    return {"bpb": float(bpb), "acc": float(acc), "scored": tot_n,
            "baseline_empirical_k_bpb": base_bpb, "baseline_empirical_k_acc": base_acc,
            "baseline_unigram_bpb": float(-uni_bp.mean()),
            "baseline_uniform_bpb": math.log(cfg["V"]) / math.log(2)}


def episode_eval(model, params, toks, tgts, mask, V, active=None):
    B, T = toks.shape
    state = model.zero_state(B, params["E"].shape[1])
    h_seq, _ = model.forward_window(params, toks, state, _OFF)
    logits = h_seq @ params["E"].T
    logits -= logits.max(axis=2, keepdims=True)
    e = np.exp(logits)
    p = e / e.sum(axis=2, keepdims=True)
    scored = mask > 0
    pred = np.argmax(logits, axis=2)
    hit = (pred == tgts) & scored
    acc = float(hit.sum() / max(1, scored.sum()))
    out = {"acc": acc, "scored": int(scored.sum())}
    if active is not None:                                 # copy64 acc8 / pvalid
        lo, hi = active
        sub = logits[..., lo:hi + 1]
        pred8 = lo + np.argmax(sub, axis=2)
        hit8 = (pred8 == tgts) & scored
        out["acc_active"] = float(hit8.sum() / max(1, scored.sum()))
        psub = p[..., lo:hi + 1]
        out["pvalid"] = float(psub.sum(axis=2)[scored].mean())
    return out


class _OffOps:
    enabled = False

    def add(self, **kw):
        pass

    def reset(self):
        pass

    def as_dict(self):
        return {}


_OFF = _OffOps()


# ---------------------------------------------------------------------------
# Checkpoint IO
# ---------------------------------------------------------------------------

def save_checkpoint(path, params, opt, step, data_rng_state):
    d = {f"p_{k}": v for k, v in params.items()}
    for k, v in opt.state().items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                d[f"o_{k}_{kk}"] = vv
        else:
            d[f"o_{k}"] = np.float64(v)
    d["step"] = np.int64(step)
    d["data_rng_state"] = np.frombuffer(json.dumps(data_rng_state).encode(), dtype=np.uint8)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


def load_checkpoint(path, opt):
    z = np.load(path, allow_pickle=False)
    params = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
    opt_state = {}
    for k in z.files:
        if k.startswith("o_"):
            parts = k[2:].split("_")
            if len(parts) == 2:
                opt_state[parts[0]] = {parts[1]: z[k]}
            else:
                opt_state[parts[0]] = z[k] if not isinstance(opt_state.get(parts[0]), dict) else opt_state[parts[0]]
    # reassemble nested dicts properly
    nested = {}
    for k in z.files:
        if k.startswith("o_"):
            body = k[2:]
            if "_" in body:
                grp, leaf = body.split("_", 1)
                nested.setdefault(grp, {})[leaf] = z[k]
            else:
                nested[body] = z[k]
    step = int(z["step"])
    drng_state = json.loads(bytes(z["data_rng_state"]).decode())
    opt.load_state(nested)
    return params, step, drng_state


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arch", required=True, choices=["dfn", "gru"])
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=8_000_000)
    ap.add_argument("--updates-budget", type=int, default=None,
                    help="episode-task budgets are defined in updates (protocol WU4 §2)")
    ap.add_argument("--aux-loss", default="none", choices=["none", "all"],
                    help="DIAGNOSTIC ONLY: 'all' applies the CE loss to every position "
                         "instead of the frozen task mask (separate diagnostic namespace)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--head", default="full", choices=["full", "sampled"])
    ap.add_argument("--sample-k", type=int, default=256)
    ap.add_argument("--word-vocab", type=int, default=4096)
    ap.add_argument("--markov-k", type=int, default=2)
    ap.add_argument("--markov-train-tokens", type=int, default=200_000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--count-ops-updates", type=int, default=20)
    ap.add_argument("--ckpt-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-path", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-updates", type=int, default=None,
                    help="hard cap (for wall-clock chunked runs)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = setup_task(args)
    V, d = cfg["V"], args.d
    model = dfn if args.arch == "dfn" else gru
    params = model.init_params(V, d, args.seed)
    opt = make_optimizer(args.optimizer, params, args.lr)
    data_rng = np.random.default_rng(1000 + args.seed)

    step = 0
    tokens_done = 0
    if args.resume and os.path.exists(args.ckpt_path):
        params, step, drng_state = load_checkpoint(args.ckpt_path, opt)
        data_rng.bit_generator.state = drng_state
        print(f"resumed from {args.ckpt_path} at step {step}", flush=True)

    tokens_per_update = None
    total_steps_budget = None

    ops_counter = OpsCounter(enabled=False)
    ops_totals = {c: 0.0 for c in ops_counter.as_dict()}
    ops_windows = 0
    counted_tokens = 0

    train_wall = 0.0
    tokens_processed = 0
    recent_losses = []
    logf = open(args.log_path, "a" if args.resume else "w")

    os.makedirs(os.path.dirname(args.ckpt_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.log_path), exist_ok=True)

    def eval_and_log(tag):
        ev = eval_task(model, params, cfg)
        rec = dict(tag=tag, step=step, tokens=tokens_done,
                   wall_train_s=round(train_wall, 3), **ev)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        return ev

    last_eval = None
    if step == 0:
        last_eval = eval_and_log("init")

    T_eff = cfg["T"]
    B = cfg["B"]
    episode_reset = cfg["episode_reset"]
    state = model.zero_state(B, d)

    tokens_budget = args.tokens
    # steps needed depends on task (episode tasks have variable tokens/update);
    # loop until tokens_budget reached (or max-updates hard cap)
    peak_rss_mb = 0.0
    while tokens_done < tokens_budget and (args.updates_budget is None or step < args.updates_budget):
        u0 = time.perf_counter()
        if episode_reset:
            state = model.zero_state(B, d)
        toks, tgts, mask = make_batch(cfg, data_rng)
        if args.aux_loss == "all":
            mask = np.ones_like(mask)
        BB, TT = toks.shape
        st = model.zero_state(BB, d) if episode_reset else state
        enable = ops_counter.enabled or (step < args.count_ops_updates)
        ops_counter.enabled = enable
        h_seq, cache = model.forward_window(params, toks, st, ops_counter)
        if args.head == "full":
            loss, gl = head_full(h_seq, params["E"], tgts, mask, ops_counter)
            grads = model.backward_window(params, gl, cache, ops_counter)
        else:
            loss, (gh, gE) = head_sampled(h_seq, params["E"], tgts, mask,
                                          args.sample_k, data_rng, ops_counter)
            grads = model.backward_window(params, gh, cache, ops_counter,
                                          head_grad=True)
            grads["E"] = grads["E"] + gE
        if enable:
            for c in ops_totals:
                ops_totals[c] += ops_counter.as_dict()[c]
            ops_windows += 1
            counted_tokens += int(mask.sum())
            ops_counter.enabled = False
        gn = clip_grads(grads, 1.0)
        total_steps_sched = args.updates_budget or max(1000, tokens_budget // max(1, BB * TT))
        lr = lr_schedule(step, args.lr, 100, total_steps_sched)
        opt.step(params, grads, lr)
        # carry state (frozen-leaf TBPTT)
        if not episode_reset:
            if args.arch == "dfn":
                state = {"S": cache["S_list"][-1], "h": cache["h_list"][-1]}
            else:
                state = {"h": cache["h_list"][-1]}
        step += 1
        tokens_done += int(mask.sum())
        tokens_processed += int(toks.shape[0] * toks.shape[1])
        if tokens_per_update is None:
            tokens_per_update = int(mask.sum())
            total_steps_budget = math.ceil(tokens_budget / tokens_per_update)
        train_wall += time.perf_counter() - u0
        recent_losses.append(loss)
        if len(recent_losses) > 100:
            recent_losses.pop(0)

        if step % args.eval_every == 0:
            ev = eval_and_log("periodic")
            last_eval = ev
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            peak_rss_mb = max(peak_rss_mb, rss)
        if step % args.ckpt_every == 0:
            save_checkpoint(args.ckpt_path, params, opt, step,
                            data_rng.bit_generator.state)
        if args.max_updates and step >= args.max_updates:
            break

    # final eval + record
    final_eval = eval_and_log("final")
    save_checkpoint(args.ckpt_path, params, opt, step, data_rng.bit_generator.state)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    P = sum(int(v.size) for v in params.values())
    state_bytes = int(model.state_size(d) * 4) * B
    record = dict(
        run=f"{args.task}_{args.arch}_d{args.d}_s{args.seed}",
        task=args.task, arch=args.arch, d=args.d, seed=args.seed,
        V=int(V), params=int(P), param_bytes=int(P * 4),
        state_scalars=int(model.state_size(d)),
        optimizer=args.optimizer, lr=args.lr, head=args.head,
        tokens_trained=tokens_done, updates=step,
        tokens_per_update=int(mask.sum()) if episode_reset else tokens_per_update,
        train_wall_s=round(train_wall, 3),
        train_tps=round(tokens_processed / max(1e-9, train_wall), 1),
        tokens_processed=tokens_processed,
        scored_tps=round(tokens_done / max(1e-9, train_wall), 1),
        peak_rss_mb=round(rss, 1),
        final_train_loss=float(np.mean(recent_losses)) if recent_losses else None,
        final_eval=final_eval,
        last_periodic_eval=last_eval,
        ops_totals_per_window=ops_totals,
        ops_windows=ops_windows,
        ops_tokens_scored=counted_tokens,
        total_wall_s=round(time.perf_counter() - t0, 3),
        environment=dict(python=sys.version.split()[0],
                         numpy=np.__version__),
    )
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
