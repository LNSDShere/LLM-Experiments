"""Optimizers and schedules (frozen in spec C.6).

Adam (beta1=0.9, beta2=0.95, eps=1e-8) and SGD with classical momentum 0.9.
The optimizer comparison is a declared experiment because Stage-2.5 Memo 01
measured Adam's elementwise cost at 64% of small-scale training cost.
"""
from __future__ import annotations

import numpy as np


def global_norm(grads):
    s = 0.0
    for g in grads.values():
        s += float(np.sum(g.astype(np.float64) ** 2))
    return float(np.sqrt(s))


def clip_grads(grads, max_norm):
    gn = global_norm(grads)
    if gn > max_norm and gn > 0:
        scale = np.float32(max_norm / gn)
        for k in grads:
            grads[k] = grads[k] * scale
    return gn


def lr_schedule(step, lr0, warmup, total_steps, lr_end_frac=0.1):
    """Linear warmup then cosine decay to lr_end_frac * lr0."""
    lr_end = lr0 * lr_end_frac
    if step < warmup:
        return lr0 * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return lr_end + (lr0 - lr_end) * 0.5 * (1.0 + np.cos(np.pi * prog))


class Adam:
    def __init__(self, params, lr=3e-3, beta1=0.9, beta2=0.95, eps=1e-8):
        self.m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.t = 0

    def step(self, params, grads, lr):
        self.t += 1
        b1c = 1.0 - self.b1 ** self.t
        b2c = 1.0 - self.b2 ** self.t
        for k, g in grads.items():
            g32 = g.astype(np.float32)
            m = self.m[k]
            v = self.v[k]
            m += (1.0 - self.b1) * (g32 - m)
            v += (1.0 - self.b2) * (g32 * g32 - v)
            mhat = m / b1c
            vhat = v / b2c
            params[k] = (params[k] - lr * mhat / (np.sqrt(vhat) + self.eps)).astype(np.float32)

    def state(self):
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state(self, st):
        self.m = st["m"]; self.v = st["v"]; self.t = int(st["t"])

    def elementwise_ops_per_update(self, P):
        """Declared op count: ~5 elementwise passes per parameter per update."""
        return 5 * P


class SGDCM:
    """SGD with classical momentum (0.9)."""

    def __init__(self, params, lr=3e-3, momentum=0.9):
        self.buf = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.lr, self.mu = lr, momentum

    def step(self, params, grads, lr):
        for k, g in grads.items():
            g32 = g.astype(np.float32)
            self.buf[k] = self.mu * self.buf[k] + g32
            params[k] = (params[k] - lr * self.buf[k]).astype(np.float32)

    def state(self):
        return {"buf": self.buf, "t": 0}

    def load_state(self, st):
        self.buf = st["buf"]

    def elementwise_ops_per_update(self, P):
        return 3 * P


def make_optimizer(name, params, lr):
    if name == "adam":
        return Adam(params, lr=lr)
    if name == "sgd":
        return SGDCM(params, lr=lr)
    raise ValueError(name)
