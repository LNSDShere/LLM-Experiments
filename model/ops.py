"""WU4 operation accounting.

Counting convention (adopted from the project's Stage 2.6 taxonomy):
  mm_mac  : multiply-accumulate pairs inside matrix products (1 MAC = 1 mul + 1 add)
  rank1   : rank-1 (outer-product) multiplies and scalar*matrix multiplies
  ew_add  : elementwise additions/subtractions
  ew_mul  : elementwise multiplications
  div     : divisions
  nl      : nonlinearity evaluations (sigmoid/tanh/exp/sqrt/log)
  ctl     : scalar control/comparison operations

Two independent accounting paths, cross-checked by tests/test_e0.py:
  1. site counting : OpsCounter increments at each operation site during the
                     actual forward/backward calls (batch-size multiplied).
  2. analytic      : closed-form per-window functions below, derived from the
                     same site list (documented per line).

The binding invariant is: site totals per window == analytic totals per window
EXACTLY (same formulas, same shapes), for any (B, T, d, V, N).
"""
from __future__ import annotations

CATEGORIES = ("mm_mac", "rank1", "ew_add", "ew_mul", "div", "nl", "ctl")


class OpsCounter:
    """Counts operations in declared categories. Not thread-safe."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.totals = {c: 0 for c in CATEGORIES}

    def reset(self):
        for c in self.totals:
            self.totals[c] = 0

    def add(self, mm_mac=0, rank1=0, ew_add=0, ew_mul=0, div=0, nl=0, ctl=0):
        if not self.enabled:
            return
        self.totals["mm_mac"] += mm_mac
        self.totals["rank1"] += rank1
        self.totals["ew_add"] += ew_add
        self.totals["ew_mul"] += ew_mul
        self.totals["div"] += div
        self.totals["nl"] += nl
        self.totals["ctl"] += ctl

    def as_dict(self):
        return dict(self.totals)


def _head_full_window(B, T, V, d, N):
    """Tied full-softmax head + CE (site list in training/train.py:head_full).
    mm: logits (V*d per token). softmax: sub-max (V), sum (V), target sub (1),
    gl scale (V). CE: log + mask mul per scored target."""
    return dict(
        mm_mac=B * T * V * d,
        rank1=0,
        ew_add=B * T * 2 * V,
        ew_mul=B * T * V + N,
        div=B * T * V,
        nl=B * T * V + N,
        ctl=B * T,
    )


def analytic_dfn_window(B, T, d, V, N):
    """Exact per-window DFN-1 totals (forward + head + backward).

    Forward / element / step:
      mm 9d^2 (Wq,Wk,Wv 3d^2; r 1d^2; y 1d^2; Wz 2d^2; Wh+Uh 2d^2)
      rank1 2d^2 (outer write; lambda*S)
      ew_add d^2+5d+2 (S add; norm sum; 2 gate dots + 2 bias adds; u; hpre+bh)
      ew_mul 5d (norm k*k; 2 gate dots; lambda*r and beta*u)
      div d (khat); nl 2d+3 (sqrt, 2 sigmoid, 2 tanh); ctl 2
    Backward / element / step:
      mm 2V*d (head dh + E-grad) + 18d^2 (h-block 4, z-block 4, G_q 1,
          GSu 1, G_khat 2, Wq/k/v 6)
    """
    # forward
    f_mm = 9 * d * d
    f_rank1 = 2 * d * d
    f_ew_add = d * d + 5 * d + 2
    f_ew_mul = 5 * d
    f_div = d
    f_nl = 2 * d + 3
    f_ctl = 2
    # backward (exact site sum):
    #   dh (mm V d, ew d) ; E-grad (mm V d)
    #   h-block: mm 4d^2, ew_mul 2d (h*h, G_hpre), ew_add 2d (1-h^2, bh sum)
    #   z-block: mm 4d^2, ew_mul 2d (z*z, Gz), ew_add d (1-z^2)
    #   y-path : mm d^2 (G_q), rank1 d^2 (G_y q^T), ew_add d^2 (G_S +=)
    #   scan-1 : mm d^2 (GSu), ew_mul 3d (G_u, G_u*r, G_r), ew_add d (dlam dot)
    #   decay  : ew_mul d^2 (S_prev*G_S), ew_add d^2 (sum), rank1 d^2 (lam*G_S)
    #   G_khat : mm 2d^2 (S_prev^T G_r, G_S^T u), ew_mul d (beta*), rank1 d^2 (G_r khat^T)
    #   G_S    : ew_add d^2
    #   norm   : ew_mul 2d, ew_add 2d, div d
    #   Wq/k/v : mm 6d^2
    #   beta   : ew_mul 3d+2, ew_add d+2 (dot, 1-beta, bb sum)
    #   lambda : ew_mul 2d+2, ew_add 3 (dlam, 1-lam, bl sum)
    #   scatter: ew_add d, ctl 1
    b_mm = 2 * V * d + (4 + 4 + 1 + 1 + 2 + 6) * d * d
    b_rank1 = 3 * d * d
    b_ew_add = 3 * d * d + 9 * d + 5
    b_ew_mul = d * d + 15 * d + 4
    b_div = d
    b_nl = 0
    b_ctl = 1

    head = _head_full_window(B, T, V, d, N)
    per_token = dict(
        mm_mac=f_mm + b_mm,
        rank1=f_rank1 + b_rank1,
        ew_add=f_ew_add + b_ew_add,
        ew_mul=f_ew_mul + b_ew_mul,
        div=f_div + b_div,
        nl=f_nl + b_nl,
        ctl=f_ctl + b_ctl,
    )
    totals = {}
    for c in CATEGORIES:
        totals[c] = per_token[c] * B * T + head[c]
    # head ew_mul/nl include N-scored extras already inside head dict
    return totals


def analytic_dfn_core_inference(d, V):
    """Inference-only core+head MACs per token (the spec's headline number):
    recurrence 9d^2 mm + 2d^2 rank1 muls + tied head V*d. The mm-only figure
    is 9d^2 + V*d; rank1 reported separately per the taxonomy."""
    return 9 * d * d + V * d, 2 * d * d


def analytic_gru_window(B, T, d, V, N):
    """Exact per-window GRU totals (forward + head + backward).

    Forward / element / step:
      mm 6d^2 (3 gates x 2 mat-vecs); ew_add 6d (2+2 gate pre-adds, h update 2)
      ew_mul 3d (rh, (1-z)n, z h); nl 3d (2 sigmoid + 1 tanh)
    Backward / element / step:
      mm 2V*d (head) + 12d^2 (z:3, n:3, r:3, input-path 3)
      ew_add 9d (dh 1, one_m_z+h_prev-n 2, bz 1, (1-n^2)+bn 2, (1-r)+br 2, scatter 1)
      ew_mul 12d (G_n/G_z_h 2, G_z 2, n-gate 3, r-gate 5)
    """
    f_mm = 6 * d * d
    f_ew_add = 6 * d
    f_ew_mul = 3 * d
    f_nl = 3 * d
    b_mm = 2 * V * d + 12 * d * d
    b_ew_add = 9 * d
    b_ew_mul = 12 * d
    head = _head_full_window(B, T, V, d, N)
    per_token = dict(
        mm_mac=f_mm + b_mm,
        rank1=0,
        ew_add=f_ew_add + b_ew_add,
        ew_mul=f_ew_mul + b_ew_mul,
        div=0,
        nl=f_nl,
        ctl=0,
    )
    totals = {}
    for c in CATEGORIES:
        totals[c] = per_token[c] * B * T + head[c]
    return totals


def analytic_gru_core_inference(d, V):
    return 6 * d * d + V * d
