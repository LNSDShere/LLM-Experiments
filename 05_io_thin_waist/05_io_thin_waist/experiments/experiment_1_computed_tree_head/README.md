# experiment_1_computed_tree_head — README

Round 05_io_thin_waist. Idea: **Balanced Computed Tree Head** (P2_LOWRANK, from idea P2_001 + 9
cluster members). Spec source: funnel.md top-5 spec #1.

## What it is

A 14-level balanced binary tree over V=16384 leaves replaces the dense V x d output matrix. Each
internal node carries a low-rank affine score (r=28 chosen, +1 bias dim reported honestly); the full
V-distribution is produced by exact factorized propagation down the tree (p(leaf) = product of path
sigmoids). Node parameters are fit at setup by closed-form per-node least squares + SGD on KL against
the reference logits (768 train / 256 held-out states per reference instance).

## Measured result (results.json / run_log.txt)

- Baseline dense tied softmax: 4,194,304 MACs/token; 16,777,216 B/token.
- Prototype: 515,041 MACs/token (conservative: ALL multiplies counted incl. probability propagation)
  -> **8.14x op reduction** (>= 8x clause met); bytes 1,929,100 B/token -> 8.7x.
- KL vs dense reference: random set 0.0073 nats (PASS); trained-toy set **0.3365 nats (FAIL)**.
- Acceptance: **passed=false** — the KL <= 0.05 clause fails on the trained-toy reference.

## Honest findings

- The affine-score tree class has an r-independent nonlinearity floor: raising r only adds linear
  capture of state variation up to the manifold rank of the state distribution. On the trained set the
  state manifold exceeds what affine path-sums can fit.
- Not measured: top-k beam sampling path (O(k log V)); hardware wall-clock; KL sensitivity beyond the
  single a-priori operating point; real-LM hidden-state references.

Verdict: mechanism tested; the op claim holds, the fidelity claim does not hold for trained
distributions at this operating point.
