# experiment_2_sparse_roster — "Roster-Gated Sparse State + Regenerable Base"
Persona P3_SYNAPSE, round 03_ram_capacity, task PR3-2c.

## Math spec
Toy embedding: table of R=1,000,000 rows x D=10 params (N=10M effective params).
Stream: T=300 steps x 20 ids/step, i.i.d. Zipf(s=1.2) over row ids (wrapped mod R), seeded.
Target: y_i = RandomState(TGT_SEED+i).uniform(-1,1)^D — fixed PRNG function of row id.
Loss: batch mean MSE of predicted row vectors vs y_i (predictions made BEFORE the step's update).
Base vector (regenerable, 0 stored bytes): b_i = RandomState(BASE_SEED+i).uniform(-1,1)^D.

BASELINE (dense fp32 Adam): resident W, G, M, V in fp32^{RxD} = 4*4*R*D = 160 MB
  -> bytes/param = 160 MB / 10M = 16 B/param (tracemalloc delta around the actual allocations).
  Updates are row-sparse (only touched rows), but state is fully resident regardless of touch fraction.

PROTOTYPE (roster-gated): NO stored table. Row i's value is b_i unless i is in the roster.
  LRU roster dict, cap C=100: entry i = (w_i, m_i, v_i) in fp32^D each (120 B/row + dict/object overhead).
  - hit : predict w_i, Adam-update (w_i, m_i, v_i) in place.
  - miss: w_i <- b_i (regenerated from PRNG), admit to roster; if |roster| > C, evict LRU ->
          trained w_i, m_i, v_i are permanently lost (eviction = lost training signal, counted).
  bytes/param = tracemalloc-measured live roster bytes / 10M  (= C*(120 B + overhead)/10M ~ 1e-5).

## Results (see results.json / run_log.txt)
- baseline ~16 B/param; prototype ~1e-5 B/param; reduction ~1e6x (>=4x acceptance met with margin).
- Both arms: loss_first (mean of first 10 steps) > loss_last (mean of last 10 steps) — fidelity gate.
- cap=25 comparison: more/earlier evictions and higher loss_last than cap=100 (cap/loss trade-off).
- touch_fraction = distinct touched rows / R ~ 2-3e-3 << 1 (the validity precondition holds).

## Honest limitations
- Evicted updates are permanently lost — there is no write-back to the regenerable base; a
  residual-delta / write-back variant is future work.
- Cold rows always predict the untrainable PRNG base -> per-dim error floor 2/3; the method only
  helps when touch fraction << 1 and the stream is hot-row dominated (Zipf-like, as real token
  streams approximately are).
- Adam bias correction uses the global step; re-admitted rows restart at m=v=0.
- Single seed (n=1), toy scale, synthetic Zipf stream; baseline untouched rows are zeros (never
  read: per-row base is regenerated on first touch in BOTH arms, so semantics are identical).
- Measured roster bytes include Python dict/object overhead; the id stream and bounded loss
  bookkeeping are excluded from the traced region (input data / bounded temporaries).
