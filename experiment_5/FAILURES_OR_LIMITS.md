# Failures, honest limits, and what this does NOT prove

## Status (finisher session, after scorer fix + full eval)
- **Control (all-token updates): learning IS demonstrated** — val 1.7235 nats/byte <
  bigram 2.6417 (test 1.7530). From random init, weights-only, bounded 512-B state.
- **Gated q=0.25: learning NOT demonstrated** at equal steps — val 2.8718 nats/byte is ABOVE
  the bigram bar (it beats unigram 3.2731 but not bigram). Reported plainly as the required
  negative result; see RESULTS.md §4 for what a fair "gating wins" test would require
  (equal gradient-token budget, q sweep, or per-token-local architecture).

## The NaN-threshold incident (and what it taught)

The previous session ended with two suspicious numbers in `logs/train_meta_control.json`:
`final_threshold: NaN` and `val_probe_loss: 5.5745` (uniform-level), while the gated run showed
`final_threshold: 2.8278`, `val_probe_loss: 3.6646`. Diagnosis, in order:

1. **`final_threshold: NaN` for the control is BY DESIGN, not a bug.** In control mode the gate
   is disabled and the code sets `thr = float("nan")` with `mask ≡ 1`
   (train.py: `thr = float("nan")  # warmup / control: all tokens`). `logs/train_log_control.csv`
   confirms the control trained normally: `frac_selected = 1.000000` at all 2500 steps and
   train NLL fell 5.55 → 1.53. Hypothesis "control used the gated path / selected nothing /
   never learned" is REFUTED.
2. **The real bug was in the EVALUATION scorer** (`GRULM.stream_nll` in model.py): it fed byte
   `i` as input and scored the NLL against **byte `i` itself** — self-prediction, an impossible
   task the model was never trained for (training predicts the NEXT byte). Effects:
   - the well-trained, sharp control scored ~uniform-or-worse (5.5745) because its confident
     next-byte predictions are anticorrelated with the current byte under self-scoring;
   - the less-sharp gated model scored 3.6646, artificially flattering it;
   - every downstream number (in-training probe, evaluate.py, verify_checkpoint.py, the
     roundtrip test's val loss) inherited the bug.
3. **Fix:** `stream_nll` now returns `len(data)-1` next-byte NLLs (input `i`, target `i+1`),
   verified position-by-position against `batch_forward` on identical contiguous bytes. No
   retraining was needed: the training path was always correct, so both checkpoints are valid.
   Corrected probes: control 1.6540, gated 2.8744 (first 8000 val bytes).

**Lessons (gate-threshold NaN safety + scorer hygiene):**
- A `NaN` sentinel for "gate disabled" must never be allowed to flow into selection logic; here
  it was harmless only because the NaN branch and the all-ones mask branch are the same code
  path, but `final_threshold` then leaks NaN into metadata/JSON (json.dump writes a bare `NaN`,
  which is invalid strict JSON and trips strict parsers). Safer: use `null`/`None` plus an
  explicit `gate_active: false` flag, and assert `np.isfinite(thr)` whenever the gate is active.
- Always cross-check a new scorer against an independent path: after the fix,
  `stream_nll(mean) == batch_forward(mean)` on the same contiguous bytes (diff < 1e-6 in the
  mean; per-byte float32 batched-vs-batched-1 rounding only).
- A healthy-looking training curve with a pathological val number (1.53 train vs 5.57 "val")
  is a red flag for an EVAL bug, not necessarily for the model. The buggy scorer additionally
  INVERTED the model ranking (made the weaker model look better) — eval bugs do not just add
  noise, they can flip conclusions.
- Stale wrong numbers are kept in place (`train_meta_*.json` untouched) and superseded by
  `logs/eval_results.json` / `logs/val_probe_postfix.json` — never silently overwrite history.

## What this does NOT prove
1. **Micro-scale only.** d=128, 164K params, 2.56M training tokens, 2500 steps.
   Behavior at useful scale (100M+ tokens, larger d) is not established.
2. **NumPy/vectorization overhead dominates step time.** The measured wall-clock speedup of
   gating (−11.8% sec/step) understates what a tuned scalar C implementation on the target
   Pentium-class laptop would achieve from the same op cut (ANALYTIC −15.9%): per-step
   Python/NumPy dispatch overhead is a large fixed cost gating cannot remove. Conversely,
   ANALYTIC MAC ratios are not wall-clock claims. Both directions are stated plainly.
3. **No AVX2/VNNI tricks** are used or assumed in the algorithm (SSE-era scalar-friendly design
   per the shared rules).
4. **Single domain.** The corpus is one continuous English/license text file; nothing about
   multi-domain robustness, tokenizers, or long-context ability is tested here.
5. **Short training / truncated BPTT 64.** Long-range abilities (hundreds of bytes) are not
   expected of this model and the optional long-range probe was NOT run; nothing here
   demonstrates long-range recall.
6. **The 99.99% recurring-compute cut is NOT proven** by this prototype. What is measured is a
   mechanism-level ratio: training-compute gated vs control at measured selection fraction
   (MEASURED 0.882 wall-clock; ANALYTIC 0.841 ops this-implementation, 0.490 idealized
   per-token-local — the latter NOT achieved by BPTT through an RNN).
7. **GRU-specific caveat (important, honest):** because gradient flows through the recurrent
   state, the backward of a 64-step window cannot be skipped per token: whenever ANY later
   token in a row is selected, all earlier `h_t` of that row carry gradient. ANALYTIC
   gradient-reach at q=0.25 is ~95% of (row, time) cells over a 64-step window. Only the
   output-layer and embedding backward + their Adam updates are truly structurally skipped.
   Therefore the measured compute cut is far below the idealized per-token cost model
   (`f + q·2f + q·u`, which predicts ~0.49×); the idealized number is reported as ANALYTIC
   only, clearly separated from MEASURED. Per-token-local architectures (or eligibility-trace /
   e-prop approximations of BPTT) could approach the idealized cut; that claim is NOT made
   here.
8. **Gate fraction is not exactly q during nonstationary phases.** The threshold is the quantile
   of PAST tokens' NLLs while the model improves rapidly: measured selection fraction starts at
   0.2023 (first 20% of gated steps) and converges toward q (0.2457 over the last 20%, mean
   0.2361). A real property of streaming-quantile gating, reported honestly.
9. **Quality risk is real and MATERIALIZED.** Gating trains on ~4× fewer gradient tokens per
   step at equal steps: the gated model's val loss (2.8718) is +1.15 nats/byte worse than
   control (1.7235) and misses the bigram bar. This is reported, not hidden. The gate also
   transfers imperfectly to held-out data (34.6% of val tokens exceed the final training
   threshold vs the 25% train-time target). Equal-budget comparisons (gated at ~10k steps vs
   control at 2500) were OUT OF SCOPE of the fixed training budget and are NOT reported.
10. **Val-eval protocol choice.** Evaluation streams the val split batch-1, state carried across
    the whole split, resetting right after each b"\n\n"; byte 0 of the split has no predictor,
    so the reported mean is over 47,337 next-byte NLLs. Both runs are evaluated identically.
    The scorer bug history is documented above; current scorer is verified against
    `batch_forward`.
11. **Wall-clock contention.** Five prototypes trained concurrently on this 2-core sandbox;
    sec/step numbers include cross-process contention (per-run tail-EMA sec/step moved in
    opposite directions between the two runs, e.g. control tail 0.1204 vs gated tail 0.1459,
    while full-run averages are 0.1917 vs 0.1692). Full-run totals (479.2 s vs 423.1 s for the
    identical 2500-step schedule) are the primary MEASURED comparison; the RATIO is meaningful,
    absolute sec/step is contention-inflated.
12. **Greedy decoding of the gated model collapses** to long space runs (see
    logs/samples_final.txt); the control generates repetitive-but-real word structure
    (logs/samples_control.txt). A 2.87-nats/byte model is far from a usable generator; nothing
    here claims natural-language ability.
13. No synthetic-task results are presented as natural-language ability; the val set is real
    held-out text from the same corpus, evaluated with the shared protocol.

## Honesty checklist (brief §8) — all present in this file
- [x] What this does NOT prove: items 1-7, 9-13.
- [x] Mechanism fails to beat bigram for the gated arm: "learning NOT demonstrated" stated
      plainly (Status, item 9) with the measured gap (+0.230 nats/byte above bigram).
- [x] No synthetic-task results as natural-language ability: item 13.
- [x] MEASURED vs ANALYTIC separated everywhere (RESULTS.md).
- [x] Incidents reported, not hidden: the NaN-threshold / self-prediction-scorer incident above.
