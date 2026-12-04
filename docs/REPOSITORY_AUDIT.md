# REPOSITORY AUDIT — WU4 (Extreme-Efficiency Language Model Mission)

**Work unit:** WU4, 2026-12-04 (IST). Auditor: GLM (autonomous session).
**Audited repository:** https://github.com/LNSDShere/idk-some-random-shit — cloned read-only at audit time, HEAD `14973f7` ("Polish verified checkpoint links in README").
**Audit clone location (local, never modified):** `repo_audit/` (kept outside this checkpoint to guarantee byte-immutability of the audited source).
**Historical repository referenced by the audit trail:** https://github.com/LNSDShere/randomseet (HEAD `b5a7243`, not cloned; its state is taken from the research repo's own verified records).

Convention: **[F]** = fact verified by reading/cloning artifacts in this session · **[H]** = historical claim recorded in the repository but not independently re-executable here · **[RJ]** = reviewer judgment of this audit.

---

## 1. What the repository contains [F]

The repository is a **research-charter and prior-art screening project**, not a model codebase. 221 files, 32 MB. Structure:

| Path | Content |
|---|---|
| `cp 1/` | Checkpoint 1: research charter (`00_research_charter/`: MASTER_RESEARCH_MISSION, CANDIDATE_MECHANISMS_COMPARISON, STAGE1_EXPERIMENTAL_PROTOCOL, HARDWARE_AND_SCALING_METRICS, COMPUTATIONAL_FOUNDATIONS_REVIEW, THREE_STAGE_ROADMAP), provenance docs (MASTER_PROJECT_CONTEXT, stage251 results, stage26 GRU spec v1.3.5 revised, pilot seed-1 summary + JSON), evidence directory |
| `cp 2/` | Checkpoint 2: 500-idea registry snapshot (72 files), agent reports, audits, scripts |
| root `data/`, `work_A/`, `scripts*/`, `AGENT_REPORTS/` | WU3 full-audit screening payloads: 588-entry audit (JSONL+MD), Top-100 screening, Top-30 mathematical development / equation catalog / cost comparison / adversarial review, 21 team-agent reports |
| Root status docs | README (WU3 status board), CURRENT_REPOSITORY_STATE, DECISION_LOG, FINAL_REPORT, MATHEMATICAL_FAILURE_ANALYSIS, exclusion/duplicate ledgers, MANIFEST.sha256, CHECKPOINT_VERIFICATION.txt, published WU3 ZIP |

## 2. Verified research history

### 2.1 Stage 2.5 / 2.5.1 / 2.5.2 — EGC prototype era [H, from cp 1 provenance]

- NumPy-only CPU systems of ~115,907 parameters (two-layer tanh recurrent, hidden 128, 65-way output): EGC-A, EGC-VP, and BPTT baseline.
- **Measured Stage 2.5.1 results (per-run JSONs, recorded in `cp 1/provenance/stage251_results.md`):**
  - NTP: BPTT 4.306 BPB vs EGC-A 4.341 / EGC-VP 4.336 (BPTT better; all above the empirical-transition baseline 3.170).
  - Shakespeare: BPTT 4.040 vs EGC-A 4.826 / EGC-VP 4.814 BPB — **EGC quality substantially worse**.
  - Copy-64: EGC near uniform-chance (0.015–0.017 acc65); BPTT 0.127±0.006, which is **at the constant-symbol ceiling (0.125), not demonstrated delayed recall**.
  - Compute: EGC ≈ 0.32× the flops/token of BPTT (272k vs 846k) and ~2× less traffic.
- **Disposition [F]:** EGC = cheaper but not better. It is PARKED by standing decision DEC-2026-12-02-001 ("no implementation, no code, no EGC-derived experiments; pending owner decisions NOT treated as approved"). The new directive's warning — EGC's reduced cost "did not establish comparable learning quality" — matches the record exactly.
- Known Stage 2.5 accounting/measurement defects are catalogued in MASTER_PROJECT_CONTEXT §3 (op-counter category errors, memory double counting, vocabulary-policy flaw, BPTT boundary defects). **Lesson carried forward: operation accounting and baseline alignment must be validated by independent tests, not asserted.**

### 2.2 Stage 2.6 — GRU+BPTT specification v1.3.5 (frozen) [F/H]

- `cp 1/provenance/stage26_gru_spec_v1.3.5_revised.md` (206 KB) is the **frozen** GRU+BPTT specification: two-layer GRU, H=128, five readouts, 231,363 parameters (joint-bias convention), Copy-64-first, frozen-leaf TBPTT, Adam, T_w=256.
- **Pilot (seed 1, 120k tokens):** recorded in `cp 1/provenance/stage26_pilot_seed1_summary.txt`: Gate 0 correctness 30/30 PASS; final acc65 0.1297 — band G1-B: above uniform chance (0.0154), at the constant-symbol ceiling (0.125), **below the clear recall marker (0.5)**. Training 1,430 tok/s in a prior sandbox.
- **[H] caveat (recorded honestly):** the pilot's source file (`egc_nn260.py`, SHA `f0157c0b4697c83c…`) is **not present in this repository**. The pilot result is therefore historical evidence with recorded source binding, **not independently re-executable from this repo**. This audit does not claim the historical GRU implementation "works" beyond what its recorded gate report supports.

### 2.3 Charter (cp 1, 2026-12-01) — candidate comparison [F]

`CANDIDATE_MECHANISMS_COMPARISON.md` scored ten mechanism families on six weighted criteria (D1 learning capability ×3.0, D2 compute economics ×2.5, D3 memory fit ×2.0, D4 external evidence ×2.0, D5 falsification cost ×1.5, D6 novelty headroom ×1.0):

| Rank | Family | Weighted score | Status |
|---|---|---|---|
| 1 | **C2: fast-state TTT/DeltaNet/Titans family** | **41.5** | "Stage-1 starter — strongest evidenced candidate" |
| 2 | C3: predictive coding / Z-IL recurrent | 35.0 | Stage-1 starter |
| — | C1: EGC | 30.0 | HOLD — blocked by owner decisions |
| others | C4 eq-prop 27.0, C6 Hopfield/SDM 28.5 (component), C5 FF 26.0, C7 constructive 23.5, C8 reservoir 21.0 (baseline), C9 ES 15.5 (baseline), C10 component | | |

The charter explicitly defines C2's minimal falsification experiment and its invalidation condition (cannot clear 0.145 acc65 on Copy-64 at 120k tokens / 3 seeds).

### 2.4 WU3 (2026-12-02 → 12-04) — full prior-art screening [F]

- 588 ideas audited individually with machine-validated records; eligible Type-A pool 408; Top-100 cutoff 3.20; Top 30 mathematically developed (12 sections each).
- TEAM-L final dispositions: **17 READY_FOR_PROTOTYPE, 9 MATHEMATICAL_REVISION_REQUIRED, 3 PRIOR_ART_COLLISION, 1 REJECTED**. No scored experiments were run anywhere in WU3; all cost ratios are theoretical (TEAM-H re-derivations, baseline-dependent).
- First-resource queue (TEAM-L, each with abandonment criteria): IDEA-0274 (Interface-Front Rule Learning), IDEA-0194 (p-Adic Carry Abstraction Events), IDEA-0181 (Learned-Period Residue Embeddings), SUR-0021 (Interference Pre-Compensation Writes), IDEA-0405 (Concept-Permanence Retention Operator), IDEA-0395 (Calibration-Triggered Rule Specialization), IDEA-0197 (Error-Driven Quotient Partition States), IDEA-0125 (Conflict-Controlled Replay Dosage).
- Notable: the WU3 rank-1 candidate IDEA-0129 was ruled PRIOR_ART_COLLISION with **RAN / Gated DeltaNet** — the screening process independently kept re-deriving the gated delta-rule fast-weight family.
- The WU3 ZIP (3,599,006 bytes, SHA-256 `a3a2455…`) was verified and published (121/121 file members, 119/119 manifest matches) — the repository's own checkpoint protocol is functioning.

### 2.5 Standing mathematical rulings that constrain WU4 [F]

1. **Hebbian ruling (TEAM-I-b, FINAL_REPORT §3):** "an update whose persistent write is a product of bare activities — with the error/surprise term only in surrounding machinery — is forbidden; a product with a genuine error/surprise/residual factor is not." ⇒ **error-correcting writes (delta rule with the (v − read) factor) are compliant; plain outer-product Hebbian writes are not.** MATHEMATICAL_FAILURE_ANALYSIS records IDEA-0143's missing correction term as fatal.
2. **Novelty discipline:** NOVEL labels were never issued in 588 entries; renames are forbidden. WU4 must credit prior art and state exactly what is being measured.
3. **No silent repairs / registry immutability:** failed mechanisms keep their records; frozen specs are never modified in place.
4. **Preregistration gate (DEC-WU3-012):** experiments begin only after complete pre-registration (frozen specs, correctness gates, baselines, datasets, seeds, budgets, thresholds, reproducibility).
5. **Stage 2.5 lesson:** efficiency without learning is worthless — capability is the decisive gate (criterion D1 weight 3.0).
6. **Hardware honesty:** the owner laptop profile is unknown until measured on that machine (HARDWARE_AND_SCALING_METRICS binding rule); sandbox numbers may never be presented as laptop numbers.

## 3. Unresolved owner decisions at audit time [F]

1. EGC O-items (O-1/2/3/6/9/11) — EGC remains parked; WU4 does not unblock it (the new directive does not decide these items).
2. The eight first-resource candidates await their own preregistrations; WU3 queued them but none is a complete causal LM architecture.
3. Distinctness debts: IDEA-0246 (arXiv:2606.31495 full text) and SUR-0021 (write-time interference cancellation search).
4. 4 standing exclusion FLAGs + 17 HOLD records; Top-100 prior-art sweep incomplete.
5. v1.3.5 frozen spec is Copy-64-first; no language-model training configuration is frozen yet (Stage 2.5.2's Shakespeare policy is historical and its source is missing).

## 4. What has NOT been done (the gap WU4 fills) [F]

1. No fast-state / delta-rule model has ever been implemented or trained in this project (C2 existed only as a charter row).
2. No equal-budget C2-vs-GRU comparison exists on any task.
3. No language-model run with a verified, reproducible source tree exists in the current repository (Stage 2.5 sources are historical archives; Stage 2.6 source is absent).
4. No measured training/inference accounting table (throughput, RSS, traffic) exists for any current-code system at LM scale.
5. No verified checkpoint ZIP containing a trained model exists in this repository's lineage.

## 5. Consequences for WU4 (documented decisions) [RJ]

1. **The fast-state family (C2) is NOT automatically selected because the charter ranked it first.** It is selected after an independent three-candidate comparison in `ARCHITECTURE_SPECIFICATION.md` (§Selection) which re-derives the ranking under the new directive's specific constraints (complete causal LM, Pentium-class CPU, bounded state, from-scratch training). The charter's own evidence and the new directive's Part VI requirements converge on the same choice, by independent reasoning recorded there.
2. **The WU3 first-resource queue is deferred, not discarded.** Those candidates are sub-mechanisms (retention operators, replay dosage, residue embeddings, rule interfaces) — each requires its own preregistration and none defines a complete next-token LM with bounded state. WU4 delivers the missing *backbone* on which such mechanisms can later be layered; this is a documented deviation from the WU3 queue order, made because the new directive mandates ONE complete working LM prototype with a verified checkpoint.
3. **EGC stays parked.** Its negative quality record stands (Shakespeare 4.83 vs 4.02 BPB; Copy-64 at chance).
4. **All Stage-2.5/2.6 measurement defects become WU4 test obligations:** op-counter categories must be unit-tested; memory accounting must have an independent invariant test; baseline alignment must be checked by construction; vocabulary must be built from the training prefix only.
5. **The Stage-1 protocol's frozen ceilings and the equal-budget rule are adopted** for WU4 (uniform/constant-symbol/clear-marker numbers; ≥3 seeds; full metric vector per row; no single-metric claims).
6. **Hebbian ruling compliance:** the selected mechanism's write rule contains the genuine error factor (v_t − λ_t·(S_{t-1} k̂_t)); it is an error-correcting delta write, not a forbidden activity-product write.

## 6. Audit verification statement

- The clone was made and read in this session; commit list, file tree, and all cited documents were read directly from the clone. Nothing in `repo_audit/` was modified, and no frozen artifact was touched.
- Items marked [H] rest on recorded but locally absent source; they are treated as historical context, not verified capability.
