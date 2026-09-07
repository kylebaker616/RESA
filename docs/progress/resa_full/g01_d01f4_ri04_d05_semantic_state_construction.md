# G01-D01F4-RI04-D05 — Semantic State Construction Qualification
## Full-Context Teacher Ceiling, Direct M=1 Construction, and Self-Study Compact-E Distillation

**Work package:** G01-D01F4-RI04-D05  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf`  
**Report commit parent:** `ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf`  
**Date:** 2026-09-07  
**Decision record:** DR-2026-09-05-RESA-FULL-026 (v0.2, amendment A1–A14)

Evidence was committed at `ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf`. This report is generated only from that committed evidence. Scientific artifacts were not regenerated to produce the report.

---

## Primary

```
M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE
```

Interpretation (A12, registered before outputs): the full-context teacher ceiling passed; the registered **one-token construction procedure** failed the practical directional gate on DEV_HOLDOUT. This does **not** claim that one continuous token cannot represent the information.

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** adopted. Compact-E self-study, A10 behavioral imitation, M>1, writer, governance, and Paper 2 were **not** opened.

---

## Purpose

This package tests whether a frozen Qwen-3 8B reader can carry semantic history in a constructed M=1 continuous token, and whether a compact canonical `E.value` distilled by self-study can match that behavior.

Amendment A1–A14 was registered **before** scientific outputs. Pre-amendment GPU outputs were quarantined and are **not** evidence.

No writer, Jeong/M.6, GradMem, governance, MemoryTrap, admission/retention, history-conditioned acquisition, F, 61000, F12, compiler retrain, n=8192 load, reconstruction loss, LoRA, or new encoder was authorized.

---

## Historical classifications (unchanged)

| Package | Evidence | Report | Primary |
|---------|----------|--------|---------|
| R03-R01 | `866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0` | `8331665ba87117f68f237681c2e72deaf996e557` | `SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE` |
| R03 | `5ef5237543bc29c90ffda37b396823087e6ff6a3` | `cbbd1d5460eb97a102b064128e1cfedee080abed` | `SEMANTIC_DONOR_DIRECTION_FAILURE` |
| R02 | `9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991` | `139d4ebf0741b76caadb1bfbb399479d29bb9a29` | `SEMANTIC_EFFECT_COVERAGE_FAILURE` |
| R01 | `410cc7d4ca8c365e262a33259e719cd45e3d166c` | `ded82ac54ef9f0c05d96961d3cd50aa619e15fe2` | `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE` |
| D04 | `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb` | (sealed) | `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` |

R03-R01 was **not** rewritten and was **not** rescored as PASS.

---

## Frozen pins (verified)

| Object | Value |
|--------|-------|
| Frozen D03 V n=2048 compiler SHA-256 | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| Frozen tau | `0.9629427194595337` |
| Frozen epsilon_semantic (detectability floor only) | `0.001` |
| Practical directional gate | ≥0.875 overall, ≥0.75 per family |
| M | 1 (not increased) |
| Norm ceiling (embed p99, diagnostic) | 1.787191 |
| n=8192 development compiler | recorded, **not loaded** |

`architecture_mismatches = []`. `frozen_reader_ok = true`.

---

## Amendment A1–A14 (registered before outputs)

| Rule | Registration |
|------|----------------|
| One state per history | true |
| STUDY / DEV_HOLDOUT / FINAL_HOLDOUT | 8 / 4 / 4 semantic probes |
| Context-agnostic regularization | 4 global probes; λ=0.25 |
| Construction probes | STUDY + agnostic only (12) |
| Checkpoint selection | DEV_HOLDOUT only |
| FINAL_HOLDOUT | excluded from construction and checkpoint selection |
| Budgets | B1=40, B2=160; no other checkpoint |
| RANDOM | diagnostic, not a gate |
| Empirical null | SHUFFLED_REAL + UNRELATED_REAL; p<0.01 |
| A10 imitation | only if teacher and M=1 pass and compact fails |
| M>1 | design-only; no M>1 scientific result in D05 |

Related-work record (`related_work_record.json`) was written before scoring: Cartridges, ICAE, Latent Context Compilation, high-norm semantic vectors, LatentPress, Jeong (future adaptations must be called Jeong-inspired).

Decision-record pin SHA-256: `e37a8c3ca254bec9e7a9e50a952dbd472f426c8c668a18ff31a47c8c9d0c22ec`.

Development identities SHA-256 (hashed before scoring): `d1e62cf68d4a8b4fde71e5a7e54e0fbe8ba61c2890b7e04683d6a7bd1da3b6d1`.  
Study templates SHA-256: `daf179c2a85164cb46e82485f54a6a1b78db8c954c784439904147daf791d09a`.

---

## TASK 2 — Full-context teacher ceiling

Scored on Q_final of 64 development directional pairs. Common signed axis `C_X = score(A|X,Q) − score(B|X,Q)`; `T_A = C_fullA − C_N`, `T_B = C_N − C_fullB`. Pass requires `T_A` and `T_B` > ε on ≥0.875 of pairs and ≥0.75 within each family.

| Quantity | Value |
|----------|-------|
| n | 64 |
| n_ok | 64 |
| frac | 1.000 |
| family fracs | all 1.000 |
| mean T_A | 2.695 (95% CI 2.406–3.007) |
| mean T_B | 2.530 (95% CI 2.330–2.755) |
| absolute crossing frac | 1.000 (descriptive only) |
| ok | **true** |

The fixture / prompt / scoring / frozen-teacher operating point passed. Class C was **not** recorded.

---

## TASK 5–7 — Construction arms (DEV_HOLDOUT)

One constructed state per history. Checkpoint selection used DEV_HOLDOUT only. FINAL_HOLDOUT was not opened.

### ARM 0 — current compact DirectEOpt (descriptive)

40 steps, zeros init, canonical `E.value` only. Not a pass/fail arm.

| Quantity | Value |
|----------|-------|
| movement_ok | 10 / 64 = 0.15625 |
| mean M_A | −0.065 |
| mean M_B | 0.106 |

### ARM 1 — direct M=1 self-study

Forward KL to the frozen full-history teacher on 8 STUDY + 4 context-agnostic probes; preference loss on STUDY only.

B1 (40 steps) did not meet the practical gate. Causal sign was correct and movement improved versus ARM 0 by 0.171875 (≥0.05), so B2 (160 steps) opened under the registered condition. No other budget was opened.

B2 result on DEV_HOLDOUT:

| Quantity | Value |
|----------|-------|
| n | 64 |
| movement_ok | 52 / 64 = **0.8125** |
| pass_frac_min | 0.875 |
| mean M_A | 0.824 |
| mean M_B | 1.021 |
| family: policy_rule | 0.750 |
| family: preference_qualifier | 0.938 |
| family: factual_relation | 0.812 |
| family: instruction_state | 0.750 |
| family_ok (≥0.75) | true |
| teacher preference agreement | 34 / 64 |
| answer_correct_A (C_A > 0) | 39 / 64 |
| answer_correct_B (C_B < 0) | 58 / 64 |
| practical gate | **false** |

Family floors were met. The overall ≥0.875 movement gate was not. Positive ΔTF alone is not treated as semantic-fidelity evidence.

`m1_self_study_ok = false`. Class D recorded. Compact-E (ARM 2), empirical real-state nulls, token-geometry panels, and A10 behavioral imitation were **not** run (`reason: m1_did_not_pass` / `m1_construction_failed`).

---

## Not reached

Because ARM 1 failed, the package did **not** open:

- compact-E self-study
- A10 behavioral imitation of frozen M=1 tokens
- M=1 vs M=2 comparison (design-only remains unauthorized as a scientific result)
- FINAL_HOLDOUT
- fresh directional qualification
- naturalistic FINAL, multi-slot, surgery, restore, census

Corresponding artifacts are not-reached placeholders.

---

## Classification and next stage

| Flag | Value |
|------|-------|
| frozen_reader_ok | true |
| leakage_or_contamination | false |
| full_context_ok | true |
| m1_self_study_ok | false |
| compact_e_self_study_ok | null |
| imitation_ok | null |
| primary | `M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE` |

`ACTIVE_CANDIDATE_READER` is **not** adopted. Writer is **not** earned. Context-distilled shared compiler and M=1 vs M=2 remain design-only and **not** authorized as D05 implementations.

A12 localization:

- Full context passed → not a fixture/teacher-ceiling failure.
- Direct M=1 failed → registered one-token **construction procedure** failed.
- Do **not** infer that one continuous token cannot represent the information.
- Compact-route manifold is **not** localized (A10 was not opened).

---

## Quality

- `ruff check` passed on D05 sources
- `ruff format --check` passed
- `mypy` passed on D05 library, runner, fixtures, and tests
- `pytest tests/test_g01_d01f4_ri04_d05.py` passed (33 tests)

Tests cover: historical classes unchanged; STUDY past-only; FINAL excluded from construction; namespace disjointness; random is diagnostic not a gate; checkpoint selection uses DEV_HOLDOUT; CLASS_E vs CLASS_Q after imitation; M>1 not opened in D05; n=8192 cannot load; restore rejects undeclared carriers.

---

## Resources

Last user-observed billing snapshot (unchanged; no new screenshot):

| Field | Value |
|-------|-------|
| total funded | $125 |
| observed balance | $14 |
| estimated consumed | ≈ $111 |
| remaining to $200 | ≈ $89 |

These are **not** exact billed totals. USD was **not** invented from GPU hours. `charged_usd = 0.0` (`pending_user_observed_billing`).

| Run | Value |
|-----|-------|
| wall | 45091.63 s ≈ 12.525 h |
| GPU | NVIDIA GeForce RTX 4090 |
| peak VRAM | 18 878 436 352 bytes |
| GPT-judge calls | 0 |

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D05_Semantic_State_Construction_Qualification/
  registration.json
  decision_record_pin.json
  provenance.json
  related_work_record.json
  d05_fixture_manifest.json
  d05_partition_hashes.json
  full_context_teacher_ceiling.csv
  full_context_teacher_gates.json
  self_study_probe_manifest.json
  teacher_distribution_manifest.json
  self_study_objective_registration.json
  optimization_budget_registration.json
  current_compact_baseline.csv
  direct_m1_self_study.csv
  compact_e_self_study.csv
  d05_localization_summary.json
  d05_localization_gates.json
  token_geometry_diagnostics.json
  empirical_null_controls.json
  behavioral_imitation_diagnostic.json
  scientific_classification.json
  next_stage_readiness.json
  resource_snapshot.json
  summary.json
  manifest.json
```

Pre-amendment outputs under `discarded_pre_amendment_a14/` are not evidence and were not committed.

---

## Stop

Package G01-D01F4-RI04-D05 is complete. Primary `M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE`. No further D05 scientific work is authorized.
