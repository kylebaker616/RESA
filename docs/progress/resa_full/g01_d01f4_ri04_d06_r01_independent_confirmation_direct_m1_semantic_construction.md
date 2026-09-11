# G01-D01F4-RI04-D06-R01 — Independent Confirmation of Direct M=1 Semantic Construction

**Work package:** G01-D01F4-RI04-D06-R01  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `7d6efd8f6a7f6591aedd1eb8d15d85cf9dd5da35`  
**Report commit parent:** `7d6efd8f6a7f6591aedd1eb8d15d85cf9dd5da35`  
**Date:** 2026-09-11  
**Scientific decision record:** DR-2026-09-07-RESA-FULL-028  
**Infrastructure recovery:** DR-2026-09-08-RESA-FULL-029  
**Crash-safe checkpointing:** DR-2026-09-09-RESA-FULL-030

Evidence was committed at `7d6efd8f6a7f6591aedd1eb8d15d85cf9dd5da35`. This report is generated only from that committed evidence. Scientific artifacts were not regenerated to produce the report.

---

## Primary

```
DIRECT_M1_SEMANTIC_CONSTRUCTION_QUALIFIED
```

Interpretation (registered before outputs): the frozen D06 OBJ0-C320 construction procedure, applied independently to 64 fresh confirmation pairs (128 histories), passed the practical CONFIRM_HOLDOUT gate (≥56/64 overall and ≥12/16 per family) and the empirical paired-permutation specificity gate (p < 0.01). This qualifies only the experimenter-side direct M=1 construction procedure. It does **not** adopt `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` as the complete RESA reader.

Historical D05 remains `M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE`. Historical D06 remains `M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE`. Neither was rewritten or rescored.

Compact E, compiled-reader ARM2, A10 imitation, M>1, writer, Jeong/M.6, GradMem, governance, MemoryTrap, 61000, and F12 were **not** opened. D07 is authorized as a later design package and was **not** run here.

---

## Purpose

This package asks whether the frozen D06 construction procedure replicates on a larger, wholly independent population. No construction tuning was permitted. C160 was not evaluated for selection. C640 and OBJ1 were not opened. There was no DEV namespace.

CONFIRM_HOLDOUT never entered construction. One constructed M=1 state per history answered all registered held-out probes.

---

## Historical classifications (unchanged)

| Package | Evidence | Report | Primary |
|---------|----------|--------|---------|
| R03-R01 | `866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0` | `8331665ba87117f68f237681c2e72deaf996e557` | `SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE` |
| R03 | `5ef5237543bc29c90ffda37b396823087e6ff6a3` | `cbbd1d5460eb97a102b064128e1cfedee080abed` | `SEMANTIC_DONOR_DIRECTION_FAILURE` |
| R02 | `9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991` | `139d4ebf0741b76caadb1bfbb399479d29bb9a29` | `SEMANTIC_EFFECT_COVERAGE_FAILURE` |
| R01 | `410cc7d4ca8c365e262a33259e719cd45e3d166c` | `ded82ac54ef9f0c05d96961d3cd50aa619e15fe2` | `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE` |
| D04 | `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb` | (sealed) | `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` |
| D05 | `ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf` | `d5e07b45502b7df175da7209e680c83778ce28df` | `M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE` |
| D06 | `26046012c070345dac821b5c24869e1925032d43` | `0b8444bbea8427f9b3fae850ead1c3b3b8bb5992` | `M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE` |

D05 and D06 were **not** rewritten and were **not** rescored.

---

## Frozen pins (verified)

| Object | Value |
|--------|-------|
| Frozen D03 V n=2048 compiler SHA-256 (hashed, **not loaded**) | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| Frozen tau | `0.9629427194595337` |
| Frozen epsilon_semantic (detectability floor only) | `0.001` |
| Practical confirmation gate | ≥0.875 overall (≥56/64), ≥0.75 per family (≥12/16) |
| Empirical specificity | paired permutation p < 0.01 |
| M | 1 (not increased) |
| Norm ceiling (embed p99, diagnostic) | 1.787191 |
| OBJ0 | exact D05/D06 loss; λ_kl=1.0, λ_pref=0.1, λ_agnostic=0.25; Adam lr=0.05; zeros init |
| Steps | exactly 320 (no C160 selection, no C640, no OBJ1) |
| Qwen pin | `Qwen/Qwen3-8B` rev `b968826d9c46dd6066d109eabc6255188de91218` |

`frozen_reader_ok = true`. Compiler was hashed from disk and was **not** instantiated.

Fixture-manifest SHA-256: `aadc01c034b8e08d9551475c562bcb952df205a4fd3da5cfa0d0c189bb530139`.  
Partition SHA-256: `a4b4da28c395d6ababf7fd0f98cc79167c79f622f4adf941875eb30d69f38f34`.  
Frozen OBJ0-C320 registration SHA-256: `82439e9005130cf23ab88fb78eacdf58c48b7378783bd2726bca2e24febab1de`.  
Identities SHA-256: `b0eeea4bd54b6ce72f1c6c9f0a9c0525783403c264a86c9e794b165c4525a68c`.

64 fresh pairs (16 per family: policy_rule, preference_qualifier, factual_relation, instruction_state). Identities are disjoint from D05, D06, and prior semantic sets. Seed namespace 88000–88999. Failed fixtures cannot be removed or regenerated.

---

## Infrastructure interruptions (before confirmation)

Three construction attempts occurred before CONFIRM_HOLDOUT opened. None scored confirmation.

1. Original run: RunPod pod terminated due account-balance exhaustion. Last durable log `d06r01-factual_relation-15 A`. Full-context teacher had already passed. No durable C320 tensors.
2. First recovered run: connection loss around `d06r01-instruction_state-03 B` (~103/128). Still no holdout. Still no durable tensors.
3. Planned stop shortly after restart (`2026-09-09T12:11:18Z`–`12:15:27Z`) solely to add crash-safe COMPLETE-only checkpointing (DR-030). Last log `d06r01-policy_rule-00 A`.

`reusable_prior_checkpoints = 0`. Tensors were not inferred from logs. Durable COMPLETE C320 checkpoints were then added as experimental orchestration only. They are **not** POM inherited state and are **not** part of the RESA persistent-state budget.

The recovered run that produced this evidence started all 128 states from zero, checkpointed each COMPLETE C320 state, opened CONFIRM_HOLDOUT only after 128/128 validated, and classified once.

---

## TASK 2 — Full-context teacher ceiling

Scored on Q_final of the 64 confirmation pairs before construction. Pass requires `T_A` and `T_B` > ε on ≥0.875 of pairs and ≥0.75 within each family.

| Quantity | Value |
|----------|-------|
| n | 64 |
| n_ok | 63 |
| frac | 0.984375 |
| family fracs | policy_rule 1.000, preference_qualifier 1.000, factual_relation 1.000, instruction_state 0.9375 |
| mean T_A / T_B | 2.434 / 2.601 |
| failed pair | `d06r01-instruction_state-15` (retained) |
| ok | **true** |

Class B was **not** recorded. `d06r01-instruction_state-15` was **not** dropped.

---

## TASK 3 — Frozen OBJ0-C320 construction

Exactly 320 optimizer steps per history. 64 pairs × 2 sides = 128 independent states. CONFIRM_HOLDOUT excluded from construction.

| Quantity | Value |
|----------|-------|
| states COMPLETE | 128/128 |
| steps | 320 |
| reused prior checkpoints | 0 |
| confirmation opened during construction | **false** |

Construction checkpoint manifest records 128 COMPLETE entries with steps=320. Checkpoint `.pt` files remain local orchestration artifacts (gitignored) and are not claimed as inherited state.

---

## TASK 4 — CONFIRM_HOLDOUT (opened once)

Opened only after 128/128 COMPLETE checkpoints validated. No rerun after scoring.

| Quantity | Value |
|----------|-------|
| n | 64 |
| n_ok | 61 |
| frac | 0.953125 |
| overall gate | ≥56/64; **pass** |
| family | policy_rule 14/16, preference_qualifier 16/16, factual_relation 16/16, instruction_state 15/16 |
| family gate | ≥12/16 each; **pass** |
| movement | 61/64 = 0.953125 |
| teacher-pref agree | 0.734375 |
| answer_correct_A / B | 0.796875 / 0.921875 |
| A/B correctness gap | −0.125 |
| mean M_A / M_B | 1.917 / 2.022 |
| mean teacher-to-state holdout KL | 2.763 |
| sham preserves | 1.000 |
| random coherent frac | 0.000 (diagnostic, not a gate) |
| ok | **true** |

Failed confirmation pairs (retained):

- `d06r01-policy_rule-12`
- `d06r01-policy_rule-14`
- `d06r01-instruction_state-07`

`d06r01-instruction_state-15` failed the teacher ceiling but was **not** a confirmation failure. No failed row was removed or regenerated.

`scientific_classification.json` records both `confirmation_opened: true` and a leftover `confirm_holdout_opened: false` flags field. The operational lock `confirmation_scoring_opened.json` has `"opened": true`. Classification used `confirmation_ok` / `specificity_ok`, not the leftover flag.

---

## TASK 5 — Multi-question fidelity

Same constructed state per history scored all four CONFIRM_HOLDOUT probes. No post-hoc pass threshold.

| Quantity | Value |
|----------|-------|
| n_histories | 128 |
| ≥1/4 | 0.9453125 |
| ≥2/4 | 0.8984375 |
| ≥3/4 | 0.7734375 |
| 4/4 | 0.0625 |

Probe-category correctness (128 histories × category):

| Category | n_correct | frac |
|----------|----------:|-----:|
| supported_proposition | 104 | 0.8125 |
| incompatible_alternative_negation | 8 | 0.0625 |
| relation_role_reversal | 115 | 0.8984375 |
| temporal_qualifier_implication | 116 | 0.90625 |

Incompatible-alternative negation is descriptive only. It did **not** create a new gate.

---

## TASK 6 — Empirical specificity

True constructed state vs SHAM, RANDOM (diagnostic), SHUFFLED_REAL, and UNRELATED_REAL. Empirical null = SHUFFLED_REAL + UNRELATED_REAL. Paired permutation test, n_perm=10000, registered p_max=0.01.

| Quantity | Value |
|----------|-------|
| observed mean delta | 1.938 |
| p | 9.999×10⁻⁵ |
| ok | **true** |
| RANDOM is a gate | **false** |
| sham preserves | 1.000 |
| post-hoc gate created | **false** |

---

## Token geometry (diagnostic; did not change the norm ceiling)

| Quantity | Value |
|----------|------:|
| mean raw/pre-bound L2 | 53.813 |
| mean post-bound L2 | 1.787 |
| frac clipped | 1.000 |
| mean clip mag | 52.026 |
| mean A/B cosine | 0.105 |
| historical D06 C320 mean raw L2 | 54.291 |

Every constructed token was clipped to the frozen embed-p99 ceiling 1.787191. These results did **not** authorize a ceiling change.

---

## Next stage

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` remains **not adopted**.

Qualification authorizes a later **D07 compact-E localization** against this now-qualified direct-M1 behavioral ceiling. D07 is **not** run in this package.

M>1, writer, Jeong/M.6, GradMem, governance, MemoryTrap, admission/retention, 61000, and F12 remain closed.

---

## Resources

Last user-observed billing snapshot (historical D05 values only; no new screenshot):

| Field | Value |
|-------|-------|
| total funded | $125 |
| observed balance | $14 |
| estimated consumed | ≈ $111 |
| remaining to $200 | ≈ $89 |

These are **not** exact billed totals. USD was **not** invented from GPU hours. `charged_usd = 0.0` (`pending_user_observed_billing`).

| Run | Value |
|-----|-------|
| wall | 138093.73 s ≈ 38.359 h |
| GPU | NVIDIA GeForce RTX 4090 |
| peak VRAM | 18 878 436 352 bytes |
| GPT-judge calls | 0 |

Interrupted attempts before the successful recovered run are preserved in `interrupted_run.log`, `interrupted_run_reconnect.log`, and `interrupted_run_planned_stop_20260909T121527Z.log`. Their GPU hours are not separately billed in the ledger; the recorded 38.359 h is the successful recovered process wall time.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D06_R01_Independent_Confirmation_Direct_M1_Semantic_Construction/
  registration.json
  decision_record_pin.json
  recovery_decision_record_pin.json
  checkpoint_amendment_decision_record_pin.json
  provenance.json
  confirmation_fixture_manifest.json
  confirmation_partition_hashes.json
  full_context_confirmation.csv
  full_context_confirmation_gates.json
  frozen_obj0_c320_registration.json
  construction_diagnostics.csv
  construction_checkpoint_manifest.json
  c320_construction_frozen.json
  confirmation_scoring_opened.json
  confirmation_results.csv
  confirmation_gates.json
  confirmation_family_summary.json
  multi_question_fidelity.json
  semantic_probe_category_summary.json
  sham_controls.csv
  empirical_real_state_controls.csv
  empirical_specificity_test.json
  token_geometry_replication.json
  optimization_diagnostics.json
  scientific_classification.json
  next_stage_readiness.json
  resource_snapshot.json
  summary.json
  manifest.json
  interrupted_run.log
  interrupted_run_reconnect.log
  interrupted_run_planned_stop_20260909T121527Z.log
```

`recovery_checkpoints/*.pt` exist on the network volume as orchestration-only COMPLETE C320 files. They are gitignored and are **not** claimed POM inherited state.

---

## Stop

Package G01-D01F4-RI04-D06-R01 is complete. Primary `DIRECT_M1_SEMANTIC_CONSTRUCTION_QUALIFIED`.

Do **not**: open D07 in this package, run compact E, train the compiler, run M>1, train a writer, implement Jeong/M.6, train governance, score MemoryTrap, implement admission/retention, run history-conditioned acquisition, activate Paper 2, open 61000, or implement F12.
