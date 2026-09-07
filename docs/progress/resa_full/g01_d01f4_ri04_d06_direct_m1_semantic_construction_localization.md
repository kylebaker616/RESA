# G01-D01F4-RI04-D06 — Direct M=1 Semantic Construction Localization
## Convergence, Generalization, Teacher-Delta Supervision, and Token-Geometry Diagnostics

**Work package:** G01-D01F4-RI04-D06  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `26046012c070345dac821b5c24869e1925032d43`  
**Report commit parent:** `26046012c070345dac821b5c24869e1925032d43`  
**Date:** 2026-09-07  
**Decision record:** DR-2026-09-07-RESA-FULL-027

Evidence was committed at `26046012c070345dac821b5c24869e1925032d43`. This report is generated only from that committed evidence. Scientific artifacts were not regenerated to produce the report.

---

## Primary

```
M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE
```

Interpretation (registered before outputs): the exact D05 M=1 self-study objective, continued cumulatively to the registered C2=320 checkpoint on a fresh 32-pair holdout, passed the practical DEV_HOLDOUT gate and the one-shot LOCAL_FINAL_HOLDOUT localization check. This is **not** final qualification and does **not** adopt `EARLY_CONTINUOUS_MEMORY_TOKENS_V1`.

Historical D05 remains `M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE`. It was **not** rewritten and was **not** rescored as PASS.

Compact E, compiled-reader ARM2, A10 imitation, M>1, writer, Jeong/M.6, GradMem, governance, MemoryTrap, 61000, and F12 were **not** opened.

---

## Purpose

This package localizes only the experimenter-side DIRECT M=1 construction procedure after D05. It asks whether the D05 failure at B2=160 was an insufficient cumulative duration (and, if a registered C2 plateau appeared, whether one memory-delta challenger could recover DEV). It does **not** qualify compact `E`, a final reader, or a writer.

No compiler retraining, n=8192 load, E/tau/routing/M/norm change, M=1 token persistence, or D05 FINAL_HOLDOUT reopen was authorized.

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

D05 was **not** rewritten and was **not** rescored as PASS. D05 report parent is the required D05 evidence commit.

---

## Frozen pins (verified)

| Object | Value |
|--------|-------|
| Frozen D03 V n=2048 compiler SHA-256 (hashed, **not loaded**) | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| Frozen tau | `0.9629427194595337` |
| Frozen epsilon_semantic (detectability floor only) | `0.001` |
| Practical directional gate | ≥0.875 overall (≥28/32), ≥0.75 per family (≥6/8) |
| M | 1 (not increased) |
| Norm ceiling (embed p99, diagnostic) | 1.787191 |
| n=8192 development compiler | recorded, **not loaded** |
| OBJ0 | exact D05 loss; λ_kl=1.0, λ_pref=0.1, λ_agnostic=0.25; Adam lr=0.05; zeros init |
| OBJ0 ladder | C1=160, C2=320, C3=640 **cumulative** (not restarted) |
| OBJ1 | not opened; λ_delta=1.0 was registered and unused |

`frozen_reader_ok = true`. Compiler was hashed from disk and was **not** instantiated.

---

## Registration (before outputs)

Decision-record pin SHA-256: `1af700b567e10bf00e570a5bbee35dda37c641e020c5599cd24956623ccd8200` (DR-027; 026 occupied).

D05 loss audit (`d05_loss_audit.json`): D05 preference is sequence-level `NLL(compat) − NLL(incompat)` on STUDY probes. OBJ1 SmoothL1 memory-delta is **not** mathematically identical. OBJ1 was therefore eligible if a registered plateau occurred. It did not occur.

Development identities SHA-256 (hashed before scoring): `60ca064df48feeff98a13ca34ac85e701f3b32b211ba1b9006b650100ef7f214`.  
Study templates SHA-256: `fa5c5dd6e69df36b9737032f1beabc46a4e335caf4d803b669bc7713dcab3bbe`.  
LOCAL_FINAL probes SHA-256: `8d23cd2458648c86181a17a73fe7e473aeb3ab4b799ad3f82e3ca788b3975298`.

32 fresh pairs (8 per family: policy_rule, preference_qualifier, factual_relation, instruction_state). Identities are disjoint from D05 and prior semantic sets. Seed namespace 87000–87999. One constructed state per history across STUDY / DEV_HOLDOUT / LOCAL_FINAL. DEV and LOCAL_FINAL never entered optimization. D05 FINAL_HOLDOUT was never opened.

---

## TASK 2 — Full-context regression ceiling

Scored on Q_final of the 32 D06 development pairs. Pass requires `T_A` and `T_B` > ε on ≥0.875 of pairs and ≥0.75 within each family.

| Quantity | Value |
|----------|-------|
| n | 32 |
| n_ok | 32 |
| frac | 1.000 |
| family fracs | all 1.000 |
| mean T_A | 2.378 |
| mean T_B | 2.364 |
| absolute crossing frac | 1.000 (descriptive only) |
| ok | **true** |

Class B was **not** recorded.

---

## TASK 3–5 — OBJ0 cumulative ladder

Selected procedure: **OBJ0 at C2=320**. C3 and OBJ1 were not opened.

### C1 = 160 (DEV_HOLDOUT)

| Quantity | Value |
|----------|-------|
| movement | 25/32 = 0.78125 |
| family | policy_rule 1.000, preference_qualifier 0.750, factual_relation 0.750, instruction_state 0.625 |
| ok | **false** (need ≥28/32 and ≥6/8 per family) |
| teacher-pref agree | 0.625 |
| answer_correct_A / B | 0.625 / 1.000 |
| mean M_A / M_B | 0.860 / 1.184 |
| mean STUDY KL (median) | 3.585 (3.822) |
| STUDY movement | 0.90625 |
| STUDY teacher-pref agree | 0.71875 |
| mean STUDY margin A / B | 1.360 / 1.711 |
| mean agnostic KL | 0.382 |

C2 was automatically authorized.

### C2 = 320 (DEV_HOLDOUT) — frozen

| Quantity | Value |
|----------|-------|
| movement | 29/32 = 0.90625 |
| family | policy_rule 1.000, preference_qualifier 1.000, factual_relation 0.875, instruction_state 0.750 |
| ok | **true** |
| teacher-pref agree | 0.84375 |
| answer_correct_A / B | 0.875 / 0.96875 |
| mean M_A / M_B | 2.122 / 2.878 |
| mean STUDY KL (median) | 2.242 (2.135) |
| STUDY movement | 1.000 |
| STUDY teacher-pref agree | 0.90625 |
| mean STUDY margin A / B | 3.317 / 4.188 |
| mean agnostic KL | 0.292 |

C3 skipped. OBJ1 not authorized (`obj1_registration.json` reason `obj0_selected_or_stop`). C640 and OBJ1-320 artifacts record `ran=false`.

C1→C2 DEV movement improved by 0.125. Mean STUDY KL dropped by 37.5% relative. Those C3-authorization statistics are descriptive only; C3 did not run.

---

## Trajectories

| Checkpoint | STUDY KL | STUDY pref | DEV movement | DEV pref | A correct | B correct | A/B gap |
|------------|----------|------------|--------------|----------|-----------|-----------|---------|
| C160 | 3.585 | 0.719 | 0.781 | 0.625 | 20/32 | 32/32 | −0.375 |
| C320 | 2.242 | 0.906 | 0.906 | 0.844 | 28/32 | 31/32 | −0.094 |
| C640 | not reached | — | — | — | — | — | — |

A-side lag at C160 narrowed at C320. B remained near ceiling.

---

## Token geometry (diagnostic; did not change the norm ceiling)

| Checkpoint | mean raw/pre-bound L2 | mean post-bound L2 | frac clipped | mean clip mag |
|------------|----------------------:|-------------------:|-------------:|--------------:|
| C160 | 35.142 | 1.787 | 1.000 | 33.355 |
| C320 | 54.291 | 1.787 | 1.000 | 52.504 |
| C640 | not reached | — | — | — |

Every evaluated token was clipped to the frozen embed-p99 ceiling 1.787191. Raw L2 grew from C160 to C320. Attention diagnostics recorded `sdpa_attentions_unavailable`. Cosine-to-init is null because initialization is the zero vector. These results did **not** authorize a ceiling change.

---

## TASK 9 — LOCAL_FINAL_HOLDOUT

Evaluated the **same** OBJ0-C320 constructed state. No further optimization. D05 FINAL_HOLDOUT was not opened.

| Quantity | Value |
|----------|-------|
| movement | 28/32 = 0.875 |
| family | policy_rule 0.875, preference_qualifier 0.875, factual_relation 1.000, instruction_state 0.750 |
| ok | **true** |
| teacher-pref agree | 0.875 |
| answer_correct_A / B | 0.9375 / 0.9375 |
| mean M_A / M_B | 0.806 / 1.099 |
| absolute crossing frac | 0.875 (descriptive) |
| localization check only | true |
| independent confirmation | **not** this package |

This is a localization check, not full independent confirmation.

---

## TASK 10 — Empirical controls (diagnostic, not a gate)

True constructed state vs SHAM, RANDOM (diagnostic), SHUFFLED_REAL, and UNRELATED_REAL on DEV identities. Empirical null = SHUFFLED_REAL + UNRELATED_REAL. Paired permutation test, n_perm=10000.

| Quantity | Value |
|----------|-------|
| observed mean delta | 2.471 |
| p | 9.999×10⁻⁵ |
| RANDOM is a gate | **false** |
| post-hoc gate created | **false** |

---

## Next stage

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` remains **not adopted**.

The next authorized package is an **independent D06-R01 confirmation**. Compact-E localization remains closed until after that confirmation. M>1 may be proposed only in a future package. Writer, Jeong/M.6, GradMem, governance, MemoryTrap, admission/retention, 61000, and F12 remain closed.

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
| wall | 32858.39 s ≈ 9.127 h |
| GPU | NVIDIA GeForce RTX 4090 |
| peak VRAM | 18 878 436 352 bytes |
| GPT-judge calls | 0 |

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D06_Direct_M1_Semantic_Construction_Localization/
  registration.json
  decision_record_pin.json
  provenance.json
  d05_loss_audit.json
  d06_fixture_manifest.json
  d06_partition_hashes.json
  full_context_regression.csv
  full_context_regression_gates.json
  obj0_registration.json
  obj0_c160.csv
  obj0_c160_summary.json
  obj0_c320.csv
  obj0_c320_summary.json
  obj0_c640.csv
  obj0_c640_summary.json
  convergence_diagnostics.json
  study_vs_dev_generalization.json
  ab_asymmetry_analysis.json
  token_geometry_diagnostics.json
  obj1_registration.json
  obj1_c320.csv
  obj1_c320_summary.json
  selected_construction_procedure.json
  local_final_results.csv
  local_final_gates.json
  empirical_control_diagnostics.csv
  empirical_control_permutation_test.json
  scientific_classification.json
  next_stage_readiness.json
  resource_snapshot.json
  summary.json
  manifest.json
```

C640 and OBJ1 CSV/summaries exist with `ran=false` / `reason=not_reached` because C2 passed.

---

## Stop

Package G01-D01F4-RI04-D06 is complete. Primary `M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE`.

Do **not**: run compact E, train the compiler, run M>1, train a writer, implement Jeong/M.6, train governance, score MemoryTrap, implement admission/retention, run history-conditioned acquisition, activate Paper 2, open 61000, or implement F12.
