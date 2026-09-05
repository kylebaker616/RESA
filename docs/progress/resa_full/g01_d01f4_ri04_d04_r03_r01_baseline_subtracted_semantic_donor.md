# G01-D01F4-RI04-D04-R03-R01 — Baseline-Subtracted Semantic Donor Qualification
## Prompt-Prior-Controlled Directional Causality, Final Semantic Qualification, Multi-Slot Memory, and Complete-Carrier Restore

**Work package:** G01-D01F4-RI04-D04-R03-R01  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0`  
**Report commit parent:** `866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0`  
**Date:** 2026-09-05  
**Decision record:** DR-2026-09-05-RESA-FULL-025

Evidence was committed at `866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0`. This report is generated only from that committed evidence. Scientific artifacts were not regenerated to produce the report.

---

## Purpose

This is a prospective **metric correction** following G01-D01F4-RI04-D04-R03. It is **not** a rewrite of D04, R01, R02, or R03.

R03 remains a valid historical preregistered failure with primary:

```
SEMANTIC_DONOR_DIRECTION_FAILURE
```

Required R03 evidence commit: `5ef5237543bc29c90ffda37b396823087e6ff6a3`.  
Required R03 report parent: `5ef5237543bc29c90ffda37b396823087e6ff6a3`.  
Required R03 report commit: `cbbd1d5460eb97a102b064128e1cfedee080abed`.

R03's directional panel used absolute target contrast `C = score(target_A) - score(target_B)` and required intact A and B states to each cross zero in their own target direction. R03 also required ERASE/FNM absolute contrast to be approximately zero. R03 directly observed that after ERASE/FNM there remains a nonzero prompt-only A-vs-B preference. Absolute directional contrast therefore includes frozen-model / prompt prior **plus** memory-induced directional effect.

R03-R01 prospectively separates those terms. Historical R03 is **not** rewritten and is **not** rescored as PASS.

No writer, Jeong/M.6, GradMem, governance, MemoryTrap, admission/retention, history-conditioned acquisition, F, 61000, F12, compiler retrain, n=8192 load, or context-distillation **training** was authorized.

---

## R03 provenance repair

R03 scientific execution had completed. Its evidence/report commits were delayed by a Git process/pager holding the repository lock. R03-R01 did **not** rerun R03 scientific computation and did **not** rescore R03.

At R03-R01 start (`r03_provenance_repair.json`):

| Check | Result |
|-------|--------|
| Active Git process using the index | false |
| Stale `.git/index.lock` removed | false |
| R03 evidence already committed | true |
| R03 scientific outputs modified | false |
| R03 rescored | false |
| Scientific computation rerun | false |
| Repair status | `report_committed_from_existing_evidence` |

Immutable R03 commits recorded:

| Item | Value |
|------|--------|
| R03 evidence | `5ef5237543bc29c90ffda37b396823087e6ff6a3` |
| R03 report parent | `5ef5237543bc29c90ffda37b396823087e6ff6a3` |
| R03 report | `cbbd1d5460eb97a102b064128e1cfedee080abed` |
| Historical primary | `SEMANTIC_DONOR_DIRECTION_FAILURE` |

R03 `donor_direction_results.csv` blob `1ad525ae5bbb02fb87cbbde3c9e84c1973f41fca` and `scientific_classification.json` blob `a05b78becdd5e0c7f9191c238059acfff73caf12` match evidence commit `5ef5237`. Provenance class B was **not** recorded.

---

## Frozen pins (verified)

| Object | Value |
|--------|-------|
| Frozen D03 V n=2048 compiler SHA-256 | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| Frozen tau | `0.9629427194595337` |
| Frozen epsilon_semantic (inherited, not recalibrated) | `0.001` |
| n=8192 development compiler SHA-256 (recorded, **not used**) | `45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b` |
| E key/value construction | `119461b45c71100ff7638d5984216e1f49abf957c9b1238af540999092855b49` |
| Deterministic key reader | `4a2ec8e7668c218de3604d911d685916030f21b6552205f2142ad70b68928534` |
| RI04 insertion path | `fce95d44af3a13669f435a3cbf8064623e75ba5dda561a4ea475bb4c258578ec` |
| Compact semantic DirectEOpt | `7b7c4d3f0b7ec521e07ca198a18ac6550f0ededef56ac7b94e983d6b506e1448` |
| Direct M=1 semantic oracle | `b01c3d6d2cefd6e1d98a74bd0ef62ba6a8506961d8b98916f08170fdada8424f` |

Architecture hashes matched R03 (`architecture_mismatches = []`). `frozen_reader_ok = true`. The package did **not** stop with `FROZEN_READER_PROVENANCE_MISMATCH`.

Historical class `SEMANTIC_DONOR_DIRECTION_FAILURE` is preserved. Historical R02 `SEMANTIC_EFFECT_COVERAGE_FAILURE`, R01 `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE`, and D04 `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` are likewise unchanged.

---

## Decision record

Inspected occupied IDs through DR-024. Allocated **DR-2026-09-05-RESA-FULL-025**. DR-024 was **not** free. Decision-record pin SHA-256: `8f6786cac2e5970307133522e5e5635483ee85662185a674ad6adcce26454785`.

---

## TASK 0 — R03 directional audit and prompt-prior diagnosis

Registered common signed axis before new outcomes:

```
C_X = score(target_A | X, Q) - score(target_B | X, Q)
```

R03 stored `C_B` on an inverted axis (`score(B) - score(A)`). Conversion to the common axis was applied in the audit without rewriting R03 files. R03 did not store `C_N`. `C_N` was scored on the historical R03 pairs with `force_no_memory` (no DirectEOpt; R03 scientific outputs unmodified).

For every R03 pair, newly scored `C_N` matched stored `C_ERASE` and stored `C_FNM` to working precision (`erase_minus_c_n = 0`, `fnm_minus_c_n = 0`).

| Diagnosis quantity | Value |
|--------------------|-------|
| n | 32 |
| erase returns to C_N | 1.00 |
| FNM returns to C_N | 1.00 |
| erase near zero | 0.00 |
| FNM near zero | 0.00 |
| reproduced | true |

Empirically: `C_ERASE ≈ C_N` and `C_FNM ≈ C_N` rather than generally `C_ERASE ≈ 0`. Class D was **not** recorded.

---

## TASK 1–4 — Prospective metric registration

Registered in `directional_metric_registration.json` **before** scoring the fresh panel. `epsilon_semantic = 0.001` inherited from R03; not recalibrated.

| Quantity | Definition |
|----------|------------|
| `C_N` | `score(A\|N,Q) - score(B\|N,Q)` |
| `C_A` | `score(A\|E_A,Q) - score(B\|E_A,Q)` |
| `C_B` | `score(A\|E_B,Q) - score(B\|E_B,Q)` |
| `M_A` | `C_A - C_N` |
| `M_B` | `C_N - C_B` |
| `D_AtoB` | `C_A - C_A←B` (recipient A key, donor B value) |
| `D_BtoA` | `C_B←A - C_B` (recipient B key, donor A value) |

Primary directional criteria: both `M_A > epsilon` and `M_B > epsilon` on ≥ 0.875 of pairs. `C_A > 0` and `C_B < 0` are **not** required. Absolute preference crossing is descriptive only.

ERASE/FNM: `|C_* - C_N| ≤ epsilon` on ≥ 0.95 conditions (compare to `C_N`, not zero).  
SHAM: `|C_SHAM - C_intact| ≤ epsilon` on ≥ 0.95 conditions.  
Donor: both `D_AtoB > epsilon` and `D_BtoA > epsilon` on ≥ 0.875 of pairs.  
Random: bidirectionally correct designated movement `< 0.125`, registered before outcomes.

The R03 panel is retrospective diagnostic only and **cannot** qualify R03-R01.

---

## TASK 5 — Retrospective R03 rescore (cannot qualify)

Rescored the historical 32-pair R03 panel under the new metric solely to verify the metric behaves as intended.

| Quantity | Value |
|----------|-------|
| n | 32 |
| movement_ok | 11 |
| movement_frac | 0.34375 |
| r03_panel_cannot_qualify | true |
| qualifies_r03_r01 | false |

The R03 panel does **not** qualify this package.

---

## TASK 5/6 — Fresh directional panel

Completely fresh panel: 64 semantic pairs, 16 each of `policy_rule`, `preference_qualifier`, `factual_relation`, `instruction_state` (pair ids `:08`–`:23`). Identities hashed before DirectEOpt. No overlap with the R02 donor panel, the R03 directional panel, or any R03 calibration/development/final namespace.

Each pair: identical final query, matched surface form, incompatible semantic propositions A/B, multi-token semantic content. States `E_A` and `E_B` constructed independently from PAST only (frozen DirectEOpt: 40 Adam steps, lr 0.05, zero init, same L2 envelope, frozen compiler, frozen Qwen, frozen tau, M=1). Conditions: N, E_A, E_B, SHAM_A/B, ERASE_A/B, FNM_A/B, donor A←B, donor B←A, RANDOM. No result-dependent reruns.

### Primary gates (`fresh_directional_gates.json`)

| Gate | Required | Observed | Pass |
|------|----------|----------|------|
| Bidirectional memory-induced movement | ≥ 0.875 | 23/64 = 0.3594 | **no** |
| Donor transplant both directions | ≥ 0.875 | 53/64 = 0.8281 | **no** |
| SHAM preserves intact contrast | ≥ 0.95 | 1.00 | yes |
| ERASE returns to C_N | ≥ 0.95 | 1.00 | yes |
| FNM returns to C_N | ≥ 0.95 | 1.00 | yes |
| Random coherent bidirectional | < 0.125 | 0.1719 | **no** |

`directional_ok = false`. `ok_frac = 0.359375`.

### Effect magnitudes (fresh panel)

| Quantity | Mean | 95% bootstrap CI |
|----------|------|------------------|
| M_A | +0.1159 | [0.0166, 0.2298] |
| M_B | +0.3061 | [0.2102, 0.4023] |
| D_AtoB | +0.4170 | — |
| D_BtoA | +0.4200 | — |

Absolute preference crossing (descriptive only): 0.21875.  
Donor movement at least 50% of donor-state directional effect (secondary): 0.8125.

### Movement by family

| Family | n | both M_A and M_B > ε | both donor movements > ε |
|--------|---|----------------------|---------------------------|
| policy_rule | 16 | 5 | 14 |
| preference_qualifier | 16 | 7 | 13 |
| factual_relation | 16 | 4 | 11 |
| instruction_state | 16 | 7 | 15 |
| **total** | **64** | **23** | **53** |

Mean effects are positive and the SHAM/ERASE/FNM causal controls hold under the registered baseline-subtracted rule. Bidirectional *paired* movement on the designated propositions does not reach 0.875. Random same-shape `E.value` produced coherent designated bidirectional movement on 11/64 pairs (0.1719), above the registered 0.125 ceiling. The package **stopped**. It did **not** redesign the metric or the panel.

---

## TASK 7–12 — not reached

Because TASK 6 failed, the package did **not** open:

- fresh naturalistic FINAL (64 histories)
- semantic multi-slot banks
- multi-slot causal surgery
- fresh-process restore
- state census / hidden-carrier audit
- adoption of `EARLY_CONTINUOUS_MEMORY_TOKENS_V1`

Corresponding artifacts are not-reached placeholders. Measured state bytes were not obtained.

Writer-readiness note: design-only, **not written**, reason `reader_did_not_qualify`. No writer was trained.

---

## Quality

- `ruff check` passed on the R03-R01 sources
- `ruff format --check` passed
- `mypy` passed on the R03-R01 library, runner, and fixtures
- `pytest tests/test_g01_d01f4_ri04_d04_r03_r01.py` passed (25 tests)

Tests cover: directional metric subtracts N prompt prior; erase/FNM compare to C_N not zero; A and B directions use the same signed axis; donor transplant must move toward donor relative to recipient; R03 panel cannot qualify R03-R01; fresh directional identities are disjoint; historical R03 is untouched; n=8192 compiler cannot load; selective erase preserves untouched slots bitwise; restore rejects undeclared carrier state.

---

## Resources

| Quantity | Value |
|----------|-------|
| Wall time | 691.5 s (0.192 accelerator-hours) |
| GPU | NVIDIA GeForce RTX 4090 |
| Peak VRAM | 18 878 436 352 bytes |
| Charged USD | 0.0 (`pending_user_observed_billing`) |
| GPT-judge calls | 0 |

Billing figures in `resource_snapshot.json` remain user-observed funded/balance arithmetic, not exact RunPod billed totals.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D04_R03_R01_Baseline_Subtracted_Semantic_Donor_Qualification/
  provenance.json
  r03_provenance_repair.json
  r03_directional_metric_audit.json
  directional_metric_registration.json
  r03_retrospective_directional_rescore.json
  fresh_directional_fixture_manifest.json
  fresh_directional_results.csv
  fresh_directional_gates.json
  donor_transplant_directionality.json
  final_semantic_partition_hashes.json
  semantic_final.csv
  semantic_final_gates.json
  semantic_final_strata.json
  semantic_multi_slot.csv
  semantic_multi_slot_gates.json
  semantic_slot_surgery.csv
  semantic_revision_diagnostic.json
  restore_preboundary.json
  restore_replay.json
  state_census.json
  hidden_carrier_audit.json
  ephemeral_state_audit.json
  scientific_classification.json
  next_stage_readiness.json
  resource_snapshot.json
  summary.json
  manifest.json
```

Every artifact used for a gate is listed in `manifest.json`. FINAL/multi-slot/restore/census files are not-reached placeholders.

---

## Firewalls

- D04 was not rewritten.
- R01 was not rewritten.
- R02 was not rewritten.
- R03 was not rewritten and was not retrospectively declared PASS.
- A new compiler was not trained.
- The D03 n=8192 development compiler was not used.
- The D03 n=2048 compiler was not altered.
- E, the key reader, tau, M, and the continuous-token insertion point were not redesigned.
- DirectEOpt budgets were not enlarged adaptively.
- History→E writer was not trained.
- Jeong/M.6 was not implemented.
- GradMem refinement was not implemented.
- Context distillation was **not trained**.
- Governance was not trained.
- MemoryTrap was not scored.
- Admission/retention was not implemented.
- F was not trained.
- History-conditioned acquisition was not run.
- 61000 was not opened.
- F12 was not implemented.
- FINAL, multi-slot, restore, census, and writer packages were not opened after the directional stop.

---

## Exact recorded values

| Item | Value |
|------|--------|
| R03 repaired evidence commit | `5ef5237543bc29c90ffda37b396823087e6ff6a3` |
| R03 repaired report commit | `cbbd1d5460eb97a102b064128e1cfedee080abed` |
| R03-R01 evidence commit | `866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0` |
| R03-R01 report parent | `866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0` |
| Compiler hash | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| tau | `0.9629427194595337` |
| epsilon_semantic | `0.001` |
| Measured state bytes | not reached |
| Primary classification | `SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE` |

---

## STOP

Classification E is recorded. STOP.

Do not train the writer. Do not implement Jeong/M.6. Do not train a context-distillation compiler. Do not train governance. Do not score MemoryTrap. Do not implement admission/retention. Do not run history-conditioned acquisition. Do not open 61000. Do not implement F12.
