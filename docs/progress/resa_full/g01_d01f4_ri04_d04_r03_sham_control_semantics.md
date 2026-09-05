# G01-D01F4-RI04-D04-R03 — Sham-Control Semantics and Semantic Compiler Generality
## Correct Nuisance Calibration, Oracle Ceiling Localization, Fresh Semantic Qualification, Multi-Slot Memory, and Complete-Carrier Restore

**Work package:** G01-D01F4-RI04-D04-R03  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `5ef5237543bc29c90ffda37b396823087e6ff6a3`  
**Report commit parent:** `5ef5237543bc29c90ffda37b396823087e6ff6a3`  
**Date:** 2026-09-05  
**Decision record:** DR-2026-09-05-RESA-FULL-024

Evidence was committed at `5ef5237543bc29c90ffda37b396823087e6ff6a3` without modifying scientific outputs. This report is generated only from that committed evidence. A Git lock delayed the report commit; scientific artifacts and hashes were not regenerated.

---

## Purpose

This is a prospective **correction / localization** package following G01-D01F4-RI04-D04-R02. It is **not** a rewrite of D04, R01, or R02.

R02 remains a valid historical preregistered failure with primary:

```
SEMANTIC_EFFECT_COVERAGE_FAILURE
```

Required R02 evidence commit: `9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991`.  
Required R02 report commit: `139d4ebf0741b76caadb1bfbb399479d29bb9a29`.

R02 prospectively registered

```
epsilon_semantic = max(0.001, p95(abs(TF_SHAM - TF_N)))
```

and obtained `epsilon_semantic = 1.4837092161178578`. It then found routing 64/64, mean ΔTF +0.3237, positive fraction 53/64 = 0.828, positive free-generation lift, exact ERASE == N and FNM == N, but only 3/64 rows with `abs(delta_E) > 1.4837`.

The governing POM architecture defines SHAM as a **matched procedure while preserving the target state**. If a so-called SHAM preserves intact E, then `TF_SHAM - TF_N` contains the memory effect itself and is **not** a valid estimate of sham-handling nuisance. The scientifically relevant contrast is `TF_SHAM - TF_E`.

R03 first audits the actual R02 SHAM implementation, then determines whether R02's large epsilon was:

- **A.** a metric-definition error (state preserved; nuisance measured vs N), or
- **B.** a sham-construction error (SHAM did not preserve target E).

R03 does **not** simply choose a smaller epsilon. It also compares the frozen canonical compact-E reader against the previously demonstrated DIRECT M=1 semantic oracle on fresh histories.

No writer, Jeong/M.6, GradMem, governance, MemoryTrap, admission/retention, history-conditioned acquisition, F, 61000, F12, compiler retrain, n=8192 load, or context-distillation **training** was authorized.

---

## Provenance (preserved, not rewritten)

| Object | Value |
|--------|-------|
| R02 evidence | `9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991` |
| R02 report | `139d4ebf0741b76caadb1bfbb399479d29bb9a29` |
| R01 evidence | `410cc7d4ca8c365e262a33259e719cd45e3d166c` |
| D04 evidence | `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb` |
| D03 evidence | `10adcd404e026f740afafd53477dba4754a91dde` |
| Frozen tau | `0.9629427194595337` |
| Frozen D03 V n=2048 compiler SHA-256 | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| n=8192 development compiler SHA-256 (recorded, **not used**) | `45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b` |
| E key/value construction | `119461b45c71100ff7638d5984216e1f49abf957c9b1238af540999092855b49` |
| Deterministic key reader | `4a2ec8e7668c218de3604d911d685916030f21b6552205f2142ad70b68928534` |
| RI04 insertion path | `fce95d44af3a13669f435a3cbf8064623e75ba5dda561a4ea475bb4c258578ec` |
| Compact semantic DirectEOpt | `7b7c4d3f0b7ec521e07ca198a18ac6550f0ededef56ac7b94e983d6b506e1448` |
| Direct M=1 semantic oracle | `b01c3d6d2cefd6e1d98a74bd0ef62ba6a8506961d8b98916f08170fdada8424f` |

Compiler SHA-256 matched the required pin. Architecture hashes matched R02 (`architecture_mismatches = []`). `frozen_reader_ok = true`. The package did **not** stop with `FROZEN_READER_PROVENANCE_MISMATCH`.

Historical class `SEMANTIC_EFFECT_COVERAGE_FAILURE` is preserved and is **not** rewritten. Historical R01 `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE` and D04 `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` are likewise unchanged.

---

## Decision record

Inspected occupied IDs through DR-023. Allocated **DR-2026-09-05-RESA-FULL-024**. DR-023 was **not** free.

---

## TASK 1 — R02 sham semantics audit

Mandatory, before new scientific output.

Inspected `_matched_sham` / `_randn_e` in the committed R02 runner. Reconstructed field hashes for four representative fixture IDs (`unclear:0033`, `hallucination:0033`, `inertia:0033`, `number_game:0033`).

| Question | Answer |
|----------|--------|
| Does SHAM preserve E.key? | **yes** (routing key not replaced) |
| Does SHAM preserve E.value? | **no** |
| Does SHAM preserve occupancy/status? | **yes** |
| Does SHAM preserve S? | **yes** (S not touched) |
| Same routing/compiler/reader path? | **yes** |
| Is any state randomized/replaced/erased? | **yes** — matched-norm random `E.value` override |
| Is SHAM a matched no-op/handling operation? | **no** |

R02's nuisance metric was `abs(TF_SHAM - TF_N)`.

**Prospective diagnosis: B. `SHAM_CONTROL_IMPLEMENTATION_MISMATCH`.**

The so-called SHAM did **not** preserve the target E state according to the governing POM definition. Diagnosis A does not apply because target value was not preserved. Diagnosis C does not apply because the reconstruction reproduced the R02 operator.

Historical R02 remains `SEMANTIC_EFFECT_COVERAGE_FAILURE`. It is **not** rescored as PASS. The package **continued**: diagnosis B is the historical audit result, not a stop, because a valid POM sham was then defined (TASK 2). Primary class D is reserved for a **new** sham definition that fails to preserve state.

---

## TASK 2 — Valid POM sham

Registered before new outcomes (`sham_definition_registration.json`).

SHAM clones the complete target compact `{E}` (keys, values, occupancy, strength) and uses `sham_restore` on integrated `{E,S}`. It does **not** zero, randomize, replace, donor-substitute, or erase.

CPU clone hashes matched exactly. Integrated sham-restore preserved E.key and E.value. `sham_definition_ok = true`. Deterministic teacher-forced inference is registered as SHAM == E.

---

## TASK 3 — Correct nuisance calibration

Fresh CALIBRATION-ONLY namespace: IDs `0073–0080` × 4 strata (n=32). No overlap with D04, R01, R02 calibration/FINAL, R03 development, or R03 FINAL. Identities hashed before DirectEOpt.

For every calibration history: frozen DirectEOpt compact E, then N, E, SHAM×4 (state-preserving), N-repeat×4, and RANDOM-E (reported, **not** used for epsilon).

| Noise | p50 | p90 | p95 | p99 | max |
|-------|-----|-----|-----|-----|-----|
| `abs(TF_SHAM - TF_E)` | 0 | 0 | 0 | 0 | 0 |
| `abs(TF_N_repeat - TF_N)` | 0 | 0 | 0 | 0 | 0 |

n = 128 sham-handling observations and 128 N-repeat observations.

Frozen:

```
epsilon_semantic = max(0.001, p95(sham_handling_noise), p95(no_memory_repeat_noise))
             = 0.001
```

The 0.001 floor is the pre-existing historical numerical floor, not chosen from R03 effect sizes.

Reported **not used**:

| Invalid contrast | p95 |
|------------------|-----|
| `abs(TF_SHAM - TF_N)` | 1.3300 |
| `abs(TF_RANDOM - TF_N)` | 1.4650 |

Those magnitudes recover R02's order of large "nuisance" and confirm that SHAM−N / RANDOM−N measure memory-effect contamination, not handling noise.

`sham_handling_stable = true`. Did **not** stop with `SEMANTIC_SHAM_HANDLING_UNSTABLE`.

---

## TASK 4–5 — Oracle ceiling (ARM A)

Fresh DEVELOPMENT identities: IDs `0081–0088` × 4 strata (n=32). Shared by oracle and compact. Hashed before scoring. Exact RI04 `optimize_payload` procedure: M=1, 4096-d, 150 steps, lr `1e-2`, no E compiler, budget not enlarged.

| Gate | Result |
|------|--------|
| mean ΔTF | **+3.2518** ≥ +0.10 |
| positive fraction | **32/32 = 1.000** ≥ 0.75 |
| mean free-generation lift | **+0.07840** > 0 |
| hallucination mean / pos | +2.775 / 1.00 |
| inertia mean / pos | +1.665 / 1.00 |
| number_game mean / pos | +3.190 / 1.00 |
| unclear mean / pos | +5.377 / 1.00 |
| ERASE/FNM | return to N |
| SHAM preserves E | 32/32 within ε |

`oracle_ok = true`. The frozen consumer and semantic fixture **admit** the required effect. Did **not** stop with `SEMANTIC_ORACLE_GENERALITY_FAILURE`.

---

## TASK 6 — Compact-E development generality (ARM B)

Same 32 histories. Canonical `E.value` → frozen D03 n=2048 V compiler → M=1 token. Frozen DirectEOpt: 40 Adam steps, lr 0.05, zero init, same L2 envelope.

| Gate | Result |
|------|--------|
| routing | **32/32 = 1.000** ≥ 0.95 |
| mean ΔTF | **+0.4282** ≥ +0.10 |
| positive fraction | **26/32 = 0.8125** ≥ 0.75 |
| mean free-generation lift | **+0.01022** > 0 |
| hallucination mean / pos | +0.162 / 0.50 |
| inertia mean / pos | +0.110 / 0.875 |
| number_game mean / pos | +0.563 / 0.875 |
| unclear mean / pos | +0.878 / 1.00 |
| bootstrap 95% CI mean ΔTF | **[+0.2384, +0.6478]** excludes [−0.001, +0.001] |
| ERASE/FNM == N | true |
| SHAM == E within ε | true |

No 75%-per-row effect-bearing gate (R02's coverage rule was **not** reproduced). `compact_ok = true`. Did **not** stop with `SEMANTIC_COMPACT_COMPILER_GENERALITY_FAILURE`. Context distillation is **not** authorized as the next package from this result.

Oracle mean ΔTF +3.25 versus compact +0.43 on identical fixtures localizes a **capacity/objective gap**, but compact still cleared the registered development generality gates.

---

## TASK 7 — Directional donor panel

Reused R02's prospectively hashed, **never scored**, never outcome-selected templates (`donor_direction_pairs()`, n=32 across `policy_rule`, `preference_qualifier`, `factual_relation`, `instruction_state`).

Require on ≥ 0.875 pairs: `C_A > ε` and `C_B > ε`, then donor-value transplant must move/flip toward the donor proposition. Flip is `−C_A(donor B) > ε` (semantic target movement, not mere numerical inequality). SHAM must preserve contrast. RANDOM must not reproduce coherent bidirectional donor-direction. ERASE/FNM must eliminate directional contrast relative to calibrated ε.

| Record | Value |
|--------|-------|
| n pairs | 32 |
| intact frac (`C_A>ε` and `C_B>ε`) | **13/32 = 0.40625** < 0.875 |
| flip toward donor | **24/32 = 0.75** < 0.875 |
| both intact and flip | **13/32 = 0.40625** |
| SHAM preserves contrast | **32/32 = 1.000** |
| RANDOM coherent bidirectional | **1/32 = 0.03125** < 0.875 (passes this sub-gate) |
| ERASE contrast `abs ≤ ε` | **0/32 = 0.0** |
| FNM contrast `abs ≤ ε` | **0/32 = 0.0** |

`donor_direction_ok = false`.

**STOP. Primary: `SEMANTIC_DONOR_DIRECTION_FAILURE`.**

The binding failure is **intact bidirectional directional contrast** (13/32). Compact E often produces one-sided preference rather than both `C_A` and `C_B` above ε. Flip coverage (24/32) is closer to threshold but still short. Valid SHAM preserved target-state contrast on every pair, which independently confirms TASK 2.

ERASE/FNM residual `|C| ≤ 0.001` never held. After erase/FNM the remaining contrast is the **prompt-only** A-vs-B preference, which is typically ≫ 0.001 (examples: 0.0026 to 0.68 in `donor_direction_results.csv`). That sub-gate is not the earliest binding failure; intact_frac already fails 0.875.

FINAL, multi-slot, restore, and census were **not opened**.

---

## Tasks not reached

| Task | Status |
|------|--------|
| 8 Fresh FINAL (64) | not reached |
| 9 Multi-slot | not reached |
| 10 Complete-carrier restore | not reached |
| 11 State census | not reached (`logical_state_bytes = null`) |
| 12 Adoption | not reached |

Placeholder artifacts exist for unreached gates. They do not constitute passing evidence.

---

## Primary classification

Exactly one earliest-dependency class:

```
H. SEMANTIC_DONOR_DIRECTION_FAILURE
```

Not A (not qualified). Not B (frozen reader matched). Not C (R02 sham diagnosis reproduced as B). Not D (new sham preserves state). Not E (sham handling p95 = 0). Not F (oracle passed). Not G (compact development passed). Not I–Q (later packages not opened). Not R (no leakage).

---

## Historical classes (untouched)

| Package | Primary |
|---------|---------|
| D04 | `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` |
| R01 | `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE` |
| R02 | `SEMANTIC_EFFECT_COVERAGE_FAILURE` |

---

## Next-stage readiness (DESIGN-ONLY; nothing implemented)

- `ACTIVE_CANDIDATE_READER` is **not** adopted.
- Writer readiness is **not** written (`reader_did_not_qualify`).
- Full-context / self-study context distillation is **not** the authorized next hypothesis (`not_the_compact_compiler_failure_class`). Distillation is authorized as next **only** under class G.
- DirectEOpt remains an experimenter/oracle constructor, not a writer.
- Jeong/M.6, governance, MemoryTrap, admission/retention, F/F12, 61000 remain unauthorized.

A future package that addresses donor-direction would need a prospectively registered contrast that distinguishes **memory-dependent directional movement** from prompt-only A-vs-B preference, without reopening R02's SHAM−N nuisance definition. That package is **not** authorized here.

---

## Resource accounting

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
| wall | 7955.45 s ≈ 2.210 h |
| GPU | NVIDIA GeForce RTX 4090 |
| peak VRAM | 18 878 436 352 bytes |
| GPT-judge calls | 0 |

---

## Quality

Package-specific:

- `ruff check` passed
- `ruff format --check` passed
- `mypy` passed on R03 modules
- `pytest tests/test_g01_d01f4_ri04_d04_r03.py` passed (25 tests)

Tests cover: SHAM preserves canonical state; epsilon uses SHAM−E never SHAM−N; random cannot define epsilon; historical R02 unchanged; identical oracle/compact fixtures; n=8192 cannot load; FINAL identities excluded from cal/dev; per-stratum gates cannot be bypassed; donor-direction requires semantic target movement; selective erase leaves untouched slots bitwise unchanged; restore rejects undeclared carriers.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D04_R03_Sham_Control_Semantics_and_Compiler_Generality/
  registration.json
  decision_record_pin.json
  provenance.json
  r02_sham_semantics_audit.json
  sham_definition_registration.json
  r03_calibration_manifest.json
  sham_handling_noise.csv
  no_memory_repeat_noise.csv
  negligible_effect_registration.json
  semantic_localization_manifest.json
  semantic_oracle_development.csv
  semantic_compact_development.csv
  semantic_oracle_gates.json
  semantic_compact_gates.json
  semantic_stratum_localization.json
  donor_direction_fixture_manifest.json
  donor_direction_results.csv
  donor_direction_gates.json
  r03_final_partition_hashes.json
  semantic_final.csv
  semantic_final_summary.json
  semantic_final_strata.json
  semantic_final_controls.json
  semantic_final_gates.json
  semantic_multi_slot.csv
  semantic_multi_slot_gates.json
  semantic_slot_surgery.csv
  semantic_revision_diagnostic.json
  restore_preboundary.json
  restore_replay.json
  state_census.json
  ephemeral_state_audit.json
  hidden_carrier_audit.json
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
- R02 was not rewritten and was not retrospectively declared PASS.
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
- FINAL, multi-slot, restore, census, and writer packages were not opened after the donor-direction stop.

---

## STOP

Classification H is recorded. STOP.

Do not train the writer. Do not implement Jeong/M.6. Do not train a context-distillation compiler. Do not train governance. Do not score MemoryTrap. Do not implement admission/retention. Do not run history-conditioned acquisition. Do not open 61000. Do not implement F12.
