# G01-D01F4-RI04-D04-R02 — Semantic Effect Identifiability and Generality Requalification
## Empirical Negligible-Effect Calibration, Donor/Sham Specificity, Stratum Robustness, Multi-Slot Memory, and Fresh-Process Restore

**Work package:** G01-D01F4-RI04-D04-R02  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991`  
**Report commit parent:** `9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991`  
**Date:** 2026-09-05  
**Decision record:** DR-2026-09-04-RESA-FULL-023

---

## Purpose

This is a prospective **follow-up** to G01-D01F4-RI04-D04-R01. It is **not** a rewrite of RI04-D04 or of R01.

R01 remains a valid historical preregistered failure with primary:

```
SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE
```

Required R01 evidence commit: `410cc7d4ca8c365e262a33259e719cd45e3d166c`.  
Required R01 report commit: `ded82ac54ef9f0c05d96961d3cd50aa619e15fe2`.

R01 established on 64 completely fresh semantic histories:

| Record | Value |
|--------|-------|
| routing | 64/64 = 1.000 |
| mean ΔTF | +0.3757 |
| positive fraction | 48/64 = 0.75 |
| free-generation lift | +0.01910 |
| ERASE NULL | 64/64 |
| ERASE == independently run N | exact |
| FNM == independently run N | exact |
| positive-effect erasure | 48/48 |
| negative-effect erasure | 16/16 |
| donor-specific | 63/64 |
| sham | 63/64 |

under a frozen absolute epsilon `eps = 0.001`. The two failures were on rows with very small intact effects:

- `inertia:0012`: ΔE = +0.01170, donor effect = +0.01111, abs diff = 0.00059
- `hallucination:0013`: ΔE = +0.00432, sham effect = +0.00526, abs diff = 0.00094

R01 also showed strong stratum heterogeneity (`hallucination` mean ΔTF +0.0082, `inertia` +0.0244, `number_game` +0.7077, `unclear` +0.7624).

This package does **not** merely relax `eps = 0.001`. It prospectively calibrates a negligible-effect region from a separate calibration namespace, then evaluates donor/sham specificity only where an intact effect is measurably present. It does **not** rescore R01 and declare it a pass.

No compiler was trained. The D03 n=8192 development compiler was **not** used. History→E writer, learned governance, MemoryTrap, admission/retention, Jeong/M.6, context distillation, M>1, 61000, and F12 were not implemented. The reader architecture was not changed.

---

## Provenance (preserved, not rewritten)

| Object | Value |
|--------|-------|
| R01 evidence | `410cc7d4ca8c365e262a33259e719cd45e3d166c` |
| R01 report | `ded82ac54ef9f0c05d96961d3cd50aa619e15fe2` |
| D04 evidence | `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb` |
| D03 evidence | `10adcd404e026f740afafd53477dba4754a91dde` |
| Frozen tau | `0.9629427194595337` |
| Frozen D03 V n=2048 compiler SHA-256 | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| n=8192 development compiler SHA-256 (recorded, **not used**) | `45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b` |
| E key/value construction | `119461b45c71100ff7638d5984216e1f49abf957c9b1238af540999092855b49` |
| Deterministic key reader | `4a2ec8e7668c218de3604d911d685916030f21b6552205f2142ad70b68928534` |
| RI04 insertion path | `fce95d44af3a13669f435a3cbf8064623e75ba5dda561a4ea475bb4c258578ec` |
| Semantic DirectEOpt implementation | `7b7c4d3f0b7ec521e07ca198a18ac6550f0ededef56ac7b94e983d6b506e1448` |

Compiler SHA-256 matched the required pin. Architecture hashes matched R01 (`architecture_mismatches = []`). `frozen_reader_ok = true`. The package did **not** stop with `FROZEN_READER_PROVENANCE_MISMATCH`.

Historical class `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE` is preserved and is **not** rewritten. Historical D04 class `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` is likewise unchanged.

---

## Decision record

Inspected occupied IDs through DR-022. Allocated **DR-2026-09-04-RESA-FULL-023**. DR-022 was **not** free.

Prospective statements recorded before new scientific outputs (`registration.json` / `interpretation_corrections`):

1. R01 historical primary remains `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE`.
2. D04 historical primary remains `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE`.
3. R02 does not merely relax `eps = 0.001`.
4. `epsilon_semantic` is registered from calibration only; R01 FINAL outcomes cannot influence it.
5. Utility is evaluated on all rows; causal donor/sham specificity is evaluated only on effect-bearing rows.
6. A non-effect-bearing row is `CAUSALLY_UNIDENTIFIABLE_AT_REGISTERED_RESOLUTION`, not donor failure and not donor success.
7. Effect-bearing is sign-symmetric: `abs(delta_E) > epsilon_semantic`.
8. Effect coverage is computed before donor/sham filtering.
9. Per-stratum gates cannot be bypassed by strong other strata.
10. DirectEOpt remains an experimenter/oracle state constructor.

---

## TASK 0 — R01 failure audit

Inspected committed R01 `semantic_single_slot.csv` under the frozen R01 predicates.

| Record | Value |
|--------|-------|
| donor metric | `abs(donor_delta - delta_e) > 0.001` |
| sham metric | `abs(sham_delta - delta_e) > 0.001` |
| eps | `0.001` |
| donor n pass | 63/64 |
| sham n pass | 63/64 |
| donor fail ID | `inertia:0012` |
| sham fail ID | `hallucination:0013` |
| failing rows reproduced | **true** |
| historical R01 primary unchanged | `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE` |

Reproduced failing rows:

| Fixture | ΔE | Control | abs diff |
|---------|-----|---------|----------|
| `inertia:0012` (donor) | +0.01170194149017334 | donor +0.01110696792602539 | 0.0005949735641479492 |
| `hallucination:0013` (sham) | +0.004319429397583008 | sham +0.00525975227355957 | 0.0009403228759765625 |

All 64 donor differences, all 64 sham differences, and all 64 intact ΔE values are recorded in `r01_failure_audit.json`. R01 was **not** rescored as a pass.

Class `FROZEN_READER_PROVENANCE_MISMATCH` was **not** recorded. R02 proceeded.

---

## TASK 1 — Empirical negligible-effect calibration

Created a separate CALIBRATION namespace of 32 fresh semantic histories (`0025–0032` × 4 strata). Identities were hashed before DirectEOpt (`identities_sha256 = c03bf518e72950af0bf4f90e88c886664d88f72ed8369bf7c914778d6aad2364`). Overlap with D04, R01 FINAL, R01 canaries, and R02 FINAL: **false**. Calibration identities never appear in FINAL.

For every calibration history: legal semantic E via frozen DirectEOpt (canonical `E.value` only, 40 Adam steps, lr 0.05, zero init, same L2 envelope, frozen compiler, PAST-only). Independently run N, E, 4 matched SHAM controls, and 4 same-shape RANDOM `E.value` controls. Controls were not tuned.

Registered **before** R02 FINAL (`negligible_effect_registration.json`):

```
epsilon_semantic = max(0.001, empirical 95th percentile of abs sham effects)
                 = 1.4837092161178578
```

| Record | Value |
|--------|-------|
| source | `calibration_only` |
| n sham | 128 |
| sham p95 | 1.4837092161178578 |
| sham mean abs | 0.4459190701600164 |
| n random | 128 |
| random p95 | 1.4998994708061217 |
| R01 FINAL outcomes used | **false** |
| enlarged to random controls | **false** |
| registered before FINAL | **true** |
| floor | 0.001 |

Random-control p95 is reported independently and was **not** used to enlarge epsilon. That rule was registered before observing calibration outcomes.

```
EFFECT_BEARING(h) = abs(delta_E(h)) > epsilon_semantic
```

applies symmetrically to positive and negative intact effects. A non-effect-bearing row is `NOT_IDENTIFIABLE` / `CAUSALLY_UNIDENTIFIABLE_AT_REGISTERED_RESOLUTION`.

Class `SEMANTIC_CALIBRATION_INVALID` was **not** recorded.

---

## TASK 2 — Prospective control gates

Frozen before FINAL (`registration.json` / `prospective_gates`).

**Utility** (all rows): routing ≥ 0.75; mean ΔTF ≥ +0.10 nats/token; positive fraction ≥ 0.75; mean free-generation E−N lift > 0. Weak and negative rows are not excluded.

**Effect coverage:** overall ≥ 0.75; each of four strata ≥ 0.50. Computed before donor/sham filtering.

**Stratum generality (primary):** every stratum mean ΔTF > 0 and positive fraction ≥ 0.50. Whether each stratum mean exceeds `epsilon_semantic` is a secondary diagnostic, not a gate.

**ERASE / FNM:** R01 sign-invariant no-memory equivalence on **all** rows, regardless of effect size.

**Sham / donor specificity:** only on EFFECT_BEARING rows; `abs(delta_E − delta_control) > epsilon_semantic` on ≥ 0.95 of those rows. Non-effect-bearing rows are reported `NOT_IDENTIFIABLE`. Semantic donor construction was not changed. Donor pairs were assigned prospectively within stratum.

---

## TASK 3 — Explicit semantic donor-direction panel

Prospective CONTROL-ONLY panel of 32 paired counterfactual histories (`donor_direction_fixture_manifest.json`). Families: `policy_rule`, `preference_qualifier`, `factual_relation`, `instruction_state` (8 each). Identities hashed before DirectEOpt (`identities_sha256 = f429afcf97c32ad231b6bff7bd19efd8af2382b55c2a9fed00a3703d964ed998`). Not used for the naturalistic utility gate. Not overlapping FINAL.

This panel was **not scored**. Coverage failed first; the package stopped.

`donor_direction_gates.json` / `donor_direction_results.csv`: `ran=false`, `reason=not_reached`.

---

## TASK 4 — Fresh R02 FINAL semantic holdout

Completely fresh FINAL set: 64 histories, balanced 16 per stratum, IDs `0033–0048`. Hashed before DirectEOpt (`final_identities_sha256 = 6c07b8ce5c0bf4a51acabcff4a4ece5325715e9eaab7fab3b9d98e7a6f87c642`). Overlap with D04, R01, R02 calibration, and the donor-direction panel: **false**.

Protocol: canonical `E.value` only, 40 Adam steps, lr 0.05, zero initialization, same L2 envelope, frozen compiler, frozen Qwen, PAST-only. For every FINAL row independently: N, E, ERASE, FNM, SHAM, DONOR, RANDOM. No result-dependent reruns.

Class `FRESH_SEMANTIC_HOLDOUT_INSUFFICIENT` was **not** recorded.

---

## TASK 5 — R02 single-slot decision

### Utility (all 64 rows)

| Gate | Result | Threshold | Pass |
|------|--------|-----------|------|
| routing | 64/64 = 1.000 | ≥ 0.75 | yes |
| mean ΔTF | +0.323656702414155 | ≥ +0.10 | yes |
| positive fraction | 53/64 = 0.828125 | ≥ 0.75 | yes |
| mean free-generation lift | +0.003682508316013879 | > 0 | yes |
| median ΔTF | +0.13029348850250244 | (descriptive) | — |
| bootstrap 95% CI mean ΔTF | [0.1995, 0.4642] | (descriptive) | — |

Utility **passed**. Weak and negative rows were retained.

### Effect coverage

| Stratum | n bearing / n | fraction | ≥ 0.50 |
|---------|---------------|----------|--------|
| hallucination | 0/16 | 0.000 | no |
| inertia | 0/16 | 0.000 | no |
| number_game | 0/16 | 0.000 | no |
| unclear | 3/16 | 0.1875 | no |
| **overall** | **3/64** | **0.046875** | **≥ 0.75: no** |

Coverage computed before donor/sham filtering (`computed_before_donor_sham_filtering = true`).

Effect-bearing rows (all `unclear`, all positive):

| Fixture | ΔE | sham-specific | donor-specific |
|---------|-----|---------------|----------------|
| `unclear:0033` | +2.4240047931671143 | yes (abs diff 2.889) | yes (abs diff 2.060) |
| `unclear:0042` | +1.6286959648132324 | yes | yes (abs diff 2.045) |
| `unclear:0048` | +1.806023120880127 | yes | **no** (abs diff 1.385 < ε) |

61/64 rows are `NOT_IDENTIFIABLE`, not automatic causal failure.

### Stratum generality

| Stratum | mean ΔTF | median | pos. frac | bearing frac | mean > 0 | pos ≥ 0.50 | mean > ε |
|---------|----------|--------|-----------|--------------|----------|------------|----------|
| hallucination | **−0.02507** | +0.01813 | 0.5625 | 0.00 | **no** | yes | no |
| inertia | +0.03280 | +0.03274 | 0.8125 | 0.00 | yes | yes | no |
| number_game | +0.49926 | +0.42121 | 0.9375 | 0.00 | yes | yes | no |
| unclear | +0.78763 | +0.56584 | 1.000 | 0.1875 | yes | yes | no |

Bootstrap 95% CI on stratum means: hallucination [−0.133, +0.058]; inertia [+0.003, +0.059]; number_game [+0.315, +0.688]; unclear [+0.496, +1.141].

Stratum generality **failed** because hallucination mean ΔTF is negative. This is **not** the earliest class: coverage fails first. No stratum mean exceeded `epsilon_semantic` (secondary diagnostic only). Strong `number_game` / `unclear` means cannot bypass the hallucination gate (`cannot_be_bypassed_by_other_strata = true`).

### Erasure / FNM (all 64 rows)

| Gate | n pass | max abs logit Δ vs N |
|------|--------|----------------------|
| ERASE no-memory equivalence | 64/64 | 0.0 |
| FNM no-memory equivalence | 64/64 | 0.0 |

Sign-invariant. Applied to all rows regardless of effect size. Causal erasure **passed**.

### Specificity (effect-bearing only)

| Gate | n pass / n bearing | fraction | ≥ 0.95 |
|------|--------------------|----------|--------|
| sham-specific | 3/3 | 1.000 | yes |
| donor-specific | 2/3 | 0.667 | **no** |

Non-effect-bearing rows: `NOT_IDENTIFIABLE` (`ok = null`), not binary causal conclusions. Donor specificity among bearing rows failed, but this is **not** the earliest class.

### Earliest remaining dependency

Effect-bearing coverage failed overall and in every stratum.

**Primary classification:**

```
SEMANTIC_EFFECT_COVERAGE_FAILURE
```

Downstream TASK 3 scoring and TASK 6–9 were **not** run. The reader was **not** frozen as qualified.

---

## TASK 6–9 — Not reached

| Artifact | Status |
|----------|--------|
| `donor_direction_results.csv` / `donor_direction_gates.json` | `ran=false`, `reason=not_reached` |
| `semantic_multi_slot.csv` / `semantic_multi_slot_gates.json` | `ran=false`, `reason=not_reached` |
| `semantic_slot_surgery.csv` | `ran=false`, `reason=not_reached` |
| `semantic_revision_diagnostic.json` | `ran=false`, `reason=not_reached` |
| `restore_preboundary.json` / `restore_replay.json` | `ran=false`, `reason=not_reached` |
| `state_census.json` / hidden-carrier / ephemeral audits | `ran=false`, `reason=not_reached` |

Measured inherited-state bytes: **not measured** (census not reached). Canonical expectation remains E = 131456, S = 128, total = 131584, ceiling = 262144, but this package does not copy that number as a measured result.

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **NOT_ADOPTED**. Writer-family readiness was not written (`reason=reader_did_not_qualify`). TASK 11 design-only note was **not** produced.

---

## Primary classification

Exactly one earliest-dependency class:

```
SEMANTIC_EFFECT_COVERAGE_FAILURE
```

Historical D04 classification remains `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE`.  
Historical R01 classification remains `SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE`.

`ACTIVE_CANDIDATE_READER = EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** permitted.

This does **not** authorize a writer, Jeong/M.6, governance, MemoryTrap scoring, admission/retention, history-conditioned acquisition, 61000, or F12.

---

## Quality

| Command | Result |
|---------|--------|
| `uv run ruff check` on R02 modules + tests + CLI + ledger | PASS |
| `uv run ruff format --check` on those files | PASS |
| `uv run mypy` on R02 modules | PASS (no issues in 3 source files) |
| `uv run pytest tests/test_g01_d01f4_ri04_d04_r02.py` | PASS (27 tests) |

Package-specific tests cover: negligible-effect threshold uses CALIBRATION only; R01 FINAL outcomes cannot influence `epsilon_semantic`; positive and negative effect-bearing rows are symmetric; near-zero rows become `NOT_IDENTIFIABLE`, not automatic causal failure; effect coverage is computed before donor/sham filtering; per-stratum gates cannot be bypassed by strong other strata; donor-direction substitution must flip target contrast; D03 n=8192 checkpoint cannot load; frozen compiler hash enforced; selective erase leaves untouched slots bitwise identical; fresh restore rejects undeclared carrier fields.

---

## Resource accounting

Latest user-observed RunPod information (screenshot; **not** exact billed totals):

| Item | Value |
|------|-------|
| Total funded | $125.00 |
| Observed balance | $14.00 |
| Estimated cumulative consumed | ≈ $111.00 |
| Estimated remaining to $200 hard stop | ≈ $89.00 |
| This run wall time | 7038.96 s (1.955 accelerator hours) |
| Peak VRAM | 18 878 436 352 bytes |
| GPU | NVIDIA GeForce RTX 4090 |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| GPT judge calls | 0 |

USD was not invented from GPU hours. No new user-observed billing screenshot was available at package end.

The $200 hard ceiling was not exceeded. No unauthorized components were trained. No architecture search was run. The package stopped immediately on the coverage failure.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D04_R02_Semantic_Effect_Identifiability/
  registration.json
  decision_record_pin.json
  provenance.json
  r01_failure_audit.json
  semantic_calibration_manifest.json
  semantic_calibration.csv
  negligible_effect_registration.json
  sham_nuisance_distribution.json
  random_nuisance_distribution.json
  donor_direction_fixture_manifest.json
  donor_direction_results.csv
  donor_direction_gates.json
  r02_final_partition_hashes.json
  semantic_single_slot.csv
  semantic_single_slot_summary.json
  semantic_effect_coverage.json
  semantic_stratum_analysis.json
  semantic_erasure_equivalence.json
  semantic_fnm_equivalence.json
  semantic_sham_specificity.json
  semantic_donor_specificity.json
  semantic_single_slot_gates.json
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

Every artifact used for a gate is listed in `manifest.json`.

---

## Firewalls

- D04 was not rewritten.
- R01 was not rewritten and was not retrospectively declared PASS.
- A new compiler was not trained.
- The D03 n=8192 development compiler was not used.
- The D03 n=2048 compiler was not altered.
- E, the key reader, tau, M, and the continuous-token insertion point were not redesigned.
- History→E writer was not trained.
- Jeong/M.6 was not implemented.
- GradMem refinement was not implemented.
- Context distillation was not used.
- Governance was not trained.
- MemoryTrap was not scored.
- Admission/retention was not implemented.
- F was not trained.
- History-conditioned acquisition was not run.
- 61000 was not opened.
- F12 was not implemented.
- Donor-direction scoring, multi-slot, restore, and writer packages were not opened after the coverage stop.

---

## STOP

Classification E is recorded. STOP.

Do not train the writer. Do not implement Jeong/M.6. Do not train governance. Do not score MemoryTrap. Do not train admission/retention. Do not run history-conditioned acquisition. Do not open 61000. Do not implement F12.
