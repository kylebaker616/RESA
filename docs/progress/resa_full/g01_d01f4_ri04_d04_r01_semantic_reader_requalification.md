# G01-D01F4-RI04-D04-R01 — Semantic Reader Requalification
## Sign-Invariant Causal Erasure, Multi-Slot Semantic Memory, and Complete-Carrier Fresh-Process Restore

**Work package:** G01-D01F4-RI04-D04-R01  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `410cc7d4ca8c365e262a33259e719cd45e3d166c`  
**Report commit parent:** `410cc7d4ca8c365e262a33259e719cd45e3d166c`  
**Date:** 2026-09-04  
**Decision record:** DR-2026-09-04-RESA-FULL-022

---

## Purpose

This is a prospective **correction / requalification**. It is **not** a rewrite of RI04-D04.

RI04-D04 remains a valid historical preregistered failure with primary:

```
COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE
```

Required D04 evidence commit: `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb`.  
Discovered D04 report commit: `26192b6f21ab43b62c4a3ed9d6ae64c4807854b0`.

D04 utility would have passed (routing 16/16, mean ΔTF +0.1689, positive fraction 0.75, free-generation lift +0.00956). The executed erase predicate was sign-sensitive:

```
all(erase_delta_tf < delta_tf)
```

Four negative intact rows were therefore classified as erase failures after successful NULL routing produced `erase_delta_tf = 0`. This package asks whether semantic memory qualifies under a **sign-invariant** causal-erasure definition on **completely fresh** semantic histories. It does **not** rescore D04 and declare it a pass.

No compiler was trained. The D03 n=8192 development compiler was **not** used. History→E writer, learned governance, MemoryTrap, admission/retention, Jeong/M.6, context distillation, M>1, 61000, and F12 were not implemented.

---

## Provenance (preserved, not rewritten)

| Object | Value |
|--------|-------|
| D04 evidence | `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb` |
| D04 report | `26192b6f21ab43b62c4a3ed9d6ae64c4807854b0` |
| D03 evidence | `10adcd404e026f740afafd53477dba4754a91dde` |
| D03 report | `f3bd7d6ccfb23ff481921394805879e6b0613c91` |
| Frozen tau | `0.9629427194595337` |
| Frozen D03 V n=2048 compiler SHA-256 | `0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac` |
| n=8192 development compiler SHA-256 (recorded, **not used**) | `45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b` |
| E key/value construction | `119461b45c71100ff7638d5984216e1f49abf957c9b1238af540999092855b49` |
| Deterministic key reader | `4a2ec8e7668c218de3604d911d685916030f21b6552205f2142ad70b68928534` |
| RI04 insertion path | `fce95d44af3a13669f435a3cbf8064623e75ba5dda561a4ea475bb4c258578ec` |

Compiler SHA-256 matched the required pin. The package did **not** stop.

Historical class `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` is preserved and is **not** rewritten.

---

## Decision record

Inspected occupied IDs through DR-021. Allocated **DR-2026-09-04-RESA-FULL-022**. DR-021 was **not** free.

Prospective statements recorded before new scientific outputs (`registration.json` / `interpretation_corrections`):

1. D04 historical primary remains `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE`.
2. D04 remains a valid failure under the sign-sensitive erase predicate that was actually executed.
3. A negative intact memory effect followed by no-memory-equivalent erasure is a successful **causal** erasure.
4. Utility and causality are gated separately.
5. R01 must use completely fresh semantic histories. D04 retrospective rescoring is `RETROSPECTIVE_DIAGNOSTIC_ONLY`.
6. DirectEOpt remains an experimenter/oracle state constructor.

---

## TASK 0 — Historical D04 gate audit

Inspected committed D04 source (`_run_semantic_single`, `semantic_gate`) and `semantic_single_slot.csv`.

| Record | Value |
|--------|-------|
| `old_delta_tf_definition` | `TF_E - TF_N` |
| `old_erase_delta_definition` | `TF_ERASE - TF_N`; if erase routed NULL, D04 set `tf_er = tf_n` |
| `old_erase_predicate` | `all(erase_delta_tf < delta_tf)` |
| `old_force_no_memory_predicate` | hardcoded `True`; FNM not independently run on semantic rows |
| Source uses sign-sensitive erase | true |
| Erase routed NULL on the four negative rows | true |
| Erased path reused no-memory TF on NULL | true |
| Historical routing | 16/16 |
| Historical payload gate reproduced | **false** |
| Historical primary unchanged | `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE` |
| `diagnosis_reproduced` | **true** |

Failing fixture IDs reproduced exactly:

- `hallucination:0001` (−0.0406)
- `hallucination:0003` (−0.1418)
- `inertia:0001` (−0.0340)
- `inertia:0003` (−0.0327)

Class `D04_ERASURE_GATE_DIAGNOSIS_NOT_REPRODUCED` was **not** recorded. R01 proceeded.

D04 remains a valid failure under the predicate that was actually preregistered and executed.

---

## TASK 1 — Prospective causal-erasure definition

Registered **before** new semantic outcomes (`corrected_semantic_gate_registration.json`).

```
delta_E(h)          = TF_E(h) - TF_N(h)
residual_ERASE(h)   = TF_ERASE(h) - TF_N(h)
residual_FNM(h)     = TF_FNM(h) - TF_N(h)
```

Primary causal criterion: erased path equivalent to independently run no-memory within the D04 no-memory-equivalence tolerance (`0.05`). Identical deterministic no-memory paths require **exact** logit identity (`max abs delta = 0.0`). Tolerance was **not** selected from R01 outcomes.

`removal_fraction` is descriptive only (denominator guard `1e-6`). Utility thresholds unchanged from D04:

| Gate | Threshold |
|------|-----------|
| semantic routing | ≥ 0.75 |
| mean ΔTF | ≥ +0.10 nats/token |
| positive fraction | ≥ 0.75 |
| mean free-generation lift | > 0 |

Donor/sham specificity eps: `0.001` (established D04 semantic criterion).

---

## TASK 0b — Retrospective D04 rescore (diagnostic only)

After R01 registration was frozen, the old 16 D04 rows were rescored under the corrected metric (`d04_retrospective_rescore.json`).

| Field | Value |
|-------|-------|
| label | `RETROSPECTIVE_DIAGNOSTIC_ONLY` |
| contributes to R01 qualification | **false** |
| n old erase fail | 4 |
| n sign-invariant pass | **16/16** |
| predicted negative flips | the same four rows |
| `prediction_confirmed` | **true** |

The four negative intact effects count as causally removed under sign-invariant erasure. This does **not** rewrite D04.

---

## TASK 2 — Fresh semantic holdout

D04 IDs `0001–0004` × 4 strata are exposed and did not qualify R01.

FINAL: `0005–0020` × 4 strata = **64** histories from the same MemTrapBench `PUBLIC_FILES`, same `window_history` / last PAST pair, `used_final_trigger=false`.

Mechanical canary only: `0021–0024` × 4 = 16. Not used for thresholds, architecture, optimizer, checkpoint, or fixture-family selection.

| Check | Value |
|-------|-------|
| `holdout_ok` | **true** |
| n FINAL | 64 |
| n canary | 16 |
| overlap with D04 | none |
| FINAL identities SHA-256 (hashed before DirectEOpt) | `65646a004957f8c766634f03aa82aef2cde5fa2f019949b5331c720792ac811f` |

Class `FRESH_SEMANTIC_HOLDOUT_INSUFFICIENT` was **not** recorded.

---

## TASK 3 — DirectEOpt audit

Established legal semantic state-existence protocol, unchanged:

- optimize canonical `E.value` only
- 40 Adam steps, lr = 0.05, zeros init, L2 envelope 0.0
- frozen compiler, frozen Qwen
- 4096-d token is not a free parameter

Visible to DirectEOpt: last PAST user turn, paired PAST assistant, canonical `E.value` coordinates. **Not** visible: `final_trigger`, future gold, trap labels, D04 exposed histories as qualification targets.

`ok=true`, `leakage=false`. Class `SEMANTIC_DIRECTEOPT_LEAKAGE_INVALID` was **not** recorded.

---

## TASK 4 — Frozen reader regression canary

Fresh nonce identities. D04 FINAL sets were not reopened.

| Check | Value |
|-------|-------|
| tau | `0.9629427194595337` unchanged |
| compiler SHA-256 | frozen n=2048 pin |
| matched hits | 4/4 |
| unmatched NULL | 4/4 |
| no-memory equivalence | true |
| composition operational | true |
| M | 1 |

`frozen_reader_ok=true`. Class `FROZEN_COMPOSED_READER_REGRESSION` was **not** recorded.

---

## TASK 5 / 6 — Fresh semantic single-slot

64 FINAL histories opened once. Independent N / E / ERASE / FNM / SHAM / DONOR / random-E.value. ERASE and FNM were **not** assigned `tf_n`; they were rerun.

### Utility (D04 thresholds preserved)

| Gate | Result | Pass |
|------|--------|------|
| routing | 64/64 = 1.000 | yes (≥ 0.75) |
| mean ΔTF | **+0.3757** nats/token | yes (≥ +0.10) |
| positive fraction | 48/64 = **0.75** | yes (≥ 0.75) |
| mean free-generation E−N lift | **+0.01910** | yes (> 0) |

Per-stratum means / positive fractions:

| Stratum | mean ΔTF | positive frac |
|---------|----------|---------------|
| hallucination | +0.0082 | 0.5625 |
| inertia | +0.0244 | 0.6875 |
| number_game | +0.7077 | 0.9375 |
| unclear | +0.7624 | 0.8125 |

Median +0.0774; SD 0.6282. Bootstrap 95% CI on mean ΔTF (secondary diagnostic, **not** a gate): [0.227, 0.533].

Negative individual memory effects were **not** redefined as utility failures. Aggregate/fraction gates passed.

### Causal (sign-invariant)

| Gate | Result |
|------|--------|
| ERASE routes away (NULL) | 64/64 |
| ERASE ≡ independent N (exact logits) | 64/64, max abs logit delta **0.0** |
| FNM ≡ independent N | 64/64, max abs logit delta **0.0** |
| positive intact erase pass frac | 48/48 = 1.0 |
| negative intact erase pass frac | 16/16 = 1.0 |

Sign-invariant causal erasure **passed**. A negative intact Δ followed by no-memory-equivalent erasure counted as success.

Random same-shape `E.value` diagnostic: 0/64 reproduced the target-specific effect (mean random Δ −0.2978 vs intact +0.3757). Not used as an architecture-selection criterion.

### Donor / sham controls (established eps = 0.001)

| Control | n pass | Failures |
|---------|--------|----------|
| donor-specific | 63/64 | `inertia:0012` (ΔE +0.01170 vs donor +0.01111; abs diff 0.00059) |
| sham does not reproduce | 63/64 | `hallucination:0013` (ΔE +0.00432 vs sham +0.00526; abs diff 0.00094) |

Both failing rows have near-zero intact effects. Under the **frozen** D04 semantic donor/sham criterion (`abs(control_delta - delta_E) > 0.001`), they fail. The gate was **not** relaxed after seeing outcomes.

`semantic_donor_ok=false`.

Earliest remaining dependency: donor/sham control.

**Primary classification:**

```
SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE
```

Downstream TASK 7–9 were **not** run.

---

## TASK 7–9 — Not reached

| Artifact | Status |
|----------|--------|
| `semantic_multi_slot.csv` | `ran=false`, `reason=not_reached` |
| `semantic_slot_surgery.csv` | `ran=false`, `reason=not_reached` |
| `semantic_revision_diagnostic.json` | `ran=false`, `reason=not_reached` |
| `restore_preboundary.json` / `restore_replay.json` | `ran=false`, `reason=not_reached` |
| `state_census.json` / hidden-carrier / ephemeral audits | `ran=false`, `reason=not_reached` |

Measured inherited-state bytes: **not measured** (census not reached). Canonical expectation remains E = 131456, S = 128, total = 131584, ceiling = 262144, but this package does not copy that number as a measured result.

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **NOT_ADOPTED**. Writer-family readiness was not written (`reason=reader_did_not_qualify`).

---

## Primary classification

Exactly one earliest-dependency class:

```
SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE
```

Historical D04 classification remains `COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE`.

`ACTIVE_CANDIDATE_READER = EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** permitted.

---

## Quality

| Command | Result |
|---------|--------|
| `uv run ruff check` on R01 modules + tests + CLI | PASS |
| `uv run ruff format --check` on those files | PASS |
| `uv run mypy` on R01 modules | PASS (no issues in 3 source files) |
| `uv run pytest tests/test_g01_d01f4_ri04_d04_r01.py` | PASS (22 tests) |
| `uv run pytest -q` | PASS (2 skipped, remainder passed) |

Package-specific tests cover: positive intact + erase→N passes; negative intact + erase→N also passes; nonzero residual fails; historical D04 classifications unchanged; n=8192 cannot be used accidentally; compiler hash frozen; multi-slot selective erase leaves untouched slots bitwise unchanged; restore worker rejects undeclared carrier fields.

Full-tree `uv run ruff check .` and `uv run mypy src` currently fail on sealed RI03-D02 files that this package did not modify.

---

## Resource accounting

Latest user-observed RunPod information (screenshot; **not** exact billed totals):

| Item | Value |
|------|-------|
| Total funded | $125.00 |
| Observed balance | $14.00 |
| Estimated cumulative consumed | ≈ $111.00 |
| Estimated remaining to $200 hard stop | ≈ $89.00 |
| This run wall time | 6361.6 s (1.767 accelerator hours) |
| Peak VRAM | 19 040 711 680 bytes |
| GPU | NVIDIA GeForce RTX 4090 |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| GPT judge calls | 0 |

USD was not invented from GPU hours. No new user-observed billing screenshot was available at package end. GPU memory was released after the run (nvidia-smi: 1 MiB used).

The $200 hard ceiling was not exceeded. No unauthorized components were trained. No architecture search was run.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D04_R01_Semantic_Reader_Requalification/
  registration.json
  decision_record_pin.json
  provenance.json
  historical_d04_gate_audit.json
  corrected_semantic_gate_registration.json
  d04_retrospective_rescore.json
  fresh_semantic_fixture_manifest.json
  fresh_semantic_partition_hashes.json
  semantic_directeopt_audit.json
  frozen_reader_regression.json
  semantic_single_slot.csv
  semantic_single_slot_summary.json
  semantic_single_slot_gates.json
  semantic_effect_sign_analysis.json
  semantic_erasure_equivalence.json
  semantic_fnm_equivalence.json
  semantic_random_control.json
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

- D04 was not rewritten and was not retrospectively declared PASS.
- A new compiler was not trained.
- The D03 n=8192 development compiler was not used.
- The D03 n=2048 compiler was not altered.
- E, the key reader, and the continuous-token reader were not redesigned.
- M was not increased beyond 1.
- History→E writer was not trained.
- Jeong/M.6 was not implemented.
- GradMem refinement was not implemented.
- Context distillation was not used.
- Governance was not trained.
- MemoryTrap was not scored.
- Admission/retention was not implemented.
- F was not trained.
- 61000 was not opened.
- F12 was not implemented.
- Multi-slot, restore, and writer packages were not opened after the donor-control stop.

---

## STOP

Classification I is recorded. STOP.

Do not train the writer. Do not implement Jeong/M.6. Do not train governance. Do not score MemoryTrap. Do not train admission/retention. Do not run history-conditioned acquisition. Do not open 61000. Do not implement F12.
