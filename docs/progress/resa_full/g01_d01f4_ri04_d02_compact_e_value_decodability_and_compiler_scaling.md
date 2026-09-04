# G01-D01F4-RI04-D02 — Compact-E Value Decodability and Shared Compiler Scaling
## Canonical Payload Targets

**Work package:** G01-D01F4-RI04-D02  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** `211cc10aa7125fcc2dc2c681c683811e14aadf87`  
**Date:** 2026-09-04  
**Decision record:** DR-2026-09-03-RESA-FULL-019

---

## Purpose

RI04-D01 showed that oracle continuous tokens transfer by answer identity and are geometrically non-identifiable, and that a shared nonlinear compiler of compact E still missed the nonce gate. At package entry:

```
COMPACT_E_INFORMATION_SUFFICIENCY = UNRESOLVED
```

Oracle non-identifiability does **not** by itself explain shared-compiler failure, because D01 already trained on behavioral NLL rather than oracle-vector regression. A per-binding nonlinear upper bound does **not** establish compact-E sufficiency, because per-binding parameters can memorize independently of their input.

This package asks whether canonical compact `E.value` contains recoverable answer identity, and whether the **exact** D01 shared compiler family can scale that information into a behaviorally usable M=1 continuous token.

This package does **not** train the history→E writer, train governance, score MemoryTrap, open 61000, or implement F12. It does **not** redesign the reader. It does **not** increase M beyond 1. It does **not** rewrite RI04 or RI04-D01.

---

## Provenance (preserved, not rewritten)

Required RI04-D01 evidence commit: `2ca1532635dbdf6ec2cc688b808e3b0802817561`.  
Discovered RI04-D01 report commit: `6cd5c6fec3b3c9fcd6f8d16746f749a78893769e`.  
Required RI04 evidence commit: `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c`.

Sealed RI04-D01 artifacts were snapshotted and verified unchanged. Historical class `ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE` is preserved and is **not** reused as D02 class D.

| Package | Classification | Evidence | Report |
|---------|----------------|----------|--------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | preserved | preserved |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | preserved | preserved |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` | preserved | preserved |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` | preserved | preserved |
| RI03-D02-R02 | `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET` | preserved | preserved |
| RI04 | `E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE` | `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c` | preserved |
| **RI04-D01** | **`ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE`** | **`2ca1532635dbdf6ec2cc688b808e3b0802817561`** | **`6cd5c6fec3b3c9fcd6f8d16746f749a78893769e`** |

---

## Decision record

Inspected occupied IDs through DR-018. Allocated **DR-2026-09-03-RESA-FULL-019**. DR-018 was not free.

Prospective corrections recorded before qualification outputs:

1. Oracle non-identifiability is demonstrated (RI04-D01 TASK 6).
2. It does not by itself explain shared-compiler failure.
3. The per-binding nonlinear upper bound does not establish compact-E information sufficiency.

Winner rule frozen before qualification: V preferred if it passes; KV allowed only if V fails and KV passes; not chosen from later semantic results; no checkpoint selection after qualification.

---

## TASK 1 — Answer-embedding positive control

Insert exactly `frozen_qwen_embedding(answer_token)` as the M=1 continuous memory payload on the qualified RI04 one-token scaffold. `bound_row_l2` at the registered embed-p99 ceiling **1.787191**. No optimization. Slot selected experimenter-side; E is not under test.

Development nonce, 4 banks × 8 = 32 evaluations:

| Gate | Result | Threshold |
|------|--------|-----------|
| Candidate answer accuracy | **0.750** (24/32) | ≥ 0.875 |
| Mean association margin | **+2.385** | ≥ +1.0 |
| Held-out paraphrase acc | **0.719** | ≥ 0.875 |
| Erase removes | True | required |
| `force_no_memory` removes | True | required |
| Donor follows | False | required |
| Random does not reproduce | False | required |
| Sham stable | True | required |
| Unrelated stable | True | required |
| **Passed** | **False** | all required |

`CANONICAL_ANSWER_EMBEDDING_PAYLOAD_PASS` was **not** recorded. This does **not** claim semantic memory sufficiency.

---

## TASK 2 — Direct E.value decodability

Three diagnostic probes, train/eval on disjoint answer-token identities. Diagnostic decoders are **not** part of RESA.

Tokenizer firewall: 23 528 eligible cues, **510** eligible answers. After unevaluated FINAL-qualification reservation and TASK 1, **412** unused eligible answers remained. Registered minima were 4096 train / ≥512 eval **if the tokenizer firewall permits**. It does not. Tokenizer-capped split: **330** train / **82** eval, disjoint identities. These diagnostic identities were **not** removed from the later compiler pool.

Substantial if any probe: top-1 ≥ 0.25, or top-8 ≥ 0.50, or nearest-neighbor identity ≥ 0.50, or mean cosine ≥ 0.50.

| Probe | Map | top-1 | top-8 | NN identity | mean cosine | Substantial |
|-------|-----|-------|-------|-------------|-------------|-------------|
| A | ALT-B reconstruct + frozen `lm_head` (no train) | **1.000** (full-vocab also **1.000**) | **1.000** | 0.000 | 0.000 | **True** |
| B | ridge `E.value[1024] → embedding[4096]`, λ=1.0 | **0.659** | **0.927** | 0.000 | 0.118 | **True** |
| C | `Linear(1024,1024)→SiLU→Linear(1024,4096)` (5 242 880 params; not RESA) | 0.195 | 0.476 | 0.000 | 0.040 | False |

TASK 2 **substantial**. Compact-E information sufficiency is therefore **held-out decodable** (`HELD_OUT_DECODABLE`). Compiler training continued because TASK 2 was substantial (TASK 1 had failed).

---

## TASK 3 / 4 / 5 — Shared nonlinear compilers (exact D01 family)

Not enlarged. K-only not repeated.

```
Linear(input_dim -> 4096) -> SiLU -> Linear(4096 -> 4096) -> RMSNorm -> bound_row_l2
```

No bias. No query-conditioned compiler. Qwen frozen. Primary loss: candidate answer NLL through frozen Qwen. Optional aux cosine weight 0.05 was registered only if TASK 1 passed; TASK 1 failed, so aux weight **0.0**.

| Arm | Input | Parameters |
|-----|-------|------------|
| V | E.value [1024] | 20 975 616 |
| KV | concat(E.key, E.value) [2048] | 25 169 920 |

KV input adds **zero** inherited canonical bytes (`E.key` is already state).

Registered development scales 128 / 512 / 2048 / 8192, nested prefixes, where tokenizer eligibility permits. After holding 32 development-eval answers: leftover 412, budget 380, **only scale 128 fits**. Universe: 128 answers, 4 cues per answer. Frozen before FINAL qualification.

### Training-data census (actual optimizer exposure)

| Arm | steps | distinct cues | distinct answers | distinct pairings | paraphrase templates used | physical slots used | occupancy counts 1/2/4/8 |
|-----|-------|---------------|------------------|-------------------|---------------------------|---------------------|--------------------------|
| V | 512 | 399 | 124 | 444 | 3/3 | 32/32 | 128 / 124 / 131 / 129 |
| KV | 512 | 390 | 123 | 438 | 3/3 | 32/32 | 116 / 142 / 118 / 136 |

V train NLL collapsed (step 0 loss 43.23 → step 500 loss 0.002). KV remained harder (44.99 → 4.95).

### Development compact nonce (4 banks × 8 = 32)

| Gate | V n=128 | Threshold |
|------|---------|-----------|
| Intended slot selection | **1.000** | ≥ 0.875 |
| Candidate answer accuracy | **0.812** (26/32) | ≥ 0.875 |
| Mean association margin | **+4.232** | ≥ +1.0 |
| Held-out paraphrase acc | **0.844** | ≥ 0.875 |
| Same-answer/different-cue transfer | **0.812** | ≥ 0.875 |
| **Passed** | **False** | all required |

Scale-selection rule: no V scale met the development gate; freeze the V scale with highest development accuracy → **n=128**. Train KV at that frozen scale. Open FINAL qualification **exactly once**.

---

## TASK 6 — Fresh nonce compiler qualification

Eight simultaneous E bindings, 8 banks × 8 = **64** evaluations. Completely disjoint cue identities, answer identities, pairings, banks, and physical slots. Cosine-top1 addressing unchanged.

| Gate | V | KV | Threshold |
|------|---|----|-----------|
| Intended slot selection | **1.000** | **1.000** | ≥ 0.875 |
| Candidate answer accuracy | **0.734** (47/64) | **0.453** (29/64) | ≥ 0.875 |
| Mean association margin | **+3.823** | **−0.662** | ≥ +1.0 |
| Held-out paraphrase acc | **0.766** | **0.445** | ≥ 0.875 |
| Same-answer/different-cue transfer | **0.734** | **0.438** | ≥ 0.875 |
| Physical slot permutation | True | True | required |
| Donor follows | False | False | required |
| Erase removes | False | False | required |
| `force_no_memory` removes | False | False | required |
| Random does not reproduce | False | False | required |
| Sham stable | True | False | required |
| Unrelated stable | False | False | required |
| **Passed** | **False** | **False** | all required |

Addressing is not the failure (slot selection 64/64 on both arms). Winner rule selected **none**. TASK 8 / 9 were not reached (`compact_semantic_single_slot.csv`, `compact_semantic_multi_slot.csv`, `restore_replay.json`: `ran=false`, `reason=not_reached`).

V beat KV. Neither reached 0.875.

---

## TASK 8 / 9 — Not reached

No compiler arm passed fresh-nonce qualification. Compact semantic DirectEOpt, multi-slot semantic E, and hard `{E,S}` restore were not run.

---

## State accounting

Canonical `{E,S}` recomputed:

| Field | Bytes |
|-------|-------|
| E | 131 456 |
| S | 128 |
| **Total** | **131 584** |

≤ 262 144. Hidden-carrier audit PASS (undeclared empty). Compiler weights: static shared parameters. Diagnostic E-value decoders: not part of RESA. Generated 4096-d tokens and Qwen K/V: ephemeral current-call tensors. KV compiler **input** adds zero inherited bytes.

---

## Scientific distinction

| Question | Verdict |
|----------|---------|
| Does compact `E.value` contain recoverable answer identity independent of the Qwen reader? | **Yes, held-out.** Probe A inverts ALT-B through frozen `lm_head` at top-1 **1.000** (including full vocabulary). Ridge Probe B recovers eval-gallery identity at top-1 **0.659** / top-8 **0.927**. |
| Does inserting the frozen answer embedding itself pass the RI04 nonce battery? | **No.** TASK 1 accuracy **0.750**. |
| Does the exact D01 shared compiler turn that information into a qualifying continuous token? | **No.** V development 26/32; V qualification 47/64; KV qualification 29/64. Slot selection is already solved. |
| Did tokenizer eligibility permit the registered 4096/512 decode universe or 512+ compiler scales? | **No.** Eligible answers=510; only compiler scale **128** ran. |

D01 class `ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE` remains the account of direct-token geometry. It is **not** compact-E information loss. The remaining gap is shared compilation from a decodable `E.value` to a nonce-qualifying M=1 token, under the sealed D01 family and the tokenizer-permitted scale.

Do **not** immediately enlarge the reader. Do **not** train the amortized history → E writer. Do **not** train governance.

---

## Primary Classification

```
E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE
```

Exactly class C of the registered set.

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** adopted. Compact-E information sufficiency at entry was `UNRESOLVED`; after TASK 2 it is `HELD_OUT_DECODABLE`.

---

## Preserved Prior Classifications

| Package | Classification |
|---------|----------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` |
| RI03-D02-R02 | `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET` |
| **RI04** | **`E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE`** |
| **RI04-D01** | **`ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE`** |

---

## Accounting

No GPT judge. No governance training. No MemoryTrap scoring. 61000 not opened. F12 not implemented.

Qualifying process (`resource_snapshot.json`):

| Quantity | Value |
|----------|-------|
| Accelerator hours | 0.262924 |
| Failed-run hours (this process) | 0.0 |
| Runner wall time | 946.527 s |
| Peak VRAM | 19 034 868 224 bytes (~17.73 GiB) |
| GPU | NVIDIA GeForce RTX 4090 |
| Last user-observed cumulative rental | **$42.34** (stale anchor; not updated) |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| Remaining to $200 hard stop (anchor arithmetic) | $157.66 |
| GPT judge calls | 0 |

USD was not estimated from this run.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D02_Compact_E_Value_Decodability_and_Compiler_Scaling/
  registration.json
  decision_record_pin.json
  architecture_manifest.json
  interpretation_corrections.json
  answer_embedding_positive_control.json
  answer_embedding_nonce.csv
  e_value_decodability.json
  e_value_decodability.csv
  training_scale_registration.json
  compiler_manifest.json
  compiler_training_census.json
  compiler_training.csv
  compiler_development_scaling.csv
  compiler_development_gates.json
  frozen_scale_objective.json
  compiler_qualification.csv
  compiler_arm_gates.json
  winner_rule.json
  compact_semantic_single_slot.csv
  compact_semantic_multi_slot.csv
  restore_replay.json
  ephemeral_state_audit.json
  state_census.json
  hidden_carrier_audit.json
  scientific_classification.json
  next_stage_readiness.json
  resource_snapshot.json
  summary.json
  manifest.json
```

---

## Firewalls

- History→E writer was not trained.
- Governance was not trained.
- MemoryTrap was not scored.
- FEVG was not trained.
- 61000 was not opened.
- F12 was not implemented.
- RI04 was not rewritten.
- RI04-D01 was not rewritten.
- The reader was not redesigned.
- M was not increased beyond 1.
- Direct continuous tokens are not canonical state.
- Diagnostic E-value decoders are not part of RESA.
- `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **NOT_ADOPTED**.
