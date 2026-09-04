# G01-D01F4-RI04-D01 — Continuous Memory Token Compiler Autopsy
## Binding Content, Conditioning, and Nonlinear Distillation

**Work package:** G01-D01F4-RI04-D01  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** `2ca1532635dbdf6ec2cc688b808e3b0802817561`  
**Date:** 2026-09-04  
**Decision record:** DR-2026-09-03-RESA-FULL-018

---

## Purpose

RI04 established a direct M=1 continuous memory token and failed only at the compact compiler:

```
DIRECT M=1 CONTINUOUS MEMORY STATE: PASS
direct nonce: 32/32
direct semantic: mean delta_TF +2.816; 16/16 positive; free-generation lift positive
deterministic E addressing: 32/32
E.value[1024] -> Linear -> token[4096]: 17/32
```

The frozen Qwen consumer interface is therefore not the blocker. This package asks what information an oracle continuous memory token contains and what shared compiler family is required to generate it from canonical E.

This package does **not** train the history→E writer, train governance, score MemoryTrap, open 61000, or implement F12. It does **not** rewrite RI04.

---

## Provenance (preserved, not rewritten)

Required RI04 evidence commit: `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c`.  
Discovered RI04 report commit: `d73391a90a44bd1364f3234d352b0a49d5a98822`.

Sealed RI04 artifacts were snapshotted and verified unchanged.

| Package | Classification | Evidence | Report |
|---------|----------------|----------|--------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | preserved | preserved |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | preserved | preserved |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` | preserved | preserved |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` | preserved | preserved |
| RI03-D02-R02 | `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET` | preserved | preserved |
| **RI04** | **`E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE`** | **`fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c`** | **`d73391a90a44bd1364f3234d352b0a49d5a98822`** |

Direct M=1 continuous-token state existence is preserved **separately** from the failed linear compiler.

---

## Decision record

Inspected occupied IDs through DR-017. Allocated **DR-2026-09-03-RESA-FULL-018**.

Prospective findings recorded before qualification outputs:

1. Frozen Qwen can consume a directly optimized M=1 continuous token.
2. The V1 linear `E.value → token` compiler did not generalize.
3. Failure is **not** assumed to be linear capacity (hypothesis A).

Winner rule frozen before qualification: V preferred over KV if both pass; KV allowed if V fails and KV passes; not chosen from later semantic results; no checkpoint selection after qualification.

Optional oracle-token representation loss registered at weight **0.0** (unused). Behavioral NLL through frozen Qwen is primary.

---

## TASK 1 — Oracle token factorization panel

Development-only 4×4 cue/answer grid plus 4 unrelated bindings (20 oracles). Each token optimized with the **exact sealed RI04 direct-token procedure** (Adam, lr=1e-2, 150 steps, random embedding-table-row init, `bound_row_l2`, M=1). Held-out paraphrases: `query {cue} -> ` and `lookup {cue} -> `.

All 20 oracles: candidate accuracy **1.000**, large positive margins (range about +15 to +27 nats). Effective injected norms sat on the registered ceiling **1.787191**.

### Geometry (recorded, not used for the transfer conclusion)

| Relation | n pairs | mean cosine | mean L2 | mean effective norm |
|----------|---------|-------------|---------|---------------------|
| same answer / different cue | 24 | 0.184 | 2.282 | 1.787 |
| same cue / different answer | 24 | 0.115 | 2.377 | 1.787 |
| unrelated binding | 142 | 0.095 | 2.404 | 1.787 |

Same-answer tokens are only modestly closer than unrelated tokens. Geometry does **not** identify a unique answer prototype.

### Cross-use (behavioral)

| Intervention | Accuracy |
|--------------|----------|
| token(cue_A, X) queried with cue_B whose desired answer is also X | **1.000** |
| token(cue_A, X) queried with cue_A targeting Y | **0.000** |
| donor token from another complete binding, scored as the donor answer | **1.000** |

Oracle state transfers by **answer identity**, not complete binding identity. A token optimized for X produces X under a different cue that shares X, does not produce Y under the original cue, and a donor token produces the donor's answer. This conclusion is behavioral; cosine geometry was not used for it.

---

## TASK 2 / 3 / 4 — Shared nonlinear compilers and census

Three arms, same architecture, matched budget, output exactly one 4096-d token:

```
Linear(input_dim -> 4096) -> SiLU -> Linear(4096 -> 4096) -> RMSNorm -> bound_row_l2
```

No bias. No query-conditioned compiler. Qwen frozen.

| Arm | Input | Parameters |
|-----|-------|------------|
| V | E.value [1024] | 20 975 616 |
| K | E.key [1024] | 20 975 616 |
| KV | concat(E.key, E.value) [2048] | 25 169 920 |

KV input adds **zero** inherited canonical bytes (`E.key` is already state).

Primary loss: answer-token NLL through frozen Qwen, with same-cue/different-value and same-value/different-cue counterfactuals, randomized physical slots, randomized occupancy `{1,2,4,8}`, and three training query templates. Representation loss weight 0.0.

Training universe frozen **before** qualification outputs: 16 banks × 8 = **128** distinct cue-answer pairings. Qualification cue IDs and answer IDs were disjoint. No train/qual contamination.

### Training-data census (actual optimizer exposure)

| Arm | steps | distinct cues | distinct answers | distinct pairings | paraphrase templates used | physical slots used | occupancy counts 1/2/4/8 |
|-----|-------|---------------|------------------|-------------------|---------------------------|---------------------|--------------------------|
| V | 400 | 122 | 122 | 122 | 3/3 | 32/32 | 107 / 94 / 100 / 99 |
| K | 400 | 123 | 123 | 123 | 3/3 | 32/32 | 98 / 103 / 106 / 93 |
| KV | 400 | 123 | 123 | 123 | 3/3 | 32/32 | 103 / 103 / 94 / 100 |

Train universe size: 128 cues, 128 answers, 128 pairings. Compilers were frozen before qualification. No checkpoint selection.

---

## TASK 5 — Fresh nonce compiler qualification

Eight simultaneous E bindings, 4 banks × 8 = 32 evaluations. Fresh disjoint cues, answers, pairings, and physical slots. Cosine-top1 addressing unchanged.

| Gate | V | K | KV | Threshold |
|------|---|---|----|-----------|
| Intended slot selection | **1.000** | **1.000** | **1.000** | ≥ 0.875 |
| Candidate answer accuracy | **0.656** (21/32) | **0.031** (1/32) | **0.750** (24/32) | ≥ 0.875 |
| Mean association margin | **+2.157** | **−1.930** | **+2.246** | ≥ +1.0 |
| Held-out paraphrase acc | **0.656** | **0.125** | **0.766** | ≥ 0.875 |
| Physical slot permutation | True | True | True | required |
| Random E does not reproduce | True | True | True | required |
| **Passed** | **False** | **False** | **False** | all required |

Addressing is not the failure. K did **not** pass, so no K-only leakage acceptance. Winner rule selected **none**. TASK 7 and TASK 8 were not reached (`restore_replay.json`: `ran=false`, `reason=not_reached`).

KV beat V, which beat K, consistent with binding context helping a shared compiler, but none reached 0.875.

---

## TASK 6 — Oracle-token learnability diagnostic

Required because V, K, and KV all failed.

Eight development bindings × four independent M=1 inits from the sealed RI04 procedure.

| Measurement | Result |
|-------------|--------|
| Behavioral equivalence (all inits accurate) | **1.000** (8×4 all accurate) |
| Mean pairwise cosine among inits of the same binding | **0.214** |
| Registered non-identifiable rule (eq ≥ 0.875 and cosine < 0.50) | **True** |

Many geometrically different tokens produce the same behavior. Direct vector regression to a single oracle token is ill-conditioned. Oracle representation is **non-identifiable**.

Experimenter-only upper bound: per-binding nonlinear map of frozen `E.key`/`E.value` (KV), not deployable, canonical state unchanged. Accuracy **1.000** (8/8). Compact E has **not** lost the information needed to construct a functional continuous token when a per-binding function is allowed.

---

## TASK 7 / 8 — Not reached

No compiler arm passed fresh-nonce qualification. Compact semantic DirectEOpt, multi-slot semantic E, and hard POM restore were not run.

---

## State accounting

Canonical `{E,S}` recomputed:

| Field | Bytes |
|-------|-------|
| E | 131 456 |
| S | 128 |
| **Total** | **131 584** |

≤ 262 144. Hidden-carrier audit PASS (undeclared empty). Compiler weights: static shared parameters. Generated 4096-d tokens and Qwen K/V: ephemeral current-call tensors. KV compiler **input** adds zero inherited bytes.

---

## Scientific distinction

Prospective hypotheses for the RI04 linear failure:

| Hypothesis | Verdict |
|------------|---------|
| A. Oracle token is VALUE content; linear compiler lacked capacity | **Not supported as the full account.** A nonlinear V compiler still failed 21/32. |
| B. Oracle token is the full CUE/VALUE binding; E.value alone is insufficient | **Not the oracle's behavioral content.** Cross-use transfers by answer identity. KV helped the shared compiler (24/32 vs 21/32) but did not qualify. |
| C. Oracle solutions are highly non-unique; vector regression is ill-conditioned | **Supported.** Independent inits: cosine 0.214, behavioral equivalence 1.000. |
| D. Compact E.value/E.key lost the information needed for a functional token | **Rejected.** Per-binding function of frozen E.key/E.value: 8/8. |

---

## Primary Classification

```
ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE
```

Exactly class D of the registered set.

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** adopted. Future compilers should be trained behaviorally rather than against a canonical oracle vector. This package already used behavioral NLL; the remaining shared-compiler generalization gap is **not** a license to immediately enlarge the compiler, and it is **not** compact-E information loss.

Do **not** train the amortized history → E writer. Do **not** train governance.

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
| Accelerator hours | 0.534985 |
| Failed-run hours (this process) | 0.0 |
| Runner wall time | 1925.947 s |
| Peak VRAM | 18 878 436 352 bytes (~17.58 GiB) |
| GPU | NVIDIA GeForce RTX 4090 |
| Last user-observed cumulative rental | **$42.34** (stale anchor; not updated) |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| Remaining to $200 hard stop (anchor arithmetic) | $157.66 |
| GPT judge calls | 0 |

USD was not estimated from this run.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D01_Continuous_Memory_Token_Compiler_Autopsy/
  registration.json
  decision_record_pin.json
  architecture_manifest.json
  oracle_token_factorization.csv
  oracle_geometry.json
  oracle_cross_use.csv
  oracle_transfer_interpretation.json
  compiler_manifest.json
  compiler_training_census.json
  compiler_training.csv
  compiler_qualification.csv
  compiler_arm_gates.json
  winner_rule.json
  task6_learnability.json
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
- Direct continuous tokens are not canonical state.
- `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **NOT_ADOPTED**.
