# G01-D01F4-RI04-D03 — Large-Universe Continuous Memory Compiler
## Token-ID Payload Scaling and Causal Generalization

**Work package:** G01-D01F4-RI04-D03  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** `10adcd404e026f740afafd53477dba4754a91dde`  
**Date:** 2026-09-04  
**Decision record:** DR-2026-09-03-RESA-FULL-020

---

## Purpose

RI04 established that one directly optimized M=1 continuous input token is sufficient for arbitrary nonce memory and rich semantic memory in frozen Qwen3-8B.

RI04-D02 established that canonical `E.value` retains answer identity:

- deterministic ALT-B reconstruction + frozen `lm_head`: held-out/full-vocabulary answer top-1 = 1.000
- ridge `E.value` → embedding: held-out answer top-1 = 0.659, top-8 = 0.927

The shared continuous-token compiler did not qualify (V 47/64 = 0.734) and required causal controls failed. Critically, the preregistered compiler-scaling experiment was not actually executed beyond 128 answers because the printable-context-stable answer surface firewall yielded only 510 eligible answers.

Therefore RI04-D02 does **not** establish that shared compiler scaling fails.

This package removes that fixture bottleneck without changing the reader. Answers are arbitrary valid frozen-tokenizer token IDs. Candidate-set scoring is `logP(token_id_j | exact same query prefix)`. No decode→re-encode round trip defines correctness.

This package does **not** train the history→E writer, train governance, score MemoryTrap, open 61000, or implement F12. It does **not** redesign the reader. It does **not** increase M beyond 1. It does **not** rewrite RI04, RI04-D01, or RI04-D02.

---

## Provenance (preserved, not rewritten)

Required RI04-D02 evidence commit: `211cc10aa7125fcc2dc2c681c683811e14aadf87`.  
Discovered RI04-D02 report commit: `40c6661025bbb42bf065d4f910ed56c55a93aca8`.  
Required RI04-D01 evidence commit: `2ca1532635dbdf6ec2cc688b808e3b0802817561`.  
Required RI04 evidence commit: `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c`.

Historical class `E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE` is preserved and is **not** rewritten.

| Package | Classification | Evidence | Report |
|---------|----------------|----------|--------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | preserved | preserved |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | preserved | preserved |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` | preserved | preserved |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` | preserved | preserved |
| RI03-D02-R02 | `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET` | preserved | preserved |
| RI04 | `E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE` | `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c` | preserved |
| RI04-D01 | `ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE` | `2ca1532635dbdf6ec2cc688b808e3b0802817561` | `6cd5c6fec3b3c9fcd6f8d16746f749a78893769e` |
| **RI04-D02** | **`E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE`** | **`211cc10aa7125fcc2dc2c681c683811e14aadf87`** | **`40c6661025bbb42bf065d4f910ed56c55a93aca8`** |

---

## Decision record

Inspected occupied IDs through DR-019. Allocated **DR-2026-09-03-RESA-FULL-020**. DR-019 was not free.

Prospective corrections recorded before scientific outputs:

1. Compact `E.value` answer information is **HELD_OUT_DECODABLE**.
2. RI04-D02 did **not** successfully test the registered 512/2048/8192 compiler scales.
3. RI04-D02 V accuracy 47/64 is descriptive only because the complete causal qualification battery failed.

Winner rule frozen before qualification: V only initially; KV opened only if V shows a clear positive scale trend and then fails FINAL; one matched KV arm at the frozen scale; no architecture search; no checkpoint selection after qualification.

---

## TASK 1 — Token-ID answer universe

Printable single-token surface forms are **not** required. Exclusion rule V1 was frozen before outputs:

exclude tokenizer special ids, pad/bos/eos/unk/mask ids, added special tokens, Qwen `<|...|>` reserved content, empty decode, unicode-control-only decode, and unembedding rows with non-finite or non-positive L2.

Do not require printable surfaces. Do not require decode/re-encode round-trip. Do not use token text as the answer identity.

| Quantity | Value |
|----------|-------|
| Vocabulary size | 151 643 |
| Eligible V1 token IDs | **151 511** (target ≥ 16 384) |
| Excluded control/empty/bad-unembed | 132 / 0 / 0 |
| Requires printable / round-trip | False / False |
| V2 subset applied | No |

Random partition, zero overlap, hashes:

| Partition | n | SHA-256 |
|-----------|---|---------|
| train answers | 16 384 | `7be51c91d27fbe7023fc383446014dead0d3477c727b676628b7ca9d9f8ad53c` |
| decode-eval answers (TASK 2) | 2 048 | `2e8c7768337ea9f73dcf7452fdf8c249d7ba5c7153fafa36edab811bf8fb38ee` |
| development-scale-eval answers | 64 | `142232bf7cb38a0ff7771a8c1ca9207eb7a5eedc5302eb2921f25deebf7dc786` |
| FINAL qualification answers | 128 | `c029bdead7d0b8031308266d99c2168bce6d25cf7812c399834c89eaa0bf7644` |
| development cues | 64 | `53f75fb6aa0e18f570805af80c4cd7424c9d1bd74ed0d6cecdb1f3931ead67f1` |
| FINAL cues | 128 | `79c93988b750a2a2fbb36226cfc13caf955282a4b44da32eb782114266a1290d` |
| cue pool | 132 503 | `8b954adc5b910ea29f18cb372c34f64cb6d3bbe2511a28081d11efc4ef5eb69b` |

`zero_overlap_answers`: true.

---

## TASK 2 — Canonical E.value construction

Exact sealed E value-construction procedure. ALT-B / PCA / scale unchanged. Diagnostic only: `E.value` → ALT-B reconstruction → frozen `lm_head`. Identities not used for compiler training.

| Probe | n | top-1 | top-8 | Threshold | Passed |
|-------|---|-------|-------|-----------|--------|
| A (ALT-B + frozen `lm_head`) | 2 048 | **0.9751** (1997/2048) | **0.9780** | ≥ 0.95 | **True** |

Class D (`BROAD_TOKEN_E_VALUE_INFORMATION_FAILURE`) is **not** recorded. Exclusion V2 was not applied. Compact-E answer information on the broad token-ID universe remains **HELD_OUT_DECODABLE**.

---

## TASK 3 / 4 — Compiler architecture and causal objective

Not enlarged. Exact RI04-D01/D02 family. M = 1. No bias. Qwen fully frozen. No oracle-vector regression. No FINAL identities in training.

```
Linear(input_dim -> 4096) -> SiLU -> Linear(4096 -> 4096) -> RMSNorm -> bound_row_l2
```

| Arm | Input | Parameters |
|-----|-------|------------|
| V (primary) | E.value [1024] | 20 975 616 |
| KV (fallback only) | concat(E.key, E.value) [2048] | 25 169 920 |

KV input adds **zero** inherited canonical bytes (`E.key` is already state).

Every training unit is a paired counterfactual A/B sharing cue, query wording, candidate set, selected slot, and the other seven distractor bindings. The only trajectory-state difference is the selected `E.value`. Auxiliary causal losses, registered before outputs: correct-vs-wrong candidate margin (τ = 1.0 nats, weight 0.5); donor/value swap (weight 0.5); null/random preservation (weight 0.5).

---

## TASK 5 / 6 — Scale ladder and development scaling curve

Registered scales 128 / 512 / 2048 / 8192. Optimizer steps = `n_answers * 4`. At least 4 cues per answer and 3 query paraphrases. Occupancy randomized over {1, 2, 4, 8}. One fixed disjoint development evaluation set (8 banks × 8 = 64) is never FINAL qualification.

Optional 16384: V accuracy at 8192 (1.000) exceeded 2048 (0.969), so the scale was prospectively improvable, but wall time at the decision was 18 834 s > 10 800 s. **Not opened.** `optional_16384_registration.json`: `improving=true`, `open=false`.

### Training-data census

| Arm | n | steps | distinct answers | distinct cues | distinct pairings | paired A/B examples | exposures/answer |
|-----|---|-------|------------------|---------------|-------------------|---------------------|------------------|
| V | 128 | 512 | 128 | 321 | 831 | 512 | 4.0 |
| V | 512 | 2 048 | 512 | 1 299 | 3 346 | 2 048 | 4.0 |
| V | 2 048 | 8 192 | 2 048 | 5 158 | 13 346 | 8 192 | 4.0 |
| V | 8 192 | 32 768 | 8 191 | 20 715 | 53 480 | 32 768 | 4.0 |
| KV | 2 048 | 8 192 | 2 047 | 5 148 | 13 337 | 8 192 | 4.0 |

V n=2048 train loss 41.88 → 2.06 (step 8100). V n=8192 train loss 34.17 → 0.56 (step 32700). KV n=2048 train loss 41.01 → 0.18 (step 8100).

### Development scaling curve (64 evaluations; scientific output)

| n | steps | acc | paraphrase | donor | swap | erase | fnm | random | unrelated | gate |
|---|-------|-----|------------|-------|------|-------|-----|--------|-----------|------|
| 128 | 512 | 0.266 (17/64) | 0.305 | 0.281 | 0.281 | 0.859 | 0.906 | 0.875 | 0.781 | False |
| 512 | 2 048 | 0.594 (38/64) | 0.586 | 0.609 | 0.609 | 0.906 | 0.953 | 0.891 | 0.469 | False |
| **2 048** | **8 192** | **0.969 (62/64)** | **0.984** | **0.953** | **0.953** | **1.000** | **0.984** | **0.891** | **0.078** | **True** |
| 8 192 | 32 768 | 1.000 (64/64) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.891 | 0.000 | True |

Association, paraphrase, donor, and swap scale cleanly. Unrelated-query stability **collapses** as scale increases (0.781 → 0.469 → 0.078 → 0.000). The registered development freeze does **not** include unrelated stability.

Frozen scale: **n=2048** (smallest meeting the registered development gate). No post-hoc checkpoint selection. 8192 was trained before freeze because the ladder is sequential; FINAL used the n=2048 V compiler.

---

## TASK 7 — FINAL frozen qualification

Opened exactly once after freeze. 16 banks × 8 = **128** evaluations. Answer token IDs and cue identities completely disjoint from compiler training, development scaling, and TASK 2 decode-eval.

| Gate | V n=2048 | KV n=2048 | Threshold |
|------|----------|-----------|-----------|
| Intended slot selection | **1.000** (128/128) | **1.000** (128/128) | ≥ 0.875 |
| Candidate answer accuracy | **0.961** (123/128) | **0.859** (110/128) | ≥ 0.875 |
| Mean association margin | **+9.984** | **+7.069** | ≥ +1.0 |
| Held-out paraphrase acc | **0.977** (125/128) | **0.867** (111/128) | ≥ 0.875 |
| Same-answer/different-cue transfer | **0.961** (123/128) | **0.844** (108/128) | ≥ 0.875 |
| Paired E.value swap follows changed value | **0.969** (124/128) | **0.852** (109/128) | ≥ 0.875 |
| Wrong-valid donor follows donor | **0.969** (124/128) | **0.867** (111/128) | ≥ 0.875 |
| Erase removes memory advantage | **0.992** (127/128) | **0.969** (124/128) | ≥ 0.875 |
| `force_no_memory` removes | **0.992** (127/128) | **0.953** (122/128) | ≥ 0.875 |
| Random E does not reproduce | **0.898** (115/128) | **0.914** (117/128) | ≥ 0.875 |
| Sham stable | **0.992** (127/128) | **0.992** (127/128) | ≥ 0.875 |
| Physical slot permutation invariant | **1.000** (128/128) | **1.000** (128/128) | ≥ 0.875 |
| Unrelated prompts stable | **0.055** (7/128) | **0.172** (22/128) | ≥ 0.875 |
| **Passed** | **False** | **False** | all required |

V meets every FINAL gate except unrelated-prompt stability. Raw candidate accuracy is not a pass. Addressing is not the failure (slot selection 128/128 on both arms). Winner rule selected **none**.

The unrelated control queries a different cue from the same eight-binding bank against the same candidate set and the same compiled memory token. Stability requires that the selected-slot answer is not the unrelated-query winner, or that any such margin is < 1.0 nat. At the frozen scale the compiled token dumps the stored answer independently of the query cue.

---

## TASK 8 — KV fallback

Authorized: V showed a clear positive scale trend (largest−smallest candidate accuracy = 0.734 ≥ 0.05; largest 1.000 ≥ second-largest 0.969) and then failed FINAL.

One prospectively matched KV arm at frozen n=2048, same partitions, same 8 192 steps, same objective, same qualification gate. No architecture search.

KV failed FINAL on accuracy, paraphrase, transfer, swap, donor, and unrelated stability. V retains failure localization.

---

## TASK 9 / 10 — Not reached

No compiler arm passed complete fresh-nonce qualification. Compact semantic DirectEOpt, multi-slot semantic E, and hard `{E,S}` restore were not run (`compact_semantic_single_slot.csv`, `compact_semantic_multi_slot.csv`, `restore_replay.json`: `ran=false`, `reason=not_reached`).

---

## State accounting

Canonical `{E,S}` recomputed:

| Field | Bytes |
|-------|-------|
| E | 131 456 |
| S | 128 |
| **Total** | **131 584** |

≤ 262 144. Hidden-carrier audit PASS (undeclared empty). Compiler weights: static shared parameters. Generated 4096-d tokens and Qwen K/V: ephemeral current-call tensors. KV compiler **input** adds zero inherited bytes. No additional persistent state.

---

## Scientific distinction

| Question | Verdict |
|----------|---------|
| Does canonical `E.value` retain answer identity on the broad token-ID universe? | **Yes.** ALT-B + frozen `lm_head` held-out top-1 **0.975** (≥ 0.95). |
| Did removing the printable-surface firewall permit the registered 512/2048/8192 scales? | **Yes.** Eligible IDs = 151 511. All four registered scales ran. |
| Does V candidate accuracy scale? | **Yes.** Development 0.266 → 0.594 → 0.969 → 1.000. FINAL V accuracy **0.961**. |
| Does the complete causal battery pass at the frozen scale? | **No.** V FINAL fails unrelated-prompt stability (**0.055**). KV FINAL fails accuracy (**0.859**) and the same unrelated control (**0.172**). |
| Does KV rescue V? | **No.** One matched fallback; both arms fail. |

RI04-D02 class `E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE` remains the account of the printable-surface-capped n=128 attempt. It is **not** rewritten. The remaining gap, now measured on the registered scale ladder, is shared compilation from a held-out-decodable `E.value` to an M=1 token that is both associative **and** query-conditional.

Do **not** immediately enlarge the reader. Do **not** train the amortized history → E writer. Do **not** train governance.

---

## Primary Classification

```
LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE
```

Exactly class C of the registered set.

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** adopted. Compact-E information sufficiency remains `HELD_OUT_DECODABLE`.

---

## Preserved Prior Classifications

| Package | Classification |
|---------|----------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` |
| RI03-D02-R02 | `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET` |
| RI04 | `E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE` |
| RI04-D01 | `ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE` |
| **RI04-D02** | **`E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE`** |

---

## Accounting

No GPT judge. No governance training. No MemoryTrap scoring. 61000 not opened. F12 not implemented.

Qualifying process (`resource_snapshot.json`):

| Quantity | Value |
|----------|-------|
| Accelerator hours | 7.389140 |
| Failed-run hours (this process) | 0.0 |
| Runner wall time | 26 600.902 s |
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
artifacts/resa_full/G01_D01F4_RI04_D03_Large_Universe_Continuous_Memory_Compiler/
  registration.json
  decision_record_pin.json
  architecture_manifest.json
  interpretation_corrections.json
  token_exclusion_rule.json
  token_universe.json
  partition_hashes.json
  e_value_information.json
  training_scale_registration.json
  compiler_manifest.json
  compiler_training_census.json
  compiler_training.csv
  compiler_development_scaling.csv
  compiler_development_gates.json
  frozen_scale_objective.json
  optional_16384_registration.json
  compiler_qualification.csv
  compiler_arm_gates.json
  winner_rule.json
  kv_fallback.json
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
- RI04-D02 was not rewritten.
- `E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE` is preserved.
- The reader was not redesigned.
- M was not increased beyond 1.
- Direct continuous tokens are not canonical state.
- `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **NOT_ADOPTED**.
