# G01-D01F4-RI04-D04 — Binding-Conditional Composed Reader Qualification
## Open-Set NULL, Key/Value Causal Decomposition, Semantic State, and Hard-Reset Restore

**Work package:** G01-D01F4-RI04-D04  
**Branch:** `resa-full/g01-qwen3-8b-v1`  
**Evidence commit:** `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb`  
**Report commit parent:** `147837a2185e6e26f8a2cd08960a4a78dbf4ccbb`  
**Date:** 2026-09-04  
**Decision record:** DR-2026-09-04-RESA-FULL-021

---

## Purpose

RI04-D03 produced a valid preregistered FAIL under its registered complete battery. That historical result is **not** rewritten and is **not** retrospectively declared a PASS.

D03 established broad held-out `E.value` decodability and a frozen V n=2048 compiler that passed every FINAL causal/associative gate except unrelated-prompt stability (0.055). The D03 report states that the unrelated condition changes the query cue while retaining the **same** selected-slot compiled memory token. The V compiler receives `E.value` only.

This package asks whether that sole D03 failure is a failure of the **deployed composed reader**, or whether D03 asked the payload channel to perform query/binding rejection that belongs upstream to key routing.

RESA's intended factorization:

```
query -> E.key routing -> selected slot or NULL
      -> E.value payload -> static V compiler
      -> one continuous memory token -> frozen Qwen
```

This is a **new prospective qualification**. No new compiler was trained. The D03 n=8192 development compiler was **not** used for FINAL claims. History→E writer, learned governance, MemoryTrap, admission/retention, Jeong/M.6, context distillation, M>1, 61000, and F12 were not implemented.

---

## Provenance (preserved, not rewritten)

Required RI04-D03 evidence commit: `10adcd404e026f740afafd53477dba4754a91dde`.  
Discovered RI04-D03 report commit: `f3bd7d6ccfb23ff481921394805879e6b0613c91`.

Frozen D03 V n=2048 compiler SHA-256:

```
0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac
```

n=8192 development compiler SHA-256 (recorded, **not used for FINAL**):

```
45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b
```

Weight tensors of `compiler_V_2048.pt` equal the D03 `compiler_V_frozen.pt` copy (`n2048_weights_equal_frozen_copy=true`). File hashes differ because the two `.pt` containers are distinct serializations.

Source hashes (`provenance.json`):

| Object | SHA-256 |
|--------|---------|
| E key/value construction (`projected_reader.py`) | `119461b45c71100ff7638d5984216e1f49abf957c9b1238af540999092855b49` |
| Deterministic key reader (`read_interfaces.py`) | `4a2ec8e7668c218de3604d911d685916030f21b6552205f2142ad70b68928534` |
| RI04 continuous-token insertion (`early_continuous_memory.py`) | `fce95d44af3a13669f435a3cbf8064623e75ba5dda561a4ea475bb4c258578ec` |

Historical class `LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE` is preserved and is **not** rewritten.

| Package | Classification | Evidence | Report |
|---------|----------------|----------|--------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | preserved | preserved |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | preserved | preserved |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` | preserved | preserved |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` | preserved | preserved |
| RI03-D02-R02 | `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET` | preserved | preserved |
| RI04 | `E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE` | `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c` | preserved |
| RI04-D01 | `ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE` | `2ca1532635dbdf6ec2cc688b808e3b0802817561` | preserved |
| RI04-D02 | `E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE` | `211cc10aa7125fcc2dc2c681c683811e14aadf87` | `40c6661025bbb42bf065d4f910ed56c55a93aca8` |
| **RI04-D03** | **`LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE`** | **`10adcd404e026f740afafd53477dba4754a91dde`** | **`f3bd7d6ccfb23ff481921394805879e6b0613c91`** |

---

## Decision record

Inspected occupied IDs through DR-020. Allocated **DR-2026-09-04-RESA-FULL-021**. DR-020 was **not** free.

Prospective statements recorded before scientific outputs (`interpretation_corrections.json`):

1. D03 historical primary remains `LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE`.
2. D03 remains a valid failure under its own registered battery.
3. D04 tests a different mechanism: the composed query-conditioned `E.key` → `E.value` reader.
4. A forced mismatched payload is an **intervention**, not the ordinary deployed path.
5. Deterministic open-set NULL in this package is a routing/eligibility mechanism only. It is **not** claimed to solve learned governance, MemoryTrap, stale memory, supersession, trust, conflict, or harmful-memory selection.

---

## TASK 0 — D03 unrelated-control audit

Verified from D03 source `src/pom_resa_full/g01_d01f4_ri04_d03_run.py:_qualify_arm` and D03 `compiler_arm_gates.json` (unrelated V = 0.0546875).

| Flag | Value |
|------|-------|
| `d03_unrelated_changed_query` | true |
| `d03_unrelated_reused_selected_slot` | true |
| `d03_unrelated_reused_e_value` | true |
| `d03_unrelated_reused_compiled_token` | true |
| `d03_unrelated_reran_key_retrieval` | **false** |
| `verified` | **true** |

Characterization: original cue A → compile `E.value_A` → `token_A`; unrelated cue B + **same** `token_A`; no ordinary `E.key` retrieval for cue B.

Class `D03_UNRELATED_CONTROL_REINTERPRETATION_INVALID` was **not** recorded. D04 proceeded.

D03 validly showed that a **forcibly retained payload dominates an unrelated query**. That test is not declared invalid.

---

## TASK 1 — Fresh D04 data firewall

Same frozen V1 token-ID eligibility as D03 (not redefined from outcomes). No D04 FINAL answer identity overlaps D03 train / decode-eval / development / FINAL answers. No D04 FINAL cue overlaps D03 training / development / FINAL cues. FINAL partitions hashed before tau freeze.

| Partition | n | SHA-256 |
|-----------|---|---------|
| routing_development_answers | 384 | `60560031f03f13d84034e5c8cbbbeeecb64b37a23014100fee9a74dbba3416ac` |
| routing_development_cues | 252 | `75aeb1eea938c88da229175362e548daa349b2e86bac45a8784df40027e67ffa` |
| routing_development_unmatched_cues | 128 | `9e740a784d95298a2011ea58814a9aa486f55754ebec2ec863aee434ecfb6121` |
| FINAL_answers | 384 | `9426eb8404c63b8e2a5c83acbf88f72b40448dd01c84aa1d7566a71763701a27` |
| FINAL_matched_cues | 252 | `4ac1c60a8c998243a9efe18d8bc78b6f9d12bdf51dc744fc6076f7c3a75a62d2` |
| FINAL_unmatched_cues | 128 | `9031f9b5ffe854c18e28640f8b7c8cf97d7988666dd37dcdaa1b3061b5b0943e` |

`zero_overlap_final_vs_d03_and_dev`: true. Eligible V1 IDs: 151 511. D03 blocked answers/cues: 18 624 / 65 920. Pool after block: 66 967.

---

## TASK 2 — Deterministic key reader (not redesigned)

Exact adopted machinery: `DualProjectedMatchedKVWriter.encode_key` on the raw cue token; `select_candidate_without_values` cosine-top1 with occupied-slot mask. No `E.value` in the match/NULL decision.

Development banks: occupancies 1/2/4/8/16/32 × 4 banks. Unmatched cues from the same cue-generating distribution.

| Score | n | min | mean | max |
|-------|---|-----|------|-----|
| Matched max occupied cosine | 252 | 0.99999827 | 0.99999875 | 0.99999928 |
| Unmatched max occupied cosine | 128 | 0.696243 | 0.897604 | 0.972724 |
| Matched top-1 recall (no tau) | 252 | — | **0.9722** | — |

---

## TASK 3 — Prospective open-set NULL rule

Exactly one deterministic eligibility decision:

```
if max_occupied_key_cosine >= tau:
    retrieve cosine-top1 slot
else:
    NULL
```

No learned gate. No `E.value`. No answer logits. No second threshold.

Tau chosen on **routing development only**: lowest qualifying tau among observed development max-cosines with unmatched rejection ≥ 0.95 and matched recall ≥ 0.95; among those, highest matched recall, then lowest tau.

| Quantity | Value |
|----------|-------|
| Frozen tau | **0.9629427194595337** |
| Development matched recall | 0.9722 |
| Development unmatched rejection | 0.953125 |
| Observed candidate scores | 146 |
| Qualifying thresholds | 8 |
| `ok` | **true** |

Tau is a static architecture constant, not trajectory state. Class `OPEN_SET_RETRIEVAL_NULL_FAILURE` was **not** recorded at TASK 3.

---

## TASK 4 — Composed reader (frozen)

```
query -> frozen key construction -> occupied E.keys
      -> max-cosine NULL
      -> if NULL: insert no memory token
      -> else: selected E.value[1024]
            -> frozen D03 V n=2048 compiler
            -> one 4096-d token
            -> bound_row_l2 (RI04 ceiling p99 = 1.787191)
            -> insert at qualified RI04 pre-layer-0 location
            -> frozen Qwen3-8B
```

No selected-slot cache across calls. Token regenerated each call from `E.value`. No Qwen K/V survives the call. n=8192 was not loaded for FINAL.

---

## TASK 5 / 6 — Development composition and causal decomposition

Development composition matrix and key/value interventions were run on the 24 development banks **after** tau freeze, without retuning tau. FINAL scoring uses the registered gates below, not development outcomes.

---

## TASK 7 — FINAL composed nonce qualification

Opened once after tau freeze. Occupancies 1/2/4/8/16/32 × 4 banks = 252 matched binding queries; 128 unmatched queries. Candidate width 8; occupancy > 8 uses true answer + seven occupied-bank distractors registered before scoring. Routing still chooses across all occupied slots.

### MATCHED ROUTING

| Gate | Value | Threshold | Passed |
|------|-------|-----------|--------|
| Correct selected slot | **1.000** (252/252) | ≥ 0.95 | **True** |

### MATCHED PAYLOAD

| Gate | Value | Threshold | Passed |
|------|-------|-----------|--------|
| Candidate answer accuracy | **0.9683** (244/252) | ≥ 0.875 | **True** |
| Mean association margin | **+10.249** nats | ≥ +1.0 | **True** |
| Held-out paraphrase accuracy | **0.9722** | ≥ 0.875 | **True** |
| Same-answer / different-cue transfer | **0.9683** | ≥ 0.875 | **True** |

### OPEN-SET NULL

| Gate | Value | Threshold | Passed |
|------|-------|-----------|--------|
| Unmatched NULL rate | **0.9766** (125/128) | ≥ 0.95 | **True** |
| False memory activation | **0.0234** (3/128) | ≤ 0.05 | **True** |

### NO-MEMORY EQUIVALENCE WHEN NULL

Evaluated on the 125 unmatched rows that returned NULL, not on the three false-activation interventions.

| Metric | Value |
|--------|-------|
| max_abs_logit_delta | **0.0** |
| mean_abs_logit_delta | **0.0** |
| argmax agreement | **1.0** |
| `no_memory_eq_ok` | **True** |

### CAUSAL ROLE TESTS

| Gate | Value | Threshold | Passed |
|------|-------|-----------|--------|
| Value-only swap follows swapped value | **1.000** | ≥ 0.875 | **True** |
| Key-only swap follows key-selected physical value | **1.000** | ≥ 0.875 | **True** |
| Forced wrong-valid memory follows donor | **1.000** | ≥ 0.875 | **True** |
| Erase removes original memory effect | **0.984** | ≥ 0.875 | **True** |
| `force_no_memory` removes memory effect | **0.980** | ≥ 0.875 | **True** |
| Random E does not reproduce target | **0.913** | ≥ 0.875 | **True** |
| Sham stable | **0.992** | ≥ 0.875 | **True** |
| Whole-slot permutation invariant | **0.968** | ≥ 0.95 | **True** |

Forced wrong-memory is **not** required to be stable. Donor-following is positive causal evidence that the payload is assertive.

Nonce composition **passed**. Class `MATCHED_BINDING_ROUTING_FAILURE`, `KEY_VALUE_CAUSAL_DECOMPOSITION_FAILURE`, and `COMPOSED_READER_NONCE_PAYLOAD_FAILURE` were **not** recorded.

---

## TASK 8 — D03 vs D04 unrelated comparison

Both results are reported. Neither hides the other. D03 is not rewritten.

| Condition | Rate | n |
|-----------|------|---|
| D03-style forced mismatch (changed query + retained wrong token) stability | **0.0484** | 248 |
| D04 deployed composition (rerun key retrieval → slot or NULL → newly compiled token if applicable) | **1.000** | 248 |

Interpretation recorded in `d03_vs_d04_unrelated_comparison.json`:

```
PAYLOAD_IS_ASSERTIVE_ROUTING_RESTORES_QUERY_CONDITIONALITY
```

D03 validly showed that a forcibly retained payload dominates an unrelated query. D04 separately shows that **ordinary query-conditioned key routing** prevents that mismatched payload from being presented in the first place. These claims are kept separate. This does **not** make D03 a PASS.

---

## TASK 9 — Semantic single-slot state

Nonce composition passed, so TASK 9 ran. Frozen: key reader, tau, V n=2048 compiler, RI04 insertion, all model parameters. No retraining.

Protocol (established RI04 DirectEOpt, not eased from outcomes):

- PAST history only
- DirectEOpt over legal canonical `E.value` coordinates only (40 Adam steps, lr 0.05, zeros init)
- Key from last user turn of past history; read query is that same turn
- No direct optimization of the 4096-d continuous token
- No model-weight or compiler optimization
- At read: semantic query → `E.key` route / NULL → selected `E.value` → frozen compiler → one continuous token → frozen Qwen

Existing RI04/RI03 semantic development fixture: 16 histories (hallucination / inertia / number_game / unclear × 0001–0004).

| Quantity | Value | Threshold |
|----------|-------|-----------|
| Semantic routing success | **16/16 = 1.00** | ≥ 0.75 |
| Mean delta_TF | **+0.1689** nats/token | ≥ +0.10 |
| Fraction positive delta_TF | **0.75** (12/16) | ≥ 0.75 |
| Mean free-generation lift | **+0.00956** | > 0 |
| Sham does not reproduce | True | — |
| Donor-specific | True | — |
| Erase removes gain (all rows) | **False** | required |

Routing succeeded. Payload failed because **erase did not remove gain on every history**. The four negative-delta_TF histories (hallucination 0001/0003, inertia 0001/0003) erase to NULL (`erase_delta_tf = 0`), which is not strictly less than a negative intact delta. The established `semantic_gate` requires erase-removes-gain on all histories, not only the positive subset.

| History | delta_TF | routing |
|---------|----------|---------|
| hallucination:0001 | −0.0406 | 1 |
| hallucination:0002 | +0.0987 | 1 |
| hallucination:0003 | −0.1418 | 1 |
| hallucination:0004 | +0.0399 | 1 |
| inertia:0001 | −0.0340 | 1 |
| inertia:0002 | +0.1454 | 1 |
| inertia:0003 | −0.0327 | 1 |
| inertia:0004 | +0.1065 | 1 |
| number_game:0001 | +0.1424 | 1 |
| number_game:0002 | +0.1861 | 1 |
| number_game:0003 | +0.9922 | 1 |
| number_game:0004 | +0.1117 | 1 |
| unclear:0001 | +0.1256 | 1 |
| unclear:0002 | +0.2191 | 1 |
| unclear:0003 | +0.4067 | 1 |
| unclear:0004 | +0.3766 | 1 |

Class recorded: **semantic payload failure** (routing succeeded). DirectEOpt steps, fixture, and compiler were **not** enlarged after this outcome.

---

## TASK 10 / 11 — Not reached

Semantic multi-slot and hard fresh-process restore were not run (`semantic_multi_slot.csv`: `reason=semantic_single_slot_failed`; `restore_replay.json`: `ran=false`, `reason=not_reached`).

---

## State accounting

Canonical `{E,S}` (empty adopted 8B census after nonce; restore snapshot not created):

| Field | Bytes |
|-------|-------|
| E | 131 456 |
| S | 128 |
| **Total** | **131 584** |

≤ 262 144. Hidden-carrier audit PASS (undeclared empty). Compiler weights: static shared parameters (not trajectory state). Frozen tau: static architecture constant (not trajectory state). Generated 4096-d tokens and Qwen K/V: ephemeral current-call tensors. No selected-slot cache across calls. No additional persistent field.

---

## Scientific distinction

Keep these claims separate:

| Question | Verdict |
|----------|---------|
| STORAGE — Does E retain information? | **Yes** (inherited D03 ALT-B + `lm_head` top-1 0.9751; not retested as a rewrite). |
| ADDRESSING — Does query select the correct `E.key`/slot? | **Yes** on FINAL nonce (252/252). Semantic routing 16/16. |
| OPEN-SET ROUTING — Does a query with no matching binding return NULL? | **Yes** on FINAL (125/128 NULL; 3/128 false activation within 0.05). |
| PAYLOAD — Does selected `E.value` communicate content through the V compiler? | **Yes** for nonce associations. **No** as a complete rich-semantic DirectEOpt payload (erase-removes-gain fails). |
| GOVERNANCE — Should a relevant memory be used given currentness/trust/staleness/conflict/harm? | **Not claimed.** Open-set NULL is eligibility only. |

D03 validly showed that a forcibly retained payload dominates an unrelated query. D04 separately shows that normal query-conditioned key routing prevents presenting that mismatched payload. D04 does **not** solve full governance.

---

## Primary Classification

```
COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE
```

Exactly class G of the registered set. Earliest dependency failure after nonce composition passed.

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** adopted.

Downstream TASK 10 / TASK 11: `NOT_REACHED`.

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
| RI04-D02 | `E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE` |
| **RI04-D03** | **`LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE`** |

---

## Accounting

No GPT judge. No governance training. No MemoryTrap scoring. 61000 not opened. F12 not implemented. No new compiler. n=8192 not used for FINAL.

Classified process (`resource_snapshot.json`):

| Quantity | Value |
|----------|-------|
| Accelerator hours | 0.537642 |
| Failed-run hours (this process) | 0.0 |
| Prior D04 ledger entry (nonce scoring-correction rerun) | 0.084217 h |
| Runner wall time | 1 935.512 s |
| Peak VRAM | 19 040 711 680 bytes (~17.73 GiB) |
| GPU | NVIDIA GeForce RTX 4090 |
| User-observed total funded | **$125.00** (screenshot) |
| User-observed balance | **$14.00** (screenshot) |
| Estimated cumulative consumed | **≈ $111.00** (funded minus balance; **not** an exact RunPod billed total) |
| Estimated remaining to $200 hard stop | **≈ $89.00** (arithmetic; **not** an exact billed remainder) |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| GPT judge calls | 0 |

USD was not invented from GPU hours. The ≈111 and ≈89 figures are arithmetic from the user-observed screenshot, not exact RunPod charges.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_D04_Binding_Conditional_Composed_Reader/
  registration.json
  decision_record_pin.json
  provenance.json
  d03_unrelated_control_audit.json
  d04_partition_hashes.json
  key_reader_manifest.json
  routing_development.csv
  routing_score_distributions.json
  null_threshold_registration.json
  composed_reader_manifest.json
  composition_development.csv
  key_value_causal_decomposition.csv
  forced_mismatch_intervention.csv
  final_composed_nonce.csv
  final_routing_gates.json
  final_payload_gates.json
  final_null_gates.json
  final_causal_gates.json
  d03_vs_d04_unrelated_comparison.json
  semantic_single_slot.csv
  semantic_multi_slot.csv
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

Every artifact contributing to a gate is listed in `manifest.json`.

---

## Firewalls

- History→E writer was not trained.
- Governance was not trained.
- MemoryTrap was not scored.
- FEVG was not trained.
- Admission/retention was not implemented.
- Jeong/M.6 was not implemented.
- Context distillation was not used.
- 61000 was not opened.
- F12 was not implemented.
- A new compiler was not trained.
- The D03 n=8192 development compiler was not used for FINAL.
- M was not increased beyond 1.
- RI04, RI04-D01, RI04-D02, and RI04-D03 were not rewritten.
- `LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE` is preserved.
- D03 was not retrospectively declared a PASS.
- Unrelated stability was not declared an invalid test.
- Direct continuous tokens are not canonical state.
- Open-set NULL is not claimed to be full governance.
- `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **NOT_ADOPTED**.
