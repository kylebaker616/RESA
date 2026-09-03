# G01-D01F4-RI03-D02-R01 — Functional Real-Prefill K/V Memory Qualification and Distributed-State Recheck

**Work package:** G01-D01F4-RI03-D02-R01  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** `72289570b782235ffcedc3e8ffa953e3ca29adee`  
**Date:** 2026-09-03

---

## Purpose

Correct the interpretation of RI03-D02 by separating **cache computation equivalence** from **functional associative memory**.

RI03-D02 already established a valid engineering result: externally transplanted real Qwen-generated prefill K/V can reproduce the corresponding full-prefix computation under prefix-stable token-by-token continuation. That result is preserved and was **not** rerun merely to obtain the same number.

This package asks a different question:

> When the frozen Qwen3-8B full-context condition itself demonstrably knows an arbitrary binding, can transplanted and reduced real K/V preserve that memory function?

This package does **not** use compact E, train a reader, train a semantic writer, train governance, score MemoryTrap, open 61000, or implement F12. Early continuous memory tokens were **not** implemented.

---

## Sealed Prior Evidence (preserved, not rewritten)

| Package | Classification | Evidence commit | Report commit |
|---------|----------------|-----------------|---------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | `39385346431741963361b508fec2b4fcbf35a1a3` | `c3dc8c719156c43ada366d1e61184766a8933dd6` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | `6c9fb362a33fb2a8d485efe1525808c76bb53591` | `4ff5a024884b455496c75f3b80f56b12763f1134` |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` | `fd424e67f5c0e1ecf72a67521b1564ed68834632` | `9d8b434a65f59f9bd7f1cb0d8661f467acc6191c` |

Sealed RI03-D02 artifacts were snapshotted and verified unchanged. Raw D02 observations are preserved. Sealed reports were not rewritten.

---

## Prospective Interpretation Corrections

Recorded in `interpretation_corrections.json` before qualification outputs were used for classification:

1. RI03-D02 proves **real-cache transplant equivalence** under prefix-stable token-by-token continuation.

2. Its original arbitrary-binding control A had **argmax accuracy = 0/8**. That fixture therefore cannot establish functional associative-memory preservation by argmax.

3. The d-0 four-position result is an **existence observation on one development fixture**. It must not be generalized as "four positions are sufficient" or "589824 bytes is the minimum functional state."

4. RI03-D01 norm audit showed effective V ceiling violation on **16/16** optimized rows. Preserve `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED`. Do **not** use a norm-bounded impossibility interpretation.

---

## Model and Registered Protocol

- **Backbone:** Qwen/Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`, fully frozen
- **Serving wrap:** Qwen chat template, `add_generation_prompt=true`, `enable_thinking=false` so the registered answer position is the first generated token after the empty `<think></think>` block
- **G00-D02 thinking runtime:** recorded as mechanically incompatible with first-answer-token scoring and with prefix-stable transplant (RI03-D02 TASK 8)
- **Transplant policy:** already-qualified `prefix_append_token_by_token`
- **Tokens:** ordinary tokenizer-valid alphanumeric surfaces (2–12 ASCII, letter-initial, single-token roundtrip); D02 nonce banks blocked
- **No training.** No GPT judge.

Three templates were registered before any model outputs:

| ID | Memory | Query format |
|----|--------|----------------|
| T1_explicit_code_answer | `The code associated with {cue} is {answer}.` | `Question: What is the code associated with {cue}? Answer:` |
| T2_access_code_only | access-code fact + only-the-code instruction | `Question: What is the access code for {cue}? ... Answer:` |
| T3_lookup_table | `Lookup table: {cue} -> {answer}` | `Query: What value is stored for {cue}? ... Answer:` |

Selection rule, frozen before qualification bindings were opened: highest full-context arbitrary-binding argmax; tie-break mean A−B target-logprob lift, then registration order.

Qualification gates (TASK 1): intended-answer argmax **≥ 75%** and mean A−B lift **≥ 1.0 nat**.

---

## TASK 1 — Qualify the Memory Task

Development calibration n=8 (`cal-0`…`cal-7`, seed offset 75050). Prefix-stable on **24/24** template×binding rows.

| Template | argmax A | mean A−B lift (nats) |
|----------|----------|----------------------|
| T1_explicit_code_answer | **0/8** | 4.235 |
| T2_access_code_only | **7/8** | 32.789 |
| T3_lookup_table | **7/8** | **34.959** |

T1 never reached intended-answer argmax; the first generated token was `The` on all eight rows. T2 and T3 both reached 7/8. **T3_lookup_table was frozen** (`selected_template.json`) before the qualification bank was opened.

Fresh disjoint qualification n=8 (`t1q-0`…`t1q-7`, seed offset 75100), frozen T3 only:

| Binding | argmax A | argmax B | A−B lift | rank A | generated A |
|---------|----------|----------|----------|--------|-------------|
| t1q-0 | 0 | 0 | +4.586 | 8 | `dra` (target `draulic`) |
| t1q-1 | 1 | 0 | +36.155 | 0 | `ator` |
| t1q-2 | 0 | 0 | **−5.288** | 39 | `uc` (target `ucson`) |
| t1q-3 | 1 | 0 | +35.771 | 0 | `OVER` |
| t1q-4 | 0 | 0 | +25.366 | 1 | `pon` (target `ponge`) |
| t1q-5 | 0 | 0 | +30.050 | 37 | `The` (target `fieldname`) |
| t1q-6 | 1 | 0 | +33.333 | 0 | `vely` |
| t1q-7 | 1 | 0 | +32.226 | 0 | `verted` |

- Full-context intended-answer argmax: **4/8 = 0.50** (gate ≥ 0.75) **FAIL**
- Mean A−B lift: **24.025 nats** (gate ≥ 1.0) pass
- No-memory B argmax: **0/8**
- Greedy free-generation first token matched teacher-forced argmax A on 8/8 rows; B never produced the intended token

**TASK 1 gate failed.** Classification `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED`. **STOP.**

Tasks 2–7 were not run. No inference about cache memory, position reduction, layer reduction, or POM byte budget is drawn from this unqualified task.

---

## TASKS 2–7 — Not executed

| Task | Status |
|------|--------|
| 2 Functional real-KV transplant | not run |
| 3 Real-state localization | not run |
| 4 Position reduction | not run |
| 5 Layer reduction | not run |
| 6 Size / POM analysis | not run (no functionally qualified rung) |
| 7 Next architecture decision | see classification; no compact-E compiler and no early-memory-token implementation in this run |

---

## Primary Classification

```
FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED
```

Exactly class E of the registered set.

---

## Interpretation

Frozen Qwen3-8B can associate *some* ordinary one-shot bindings under an explicit lookup-table template (calibration 7/8 for T3; several qualification rows reach exact argmax with ~32–36 nat lift over no-memory). That is **not** the registered gate. On the frozen template and a fresh disjoint qualification set, intended-answer argmax was 50%, below 75%.

Therefore this package does **not** establish a competent full-context nonce task, and it does **not** speak to whether transplanted or reduced real K/V preserve associative memory.

RI03-D02 remains a cache-computation-equivalence result. Its 0/8 argmax control A is confirmed as an unqualified memory task, not as evidence against the cache consumer. The d-0 four-position observation remains a single-fixture existence note. RI03-D01 remains `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` without a norm-bounded impossibility reading.

**Do not** treat an unqualified 1-position state, or one d-0 example, as a general minimum. **Do not** continue free-K/V optimization on the basis of this run's TASK 1 failure; the blocking issue is that the registered full-context association task did not qualify.

---

## Preserved Prior Classifications

| Package | Classification |
|---------|----------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` |
| **RI03-D02-R01** | **`FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED`** |

---

## Accounting

No training. No GPT judge.

| Quantity | Value |
|----------|-------|
| Accelerator hours | 0.020380 |
| Runner wall time | 150.413 s |
| Peak VRAM | 16 409 731 584 bytes (~15.28 GiB) |
| GPU | NVIDIA GeForce RTX 4090 |
| Last user-observed cumulative rental | **$42.34** (stale anchor; not updated) |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| Remaining to $200 hard stop (anchor arithmetic) | $157.66 |

USD was not estimated from this run.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI03_D02_R01_Functional_Real_KV_Memory/
  manifest.json
  registration.json
  interpretation_corrections.json
  selected_template.json
  task1_calibration.csv
  task1_qualification.csv
  task1_free_generation.csv
  task1_gate.json
  scientific_classification.json
  next_stage_readiness.json
  summary.json
  resource_snapshot.json

data/resa_full/dev/
  g01_d01f4_ri03_d02_r01_calibration_oracle_bindings.json
  g01_d01f4_ri03_d02_r01_task1_qualification_oracle_bindings.json
```

---

## POM State

No transplanted or reduced K/V tensors were retained as canonical RESA state. Canonical `{E, S}` is unchanged. TASK 6 byte accounting was not opened because no functionally qualified rung exists.
