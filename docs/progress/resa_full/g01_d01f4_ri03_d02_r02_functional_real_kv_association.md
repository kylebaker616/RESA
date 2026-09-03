# G01-D01F4-RI03-D02-R02 — Functional Real-Prefill K/V Association Qualification (Context-Stable Candidate Scoring)

**Work package:** G01-D01F4-RI03-D02-R02  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** `a4ed5a0cc53afc1dcc6740753e8625bdb7223065`  
**Date:** 2026-09-03

---

## Purpose

Replace the brittle global-next-token nonce gate from RI03-D02-R01 with a functional associative-memory probe that asks:

> Given several arbitrary possible answers, does the remembered cue make Qwen prefer its correctly bound answer?

Then determine whether REAL transplanted prefill K/V preserves that association and how much of the genuine native cache can be removed while retaining it.

This package does **not** use compact E, train a reader, train a semantic writer, train governance, score MemoryTrap, open 61000, or implement F12. Early continuous memory tokens were **not** implemented.

---

## Sealed Prior Evidence (preserved, not rewritten)

| Package | Classification | Evidence commit | Report commit |
|---------|----------------|-----------------|---------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | `39385346431741963361b508fec2b4fcbf35a1a3` | `c3dc8c719156c43ada366d1e61184766a8933dd6` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | `6c9fb362a33fb2a8d485efe1525808c76bb53591` | `4ff5a024884b455496c75f3b80f56b12763f1134` |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` | `fd424e67f5c0e1ecf72a67521b1564ed68834632` | `9d8b434a65f59f9bd7f1cb0d8661f467acc6191c` |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` | `72289570b782235ffcedc3e8ffa953e3ca29adee` | `3ec4500957bcdac87e79c6e2ba13e6f958f25c76` |

R01 is preserved **exactly**. Sealed R01 and D02 artifacts were snapshotted and verified unchanged. R01's frozen global-vocabulary argmax gate was **not** rewritten.

---

## Prospective Interpretation Corrections

Recorded in `interpretation_corrections.json` before qualification outputs were used for classification:

1. R01 failed because the registered FULL-CONTEXT global-vocabulary argmax gate did not qualify. **Do not reinterpret that as a cache failure.**

2. R01 simultaneously showed full-context argmax = 4/8 and mean full-context A−B target lift = +24.025 nats. That mix of associative memory with completion-format / tokenization / discourse preference is why this package registers a **new** candidate-ranking assay.

3. RI03-D02 remains a cache-computation-equivalence result under prefix-stable token-by-token continuation.

4. RI03-D01 remains `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED`, including the already-recorded effective-V norm nonconformance on 16/16 optimized rows. Do **not** use a norm-bounded impossibility interpretation.

---

## Model and Registered Protocol

- **Backbone:** Qwen/Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`, fully frozen
- **Tokenization:** plain text, `add_special_tokens=False` (compatible with the sealed `prefix_append_token_by_token` transplant)
- **Format (frozen before qualification banks were opened):** eight-binding lookup table + query arrow
- **Scoring:** candidate-set logprob among the eight registered answers only; `association_margin = logP(correct) − max_{j≠correct} logP(j)`
- **No training.** No GPT judge. Open-ended generation is descriptive only.

Frozen format:

```
Lookup table:
<cue1> -> <answer1>
...
<cue8> -> <answer8>

Query:
<target_cue> ->
```

Eight simultaneous arbitrary cue–answer bindings; pairings randomly permuted per bank; answer identities carry no semantic relationship to cues; no marker identifies the correct candidate.

---

## TASK 1 — Contextual Tokenization Firewall

Ordinary alphanumeric surfaces were filtered by prefix-stability against frozen probe prefixes, **not** by model probability or task outcomes.

| Pool | Size | Token length |
|------|------|----------------|
| Cue (line-start probes) | 23 688 | 1 |
| Answer (after ` -> ` probes) | 592 | 1 |

One-token completions were sufficient. Calibration bank `cal-0` (n=8 evaluations): **64/64** candidate prefix-stability checks passed. Format frozen in `selected_format.json` before qualification banks were opened. No outcome-based template selection.

Qualification firewall: **256/256** candidate rows prefix-stable on the actual query prefix.

---

## TASK 4 — Full-Context Associative Probe Qualification

Fresh disjoint qualification: 4 banks × 8 target cues = **32** evaluations (`t4q-0`…`t4q-3`).

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| A candidate-set accuracy | **1.000** (32/32) | ≥ 0.875 | PASS |
| Mean association_margin A | **+7.945** nats | ≥ +1.0 | PASS |
| Median association_margin A | **+7.500** nats | > 0 | PASS |
| B candidate-set accuracy | **0.094** (3/32) | ≤ 0.25 | PASS |
| Mean correct-answer logprob (A−B) | **+14.390** nats | > +1.0 | PASS |

B hits (descriptive): `t4q-1-t0`, `t4q-2-t7`, `t4q-3-t3`. Chance among eight candidates is 0.125; observed 0.094.

Descriptive global-vocabulary target rank (not a gate): mean rank A = 0.22 (median 0); mean rank B = 24 294.

**TASK 4 gate passed.** The candidate-set probe is a competent full-context associative-memory assay.

---

## TASK 5 — Functional Real-KV Transplant

Same 32 qualification evaluations. Condition C: REAL Qwen-generated prefill K/V under sealed `prefix_append_token_by_token`.

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| C candidate-set accuracy | **1.000** (32/32) | ≥ 0.875 | PASS |
| Mean A−B association-margin recovery | **1.002** | ≥ 0.90 | PASS |
| Mean A−B correct-logprob recovery | **1.001** | ≥ 0.90 | PASS |
| Agree with A's correct candidate | **1.000** (32/32) | ≥ 0.90 | PASS |
| Donor-specificity pass rate | **1.000** (32/32) | ≥ 0.75 | PASS |

Wrong-valid donor (same cues, deranged answers): original-correct accuracy 0/32; donor-bound answer was the candidate-set winner on **31/32** rows. Erase, sham, and unrelated-donor controls passed on every row.

**TASK 5 passed.** Transplanted real prefill K/V preserves the binding function of full-context memory.

---

## TASK 6 — Position Localization

Development bank `loc-0` only. Frozen algorithm (before reduction qualification): mean single-position restoration of correct-answer logprob across the bank's eight target cues; descending rank; ties by lower index; one ranking per bank.

Top restored positions on `loc-0`: `[5, 11, 0, 23, 26, 6, 29, 35]` — mixed cue, answer, delimiter, and other table tokens, not a single note slot.

Frozen development causal layers (top-12 single-layer restoration on top-8 positions): `[34, 22, 27, 29, 20, 11, 9, 23, 32, 26, 6, 14]`.

---

## TASK 7 — Position Reduction

Fresh disjoint reduction qualification: 4 banks × 8 = 32 evaluations (`red-0`…`red-3`). Source prefill length = **43** positions on every row. Frozen algorithm applied per bank; k taken from the ladder, not from that item's accuracy.

| Rung | Positions | Acc C | Mean margin retained | Mean logprob retained | Total bytes | Qualified |
|------|-----------|-------|----------------------|-----------------------|-------------|-----------|
| full | 43 | **1.000** | 1.014 | 1.000 | 6 340 608 | **yes** |
| 16 | 16 | 0.406 | −0.001 | 0.495 | 2 359 296 | no |
| 8 | 8 | 0.219 | −0.199 | 0.426 | 1 179 648 | no |
| 4 | 4 | 0.156 | −0.180 | 0.158 | 589 824 | no |
| 2 | 2 | 0.125 | −0.351 | 0.005 | 294 912 | no |
| 1 | 1 | 0.125 | −0.339 | 0.026 | 147 456 | no |

Donor pass rate on the full rung: 0.969 (31/32). Reduced rungs fail accuracy, retained-lift, and donor gates. One example reaching global argmax is not claimed; none of the reduced rungs reached 0.875 candidate accuracy.

Smallest (only) qualifying position rung: **full**.

---

## TASK 8 — Layer Reduction

Executed on the full-position state (the only qualifying rung).

| Layer group | Layers | Acc C | Mean margin retained | Mean logprob retained | Total bytes | Qualified |
|-------------|--------|-------|----------------------|-----------------------|-------------|-----------|
| all_layers | 36 | **1.000** | 1.014 | 1.000 | 6 340 608 | **yes** |
| early_middle | 24 | 0.156 | −0.214 | −0.510 | 4 227 072 | no |
| middle_late | 24 | 0.781 | 0.582 | 0.816 | 4 227 072 | no |
| late_half | 18 | 0.344 | 0.048 | 0.513 | 3 170 304 | no |
| dev_causal_layers | 12 | 0.219 | −0.069 | 0.318 | 2 113 536 | no |

Memory is **all-layer distributed**. Middle+late (24 layers) is the strongest subset but misses the 0.875 accuracy gate. Late-only and the 12-layer development causal subset collapse.

---

## TASK 9 — Byte Accounting

Functionally qualified genuine Qwen K/V (experimenter-only oracle state, not canonical RESA):

| State | Positions | Layers | K bytes | V bytes | Total bytes | vs 262 144 |
|-------|-----------|--------|---------|---------|-------------|------------|
| full, all layers | 43 | 36 | 3 170 304 | 3 170 304 | **6 340 608** | **24.2× over** |

The 1-position all-layer state (147 456 bytes) is under the ceiling and is **not** functionally qualified. Do not treat it as in-budget evidence.

These caches remain experimenter-only oracle states. **No POM persistence is claimed** because a representation fits or fails to fit.

---

## TASK 10 — Architecture Decision

Genuine functional real K/V transplant works. The smallest qualifying state remains the **full 43-position × 36-layer** cache at 6 340 608 bytes, distributed across positions and layers, and over the 262 144-byte POM ceiling.

Authorize:

```
EARLY_CONTINUOUS_MEMORY_TOKENS_V1
```

Conceptual architecture:

```
persistent bounded E
    ->
shared static decompressor
    ->
small ephemeral continuous memory token set
    ->
frozen Qwen prefill
    ->
Qwen constructs its own native multilayer K/V
    ->
current query
```

Do **not** implement that architecture in this run. Do **not** resume free one-layer K/V optimization. Compact-E → native-state compiler is **not** authorized (no in-budget qualifying native state).

---

## Primary Classification

```
FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET
```

Exactly class C of the registered set.

---

## Interpretation

Frozen Qwen3-8B **does** bind eight simultaneous arbitrary cue–answer pairs in a plain-text lookup table: full-context candidate-set accuracy was 32/32 with mean association margin +7.95 nats, while no-memory accuracy was 3/32. That is the scientifically relevant association question that R01's global-vocabulary argmax gate did not isolate.

Externally transplanted **real** Qwen-generated prefill K/V preserves that function (32/32 accuracy, ~100% recovery of A−B margin and logprob lift, 32/32 agreement with A, 32/32 donor-specificity, and wrong-valid donors move probability to the donor's bound answer on 31/32 rows). RI03-D02's cache-consumer positive control therefore extends from logit equivalence to **functional associative memory**.

The useful native representation is nevertheless **distributed**:

- Cutting to 16 of 43 positions drops candidate accuracy from 1.00 to 0.41.
- No reduced position rung retains 75% of full-cache association-margin improvement.
- No layer subset of the full-position cache qualifies.

R01 remains `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` and is not a cache failure. RI03-D01 remains `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED`. Compact E was not used.

---

## Preserved Prior Classifications

| Package | Classification |
|---------|----------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` |
| **RI03-D02-R02** | **`FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET`** |

---

## Accounting

No training. No GPT judge.

| Quantity | Value |
|----------|-------|
| Accelerator hours | 0.191050 |
| Runner wall time | 771.526 s |
| Peak VRAM | 16 475 880 960 bytes (~15.35 GiB) |
| GPU | NVIDIA GeForce RTX 4090 |
| Last user-observed cumulative rental | **$42.34** (stale anchor; not updated) |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| Remaining to $200 hard stop (anchor arithmetic) | $157.66 |

USD was not estimated from this run.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI03_D02_R02_Functional_Real_KV_Association/
  manifest.json
  registration.json
  interpretation_corrections.json
  selected_format.json
  task1_tokenization_firewall.csv
  task4_tokenization_firewall.csv
  task4_qualification.csv
  task4_free_generation.csv
  task4_gate.json
  task5_transplant.csv
  task5_donor_controls.csv
  task5_gate.json
  task6_localization.csv
  position_selection_algorithm.json
  task7_reduction_rungs.csv
  task7_donor_controls.csv
  task8_layer_reduction.csv
  task9_byte_accounting.csv
  scientific_classification.json
  next_stage_readiness.json
  summary.json
  resource_snapshot.json

data/resa_full/dev/
  g01_d01f4_ri03_d02_r02_calibration_association_banks.json
  g01_d01f4_ri03_d02_r02_task4_qualification_association_banks.json
  g01_d01f4_ri03_d02_r02_localization_dev_association_banks.json
  g01_d01f4_ri03_d02_r02_reduction_qualification_association_banks.json
```

---

## POM State

No transplanted or reduced K/V tensors were retained as canonical RESA state. Canonical `{E, S}` is unchanged. Qualified oracle K/V is 6 340 608 bytes and is not claimed as POM persistence.
