# G01-D01F4-RI03-D02 — Real-Prefill K/V Transplant Positive Control and Native Note-State Reduction

**Work package:** G01-D01F4-RI03-D02  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** `fd424e67f5c0e1ecf72a67521b1564ed68834632`  
**Date:** 2026-09-03

---

## Purpose

Determine whether RI03 attention/cache integration can consume K/V that Qwen3-8B itself
generated during ordinary prefill — the mandatory positive-control bridge between
RI03-D01 (`DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED`) and any larger reader redesign.

This package does **not** use compact E, train an E→K/V bridge, train a semantic writer,
train governance, score MemoryTrap, open 61000, or implement F12.

---

## Sealed Prior Evidence (preserved, not rewritten)

| Package | Classification | Evidence commit | Report commit |
|---------|----------------|-----------------|---------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | `39385346431741963361b508fec2b4fcbf35a1a3` | `c3dc8c719156c43ada366d1e61184766a8933dd6` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | `6c9fb362a33fb2a8d485efe1525808c76bb53591` | `4ff5a024884b455496c75f3b80f56b12763f1134` |

Branch point for this run: `4ff5a02` (sealed RI03-D01 report on `resa-full/g01-qwen3-8b-v1`).

---

## RI03-D01 Interpretation Correction (recorded here; historical artifacts unchanged)

1. **Attention mass 0.500** with one RI03 memory slot is an **equal split** between one
   memory column and one ordinary token (50/50), **not** the maximum possible memory
   attention under richer key sets.

2. **DirectKVOpt norm audit** (`d01_norm_correction_audit.json`):
   - All 8 direct-V arms and all 8 direct-K+V arms report `effective_injected_v_norm ≈ 14.59`
     against registered ceiling **5.155**; K within ceiling.
   - **16/16 optimized rows are mechanically nonconforming** on effective injected V.
   - **Do not use norm-bounded interpretation** for RI03-D01 direct-opt arms affected by
     this envelope overrun when reasoning about magnitude-limited causal leverage.

---

## Model and Registered Protocol

- **Backbone:** Qwen/Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`, fully frozen
- **Cache format:** HuggingFace `DynamicCache` (`layers[i].keys/values`), `[batch, kv_heads, seq, head_dim]`
- **Tokenization (TASK 1):** development-only plain text, `add_special_tokens=False`
  - Memory: `Remember that nonce <CUE> corresponds to <ANSWER>.\n\n---\n\n`
  - Query (separate continuation): `What does <CUE> correspond to?`
  - Prefix-stable: `encode(memory)+encode(query) == encode(memory+query)` for all 8 dev bindings
- **Position policy (TASK 3, registered before outputs):**
  - **Primary (mechanically required):** `prefix_append_token_by_token` — prefill memory block,
    then advance query suffix **one token at a time** with `past_key_values` (multi-token suffix
    batches after cache are **not** logit-equivalent to full forward on this pin)
  - **Secondary (position-sensitive control):** `chat_cross_context_prefix` — independent chat
    renders for memory vs query (expected prefix instability)
  - **Seam repair:** none (not required once plain-text prefix stability is enforced)

---

## TASK 2 — Full Real-KV Transplant Positive Control

Per-layer K/V captured from ordinary frozen prefill of the memory text. Destination query
context tokenized separately. Transplant splices the full multilayer cache block.

| Binding | rank A | rank B | rank C | recovery (C−B)/(A−B) | argmax C | match A |
|---------|--------|--------|--------|----------------------|----------|---------|
| d-0 | 570 | 112 092 | 573 | 0.998 | no | yes |
| d-1 | 478 | 91 622 | 491 | 0.997 | no | yes |
| d-2 | 5 813 | 77 878 | 5 706 | 1.003 | no | yes |
| d-3 | 5 212 | 74 514 | 5 051 | 1.006 | no | yes |
| d-4 | 39 | 15 847 | 41 | 0.995 | no | yes |
| d-5 | 52 231 | 134 414 | 52 957 | 0.993 | no | yes |
| d-6 | 142 170 | 143 064 | 142 175 | 0.889 | no | yes |
| d-7 | 2 716 | 32 039 | 2 598 | 1.019 | no | yes |

**Positive control:** **PASS** — mean recovery fraction **0.987** (gate ≥ 0.50); **8/8**
transplants match control A within registered bf16 tolerance (max |Δlogit| ≤ 1.0).

**Argmax gate:** **0/8** intended-answer argmax on full multilayer transplant (majority
threshold 75% **not** met).

Interpretation: frozen Qwen **does** consume externally transplanted real prefill K/V when
position policy is correct; failure of RI03-D01 synthetic K/V is **not** explained by a
broken cache consumer alone.

---

## TASK 3 — Position / Seam Control

| Policy | transplant matches A (4-bind sample) | mean recovery |
|--------|--------------------------------------|---------------|
| `prefix_append_token_by_token` | 4/4 | ≈ 1.0 |
| `chat_cross_context_prefix` | 0/4 | negative (harmful vs B) |

Chat-template cross-context prefix is **position-sensitive by construction** (memory-only
tokenization is not a prefix of full-conversation tokenization). This is an architectural
seam requirement, not an outcome-selected policy choice.

---

## TASK 4 — Full-KV Causal Controls

Majority donor-specific behavior: **7/8** bindings pass erase / wrong-donor / rank checks
(threshold 75%).

| Control | Typical effect |
|---------|----------------|
| erase transplanted memory | logprob returns toward no-memory baseline |
| wrong-binding donor | degraded vs intact (except **d-6**, where wrong donor slightly improves logprob — recorded) |
| sham same-binding | matches intact |
| unrelated-memory donor | degraded |
| physical cache permutation | rank/logprob degraded vs intact |

---

## TASK 5 — Note-Position Localization

Executed (transplant passed). Causal deletion/restoration on single source prefill positions
without using evaluation argmax to select candidates.

Example **d-0** cumulative top‑k causal positions (by single-position rank):

| k | target rank |
|---|-------------|
| 1 | 447 |
| 4 | **0 (argmax)** |
| 8 | 117 |

Localized carriers include cue-adjacent tokens, answer-span tokens, delimiter tokens, and
final prefill positions — not a single “note slot.”

---

## TASK 6 — Reduced Real-Note K/V

Multilayer real Qwen-generated K/V retained at selected positions only.

| Rung | d-0 rank | d-4 rank | argmax hits (8 bindings) |
|------|----------|----------|--------------------------|
| full | 573 | 41 | 0 |
| top causal (8) | 117 | 2 | 0 |
| 4 positions | **0** | 3 346 | **1** (d-0) |
| 1 position | 31 | 7 081 | 0 |

Smallest useful reduced state observed: **4 positions × 36 layers × 128-d K/V ≈ 589 824 bytes**
(1/8 bindings reaches argmax). Useful association (large rank lift vs B) appears at multiple
positions/layers for most bindings, but **compact universal argmax note-state does not**.

---

## TASK 7 — Layer Reduction

Hold top‑4 causal positions fixed; ablate layer groups (all bindings with reduced argmax > 0
triggered full matrix — **d-0** shown):

| Layer group | d-0 rank (4 pos) |
|-------------|------------------|
| all 36 layers | **0** |
| late half (18) | 3 039 |
| middle+late (24) | 902 |
| late 12 | 7 147 |

Useful memory requires **many layers**; late-only subsets collapse retrieval.

---

## TASK 8 — Reasoning vs Direct Answer (descriptive)

Chat-template thinking/non-thinking runtimes on the same text: **prefix not stable** for either
runtime (`chat_template_not_prefix_stable`). No descriptive comparison logged under the
registered plain-text transplant path. Reasoning runtime qualification deferred.

---

## TASK 9 — State Size Accounting

All captured/transplanted K/V are **experimenter-only oracle state**, not canonical RESA state.

| Rung | positions | layers | K bytes | V bytes | total bytes | vs 262 144 B ceiling |
|------|-----------|--------|---------|---------|-------------|----------------------|
| full (typ.) | 10–13 | 36 | 737 280–958 464 | same | **1.47–1.92 MB** | **6–7× over** |
| 4-position | 4 | 36 | 294 912 | 294 912 | **589 824** | **2.25× over** |
| 1-position | 1 | 36 | 73 728 | 73 728 | **147 456** | under ceiling |

Purpose: bound the native consumer representation later E must compile into. **No POM
qualification** claimed for oversized oracle states.

---

## Primary Classification

```
REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY
```

---

## Interpretation

**Frozen Qwen3-8B can consume externally transplanted real prefill K/V** when cache splice
and token-by-token suffix forwarding follow the registered prefix-stable policy. Control C
recovers **≈99%** of control A’s lift over control B on every binding.

RI03-D01 failure of **directly optimized synthetic** K/V therefore remains plausibly
attributed to **representation / restriction** (single-slot post-RoPE heuristic or
nonconforming norm envelope), **not** to fundamental inability of the pinned attention
cache path to carry experimenter-supplied native K/V.

However, the **useful real native memory representation is distributed** across many prefill
positions and layers:

- Full-block transplant never reaches intended-answer argmax (0/8).
- Only **1/8** bindings reach argmax under the best 4-position causal subset.
- Layer ablation shows deep multilayer participation.

**Next:** test early continuous memory tokens / learned decompressor that lets Qwen
manufacture the distributed cache itself, rather than single-slot RI03 ephemeral injection.

**Do not** treat RI03 or DirectKVOpt as evidence against frozen memory on consumer grounds;
treat RI03-D01 norm-envelope nonconformance as invalidating magnitude-bounded direct-opt
interpretation for affected arms.

---

## Preserved Prior Classifications

| Package | Classification |
|---------|----------------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` |
| **RI03-D02** | **`REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY`** |

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI03_D02_Real_Prefill_KV_Transplant/
  manifest.json
  registration.json
  d01_norm_correction_audit.json
  scientific_classification.json
  next_stage_readiness.json
  summary.json
  resource_snapshot.json
  task2_primary_transplant.csv
  task3_position_policy.csv
  task4_causal_controls.csv
  task5_localization_single.csv
  task5_localization_cumulative.csv
  task6_reduction_rungs.csv
  task7_layer_ablation.csv
  task8_thinking_runtime.csv
  task9_state_size_accounting.csv
  run.log

data/resa_full/dev/
  g01_d01f4_ri03_d02_dev_canary_oracle_bindings.json
  g01_d01f4_ri03_d02_qualification_oracle_bindings.json
```

---

## POM State

All transplanted K/V tensors are experimenter-only diagnostic oracle state. They are not
written into canonical `{E, S}` and are not claimed as RESA trajectory state. Canonical POM
trajectory state is unchanged.
