# G01-D01F4-RI04 — Early Continuous Memory Tokens V1 (Bounded E to Model-Native Distributed Memory)

**Work package:** G01-D01F4-RI04  
**Branch:** resa-full/g01-qwen3-8b-v1  
**Evidence commit:** `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c`  
**Date:** 2026-09-03  
**Decision record:** DR-2026-09-03-RESA-FULL-017

---

## Purpose

Design, implement, and oracle-qualify `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` after R02's positive finding `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET`.

Do **not** synthesize final K/V. Let frozen Qwen manufacture its own native distributed multilayer K/V from a small ephemeral input-space prefix:

```
bounded persistent E
    ->
ephemeral continuous memory tokens
    ->
frozen Qwen prefill
    ->
Qwen-native distributed K/V
```

This package does **not** train governance, score MemoryTrap, train FEVG, open 61000, or implement F12.

---

## Provenance (preserved, not rewritten)

Required R02 evidence commit: `a4ed5a0cc53afc1dcc6740753e8625bdb7223065`.  
Discovered R02 report commit: `35419fb09c9e941e3485e58cce47234fc7145174`.

Sealed R02 artifacts were snapshotted and verified unchanged.

| Package | Classification | Evidence | Report |
|---------|----------------|----------|--------|
| RI03 | `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | `39385346431741963361b508fec2b4fcbf35a1a3` | `c3dc8c719156c43ada366d1e61184766a8933dd6` |
| RI03-D01 | `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` | `6c9fb362a33fb2a8d485efe1525808c76bb53591` | `4ff5a024884b455496c75f3b80f56b12763f1134` |
| RI03-D02 | `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY` | `fd424e67f5c0e1ecf72a67521b1564ed68834632` | `9d8b434a65f59f9bd7f1cb0d8661f467acc6191c` |
| RI03-D02-R01 | `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED` | `72289570b782235ffcedc3e8ffa953e3ca29adee` | `3ec4500957bcdac87e79c6e2ba13e6f958f25c76` |
| **RI03-D02-R02** | **`FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET`** | **`a4ed5a0cc53afc1dcc6740753e8625bdb7223065`** | **`35419fb09c9e941e3485e58cce47234fc7145174`** |

---

## Decision record

Inspected occupied IDs: DR-014 (RI03), DR-015 (RI03-D01), DR-016 (RI03-D02). DR-015 and DR-016 were **not** free. Allocated **DR-2026-09-03-RESA-FULL-017**.

Prospective findings recorded before qualification outputs:

1. Frozen Qwen's external-memory **consumer** capability is positively demonstrated using genuine Qwen-generated K/V.
2. That functional native K/V is distributed and over budget.
3. Previous synthetic single-layer K/V and residual readers are not adopted.
4. RI04 therefore lets frozen Qwen construct its own multilayer representation from a much smaller model-input-space latent prefix.
5. Only `{E,S}` remain canonical trajectory state.

---

## Architecture (frozen before outputs)

Reader candidate: `EARLY_CONTINUOUS_MEMORY_TOKENS_V1`.

Canonical state remains schema 0.3 `{E,S}`. Expected **131 584** bytes. Hard ceiling **262 144**. No new persistent field.

Runtime path:

```
current query
    ->
qualified deterministic cosine-top1 E address
    ->
selected E.value [1024]
    ->
static shared Linear 1024 -> (M × 4096) + per-token RMSNorm (no bias)
    ->
M continuous embeddings [M, 4096]
    ->
inserted before Transformer layer 0 (inputs_embeds)
    ->
all 36 frozen Qwen layers
```

Frozen content-independent scaffold:

```
Relevant memory:\n
[M continuous payload embeddings]
\nCurrent query:\n
[current query]
```

`force_no_memory` bypasses scaffold and payload. Continuous tokens and the K/V they induce are ephemeral current-call tensors.

Registered embedding-norm ceiling: **p99 of frozen Qwen embedding-table row L2 = 1.787191**. Every injection uses `bound_row_l2`, so effective norms cannot exceed the ceiling (RI03-D01 recurrence prevention).

---

## TASK 1 — Input-embedding positive control

Sealed R02 associative lookup, 32 evaluations. Condition A: ordinary token IDs. Condition B: the same IDs through frozen embedding lookup and `inputs_embeds`.

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| Max abs logit delta | **0** | ≤ 0.05 | PASS |
| Mean abs margin delta | **0** | ≤ 0.05 | PASS |
| Accuracy A | **1.000** | ≥ 0.875 | PASS |
| Accuracy B | **1.000** | = A | PASS |

The layer-0 embedding path does not change Qwen's computation.

---

## TASK 2 / 3 — Direct continuous-token nonce

Experimenter-only diagnostic. Backbone frozen. No compact E in this optimization. Adam, lr=1e-2, 150 steps, init=random embedding-table rows, grad clip=1.0. Seeds 77000–77999.

Registered counts `{1,4,8,16}`; **smallest-passing** rule.

Fresh disjoint qualification: 4 banks × 8 bindings = **32** evaluations. Held-out paraphrases (not used to optimize): `query {cue} -> ` and `lookup {cue} -> `.

**M = 1** is the smallest count satisfying the complete nonce gate:

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| Candidate accuracy | **1.000** (32/32) | ≥ 0.875 | PASS |
| Mean association margin | **+22.203** nats | ≥ +1.0 | PASS |
| Erase removes effect | True | required | PASS |
| force_no_memory removes effect | True | required | PASS |
| Random same-norm does not reproduce | mean random acc **0.125** | < 0.875 | PASS |
| Donor-specific | True | required | PASS |
| Sham preserves | True | required | PASS |
| Unrelated prompts stable | True | required | PASS |
| Held-out paraphrases | pooled acc ≥ 0.875 | ≥ 0.875 | PASS |

Direct tokens are experimenter-only state-existence oracles. They are not deployable writers and are not canonical state.

---

## TASK 4 — Direct continuous semantic state

Sealed public-development historical USER→ASSISTANT subset, n=16. Optimize the selected M=1 payload on past history only. Teacher-forced first-128-token metric plus qualified D02 serving-visible free-generation, common random numbers.

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| Mean ΔTF | **+2.816** nats/token | ≥ +0.10 | PASS |
| Positive histories | **1.000** (16/16) | ≥ 0.75 | PASS |
| Mean free-generation E−N | **+0.114** | > 0 | PASS |
| Erase removes gain | True | required | PASS |
| force_no_memory removes gain | True | required | PASS |
| Sham does not reproduce | True | required | PASS |
| Donor-specific | True | required | PASS |

A small early representation exists that frozen Qwen expands into native distributed computation.

---

## TASK 5 / 6 — Static E.value → memory-token decompressor

Constructed only after TASK 3 and TASK 4 both passed.

```
Linear(1024 → 1 × 4096) + per-token RMSNorm
bias = false
static parameter count = 4 198 400
```

Weights are static shared parameters, not trajectory state. Qwen remained frozen. Counterfactual A/B training on identical cue / E.key / physical slot with swapped E.value targets. Adam, lr=1e-3, 400 steps, batch=1. Training loss fell from 34.55 (step 0) to ~0.001 (steps 300–350).

---

## TASK 7 — Fresh compact-E nonce qualification

New disjoint qualification namespace. Path under test:

```
query → cosine-top1 E selector → compact E.value → frozen decompressor → M=1 token → frozen Qwen
```

Eight simultaneous E bindings, 4 banks × 8 = 32 evaluations.

| Gate | Result | Threshold | Status |
|------|--------|-----------|--------|
| Deterministic intended-slot selection | **1.000** (32/32) | ≥ 0.875 | PASS |
| Candidate answer accuracy | **0.531** (17/32) | ≥ 0.875 | **FAIL** |
| Mean association margin | **+1.318** nats | ≥ +1.0 | PASS |

Addressing works. Value compilation through the V1 linear decompressor does **not** generalize the arbitrary association. Compact semantic DirectEOpt, multi-slot semantic E, and hard POM reset were **not** run.

---

## TASK 8–10 — Not reached

| Task | Status |
|------|--------|
| 8 Compact semantic E (DirectEOpt through decompressor) | not reached |
| 9 Multi-slot semantic E | not reached |
| 10 Hard POM reset (fresh OS process) | `restore_replay.json`: `ran=false`, `reason=not_reached` |

---

## TASK 11 — State census

Canonical `{E,S}` recomputed:

| Field | Bytes |
|-------|-------|
| E | 131 456 |
| S | 128 |
| **Total** | **131 584** |

≤ 262 144. Hidden-carrier audit PASS (undeclared empty). Classifications:

- decompressor weights: static parameters
- continuous memory tokens: ephemeral current-call tensors
- Qwen-produced K/V: ephemeral current-call tensors
- attention/residual activations: ephemeral current-call tensors

None of those may cross the accepted boundary except E/S.

---

## Adoption

`EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **not** adopted as `ACTIVE_CANDIDATE_READER`.

Adoption required direct nonce **and** direct semantic **and** compact-E → token nonce **and** compact semantic E **and** hard-reset restore. Compact-E nonce failed.

A pass would not have authorized governance. This result does **not** authorize the amortized history → E semantic writer.

---

## Primary Classification

```
E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE
```

Exactly class E of the registered set.

---

## Interpretation

Frozen Qwen **can** consume a small early continuous prefix:

- The `inputs_embeds` path is logit-equivalent to token IDs on the sealed R02 associative task (max Δ = 0).
- Directly optimized M=1 embeddings carry arbitrary nonce bindings at 32/32 accuracy and +22.2 nats mean margin, including held-out query paraphrases, erase, force_no_memory, donor, sham, and random-prefix controls.
- The same M=1 state carries sealed public-development history (mean ΔTF +2.82 nats/token, 16/16 positive, mean free-generation lift +0.114).

That is a state-existence result for early input-space memory, not a writer and not canonical E.

The V1 compiler `E.value[1024] → Linear → 1 × 4096` does **not** generalize that function. Cosine-top1 still selects the intended slot 32/32, so the failure is **VALUE CONSUMPTION / COMPILATION**, not E addressing. Candidate accuracy falls to 17/32. Direct tokens remain experimenter-only oracles.

Do **not** train the amortized history → E writer from this result. Do **not** train governance. Do **not** treat the linear V1 decompressor as qualified.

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

---

## Accounting

No GPT judge. No governance training. No MemoryTrap scoring. 61000 not opened. F12 not implemented.

Qualifying process (`resource_snapshot.json`):

| Quantity | Value |
|----------|-------|
| Accelerator hours | 1.308928 |
| Failed-run hours (this process) | 0.0 |
| Runner wall time | 4712.140 s |
| Peak VRAM | 18 878 436 352 bytes (~17.58 GiB) |
| GPU | NVIDIA GeForce RTX 4090 |
| Last user-observed cumulative rental | **$42.34** (stale anchor; not updated) |
| Charged USD this run | $0.00 (`pending_user_observed_billing`) |
| Remaining to $200 hard stop (anchor arithmetic) | $157.66 |
| GPT judge calls | 0 |

Earlier aborted diagnostic reruns used additional GPU time while nonce-control scoring (unrelated-prompt criterion, paraphrase completion format, random-control pooling) was frozen. Those hours are **not** in the qualifying snapshot and are **not** claimed as the user-observed $42.34 cumulative rental.

USD was not estimated from this run.

---

## Artifacts

```
artifacts/resa_full/G01_D01F4_RI04_Early_Continuous_Memory_Tokens/
  registration.json
  decision_record_pin.json
  architecture_manifest.json
  embedding_interface_equivalence.json
  direct_token_registration.json
  direct_token_nonce.csv
  direct_token_semantic.csv
  selected_token_count.json
  decompressor_manifest.json
  decompressor_training.csv
  compact_nonce_qualification.csv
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

- Governance was not trained.
- MemoryTrap was not scored.
- FEVG was not trained.
- 61000 was not opened.
- F12 was not implemented.
- Final K/V were not synthesized.
- Direct continuous tokens are not canonical state.
- `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` is **NOT_ADOPTED**.
