---
title: Early Continuous Memory Tokens V1 — Bounded E to Model-Native Distributed Memory
id: DR-2026-09-03-RESA-FULL-017
version: 0.1
date: 2026-09-03
project: POM - Persistence of Mind
status: registered by G01-D01F4-RI04; does not rewrite sealed RI03, RI03-D01, RI03-D02, RI03-D02-R01, RI03-D02-R02, or DR-012 through DR-016; no semantic writer, governance, MemoryTrap, 61000, F12
---

# Decision

Allocate G01-D01F4-RI04 as the next reader-architecture package after inspecting
existing RESA-FULL decision-record identifiers through DR-016:

- DR-014 — RI03 ephemeral memory-derived K/V
- DR-015 — RI03-D01 direct native K/V state-existence autopsy (allocated in
  sealed D01 registration; markdown may be untracked leftover)
- DR-016 — RI03-D02 real-prefill K/V transplant

Identifier **017** is the next collision-free RESA-FULL ID. DR-015 was **not**
free. This package does **not** reuse or rewrite DR-015 or DR-016.

This decision does **not** amend the frozen RESA v0.1.6 document. It does
**not** edit DR-012 through DR-016. It does **not** rewrite sealed RI03-D02-R02
evidence `a4ed5a0cc53afc1dcc6740753e8625bdb7223065` or any prior classification.

This decision does **not** train a semantic history→E writer. It does **not**
train FEVG. It does **not** train governance. It does **not** score MemoryTrap.
It does **not** open 61000. It does **not** implement F12. It does **not**
merge branches.

No confirmatory data have been inspected.

# Prospective findings recorded here

1. Frozen Qwen's external-memory **CONSUMER** capability is now positively
   demonstrated using genuine Qwen-generated K/V
   (`FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET`).
2. The currently demonstrated functional native K/V representation is
   **distributed and over budget** (full 43-position × 36-layer cache,
   6 340 608 bytes).
3. Previous synthetic single-layer K/V and residual readers are **not**
   adopted. Their sealed classifications stand exactly:
   - RI03: `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED`
   - RI03-D01: `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED`
   - RI03-D02: `REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY`
   - RI03-D02-R01: `FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED`
   - RI03-D02-R02: `FUNCTIONAL_REAL_KV_ASSOCIATION_DISTRIBUTED_OVER_BUDGET`
4. RI04 will therefore let frozen Qwen construct its own multilayer
   representation from a much smaller **model-input-space** latent prefix:
   bounded persistent E → ephemeral continuous memory tokens → frozen Qwen
   prefill → Qwen manufactures native distributed K/V. Final K/V are **not**
   synthesized by the experimenter.
5. Only `{E, S}` remain canonical trajectory state. Continuous tokens and
   Qwen-produced K/V are ephemeral current-call tensors.

# Architectural response recorded here

Authorize `EARLY_CONTINUOUS_MEMORY_TOKENS_V1` as a reader **candidate under
test**. Adoption as `ACTIVE_CANDIDATE_READER` requires the RI04 gates
(direct continuous nonce, direct continuous semantic, compact-E → token
nonce, compact semantic E, hard-reset restore). A pass does **not** authorize
governance. A pass authorizes the next package: train the amortized
history → E semantic writer/compiler.

Persistent canonical E is unchanged (schema 0.3):

- `E.keys` `[32, 1024]` BF16
- `E.values` `[32, 1024]` BF16
- occupancy / strength / slot_status
- `S.hidden` `[32]` float32

Expected canonical bytes: 131584. Hard ceiling: 262144. No new persistent
field is authorized.

Runtime path:

```
current query
    ->
already-qualified deterministic cosine E address
    ->
selected E.value [1024]
    ->
static shared decompressor
    ->
M continuous memory embeddings [M, 4096]
    ->
inserted before Transformer layer 0
    ->
frozen Qwen manufactures layer- and head-specific K/V
```

The fixed scaffold around the payload is content-independent. Directly
optimized continuous tokens are experimenter-only state-existence oracles
and do not become canonical state.
