---
title: Direct Native K/V State-Existence Autopsy — Direct Optimization Positive Control
id: DR-2026-09-03-RESA-FULL-015
version: 0.1
date: 2026-09-03
project: POM - Persistence of Mind
status: registered by G01-D01F4-RI03-D01; does not rewrite sealed RI03, RI02, RI01, G00-D01-R01, or DR-012/DR-013/DR-014; no semantic writer, governance, MemoryTrap, 61000, F12
---

# Decision

Allocate G01-D01F4-RI03-D01 as a direct-optimization positive control after
inspecting existing RESA-FULL decision-record identifiers through DR-014.
Identifier **015** is collision-free.

# Motivation

G01-D01F4-RI03 established:

    NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED

for the heuristic K/V construction:

    K = k_norm(k_proj(cue_hidden))
    V = v_proj(answer_hidden)

That failure could have arisen because:

A. the heuristic K construction does not attract sufficient query attention;
B. the heuristic V construction is not a usable payload; or
C. even directly optimized native attention K/V cannot produce the required
   causal behavior.

RI03-D01 resolves this ambiguity by directly optimizing K_mem / V_mem in
the exact native attention-head space and asking whether frozen Qwen3-8B can
consume them.

# Scope

- Remain on branch `resa-full/g01-qwen3-8b-v1`
- Require RI03 evidence commit `39385346431741963361b508fec2b4fcbf35a1a3`
- Preserve RI03 classification `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` exactly
- Seed range: 73000–73999 (collision-free with prior 72000–72999 RI03 range)
- Primary insertion depth: layer 20, then layer 28 if required

# Frozen policies

- Direct-V optimization: Adam, lr=5e-3, 200 steps, zero init, L2 norm ceiling
  derived mechanically from ordinary token V norms at the same layer
- Direct-K+V optimization: Adam, lr=5e-3, 200 steps, zero init, same L2
  norm ceiling registered for K and V separately
- No compact E. No writer. No governance. No MemoryTrap. No 61000. No F12.

# Prospective findings preserved

Do not reinterpret:

1. `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` (RI03, class B) — unchanged.
2. `STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE` (RI02) — unchanged.
3. `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE` (RI01) — unchanged.
4. `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE` (G00-D01-R01) — unchanged.
5. `LEGACY_R01_READER` remains historical and qualified only for its
   registered narrow claim.
6. `CROSS_ATTENTION_READER_V1` remains `NOT_ADOPTED`.
7. `STRUCTURED_READBACK_V2` remains `NOT_ADOPTED`.

# POM rule

All directly optimized K/V tensors produced by RI03-D01 are
**experimenter-only diagnostic state**. They are **never** canonical
trajectory state. They must be destroyed after each diagnostic. No claim of
persistence is made. Canonical POM state `{E, S}` remains unchanged.

# Classification

Primary classification is one of:

- `DIRECT_NATIVE_KV_SELECTIVE_SEMANTIC_PASS` (A)
- `DIRECT_NATIVE_KV_NONCE_STATE_EXISTS_SEMANTIC_FAIL` (B)
- `HEURISTIC_NATIVE_KEY_INTERFACE_FAILURE` (C)
- `HEURISTIC_NATIVE_VALUE_INTERFACE_FAILURE` (D)
- `DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED` (E)
- `INVALID_OPTIMIZATION_OR_LEAKAGE` (F)

# Interpretation

If class E: stop the single-layer ephemeral K/V reader family. Next
architectural review should compare continuous memory / soft-prefix tokens,
distributed trainable adapters across multiple frozen Transformer layers, or
relaxing the completely-frozen-backbone constraint.

If class C: the heuristic cue→K construction is the failed component.
Next work should learn a key mapper from compact E to functional native K space.

If class D: the heuristic V construction was the failed component. Fixed-K
direct-V optimization succeeded at single binding level.

If class A or B: the frozen attention interface remains viable for arbitrary
bindings; next architectural work should learn/distill compact E →
functional native K/V under the successful direct-K/V target geometry.
