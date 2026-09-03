---
title: Ephemeral Memory-Derived K/V V1 — native self-attention memory integration
id: DR-2026-09-03-RESA-FULL-014
version: 0.1
date: 2026-09-03
project: POM - Persistence of Mind
status: registered by G01-D01F4-RI03; does not rewrite sealed RI02, RI01, G00-D01-R01, G00-D02, or DR-012/DR-013; no FEVG/governance/semantic-writer training
---

# Decision

Allocate G01-D01F4-RI03 as a new reader-candidate package after inspecting
existing RESA-FULL decision-record identifiers through DR-013. Identifier
**014** was collision-free.

This decision does **not** amend the frozen RESA v0.1.6 document. It does
**not** edit DR-012, DR-013, or any prior decision record. It does **not**
rewrite sealed RI02 evidence `f5190f1e5bf38b88ad4e304ab37f4b64a899a405` or
the RI02 report. It does **not** rewrite sealed RI01 evidence
`a37ca80f23107997dd83b8fba8f0db0cb6823b1f`. It does **not** rewrite
G00-D01-R01 `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE`. It does
**not** reinterpret RI01 or RI02.

This decision does **not** train a semantic history→E writer. It does **not**
train FEVG. It does **not** train governance. It does **not** score
MemoryTrap. It does **not** open 61000. It does **not** implement F12. It
does **not** merge branches.

No confirmatory data have been inspected.

# Prospective findings preserved

Do not reinterpret:

1. `LEGACY_R01_READER` remains historical and qualified only for its
   registered narrow claim.
2. `CROSS_ATTENTION_READER_V1` remains **NOT_ADOPTED**
   (`CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE`).
3. `STRUCTURED_READBACK_V2` remains **NOT_ADOPTED**
   (`STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE`).

Accumulated evidence now localizes:

- deterministic E addressability: **WORKING**
- arbitrary-value integration through external residual paths: **NOT QUALIFIED**

# Architectural response recorded here

The governing RESA specification already predeclared an ephemeral
memory-derived K/V prefix as one of the low-complexity R01.5 reader
families. RI03 therefore authorizes that existing reader family
prospectively as `EPHEMERAL_MEMORY_DERIVED_KV_V1`.

This supersedes the narrower self-imposed RI01/RI02 condition that K/V
fallback required a residual semantic-state failure. That procedural
condition prevented testing the remaining registered architecture because
residual readers failed the earlier nonce gate. The new evidence itself is
sufficient justification for a fresh decision record. This does **not**
rewrite those results.

Persistent canonical E is unchanged:

- `E.keys` `[32, 1024]` BF16
- `E.values` `[32, 1024]` BF16

No new persistent field. No ordinary Transformer KV crosses a POM boundary.

For one selected Transformer layer, current hidden states produce native
frozen Qwen attention Q, while occupied E slots generate ephemeral
`K_mem` / `V_mem` that are concatenated to the current attention K/V after
ordinary token keys receive RoPE. Memory keys are position-neutral
(identity / zero-phase). Occupied memory slots are visible to every current
response token. Unoccupied slots are completely masked. Memory slots do not
attend or write. The memory-derived K/V exist only during that forward.

Do **not** train a new attention mechanism. Do **not** add learned
`Wq_mem`. Do **not** build another external cross-attention branch. Use
Qwen's existing frozen `q_proj` / `k_proj` / `v_proj` / `o_proj`, head
structure, and attention computation where mechanically possible.

Insertion depths are tested in order: layer 20, then layer 28 only if
layer 20 fails. One memory-K/V insertion layer at a time.

# Historical reader status

- `LEGACY_R01_READER` remains historical. Its narrower R01 result is not
  rewritten.
- `CROSS_ATTENTION_READER_V1` remains **NOT_ADOPTED**.
- `STRUCTURED_READBACK_V2` remains **NOT_ADOPTED**.
- At most one reader path is run. Dual or triple reader execution is not
  authorized.
