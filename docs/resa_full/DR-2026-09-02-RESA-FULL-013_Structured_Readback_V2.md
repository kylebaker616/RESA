---
title: Structured Readback V2 — deterministic addressing plus intermediate value integration
id: DR-2026-09-02-RESA-FULL-013
version: 0.1
date: 2026-09-02
project: POM - Persistence of Mind
status: registered by G01-D01F4-RI02; does not rewrite sealed RI01, G00-D01-R01, G00-D02, or DR-012; no FEVG/governance/semantic-writer training
---

# Decision

Allocate G01-D01F4-RI02 as a new reader-candidate package after inspecting
existing RESA-FULL decision-record identifiers through DR-012. Identifier
**013** was collision-free.

This decision does **not** amend the frozen RESA v0.1.6 document. It does
**not** edit DR-012 or any prior decision record. It does **not** rewrite
sealed RI01 evidence `a37ca80f23107997dd83b8fba8f0db0cb6823b1f` or the RI01
report. It does **not** rewrite G00-D01-R01
`FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE`. It does **not**
reinterpret RI01.

This decision does **not** train a semantic history→E writer. It does **not**
train FEVG. It does **not** train governance. It does **not** score
MemoryTrap. It does **not** open 61000. It does **not** implement F12. It
does **not** merge branches.

# Prospective finding preserved from RI01

Do not reinterpret:

`CROSS_ATTENTION_READER_V1` is **not adopted**.

Jointly learned query/key/value memory attention failed compositional
transfer to unseen nonce bindings. Development train=test behavior
demonstrated that high diagonal accuracy can occur without
value-dependent slot substitution
(`CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE`).

# Architectural response recorded here

Do **not** relearn E addressing.

Reuse the already-qualified deterministic E-key geometry
(frozen PCA query/key encoder, cosine scores over occupied slots,
argmax selection) and isolate the remaining scientific question to
**value integration inside Transformer computation**.

This is a new reader candidate, `STRUCTURED_READBACK_V2`, not a
reinterpretation of RI01.

Persistent canonical E is unchanged:

- `E.keys` `[32, 1024]` BF16
- `E.values` `[32, 1024]` BF16

Retrieval is performed once from the current user query plus canonical E
only. The selected physical slot remains fixed for that response.
No learned Q/K retrieval. No learned slot router in the read path.

Value integration is an intermediate residual at one frozen depth
(primary layer 28, fallback layer 20). Layer 12 is not tested. The
zero-new-parameter path injects `ALT_B_UP(v)` as
`H_l' = H_l + g * Norm(h_mem)` with a single prospectively frozen
scalar `g`. A small static value adapter may train only if that
untrained path fails nonce O1/O2. The backbone remains completely frozen.

# Historical reader status

- `LEGACY_R01_READER` remains historical. Its narrower R01 result is not
  rewritten.
- `CROSS_ATTENTION_READER_V1` remains **NOT_ADOPTED**.
- At most one reader path is run. Dual or triple reader execution is not
  authorized.

# Fallback (not implemented here)

If nonce/selectivity later passes but semantic DirectEOpt fails under
both permitted structured intermediate depths, a separate architecture
package `EPHEMERAL_MEMORY_DERIVED_KV_V1` may be authorized. It is **not**
implemented inside RI02.
