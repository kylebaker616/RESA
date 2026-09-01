---
title: Prospective Qwen3-8B G01 engineering substrate adoption
id: DR-2026-09-01-RESA-FULL-011
version: 0.1
date: 2026-09-01
project: POM - Persistence of Mind
status: registered by G01-D01F3-M01; not promoted; live 0.6B schema not mutated; no FEVG/governance training
---

# Decision

Register G01-D01F3-M01 as a DEV-only exploratory adoption of the independently
qualified Qwen3-8B memory substrate as the prospective base for the G01
selective-memory-governance repair track.

This amendment is allocated by G01-D01F3-M01 after inspecting existing
RESA-FULL decision-record identifiers through DR-010. Identifier 011 was
collision-free. This decision does **not** amend the frozen RESA v0.1.6
document.

This decision does **not** train FEVG. It does **not** train governance. It
does **not** run MemoryTrap training. It does **not** open 61000. It does
**not** use 62000-63999. It does **not** evaluate 63000. It does **not**
implement admission/retention. It does **not** activate F or P_sep. It does
**not** enable S→E context gating. It does **not** implement F12. It does
**not** merge into the canonical POM/RESA track. It does **not** rewrite
historical G01 0.6B branch `resa-full/g01-fevg-v1` @
`0f3465ae34911bbc263edfdaf66df9e59ff9306d`. It does **not** rewrite
feasibility lineage `resa-full/g01-qwen3-8b-feasibility`.

# Prospective findings

1. Public canonical MemTrap was reproduced on Qwen3-8B.

2. Local Qwen3-8B:
   - fits the available RTX 4090 for the registered RESA workload,
   - supports frozen-backbone sidecar backprop,
   - has qualified selective oracle reading (G01-D01F2-R01:
     `8B_READER_SELECTIVE_PASS_ALT_B`),
   - has qualified forward episodic writing (G01-D01F2-E01:
     `8B_E_WRITER_PORTABILITY_PASS`),
   - has qualified selective revision (G01-D01F2-C01:
     `8B_CPSI_REVISION_PORTABILITY_PASS`),
   - has qualified S context/access state (G01-D01F2-S01:
     `8B_S_CONTEXT_ACCESS_PORTABILITY_PASS`).

3. Therefore the G01 governance repair may move from the incapable
   Qwen3-0.6B substrate to this Qwen3-8B engineering substrate, on
   prospective branch `resa-full/g01-qwen3-8b-v1`, if and only if
   G01-D01F3-M01 classifies `8B_G01_SUBSTRATE_ADOPTION_PASS`.

4. This does **not** revise historical 0.6B results.

5. This does **not** constitute canonical POM confirmation.

6. Selective-memory-use governance remains unresolved.

7. History-conditioned acquisition remains unresolved and remains separate
   from G01.

8. F remains optional/OFF.

9. Hard state ceiling remains:

       262144 bytes.

# Adopted engineering baseline if M01 PASSes

Active configuration for the prospective 8B G01 substrate:

- E ON; Cpsi deterministic ON (cosine ≥ 0.9995 overwrite else first-empty
  raw commit); S ON.
- R = always-use-E fallback; context gate OFF; trust gate OFF.
- admission = always-write; retention = no-op.
- F OFF; P_sep OFF; joint arbitration OFF.
- Compact IntegratedMemoryState schema **0.3** is the adopted 8B G01
  engineering schema on this branch only. Live canonical 0.6B schema remains
  0.2. `E.context_signature` is not installed.
- Learned-router utility = NOT_EARNED. Learned Cpsi parameter utility =
  NOT_EARNED. Historical learned artifacts remain sealed and unused as the
  active path.
- `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` remains a documented limitation.
  `governance_training_authorized = false` until a later package qualifies
  a legitimate harmful-memory / MemoryTrap surface through the adopted 8B
  RESA interface.

A PASS authorizes this 8B substrate as the prospective base for the **next**
G01 selective-memory-governance **engineering** package. It does **not**
authorize governance training immediately.
