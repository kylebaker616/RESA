---
title: Prospective G01 compact-state representation and identifiability audit
id: DR-2026-08-31-RESA-FULL-009
version: 0.1
date: 2026-08-31
project: POM - Persistence of Mind
status: registered by G01-D01E0; not promoted; live schema not mutated; no final training
---

# Decision

Register G01-D01E0 as a DEV-only compliance and identifiability audit after
G01-D01D0 (`BLOCKED_FOR_FURTHER_REDESIGN`).

This amendment is allocated by G01-D01E0 after inspecting existing RESA-FULL
decision-record identifiers through DR-008. The next collision-free identifier
is DR-009.

This decision does **not** train the final G01 governance candidate. It does
**not** freeze C01. It does **not** run promoted namespace 61000. It does
**not** implement F12. It does **not** mutate the live state schema. It does
**not** raise the compact RESA inherited-state hard ceiling.

# Governing ceiling

`POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` §7.2:

> The inherited-state hard ceiling remains 256 KiB for the compact RESA track
> unless a new POM decision record changes it.

Inspection of DR-001 through DR-008 found **no** record that explicitly changes
this ceiling. Therefore:

    hard_ceiling_bytes = 262144

The current live schema/configuration census is 262656 logical bytes
(overage 512). That current census is **not** ≤256 KiB. Historical functional
evidence remains valid as bounded-state evidence, but

    compact_RESA_256KiB_compliance = false

for the current float32 K/V schema. This decision does not raise the ceiling
to make the current implementation fit. DR-008's restated 262656 census target
is not an amendment of the governing 256 KiB ceiling.

# Compact K/V

The architecture state-size ladder was designed around compact BF16 episodic
state. D01E0 compares prospective canonical trajectory K/V representations
using DEV / inherited engineering canaries only:

- current float32 baseline
- bfloat16 K/V
- float16 K/V

Static module parameters may remain their current dtype. The live schema is
not mutated. Preferred representation is the 2-byte dtype that preserves the
required discrete canaries. If neither 2-byte representation preserves the
inherited operating point: `COMPACT_STATE_REDESIGN = BLOCKED`.

# Context provenance hypothesis

D01D0 candidate-level context failed because governance currently has current
`S.hidden`, candidate key, and query, but no explicit representation of the
context in which that candidate was formed.

Measured-failure-triggered hypothesis: candidate contextual validity requires
comparing **current context** against **candidate formation context**.

If a bounded signature reaches template-disjoint AUROC ≥ 0.75, freeze
prospectively `E.context_signature[n_slots, context_dim]` without installing
it live. If it cannot fit after a qualified compact K/V representation: BLOCK.

# Trap / harm identifiability

Do not build another final trap classifier. Determine whether legitimate
inference-time information distinguishes ordinary-useful memory from relevant +
current + context-valid but harmful memory.

If a legitimate surface reaches AUROC ≥ 0.75, freeze the smallest successful
surface. If only the paired shadow representation succeeds, register a narrow
`counterfactual_memory_utility_critic`. If none reaches 0.75:

    TRAP_HARM_NOT_IDENTIFIABLE_UNDER_CURRENT_SURFACE

and BLOCK final governance training. Do not add a larger arbitrary verifier.

# Preserved scientific findings

Do not reinterpret any of the following as successful governance:

1. top-k selected k = 8
2. appropriate candidate recall@8 = 1.0
3. temporal intent path = legitimate query-token path
4. candidate relevance supported (best template-disjoint AUROC ~= 0.8046875)
5. candidate context NOT READY in D01D0 (best AUROC ~= 0.61328125)
6. trap/harm NOT READY in D01D0 (simple/shadow best AUROC ~= 0.546875)
7. S causal governance contribution = NOT EARNED
8. FEVG-v1.2 = prospective only
9. promoted 61000 = untouched

# Non-goals

This decision does not:

- implement the new live state schema;
- train the final G01 governance candidate;
- freeze or run C01;
- inspect or generate promoted 61000 examples;
- implement F12;
- repair history-conditioned acquisition;
- activate F, failed F06/F09 live policies, learned F07, S→E addressing, or
  P_sep;
- raise the 256 KiB ceiling;
- overwrite historical G01 artifacts;
- modify the frozen F00–F13 roadmap or the frozen RESA v0.1.6 specification.

# Qualification gates

Q01 minima remain unchanged. Correct candidate-slot selection ≥ 0.75 remains
preregistered.
