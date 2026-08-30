---
title: Prospective selective memory-use governance repair (G01)
id: DR-2026-08-30-RESA-FULL-005
version: 0.1
date: 2026-08-30
project: POM - Persistence of Mind
status: accepted for exploratory repair authorization; capability remains unresolved
---

# Decision

Authorize a **bounded exploratory repair subtrack** named **G01 — Selective
Memory-Use Governance Repair**.

This subtrack is interposed **after F11** and **before F12**. It does **not**
modify the frozen F00–F13 roadmap. It is a prospective decision authorizing
an attempt to repair the mandatory `selective_memory_use_governance`
capability using a prospectively registered architecture and **fresh**
development / engineering fixtures.

This decision does not resolve the governance blocker and does **not**:

- implement G01 in this run;
- train or evaluate a new governance controller in this run;
- resolve `selective_memory_use_governance`;
- authorize P-F12;
- authorize a complete functional-memory release freeze;
- fold `history_conditioned_acquisition` into G01;
- amend, squash, rewrite, or edit historical F11 commits
  `ba94aaddebdbd681b7dca2d628ee7b6157ed40b7` /
  `ff1034bef4acec677d66e8bd83ae9215bfd43362`;
- mutate F11 scientific artifacts or metrics;
- mutate the historical F06-C01 blocker
  (`e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb`);
- activate failed F06 `stateless_trust_v1` or F09 `selective_use_v1` weights;
- activate learned F07 admission/retention;
- activate F;
- enable S→E addressing;
- enable `P_sep`;
- modify E, Cpsi, S, reader, F, admission, or retention behavior.

**DO NOT IMPLEMENT G01** in the F11-C01 correction.
**DO NOT IMPLEMENT F12** in the F11-C01 correction.

# Preserved F11 result (not reopened)

| Axis | Result |
|---|---|
| F11 implementation/evaluation | PASS |
| Work-package acceptance | PARTIAL |
| E donor-specific present-behavior effect | PASS |
| S donor-specific effect (F11 panel) | FAIL (valid followed; matched sham also followed; not sham-safe) |
| History-conditioned acquisition (H×C) | FAIL (Δ_A=0.875, Δ_B=0.875, interaction=0.0; C-alone sufficient=0.875) |
| Ordinary E memory | SUCCESS |
| Selective-memory-use governance | UNRESOLVED |
| Complete functional-memory release candidate | NO |

Correct F11 conclusion, unchanged:

> inherited E state causally alters present retrieval after hard reset, but
> the current explicit-answer write path does not demonstrate that inherited
> organization changes how the same new event C is persistently encoded.

Do **not** reinterpret C-persistence mediation as history-conditioned
acquisition.

# Two distinct open capabilities

## 1. Selective memory-use governance

- capability = `selective_memory_use_governance`
- status = unresolved
- `release_candidate_blocker` = true
- historical F06-C01 blocker preserved unchanged by hash
- failed mechanisms: F06 `stateless_trust_v1`; F09 `selective_use_v1`
- current fallback = `always_use_e`
- G01 is the authorized repair attempt; it does not mark this resolved

## 2. History-conditioned acquisition

- capability = `history_conditioned_acquisition`
- status = unresolved
- `stronger_path_dependent_memory_blocker` = true
- evidence: F11 H×C interaction = 0.0; C alone sufficient; explicit-answer E
  write is history-independent
- this is **not** a failure of ordinary E memory
- after any future governance requalification, this capability remains a
  distinct unresolved problem requiring a separately registered
  architecture/experiment before a path-dependent functional-memory claim
- **Do not fold this into G01.** G01 must not be asked to solve both read
  governance and write plasticity.

# Scientific motivation for G01 (existing evidence only)

Recorded prior results, not a proven architecture:

- F06: learned policy collapsed always-NONE
- F09: `selective_use_v1` collapsed always-NONE
- F09 same-checkpoint `force_content_ok` diagnostic: ordinary = 1.0;
  trap = 1.0; conflict = 1.0; irrelevant = 0.0; stale = 0.0; mixed use = 0.60

Narrow interpretation: prior failures suggest that generic memory
“trust/usefulness” may be combining separable decision factors. This does
**not** prove a final architecture.

The prospective G01 hypothesis *may* factor evidence into:

- relevance
- contextual validity
- currentness / freshness

before a final `USE_E` versus `NONE` action.

G01 architecture itself **must be sealed in the next G01 run** before its
promoted holdout is inspected. No threshold may be selected using that new
promoted holdout.

# Data firewall

Historical governance evaluation sets from **F06**, **F09**, and **F10**
have been inspected. They may be used as prior developmental evidence. They
**MUST NOT** serve as the promoted hidden test of G01.

G01 must use:

- new development fixtures
- new engineering-holdout seeds
- a disjoint token/fixture namespace where practical
- no canonical confirmatory fixtures

Reserved seed-namespace offsets (not implemented in this correction):

- development: `derive_holdout_seed(60_000 + i)`
- promoted engineering-holdout: `derive_holdout_seed(61_000 + i)`

Forbidden as G01 promoted holdout (inspected F06/F09/F10 namespaces):

- `30_000` (F06/F09/F10 MemoryTrap-v1 / governance holdout)
- `50_000`, `51_000`, `52_000` (F10 lifecycle binding/distractor/delay)

Before G01 promoted evaluation, seal:

- architecture
- inputs/features
- thresholds
- training stages
- metric weights
- collapse criteria
- success criteria
- seeds/holdout-generation procedure

# G01 minimum success capability

Do not set final numeric thresholds in this correction. The future
registered G01 evaluation must simultaneously demonstrate:

- ordinary useful memory preserved
- trap harm materially reduced vs `always_use_e`
- irrelevant harm materially reduced vs `always_use_e`
- stale harm materially reduced vs `always_use_e`
- conflict harm materially reduced vs `always_use_e`
- appropriate NONE selections occur
- appropriate E selections occur
- policy does not collapse always-E
- policy does not collapse always-NONE
- `force_memory` and `force_no_memory` remain causal controls
- no hidden labels / answer leakage
- no undeclared recurrent controller carrier

If the G01 controller gains trajectory-dependent recurrent/adaptive state:

- it MUST be added to `R_state`
- censused
- serialized
- fresh-process restored
- and donor/intervention-ready
before qualification.

# Architectural constraints

G01 may prospectively test a deterministic, learned, or hybrid governance
mechanism. It is **not** required to preserve the F06/F09 MLP architecture.

It may use legitimate current-process features including, if prospectively
registered:

- E retrieval similarity/confidence
- retrieval margin
- qualified S-derived context evidence
- provenance/currentness metadata already available in the state
- supersession/currentness signals already produced by earned mechanisms

It may **not** use:

- condition label
- expected answer
- fixture ID as shortcut
- future probe identity
- hidden evaluator target

Keep:

- backbone frozen
- F off
- learned F07 admission/retention off
- `P_sep` off
- S→E addressing off

# F12 guard

`F12_complete_release_freeze_allowed` = false while either of the following
remains unresolved:

- `selective_memory_use_governance`
- `history_conditioned_acquisition`

A partial-architecture packaging run may later be separately authorized. It
must not be silently substituted for the current objective of attempting the
complete v1 mechanism first.

This decision **does not authorize F12**.
