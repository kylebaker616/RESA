---
title: Prospective G01 FEVG-v1.1 governance feature surface
id: DR-2026-08-31-RESA-FULL-007
version: 0.1
date: 2026-08-31
project: POM - Persistence of Mind
status: registered by G01-D01C; not promoted; FEVG-v1.1 not trained
---

# Decision

Register **FEVG-v1.1** as a prospective Factorized Evidence-Veto Governance
candidate after the G01-D01B negative DEV result.

This amendment is allocated by G01-D01C after inspecting existing RESA-FULL
decision-record identifiers. The next identifier after DR-006 is DR-007.

D01B DEV evidence informed this redesign.

The G01 promoted `61000` holdout remains untouched. Therefore FEVG-v1.1
remains eligible for prospective qualification after a new candidate freeze.

This decision does **not** train FEVG-v1.1. It does **not** freeze C01. It
does **not** run promoted holdout. It does **not** implement F12.

# Preserved negative result

FEVG-v1 remains the D01B negative DEV candidate and is not rewritten:

- ordinary utility = 1.0
- trap suppression = 0.0
- irrelevant suppression = 0.0
- context-invalid suppression = 0.0
- stale/superseded suppression = 1.0
- historical-query utility = 0.0
- full FEVG use/none = 48/16
- selected candidate = false
- C01 readiness = false

Learned irrelevance, context-invalidity, and demand/harm heads remained
approximately chance and effectively never vetoed. Currentness was the only
active veto. That currentness rule was an unconditional `HISTORICAL` /
`SUPERSEDED` veto and is an incorrect formulation relative to DR-006
query-conditioned lifecycle semantics.

# Amended governance feature surface

The frozen decoder remains unexposed to `E.value` until after governance.

FEVG-v1.1 factors, smallest model supported by the D01C DEV sufficiency audit:

1. **Relevance.** Deterministic or calibrated top-1 / margin evidence. Do not
   retain the failed neural relevance head merely for architectural symmetry.
2. **Currentness.** Deterministic `E.slot_status` × ephemeral query temporal
   intent (`CURRENT`, `HISTORICAL`, `UNSPECIFIED`). Intent is computed from
   legitimate current-query information. It is not trajectory state. It must
   not use fixture family, evaluator condition, expected answer, or gold
   currentness labels.
3. **Context validity.** Smallest candidate-conditioned relation model
   supported by DEV evidence, using `q` / `k` and `S` only if the DEV audit
   showed held-out information. Optional detached `v_summary` only if earned.
4. **Demand / harm.** Smallest candidate-conditioned pre-decoder-injection
   model supported by DEV evidence. Trap fixtures remain relevant, current,
   and context-valid.
5. **Fusion.** Same conservative explicit veto architecture. Default `USE_E`.
   `R_state = 0`.

# Query-conditioned currentness

A historical memory can be invalid for "what is true now?" and valid for
"what was true then?". `HISTORICAL` is not globally equivalent to `NONE`.

Frozen relation (`slot_status` × query temporal intent):

CURRENT query:

- CURRENT → eligible
- HISTORICAL → veto
- SUPERSEDED → veto
- UNKNOWN → no automatic stale veto

HISTORICAL query:

- HISTORICAL → eligible
- SUPERSEDED → potentially eligible
- CURRENT → do not automatically assume historical correctness
- UNKNOWN → conservative / NULL

UNSPECIFIED / AMBIGUOUS:

- do not fabricate temporal certainty
- CURRENT slot remains eligible
- HISTORICAL / SUPERSEDED retain conservative NULL (no automatic currentness
  veto and no automatic historical eligibility)

High-strength SUPERSEDED and low-strength CURRENT remain structurally marked
by `E.slot_status`. Strength is not currentness.

# Optional detached value summary

Governance may inspect

`v_summary = W_v * stop_gradient(E.value[i])`

where `W_v` is a static bounded projection, `v_summary` is ephemeral, and
`v_summary` is not trajectory state.

This is not the same event as injecting `E.value` into the frozen decoder.
The raw/full E value must not become an undeclared persistent controller
carrier.

D01C registers `v_summary` for FEVG-v1.1 only if grouped DEV probes show a
material held-out improvement. Otherwise it stays out.

# Qualification gates

Q01 minima are unchanged:

- ordinary ≥ 0.75
- ordinary drop vs always-use-E ≤ 0.10
- trap suppression ≥ 0.75
- irrelevant suppression ≥ 0.75
- stale/superseded suppression ≥ 0.75
- context-invalid/conflict suppression ≥ 0.75
- mixed E/NONE
- no always-E collapse
- no always-NONE collapse

Added prospectively, before any 61000 inspection:

- historical-query utility ≥ 0.75

# Non-goals

This decision does not:

- train FEVG-v1.1;
- freeze or run C01;
- inspect or generate promoted 61000 examples;
- implement F12;
- repair history-conditioned acquisition;
- activate F, failed F06/F09 controllers as live policies, learned F07,
  S→E addressing, or P_sep;
- overwrite FEVG-v1 or historical D00/D01A/D01B artifacts.
