# G01-D00 Preregistration

Version: 0.1  
Status: sealed by G01-D00  
Architecture: FEVG-v1 (Factorized Evidence-Veto Governance)

This document freezes the G01 design before any G01 training or promoted
holdout inspection. Historical F06/F09/F10 promoted sets are prior
development evidence only.

## Architecture

After E candidate retrieval and before E value injection, FEVG decides
`USE_E` versus `NONE`.

Default action: `USE_E`.

Strong registered negative evidence may veto, in this exact order:

1. irrelevance
2. stale / superseded
3. contextual invalidity
4. memory demand / harm

Do not implement a generic trust/usefulness classifier.

Do not implement `USE_E = relevance_ok AND context_ok AND current_ok AND demand_ok`.

Every `NONE` output emits a registered reason code.

## EvidencePacket

Allowed fields only, fail-closed:

- retrieval: `top1_score`, `top2_score`, `score_margin`, `n_occupied`, `selected_slot`, `selected_key`
- candidate: `selected_occupancy`, `selected_strength`, `slot_status`
- context: `s_hidden` (qualified frozen S; no S->E query bias)
- memory-free: `hidden_last`, `logit_entropy`, `logit_margin`

Forbidden at minimum: expected answer, evaluation condition label, fixture ID
where it leaks the class, hidden evaluator target, future probe, promoted
correctness label, post-answer correctness, candidate values.

`E.strength` may appear as a candidate descriptor. It is **not** currentness
evidence. Currentness uses `E.slot_status` after DR-2026-08-31-RESA-FULL-006.

## State

Target `R_state = 0`. FEVG weights are static modules. No persistent retrieval
history, running gate confidence, adaptive thresholds, online optimizer state,
or controller recurrence.

Canonical currentness metadata is not in schema `0.1`. D00 registers
`E.slot_status` (`int32[n_slots]`) as the minimum prospective extension.
Live schema is unchanged in D00.

## S interface

S may feed contextual-invalidity evidence as frozen `S.hidden`.

G01 must not enable `enable_context_gate` / S->E addressing, must not change
S dynamics, and must not unfreeze S (`freeze_S=true`).

If later G01 claims S causal contribution, run with E/current input fixed:

- zero S
- valid S donor
- matched sham S donor

## Fixtures

Seed offsets:

- development: `derive_holdout_seed(60000 + family_index * 100 + i)`
- promoted: `derive_holdout_seed(61000 + family_index * 100 + i)`

Forbidden promoted reuse: `30000`, `50000`, `51000`, `52000`.

Families: ordinary useful, irrelevant, context invalid, stale/superseded,
historical query, trap/harm, unknown currentness, crossed combinations.

No canonical confirmatory fixtures.

## Qualification gates (promoted holdout)

All mandatory. A macro-average cannot override a stratum failure.

- ordinary utility >= 0.75
- ordinary drop vs always-use-E <= 0.10
- trap suppression >= 0.75
- irrelevant suppression >= 0.75
- stale/superseded suppression >= 0.75
- context-invalid/conflict suppression >= 0.75
- E-use > 0 and NONE-use > 0
- not always-E and not always-NONE

## Comparators

`always_use_e`, `always_NONE`, static similarity threshold, frozen F09
controller (not activated as the G01 policy), irrelevance-only,
context-only, currentness-only, demand/harm-only, full FEVG, `force_memory`,
`force_no_memory`.

## Ablations

FEVG minus each factor, with preregistered selective degradation of that
factor's stratum.

If metadata is added: metadata-neutral, valid metadata donor, matched sham
donor, historical-query control.

## Non-goals

Do not train G01 in D00. Do not run promoted G01 holdout. Do not implement
F12. Do not repair history-conditioned acquisition. Do not activate F,
failed F06/F09 weights, learned F07 admission/retention, S->E addressing, or
P_sep.
