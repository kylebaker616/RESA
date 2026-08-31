---
title: Prospective G01 currentness metadata canonical extension
id: DR-2026-08-31-RESA-FULL-006
version: 0.1
date: 2026-08-31
project: POM - Persistence of Mind
status: registered by G01-D00; not promoted; schema not yet live
---

# Decision

Register a **minimum canonical E metadata extension** so G01 FEVG-v1 can
adjudicate currentness / supersession without treating memory strength as
staleness.

This amendment is allocated by G01-D00 after inspecting existing RESA-FULL
decision-record identifiers. It does **not** change the live `SCHEMA_VERSION`
(`0.1`) in this run. It does **not** perform promoted qualification. D01 may
implement the registered field after this freeze.

# Inspection result

Existing canonical E tensors are only:

- `E.keys`
- `E.values`
- `E.occupancy`
- `E.strength`

Existing canonical S is only `S.hidden`.

Cpsi revision is a transient `CommitReport.revision` flag. In-place overwrite
displaces old K/V from E. `ResearchProvenanceStore` is an episode sidecar: it
is not serialized with `IntegratedMemoryState`, not restored by the canonical
serializer, and not included in state hashing.

Therefore existing canonical state **cannot** support a legitimate
currentness/supersession veto. `low strength == stale` is forbidden as the
sole mechanism.

# Chosen minimum field

One trajectory-dependent tensor:

| Name | dtype | shape | empty value | logical bytes |
|---|---|---|---|---|
| `E.slot_status` | `int32` | `[n_slots]` | `0` | `4 * n_slots` |

Codes:

| Value | Name | Meaning |
|---:|---|---|
| 0 | UNKNOWN | no observed update/currentness relation |
| 1 | CURRENT | observed as the operative record for its entity |
| 2 | HISTORICAL | observed as a past-state record without claiming a live successor |
| 3 | SUPERSEDED | an observed later update replaced this record for present-state queries |

Rejected as not required for the veto, and pointer-unsafe on eviction:

- `superseded_by_slot`
- `last_update_transition`

Rejected as already present and **not** currentness:

- `E.strength`

# Prospective schema version

Live schema remains `0.1` until D01 implements the field.

Prospective schema after implementation: `0.2`.

For the G01 production pin `n_slots=32`, logical bytes added = `128`.

# Transition semantics (to be implemented with the field)

- Fresh write with no observed update relation: `UNKNOWN`.
- Observed present-state write of a new entity: `CURRENT`.
- Observed revision that keeps the old slot: old `SUPERSEDED`, new `CURRENT`.
- In-place Cpsi overwrite (old value gone): surviving slot `CURRENT`; historical
  recovery of the displaced value is not available from E. G01 historical-query
  fixtures must therefore occupy **two** slots rather than relying on overwrite.
- Unrelated write: does not change another slot's status.
- Eviction / replacement / hard reset of a slot: keys, values, occupancy,
  strength, and `slot_status` zero to `UNKNOWN`. No dangling pointer.
- Fresh-process restore: `E.slot_status` must round-trip exactly and enter
  hashing, census, and donor/sham interventions as part of E.

# Query conditioning

`SUPERSEDED` is not permanently unusable. A present-state query may veto it; a
historical query may treat it as valid evidence. Currentness adjudication is
query-conditioned.

# POM carrier accounting

The field is bounded, typed, counted in logical bytes, deterministically
serialized, exactly restored, hashed, intervention-ready, and eviction-defined.

G01 qualification must not begin until the live schema, serializer, census,
and interventions implement this registered field **or** G01 explicitly
withdraws the currentness factor.

# Non-goals

This decision does not:

- train G01;
- implement the FEVG gate;
- implement F12;
- activate F, failed F06/F09 weights, learned F07, S->E addressing, or P_sep;
- rewrite historical F00-F11 artifacts.
