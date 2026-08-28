---
title: POM MoNe Qualification Protocol
version: 0.1
date: 2026-08-28
status: registered but not yet activated
project: POM - Persistence of Mind
mechanism_family: fast-plastic distributed neural memory
primary_reference: MoNe — arXiv:2608.17616
---

# Purpose

This protocol defines how a MoNe-style fast-weight neural memory would be tested as a **separate POM carrier family**. It does not modify canonical RESA and does not authorize compute by itself.

The question is:

> Can a completely frozen ordinary Transformer inherit a bounded fast-plastic neural-memory state across a hard process boundary, and does valid donor state causally determine later behavior and continued memory updating when all ordinary history is destroyed?

# State ontology

Use a provisional carrier symbol `F_t` rather than forcing the mechanism into RESA `E_t`, recurrent `S_t`, or slow adaptation `A_t` before qualification.

The complete system state is provisionally:

`Sigma_t = (F_t, fixed model parameters, nontrajectory runtime)`

For POM purposes, `F_t` includes **every trajectory-dependent quantity that can affect present output or subsequent memory updates**.

Candidate census items include:

- all fast-weight neural-memory matrices;
- momentum or moving-average update state;
- optimizer/adaptive-statistic state, if any;
- learning-rate/update schedules when trajectory dependent;
- update step counters if they change the rule;
- recurrent/convolution buffers used by the memory module;
- dynamic normalization statistics, if any;
- RNG state only if subsequent behavior/update depends on continuation of that trajectory-specific stream;
- any hidden cache or session object used by the memory update or read path.

If omitting a variable changes later behavior or the next memory update after restore, it belongs in `F_t`.

# Governing distinction

MoNe's published “constant-size” memory means state does not grow with context length. It does **not** imply compact state. The published architecture suggests a distributed state on the order of tens of MiB; the exact complete state size must be measured from code/checkpoint execution.

The canonical RESA 256 KiB ceiling does not apply automatically to this separate carrier family. A resource/admission ceiling must be adopted in a separate activation decision after exact census.

# Entry requirements

Before Q0 begins:

1. authoritative paper/code/checkpoint provenance is recorded;
2. license and model redistribution/use constraints are documented;
3. the exact pretrained frozen backbone is pinned by hash/revision;
4. memory-module code is pinned by commit hash;
5. hardware/runtime stack is recorded;
6. no confirmatory POM fixture outputs have been inspected for mechanism tuning;
7. a separate resource ceiling is approved.

# Q0 — Source reproduction

Reproduce at least one source-proximal MoNe result under the pinned implementation.

Required outputs:

- exact configuration;
- context length;
- memory update steps/segment size;
- read/injection layer placement;
- task score versus the closest source baseline;
- peak VRAM and runtime.

Failure here is `MONE_SOURCE_REPRO_FAIL`; do not interpret later POM results until implementation mismatch is resolved.

# Q1 — Complete state census

At a chosen accepted boundary:

1. enumerate every tensor/object potentially carrying trajectory information;
2. record logical bytes, dtype, shape, device, and serialization rule;
3. compute a domain-separated canonical state hash;
4. verify that repeated serialization of the same state is byte/logically deterministic where the mechanism permits it.

Required negative test: deliberately omit each suspected update-state class and test whether subsequent read/update behavior diverges from uninterrupted continuation.

Output: `MONE_STATE_CENSUS_PASS` only when no known trajectory-dependent carrier remains outside the registered state.

# Q2 — Hard-boundary restore equivalence

Form `F_t`, serialize it, destroy:

- historical tokens;
- ordinary KV;
- model/session objects carrying history;
- process/runtime state;
- all unregistered memory-update objects.

Launch a fresh process and restore only the declared `F_t` plus fixed model parameters/configuration.

Test both:

1. **read equivalence:** identical query produces behavior within the preregistered tolerance of uninterrupted continuation;
2. **update equivalence:** after restore, the same new segment `C` produces the same next canonical state/update within the registered tolerance.

A read-only restore is insufficient if the mechanism is supposed to keep learning.

# Q3 — Source-proximal state-only utility

Under hard reset, compare:

- valid inherited `F`;
- erased/no `F`;
- same-shape random `F` where numerically safe;
- valid wrong-donor `F`;
- matched sham serialization/restore.

Use a source-proximal long-context retrieval fixture first to establish that the state carries useful history after isolation.

# Q4 — Arbitrary one-shot binding bridge

Use a POM Binding-v2-style task where future probes are unknown during state formation.

Report:

- one-shot accuracy;
- repeated-exposure curve separately;
- multi-item binding as load increases;
- interference from unrelated subsequent segments;
- full-context ceiling;
- no-state and wrong-donor controls.

A mechanism that requires rereading/repeated optimization to reach useful recall must not be described as one-shot episodic memory.

# Q5 — Donor-lineage transplantation

Form two valid states:

`H_A -> F_A`

`H_B -> F_B`

Destroy both histories. Hold recipient input and fixed model parameters constant. Substitute valid donor states.

Require a preregistered donor-specific behavioral direction rather than generic degradation.

At minimum include:

- intact A/B;
- A recipient + `F_B`;
- B recipient + `F_A`;
- same-state sham;
- erase/random controls.

If only random corruption changes behavior, causal lineage is not established.

# Q6 — Update-continuation causality

This gate is specific to a fast-plastic mechanism.

After donor substitution, expose all recipients to the same new event `C` and compare successor states:

`(F_A, C) -> F_AC`

`(F_B, C) -> F_BC`

The first question is mechanical: does restored state reproduce the correct update rule?

The stronger later question is whether different inherited `F` causes the same `C` to be encoded differently in a preregistered useful direction. This is analogous to POM Acquisition-v1 but should not be claimed without the crossed `C/C0`, write-freeze, restore, and mediation controls.

# Q7 — Revision, contamination, and capacity

If Q3-Q6 qualify, evaluate:

- conflicting updates;
- stale versus current information;
- unrelated distractor segments;
- memory traps where relevant memory can hurt reasoning;
- state saturation/load;
- retention after additional domains/episodes;
- selective forgetting/rollback if the mechanism supports it.

Because distributed fast-weight state is not explicitly slot-addressable, interventions should target meaningful module/layer/head/update-state partitions only when the architecture provides a defensible mapping. Do not invent post-hoc “episodes” in a distributed matrix without evidence that those components correspond to isolated memories.

# POM interpretation classes

- `MONE_NO_CARRIER`: hard-reset state-only utility fails.
- `MONE_CARRIER_ONLY`: state survives and is useful, but arbitrary binding/donor specificity does not qualify.
- `MONE_BINDING_CARRIER`: state supports arbitrary binding under hard reset.
- `MONE_LINEAGE_PASS`: valid donor state transfers preregistered lineage-specific behavior.
- `MONE_UPDATE_CONTINUITY_PASS`: fresh-process restore reproduces subsequent memory updating.
- `MONE_ACQUISITION_PASS`: strengthened history-conditioned acquisition qualifies under crossed and mediation controls.

None of these imply consciousness, personal identity, or welfare status.

# Comparison with RESA

A fair later comparison should separate at least:

- persistent bytes;
- active trainable/update parameters;
- compute per accepted write;
- compute per read/query;
- one-shot binding;
- multi-binding interference;
- revision locality;
- donor-state causal specificity;
- exact restore/update continuation;
- naturalistic memory utility.

RESA and MoNe should not be matched by pretending a 256 KiB explicit slot bank and a tens-of-MiB distributed fast-weight state are equivalent. The comparison should expose the trade-off directly.

# Activation rule

This protocol is **registered but inactive**. Execution requires a new decision record specifying:

- pinned code/checkpoint;
- exact state census plan;
- hardware;
- accelerator-hour and dollar ceilings;
- development/confirmatory data firewall;
- which Q gates are authorized in the first run.

