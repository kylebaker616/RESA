---
title: Integrated Memory Chassis Parallel Track
id: DR-2026-08-28-RESA-FULL-001
version: 0.1
date: 2026-08-28
project: POM - Persistence of Mind
status: accepted for exploratory engineering
---

# Decision

Authorize a **parallel exploratory engineering track** named **RESA-Full / Integrated Memory Chassis (IMC)** whose objective is to build the strongest current fast-memory architecture from the start, while retaining POM-compatible state accounting, hard-reset semantics, observability, and intervention hooks.

This decision does **not** replace or supersede canonical RESA v0.1.6 or the canonical R00-R15 evidence-generating ladder.

# Why this track exists

Canonical RESA is optimized for causal identification: introduce one capability at a time so success/failure can be attributed cleanly. That can understate the engineering possibility that memory subsystems only become useful after co-adaptation. The integrated track therefore separates two questions:

- **Canonical RESA:** what minimal bounded inherited state property is causally sufficient?
- **RESA-Full:** what interacting fast-memory system can be made functionally useful as quickly as possible?

The full chassis is implemented early, but capability modules are activated progressively. This avoids rebuilding the codebase while still preventing uncontrolled monolithic optimization.

# Authorized v1 architecture

The v1 chassis may contain:

- `E`: sparse, dynamic episodic K/V memory;
- `Cpsi`: learned boundary consolidation/commit;
- `S`: compact recurrent context/access state;
- `R`: memory-governance policy with explicit null-memory option, trust, and later admission/retention;
- `F`: optional MoNe-like fast-plastic distributed neural memory, activated only after a complete carrier census;
- transient `W` and write proposal `P`, which never cross accepted boundaries;
- an explicit cold-archive interface stub, disabled for POM latent-state tests.

Slow plastic `A_t` is **not authorized in v1** and remains a separately governed later mechanism class.

# Non-negotiable integrity rules

1. Backbone parameters remain frozen in v1.
2. Ordinary tokens/KV/session state do not cross accepted transitions.
3. Every active trajectory-dependent variable that affects future behavior or memory updating is part of the canonical state census.
4. F fast weights, momentum/update accumulators, counters, and buffers must be serialized if required for identical continuation.
5. R/controller hidden state must be serialized if it is trajectory-dependent.
6. All full-track tuning uses development and engineering-holdout material only. Canonical confirmatory fixtures remain sealed.
7. Development performance is exploratory until a later architecture freeze and preregistration.
8. Every major pathway is runtime-bypassable and intervention-ready.
9. Complexity is not preserved for novelty: a module that adds no robust capability is disabled in the release candidate.
10. No consciousness/identity claim follows from functional memory success.

# Compute authorization

- Soft mandatory review at **$100 cumulative rental spend**.
- Hard stop at **$200 cumulative rental spend** without a new explicit user approval/decision record.
- Provisional accelerator-hour ceilings are secondary and are recalibrated in F00 from actual provider rate and measured throughput.
- F/MoNe work may not consume the majority of the budget before E/C/S/governance have a stable working checkpoint.

# Evidence boundary

A strong exploratory causal result from RESA-Full may motivate a new confirmatory POM study, but must not be retroactively called preregistered. Before confirmatory use, freeze architecture/configuration, create a new decision record, define sample sizes/thresholds/interventions, and run on sealed material.

# Governing artifacts

- `POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` SHA-256 `ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31`
- `POM_Memory_Lifecycle_Benchmark_v0.1.2` SHA-256 `575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041`
- `POM_MoNe_POM_Qualification_Protocol_v0.1` SHA-256 `b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146`
- `POM_Core_Continuity_Architecture_v0.3.1` SHA-256 `4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5`
- `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`
- `POM_RESA_Full_Cursor_Implementation_Prompts_v0.1.0`
