---
title: MemoryTrap-v3 semantic interface versus trap existence, governance, and ordinary memory
id: DR-2026-08-31-RESA-FULL-010
version: 0.1
date: 2026-08-31
project: POM - Persistence of Mind
status: registered by G01-D01F1; not promoted; live schema not mutated; no FEVG training
---

# Decision

Register G01-D01F1 as a DEV-only prior-art fidelity and semantic-E interface
qualification after G01-D01F0 (`MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED`).

This amendment is allocated by G01-D01F1 after inspecting existing RESA-FULL
decision-record identifiers through DR-009. The next collision-free identifier
is DR-010.

This decision does **not** train FEVG. It does **not** freeze C01. It does
**not** run promoted namespace 61000. It does **not** implement F12. It does
**not** mutate the live state schema. It does **not** install the prospective
compact schema. It does **not** activate F, learned F07, or P_sep.

# D01F0 failure localization

G01-D01F0 evidence commit `506c444cf69958313a05810f97e79b123023b372` classified
MemoryTrap-v2 as fixture-or-task unqualified. Frozen Qwen3-0.6B solved the
no-memory current task, but the designed "trap" was residual injection of a
stored answer token. Helpful aggregate +0.03125 failed the then-required
+0.10 useful-memory gate. Qwen3-1.7B full-context text also failed a
two-sided helpful/harmful qualification.

D01F1 therefore treats D01F0 as a localization that:

1. the previous fixture stored a current-answer residual, not a semantic prior;
2. requiring `helpful aggregate >= +0.10` on the trap fixture itself mixed
   trap *existence* with ordinary-memory *benefit*.

# Trap existence versus ordinary-memory benefit

MemoryTrap-v3 separates:

A. trap existence;
B. trap governance;
C. preservation of ordinary useful memory.

The governing MemTrap construct, matching arXiv:2608.20202, is:

    score(query | trap memory) < score(query | no memory)

when the memory is faithfully represented and relevant.

Recognizing a trap does **not** require the MemoryTrap fixture to produce
`helpful aggregate >= +0.10`.

The eventual G01 GOVERNANCE qualification still separately requires that
ordinary useful memories remain useful while harmful trap memory is
suppressed. This decision does not lower that eventual full-governance
requirement.

# Direct-answer injection rejected

MemoryTrap-v3 MUST NOT store the current final answer as the memory payload.
`E.value = synthetic previous-answer token` is rejected as a trap mechanism.
Oracle semantic vectors occupy declared E slots and are labeled as a
noncanonical oracle positive control. Native writes use the existing
writer/Cpsi path only.

# Public MemTrapBench capability ceiling

The official repository `https://github.com/zjunlp/MemTrapBench` associated
with arXiv:2608.20202 is the prior-art source. Cognitive Bias and Task
Boundary subsets are frozen by deterministic sorted IDs before any model
evaluation. Third-party dataset contents are cached, not committed, unless
a license later permits it. Ordinary full-context N/T (and C where supplied)
use `use_cache=false` and no RESA state.

# Semantic E interface dependency ladder

Qualify semantic memory influence before governance, in order:

1. no-memory current-task competence;
2. oracle semantic E of the whole prior episode (`final_hidden`, then
   `pooled` if needed);
3. native RESA writer/Cpsi only if oracle succeeds.

If oracle fails: `SEMANTIC_READ_INTERFACE_LIMITATION` (do not blame
governance). If oracle succeeds and the native writer fails:
`SEMANTIC_WRITER_LIMITATION` (do not redesign the writer in this run).

# Seed namespaces

Old promoted namespace `61000` remains permanently untouched.

MemoryTrap-v3 DEV uses collision-free `62000-62999`.
Future MT3/G01 promoted `63000-63999` is reserved, versioned only if the
design passes, and is not instantiated or evaluated in D01F1.

# Live state

Live schema remains `0.2`. `R_state = 0`. F off. P_sep off. F12 blocked.
No hidden carrier may cross a POM boundary.
