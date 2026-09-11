---
title: Crash-Safe C320 Construction Checkpointing for G01-D01F4-RI04-D06-R01 — Infrastructure Resilience Only
id: DR-2026-09-09-RESA-FULL-030
version: 0.1
date: 2026-09-09
project: POM - Persistence of Mind
status: infrastructure-resilience amendment to already-registered G01-D01F4-RI04-D06-R01 / DR-028; does not change scientific thresholds, hypotheses, datasets, objective, M, norm ceiling, stopping rule, or confirmation procedure; does not rewrite sealed D06, D05, DR-028, or DR-029
---

# Decision

Allocate **DR-2026-09-09-RESA-FULL-030** as the next collision-free RESA-FULL
decision-record identifier after inspecting occupied identifiers through
DR-029:

- DR-014 through DR-027 — as inspected by D06-R01
- DR-028 — scientific independent confirmation of frozen OBJ0-C320
- DR-029 — first infrastructure recovery after account-balance termination

Identifier **030** is the next collision-free RESA-FULL ID. DR-029 was **not**
free. This record does **not** reuse or rewrite DR-014 through DR-029.

This is **not** a new scientific package. Durable construction checkpointing
is experimental orchestration infrastructure only.

It does **not** alter:

- the RESA mechanism
- the state representation
- the training objective
- the scientific sample
- the confirmation procedure
- the POM inherited-state accounting

Checkpoint files are experimental artifacts. They are **not** part of the
claimed POM inherited state. They must never be included in the RESA
persistent-state budget or restored during the eventual POM fresh-process
memory test. They exist only so this expensive experiment can survive
infrastructure failures. The mechanism under test remains one final M=1
state produced by the registered construction, not an optimizer checkpoint,
RunPod state, or training history.

# Cause of this amendment

Two involuntary infrastructure terminations occurred during TASK 3 C320
construction, both before confirmation exposure:

1. Original run: RunPod pod terminated due account balance exhaustion.
   Last durable log line `d06r01-factual_relation-15 A`.
2. First recovered run: RunPod connection loss. Last durable log line
   `d06r01-instruction_state-03 B` (about 103/128 states into construction).

A third construction attempt was intentionally stopped shortly after
restart solely to add crash-resilient checkpointing.

Process start: `2026-09-09T12:11:18Z`.
Process stop: `2026-09-09T12:15:27Z` (SIGTERM).
Last logged state: `d06r01-policy_rule-00 A`.
Reason: planned stop to add crash-safe infrastructure checkpointing.

# Confirmation exposure

None. `confirm_holdout_opened = false` on all three attempts. No confirmation
outcome was observed. No fixture, target, threshold, model, objective, seed,
or optimization parameter was changed.

If confirmation scoring had occurred, this amendment would stop with
`PARTIAL_CONFIRMATION_EXPOSURE_REQUIRES_REVIEW`.

# Recovery action

Checkpoint only a state that has completed exactly 320 registered optimizer
steps. Do not scientifically reuse a partially optimized state.

On infrastructure-recovery startup, for each of the 128 registered states
in original deterministic order:

- if a fully valid COMPLETE C320 checkpoint exists, load it and do not
  optimize again
- otherwise initialize from zero, run exactly 320 steps, atomically
  checkpoint, continue

A checkpoint is reused because it completed the frozen registered
computation, not because it performed well.

CONFIRM_HOLDOUT cannot open until 128/128 COMPLETE checkpoints validate.

# Scientific procedure unchanged

Exact frozen D06-R01 / DR-028 procedure remains:

- M = 1
- OBJ0 exactly as registered
- 8 STUDY probes and 4 context-agnostic probes
- lambda_kl = 1.0, lambda_pref = 0.1, lambda_agnostic = 0.25
- Adam, lr = 0.05, zero initialization
- exactly 320 optimizer steps
- norm ceiling = 1.787191
- confirmation ≥56/64 overall and ≥12/16 per family
- empirical paired permutation p < 0.01
