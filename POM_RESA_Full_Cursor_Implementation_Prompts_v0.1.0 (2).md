---
title: POM RESA-Full Cursor Implementation Prompt Playbook
version: 0.1.0
date: 2026-08-28
project: POM - Persistence of Mind
scope: RESA-Full Integrated Memory Chassis exploratory engineering track
---

# POM RESA-Full Cursor Implementation Prompt Playbook

This is a gated sequence for the **parallel integrated-memory engineering track**. It does not replace canonical RESA R00-R15.

Use exactly one prompt at a time. After Cursor finishes, paste the generated milestone report into the POM chat for review. Do not issue the next prompt until the report has been reviewed.

## Expected governing documents in the repository

- `docs/POM_Core_Continuity_Architecture_v0.3.1.docx` or a text/markdown copy with identical source hash recorded
- `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx`
- `docs/POM_Memory_Lifecycle_Benchmark_v0.1.2.md`
- `docs/POM_MoNe_POM_Qualification_Protocol_v0.1.md`
- `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx` or an authoritative text export
- `docs/DR-2026-08-28-RESA-FULL-001_Integrated_Memory_Chassis_Track.md`
- `docs/POM_RESA_Full_Milestone_Report_Template_v0.1.0.md`

If these sources are absent or disagree materially, STOP and report BLOCKED. Do not reconstruct missing requirements from memory.

## Global operating rules

- Work only on branch/worktree `resa-full/integrated-v0.1` (or the exact reviewed equivalent recorded in F00). Never overwrite canonical RESA branches/results.
- Base decoder is frozen in v1. Tests must detect any backbone gradient/update.
- Scientific/hard-reset paths do not carry ordinary prior tokens, KV cache, generated history, Python/session objects, or hidden labels across accepted boundaries.
- Persistent state is typed and explicit. If an active variable changes future outputs or future memory updates, serialize/census it or prove it resets.
- All modules are implemented behind feature flags. No silent fallback. Invalid config combinations fail closed.
- All architecture tuning uses development/engineering-holdout data only. Canonical confirmatory fixtures are inaccessible to normal commands.
- Preserve raw evidence with SHA-256 manifests. Do not commit model caches, large tensor dumps, provider-private data, or large checkpoints to ordinary Git.
- Use typed code, deterministic configs, focused modules, docstrings, and unit/integration tests.
- Required quality gates on every code-changing prompt: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`, `uv run pytest -q` (adapt only if the existing repository uses an equivalent documented toolchain; record the exact commands).
- Do not optimize kernels before correctness. Reference PyTorch path first. Performance optimizations require profiler evidence and regression tests.
- Every active pathway must support bypass/freeze/intervention where specified by the roadmap.
- Every prompt ends with a milestone report under `docs/progress/resa_full/` using the companion template. Final Cursor response must contain only that report.
- Do not implement the next prompt in the same run.

## Git handoff discipline

PASS uses two commits:
1. Commit in-scope implementation/config/release-safe evidence **excluding** milestone report.
2. Generate report referencing that immutable implementation/evidence commit; commit only the report separately.

For PARTIAL/BLOCKED/FAIL/INVALID, do not commit incomplete scientific implementation as if it passed. Preserve failure manifests/reports and leave unfinished work explicitly reported.

## Sequence

| Prompt | Work package | Outcome |
|---|---|---|
| P-F00 | F00 | Track bootstrap / environment / firewall / resource baseline |
| P-F01 | F01 | Complete integrated chassis interfaces + state substrate |
| P-F02 | F02 | Oracle reader SELECTIVE_PASS + hard reset + telemetry/interventions |
| P-F03 | F03 | Functional one-shot episodic E |
| P-F04 | F04 | Cpsi revision/consolidation |
| P-F05 | F05 | Context/access S + SQualification |
| P-F06 | F06 | Memory governance R + NULL/trust/context validity |
| P-F07 | F07 | Admission/retention under capacity pressure |
| P-F08 | F08 | MoNe-like F fast-plastic carrier |
| P-F09 | F09 | Joint NONE/E/F/BOTH arbitration and staged co-adaptation |
| P-F10 | F10 | Full lifecycle stress + failure localization |
| P-F11 | F11 | POM causal autopsy + history-conditioned acquisition |
| P-F12 | F12 | Naturalistic generalization + release-candidate freeze |
| P-F13 | F13 | Optional scale/backbone replication; separate authorization |


---

## P-F00 - Bootstrap the integrated track

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F00 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
No RESA-Full implementation result has been used to choose settings. Governing docs are present. Initial cumulative spend is below $25.

OBJECTIVE
Create an isolated, reproducible engineering baseline with a measured resource model.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Create/verify branch or worktree `resa-full/integrated-v0.1`; create `artifacts/resa_full`, `docs/progress/resa_full`, `docs/evidence/resa_full` namespaces.
2. Hash the governing source documents and write `docs/resa_full/RESA_FULL_BASELINE.md` stating track separation, base-model candidates, frozen-backbone rule, no-KV boundary, and $100/$200 budget gates.
3. Pin environment and write machine-readable doctor output with Python/PyTorch/Transformers/CUDA/GPU/provider/rate/disk/CPU/RAM.
4. Implement a base-backbone freeze test and scientific-path `use_cache=False` test before any memory code is trained.
5. Create dev, engineering-holdout, and canonical-confirmatory fixture separation; ordinary full-track commands must fail to open canonical confirmatory material.
6. Benchmark representative frozen forward plus sidecar-gradient path on the default 0.6B-class model; report throughput, VRAM, and effective $/hour.
7. Create resource ledger and stage-budget calculator.

REQUIRED VERIFICATION
- Clean-shell environment recreation succeeds.
- Backbone freeze test catches an intentionally unfrozen parameter in a negative test.
- Confirmatory firewall negative test fails when a dev command attempts access.
- Resource ledger correctly enforces $25 Stage A and $100/$200 cumulative review/stop points.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `docs/resa_full/RESA_FULL_BASELINE.md`
- `environment/resa_full_doctor.json`
- `environment lockfile`
- `configs/resa_full/resource_baseline.yaml`
- `artifacts/resa_full/F00/manifest.json`
- `docs/progress/resa_full/p_f00_report.md`

STOP / PASS RULE
PASS only when provenance, environment, firewall, freeze guards, and measured resource baseline are reproducible. BLOCK if source docs are missing or the model cannot fit the minimal sidecar-gradient benchmark.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `chore(resa-full): establish integrated track baseline`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F00): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F01 - Build the complete integrated memory chassis

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F01 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F00 PASS.

OBJECTIVE
Implement the final-ish module topology and complete canonical state substrate once, with all capability modules initially disabled.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Create package layout from Roadmap section 4.
2. Implement typed `IntegratedMemoryState` with optional E/S/F/R_state, version, lineage hash metadata, deterministic safetensors+JSON serialization, domain-separated hashing, and byte census.
3. Implement module interfaces/classes for frozen decoder, memory interface, episodic bank, sparse router, consolidator, context state, governance, metadata, admission/retention, fast-plastic F, telemetry, and interventions. No-op variants must be explicit.
4. Implement runtime feature flags and config validation for every roadmap flag. Illegal or scientifically inconsistent combinations must fail closed.
5. Implement boundary sanitation that destroys W/P/token history/ordinary KV/session carriers while preserving only declared canonical state.
6. Implement fresh-process restore CLI for a no-op chassis and whole-state neutralize/wrong-donor/sham plumbing.
7. Add property/unit/integration tests for exact round trip, unknown-field rejection, optional-state combinations, untouched memory, frozen backbone, and hidden-carrier sanitation.

REQUIRED VERIFICATION
- All optional state combinations serialize/restore deterministically.
- A fresh process continues from only model parameters + current input + canonical snapshot.
- No-op full chassis produces identical behavior before/after save-restore within declared numeric tolerance.
- No persistent undeclared tensor/buffer is found by the census.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `src/pom_resa_full/state/*`
- `src/pom_resa_full/memory/*`
- `configs/resa_full/chassis.yaml`
- `artifacts/resa_full/F01/state_census.json`
- `artifacts/resa_full/F01/fresh_restore_report.md`
- `docs/progress/resa_full/p_f01_report.md`

STOP / PASS RULE
PASS when the complete software chassis exists behind stable interfaces and the canonical state system crosses a hard process boundary with no hidden carrier. Do not train memory yet.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): scaffold integrated memory chassis`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F01): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F02 - Qualify reader, interventions, and observability

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F02 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F01 PASS and Stage A spend remains <=$25.

OBJECTIVE
Prove the frozen decoder can selectively consume structured memory and make later failures autopsy-able.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Implement at most the three low-complexity read interfaces authorized by RESA v0.1.6 and an experimenter-only oracle payload builder that bypasses the writer.
2. Run O1 injection sensitivity, then O2 with one bank of 8 simultaneous nonce K/V bindings.
3. For each interface produce cue-by-answer selectivity, single-slot donor/sham, valid wrong/permuted bank, erased bank, same-shape random bank, and collateral-effect matrices.
4. Classify each interface as INJECTION_FAILURE, NONSELECTIVE_USE, or SELECTIVE_PASS and freeze the smallest reliable passing interface + layers/gating/parameter count.
5. Implement permanent telemetry schema from Roadmap section 5 and runtime intervention hooks for force-no-memory, freeze E/S/F, pre-event restore, whole/component/slot swaps.
6. Run KeyGeometry-v1 on dev-only cues at the chosen tap; do not add P_sep unless the preregistered geometry-failure criterion is met.
7. Recalibrate Stage B cost from measured throughput and write accepted forecast.

REQUIRED VERIFICATION
- At least one interface returns SELECTIVE_PASS.
- Single-slot substitution changes the targeted oracle binding while unrelated bindings remain within tolerance.
- Oracle reader behavior survives fresh-process restore of canonical E.
- Telemetry records state/read/write/boundary fields and interventions have deterministic IDs.
- Pattern-separation module remains disabled unless the registered geometry gate fails.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `artifacts/resa_full/F02/oracle_selectivity.csv`
- `artifacts/resa_full/F02/slot_swap_matrix.csv`
- `artifacts/resa_full/F02/key_geometry.json`
- `configs/resa_full/frozen_reader.yaml`
- `docs/resa_full/RESA_FULL_RESOURCE_FORECAST.md`
- `docs/progress/resa_full/p_f02_report.md`

STOP / PASS RULE
PASS requires SELECTIVE_PASS, complete telemetry/intervention plumbing, and accepted Stage B forecast. If no reader passes, STOP the integrated track at the interface failure rather than training writers.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): qualify selective memory reader and telemetry`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F02): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F03 - Make episodic E function

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F03 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F02 PASS. Reader config is frozen. Cumulative spend <=$60.

OBJECTIVE
Train the first real persistent capability: sparse, one-shot, selectively addressable episodic memory after hard resets.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Activate E only. Force S/F OFF, R to trivial always-use, admission always-write, retention no-op, Cpsi Fixed Raw Commit.
2. Implement integrated-track sparse routed K/V writer using independent slot scores + Top-K selection, with router-collapse diagnostics. Keep a simple GMem-like matched comparator.
3. Train on 1/2/4/8/16/32 nonce bindings, distractors, partial cues, delayed probes, and similar-key interference. Every persistence training episode must include the logical hard boundary.
4. Enforce and test byte-identical untouched slots. Log interference per write, slot occupancy/churn, routing entropy, and key geometry.
5. If forward writer fails despite qualified reader: run geometry recheck; if adequate, run DirectEOpt-v1 optimizing only E with reader/backbone frozen. Do not promote DirectEOpt into the main path.
6. Produce held-out engineering evaluation with no-state, random/erased, wrong-valid donor, full-context ceiling, sparse-E, and GMem-like comparator.

REQUIRED VERIFICATION
- One-shot held-out binding materially exceeds nulls after hard reset.
- Multiple simultaneous bindings are cue-selective; targeted slot donor swap has localized effect.
- Untouched-slot checks pass across training/eval.
- Router does not collapse to a tiny fixed subset without explicit evidence that this is optimal.
- If DirectEOpt is used, report whether useful E exists even when amortized writer fails.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/phase_e.yaml`
- `artifacts/resa_full/F03/training_curves.json`
- `artifacts/resa_full/F03/heldout_binding.csv`
- `artifacts/resa_full/F03/interference_per_write.csv`
- `artifacts/resa_full/F03/comparator_summary.md`
- `docs/progress/resa_full/p_f03_report.md`

STOP / PASS RULE
PASS when E provides reproducible one-shot state-only memory on held-out engineering fixtures and survives selective intervention. If not, stop with localized reader/geometry/writer/optimization/capacity failure.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): train sparse episodic memory`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F03): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F04 - Add learned boundary consolidation

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F04 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F03 PASS with a saved E-only checkpoint.

OBJECTIVE
Improve revision/conflict handling without hiding whether consolidation helped.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Activate Cpsi and preserve the F03 reader/E/router configuration. Initialize near raw commit where practical.
2. Train revision, conflicting episode, exception, delayed correction, and partial-cue update curricula.
3. Implement same-checkpoint Cpsi->Fixed Raw Commit lesion and separately trained raw-commit baseline.
4. Assert untouched slots remain byte-identical unless the registered touched-set includes them.
5. Preserve source/provenance metadata in research mode; no destructive deletion of old episode evidence solely because a consolidated abstraction exists.
6. Run basic-binding regression suite from F03 after every candidate checkpoint.

REQUIRED VERIFICATION
- Cpsi improves predeclared revision/update metric versus matched raw commit or is disabled.
- Same-checkpoint lesion demonstrates actual use if Cpsi remains active.
- F03 one-shot/selective retrieval does not regress beyond tolerance.
- No unexplained global slot rewrite.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/phase_c.yaml`
- `artifacts/resa_full/F04/revision_results.csv`
- `artifacts/resa_full/F04/cpsi_lesion.csv`
- `artifacts/resa_full/F04/raw_commit_baseline.csv`
- `docs/progress/resa_full/p_f04_report.md`

STOP / PASS RULE
PASS only if Cpsi earns its place; otherwise preserve the E-only checkpoint and keep Cpsi disabled in later phases.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): add boundary consolidation`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F04): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F05 - Add and qualify contextual state S

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F05 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F04 reviewed; stable E checkpoint exists. Stage C authorized up to $100 review point.

OBJECTIVE
Add a compact recurrent state for context/access and prove it has a nonredundant causal role.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Implement small GDN2-style S behind enable_S. Initially freeze E/C reader/writer and train only S interface/operator on context/schema tasks.
2. Keep exact factual binding targets assigned to E; construct ambiguous/context-dependent tasks where S should alter access/interpretation rather than memorize the answer directly.
3. Run SQualification: geometry/effective-rank diagnostics, deployed S readout discrimination, and valid S_A/S_B donor substitution with E/current input fixed.
4. Record S_GEOMETRY_WARNING separately from functional/causal qualification.
5. Only after SQUAL_PASS allow S to condition E allocation/read context. Keep a full S-off checkpoint.

REQUIRED VERIFICATION
- S deployed readout discriminates held-out context conditions.
- Valid S donor substitution produces preregistered context/access effect with E/input fixed.
- S does not simply duplicate the exact E target on the controlled task.
- Full E-only regressions remain within tolerance.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/phase_s.yaml`
- `artifacts/resa_full/F05/s_geometry.json`
- `artifacts/resa_full/F05/s_readout.csv`
- `artifacts/resa_full/F05/s_donor_swap.csv`
- `docs/progress/resa_full/p_f05_report.md`

STOP / PASS RULE
PASS requires SQUAL_PASS. If S is causally inert, leave S disabled and continue the engineering track without it rather than forcing complexity.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): add qualified context state`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F05): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F06 - Add memory governance, trust, and NULL retrieval

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F06 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F05 reviewed. Best E/C/S configuration identified. Cumulative spend <=$100 unless user-approved continuation.

OBJECTIVE
Teach the system when memory should not be used and separate content relevance from contextual utility.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Implement R first as a stateless policy using current hidden state, S if qualified, candidate memory scores, and non-leaking metadata.
2. Output source choice NONE/E (F not active yet), trust/use strength, and injection strength over the already-qualified injection set.
3. Add MemoryTrap-v1, irrelevant-memory, stale/superseded, and conflicting-context development curricula plus ordinary memory fixtures.
4. Calibrate explicit NULL/no-memory action; compare against always-on retrieval and random/static gating.
5. If persistent online controller state is introduced, STOP and add R_state to canonical schema/census before continuing.
6. Run same-checkpoint force-memory and force-no-memory ablations.

REQUIRED VERIFICATION
- R preserves ordinary memory utility while reducing harm on trap/irrelevant/stale fixtures.
- NULL action is not collapsed to always-on or always-off.
- No hidden answer/condition label is available to R.
- Any persistent R_state is fully serialized/restored.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/phase_governance.yaml`
- `artifacts/resa_full/F06/memory_trap.csv`
- `artifacts/resa_full/F06/null_calibration.json`
- `artifacts/resa_full/F06/gating_ablations.csv`
- `docs/progress/resa_full/p_f06_report.md`

STOP / PASS RULE
PASS when conditional memory use improves the composite utility metric. If not, use the simpler always-on reader for later phases and report the limitation.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): add memory governance policy`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F06): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F07 - Add admission and retention under capacity pressure

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F07 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F06 reviewed; one-shot memory and reader remain functional.

OBJECTIVE
Make finite memory choose what to store/retain rather than corrupting silently under saturation.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Activate admission/retention only on capacity-pressure curricula; no-pressure behavior remains regression-tested.
2. Implement baselines always-write, FIFO, recency, weakest, random, and learned policy under matched state bytes/write budget.
3. Use event mixtures: valuable rare, surprising noise, repeated evidence, conflicting episode, delayed-important, rules/constraints, provenance references.
4. Report write rate, false retention/eviction, retention curves, delayed utility, useful information per persistent byte/write, and typed-retention results.
5. Prevent future-probe leakage into admission targets. If using delayed utility labels, generate them only from legitimately later outcomes in the training episode.

REQUIRED VERIFICATION
- Learned policy beats at least one strong simple baseline under matched capacity without degrading no-pressure one-shot memory.
- No evidence that policy is simply retaining by target label or fixture identity.
- Capacity saturation is explicit and bounded; no hidden external store grows.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/phase_retention.yaml`
- `artifacts/resa_full/F07/retention_curves.csv`
- `artifacts/resa_full/F07/write_rate.csv`
- `artifacts/resa_full/F07/baselines.csv`
- `docs/progress/resa_full/p_f07_report.md`

STOP / PASS RULE
PASS if learned admission/retention improves utility under pressure. Otherwise keep the best simple deterministic policy and proceed; do not preserve a learned controller just for architectural completeness.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): add admission and retention`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F07): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F08 - Add MoNe-like fast-plastic memory F

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F08 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F07 reviewed; E/C and optional S/R are stable. Stage D authorized and cumulative spend < $150.

OBJECTIVE
Implement and qualify a distributed fast-plastic carrier as a complementary memory lane.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Read the governing MoNe-POM protocol before coding F. Implement the smallest practical MoNe-like fast-weight module around the frozen decoder; keep it behind enable_F.
2. Enumerate every fast weight, momentum/update accumulator, step counter, buffer, and stochastic state that can alter future F read/update. Add all required trajectory-dependent fields to canonical F.
3. Qualify F alone first: form F from history, hard process reset, restore only F plus model/current input, reproduce read behavior and subsequent update behavior.
4. Compare E-only vs F-only on discrete one-shot bindings, diffuse long-context retrieval, and multi-query reuse. Report state bytes and update/read latency.
5. Run valid complete-F donor swap and neutral/random controls. Do not claim episode-level addressability unless specifically demonstrated.
6. If F state or cost exceeds the track budget with no complementary gain, stop F work and keep it disabled.

REQUIRED VERIFICATION
- Complete F carrier census passes and fresh-process continuation is reproducible.
- F provides measurable state-only utility on its qualified tasks.
- No hidden optimizer/momentum state remains outside the snapshot.
- Cost/state bytes are reported and cumulative spend stays < $150.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/phase_f.yaml`
- `artifacts/resa_full/F08/f_state_census.json`
- `artifacts/resa_full/F08/f_restore_report.md`
- `artifacts/resa_full/F08/e_vs_f.csv`
- `artifacts/resa_full/F08/f_donor_swap.csv`
- `docs/progress/resa_full/p_f08_report.md`

STOP / PASS RULE
PASS if F is a valid POM-compatible carrier and adds complementary utility. If F does not add value or cannot be completely censused, disable it and preserve the E/S/R release path.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): add fast-plastic memory lane`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F08): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F09 - Joint arbitration and limited co-adaptation

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F09 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F08 reviewed; at least one stable simpler checkpoint exists.

OBJECTIVE
Allow working memory subsystems to co-adapt without losing the ability to identify unnecessary components.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Implement R source arbitration over NONE/E/F/BOTH (exclude F if F08 did not pass).
2. Use staged unfreezing: controller only -> selected sidecar read/write projections -> optional limited joint sidecar tuning. Backbone remains frozen.
3. Checkpoint and retain E-only, best pre-F, F-only, and integrated candidates.
4. Run same-checkpoint feature ablations and regression suite each eval interval. Detect router collapse, trust collapse, slot churn, F overwrite, and S causal-loss regressions.
5. Choose release-candidate active modules by held-out composite capability, not architecture completeness.

REQUIRED VERIFICATION
- Integrated checkpoint beats the best simpler checkpoint on predeclared composite held-out engineering metric OR unnecessary module(s) are disabled.
- All active modules survive same-checkpoint ablation usefulness test or have a clear complementary role.
- No backbone update and no canonical-state incompleteness.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/phase_joint.yaml`
- `artifacts/resa_full/F09/checkpoint_comparison.csv`
- `artifacts/resa_full/F09/feature_ablations.csv`
- `artifacts/resa_full/F09/joint_training_curves.json`
- `docs/progress/resa_full/p_f09_report.md`

STOP / PASS RULE
PASS when a stable best configuration is selected and every active module earns its place. Simpler is a valid win.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `feat(resa-full): train integrated memory arbitration`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F09): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F10 - Run full lifecycle stress and localize failures

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F10 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F09 PASS. Cumulative spend below $200 hard stop.

OBJECTIVE
Assess whether the best integrated configuration behaves like a functional memory lifecycle rather than a benchmark-specific store.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Run all available Memory Lifecycle Benchmark v0.1.2 development/engineering-holdout suites relevant to active modules.
2. Sweep binding load, delay, distractor density, capacity pressure, conflict/revision rate, stale-memory rate, and MemoryTrap cases.
3. Report final task performance plus interference per write, edit locality, false-memory retrieval, null calibration, write/retention rates, normalized retention, bytes, latency, and cost.
4. For each significant failure run the dependency-tree diagnostic and label the first failing component; no “unknown” without at least the prescribed autopsy attempts.
5. Create best-config and best-simple-config comparison.

REQUIRED VERIFICATION
- No critical memory failure remains unlocalized.
- Hard-reset canary and oracle-reader canary remain passing.
- Integrated system retains one-shot/revision capability while operating under lifecycle stress within its stated scope.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `artifacts/resa_full/F10/lifecycle_summary.csv`
- `artifacts/resa_full/F10/failure_localization.json`
- `artifacts/resa_full/F10/resource_efficiency.csv`
- `docs/evidence/resa_full/F10_lifecycle_note.md`
- `docs/progress/resa_full/p_f10_report.md`

STOP / PASS RULE
PASS when there is a stable functional scope with localized limitations. Do not spend past $200 without explicit approval.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `test(resa-full): run integrated memory lifecycle stress`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F10): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F11 - Run POM causal autopsy and Acquisition-v1

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F11 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F10 PASS and full active state is serializable. This remains exploratory unless a separate preregistration has already been created.

OBJECTIVE
Test whether the working memory system has the stronger causal property that inherited organization changes future acquisition.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Run exact restore, erasure/neutral, wrong-valid donor, sham, and component swaps across every active state class E/S/F/R_state.
2. Run strengthened history x common-event Acquisition-v1 with C and C0; compute the incremental C effect under two inherited histories.
3. Run write-freeze during C, exact pre-C state restore after C, and targeted E slot/component mediation where feasible.
4. Hold backbone, current input, explicit archive, and non-donor state classes fixed in component-swap tests.
5. Record state transition deltas/hashes and behavioral outcomes. Distinguish “old state changes current answer” from “old state changes how C is persistently encoded.”

REQUIRED VERIFICATION
- Fresh-process donor effects are reproducible and sham-safe for any claimed active state class.
- Acquisition interaction is not explainable by pre-C baseline difference alone.
- Write-freeze/pre-C restore removes the new C-dependent effect if history-conditioned acquisition is claimed.
- No future-probe leakage.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `artifacts/resa_full/F11/donor_matrix.csv`
- `artifacts/resa_full/F11/acquisition_interaction.csv`
- `artifacts/resa_full/F11/mediation_controls.csv`
- `docs/evidence/resa_full/F11_causal_note.md`
- `docs/progress/resa_full/p_f11_report.md`

STOP / PASS RULE
Engineering PASS requires a reproducible causal inherited-state effect; the stronger Acquisition claim requires the mediation controls. If Acquisition fails, report ordinary memory success separately and do not overclaim path-dependent learning.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `experiment(resa-full): run causal state autopsy`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F11): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F12 - Naturalistic generalization and release-candidate freeze

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F12 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
P-F10 PASS; F11 reviewed. Remaining spend within $200.

OBJECTIVE
Create a reproducible functional-memory release candidate and accurately bound its claims.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Run held-out naturalistic/source-proximal memory tasks under the same hard-reset semantics with no-state, explicit-record, state-only, and full-context/oracle ceiling conditions where feasible.
2. Freeze best active configuration, feature flags, model/tokenizer revision, state schema, sidecar checkpoint hashes, training recipe, and resource ledger.
3. Generate active-module ablation summary and remove/disable modules that do not add robust value.
4. Create reproduction script from clean environment, example save/kill/restore demo, state-byte/cost/latency table, lifecycle report, and limitations.
5. Create a `CONFIRMATORY_NEXT_STEPS.md` that states exactly what must be frozen/preregistered before any future canonical POM confirmatory run; do not use sealed fixtures here.

REQUIRED VERIFICATION
- Release candidate reproduces from clean environment.
- Naturalistic state-only memory materially exceeds no-state and reports retention fraction relative to full-context ceiling where appropriate.
- All active state classes restore completely and are justified by ablation/capability evidence.
- Total rental spend <=$200 unless explicit approval exists.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `configs/resa_full/release_candidate.yaml`
- `artifacts/resa_full/F12/naturalistic_results.csv`
- `artifacts/resa_full/F12/release_manifest.json`
- `docs/resa_full/RESA_FULL_LIMITATIONS.md`
- `docs/resa_full/CONFIRMATORY_NEXT_STEPS.md`
- `docs/progress/resa_full/p_f12_report.md`

STOP / PASS RULE
PASS when the system is functionally useful within a declared scope, reproducible, state-complete, and honestly bounded. This completes the initial integrated track.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `release(resa-full): freeze integrated memory candidate`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F12): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```

---

## P-F13 - Optional scale/backbone replication

Copy the entire block below into Cursor Agent.

```text
You are implementing P-F13 for the POM RESA-Full Integrated Memory Chassis exploratory engineering track.

ENTRY GATE
Explicit user approval/decision record after F12. This prompt is not authorized by the initial $200 ceiling.

OBJECTIVE
Test whether the frozen design transfers to a larger or different decoder without reopening architecture search.

BEFORE EDITING
- Read all governing documents listed in the playbook and the latest reviewed prior milestone report.
- Run `git status --short`; do not discard unrelated user changes.
- Verify you are on the reviewed RESA-Full branch/worktree.
- Restate the active resource ceiling internally and fail closed if this prompt would cross it without authorization.

IMPLEMENTATION / EXECUTION TASKS
1. Freeze architecture and active module set from F12.
2. Choose predeclared 1.7B-class or second decoder family and rerun reader qualification if interface geometry requires it.
3. Retrain only authorized sidecar parameters; no new memory component.
4. Compare capability per persistent byte, per write, per FLOP, and wall-clock cost with the F12 backbone.
5. Repeat key causal canaries and naturalistic evaluation.

REQUIRED VERIFICATION
- No hidden architecture changes.
- All state-census and hard-reset invariants pass.
- Report whether design transfers, not merely whether larger model is better.
- Run all repository quality gates required by the playbook.
- Record exact commands, exit codes, device/model/dtype, artifacts, state bytes, wall time, accelerator time, and charged cost where applicable.

REQUIRED ARTIFACTS
- `artifacts/resa_full/F13/scale_comparison.csv`
- `artifacts/resa_full/F13/causal_canaries.csv`
- `docs/evidence/resa_full/F13_replication_note.md`
- `docs/progress/resa_full/p_f13_report.md`

STOP / PASS RULE
PASS/FAIL is informative. Do not continue to additional backbones without another explicit authorization.
Do not implement the next work package. If the gate is not satisfied, report PARTIAL/BLOCKED/FAIL/INVALID and localize the first failing dependency instead of broad tuning.

GIT HANDOFF
- Suggested implementation/evidence commit: `experiment(resa-full): replicate integrated memory design`
- Exclude the milestone report from that first commit.
- After the implementation/evidence commit exists, generate the milestone report with its exact hash and commit only the report as `docs(P-F13): record milestone report`.

FINAL CURSOR RESPONSE
Return only the exact contents of the milestone report.
```
