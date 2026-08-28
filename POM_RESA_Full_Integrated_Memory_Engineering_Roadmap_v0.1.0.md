**POM RESA-Full  
Integrated Memory Chassis  
Engineering Roadmap**

Version 0.1.0 \| 28 August 2026

*Parallel engineering track for the fastest credible path to a functional long-lived memory mechanism while preserving POM causal integrity.*

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>TRACK CLASSIFICATION<br />
</strong>Exploratory integrated-mechanism engineering. This document does not replace canonical RESA R00-R15 and does not convert development tuning into confirmatory POM evidence. The full chassis is implemented early, but subsystems are activated progressively and all causal pathways remain bypassable, serializable, and intervention-ready.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

| **Field**                 | **Value**                                                                                                                                                              |
|---------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Project                   | POM - Persistence of Mind                                                                                                                                              |
| Track                     | RESA-Full / Integrated Memory Chassis (IMC)                                                                                                                            |
| Version                   | 0.1.0                                                                                                                                                                  |
| Date                      | 28 August 2026                                                                                                                                                         |
| Status                    | Active exploratory engineering roadmap                                                                                                                                 |
| Primary objective         | Get the strongest plausible fast-memory system functioning quickly, then localize failures and ablate a working system.                                                |
| Canonical POM track       | Unchanged; governed separately by RESA v0.1.6 and canonical RESA Engineering Roadmap v0.1.0.                                                                           |
| Initial compute authority | Soft review at \$100 cumulative rental spend; hard stop at \$200 without a new decision record. GPU-hour ceilings are recalibrated from measured provider rate in F00. |
| Slow plastic A_t          | Out of scope for v1 integrated chassis; separate later track.                                                                                                          |
| Explicit cold archive     | Interface stub permitted; disabled for POM latent-state tests and not required for v1 functional completion.                                                           |

# 1. Purpose and success definition

This roadmap intentionally optimizes for a different objective than canonical RESA. Canonical RESA asks which minimal bounded state property is causally sufficient. RESA-Full asks whether the strongest research-grounded fast-memory architecture can be made functionally useful as quickly as possible while remaining auditable enough for POM intervention later.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>CORE STRATEGY<br />
</strong>Build the complete fast-memory chassis from the beginning; do not train it as a monolith from random initialization. Every subsystem exists behind a feature flag. Reader -&gt; E -&gt; Cpsi -&gt; S -&gt; governance -&gt; admission/retention -&gt; F are brought online progressively. When a subsystem fails, use the prebuilt bypasses and telemetry to identify the first broken dependency.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

A v1 functional-memory candidate is complete when it demonstrates all of the following on development and held-out engineering fixtures:

- Selective one-shot episodic formation and later retrieval after hard context destruction.

- Multi-item binding and interference resistance materially above the qualified null/homogeneous baseline.

- Selective revision with low collateral damage to unrelated memories.

- Context-sensitive use of memory, including an explicit no-memory/null action when memory is harmful or stale.

- Capacity-pressure behavior with explicit admission/retention decisions rather than silent global corruption.

- Fresh-process save/restore of every active trajectory-dependent state class.

- Whole-state and component-level donor substitution with predictable functional transfer where a causal claim is made.

- A strengthened history-conditioned-acquisition demonstration before the system is described as path-dependent functional memory.

- Naturalistic memory utility beyond synthetic nonce tasks before the system is described as generally useful.

MoNe-like F is an integrated chassis capability, not a mandatory component of the final active configuration. If F adds no measurable capability after fair tuning, the release candidate may disable it. The same rule applies to any optional controller state: code presence does not imply scientific necessity.

# 2. Governing sources and integrity boundary

| **Priority** | **Source**                                                  | **Role / authority**                                                                                                   | **SHA-256 of supplied artifact**                                 |
|--------------|-------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------|
| 1            | POM_Core_Continuity_Architecture_v0.3.1                     | Defines POM boundary semantics, carrier census, interventions, and claim limits.                                       | 4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5 |
| 2            | POM_RESA_Architecture_and_Experimental_Specification_v0.1.6 | Defines active RESA state ontology, lifecycle constraints, prior-art boundary, and MoNe/F registration.                | ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31 |
| 3            | POM_Memory_Lifecycle_Benchmark_v0.1.2                       | Defines lifecycle diagnostics: formation, interference, revision, trap/null use, retention, supersession, acquisition. | 575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041 |
| 4            | POM_MoNe_POM_Qualification_Protocol_v0.1                    | Defines requirements for any MoNe-style fast-plastic POM carrier census and restoration.                               | b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146 |
| 5            | This roadmap                                                | Defines the exploratory full-chassis implementation path; may not weaken higher-priority invariants.                   | generated                                                        |
| 6            | Cursor prompt playbook v0.1.0                               | Operationalizes one work package at a time.                                                                            | generated                                                        |

- Do not inspect or tune against canonical confirmatory fixture seeds. RESA-Full uses development and separately held-out engineering sets only until a new freeze/preregistration is created.

- All RESA-Full performance before a future freeze is exploratory engineering evidence, even if a metric is excellent.

- No consciousness, sentience, identity, or welfare claim is licensed by functional memory performance.

- Do not overwrite canonical RESA code/config/results. Use a separate branch/worktree and artifact namespace.

- Any trajectory-dependent state that can alter future output or future memory updates must be serialized or disabled at the hard boundary.

- If a full-system result is later used for POM confirmation, freeze architecture/config, create a separate decision record and preregistered protocol, then rerun on sealed fixtures.

# 3. Integrated architecture from day one

FROZEN / MOSTLY FROZEN LLM  
\|  
Memory-use policy R  
use? source? strength? trust? injection?  
\|  
+--------------------+--------------------+  
\| \| \|  
v v v  
E: episodic S: context/access F: fast-plastic  
sparse K/V small recurrent MoNe-like state  
one-shot/editable schema/routing compiled history  
\| \| \|  
+--------------------+--------------------+  
\|  
contextual memory read  
+ explicit NULL action  
\|  
LM reasoning W  
\|  
transient write proposal P  
\|  
admission / retention policy  
\|  
===== boundary =====  
\|  
learned commit Cpsi  
\|  
serialize active {E,S,F,R_state}  
destroy KV/history/session/W/P

## 3.1 State roles

| **State / module**       | **Primary job**                                                                                   | **Trajectory state?**                           | **v1 activation order**     | **Implementation prior**                             |
|--------------------------|---------------------------------------------------------------------------------------------------|-------------------------------------------------|-----------------------------|------------------------------------------------------|
| W - transient workspace  | Current tokens/KV/reasoning. High-bandwidth and disposable.                                       | No; never crosses boundary.                     | Always local                | Ordinary Transformer context                         |
| E - episodic memory      | Specific experiences, arbitrary bindings, selective revision, provenance-aware content.           | Yes                                             | First persistent capability | RESA K/V + Raven/MoM sparse write principles         |
| Cpsi - boundary commit   | Transform candidate write into durable state without rewriting untouched memory.                  | Parameters static; output affects E/S/F         | After E works               | Consolidator-style boundary hypothesis               |
| S - context/access state | Task/schema/context; biases interpretation, retrieval, and write allocation; not an encyclopedia. | Yes                                             | After E/C                   | GDN2 first; SQualification required                  |
| R - memory governance    | Choose NONE/E/F/BOTH, trust, strength, admission, retention, and later verify/suppress.           | Only if recurrent/learned online state persists | After E/S                   | MemTrap/FocusMem/conditional-memory-use/EARM lineage |
| F - fast-plastic memory  | Distributed compiled history in fast weights; complementary to explicit E.                        | Yes when active; include momentum/update state  | Late v1 activation          | MoNe-style carrier family                            |
| A - slow plastic state   | Semantic/skill/parameter consolidation.                                                           | Yes, but separate ontology                      | Not in v1                   | Paper 2 / Titans/MIRAS/etc.                          |
| M_ext - cold archive     | Exact external evidence/provenance at production scale.                                           | Explicit memory, not latent carrier             | Stub only                   | POM explicit-memory control                          |

## 3.2 Canonical integrated state contract

IntegratedMemoryState v0.1  
E: EpisodicState \# dynamic K/V + metadata  
S: Optional\[ContextState\] \# active only after S qualification  
F: Optional\[FastPlasticState\] \# all fast weights + momentum/update state  
R_state: Optional\[ControllerState\]  
schema_version  
lineage_parent_hash  
transition_index  
declared metadata only  
  
Never canonical:  
token history, ordinary KV cache, generated transcript, W, P,  
Python/session objects, dataloader position, hidden condition labels,  
optimizer state for static trainable module parameters.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>COMPLETE CARRIER RULE<br />
</strong>If a variable changes future behavior or changes how future memory is updated after a boundary, it is trajectory state. Either serialize it in the canonical state or prove it is reset/irrelevant. This is especially important for MoNe-like F momentum/update state and any adaptive memory-governance controller.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

# 4. Repository and module layout

src/pom_resa_full/  
backbone/  
frozen_decoder.py  
memory_interface.py  
state/  
schema.py  
serializer.py  
hashing.py  
census.py  
sanitation.py  
memory/  
episodic_bank.py  
sparse_router.py  
context_state.py  
fast_plastic.py  
governance.py  
consolidator.py  
metadata.py  
training/  
curriculum.py  
objectives.py  
stage_controller.py  
tbptt.py  
interventions/  
whole_state.py  
component_swap.py  
slot_swap.py  
restore.py  
eval/  
oracle_reader.py  
lifecycle.py  
acquisition.py  
naturalistic.py  
telemetry/  
traces.py  
artifact_manifest.py  
resource_ledger.py  
configs/resa_full/  
chassis.yaml  
phase_reader.yaml  
phase_e.yaml  
phase_c.yaml  
phase_s.yaml  
phase_governance.yaml  
phase_retention.yaml  
phase_f.yaml  
phase_joint.yaml  
scripts/resa_full/  
tests/  
artifacts/resa_full/  
docs/progress/resa_full/  
docs/evidence/resa_full/

## 4.1 Runtime feature flags

| **Flag**                 | **Default after scaffold**   | **Purpose**                           |
|--------------------------|------------------------------|---------------------------------------|
| enable_E                 | false until reader qualifies | Dynamic episodic memory.              |
| enable_Cpsi              | false                        | Learned boundary commit.              |
| enable_S                 | false                        | Context/access recurrent state.       |
| enable_context_gate      | false                        | Use S/context to alter memory read.   |
| enable_trust_gate        | false                        | Permit suppress/null read.            |
| enable_admission         | false                        | Decide whether to store.              |
| enable_retention         | false                        | Capacity-pressure retention/eviction. |
| enable_F                 | false                        | MoNe-like fast-plastic lane.          |
| enable_joint_arbitration | false                        | Learn NONE/E/F/BOTH arbitration.      |
| force_no_memory          | false                        | Causal baseline.                      |
| freeze_E_writes          | false                        | Mediation/diagnostic.                 |
| freeze_S                 | false                        | Causal/diagnostic.                    |
| freeze_F                 | false                        | Causal/diagnostic.                    |
| restore_pre_event_state  | false                        | Acquisition mediation test.           |

# 5. Autopsy-first observability contract

The integrated track is only defensible if a failed final metric can be decomposed without rebuilding the system. Telemetry is not optional debug logging; it is a required part of the architecture.

| **Category**        | **Required per accepted event / probe**                                                                                                         |
|---------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| State               | E_before/E_after hashes and norms; S_before/S_after; F before/after hashes/norms; R_state if active.                                            |
| Read                | candidate slots/sources, content similarity, context score, trust score, null score, selected source, selected slots, injection strength/layer. |
| Write               | admission score, selected slot(s), candidate K/V, gate values, retention score, Cpsi delta, untouched-slot checksum.                            |
| Boundary            | parent/child state hash, serialized bytes by state class, process/runtime ID, sanitation result, hidden-carrier scan.                           |
| Training            | loss terms by module, grad norms, trainable/frozen parameter counts, TBPTT horizon/detach sites.                                                |
| Resources           | wall time, accelerator time, peak VRAM, tokens/examples per second, charged cost, failed-run cost.                                              |
| Causal intervention | intervention ID, donor/state hash, sham pairing, expected endpoint, observed endpoint.                                                          |

# 6. Data, fixture, and evidence firewall

- Development generators: open for architecture/debugging. Every change may inspect only this partition.

- Engineering holdout: hidden seeds regenerated by a script; used to detect overfit during integrated tuning but not treated as confirmatory POM evidence.

- Canonical confirmatory fixtures: remain sealed and untouched by this track.

- Future-probe leakage firewall remains active: pre-probe state formation cannot see future probe identity, target, wording, seed, or condition label.

- All full-system metrics are labeled exploratory until a later architecture freeze and new preregistration.

- Raw artifacts are immutable/hash-manifested. Large tensors/checkpoints stay out of ordinary Git; commit manifests and regeneration metadata.

# 7. Hardware, speed, and budget strategy

The priority is wall-clock speed without losing state accounting or reproducibility. Use the fastest rented GPU that yields favorable end-to-end cost for the measured workload rather than choosing hardware by hourly price alone. F00 measures actual throughput before Stage B.

| **Budget stage**                  | **Work packages** | **Cumulative rental ceiling** | **Provisional accel-hour ceiling** | **Wall-clock planning target** |
|-----------------------------------|-------------------|-------------------------------|------------------------------------|--------------------------------|
| A - chassis/read                  | F00-F02           | \$25                          | \<=20 h                            | 1-2 active days                |
| B - E/C functional                | F03-F04           | \$60                          | \<=60 h                            | 2-4 additional days            |
| C - S/governance/retention        | F05-F07           | \$100 soft review             | \<=120 h                           | 3-6 additional days            |
| D - F + joint                     | F08-F09           | \$150                         | \<=200 h                           | 3-7 additional days            |
| E - lifecycle/causal/naturalistic | F10-F12           | \$200 hard stop               | \<=300 h                           | 4-10 additional days           |
| Optional scale replication        | F13               | Separate approval             | TBD after measured throughput      | 3-7 additional days            |

- Whichever ceiling is reached first stops the stage. \$100 is a mandatory review point, not an automatic stop if the user has already authorized continuation to \$200.

- No spend beyond \$200 without a new explicit decision record/user approval.

- Default dev backbone: smallest capable modern open decoder, initially Qwen3-0.6B-class. A 1.7B-class scale check is not authorized until core functionality exists.

- Reference PyTorch implementations first; custom CUDA, torch.compile, and aggressive kernel work only after correctness/profile evidence shows they are the wall-clock bottleneck.

- Checkpoint sidecar modules and canonical state separately; never rely on an opaque trainer checkpoint as the only way to restore trajectory state.

# 8. Work package map

| **WP** | **Purpose**                                                                             | **Budget** |
|--------|-----------------------------------------------------------------------------------------|------------|
| F00    | Track bootstrap, source freeze, environment, provider benchmark, data firewall          | A          |
| F01    | Build complete chassis interfaces, state schema, feature flags, all module stubs, CI    | A          |
| F02    | Oracle-qualified reader, hard reset, intervention API, telemetry/autopsy substrate      | A          |
| F03    | Activate/train E sparse episodic memory; one-shot binding and interference              | B          |
| F04    | Activate Cpsi; selective revision, conflict, untouched-slot preservation                | B          |
| F05    | Activate S; context access, SQualification, history-conditioned routing                 | C          |
| F06    | Activate memory-governance R; NULL/trust/context-validity/MemoryTrap                    | C          |
| F07    | Activate admission/retention; capacity pressure, typed retention, forgetting            | C          |
| F08    | Activate F/MoNe-like fast-plastic lane; complete carrier census                         | D          |
| F09    | Joint arbitration and staged co-adaptation; NONE/E/F/BOTH policy                        | D          |
| F10    | Full Memory Lifecycle Benchmark stress campaign and failure localization                | E          |
| F11    | POM causal autopsy + strengthened history-conditioned acquisition                       | E          |
| F12    | Naturalistic generalization, integrated release-candidate freeze, paper/product package | E          |
| F13    | Optional 1.7B/second-backbone replication after explicit authorization                  | Optional   |

## F00 - Track bootstrap, source freeze, environment, provider benchmark, data firewall

**Objective.** Bootstrap the parallel exploratory track without contaminating canonical RESA evidence.

**Implementation / execution tasks.**

- Create branch/worktree \`resa-full/integrated-v0.1\` and a distinct artifact namespace.

- Copy/hash governing documents and create \`RESA_FULL_BASELINE.md\` with explicit track separation.

- Pin environment; verify model license/revision; record GPU/provider quoted and charged rate.

- Benchmark frozen decoder forward + sidecar-backprop throughput on 0.6B-class model; record peak VRAM.

- Create development/engineering-holdout/canonical-confirmatory separation. Confirmatory material must be inaccessible to normal full-track commands.

- Initialize resource ledger and milestone-report template.

**Exit / stop rule.** PASS only when environment, branch isolation, fixture firewall, base freeze test, and resource ledger are reproducible. BLOCK if source docs are missing or canonical confirmatory material cannot be isolated.

## F01 - Build complete chassis interfaces, state schema, feature flags, all module stubs, CI

**Objective.** Build the final-ish software chassis from the start while leaving capability modules disabled.

**Implementation / execution tasks.**

- Implement typed \`IntegratedMemoryState\` with E/S/F/R_state optional fields and deterministic versioned schema.

- Implement module interfaces for E, sparse router, Cpsi, S, R, admission/retention, F, and memory interface. Stubbed modules must be explicit identity/no-op, never silent fallbacks.

- Implement all runtime feature flags and configuration validation; illegal combinations fail closed.

- Implement deterministic serialize/restore/hash/census/sanitation across all optional state classes.

- Implement no-op full-chassis end-to-end transition on a tiny model plus fresh-process restore.

- Add unit/property tests for untouched-slot byte identity, state-size reporting, unknown-field rejection, and backbone freeze.

**Exit / stop rule.** PASS when all modules exist behind stable interfaces, full state can serialize/restore with optional fields, and the no-op chassis crosses a fresh-process boundary without hidden history.

## F02 - Oracle-qualified reader, hard reset, intervention API, telemetry/autopsy substrate

**Objective.** Qualify the reader and build the permanent observability/intervention substrate before writer training.

**Implementation / execution tasks.**

- Implement up to three low-complexity reader interfaces allowed by RESA v0.1.6; freeze oracle payload-builder semantics.

- Run 8-binding selective oracle qualification with cue x answer matrix, single-slot donor/sham, wrong/permuted, erased, random controls.

- Freeze the smallest \`SELECTIVE_PASS\` interface and its injection locations.

- Implement trace schema capturing read scores, source decisions, state hashes, writes, boundary sanitation, resource metrics.

- Implement whole-state/component/slot swap, freeze-write, force-no-memory, pre-event restore hooks.

- Run KeyGeometry-v1. Pattern separator remains off unless registered failure criterion is met.

**Exit / stop rule.** PASS requires SELECTIVE_PASS, fresh-process hard reset, intervention plumbing, complete telemetry, and accepted measured Stage B resource forecast. If no reader passes, stop the full track and diagnose interface/backbone rather than training memory.

## F03 - Activate/train E sparse episodic memory; one-shot binding and interference

**Objective.** Make explicit episodic E work first inside the already-complete chassis.

**Implementation / execution tasks.**

- Activate E only; keep S/F off, R trivial/always-use, admission always-write, Cpsi Fixed Raw Commit.

- Implement Raven-inspired sparse candidate write routing as the integrated-track default, while keeping a simple GMem-like matched comparator.

- Train on one-shot nonce binding, 1/2/4/8/16/32 binding load, distractors, partial cues, delayed probes.

- Require untouched slots to remain byte-identical and log interference per write.

- If oracle reader works but writer fails: geometry recheck -\> DirectEOpt-v1 diagnostic -\> compiler/distillation only by explicit sub-decision.

**Exit / stop rule.** PASS when held-out engineering fixtures show selective one-shot E retrieval after hard reset, multi-item performance above null/comparator, and targeted slot intervention moves the target with bounded collateral effects.

## F04 - Activate Cpsi; selective revision, conflict, untouched-slot preservation

**Objective.** Add learned boundary consolidation only after E can form useful memory.

**Implementation / execution tasks.**

- Activate Cpsi; initialize near raw commit where practical.

- Train revision/overwrite, conflicting episode, exception, and delayed re-query curricula.

- Compare same-checkpoint Cpsi on/off and separately trained raw-commit baseline.

- Enforce untouched-slot preservation and provenance/source retention in research mode.

- Add regression tests preventing Cpsi from touching unselected slots unless an explicitly authorized global variant is activated.

**Exit / stop rule.** PASS when Cpsi improves registered revision/update endpoints without materially worsening basic binding, and the same-checkpoint lesion shows the trained system actually uses it.

## F05 - Activate S; context access, SQualification, history-conditioned routing

**Objective.** Add contextual/access state S without turning S into a second factual database.

**Implementation / execution tasks.**

- Activate small GDN2-style S; E/C remain working and fixed initially.

- Train context/schema/routing tasks and ambiguous-cue cases where S should change interpretation/access.

- Run SQualification: geometry diagnostic, deployed-readout discrimination, valid donor S substitution with E/input fixed.

- Reject S if it is causally inert even when decodable; do not reject solely for anisotropy if donor-specific causal use passes.

- Only after SQUAL_PASS allow S to influence write allocation/read context.

**Exit / stop rule.** PASS when S contributes a preregistered context/access effect that transfers with valid S donor substitution and does not simply duplicate exact episodic content.

## F06 - Activate memory-governance R; NULL/trust/context-validity/MemoryTrap

**Objective.** Turn retrieval into a memory-use decision rather than forced nearest-neighbor recall.

**Implementation / execution tasks.**

- Activate R as a stateless policy first: choose NONE/E (and later F), trust/strength, fixed qualified injection set.

- Add ContextValidityRead and MemoryTrap-v1 curricula: correct/relevant but harmful memory, irrelevant memory, stale/superseded memory, partial conflict.

- Train explicit NULL action and calibrate memory-use probability versus no-memory advantage.

- Add confidence/validity/source metadata inputs only if they are available without leaking answer labels.

- If R acquires recurrent/online state, immediately add it to the canonical state census before persistence is allowed.

**Exit / stop rule.** PASS when the system retains standard memory gains while materially reducing trap/stale/irrelevant-memory harm versus always-on retrieval, with a calibrated null-memory action.

## F07 - Activate admission/retention; capacity pressure, typed retention, forgetting

**Objective.** Teach the system what to store and retain once memory pressure is real.

**Implementation / execution tasks.**

- Activate admission and retention only now; keep no-pressure behavior regression-tested.

- Capacity-pressure curricula mix valuable rare events, noise, repeated schema evidence, conflicting episodes, and delayed-important events.

- Compare always-write, FIFO, recency, weakest, random, and learned policy baselines.

- Report write rate, retention curve, false eviction, useful information per persistent byte/write, and delayed utility.

- Different memory types may use typed retention policy; do not collapse rules/constraints, episodes, schema, and provenance into one score without evidence.

**Exit / stop rule.** PASS when learned policy improves utility under matched state budget without destroying one-shot formation/revision and without learning an answer-label shortcut.

## F08 - Activate F/MoNe-like fast-plastic lane; complete carrier census

**Objective.** Add distributed fast-plastic F as a complementary carrier, not a silent replacement for E.

**Implementation / execution tasks.**

- Implement MoNe-like per-layer or selected-layer fast-weight memory behind \`enable_F\`; begin with smallest practical configuration.

- Canonical F snapshot must include every trajectory-dependent fast weight, momentum/update accumulator, step/counter, and buffer needed for identical continuation.

- Qualify F alone on hard-reset retrieval and exact fresh-process restore before mixing it with E/S.

- Measure F state bytes, compute, update latency, and retention. Compare E-only versus F-only on tasks suited to discrete episodes vs diffuse compiled history.

- Donor-swap complete F state; do not interpret fast-weight success as episodic selectivity unless tested.

**Exit / stop rule.** PASS when F is a complete restorable carrier with reproducible post-reset utility and provides a complementary gain on at least one predeclared workload without hidden state. If not, keep F disabled in the release candidate.

## F09 - Joint arbitration and staged co-adaptation; NONE/E/F/BOTH policy

**Objective.** Let already-working subsystems co-adapt without losing the ability to identify what broke.

**Implementation / execution tasks.**

- Activate R source arbitration over NONE/E/F/BOTH; S may condition policy only after SQUAL_PASS.

- Use staged unfreezing: first controller only, then selected read/write projections, then optional limited joint tuning. Backbone remains frozen.

- Keep independent checkpoints for E-only, E+S, E+S+R, E+S+R+F.

- Run systematic same-checkpoint ablations every evaluation cycle; block if one module masks a regression in another.

- Use training loss dashboards by module and stop on router collapse, trust collapse to always/never, or catastrophic slot churn.

**Exit / stop rule.** PASS when joint system beats the best simpler active configuration on the registered composite development score and every included module either adds value or is disabled.

## F10 - Full Memory Lifecycle Benchmark stress campaign and failure localization

**Objective.** Stress the integrated system across the full memory lifecycle before causal headline claims.

**Implementation / execution tasks.**

- Run one-shot, interference, pattern separation/completion, contextual validity, selective revision, MemoryTrap/null read, admission/retention, controlled forgetting, consolidation provenance, and supersession suites.

- Sweep binding load, delay, distractor density, capacity saturation, and conflicting-update rate.

- Report performance plus interference/write, edit locality, false-memory rate, null calibration, retention/capacity, bytes, writes, compute, and cost.

- Use the debug dependency tree to localize every major regression to reader, geometry, writer, routing, Cpsi, S, R, admission, F, or unresolved interaction.

**Exit / stop rule.** PASS when there is a stable integrated configuration with no unlocalized critical failure on the lifecycle suite. It need not win every metric; failures must be bounded, understood, and not invalidate the claimed functional scope.

## F11 - POM causal autopsy + strengthened history-conditioned acquisition

**Objective.** Apply the POM causal lens to the working integrated system.

**Implementation / execution tasks.**

- Hard fresh-process restore of full active state; wrong-valid donor and matched sham across E/S/F/R_state separately and jointly.

- Run strengthened history x common-event Acquisition-v1 with no-C control, write-freeze, exact pre-C restore, and targeted component/slot mediation where possible.

- Hold explicit archive/current inputs/backbone parameters constant.

- Distinguish present-behavior transfer from transfer of how the same new event changes successor state.

- Label all results exploratory unless a new freeze/preregistration was created before this run.

**Exit / stop rule.** PASS for engineering purposes when at least one inherited-state component produces a reproducible donor-specific causal effect after hard reset and Acquisition-v1 shows a mediated history-conditioned update effect. Failure here does not erase ordinary memory utility; it limits the stronger POM claim.

## F12 - Naturalistic generalization, integrated release-candidate freeze, paper/product package

**Objective.** Turn the best working configuration into a reproducible release candidate and test naturalistic utility.

**Implementation / execution tasks.**

- Run held-out naturalistic QA/agent-memory fixtures with full-context ceiling, no-state, explicit-record, and best integrated-state conditions.

- Freeze the best configuration and generate a complete architecture/state/resource manifest.

- Produce ablation summary showing which modules are actually active in the release candidate and why.

- Create reproducible training/eval scripts, checkpoint manifests, state-schema docs, lifecycle benchmark report, and limitations.

- If later scientific confirmation is desired, create a new decision record and preregistration now; do not retroactively call development outputs confirmatory.

**Exit / stop rule.** PASS when release candidate is reproducible from a clean environment, functionally useful on naturalistic held-out tasks, state-complete, and its claims match the evidence.

## F13 - Optional 1.7B/second-backbone replication after explicit authorization

**Objective.** Optional scale/backbone replication after explicit approval.

**Implementation / execution tasks.**

- Repeat the frozen interface and best memory configuration on 1.7B-class or second decoder family.

- No architecture retuning on confirmatory-like outputs; only predeclared scale adjustments.

- Report capability per byte, capability per write, compute, and transfer of learned design choices.

**Exit / stop rule.** Separate authorization required. This is not part of the initial \$200 hard ceiling.

# 9. Progressive activation plan

| **Phase config** | **E** | **Cpsi** | **S** | **R/trust**        | **Admission/retention** | **F**       | **Purpose**                      |
|------------------|-------|----------|-------|--------------------|-------------------------|-------------|----------------------------------|
| phase_reader     | OFF   | OFF      | OFF   | OFF                | OFF                     | OFF         | Oracle interface only            |
| phase_e          | ON    | RAW      | OFF   | trivial always-use | always-write            | OFF         | One-shot episodic memory         |
| phase_c          | ON    | ON       | OFF   | trivial always-use | always-write            | OFF         | Revision/consolidation           |
| phase_s          | ON    | ON       | ON    | basic context      | always-write            | OFF         | Context/access state             |
| phase_governance | ON    | ON       | ON    | NULL/trust ON      | always-write            | OFF         | Memory-use policy                |
| phase_retention  | ON    | ON       | ON    | ON                 | ON                      | OFF         | Capacity pressure                |
| phase_f          | ON    | ON       | ON    | E/F/NONE           | ON                      | ON          | Fast-plastic complementary state |
| phase_joint      | ON    | ON       | ON    | ON                 | ON                      | optional ON | Limited co-adaptation            |

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>DO NOT MONOLITHICALLY TRAIN FROM RANDOM INIT<br />
</strong>The final chassis exists from F01, but the training schedule must preserve known-good operating points. A later phase may not silently destroy an earlier capability. Every activation step carries regression tests for the previous phase.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

# 10. Debug dependency tree

| **Observed failure**                                                               | **First diagnostic**                                        | **Interpretation / next action**                                            |
|------------------------------------------------------------------------------------|-------------------------------------------------------------|-----------------------------------------------------------------------------|
| Oracle memory cannot change output                                                 | F02 single-memory canary                                    | Reader/interface/backbone problem. Do not train writers.                    |
| Oracle changes output but 8 bindings are nonselective                              | Selectivity + single-slot swap matrix                       | Reader/addressability problem. Change interface before writer.              |
| Oracle reader passes; learned E fails                                              | KeyGeometry -\> DirectEOpt                                  | Separate geometry, state-existence, and amortized-writer failure.           |
| Candidate P works before commit; post-boundary E fails                             | Force raw commit vs Cpsi                                    | Consolidator corruption.                                                    |
| Correct slot exists; wrong/no memory retrieved                                     | Read scores/context gate                                    | R/S retrieval policy failure.                                               |
| Correct candidate retrieved; trust suppresses it                                   | Force trust=1                                               | Trust calibration failure.                                                  |
| Memory works until similar items arrive                                            | Router distribution / key geometry / interference per write | Sparse routing/separation/capacity issue.                                   |
| System remembers everything but degrades under pressure                            | Admission/retention baselines                               | Memory lifecycle policy issue.                                              |
| E works, S adds no causal effect                                                   | SQUAL readout + donor swap                                  | Keep S disabled; do not label it necessary.                                 |
| F helps synthetic retrieval but cannot restore exactly                             | F state census / momentum/buffers                           | Hidden fast-plastic carrier; invalid until complete.                        |
| Full system worse than simpler checkpoint                                          | Same-checkpoint feature ablations                           | Disable non-contributing module; do not preserve complexity for novelty.    |
| Present behavior differs by history but acquisition effect vanishes under controls | Acquisition mediation                                       | Memory exists, stronger history-conditioned plasticity claim not supported. |

# 11. Functional-memory scorecard

| **Dimension**                   | **Minimum release-candidate evidence**                                                                                        |
|---------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| Hard persistence                | Fresh-process restore with complete active state and no prior tokens/KV/session.                                              |
| One-shot formation              | Novel bindings learned from one exposure on held-out engineering fixtures.                                                    |
| Selective addressability        | Multi-item cue-selective retrieval; single-slot transplant has local effect.                                                  |
| Interference resistance         | Increasing distractors/writes degrades gracefully; untouched-memory checks and interference/write reported.                   |
| Selective revision              | Update one episode with bounded collateral effects; old episode can remain contextually recoverable when fixture requires it. |
| Contextual use                  | Different valid contexts alter retrieval/use without changing the stored episode arbitrarily.                                 |
| Null/suppression                | System can choose no memory and beats always-use on trap/irrelevant/stale cases.                                              |
| Admission/retention             | Under capacity pressure, learned policy beats simple retention baselines at matched bytes/writes.                             |
| Multiple state roles            | Any active E/S/F state class contributes a measured nonredundant function or is removed.                                      |
| History-conditioned acquisition | Same common event produces a different persistent update because of inherited state, with mediation controls.                 |
| Naturalistic utility            | State-only memory retains a material fraction of the full-context advantage on held-out naturalistic tasks.                   |
| Resource efficiency             | Report persistent bytes, writes, latency, GPU cost, and useful information/byte; no hidden unbounded store.                   |

# 12. POM integrity and later scientific conversion

- RESA-Full is exploratory until frozen. Same-checkpoint ablations are useful mechanistic evidence but do not replace preregistered confirmation.

- A working integrated checkpoint may be dissected with E/S/F/R_state donor swaps. Claims must follow actual passed interventions, not architecture labels.

- If a strong Acquisition-v1 effect appears during development, stop before canonical confirmatory fixtures, freeze the architecture/config, create a new decision record, preregister thresholds and sample sizes, then rerun blinded.

- If F/fast weights are active, the canonical carrier must include all update state required for identical future learning; otherwise the POM boundary is invalid.

- If an external archive is later used for production utility, POM causal tests hold it fixed between histories or disable it.

# 13. Aggressive wall-clock plan

This is a speed target, not permission to skip a gate. The fastest path is parallel code construction plus serial capability activation.

| **Active day target** | **Primary objective** | **Expected outcome**                                                             |
|-----------------------|-----------------------|----------------------------------------------------------------------------------|
| Day 1                 | F00 + most of F01     | Repo, environment, full module interfaces, state schema, CI.                     |
| Day 2                 | Finish F01 + F02      | Hard reset, telemetry, oracle reader SELECTIVE_PASS or localized reader failure. |
| Days 3-4              | F03                   | E one-shot binding and interference; DirectEOpt only if needed.                  |
| Day 5                 | F04                   | Revision + Cpsi.                                                                 |
| Days 6-7              | F05-F06               | S qualification and NULL/trust memory governance.                                |
| Day 8                 | F07                   | Admission/retention under pressure.                                              |
| Days 9-10             | F08                   | F fast-plastic carrier qualification if prior system is stable.                  |
| Days 11-12            | F09-F10               | Joint arbitration + lifecycle stress.                                            |
| Days 13-14            | F11-F12               | Causal acquisition, naturalistic utility, release-candidate freeze.              |

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><strong>REALISTIC INTERPRETATION<br />
</strong>Two weeks is an aggressive target for a first integrated 0.6B-class development result, not a guarantee. A reader/writer or optimization failure can extend the schedule. The roadmap prioritizes fast failure localization over preserving a calendar estimate.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

# 14. Selected implementation rationale

| **Subsystem**                    | **Why it is in the chassis**                                                     | **Key prior-art lineage / limitation**                                                                                |
|----------------------------------|----------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| E sparse K/V                     | Avoid homogeneous-state interference; explicit surgery and one-shot bindings.    | RESA/G-Mem; Raven/MoM/RAM-Net motivate sparse isolated writes, but harder multi-association remains unsolved.         |
| Cpsi                             | Raw persistence may not support revision; boundary transform can matter.         | Consolidator. Small synthetic PMNet precedent; transfer to frozen LLM remains a hypothesis.                           |
| S context state                  | Carry schema/access context, not exact facts.                                    | GDN2/Mamba family; Lost in State Space/WriteSAE require exact S qualification rather than assuming semantic geometry. |
| R governance                     | Relevant/correct memory can still harm reasoning; memory use should be optional. | MemTrap, FocusMem, Memory Is Not Always Needed, EARM, MemGuard.                                                       |
| Admission/retention              | Finite memory must choose what to preserve.                                      | MIRAS, AURA/HAM, Weighted Memory Tree, typed retention/compaction work.                                               |
| F fast-plastic                   | Distributed compiled history can be useful around a frozen Transformer.          | MoNe; large bounded state and difficult causal surgery; complete momentum/update census required.                     |
| DirectEOpt diagnostic            | Separate “useful state exists” from “forward writer can find it.”                | GradMem-inspired diagnostic, development-only.                                                                        |
| Naturalistic/provenance controls | Memory must handle changing contexts, stale facts, and source evidence.          | RaMem, stale-constraint/provenance work, non-destructive consolidation findings.                                      |

# 15. Definition of roadmap completion

1.  Every activated F work package has a reviewed milestone report with immutable implementation/evidence commit provenance.

2.  The best integrated configuration is reproducible from a clean environment and its active state classes have a complete canonical census.

3.  No module remains active solely because it was part of the original concept; each active module contributes a registered capability or is disabled.

4.  All spend is accounted for and the \$200 hard ceiling was not crossed without prior approval.

5.  Development and canonical confirmatory data remain separated.

6.  The final release statement distinguishes functional engineering evidence from stronger POM causal evidence and from untested consciousness/identity claims.

# Appendix A. Required artifact checklist

| **Artifact family** | **Minimum contents**                                                                                                    |
|---------------------|-------------------------------------------------------------------------------------------------------------------------|
| Governance          | Baseline, source hashes, branch/worktree ID, decision records, milestone reports.                                       |
| Environment         | Lockfile, doctor.json, model/tokenizer revision, GPU/provider/rate, deterministic settings.                             |
| State               | Schema, census, serialization manifest, sample hashes, fresh-process restore report, hidden-carrier scan.               |
| Model               | Trainable/frozen parameter manifest, sidecar checkpoint manifest, backbone hash.                                        |
| Telemetry           | Event traces, read/write decisions, feature flags, state deltas/hashes, resource ledger.                                |
| Evaluation          | Oracle selectivity matrices, lifecycle metrics, comparator results, causal intervention matrices, naturalistic results. |
| Release             | Best config, reproduction commands, limitation statement, state-size/resource table, active-module ablation summary.    |

# Appendix B. Prompt/playbook handoff rule

Use \`POM_RESA_Full_Cursor_Implementation_Prompts_v0.1.0.md\` exactly one prompt at a time. Cursor must produce \`docs/progress/resa_full/\<PROMPT_ID\>\_\<slug\>\_report.md\` using the companion milestone template. Do not issue the next prompt until the report is reviewed. PASS uses a two-commit handoff: implementation/evidence commit first, report commit second.
