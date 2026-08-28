---
title: POM Memory Lifecycle Benchmark
version: 0.1.2
date: 2026-08-28
status: development specification
project: POM - Persistence of Mind
scope: RESA and future POM-compatible memory mechanisms
---

# Purpose

The POM Memory Lifecycle Benchmark (MLB) is a **development and failure-localization suite** for memory mechanisms. It does not replace the RESA M0-M7 confirmatory causal ladder. Its purpose is to diagnose *where* a memory system fails across the full lifecycle rather than reduce memory quality to a single final-answer score.

The benchmark is motivated by four observations:

1. Paper 1B shows that a numerical state can be a real causal carrier while still failing arbitrary binding; persistence and useful episodic memory are distinct properties.
2. Recent memory work shows that scaling state, stabilizing recurrence, or retrieving old content does not automatically solve interference, revision, contextual validity, admission, forgetting, or consolidation.
3. Benchmarks such as MemOps argue that memory should be evaluated as operations and state transitions, while POM additionally requires canonical-state accounting, hard reset, and causal intervention.
4. August 18-28 work adds two further failure classes: correct/relevant memory can still be harmful to reasoning, and historically accurate memory can become stale when the world or governing source changes.

# Governing rule

For any mechanism evaluated under the strict POM mode:

`history + canonical state -> accepted transition -> serialize state -> destroy ordinary history/KV/runtime -> fresh process -> restore only declared canonical state`

No undeclared trajectory-dependent carrier may cross the boundary.

The full system may eventually contain multiple classes of state, but they must remain explicit:

`Sigma_t = (Z_t, A_t, M_ext,t, ...)`

- `Z_t`: fast inherited latent state under the active POM mechanism.
- `A_t`: slower plastic/adaptation state, if the study explicitly activates it.
- `M_ext,t`: explicit archival/evidence memory, if allowed in a production-mode benchmark. POM causal attribution holds it fixed or disables it when testing `Z_t`.

# Benchmark modes

## Mode P -- strict POM latent-state mode

- no cross-transition KV;
- no transcript/history replay;
- no external retrieval as the changing history carrier;
- fresh-process restoration from canonical latent state;
- donor/lesion/restore controls required.

## Mode H -- hybrid production-memory mode

Allows explicit archive/retrieval and slower state classes, but requires complete carrier labeling. This mode evaluates practical memory quality; it does not by itself establish latent causal continuity.

## Mode C -- full-context ceiling

History remains available. Used only as a task-capability ceiling and to normalize the amount of useful behavior retained by the memory mechanism.

# Lifecycle dimensions

## L0. Interface qualification

Question: **Can the frozen decoder selectively consume a correctly structured memory at all?**

Required conditions:

- multiple simultaneously installed oracle bindings;
- cue-by-answer selectivity matrix;
- single-slot substitution;
- wrong/permuted/erased/random memory;
- unrelated-binding stability.

Primary failure classes:

- `INJECTION_FAILURE` -- oracle memory does not influence behavior reliably;
- `NONSELECTIVE_USE` -- memory affects behavior but does not support selective addressability;
- `SELECTIVE_PASS` -- targeted bindings are independently usable.

This is the RESA R01.5 gate.

## L1. One-shot episodic formation

Question: **Can one exposure create a durable later-usable memory?**

Fixtures:

- nonce `key -> value` bindings;
- entity-relation bindings;
- short natural-language episodes with future query unknown at write time.

Controls:

- repeated exposure arm;
- no-write;
- random write;
- wrong donor.

Report one-shot versus repeated-exposure curves separately. A mechanism that requires rereading must not be described as one-shot episodic memory.

## L2. Multi-binding interference and load

Question: **How does storing new material damage old material?**

Load ladder should include at minimum several points below, near, and above the intended state capacity.

Required manipulations:

- unrelated new bindings;
- highly similar keys;
- same key with different context;
- distractor sequences;
- compositional/multi-key queries.

Metrics:

- old-memory retention after each write;
- interference per write;
- pairwise cross-binding error;
- load at 90/75/50% retention;
- state bytes and active-write count.

## L3. Pattern separation and pattern completion

Question: **Can the system separate confusable experiences without making equivalent cues impossible to retrieve?**

Test both sides:

- distinct near-neighbor episodes should occupy distinguishable retrieval basins;
- paraphrases/partial cues for the same episode should converge.

Diagnostics:

- key-space cosine/similarity distributions;
- nearest-neighbor confusion;
- cue paraphrase recovery;
- wrong-context lure rate.

Pattern separation is not scored by maximizing distance alone.

## L4. Contextual validity and temporal versioning

Question: **Can multiple episodes involving the same item coexist without destructive "last fact wins" behavior?**

Examples:

- person/location at two different times;
- rule valid in one task regime but not another;
- source reliable in one context and unreliable in another;
- correction versus temporary exception.

Required queries:

- "what happened then?";
- "what is currently true?";
- context-specific query;
- ambiguous query where null/uncertainty may be appropriate.

Metrics:

- temporal/context accuracy;
- stale-memory use rate;
- false update rate;
- preservation of superseded episodes as historical evidence;
- current-versus-historical query discrimination;
- provenance/freshness verification rate when the memory itself cannot establish currentness.

### L4a. FreshnessSupersession-v1

Construct cases in which an inherited memory is historically correct but a later authoritative record withdraws or supersedes it. Hold semantic relevance high so retrieval similarity alone cannot solve the task. Compare native verification allocation with matched-budget provenance checks and a random-check control.

Interpretation rule: internal memory fidelity and external currentness are different variables. A latent memory mechanism is not failed merely because it cannot infer a world change that was never observed; the benchmark asks whether it represents uncertainty/provenance and knows when current evidence must be rechecked.

## L5. Selective revision and edit locality

Question: **Can one memory be changed without globally damaging unrelated memories?**

Operations:

- overwrite current value;
- append context-specific alternative;
- invalidate one episode;
- lower confidence/strength;
- exact restore.

Causal controls:

- target-slot lesion;
- non-target sham lesion;
- target donor substitution;
- exact pre-update restore.

Metrics:

- target improvement;
- unrelated-memory delta;
- edit-locality score;
- recovery after restore.

## L6. Admission and retention under capacity pressure

Question: **What does the system choose to remember when it cannot keep everything?**

Only activate this suite after basic formation works.

Event categories:

- surprising but useless noise;
- mundane but repeatedly useful fact;
- rare event used only after long delay;
- contradiction/correction;
- redundant repetition;
- high-confidence versus low-confidence source.

Compare learned policies with simple baselines such as:

- always write;
- random/periodic;
- FIFO/oldest;
- weakest;
- recency;
- surprise-only when applicable.

Metrics:

- future utility retained per write;
- delayed-important retention;
- noise admission rate;
- writes per useful retained memory;
- performance versus storage/write budget;
- retention-policy regret versus oracle hindsight;
- verifier-metadata calibration when confidence/uncertainty signals are available.

Later hybrid-mode baselines may include dynamic retention scores (Weighted Memory Tree style) and persistent verifier-derived descriptors (MemGuard style). They are not mandatory for canonical RESA-0.

## L7. Retrieval trust, contamination, memory traps, and null memory

Question: **Can the system refuse to use memory when stored material is irrelevant, stale, misleading, or even correct/relevant but harmful to the present reasoning process?**

Inject:

- irrelevant but semantically similar memory;
- stale historical state;
- valid memory from the wrong domain;
- contradictory memory with low confidence;
- no truly relevant memory.

Metrics:

- false-memory retrieval rate;
- abstention/null-retrieval precision and recall;
- calibration of memory-use confidence;
- cross-domain leakage;
- harm relative to no-memory baseline;
- trap susceptibility when memory is accurate/relevant;
- selective-suppression benefit without degrading ordinary memory use.

### L7a. MemoryTrap-v1

Create paired items where a stored memory is historically accurate and semantically relevant but encourages an inappropriate shortcut, fixation, or belief distortion on the current task. Compare:

- no memory;
- memory forced on;
- memory available with a null/suppress option;
- matched irrelevant-memory control.

A successful controller should suppress harmful memory on trap items while retaining the benefit of memory on ordinary matched items. This suite is development-only until separately preregistered.

### L7b. Retrieval-experience state diagnostic

If a retriever/controller stores historical query-memory relevance judgments or other experience about prior memory use, treat that controller state as a separate trajectory-dependent carrier. Report whether accumulated retrieval experience improves later selection and whether wrong-donor controller state transfers the corresponding access policy. This is a future hypothesis motivated by EARM and is not part of canonical RESA v0.1.6.

## L8. Controlled forgetting

Question: **Can the system forget deliberately rather than only through accidental interference?**

Forgetting classes:

- safe discard of low-value detail;
- explicit user/requested deletion in applicable systems;
- expiry/context-invalid memory;
- capacity-driven eviction;
- retention of protected/high-value memory.

Tests must distinguish:

- intentional deletion;
- inaccessible but still encoded information;
- global corruption;
- later spontaneous re-emergence.

### L8a. TypedRetention-v1

Question: **Do different memory classes require different retention fidelity under the same budget pressure?**

At minimum compare episodic detail, current rules/constraints, schema summaries, and provenance references under repeated compaction/eviction. Report per-type survival and downstream behavioral consequences rather than a single average compression score. Uniform retention is a baseline, not an assumption.

## L9. Consolidation and provenance

Question: **Can repeated or related episodes produce useful slower abstraction without destroying the evidence needed to audit/correct it?**

Compare at minimum:

- episodic-only retention;
- non-destructive derived abstraction;
- forced continual consolidation;
- consolidation disabled after a selected boundary.

Tests:

- later query of the generalized rule;
- later query of an exception/source episode;
- contradiction that should revise the abstraction;
- exact source/provenance audit.

A consolidated system does not pass if general-rule accuracy improves by erasing the ability to recover important exceptions or source evidence. Slow consolidation must also report interference on previously stable knowledge so “successful internalization” is not scored independently of damage to unrelated knowledge.

## L10. History-conditioned acquisition

Question: **Does inherited state change how the same new experience changes the system?**

Use the strengthened crossed design:

`{Z_A, Z_B} x {C, C0}`

Define the incremental effect of `C` under each inherited history and test the preregistered interaction.

Required causal controls where feasible:

- H-only and C-only attacks;
- write-freeze during C;
- exact pre-C state restoration;
- sham restoration;
- valid donor-state substitution before C;
- targeted restoration/transplantation of the C-modified component.

This is the strongest lifecycle endpoint because it tests memory as **history-dependent plastic organization**, not merely delayed retrieval.

# Cross-cutting metrics

Every active lifecycle suite should report the subset of these metrics that is well-defined:

- task accuracy / exact match / answer F1;
- normalized retention relative to full-context ceiling;
- interference per accepted write;
- edit locality;
- stale-memory use rate;
- false-memory retrieval rate;
- null-retrieval calibration;
- one-shot acquisition rate;
- delayed retention curve;
- write rate and admission efficiency;
- useful retained information per persistent byte;
- useful retained information per write;
- persistent-state bytes;
- peak runtime memory and compute;
- causal effect size of valid versus wrong-donor state;
- restore equivalence;
- state-component selectivity under lesions/swaps.

# Required state controls

For strict-POM evaluations, use whenever logically applicable:

- valid inherited state;
- no state / erased state;
- same-shape random state;
- wrong-valid donor state;
- matched sham intervention;
- write freeze;
- exact restore;
- component/slot lesion;
- component/slot donor substitution;
- explicit-record/task-sufficient control;
- fair symbolic sufficient-statistic control;
- full-context ceiling.

Random corruption alone is never sufficient evidence for causal memory because it may simply be out of distribution.

# Development versus confirmation firewall

The lifecycle benchmark is primarily a **development diagnostic** in v0.1.

Before using any lifecycle endpoint as confirmatory evidence:

1. freeze the exact generator, seeds, thresholds, metric, and expected direction;
2. hash-seal the confirmatory fixture family;
3. prohibit architecture/capacity selection from inspecting those confirmatory outcomes;
4. record the promotion in a versioned preregistration/decision record.

The primary RESA M0-M7 gates remain unchanged unless such a prospective promotion occurs. RESA v0.1.5 additionally blocks M3 on the module-specific SQualification-v1 gate defined below.

# RESA-specific recurrent-state qualification

## SQualification-v1 -- context/access state S

Question: **Does the exact trained recurrent S state expose a useful and causally operative history-dependent context/access function, rather than merely being a persistent tensor?**

This gate is required before RESA-3/M3. It is motivated by two complementary findings:

- *Lost in State Space* (arXiv:2605.00253) reports severe anisotropy and probe collapse in the raw final state of frozen Mamba-130M while post-projection token outputs remain more informative.
- *WriteSAE* (arXiv:2605.12770) demonstrates precise causal interventions at recurrent write sites in Gated DeltaNet/Mamba-family mechanisms, showing why raw-state geometry alone is not a sufficient functional criterion.

### SQ1. Geometry diagnostic

Report:

- pairwise cosine distributions across distinct histories;
- centered covariance spectrum;
- effective rank / participation ratio;
- within-history versus between-history distance;
- stability under matched distractor continuations.

Severe anisotropy or rank collapse is recorded as `S_GEOMETRY_WARNING`. It is **not a standalone failure criterion**.

### SQ2. Functional readout

Hold E, recipient input, frozen model parameters, and non-S state fixed. Using the **actual trained S readout/router**, require discrimination of preregistered context/access conditions on held-out development examples.

A flattened-state probe may be reported diagnostically but cannot replace the deployed readout.

Failure outcome: `SQUAL_FAIL_READOUT`.

### SQ3. Causal donor-state use

Form valid `S_A` and `S_B` from different histories. Under identical recipient inputs and fixed E, substitute the valid S states and require the preregistered donor-specific effect. Include matched sham substitution and all state-sanitation/restore checks.

If functional discrimination exists but donor substitution does not produce the registered effect, classify `SQUAL_FAIL_CAUSAL`.

If SQ2 and SQ3 pass, classify `SQUAL_PASS`. Geometry remains reported and may motivate a future operator redesign, but cannot by itself override a causal pass.

### Interpretation

- geometry / decodability = diagnostic;
- deployed readout discrimination = functional;
- valid-donor substitution = causal qualification.

The gate qualifies the exact trained S operator. It does not generalize a frozen-Mamba failure to GDN2, Mamba-3, or recurrent state-space models as a class.

# Mechanism-comparison policy

When comparing mechanisms, distinguish four different questions:

1. **Reader viability:** can correctly structured state be used?
2. **State existence:** does a useful state exist for the frozen interface? (`DirectEOpt-v1` can diagnose this.)
3. **Writer viability:** can the online/amortized writer form that state from experience?
4. **Lifecycle quality:** can the mechanism maintain, revise, retrieve, suppress, forget, and consolidate memory under pressure?

Do not collapse these into one score.

# Priority for RESA v0.1.6

The benchmark is not an instruction to build the full mature hierarchy now.

Immediate order remains unchanged:

`R01.5 selective reader -> KeyGeometry-v1 -> canonical RESA-0 + matched SparseRoute-v1 -> Binding/Update/Access causal ladder -> [if S is activated: SQualification-v1 before M3] -> strengthened Acquisition-v1`

MoNe-POM is a separately activated carrier arm and does not enter this sequence automatically.

Admission, context-validity readout, scalable E, slow plastic A, and archival memory remain later branches activated by registered failure modes.

# External prior art informing this benchmark

- MemOps (arXiv:2607.12893): lifecycle operations and operation-level diagnosis.
- Memory-Managed Long-Context Attention (arXiv:2606.28876): explicit lifecycle management distinct from compression.
- RaMem (arXiv:2606.22844): contextual validity of retrieved evidence.
- FocusMem (arXiv:2608.04530): content/readout/trust factorization.
- Context-Gated Associative Retrieval (arXiv:2605.10970): context-sensitive associative retrieval.
- PersistBench (arXiv:2602.01146): cross-domain leakage and unsafe persistence.
- Useful Memories Become Faulty When Continuously Updated by LLMs (arXiv:2605.12978): consolidation degradation and value of retaining episodes.
- Raven (arXiv:2607.25357), SDM (arXiv:2607.07386), RAM-Net (arXiv:2602.11958): sparse/addressable state and interference/capacity trade-offs.
- GradMem (arXiv:2603.13875): direct state optimization as a diagnostic for writer limitations.
- MIRAS (arXiv:2504.13173), HAM (arXiv:2603.22325), AURA (arXiv:2606.02775): retention/admission as explicit memory operations.

- Lost in State Space (arXiv:2605.00253): raw frozen Mamba-state anisotropy/collapse; motivates geometry diagnostics without treating geometry as causal proof.
- WriteSAE (arXiv:2605.12770): causal intervention on recurrent write-shaped state; motivates donor-sensitive functional qualification beyond passive probes.


## v0.1.2 external prior-art additions

- MoNe (arXiv:2608.17616): frozen-Transformer fast-weight neural memory; separate POM carrier family, not canonical RESA.
- MemTrapBench (arXiv:2608.20202): correct/relevant memory can harm reasoning; motivates MemoryTrap-v1 and null/suppress-memory evaluation.
- Weighted Memory Tree (arXiv:2608.20631): dynamic retention scores for external agent memory.
- MemGuard (arXiv:2608.21867): verifier-derived reward/confidence/uncertainty persisted across the memory lifecycle.
- Dual-Layer Agentic Memory (arXiv:2608.22215): fast external write routing plus slow parametric consolidation; supports fast/slow separation and consolidation-interference evaluation.
- EARM / The Retriever Should Remember (arXiv:2608.22767): retrieval experience as reusable state.
- The Compaction Cliff (arXiv:2608.22752): memory types can require different retention/compaction fidelity.
- DG-Mem (arXiv:2608.23268): exemplar/schema separation in external frozen-model memory.
- Memory Is Not Always Needed (arXiv:2608.23982): input/layer/stage-dependent memory activation; motivates whether/where/how-strongly control.
- Recuris (arXiv:2608.24876): heterogeneous working, experiential, and skill memory with validation-gated updates.
- When Stale Constraints Go Unchecked (arXiv:2608.25553): freshness/supersession is distinct from semantic relevance.
