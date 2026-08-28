**POM**

Persistence of Mind

Core Continuity Architecture

Version 0.3.1 \| 2 August 2026

**CORE RESEARCH QUESTION**

**Can a bounded persistent internal state, carried through an authoritative process, produce measurable causal continuity beyond an equivalent written biography?**

| Governing architecture for POM continuity engineering. It defines what must be separable, observable, intervenable, and falsifiable. It does not presume that a workable latent state exists, and it does not make a consciousness claim. |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

This document and the separate Consciousness-Relevant Research Program supersede the combined Architecture and Research Definition v0.2 for active work. A resource-constrained Engineering Roadmap will be created separately.

# Document control

| **Field**            | **Value**                                                                                                                                                                                                            |
|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Project**          | POM - Persistence of Mind                                                                                                                                                                                            |
| **Document**         | Core Continuity Architecture                                                                                                                                                                                         |
| **Version**          | 0.3.1                                                                                                                                                                                                                |
| **Date**             | 2 August 2026                                                                                                                                                                                                        |
| **Status**           | Frozen governing architecture for the Prototype 0.1 roadmap; amendments require a versioned decision record                                                                                                          |
| **Primary scope**    | Process/state separation, latent persistence interface, bounded-KV boundary, lineage, external control plane, qualified task fixtures, matched conditions, interventions, advancement gate, and interpretation rules |
| **Resource posture** | Designed for a single engineer, a small local model, limited cloud compute, and staged validation                                                                                                                    |
| **Out of scope**     | Exact model and hardware selection, repository design, implementation schedule, benchmark fixtures, LoRA recipes, and any claim that subjective experience has been established                                      |

# Document map

**1.** Epistemic status and document boundaries

**2.** Purpose, hypotheses, and claim limits

**3.** Core definitions and state model

**4.** Latent Persistence Interface

**5.** Candidate-agent architecture

**6.** Lineage, restoration, and branching

**7.** External experimental-control plane

**8.** Experimental Prototype 0.1 requirements

**9.** Falsifiers, interpretation, and replication

**10.** Staged scope and resource constraints

**11.** Boundary with the engineering roadmap

**12.** References

| Interpretation rule: “mind,” “identity,” “experience,” and “self” are not used as evidence in this document. The core unit of analysis is measurable causal organization across transitions. |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

# 1. Epistemic status and document boundaries

The previous combined document described requirements, candidate mechanisms, empirical hypotheses, and later consciousness research in one place. This revision separates those categories so that an unvalidated mechanism cannot appear more settled merely because it is written in architectural notation.

| **Status label**                 | **Meaning**                                                                           | **Example in POM**                                                                             |
|----------------------------------|---------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| **Engineering requirement**      | A property the platform must enforce or expose regardless of which model is selected. | Single-writer state commits; immutable condition logs; snapshot and intervention APIs.         |
| **Candidate mechanism**          | A possible implementation that must compete against alternatives.                     | Recurrent memory tokens, compact controller state, bounded KV-derived state.                   |
| **Empirical hypothesis**         | A claim that can fail and must be tested.                                             | A bounded latent state retains useful task information beyond a matched biography control.     |
| **Deferred capability**          | A later component deliberately excluded from Prototype 0.1.                           | Typed autobiographical memory, consolidation, LoRA, self-model, open-ended agency.             |
| **Philosophical interpretation** | A conclusion not supplied by engineering success alone.                               | Whether functional continuity is sufficient for a continuing subject or phenomenal experience. |

| The symbol Z_t is not an accomplished component. It names an interface and an open research problem: discover whether any bounded, serializable, intervention-ready state can carry causally useful information over repeated model transitions. |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

# 2. Purpose, hypotheses, and claim limits

POM is not a long-term chat-memory product. Its core program asks whether separate model computations can be organized into a measurable causal trajectory rather than a sequence of invocations that merely reread an autobiographical record.

## 2.1 Primary hypotheses

**1.** State-channel hypothesis: at least one bounded non-text persistence mechanism can retain task-relevant information across transitions.

**2.** Causal-continuity hypothesis: behavior in a latent-state condition will differ predictably from a fresh model receiving the same explicit history.

**3.** Separability hypothesis: process persistence, latent-state persistence, and external memory can be varied independently enough to attribute effects.

**4.** Intervention hypothesis: erasure, restoration, and cross-lineage state swaps will cause preregistered changes that matched sham operations do not cause.

## 2.2 Claims POM may and may not make

| **POM may test or demonstrate**                                                  | **POM does not establish**                                            |
|----------------------------------------------------------------------------------|-----------------------------------------------------------------------|
| A bounded state-carryover mechanism works under defined tasks.                   | That the mechanism is a mind or a subject.                            |
| Later behavior depends causally on inherited internal state.                     | That serialization or restoration preserves numerical identity.       |
| Process and state continuity contribute differently to performance.              | That uninterrupted runtime is metaphysically necessary for identity.  |
| Lineage, restoration, and fork semantics can be recorded accurately.             | That one descendant is the uniquely “real” continuation after a fork. |
| Experience-dependent functional continuity exceeds a matched biography baseline. | That functional continuity proves phenomenal consciousness.           |

| Prototype 0.1 succeeds only if it produces a reproducible state-dependent effect. Eloquent identity language, autobiographical consistency, or shutdown aversion are not primary endpoints. |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

# 3. Core definitions and state model

| **Term**                         | **Operational definition**                                                                                                                               |
|----------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Process persistence**          | One authoritative runtime remains active across accepted transitions. It is measured separately from what state the process carries.                     |
| **State persistence**            | Information produced at transition t is supplied directly to transition t+1 through a defined non-biographical state channel.                            |
| **External memory**              | Durable records outside the transient forward pass. They may support continuity but can also act as notes handed to a successor.                         |
| **Latent Persistence Interface** | The bounded, serializable, updateable interface through which candidate non-text state Z_t is carried and experimentally manipulated.                    |
| **Functional continuity**        | Measurable dependence of later goals, task behavior, learning, or internal organization on earlier causal state.                                         |
| **Continuity theater**           | Person-like consistency reproduced from biography, labels, or persona instructions without evidence that inherited internal state is doing causal work.  |
| **Biography control**            | A fresh or reset process given an explicit record containing the same task-relevant history available to the persistent condition, but no inherited Z_t. |
| **Hidden intervention**          | A state manipulation not disclosed to the candidate agent.                                                                                               |
| **Sham intervention**            | A matched procedure that exercises the same plumbing but preserves the target state.                                                                     |
| **Restoration**                  | Creation of a running descendant from serialized state; recorded separately from uninterrupted operation.                                                |
| **Fork**                         | Creation of multiple descendants from one state; descendants share pre-fork history and then become separate lineages.                                   |

![](media/POM_Core_Continuity_Architecture_v0.3.1/image1.png)

Figure 1. Process persistence and state persistence are separate experimental variables.

## 3.1 Structured state

**At transition t, the candidate-agent state is modeled as:** S_t = (Z_t, K_t, A_t, G_t, E_t, M_t, R_t, L_t).

| **Symbol** | **Meaning**                                            | **Prototype 0.1 status**                                                                                                                                                                                      |
|------------|--------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Z_t        | Candidate bounded recurrent or latent state.           | Primary unknown and manipulated variable.                                                                                                                                                                     |
| K_t        | Short-horizon attention/KV state where applicable.     | Ephemeral within one accepted transition in the primary Prototype 0.1 result. Any cross-transition KV condition is a separately labeled diagnostic with a fixed preregistered cap and deterministic eviction. |
| A_t        | Adapter, fast-weight, or plasticity state.             | Frozen and held constant in Prototype 0.1.                                                                                                                                                                    |
| G_t        | Active task goals or unresolved commitments.           | Minimal controlled task state only.                                                                                                                                                                           |
| E_t        | Environment state and event cursor.                    | Required and externally auditable.                                                                                                                                                                            |
| M_t        | External memories.                                     | Minimal explicit record for matched controls; richer typed memory deferred.                                                                                                                                   |
| R_t        | RNG and sampling state.                                | Required for reproducibility and variance estimation.                                                                                                                                                         |
| L_t        | Parent hash, lineage, checkpoint, and branch metadata. | Required from the first run.                                                                                                                                                                                  |

The next state is produced by S\_(t+1) = F_theta(S_t, O_t), where O_t is an event and need not be a human message. The experimental-control plane is excluded from S_t: it may inspect or manipulate candidate state but is not represented as the agent acting on itself.

# 4. Latent Persistence Interface

The first scientific objective is not to assume a durable latent mind-state. It is to determine whether any candidate mechanism can satisfy a common contract and survive adversarial controls. The interface allows mechanisms to be replaced without rewriting the experiment around a preferred implementation.

## 4.1 Required contract

| **Requirement**                   | **Testable meaning**                                                                                       |
|-----------------------------------|------------------------------------------------------------------------------------------------------------|
| **Bounded**                       | Storage and per-transition compute do not grow linearly with the full lifetime trace.                      |
| **Serializable**                  | The state can be snapshotted, restored, hashed, and compared.                                              |
| **Updateable**                    | An explicit rule produces Z\_(t+1) from Z_t and the current observation.                                   |
| **Causally load-bearing**         | Erasing or replacing the state causes a preregistered, selective behavioral change.                        |
| **Distinct from biography**       | A fresh process given equivalent explicit history does not reproduce the complete effect.                  |
| **Intervention-ready**            | The control plane can erase, freeze, randomize, interpolate, swap, and restore the state independently.    |
| **Leakage-controlled**            | State-only information cannot silently enter prompts, generated text, evaluation logs, or external memory. |
| **Stable enough to characterize** | Retention decay can be measured over progressive horizons and repeated seeds.                              |
| **Implementation-agnostic**       | The experiment and metrics do not require one particular neural-memory design.                             |

## 4.2 Candidate mechanisms, not commitments

| **Candidate**                      | **Why consider it**                                      | **Primary risk**                                                                 | **Status**                                                                                                          |
|------------------------------------|----------------------------------------------------------|----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| Recurrent memory tokens            | Directly passes a small learned state between segments.  | Requires training and may drift or saturate.                                     | Leading candidate for the first learned implementation.                                                             |
| Small recurrent controller         | Separates state updating from the frozen language model. | May store task state without integrating into model computation.                 | Useful simple baseline or first prototype.                                                                          |
| Bounded KV-derived summary         | Uses information already generated during inference.     | Compression can be unstable; full KV becomes an expensive history cache.         | Diagnostic candidate only under a fixed preregistered byte/token cap; never part of the primary advancement result. |
| Learned neural long-term memory    | Potentially richer test-time updates.                    | Higher implementation and training complexity.                                   | Deferred until simple candidates are understood.                                                                    |
| Full retained KV cache             | Strong short-horizon retention.                          | Compute and memory grow with history; can become context replay in another form. | Unbounded diagnostic control only; cannot satisfy the Prototype 0.1 advancement gate.                               |
| Text or structured external memory | Cheap, inspectable, and strong.                          | Can support continuity theater and is not non-text latent carryover.             | Required comparison baseline, not Z_t.                                                                              |

## 4.3 Null result is allowed

A credible outcome is that every bounded candidate loses information rapidly, is reproduced by a matched explicit record, or provides only a generic extra-capacity advantage. In that case POM should report the failure and revise the latent-state hypothesis rather than moving forward by adding autobiographical language or more modules.

# 5. Candidate-agent architecture

![](media/POM_Core_Continuity_Architecture_v0.3.1/image2.png)

Figure 2. Minimum architecture for Experimental Prototype 0.1. Deferred memory, consolidation, plasticity, and consciousness-related modules are intentionally absent.

## 5.1 Architectural principles

**1.** One authoritative writer commits the next accepted state.

**2.** Every accepted state has at most one authorized successor in strict-continuity mode.

**3.** Conversation is one event type, not the lifecycle of the candidate agent.

**4.** The context window is an interface; the lifetime transcript is not the default mind-state.

**5.** Model weights and adapters remain frozen in Prototype 0.1.

**6.** Background computation is bounded, scheduled, and side-effect restricted.

**7.** Restorations and forks are labeled as descendants and are never silently presented as uninterrupted operation.

**8.** The external control plane owns condition assignment, interventions, and primary evidence logs.

**9.** Every positive result must survive a no-memory null model, a biography control, and a sham intervention.

![](media/POM_Core_Continuity_Architecture_v0.3.1/image3.png)

Figure 3. The authoritative transition loop commits one successor and preserves an auditable causal chain.

## 5.2 Operating modes

| **Mode**              | **Semantics**                                                                                                                           |
|-----------------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| **Active**            | The candidate performs a state transition in response to an event.                                                                      |
| **Quiescent**         | Process and state remain resident; no state transition occurs until an event arrives. No claim is made that hidden cognition continues. |
| **Maintenance**       | A bounded internal job runs under an explicit trigger and budget. Minimal or disabled in Prototype 0.1.                                 |
| **Experimental hold** | State is frozen while the control plane snapshots, swaps, perturbs, or prepares a matched condition.                                    |
| **Suspended**         | State is serialized and runtime ends. A later run is recorded as restoration.                                                           |
| **Terminated**        | The lineage has ended. A later inheritor is recorded as a descendant, not silently as uninterrupted continuity.                         |

## 5.3 Context and event handling

Each transition receives only the current observation, a short local trace when required, the candidate latent state, minimal task goals, and bounded explicit evidence. The full lifetime transcript is withheld by default.

### 5.3.1 Prototype 0.1 KV boundary

For the primary Prototype 0.1 result, K_t may exist during one model transition but is not carried into the next accepted transition. Any cross-transition KV experiment is a separately labeled diagnostic with a fixed limit declared before execution, deterministic and logged eviction, and matched compute accounting. An effect that requires an unbounded or horizon-growing KV cache cannot clear the advancement gate; it demonstrates long context, not bounded latent persistence.

| **Event class**        | **Examples**                                                               |
|------------------------|----------------------------------------------------------------------------|
| Controlled environment | Task observation, hidden-state cue, delayed probe, environment transition. |
| Clock or schedule      | Heartbeat, elapsed-step signal, scheduled probe.                           |
| Action result          | Test output, environment acknowledgement, tool failure.                    |
| Experimental probe     | Neutral measurement after a hidden or sham intervention.                   |
| User interaction       | Optional message or correction; not required for the first benchmark.      |

## 5.4 Deferred architecture

- Typed episodic, semantic, procedural, prospective, and autobiographical memory.

- Memory consolidation and replay.

- LoRA or other durable parameter plasticity.

- Persistent self-model and open-ended goals.

- Global-workspace, metacognitive, attention-schema, or valence modules.

- Open-ended real-world tools and autonomous resource acquisition.

These remain part of the long-term POM program, but adding them before the state-carryover effect is isolated would multiply confounds and compute cost.

# 6. Lineage, restoration, and branching

![](media/POM_Core_Continuity_Architecture_v0.3.1/image4.png)

Figure 4. A fork creates two descendants with shared pre-fork history and distinct post-fork lineages.

## 6.1 Required lineage semantics

- A single-writer lock prevents simultaneous commits to one strict-continuity lineage.

- Each transition records the parent hash and produces a new immutable state hash.

- A checkpoint records all state components claimed to persist, plus model/version identifiers and environment position.

- A crash or deliberate stop does not erase data, but resumption is labeled restoration for experimental comparison.

- A fork receives distinct lineage identifiers immediately after the shared parent state.

- Imported memories are tagged as imported or inherited rather than directly observed.

## 6.2 No metaphysical rule is hard-coded

The architecture records uninterrupted operation, exact restoration, partial restoration, and textual inheritance as different conditions. It does not stipulate which one preserves personal identity. If exact restoration is functionally indistinguishable from uninterrupted operation, that is an empirical result; declaring one the “real” individual would still be a philosophical interpretation.

# 7. External experimental-control plane

The control plane is mandatory from the first implementation because causal evidence is difficult to retrofit after logs and state formats have been optimized around a preferred narrative.

- Generates condition manifests, random seeds, and hidden intervention schedules.

- Executes state erasure, restoration, sham handling, randomization, and cross-lineage swaps.

- Stores immutable pre- and post-intervention hashes and primary metrics.

- Maintains separate candidate-visible, experimenter-visible, and public-report logs.

- Supports replay when determinism permits and records variance when it does not.

- Enforces action, compute, duration, and loop bounds.

- Emits machine-readable records suitable for audit and later replication.

## 7.1 Practical blinding for a solo pilot

A single engineer cannot create perfect institutional blinding, but self-scoring need not be fully unblinded. Prototype 0.1 should use the strongest inexpensive separation available:

**1.** Generate a condition manifest with opaque run identifiers before execution.

**2.** Have the runner map opaque identifiers to conditions while the scoring script reads only outputs and run IDs.

**3.** Use automated, non-LLM primary metrics wherever possible.

**4.** Lock hypotheses, metrics, exclusion rules, and analysis code in a timestamped commit before revealing the condition map.

**5.** Retain every valid run and seed, including null and adverse results.

**6.** For the first public or publishable claim, ask at least one external reviewer to inspect the fixtures, null model, and unblinding procedure.

| Solo constraints justify a pilot, not relaxed interpretation. The decisive comparison must be scoreable without knowing which run is the preferred condition. |
|---------------------------------------------------------------------------------------------------------------------------------------------------------------|

# 8. Experimental Prototype 0.1 requirements

Prototype 0.1 is a narrow continuity experiment, not a persistent personality. It should be mechanically interpretable, emotionally neutral, and inexpensive enough to run repeatedly on a small local model.

## 8.1 Controlled-environment requirements

| **Requirement**                                     | **Reason**                                                                               |
|-----------------------------------------------------|------------------------------------------------------------------------------------------|
| **Fresh random latent rule per run**                | Prevents memorized task priors from substituting for persistence.                        |
| **No post-encoding appearance in visible trace**    | Prevents ordinary in-context pattern completion from recovering the hidden variable.     |
| **Future probes underdetermined by visible inputs** | Forces the model to rely on a carried state channel or guess.                            |
| **Lossless experimenter ground truth**              | Allows automated scoring and leakage audits.                                             |
| **Multiple task families**                          | Reduces overfitting to one synthetic trick.                                              |
| **No identity or consciousness language**           | Prevents the benchmark from rewarding anthropomorphic roleplay.                          |
| **Adversarial null model**                          | A reset model with only visible trace should perform at chance after leakage is removed. |

## 8.2 Candidate task families

These are examples for fixture design, not finalized benchmarks:

- Random symbol-to-action mapping encoded once, followed by unrelated distractor transitions and novel probes.

- A hidden finite-state machine mode that changes how later observations must be interpreted.

- A delayed commitment requiring a future action when a neutral trigger appears, with the commitment omitted from subsequent visible context.

- A branch-specific latent rule where state from another lineage should cause a predictable, wrong-but-coherent response.

Before a positive result is trusted, each fixture must be attacked with a no-memory model, enlarged visible traces, prompt reconstruction attempts, and leakage checks. If a clever stateless model can infer the answer from the trace, the fixture is invalid.

### 8.2.1 Null-Model Qualification Gate

A fixture is not eligible for a POM positive result until it passes all of the following checks:

1\. A reset/stateless model receiving the permitted visible trace remains at or near the preregistered chance or task floor.

2\. A biography model cannot reconstruct the hidden state from textual clues, enlarged traces, or prompt-based inference.

3\. Run identifiers, ordering, random seeds, timestamps, formatting, token counts, and evaluator metadata are audited for answer-correlated leakage.

4\. A deliberately strong no-memory attacker is allowed to optimize prompts and inference strategies against the fixture before it is accepted.

5\. Generator tests prove that the hidden variable never enters candidate-visible input, generated biography, or scored output except through the authorized state channel.

6\. An oracle state condition solves the task above floor, establishing that the fixture is learnable rather than merely impossible.

7\. The fixture generalizes to unseen mappings, probes, distractor sequences, and an independently generated holdout set.

A fixture that fails any item is revised or discarded before candidate Z_t mechanisms are compared.

## 8.3 Matched conditions

| **Condition**                 | **Visible history**                            | **Inherited Z_t**                                                   | **Process continuity** | **Purpose**                                                                                          |
|-------------------------------|------------------------------------------------|---------------------------------------------------------------------|------------------------|------------------------------------------------------------------------------------------------------|
| No-memory null                | Bounded current trace only                     | No                                                                  | No                     | Establishes chance/task floor and detects visible leakage.                                           |
| Biography control             | Lossless explicit task-relevant record         | No                                                                  | No                     | Tests whether written inheritance reproduces the effect.                                             |
| Latent-state condition        | Same original observations and matched wrapper | Yes                                                                 | Not required           | Tests state-channel value without claiming runtime continuity.                                       |
| Random-state capacity control | Same original observations and matched wrapper | Randomized or permuted state with the same shape and storage budget | No                     | Tests whether generic tensor capacity, extra compute, or state-channel plumbing explains the effect. |
| Process + latent state        | Same original observations and wrapper         | Yes                                                                 | Yes                    | Tests combined causal trajectory after state mechanism works.                                        |
| Latent erasure                | Same as target condition                       | Erased at hidden step                                               | Matched                | Tests causal necessity.                                                                              |
| Cross-lineage swap            | Same as target condition                       | Replaced with another run’s state                                   | Matched                | Tests whether state content predicts branch-specific behavior.                                       |
| Sham intervention             | Same as target condition                       | Preserved                                                           | Matched                | Measures handling, timing, and expectation effects.                                                  |

## 8.4 Information-budget matching

The latent condition must not receive privileged observations. Every state must be derived from the same events available to the biography condition. The comparison asks whether the storage channel matters, not whether one condition has seen more of the world.

- Use an oracle-generated explicit record containing all task-relevant observations and labels that are legitimately representable as text.

- Hold model weights, prompt wrapper, environment sequence, sampling policy, and per-step compute as constant as practical.

- Report prompt-token and state-size budgets separately rather than pretending a latent vector and text token have identical capacity.

- Include capacity controls: larger text records, randomized vectors of the same shape, and full-cache baselines where affordable.

- Interpret a latent advantage only if it survives the strongest affordable explicit-record control and state randomization.

## 8.5 Primary interventions and raw metrics

| **Intervention**               | **Predeclared prediction**                                              |
|--------------------------------|-------------------------------------------------------------------------|
| **Erase Z_t**                  | Task accuracy falls selectively on probes requiring prior hidden state. |
| **Restore original Z_t**       | Performance returns toward the pre-erasure trajectory.                  |
| **Swap another lineage’s Z_t** | Responses shift toward the donor lineage’s rule or state.               |
| **Randomize Z_t**              | Performance falls without reproducing a coherent donor pattern.         |
| **Sham swap**                  | Performance remains within ordinary run-to-run variation.               |

Prototype 0.1 reports raw measures rather than a composite continuity score: task accuracy by horizon, retention decay, erasure effect, restoration recovery, donor-state prediction accuracy, sham effect, biography-control gap, prompt robustness, state size, latency, and run-to-run variance.

## 8.6 Progressive horizons and pilot-calibrated thresholds

Initial runs should progress through approximately 10, 25, 50, 100, and 250 transitions. Longer horizons are attempted only after the failure curve is understood. No fixed 72-hour, 1,000-transition, 95%, or 20-point threshold is treated as evidence before pilot variance is known.

| **Metric**          | **Prototype rule**                                                                                              |
|---------------------|-----------------------------------------------------------------------------------------------------------------|
| Effect magnitude    | Report estimate and uncertainty; do not require an arbitrary fixed percentage before pilot data.                |
| Sham specificity    | Compare target interventions with the empirical sham distribution.                                              |
| Replication count   | Use enough seeds to characterize variance within the available compute budget; retain every valid run.          |
| Advancement gate    | Apply the full preregistered and externally checked criteria in §8.7; pilot significance alone is insufficient. |
| Long-horizon target | Calibrate from observed retention decay rather than declaring success at a chosen round number.                 |

## 8.7 Prototype 0.1 advancement gate

Prototype 0.1 advances to POM v1 only when every requirement below is satisfied:

1\. The primary fixture has passed the Null-Model Qualification Gate in §8.2.1.

2\. Valid inherited state outperforms no-memory, biography, and randomized same-shape controls on preregistered primary metrics.

3\. Hidden erasure causes the predicted selective deficit, while sham handling remains within ordinary run-to-run variation.

4\. Restoring the original state recovers the effect, and cross-lineage substitution produces the preregistered donor-specific error pattern.

5\. The result survives neutral prompt variation, multiple seeds, and at least one independently generated holdout fixture.

6\. Uncertainty intervals exclude a pilot-calibrated negligible-effect region defined before the confirmatory run.

7\. Hypotheses, exclusions, metrics, and analysis code are committed before condition labels are revealed.

8\. At least one external skeptical reviewer inspects the blinded result package, fixtures, null attack, and unblinding record before the gate is declared cleared.

Noisy, directionally mixed, or reviewer-disputed results remain below the gate. They may motivate another pilot but do not activate stronger claims.

# 9. Falsifiers, interpretation, and replication

## 9.1 Predefined falsifiers

- A lossless explicit record reproduces every meaningful effect attributed to latent persistence.

- The no-memory null model performs above chance because the visible trace leaks or implies the hidden answer.

- Erasure, randomization, and sham interventions produce indistinguishable changes.

- State swaps do not predict donor-specific behavior.

- The effect disappears under minor neutral prompt changes.

- The candidate state is unbounded history storage under another name.

- Results depend on one selected seed, prompt, model checkpoint, or manually interpreted run.

- The proposed mechanism causes only broad degradation rather than the predicted selective deficit.

- Restoration does not restore the effect or state hashes cannot be reproduced reliably.

## 9.2 Interpretation matrix

| **Observed result**                                                                              | **Permitted interpretation**                                                                        |
|--------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| No candidate beats biography or null controls                                                    | No evidence yet for useful bounded latent persistence; revise the mechanism or task.                |
| Latent condition beats null but not biography                                                    | The mechanism stores information, but explicit inheritance is sufficient.                           |
| Latent condition beats biography, but erasure and sham are nonspecific                           | Possible extra capacity or intervention artifact; causal continuity not established.                |
| Latent advantage disappears on erasure, returns on restoration, and swaps predict donor behavior | Evidence for causally load-bearing state carryover under the tested environment.                    |
| Combined process + latent condition adds a further effect                                        | Evidence that uninterrupted operation contributes functionally beyond inherited state in that task. |

## 9.3 Replication standard

- Hypotheses, primary endpoints, exclusion rules, and analysis code are fixed before unblinding.

- Negative and null results remain in the dataset.

- Fixtures, seeds, environment version, model hash, state schema, and runner version are archived.

- A skeptical reviewer is invited to break the no-memory baseline before a strong public claim.

- A versioned gate-decision record identifies the evidence reviewed, unresolved objections, reviewer disposition, and exact condition-map unblinding procedure.

- Public demos are separated from evidence and do not use emotionally loaded identity prompts.

# 10. Staged scope and resource constraints

| **Stage**                      | **Required achievement**                                                                            | **Permitted claim**                                            | **Resource posture**                                                                |
|--------------------------------|-----------------------------------------------------------------------------------------------------|----------------------------------------------------------------|-------------------------------------------------------------------------------------|
| Experimental Prototype 0.1     | One candidate Z_t survives controlled transitions and can be erased, restored, and swapped.         | A state-carryover mechanism works under defined conditions.    | Solo engineer; one small local model; short synthetic runs; frozen weights.         |
| POM v1                         | State-dependent behavior exceeds matched explicit-history controls and passes causal interventions. | The system exhibits measurable causal functional continuity.   | Still feasible solo with selective cloud runs and external review of the benchmark. |
| POM v2                         | Typed memory, goals, self-model, lineage, and reversible learning produce stable development.       | The system implements persistent artificial self-organization. | Several months; broader compute; likely specialist collaboration.                   |
| Consciousness-relevant program | Multiple theory-linked mechanisms show selective dissociations and converging evidence.             | Substantive consciousness-relevant evidence, not proof.        | Separate program; external researchers and independent replication required.        |

## 10.1 Low-budget design rules

- Prefer a small inspectable local model over a more eloquent closed model.

- Freeze weights and adapters until state-channel causality is established.

- Use synthetic ground-truth tasks and automated scoring before expensive open-ended environments.

- Run progressive horizons and targeted ablations rather than broad hyperparameter sweeps.

- Treat frontier models as coding and critique assistants, not as independent evidence or primary consciousness evaluators.

- Do not require 72-hour uptime, rich memory databases, or long-term learning in the first experiment.

| The first victory is not that POM appears alive. It is that a bounded inherited state causes a measurable effect that disappears when the state is removed and cannot be recreated from the same explicit history. |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|

# 11. Boundary with the engineering roadmap

| **This architecture fixes**                                                           | **The forthcoming roadmap will choose**                                                              |
|---------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| The variables that must be separated and the interventions the platform must support. | Base model, framework, hardware, repository layout, state schema, and candidate Z_t implementations. |
| The matched conditions, null model, raw metrics, and falsifiers.                      | Concrete environment fixtures, scoring code, seed counts, and pilot power analysis.                  |
| Frozen-weight Prototype 0.1 and deferred capabilities.                                | Milestones, schedule, cloud budget, profiling, testing, and exit gates.                              |
| Lineage, snapshots, hashes, and solo blinding requirements.                           | Databases, serialization format, cryptographic choices, process supervisor, and failure recovery.    |

The roadmap must not silently expand Prototype 0.1 into the full parent vision. Any new component should be justified by a failed simpler experiment or a predeclared advancement gate.

# 12. References

\[1\] Huang, J.-t., Sun, K., Wang, W., and Dredze, M. (2025; revised 2026). On the Failure of Latent State Persistence in Large Language Models. arXiv:2505.10571.

\[2\] Dai, Z. et al. (2019). Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context. arXiv:1901.02860.

\[3\] Bulatov, A., Kuratov, Y., and Burtsev, M. S. (2022). Recurrent Memory Transformer. arXiv:2207.06881.

\[4\] Google Research (2025). Titans and MIRAS: neural long-term memory architectures.

\[5\] Packer, C. et al. (2023). MemGPT: Towards LLMs as Operating Systems. arXiv:2310.08560.

\[6\] Sumers, T. R., Yao, S., Narasimhan, K., and Griffiths, T. L. (2023). Cognitive Architectures for Language Agents. arXiv:2309.02427.

\[7\] Hu, E. J. et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685. Included as deferred plasticity context, not a Prototype 0.1 dependency.

End of POM Core Continuity Architecture v0.3.1
