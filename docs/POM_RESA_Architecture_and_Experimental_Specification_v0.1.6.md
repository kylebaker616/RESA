**POM**

Persistence of Mind

**RESA**

**Routed Episodic State Adapter**

**Architecture and Experimental Specification**

Version 0.1.6 \| 28 August 2026

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>CORE RESEARCH OBJECTIVE</strong></p>
<p>Construct and causally qualify the smallest bounded state architecture in which prior experience can survive hard context destruction, remain selectively addressable, and alter how later experience is routed, encoded, updated, and consolidated.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

Owner: Kyle Baker, Independent Researcher

Status: Pre-implementation architecture, governance, literature-contingency, recurrent-state-qualification, and August 18-28 memory-lifecycle amendment freeze adopted through v0.1.6; canonical R00/R01 may proceed and R02 remains blocked on the existing R01.5/KeyGeometry/resource gates. MoNe is registered as a separate fast-plastic POM carrier family, not a RESA-0 component.

# Document control

| **Field**           | **Value**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
|---------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Project             | POM - Persistence of Mind                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Document            | RESA Architecture and Experimental Specification                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Version             | 0.1.6                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Date                | 28 August 2026                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Status              | Pre-implementation architecture/governance/literature-contingency freeze with recurrent-state qualification and August 18-28 memory-lifecycle amendment. Canonical RESA execution order is unchanged. R02 remains blocked until R01.5 SELECTIVE_PASS, frozen oracle/read interface, KeyGeometry-v1, training/data-firewall freeze, and accepted Stage B forecast. RESA-3/M3 remains blocked on SQualification-v1. MoNe is registered only as a separate fast-plastic POM carrier arm and requires its own activation decision. |
| Primary dependency  | Paper 1B establishes a compact state-only carrier but exposes an arbitrary-binding/task-distribution boundary; LiveMem admission exposes a complementary composite-state dependency.                                                                                                                                                                                                                                                                                                                                           |
| Primary scope       | Bounded addressable episodic key/value state, selective oracle-qualified frozen-decoder read interface, deterministic raw boundary commit, learned consolidation, state-conditioned future write/allocation, optional compact contextual state, and prospectively registered memory-lifecycle diagnostics/contingencies. v0.1.6 additionally registers conditional memory-use, provenance/freshness, retrieval-experience, and fast-plastic MoNe-style carrier research without adding them to RESA-0.                         |
| Explicit exclusions | No claim of consciousness or identity; no unbounded cross-transition KV; no external retrieval database as canonical state; no full-backbone continual learning; no MoNe/TTT/fast-weight persistence inside canonical RESA-0 through RESA-3; no inference from a bespoke RESA null to the general impossibility of addressable persistent memory.                                                                                                                                                                              |
| Governing boundary  | POM Core Continuity Architecture v0.3.1 remains frozen. RESA is a candidate mechanism under the Latent Persistence Interface, not a replacement for Core semantics.                                                                                                                                                                                                                                                                                                                                                            |

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>INTERPRETATION RULE</strong></p>
<p>RESA is being designed because Paper 1B identified specific mechanism failures. Architectural novelty is secondary. Every borrowed component must earn its place by addressing a measured failure mode or a prospectively stated hypothesis.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

# Document map

**1. Executive decision summary**

**2. Evidence inherited from Paper 1B**

**3. Target phenomenon and operational definitions**

4\. Prior-art architecture audit

5\. RESA design principles

6\. Proposed architecture and state semantics

7\. Canonical state contract and byte budget

8\. RESA-0 through RESA-4 mechanism ladder

9\. Training and curriculum specification

10\. Experimental fixtures and control matrix

11\. Causal intervention program

12\. State-conditioned acquisition benchmark

13\. Gates, statistics, and stop rules

14\. Novelty boundary and permitted claims

15\. Implementation work packages and reproducibility

16\. Alternatives and deferred mechanisms

17\. Final recommendation

References and internal project sources

# 1. Executive decision summary

RESA should be developed as a separate, prospectively governed mechanism-development study. It must not be presented as a rescue of the released δ-mem checkpoint after the Paper 1B EpisodicBinding stop. The design is motivated by a coherent empirical pattern: compact recurrent or associative state can carry useful history, but homogeneous compression is vulnerable to interference and exact-recall failure; persistent memory becomes more powerful when it is addressable, selectively editable, and allowed to change future memory access rather than merely emit a residual readout. \[POM-1B; 1-12\]

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>RECOMMENDED CORE ARCHITECTURE<br />
A frozen decoder-only LLM is augmented with (1) a bounded addressable episodic state E containing trajectory-written dynamic keys and values plus tiny occupancy/strength state; (2) fixed learned anchors A_i that identify stable physical slots but are shared parameters rather than inherited state; (3) an oracle-qualified and prospectively frozen decoder read interface; (4) a deterministic Fixed Raw Commit baseline followed by a separately tested learned boundary consolidator Cψ; (5) explicit inherited-state-conditioned future allocation/routing; and, only after those components qualify, (6) a small shared global recurrent state S, initially Gated DeltaNet-2. Ordinary KV, text history, and runtime/session state are destroyed at accepted boundaries.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

| **Decision**                  | v0.1.6 choice                                                                                                                              | **Why**                                                                                                                                                                                                                                                                                                                                                                                     |
|-------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Episodic carrier              | Small fixed slot bank with static anchors + dynamic trajectory-written keys/values                                                         | Directly targets δ-mem arbitrary-binding/interference failure while separating stable physical slot identity from trajectory-specific cue/content. G-MemLLM motivates gated latent banks; PMNet motivates static learned anchors. \[3,9\]                                                                                                                                                   |
| Write rule                    | Sparse/gated G-Mem-style write as baseline                                                                                                 | Already demonstrated on frozen LMs; avoids inventing a writer before establishing the POM lifecycle.                                                                                                                                                                                                                                                                                        |
| Boundary operation            | Deterministic Fixed Raw Commit baseline, then learned shared Consolidator                                                                  | A literal fixed commit gives an interpretable baseline. Consolidator shows learned boundary transformation can matter strongly under conflicting updates, but the learned operator must earn admission. \[10\]                                                                                                                                                                              |
| Access policy                 | Dynamic K supports content lookup at RESA-0; persistent E may alter future allocation/write routing only from RESA-2                       | Prevents RESA-0 from degenerating into static-anchor hashing while preserving a clean later test of access state: whether inherited history changes how new experience is organized.                                                                                                                                                                                                        |
| Global state                  | Add only after E + routing qualify; GDN2 first                                                                                             | GDN2 separates erase and write and is a natural compact temporal state; plain recurrence remains an ablation, not the whole memory solution.                                                                                                                                                                                                                                                |
| Read path                     | Selective multi-binding oracle-qualified at R01.5 and frozen before RESA-0; simple qualified interface first, DART-style decoded K/V later | Jeong shows low-capacity persistent-memory performance depends strongly on injection/read inductive bias. R01.5 must prove selective use of several simultaneously installed bindings and single-slot causal specificity before the writer can be blamed for later failure. \[14\]                                                                                                          |
| Echo/SKA                      | High-priority alternative E mechanism, not core v0.1.3                                                                                     | Excellent constant-state associative recall; native overwrite/episode-level surgery is less natural than slots.                                                                                                                                                                                                                                                                             |
| Topology/phasors              | Deferred                                                                                                                                   | Tensor Memory and PMNet offer useful structure/stability ideas, but complexity should be activated only by observed allocation or optimization failures.                                                                                                                                                                                                                                    |
| Baseline comparators          | Plain G-Mem-like slot bank + matched homogeneous-state comparator                                                                          | Separates RESA-specific organization from known addressable latent-memory capability and from a similarly trained non-addressable state. Released δ-mem remains an external Paper 1B comparator, not a training-matched baseline. \[1,3\]                                                                                                                                                   |
| Acquisition identification    | Crossed H×C design with write-freeze, pre-C restore, and targeted mediation where feasible                                                 | Different post-C states are not enough because histories already differ. The strong claim requires identifying the incremental effect of C and showing that C-induced persistent updating mediates it.                                                                                                                                                                                      |
| Generality / replication      | M6 naturalistic replication is load-bearing; second frozen-decoder family is conditional M7 after a strong first-backbone result           | Prevents a synthetic-only or single-decoder result from being promoted into an architecture-general claim while avoiding unnecessary compute before the mechanism has qualified.                                                                                                                                                                                                            |
| Mechanism-development posture | Create RESA prospectively after Paper 1B; do not reinterpret it as a rescue or as a replacement for external mechanism qualification       | Paper 1B intentionally adopted an externally validated carrier to isolate causal qualification. Its own outcome and follow-up logic separate later mechanism development as a new question once the released carrier reaches a measured arbitrary-binding boundary. A bespoke RESA null therefore receives a narrower interpretation than a released-mechanism null. \[POM-1B-ACT; POM-1B\] |
| Compute/time governance       | Stage-gated accelerator-hour + dollar ceilings; recalibrate from measured R00/R01.5 throughput before writer training                      | RESA trains new memory-side modules and is materially more resource-intensive than Paper 1B inference-only qualification. Authorization ceilings prevent the full R00-R15 roadmap from becoming an implicit commitment and force each later mechanism to earn both scientific and resource continuation.                                                                                    |

The central scientific target is stronger than recall:

*history → inherited internal organization → different processing of the same new experience → different successor organization*

The most important RESA experiment therefore tests whether two valid inherited states formed by different histories cause the same subsequent event to be encoded differently in a preregistered, donor-sensitive way. If that effect survives hard context destruction and component swaps, RESA would demonstrate persistent history-dependent organization rather than merely persistent information.

## 1.1 v0.1.1 design-freeze amendment

A skeptical design review identified several unresolved choices that were scientifically load-bearing rather than merely implementation details. v0.1.1 adopts the following prospective freezes before RESA-0 training:

- Episodic state E now contains trajectory-written dynamic keys and values; static A_i remain shared parametric slot anchors rather than the sole lookup address.

- A new R01.5 oracle memory-interface qualification must prove that the frozen decoder can behaviorally use known memory before writer training; the selected read/injection path is then frozen.

- RESA-0 uses a deterministic Fixed Raw Commit baseline with explicit replacement semantics; “identity-ish” trainable merge rules are prohibited as the baseline.

- Consolidation and access-state claims require both same-checkpoint causal lesions and separately trained matched architectural baselines.

- Acquisition-v1 becomes a crossed history × common-event design that identifies the incremental effect of C and adds no-C/no-op-C, write-freeze, pre-C restore, and targeted C-induced-state mediation controls.

- Teacher-information boundaries, BPTT horizon/detach semantics, and gradient flow across Cψ are frozen prospectively; future probes may not leak into state formation.

- A G-Mem-like slot-bank comparator and a matched homogeneous-state comparator are mandatory before RESA-specific mechanism claims.

- Architecture-selection fixtures/seeds are firewalled from confirmatory fixtures before read-path, capacity, or mechanism selection begins.

These changes do not alter the central RESA objective, the 256 KiB compact-state ceiling, the hard no-KV inference boundary, the RESA-0→RESA-4 causal ladder, or POM’s claim limits. They narrow what a positive or negative result is allowed to mean.

## 1.2 v0.1.2 selective-addressability and generalization amendment

A second skeptical implementation-readiness review judged v0.1.1 coherent enough to implement but identified one useful strengthening and several claim/generalization clarifications. v0.1.2 adopts them before any R01.5 outputs or RESA-0 training are inspected:

- R01.5 now qualifies selective addressability, not merely injection sensitivity: one oracle bank must contain multiple simultaneous nonce bindings, and single-slot donor substitutions must change the targeted binding while leaving unrelated bindings stable.

- The oracle payload-construction rule is frozen as part of R01.5 and must bypass the learned RESA writer; the gate tests whether correctly structured memory can be selectively consumed by the frozen decoder interface.

- R01.5 distinguishes three failure classes prospectively: injection-sensitivity failure, content-use without selective addressability, and selective multi-binding success. Writer training remains blocked unless the third class qualifies.

- TBPTT wording is clarified: ordinary KV/text/session state is destroyed at every accepted boundary, while canonical state may retain autograd connectivity only within the preregistered short TBPTT window and is detached at the TBPTT boundary, not necessarily at every accepted transition.

- M6 naturalistic generalization is load-bearing for broad RESA claims. A conditional M7 second-backbone replication is added after a strong first-backbone M0-M6 result; it is not an early implementation blocker but is required before the strongest architecture-general claim.

- Any E/S dissociation is interpreted as a selectively dissociable function of engineered state classes, not evidence that the model spontaneously developed biological episodic/global-memory systems.

- No further architecture expansion is authorized merely by speculative appeal. DART, Echo, topology, phasors, Mamba-3, TTT, and other deferred mechanisms remain gated by the already registered failure conditions.

These changes strengthened the next empirical gate without reopening RESA’s core architecture. At the v0.1.2 stage, the document was adopted as the final pre-implementation architecture freeze unless new evidence or an implementation-blocking contradiction required a versioned amendment; v0.1.3 later adds governance/resource clarification without reopening that architecture.

## 1.3 v0.1.3 mechanism-development and resource-governance amendment

A third pre-implementation review accepted the v0.1.2 architecture but identified two governance gaps that should be resolved before engineering spend begins: the document should explicitly explain why a custom RESA mechanism is scientifically authorized after Paper 1B deliberately chose an adopt-rather-than-invent posture, and it should restore concrete compute/time authorization gates comparable in spirit to Paper 1B. v0.1.3 makes no architectural change.

- Mechanism invention is now explicitly authorized as a separate study question. Paper 1B adopted an externally validated mechanism because its question was causal qualification of an already-established carrier; after the released delta-mem state showed a clean lifecycle effect but failed the arbitrary-binding bridge, the next question legitimately became which bounded state organization can overcome that measured boundary. \[POM-1B-ACT; POM-1B\]

- RESA is not a post-hoc rescue of the released delta-mem checkpoint. It is a prospectively governed mechanism-development program with independent baselines, state/interface positive controls, stop rules, and confirmatory firewalls. A RESA failure therefore constrains only the tested architecture, optimization, backbone/interface, capacity, data regime, and authorized budget; it does not establish that addressable persistent state is impossible.

- Consolidator is retained as the strongest access-state precedent, but its scale/domain mismatch is made explicit: the reported routing result comes from an approximately 30M-parameter custom PMNet on a controlled two-segment synthetic mapping task, not a frozen multi-billion-parameter language model. RESA-2 is therefore a cross-architecture/domain generalization test of the access-state hypothesis, not an implementation of an already validated LLM-scale result. \[10\]

- Compute governance is restored as a formal part of the study. Accelerator-hours and dollars are both hard authorization ceilings, wall-clock ranges are planning estimates rather than promises, and R00/R01.5 must replace provisional forecasts with measured throughput and current provider pricing before R02 is authorized.

- No stage is automatically authorized because the prior work package exists. Advancement requires both the scientific gate and the corresponding resource gate; exceeding either ceiling requires a new written decision before additional spend.

v0.1.3 therefore freezes governance rather than adding capability. The architecture, R01.5 selective-addressability gate, RESA-0 through RESA-4 mechanism ladder, canonical-state contract, M6/M7 generalization structure, and deferred-mechanism rules remain unchanged from v0.1.2.

## 1.4 v0.1.4 memory-lifecycle and new-prior-art amendment

A fourth pre-implementation literature audit asked a broader question than the earlier RESA reviews: not merely which architecture is most likely to pass the next POM causal test, but which memory principles are most likely to scale toward genuinely long-lived functional memory. The audit adds newly relevant 2025-2026 work on sparse routed memories, scalable sparse address spaces, direct state optimization, historical state anchors, contextual validity, memory admission/retention, consolidation failure, stability-plasticity, and lifecycle benchmarking. v0.1.4 does not replace the RESA-0 core or enlarge the confirmatory architecture. It registers diagnostics and matched development arms so promising prior art can be tested without turning the study into an uncontrolled architecture search.

- Canonical RESA-0 remains the minimal dynamic-K/V episodic bank with the already frozen read gate, gated writer, Fixed Raw Commit, and hard POM boundary. Raven is not substituted wholesale for RESA-0.

- Raven/MoM/RAM-Net motivate SparseRoute-v1, a mandatory matched development comparator that tests sparse isolated writes while preserving RESA state semantics and the same frozen decoder/read path.

- A mandatory pre-R02 KeyGeometry-v1 diagnostic measures whether confusable cues are separable and paraphrases appropriately cohere at the selected frozen-LM tap. A learned pattern-separation projection or sparse address coding is activated only by a preregistered geometry failure.

- GradMem motivates DirectEOpt-v1, a development-only state-existence diagnostic after R01.5 SELECTIVE_PASS plus forward-writer failure. It optimizes only canonical E under the frozen qualified reader; it is not silently inserted into the confirmatory RESA mechanism.

- Context/validity/trust-gated retrieval is registered as a later isolated hypothesis, separate from RESA-2 write/allocation routing. RaMem, C-GAR, FocusMem, TokenMem, and PersistBench motivate this branch.

- SDM, RAM-Net, and FwPKM become scalable-E candidates only after small E demonstrates a measured capacity/interference ceiling. No current scalable mechanism is declared the winner prospectively.

- Slow plastic adaptation A_t remains outside fast latent Z_t and under the existing Paper 2/developmental-adaptation ontology. Palimpsa, FwPKM, MIRAS/Nested-Learning-style mechanisms are prior art for later work, not hidden RESA state.

- Consolidation is constrained by a new provenance rule: derived slow abstractions must not silently erase the evidential episodes on which they depend during the research program. Continuous consolidation is treated as a hypothesis requiring explicit validation, not an assumed improvement.

- Memory evaluation is extended from final-answer recall toward a lifecycle view: one-shot formation, separation/completion, contextual validity, selective revision, admission/retention, null retrieval, capacity pressure, consolidation provenance, and history-conditioned acquisition. The separate POM Memory Lifecycle Benchmark v0.1.1 operationalizes these development tests.

- The existing resource ceilings do not increase. New diagnostics/comparators consume the already authorized stage budgets; any upward resource change requires a new decision record.

## 1.5 v0.1.5 recurrent-state qualification and expectation-recalibration amendment

A fifth pre-implementation review accepted the v0.1.4 architecture/lifecycle program but identified two issues that should be frozen before implementation: (1) the outside-view literature should lower the planning expectation of an uninterrupted M0-M6 pass, because strong published systems still report partial failures on the same subproblems RESA must combine; and (2) the optional recurrent context/access state S needs its own qualification gate before M3 because raw frozen Mamba states can exhibit severe anisotropy/collapse, while causal work on recurrent writes shows that raw geometry alone is not a sufficient criterion for functional usefulness. v0.1.5 adds no new RESA-0 component and changes no confirmatory endpoint below M3.

- Lost in State Space (arXiv:2605.00253) is added as a direct warning against assuming that a raw recurrent state automatically provides a useful semantic/context geometry: in frozen Mamba-130M, the raw final SSM state is extremely anisotropic and fails a CoLA probe, while post-projection token outputs remain substantially more informative. \[43\]

- WriteSAE (arXiv:2605.12770) is added as complementary causal evidence that write-shaped interventions inside Gated DeltaNet/Mamba-family recurrent state can produce precise downstream effects. \[44\] Therefore raw-state anisotropy is a warning signal, not by itself a rejection criterion.

- SQualification-v1 is mandatory after an S candidate is trained in development and before any M3 confirmatory interpretation. It separately measures raw-state geometry, functional discrimination through the actual trained readout/router, and donor-specific causal use with E/current inputs held fixed.

- SQualification-v1 can fail for non-discriminative readout or causal inertness. Severe anisotropy/low effective rank is reported as a geometry warning and may motivate redesign, but does not by itself fail S if the trained readout and valid-donor interventions demonstrate the preregistered function.

- GDN2 remains the first conditional S operator and Mamba-3 remains the registered alternative. The new gate qualifies the exact trained operator rather than generalizing from one frozen Mamba model to all recurrent state-space mechanisms.

- Expectation calibration is explicit: full first-pass M0-M6 success is an upside scenario, not the planning assumption. Early stopping at R01.5, M0, M1, or M2 can still be a complete and publishable mechanism-localization result if the corresponding gate is executed prospectively and the null is scoped to the tested configuration.

- No subjective success probability becomes a preregistered pass criterion, and the existing accelerator-hour/dollar ceilings are unchanged. The amendment changes interpretation/governance, not thresholds or authorized spend.

## 1.6 v0.1.6 August 18-28 memory-governance and fast-plastic-carrier amendment

A sixth literature-contingency review covering work released after the v0.1.5 cutoff reinforces the existing memory-lifecycle thesis rather than invalidating the canonical RESA-0 causal experiment. v0.1.6 therefore adds prior-art coverage, lifecycle diagnostics, and one separately governed carrier family while leaving R01.5, RESA-0, M0, M1, M2, the 256 KiB RESA compact-state ceiling, and all existing confirmatory thresholds unchanged.

- MoNe (arXiv:2608.17616) is added as a high-priority separate fast-plastic carrier family: a fully frozen Transformer can sequentially compile context into reusable fast-weight neural memory and later generate memory-derived K/V without rereading the history. MoNe is not inserted into RESA-0; its complete fast-weight/update state must be separately censused and qualified under POM before any continuity claim. \[45\]

- MemTrapBench and Memory Is Not Always Needed strengthen the registered ContextValidityRead hypothesis: correct/relevant memory can still harm reasoning, and useful memory injection is input-, layer-, and stage-dependent. The mature reader therefore requires an explicit null/suppress-memory action plus prospectively isolated tests of whether, where, and how strongly memory enters computation. \[46,53\]

- Weighted Memory Tree and MemGuard strengthen later Admission/Retention governance by treating retention and verifier-derived confidence/uncertainty as persistent lifecycle signals. They motivate baselines and metadata diagnostics, not an automatic expansion of the canonical RESA slot state. \[47,48\]

- Dual-Layer Agentic Memory and Recuris independently support heterogeneous fast/working/experiential versus slower skill/parametric memory organization. They are primarily Paper-2/hybrid-memory precedents and do not authorize mixing slower adaptation A_t into fast latent RESA Z_t. \[49,54\]

- EARM registers retrieval experience itself as a possible future trajectory-dependent access-policy state: a long-lived agent may learn not only content but which memories tend to be useful for which queries. No new R_t carrier is added now; any future access-policy state must be explicitly censused if activated. \[50\]

- The Compaction Cliff and Stale Constraints add typed-retention and freshness/supersession requirements to lifecycle evaluation. Semantic relevance alone is insufficient when memory types require different fidelity or when a historically accurate memory has ceased to be current. \[51,55\]

- DG-Mem and Recuris further support separating exemplar/episodic, schema/skill, and working-state functions at the system level, while remaining external/harness memory rather than evidence that the RESA latent carrier itself should contain every memory class. \[52,54\]

- The active RESA engineering roadmap is intentionally not reordered by this amendment. The new papers are registered as interpretation, later lifecycle tests, and separately activated mechanism families; the immediate empirical question remains whether a small addressable E can be learned and causally qualified under the already frozen hard-boundary protocol.

# 2. Evidence inherited from Paper 1B

## 2.1 δ-mem: strong carrier isolation, narrow behavioral compatibility

Paper 1B’s δ-mem study established an unusually clean compact state channel. The complete canonical trajectory-dependent state was 4,608 logical bytes: 36 BF16 tensors of shape \[1, 8, 8\]. It was deterministically serialized, hashed, restored in a separate process, and manipulated under erase, randomize, write-freeze, copy/swap, and sham plumbing while ordinary KV, prior text, session objects, and other forbidden carriers were excluded. \[POM-1B\] This directly complements the δ-mem paper, which describes an 8×8 online associative matrix coupled to a frozen full-attention backbone through low-rank attention corrections. \[1\]

On the prospectively frozen held-out HotpotQA lifecycle test (N=64), valid inherited state achieved mean answer F1 0.1597 versus 0.0531 for each registered null, with a paired advantage of 0.1066 and bootstrap 95% CI \[0.0438, 0.1772\]. However, the effect was sparse at the row level (9/64 improvements and 55/64 ties). Most importantly for mechanism development, the same released state scored 4/64 = 6.25% on a 16-way arbitrary EpisodicBinding bridge, exactly chance, so the donor-lineage battery was not reached. \[POM-1B\]

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>DESIGN IMPLICATION</strong></p>
<p>RESA should preserve δ-mem’s virtues - boundedness, direct numerical coupling, clean serialization, and intervention readiness - while explicitly targeting the missing capability: interference-resistant arbitrary binding and selective revision.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 2.2 LiveMem: useful composite memory, insufficient isolated recurrent carrier under POM

LiveMem defines state continuity under context turnover and trains a recurrent memory path to remain load-bearing while a bounded ordinary KV working window turns over. \[2\] In the POM admission, native source-proximal utility and fresh-runtime recurrent-state serialization passed, but the strict state-only lifecycle did not: valid isolated recurrent state did not outperform the registered zero/random controls, producing the active FAIL_POM_LIFECYCLE classification. \[POM-LM\] This does not refute LiveMem’s native hybrid system; it implies that useful continuity may sometimes be distributed across interacting state classes.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>DESIGN IMPLICATION</strong></p>
<p>RESA should not assume that one homogeneous recurrent tensor is the natural unit of memory. The architecture should permit distinct bounded state roles while still keeping the full cross-boundary canonical carrier explicit and experimentally separable.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 2.3 What the two results jointly constrain

- Compact state can be a genuine causal carrier; state size alone is not the central obstacle.

- Training distribution matters: a mechanism trained for ordinary long-context utility may not become load-bearing under complete context severance.

- Associative/recurrent compression and exact arbitrary episodic binding are different problems.

- The state should be trained under the same hard boundary it will face at inference.

- The eventual mechanism should expose naturally separable components so donor-specific interventions can test function rather than generic degradation.

# 3. Target phenomenon and operational definitions

## 3.1 Target phenomenon

RESA is not intended merely to improve a long-context benchmark. The target is a bounded state whose current organization depends on causal history and whose organization changes the transformation applied to later experience. The strongest form is:

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>H_A -&gt; Z_A H_B -&gt; Z_B<br />
\ /<br />
\-- destroy all history-/<br />
<br />
Present identical novel event C:<br />
F(Z_A, C) -&gt; Z_AC<br />
F(Z_B, C) -&gt; Z_BC<br />
<br />
Then destroy context again and test whether Z_AC and Z_BC produce<br />
preregistered, history-appropriate differences - and whether selective<br />
state-component swaps transfer those differences.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 3.2 Definitions

| **Term**                      | **Operational definition**                                                                                                                                                                                                                                                               |
|-------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Persistent content state      | Inherited numerical state from which historical information can later be retrieved.                                                                                                                                                                                                      |
| Access state                  | Inherited numerical state that causally changes which locations future inputs read or write, not merely what value is returned after a location has already been selected.                                                                                                               |
| Episodic state E              | Fixed-capacity, individually addressable trajectory-specific state. Each occupied slot contains a dynamic key K_i and value V_i plus tiny occupancy/strength metadata. E is intended for one-shot bindings, revisions, exceptions, and selectively transplantable episode-level content. |
| Global state S                | Fixed-capacity compressed recurrent state intended for temporal context, mode, unresolved structure, and global modulation; not required to store every episodic association.                                                                                                            |
| Static anchor A_i             | Learned parameter that identifies a stable physical slot/allocation prior. It is shared across lineages and is not part of inherited POM state. It must not substitute for trajectory-written content addressing.                                                                        |
| Transient write state P       | Within-transition accumulator/STM written from current context. It is consumed at the boundary and then destroyed; it is never allowed to become undeclared cross-transition state.                                                                                                      |
| Boundary consolidator Cψ      | Learned shared operator that transforms transient routed writes before they update persistent E/S.                                                                                                                                                                                       |
| State-conditioned acquisition | A condition in which identical new input produces different successor state because inherited state changes routing, writing, consolidation, or interpretation.                                                                                                                          |
| Canonical state Z             | Every declared trajectory-dependent numerical object allowed to cross an accepted POM boundary. No hidden cache, text history, or session object is permitted outside it.                                                                                                                |
| Dynamic episodic key K_i      | Trajectory-written cue/address representation inside canonical E. It enables later content-sensitive lookup of arbitrary novel associations after history is destroyed.                                                                                                                  |
| Fixed Raw Commit              | Deterministic RESA-0 boundary rule: touched slots are replaced by their routed transient key/value proposal; untouched slots are preserved exactly. It has no trainable merge gate and no horizon-growing accumulation.                                                                  |
| Oracle memory-interface gate  | Development-only positive control that manually installs known memory content and verifies that the frozen decoder can behaviorally use it through a candidate read/injection path before any writer is trained.                                                                         |

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>NON-CLAIM</strong></p>
<p>A positive RESA result would establish a stronger form of causal functional continuity or history-dependent organization under tested conditions. It would not establish consciousness, personhood, subjective experience, or metaphysical numerical identity.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

# 4. Prior-art architecture audit

The purpose of this audit is not to collect impressive mechanisms. It is to identify which established component best addresses each observed POM failure while preserving causal interpretability. Most 2026 works below are preprints; Echo is an ACM CAIS 2026 paper, and MemoryLLM is peer-reviewed ICML/PMLR work. Evidence maturity is therefore recorded separately from architectural relevance.

## 4.1 G-MemLLM: baseline for frozen-LM addressable latent slots

G-MemLLM pairs a frozen LLM with a trainable fixed latent memory bank M in R^(S×D_m). Memory slots act as queries over newly encoded experience and are updated with a GRU-style gate, M_new=(1-g)⊙M_old+g⊙M_attended. The method reports gains from GPT-2 through Llama-3.1-8B on HotpotQA and ZsRE. \[3\] The paper explicitly describes itself as a machine-learning course project, so the empirical claims should be treated as useful but not as mature independent consensus. \[3\]

RESA borrows the minimum useful premise: a frozen conventional decoder can learn to read and write a bounded latent bank through a small trainable interface. RESA does not borrow G-MemLLM’s scale, does not assume its benchmark results imply POM state sufficiency, and should avoid making dynamic content the only stable address. PMNet’s static-anchor idea provides a cleaner separation between location and content.

| **G-MemLLM element**       | **RESA decision**              | **Rationale**                                                                                        |
|----------------------------|--------------------------------|------------------------------------------------------------------------------------------------------|
| Fixed latent slots         | Adopt as RESA-0 E-state        | Direct addressability targets arbitrary binding.                                                     |
| GRU-style gated update     | Adopt as first writer baseline | Proven simple selective update; allows preserve/overwrite behavior.                                  |
| Frozen LLM                 | Adopt                          | Preserves POM’s strong attribution control.                                                          |
| Large slot counts          | Do not copy                    | POM prioritizes bounded causal state; begin at small capacity and scale only if justified.           |
| Content-as-address         | Modify                         | Use static anchor + dynamic state so changing content does not destroy the stable address reference. |
| Ordinary CLM training only | Modify                         | Train under hard resets; combine dense distillation and explicit memory-pressure fixtures.           |

## 4.2 HOLA: strongest justification for separate compressive and episodic stores

HOLA starts from the exact trade-off exposed by δ-mem: a fixed recurrent state is efficient but lossy when many key-value associations compete. It retains the usual delta-rule recurrent state and adds a bounded exact KV cache for associations that should not be forced through compression. At 32k on RULER S-NIAH-1, HOLA reports 0.58 accuracy versus 0.14 for the matched GDN recurrent state and 0.24 for a recency-cache control. \[5\]

RESA adopts the principle, not HOLA’s cross-boundary KV representation. Ordinary KV pairs remain prohibited as the canonical POM carrier. The RESA episodic lane instead keeps opaque, bounded, trainable numerical slots inside Z. HOLA is therefore the clearest prior-art argument for the design principle: “do not make every historical association compete for representation inside one recurrent state.”

## 4.3 PMNet: stable address anchors and explicit routed state

PMNet combines a hierarchical explicit memory tree, fixed learnable semantic anchors, phasor-valued recurrent contents, hard top-1 tree traversal, soft writes within visited groups, and segment-aware gradient normalization. Its key architectural separation is particularly relevant: learned memory embeddings E provide stable addressing anchors, while dynamic memory state M changes with experience. \[9\] PMNet reports near-100% exact retrieval in its controlled Copy-Paste task using an 85-slot hierarchy, and releases code. \[9\]

RESA should borrow static anchors immediately because they improve both engineering and causal semantics: anchors are parameters shared by every lineage, while only dynamic content is inherited and transplanted. This makes donor-state swaps easier to interpret. RESA should defer phasor dynamics and hierarchical topology unless flat-slot training exhibits the corresponding instability or capacity failure.

## 4.4 Consolidator: the central access-state precedent

Consolidator extends PMNet with an explicit STM-to-LTM boundary. A shared slot-local learned transform Cψ converts occupied routed STM into LTM; the KV cache and STM are then cleared. Retained LTM remains readable and is additionally fed into future routing as an experience-dependent offset. The paper explicitly distinguishes LTM as content state from LTM as access state. \[10\]

*base routing: a = u + e \| direct LTM routing: a = u + e + L*

The most important ablation is causal and selective. With learned consolidation and the same LTM read path, direct LTM-conditioned routing raises updated-mapping recall from 44.38±1.94% to 87.02±1.76%, while immediate STM recall remains 89.90% in both conditions. A same-checkpoint learned-versus-identity boundary intervention yields 87.02±1.76% after the second conflicting write versus 18.32±0.04% for identity accumulation. Correct LTM yields 87.02%, while a same-format mismatched experience falls to 9.30±0.24% and fresh LTM to 11%. \[10\]

Transfer-risk boundary: Consolidator does not establish this effect at RESA scale. Its reported evidence is a mechanism-level proof of concept in an approximately 30M-parameter custom PMNet on a controlled two-segment synthetic mapping task. It does not show that persistent-state-conditioned routing remains learnable or useful when attached to a frozen pretrained decoder LLM or under natural-language memory loads. RESA-2 should therefore be interpreted prospectively as a cross-architecture and cross-domain generalization test of the access-state hypothesis. A negative RESA-2 result would constrain the tested RESA implementation; it would not invalidate Consolidator or the access-state concept generally. \[10\]

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>RESA DECISION<br />
Learned boundary consolidation and explicit persistent-state-conditioned routing become core hypotheses, not decorative additions. They must be evaluated through direct on/off and learned-versus-Fixed-Raw-Commit interventions rather than assumed beneficial.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 4.5 Echo/SKA: fixed-state associative recall as an alternative E operator

Echo replaces attention retrieval with Spectral Koopman Attention (SKA), which accumulates streaming sufficient statistics and retrieves from O(r²+rP) state without a KV cache. At 50M scale on the authors’ Multi-Query Associative Recall experiments, Mamba-2 remains around chance (~3%) while Echo reports 100% on every tested configuration, including 32 key-value pairs separated by 4,096 distractor tokens. \[6\] Echo is therefore unusually relevant to the specific δ-mem arbitrary-binding failure.

RESA should not make SKA the default persistent episodic store because its aggregated sufficient statistics do not naturally expose episode-level selective erase, overwrite, or donor surgery. It should be a high-priority alternative E arm under the same POM lifecycle. If SKA dramatically outperforms slots on binding while losing selective editability, that itself is a useful trade-off result.

## 4.6 DART: query-dependent structure decoded from recurrent state

DART interprets Mamba-2 chunk states as compressed associative KV memories, decodes token-conditioned keys and values from them, and performs state-memory attention. It substantially improves retrieval over Mamba-2 and reduces inference-cache size relative to matched attention, but still retains a length-dependent set of chunk memories. \[7\] Therefore DART itself does not satisfy RESA’s strongest bounded-state requirement.

RESA should borrow the read-path hypothesis: a stored slot need not emit only one fixed residual. A query-conditioned decoder can expose different key/value structure from the same slot depending on the present query. This becomes RESA-4 after simple slot retrieval has qualified.

## 4.7 Tensor Memory: topology and locality as a deferred allocation bias

Tensor Memory attaches a fixed-size recurrent 3D tensor to Transformer blocks. Tokens predict a continuous write location and width, deposit content locally with a Gaussian-weighted soft write, update memory with local interactions and gated recurrence, and read by continuous sampling. \[8\] The 3D geometry is motivated heavily by image/video structure, so literal voxel memory is not justified for RESA language memory.

The transferable principle is narrower: fixed topology + learned location + local updates. RESA should activate this only if flat slots exhibit destructive collisions or unstable global write diffusion.

## 4.8 Gated DeltaNet-2 and Mamba-3: candidates for global compressed state S

Gated DeltaNet-2 decouples the amount of old content erased from the amount of new value written using separate channel-wise gates, directly addressing a weakness of earlier delta-rule state editing. At 1.3B parameters the authors report strong language and long-context retrieval results relative to Mamba-2, Gated DeltaNet, KDA, and Mamba-3 variants. \[11\] This erase/write separation maps naturally onto changing temporary assignments without globally clearing unrelated state.

Mamba-3 improves recurrence through a more expressive discretization, complex-valued state updates for richer state tracking, and a MIMO formulation. \[12\] It is a strong alternative if global-state expressivity is the limiting factor, but it does not remove the fundamental bounded-compression/addressability trade-off. RESA should therefore test GDN2 first for S and reserve Mamba-3 as a preregistered operator alternative, not mix operators adaptively after seeing outcomes.

## 4.9 AHN and MaLoRA/MaRA: frozen-backbone integration precedents

AHN demonstrates that Mamba2, DeltaNet, and Gated DeltaNet memory modules can be trained alongside frozen Qwen backbones. Importantly, AHN’s ablation finds self-distillation from the full-attention teacher more effective than ordinary next-token CE alone, supporting a dense teacher signal for a small memory sidecar. AHN still keeps a sliding lossless KV window and therefore is not a direct POM state-only substrate. \[4\]

MaLoRA shows a different frozen-backbone integration: Mamba recurrence makes low-rank adaptation token-state-dependent, while MaRA maintains cross-segment Mamba state to select relevant segments. Across Qwen-2.5-7B, Llama-3.1-8B and Gemma-2-9B, the family reports consistent multi-hop QA gains over LoRA. The authors also show large divergence between stateful and stateless Mamba modulator outputs, confirming that recurrence is functionally used. \[13\] RESA borrows this as engineering precedent that trajectory-dependent state can modulate a frozen LM, not as an episodic-memory solution.

## 4.10 Jeong, MemoryLLM and M+: additional scope constraints

Jeong compares six trained persistent-memory interfaces on a frozen decoder-only GPT-2 and reports that at low capacity, cross-attention, Hebbian memory, and slot-based sparse write substantially outperform weaker injection paths; at higher capacity the gap narrows. \[14\] This supports treating read/write inductive bias as a first-class experimental variable rather than assuming capacity alone fixes memory.

MemoryLLM establishes a large self-updatable latent memory pool integrated into an LLM, while M+ adds a co-trained retriever after the original latent memory’s retention degrades at longer horizons. \[15,16\] These works reinforce a broader pattern: persistent latent content becomes more useful when paired with explicit access machinery. RESA differs by requiring the bounded inherited object itself to remain intervention-ready under hard context severing and donor-state substitution.

## 4.11 Borrowed-mechanism versus RESA contribution matrix

| **Established ingredient**                                    | **Closest prior art** | **RESA borrows**                                                   | **RESA does not claim**                                          |
|---------------------------------------------------------------|-----------------------|--------------------------------------------------------------------|------------------------------------------------------------------|
| Frozen-LM latent bank                                         | G-MemLLM; Jeong       | Small trainable reader/writer around frozen decoder                | First frozen LLM with persistent latent memory                   |
| Dual-store memory                                             | HOLA; AHN             | Separate compressed/global state from high-fidelity episodic state | First hybrid compressive + exact/addressable memory              |
| Stable addressing                                             | PMNet                 | Static learned anchors separated from dynamic inherited content    | First learned memory addresses                                   |
| Boundary consolidation                                        | Consolidator          | Learned state transition at hard reset                             | First memory consolidation operator                              |
| Persistent access state                                       | Consolidator          | Inherited memory conditions future slot selection                  | First state-conditioned routing                                  |
| Constant-state associative recall                             | Echo/SKA              | Alternative episodic operator arm                                  | First KV-free associative memory                                 |
| Query-decoded latent retrieval                                | DART                  | Later decoded K/V read from fixed slots                            | First attention over recurrent state                             |
| Local/topological writes                                      | Tensor Memory         | Possible structured slot topology if collisions justify it         | First fixed structured memory                                    |
| Editable recurrent state                                      | GDN2                  | Global S operator with decoupled erase/write                       | Inventing delta-rule recurrence                                  |
| Expressive recurrent state                                    | Mamba-3               | Alternative S operator                                             | Inventing SSM state tracking                                     |
| Raw recurrent-state geometry is not guaranteed to be semantic | Lost in State Space   | Pre-M3 geometry/readout qualification for S                        | That anisotropy alone proves recurrent state is causally useless |
| Recurrent writes can support precise causal interventions     | WriteSAE              | Causal write/state intervention rationale for S qualification      | That WriteSAE validates RESA S or POM continuity                 |

## 4.12 Raven and Mixture-of-Memories: sparse isolated writes reduce interference

Raven maintains a fixed set of memory slots and uses learned input-dependent routing so only a selected subset is decayed and updated at each step. This directly targets the dense-state interference failure that motivated RESA, and the paper reports strong long-context recall and extrapolation. However, Raven is an end-to-end sequence mixer rather than a small canonical sidecar on a frozen decoder, and its harder multi-association retrieval still degrades. Mixture-of-Memories predates Raven in routing tokens among multiple independent recurrent memories, establishing that the general anti-interference principle is not new. \[20,21\] RESA therefore borrows the principle through a matched SparseRoute-v1 writer arm; Raven is not adopted wholesale and sparse routing is not allowed to obscure the simpler RESA-0 addressability test.

## 4.13 Sparse Delta Memory and RAM-Net: capacity can scale sparsely, but capacity is not the whole problem

Sparse Delta Memory replaces dense Gated-DeltaNet key/value outer-product state with sparse reads and writes into a much larger explicit state, showing that greater state capacity can improve in-context learning and long-context retrieval under iso-FLOP comparisons. RAM-Net similarly maps compact representations into high-dimensional sparse addresses to access a massive state while touching only a small subset. \[22,23\] These works strongly motivate sparse scalable E if fixed slots become capacity-limited. They do not establish that state size alone solves arbitrary compositional memory: difficult multikey retrieval remains challenging in SDM, and neither architecture has been qualified under POM hard-state transplantation. RESA therefore treats scalable sparse state as an evidence-triggered branch rather than a default increase in N.

## 4.14 GradMem: direct state optimization as a writer-diagnosis tool

GradMem removes original context at READ time and uses per-sample gradient descent to write context into a compact memory state, outperforming forward-only writers at matched memory size on associative retrieval and extending to natural-language tasks. \[24\] The published method includes its own meta-learning/training design, so it is not equivalent to RESA. Its key diagnostic value is narrower: after a qualified reader is proven, direct optimization can ask whether a useful canonical E state exists even when an amortized forward writer cannot discover it. v0.1.4 therefore registers DirectEOpt-v1 as a development-only diagnostic; any optimizer state that affects future computation must be censused, and the mechanism may not enter confirmation without a new decision record.

## 4.15 MARCH and Memory Caching: historical recurrent states are useful but growing banks are not strict-POM bounded

MARCH periodically snapshots cumulative recurrent states as content-routed state anchors; Memory Caching similarly caches historical RNN states and explores gated/sparse aggregation. \[25,26\] Both show that later queries can benefit from access to prior recurrent organizations rather than only the newest compressed state. Their effective memory grows with context, so neither is the default bounded RESA carrier. MARCH's proposed future hierarchy of partitions/consolidation/eviction is treated as a research proposal, not as validated evidence. Bounded state anchors may be revisited only if E/S cannot preserve useful gestalt/context under the fixed-state budget.

## 4.16 Prometheus Mind: memory-key geometry must be diagnosed before adding a separator

Prometheus Mind retrofits memory to a frozen Qwen3-4B and reports that some semantically distinct hidden representations were extremely close until a trained projection separated them; it also reports failure of monolithic end-to-end training and success with staged proxy objectives. \[27\] This makes key geometry a plausible failure mode for RESA, not a universal fact about frozen LMs. KeyGeometry-v1 therefore measures same-episode/paraphrase cohesion and confusable-episode separation at the actual selected tap. Pattern-separation projection P_sep or sparse address coding is activated only if the preregistered diagnostic shows that address geometry is materially limiting selective retrieval.

## 4.17 Contextual validity, trust, and dedicated memory read paths

C-GAR formalizes context-gated associative retrieval in which context reshapes the retrieval landscape; FocusMem separates stored content, state-conditioned readout, and a trust gate in a frozen GUI policy; TokenMem shows that a dedicated cross-attention memory-injection path can improve compliance with supplied knowledge in frozen LLMs; RaMem shows that content similarity alone is insufficient when memory validity depends on event time, participants, and other episodic conditions. \[28-31\] These works motivate a mature read rule containing content match, context relevance, validity/trust, and an explicit null-memory option. They do not alter RESA-2: inherited-state effects on future write/allocation remain a separate causal hypothesis. Read-side contextual gating is registered later as ContextValidityRead-v1.

## 4.18 Admission and retention are first-class memory operations

Hybrid Associative Memories stores explicit information that the recurrent predictor finds difficult, AURA learns to write only when an observation is predicted to alter the next action in a frozen policy, and MIRAS formalizes retention gating as an independent design choice alongside memory architecture, attentional bias, and memory-learning algorithm. \[32-34\] These works do not identify a universal importance function: surprise alone can preserve noise, while delayed utility may be unknowable at write time. RESA-0 therefore does not add a learned admission controller. Admission/retention becomes an evidence-triggered lifecycle experiment only after the basic episodic store works and real capacity/write pressure exists.

## 4.19 Consolidation can corrupt memory: preserve provenance and source evidence

Useful Memories Become Faulty When Continuously Updated by LLMs finds that repeated LLM consolidation of otherwise useful trajectories can first help and then degrade performance, sometimes below a no-memory baseline, while episodic-only retention remains competitive. \[35\] This does not invalidate Consolidator's latent boundary-transform result; the two studies test different mechanisms. Together they require a stricter long-lived-memory rule: consolidation is a learned hypothesis, not automatically beneficial, and slower abstractions should preserve source lineage or recoverable evidence rather than destructively replacing the episodes from which they were derived.

## 4.20 Stability-plasticity and fixed-state capacity limits

Palimpsa introduces metaplastic importance state to reduce destructive overwriting in associative recurrent memory, while Variational Linear Attention regularizes associative updates to stabilize state and preserve prior directions. \[36,37\] Both improve the stability of bounded associative memory, but neither removes finite-capacity limits. These mechanisms are more natural candidates for a future compact context/access S or later plastic state than replacements for explicit episodic E. Their presence reinforces the design principle that stability, capacity, and addressability are separate axes.

## 4.21 Lifecycle evaluation is a distinct research problem

MemOps argues that final-answer accuracy hides whether failure occurred during remember, update, forget, or later reconstruction; Memory-Managed Long-Context Attention similarly separates compression from explicit memory lifecycle control and reports that pure fixed-state or pure sparse routes fail different overwrite/version/no-write cases. PersistBench shows that persistent memory can also create cross-domain leakage and reinforcement of inappropriate prior context. \[38-40\] RESA therefore adds a dedicated Memory Lifecycle Benchmark program. It remains a development/diagnostic suite until separately frozen for confirmation; it is not used adaptively to redefine the primary M0-M7 endpoints after outputs are inspected.

## 4.22 Recurrent-state geometry versus causal state use: Lost in State Space and WriteSAE

Lost in State Space probes frozen Mamba-130M representations and reports a sharp distinction between the raw accumulated SSM state and the model's post-projection token outputs. The raw final state is severely anisotropic (reported mean pairwise cosine similarity 0.9999 on sampled unrelated sentences) and a CoLA probe on the raw state collapses to MCC 0.000, whereas mean-pooled/post-projection outputs from the same frozen backbone retain far more variation. \[43\] For RESA, this rules out the assumption that simply serializing a recurrent tensor guarantees a useful context/address geometry. It does not show that every GDN2/Mamba-3 state will fail, nor that a trained readout cannot extract useful causal information from an anisotropic state.

WriteSAE studies the native matrix-cache writes of recurrent/hybrid models including Gated DeltaNet and Mamba-2 and performs write-shaped causal substitutions rather than only passive probes. Its results show that structured interventions at recurrent write sites can preserve or install downstream behavioral effects even when the internal state is not naturally interpretable as a conventional semantic embedding. \[44\] Together, the two papers motivate a three-part qualification rule for RESA S: geometry is diagnostic, functional readout is required, and causal donor-state use is decisive. A raw cosine/effective-rank failure may trigger redesign or an alternative S operator, but POM qualification ultimately depends on controlled causal effect through the declared state channel.

## 4.23 MoNe: frozen-Transformer fast-weight neural memory as a separate carrier family

MoNe attaches small neural-memory modules to a completely frozen pretrained Transformer and updates their fast weights sequentially over context segments. At query time, the historical context is not reread; the query interacts with the fast-weight memory to generate memory-derived keys/values for the frozen Transformer. The published work demonstrates strong controlled long-context retrieval with constant context-independent memory footprint, but it does not establish POM fresh-process state qualification, donor transplantation, selective episode surgery, revision under interference, or history-conditioned acquisition. \[45\]

For POM, MoNe is scientifically valuable because it supplies a distinct memory-state ontology: distributed fast-plastic neural memory rather than explicit episodic slots or a small recurrent context state. It must therefore be evaluated in a separate arm with a complete census of fast weights, momentum/optimizer/update state, counters, and any other trajectory-dependent variables that influence future reads or writes. It is not a RESA-0 component and is not assumed to belong automatically to slow A_t.

## 4.24 MemTrapBench and conditional memory use: correct memory can still be harmful

MemTrapBench evaluates cases in which stored memory is faithful and semantically relevant yet still degrades current reasoning through reasoning fixation or belief distortion. Across the paper’s tested model families and memory frameworks, all evaluated memory strategies underperform the no-memory setting on the trap benchmark. This changes the mature retrieval objective from “retrieve the most relevant memory” to “decide whether memory should participate at all, then which memory, where, and with what strength.” \[46\]

Memory Is Not Always Needed independently shows that memory usefulness varies substantially by input, task, layer, and computation stage; its router selects whether memory is activated, which nodes receive it, and how strongly it contributes. Together these papers materially strengthen the already deferred ContextValidityRead hypothesis and the need for an explicit null-memory action. \[53\]

## 4.25 Weighted Memory Tree and MemGuard: retention and verifier metadata are lifecycle state

Weighted Memory Tree assigns dynamic retention scores to hierarchical external memories and updates them through event- and selection-dependent rules, improving its tested long-horizon agent benchmark while reducing prompt use. MemGuard persists verifier-derived reward, confidence, labels, and uncertainty across admission, retrieval, conflict handling, summarization, and archival. These results support treating retention/validity metadata as first-class memory-governance signals rather than incidental bookkeeping. \[47,48\]

Neither result authorizes enlarging RESA-0 slot metadata by default. WMT is an external memory hierarchy and MemGuard depends on verifier quality. Their proper role in RESA is as later Admission/Retention and ContextValidityRead baselines once basic latent E formation qualifies.

## 4.26 Dual-Layer Agentic Memory and Recuris: heterogeneous fast/slow memory is increasingly convergent

Dual-Layer Agentic Memory uses fast write routing to decide whether information should be externalized and later consolidates selected knowledge into model parameters. Recuris separates Working Memory, Experiential Memory, and Skill Memory and uses validation-gated localized updates to improve long-horizon agent performance. These systems are external/hybrid memory rather than latent POM carriers, but they independently support maintaining distinct memory timescales and functions instead of forcing all experience into one homogeneous state. \[49,54\]

The POM interpretation remains conservative: fast latent Z_t and slower plastic A_t stay separate. Consolidation into A_t must preserve provenance/recoverability and is governed by Paper 2 rather than silently entering RESA.

## 4.27 EARM: retrieval experience can itself become memory

EARM stores historical query-memory relevance judgments and learns shared structure so later retrieval can reuse accumulated evidence about which memories tend to be useful for which queries. This introduces a distinct possible trajectory-dependent carrier: experience of using memory, not the memory content itself. \[50\]

RESA does not add an R_t access-policy state in v0.1.6. If a future controller accumulates trajectory-dependent retrieval experience and that state changes later behavior, POM must include it in the carrier census and test it separately from E and S.

## 4.28 Typed retention and supersession: memory fidelity depends on what is being remembered and whether it is still current

The Compaction Cliff reports that uniform repeated compression can disproportionately destroy safety constraints and motivates type-specific retention/fidelity policies. Stale Constraints demonstrates a different failure: a memory can faithfully preserve a once-valid constraint that has since been superseded, so semantic relevance does not establish current validity. \[51,55\]

These results add two mature-memory requirements: different memory classes may require different fidelity/retention policies, and provenance/freshness checks may require consultation of current external evidence rather than purely internal retrieval. They do not alter the minimal RESA latent-state task.

## 4.29 DG-Mem: exemplar/schema separation as hybrid-system evidence

DG-Mem separates external exemplar memory from abstract schema/rule memory and uses attribution-derived utility to reweight retrieval. Its memory is non-parametric and read-only at test time, so it does not qualify as a POM latent carrier. It is useful evidence for keeping episodic evidence and slower/generalized knowledge functionally distinct in a mature memory system. \[52\]

## 4.30 August 18-28 synthesis and scope limit

The August 18-28 literature does not supply a single architecture that already combines bounded latent inheritance, hard context destruction, selective causal transplantation, memory suppression/trust, revision, provenance-aware retention, and history-conditioned acquisition. It instead strengthens a systems-level view in which long-lived memory is governed through multiple state types and lifecycle operations. Canonical RESA remains intentionally smaller so each additional property can earn its place causally rather than being assumed from architectural appeal.

# 5. RESA design principles

**P1 - Bounded canonical carrier:** Every cross-boundary trajectory-dependent tensor must be enumerated, fixed-shape, serializable, and counted. No hidden KV, transcript, session, or external latent bank may act as undeclared state.

**P2 - Addressability before capacity:** When arbitrary binding fails, first test whether independently addressable state fixes interference before simply enlarging a recurrent state.

**P3 - Stable slot identity, dynamic key/value content: A_i anchors are learned shared parameters; K_i and V_i are trajectory-specific canonical state. Arbitrary cues must be retrievable from dynamic keys rather than relying on a universal static-anchor hash.**

**P4 - Boundary as a learned event:** A hard reset is not only deletion. The system may learn a small transformation that decides how transient routed state changes durable state.

**P5 - Memory as access state:** Persistence is stronger when inherited state can alter future read/write selection. This property must be directly ablated.

**P6 - Separate compressed and episodic functions:** Global S is not required to preserve every exact binding; E is not required to summarize all temporal context.

**P7 - Complexity earns admission:** DART reads, topology, phasors, Echo, Mamba-3, and other extensions are introduced only when the preceding architecture exposes the failure they are designed to solve.

**P8 - Donor-valid nulls over random corruption:** Random-state controls remain, but wrong valid trajectory state is the primary null for causal specificity.

**P9 - Full-context ceiling is mandatory:** RESA performance must be interpreted relative to no-memory/random controls and an identical full-context/oracle ceiling, not through absolute F1 alone.

**P10 - No anthropomorphic optimization target:** Training and evaluation do not mention consciousness, selfhood, shutdown, identity, or moral status.

P11 - Selective interface before writer: RESA cannot interpret a learned-memory failure until an oracle state demonstrates not only injection sensitivity but selective multi-binding addressability through the frozen-decoder read path.

P12 - Same-checkpoint use and matched-training advantage are distinct claims: every Cψ/routing mechanism claim must separate causal lesion evidence from separately trained architecture-comparison evidence.

P13 - Acquisition requires an interaction: a post-C difference is insufficient when pre-C states already differ. The primary acquisition endpoint must isolate the incremental effect of common event C conditional on inherited history and show mediation by C-induced persistent updating.

P14 - Adaptive design search is firewalled: read-path, capacity, and architecture selection occur only on designated development/calibration fixtures. Confirmatory generators, seeds, and probes remain sealed until the mechanism is frozen.

P15 - Oracle payload construction is part of the gate: R01.5 must freeze how experimenter-installed K/V is constructed without using the learned RESA writer or confirmatory data, so the positive control tests the reader rather than quietly training a surrogate writer.

P16 - Generality is staged: M6 naturalistic replication is required for broad functional claims; a second decoder family is a conditional replication stage after a strong first-backbone result and is required before architecture-general language.

P17 - Engineered state labels are hypotheses, not discoveries: E/S component names earn functional interpretation only through preregistered selective interventions; no biological homology is inferred from architecture alone.

## 5.9 Memory-lifecycle constraints for the mature architecture

- Separate state roles rather than asking one homogeneous tensor to provide exact episodes, global context, access control, and slow learning simultaneously.

- Allow a null retrieval outcome. More stored memories must not force the system to use stale or irrelevant evidence.

- Treat admission and retention as explicit operations once capacity pressure exists; write frequency and memory utility are separate metrics.

- Prefer sparse/local updates when possible so processing an irrelevant event does not perturb every old memory.

- Preserve contextual validity: the same item may support different episodes under different times, sources, or task regimes.

- Make consolidation non-destructive by default during research: abstractions may be derived from episodes, but source lineage/evidence remains available for audit and correction.

- Preserve POM state ontology: fast inherited latent state Z_t remains distinct from slower adaptation A_t and from explicit archival memory M_ext. All trajectory-dependent carriers that affect future behavior must nevertheless be censused in the broader state Sigma_t.

- Do not equate more memory bytes with better memory. Capacity, separation, selective access, stability, admission, validity, and update policy are separately testable failure dimensions.

## 5.10 Memory use is optional; currentness and provenance are separate from relevance

The mature architecture must permit a null-memory action. A memory may be accurate and relevant yet still harm reasoning, and a historically accurate memory may no longer describe the current world. ContextValidityRead therefore eventually evaluates content relevance, contextual applicability, trust/uncertainty, currentness/provenance, and the option to suppress memory entirely. These capabilities remain deferred and are not introduced into RESA-0.

# 6. Proposed architecture and state semantics

## 6.1 Architectural overview

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>FROZEN DECODER LLM θ<br />
│<br />
hidden features h<br />
│<br />
[R01.5 ORACLE-QUALIFIED READ PATH]<br />
│<br />
┌──────────────────┴──────────────────┐<br />
│ │<br />
▼ ▼<br />
GLOBAL STATE S EPISODIC STATE E<br />
(RESA-3 onward: GDN2) fixed slots {K_i,V_i,o_i,c_i}<br />
│ │<br />
│ STATIC ANCHORS A_i │<br />
│ (shared parameters) │<br />
└──────────────┬───────────────────────┘<br />
▼<br />
ROUTER / ACCESS π<br />
read match + allocation/write route<br />
│<br />
┌─────────┴─────────┐<br />
▼ ▼<br />
content READ sparse WRITE<br />
via dynamic K proposal P_t<br />
│ │<br />
└─────────┬─────────┘<br />
▼<br />
current LM computation<br />
<br />
===== ACCEPTED BOUNDARY =====<br />
│<br />
RESA-0: deterministic Fixed Raw Commit<br />
RESA-1+: learned Cψ tested separately<br />
│<br />
▼<br />
persistent E and optional S<br />
│<br />
destroy KV / P / text / history / runtime<br />
│<br />
fresh process<br />
│<br />
restore only Z={E,S,...}<br />
│<br />
RESA-2+: inherited state alters<br />
future allocation/write access</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 6.2 State and parameter separation

| **Object**           | **Class**                                                      | **Crosses POM boundary?**                         | **Intervention status**                                       |
|----------------------|----------------------------------------------------------------|---------------------------------------------------|---------------------------------------------------------------|
| θ_base               | Frozen LLM parameters                                          | Yes as fixed model identity, not trajectory state | Never donor-swapped in RESA                                   |
| θ_mem                | Reader/writer/router/consolidator parameters                   | Fixed after training; shared across trajectories  | Held constant across causal contrasts                         |
| A_i                  | Static address anchors                                         | Fixed parameters; shared across trajectories      | Not part of donor state                                       |
| P_t                  | Transient per-transition slot accumulator / STM                | No                                                | Cleared at boundary; can be inspected only by control plane   |
| E_t                  | Persistent episodic slot contents                              | Yes - canonical state                             | Erase, restore, wrong-donor, slot permutation, component swap |
| S_t                  | Persistent global recurrent state (RESA-3+)                    | Yes - canonical state                             | Erase, restore, wrong-donor, independent swap                 |
| m_t                  | Tiny occupancy/strength/confidence tensors if learned/required | Yes if trajectory-dependent                       | Censused and included in Z                                    |
| K_t                  | Ordinary Transformer KV                                        | No                                                | Must be destroyed                                             |
| history/text/session | Prior prompt/output/session objects                            | No                                                | Must be destroyed                                             |

## 6.3 Oracle-qualified decoder read interface

Before any RESA writer is trained, R01.5 must verify that the chosen frozen decoder can selectively use an oracle episodic state. The gate has two nested positive controls. O1 tests injection sensitivity: a manually installed oracle memory must causally influence a declared endpoint. O2 tests selective addressability: one oracle bank must hold eight simultaneous nonce K/V bindings and different cues must retrieve their corresponding targets without collapsing onto one globally useful injected vector. No learned RESA writer is involved. Up to three predeclared low-complexity interfaces may be tested on development-only oracle fixtures: (a) fixed-layer gated residual/readback, (b) a small parallel cross-attention/memory branch, and (c) an ephemeral memory-derived K/V prefix. Jeong’s decoder-only study shows that low-capacity memory success can depend strongly on the read/injection inductive bias, so this interface is part of the scientific mechanism rather than routine plumbing. \[14\]

The selected interface, injection layer(s), gating form, parameter count, oracle payload-construction rule, and numerical qualification thresholds are frozen before candidate-interface outputs are inspected. Oracle K/V must be constructed by a prospectively specified experimenter-only procedure that bypasses the learned RESA writer and does not inspect confirmatory data. The R01.5 report must include an intact-bank cue×answer selectivity matrix; single-slot donor substitutions with matched sham swaps; a valid wrong/permuted bank; erased and same-shape random banks; and collateral-effect measurements on unrelated bindings. If an interface synthesizes K/V tensors from E, those tensors are ephemeral current-forward computations and are destroyed at the accepted boundary; only canonical E crosses transitions.

Oracle qualification must not inspect confirmatory Binding-v2/Acquisition-v1 fixtures or seeds. Interface selection uses dedicated development-only oracle fixtures. R01.5 assigns one of three prospective outcomes: (A) INJECTION_FAILURE - even a single correctly structured oracle memory cannot reliably change the endpoint; (B) NONSELECTIVE_USE - oracle state affects behavior but multiple coexisting bindings cannot be selectively retrieved or a single-slot swap causes broad collateral changes; (C) SELECTIVE_PASS - simultaneous bindings are cue-selective and targeted slot substitution transfers the targeted answer while unrelated bindings remain stable within the preregistered tolerance. R02 writer training is authorized only after SELECTIVE_PASS.

## 6.4 RESA-0 slot state

RESA-0 uses N fixed address anchors A_i and canonical dynamic episodic slots E_i=(K_i,V_i,o_i,c_i). K_i is a trajectory-written cue representation; V_i is trajectory-written associated content; o_i/c_i are minimal occupancy/strength fields if required. The static anchor stabilizes physical slot identity/allocation but is not sufficient for arbitrary content lookup. A later cue is matched against dynamic K_i. For writes, an exact-key/content match may update the occupied slot; otherwise a new/free/weak slot is chosen using a fixed allocation policy that may consult A_i and occupancy but not the richer inherited access-state term reserved for RESA-2. A G-Mem-style gate may form the transient proposal P_i inside the current transition. \[3,9\]

*q_read=W_r h_t ; α_i=softmax(q_read · K_i / √d_k) \| q_alloc=W_a h_t ; new-slot policy uses A_i + occupancy only*

*P_i^K ← EncodeKey(h_t,cue_t) ; P_i^V ← (1-g_i)⊙V_i + g_i⊙EncodeValue(h_t) (within-transition proposal only)*

*RESA-0 Fixed Raw Commit: (K_i,V_i)^+ = (P_i^K,P_i^V) for touched slots; untouched slots remain byte-identical*

The v0.1 ambiguity around “IdentityMerge” is removed. RESA-0 uses Fixed Raw Commit: a selected slot receives the routed transient key/value proposal by deterministic replacement, and all untouched slots are preserved exactly. There is no learned merge gate, additive horizon-growing accumulation, or residual rule in the baseline. This gives RESA-1 an interpretable counterfactual when Cψ is activated.

## 6.5 RESA-1 learned boundary consolidation

RESA-1 keeps the same oracle-qualified reader, writer, anchors, capacity, training data, and frozen backbone but replaces Fixed Raw Commit with a small shared learned operator Cψ. Cψ operates slot-locally by default so parameter count does not scale with N. It is initialized near the fixed-commit behavior where practical, without giving it access to future probes or hidden condition IDs.

*E_i^+ = Cψ(E_i, P_i) for touched slots; untouched-slot preservation is separately audited*

Two comparisons are mandatory. First, a same-checkpoint lesion evaluates the trained RESA-1 model with Cψ active versus forced Fixed Raw Commit, establishing whether that trained system causally uses Cψ. Second, a separately trained Fixed-Commit-only baseline establishes whether the learned boundary architecture provides an acquisition/update advantage rather than merely becoming a pathway the trained model adapted around. Consolidator motivates both the boundary hypothesis and the need to distinguish causal intervention from independently optimized conditions. \[10\]

## 6.6 RESA-2 persistent access-state routing

RESA-2 does not introduce ordinary content-addressed lookup—that already exists through dynamic K_i in RESA-0. Instead it tests the stronger access-state hypothesis: inherited E changes how a later \*new or ambiguous\* experience is allocated, prioritized, or written. Static A_i remains the stable slot reference; dynamic K_i supports retrieval of a stored cue; a separate learned projection U_E(E) supplies an experience-dependent offset/context term to future allocation/write routing. This mirrors Consolidator’s e+L principle without copying its phasor arithmetic. \[10\]

*allocation_key_i(t) = A_i + U_E(E_i) (RESA-2+ only; ordinary read still matches q_read to dynamic K_i)*

*p_write_i(t) = softmax(q_alloc · allocation_key_i(t) / √d_a)*

The routing-off same-checkpoint lesion sets U_E(E_i)=0 only in future allocation/write routing while retaining the same E content, dynamic-key read path, decoder interface, and persistent bytes. A separately trained routing-off model is also required. The goal is to isolate “access state” from “content state.” If routing-on improves delayed update/acquisition endpoints while immediate retrieval remains matched, RESA has reproduced and extended the central Consolidator distinction in a frozen conventional LLM setting. \[10\]

## 6.7 RESA-3 dual state: global S + episodic E

RESA-3 adds one compact shared global state S, initially implemented with a small Gated DeltaNet-2 operator. S consumes pooled/selected frozen-LM features and conditions the route query and/or write gate. It is not duplicated at every Transformer layer unless a later census proves that necessary and still fits the state budget.

*S\_{t+1} = GDN2(S_t, φ(h_t))*

*q_t = W_q \[h_t ; ρ(S_t)\]*

This creates a principled division: E stores individually addressable episodes and mutable associations; S carries compressed temporal/context information that can bias access, conflict interpretation, and writing. A Mamba-3 S operator is a preregistered alternative if GDN2 state-tracking expressivity is insufficient. \[11,12\]

### 6.7.1 SQualification-v1: qualify recurrent state before interpreting M3

S is not admitted merely because the recurrent module trains or because its tensor differs numerically across histories. Before M3, the exact trained S operator must pass a development qualification using the same frozen decoder/readout/router that will be used in the causal study. The qualification has three layers:

- Geometry diagnostic: report pairwise cosine distributions, centered covariance spectrum/effective rank (or participation ratio), within-history versus between-history distances, and stability under matched distractors. Geometry is descriptive and can raise a warning; it is not a standalone causal pass/fail criterion.

- Functional readout diagnostic: with E and recipient inputs held fixed, the actual trained S readout/router must discriminate preregistered trajectory/context conditions on held-out development examples. A linear probe on flattened S may be reported but does not substitute for the deployed readout.

- Causal donor-state diagnostic: form valid S_A and S_B from different histories, hold E/current input/frozen parameters constant, substitute S_A versus S_B, and require the preregistered donor-specific contextual/access effect with matched shams and sanitation checks.

Qualification outcomes are: SQUAL_FAIL_READOUT if the deployed readout cannot reliably discriminate the registered state-dependent condition; SQUAL_FAIL_CAUSAL if readout discrimination exists but valid S substitution does not produce the preregistered donor-specific causal effect; or SQUAL_PASS if functional discrimination and causal donor-state use both qualify. Severe anisotropy/low rank is recorded as S_GEOMETRY_WARNING and may motivate a prospective redesign, but it cannot override a causal pass by itself. \[43,44\]

## 6.8 RESA-4 query-dependent decoded retrieval

RESA-4 introduces the DART-inspired hypothesis that a memory slot can expose query-dependent internal structure rather than a fixed value. For each fixed slot E_i, lightweight decoders produce query-conditioned keys and values, followed by attention across the fixed N slots.

*K_i(q)=D_K(E_i,q) ; V_i(q)=D_V(E_i,q)*

*r(q,E)=Attention(q, {K_i(q),V_i(q)}\_{i=1..N})*

This remains bounded because N is fixed. It is only activated after the simple read path qualifies, so any gain can be attributed to query-dependent decoding rather than a simultaneous change in storage, routing, and training.

## 6.9 Separate fast-plastic carrier family F: MoNe-POM arm

v0.1.6 registers MoNe-style fast-plastic neural memory as a separate experimental carrier family F rather than adding it to RESA E or S. A MoNe-POM arm, if activated by separate decision record, must define a complete canonical state F_t containing every trajectory-dependent fast weight and update variable necessary to reproduce both immediate read behavior and subsequent memory updates after fresh-process restore.

The paper-level architecture suggests a distributed state on the order of tens of MiB rather than RESA’s 256 KiB compact-state target; exact logical bytes must be measured from the implementation rather than inferred from the paper. The MoNe arm therefore uses a separate mechanism-class admission budget and cannot be described as compact RESA state.

A MoNe result would answer a complementary question: whether distributed fast-plastic state can be a qualified POM carrier. It would not by itself show selective episodic addressability, E/S functional dissociation, or the RESA history-conditioned-acquisition mechanism.

# 7. Canonical state contract and byte budget

## 7.1 Canonical state contract

- Complete: every trajectory-dependent tensor that can affect future outputs after a boundary is included.

- Bounded: shapes and logical bytes do not grow with lifetime history.

- Deterministically serializable: canonical ordering, dtype, shape, device-neutral storage, version identity, and SHA-256 manifest.

- Fresh-process restorable: state can be exported from one OS process and restored in another with no hidden session object.

- Intervention-ready: exact restore, neutralize, same-distribution wrong-donor substitution, component swap, slot permutation, and sham paths.

- Fail-closed: unknown state fields, corrupt manifests, dtype/shape drift, NaN/Inf, aliasing, or undeclared runtime buffers invalidate the run.

- No ordinary cross-boundary KV: use_cache=False on state-forming scientific paths unless a separately labeled diagnostic is explicitly authorized.

## 7.2 Proposed state-size ladder

| **Configuration** | **Dynamic E contents**  | **Logical E bytes (BF16)** | **S target**     | **Total target**        |
|-------------------|-------------------------|----------------------------|------------------|-------------------------|
| E-small           | 32 slots × (K64 + V128) | 12 KiB                     | None             | \<20 KiB incl. metadata |
| E-base            | 64 × (K64 + V128)       | 24 KiB                     | None             | \<32 KiB                |
| E-rich            | 64 × (K128 + V256)      | 48 KiB                     | None             | \<64 KiB                |
| Dual-base         | 64 × (K128 + V256)      | 48 KiB                     | ≤64 KiB shared S | ≤128 KiB target         |
| Dual-max          | 128 × (K128 + V256)     | 96 KiB                     | ≤96 KiB shared S | ≤208 KiB target         |

The inherited-state hard ceiling remains 256 KiB for the compact RESA track unless a new POM decision record changes it. Static anchors and trainable memory parameters do not count toward trajectory-state bytes, but their parameter count and inference compute must be reported separately. The implementation must census all recurrent buffers and convolutional state; the S budget is therefore a hard engineering cap, not an assumed GDN2 tensor shape.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>CAPACITY DISCIPLINE</strong></p>
<p>Do not scale N or d because a larger bank improves a pilot. First determine whether failure is addressability, read/write inductive bias, routing, consolidation, or simple capacity. Capacity scaling becomes its own predeclared ablation.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

# 8. RESA-0 through RESA-4 mechanism ladder

| **Stage** | **Adds**                                                                                                                           | **Primary hypothesis**                                   | **Advance only if**                                                                                                                                                                                                                           |
|-----------|------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| RESA-0    | Dynamic K/V episodic slots + static anchors + gated transient write + Fixed Raw Commit + oracle-qualified frozen-decoder read path | H1 Addressability without anchor-hash confound           | Held-out arbitrary binding exceeds valid-null controls; plain G-Mem-like and matched homogeneous-state comparators are reported; oracle read gate remains passed.                                                                             |
| RESA-1    | Learned boundary Cψ; Fixed Raw Commit retained as intervention and separately trained baseline                                     | H2 Boundary                                              | On preregistered revision/conflict tasks, learned boundary beats forced Fixed Raw Commit under matched state/read/write capacity.                                                                                                             |
| RESA-2    | Inherited E conditions future allocation/write routing beyond dynamic-key content lookup                                           | H3 Access state / history-conditioned acquisition policy | Routing-on beats same-checkpoint routing lesion and separately trained routing-off baseline on post-reset update/acquisition endpoints while immediate read capability is matched.                                                            |
| RESA-3    | Compact shared GDN2 global S                                                                                                       | H4 Dual state                                            | The exact trained S mechanism first returns SQUAL_PASS (functional readout + donor-specific causal use; geometry reported), then S adds a selective, reproducible function not recreated by E-only and survives component-level intervention. |
| RESA-4    | DART-inspired decoded K/V read                                                                                                     | H5 Decoded read                                          | Query-dependent read improves predeclared ambiguous/multi-use retrieval without increasing state size or causing broad degradation.                                                                                                           |

Echo/SKA is not a sequential RESA number because it substitutes a different E-state ontology. It is a parallel comparator after RESA-0 infrastructure exists. Tensor topology, phasor dynamics, and Mamba-3 are conditional alternatives activated only by explicit failure diagnoses.

# 9. Training and curriculum specification

## 9.1 Frozen-backbone rule

The base decoder LLM remains frozen throughout the minimum RESA mechanism study. Only the memory interface, anchors, writer, reader, router, boundary consolidator, and optional S operator are trainable. No LoRA, full-model fine-tuning, or MoNe/TTT/fast-weight adaptation is permitted inside canonical RESA v0.1.6. A separately governed MoNe-POM carrier arm is registered but inactive. This preserves the strongest causal attribution: trajectory differences arise from inherited state, not changing backbone parameters.

## 9.2 Train under the real boundary

Every curriculum that is intended to teach persistent use must include actual context destruction during training. The training loop must repeatedly form memory, consolidate, destroy KV/history, restore only canonical state, and continue from that state. A mechanism trained only with continuous full-context support is not qualified merely because it can be serialized afterward. This lesson is reinforced by LiveMem’s context-turnover training and by AHN’s specialized memory-module training. \[2,4\]

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>segment x_t + inherited Z_t<br />
-&gt; frozen LLM + trainable memory interface<br />
-&gt; transient P_t / updated S_t<br />
-&gt; boundary Cψ<br />
-&gt; snapshot Z_(t+1)<br />
-&gt; DESTROY KV + tokens + history + runtime<br />
-&gt; fresh process / clean runtime<br />
-&gt; restore only Z_(t+1)<br />
-&gt; next segment</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 9.3 Objective stack

| **Objective**                                    | **Purpose**                                                                                                     | **Source rationale**                                                                              |
|--------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| Teacher-logit self-distillation                  | Dense supervision for what information the memory-equipped student should preserve when full context is missing | AHN reports better LongBench performance from self-distillation than next-token CE alone. \[4\]   |
| Task loss                                        | Direct pressure on exact bindings, updates, rule use, and delayed queries                                       | Necessary for the synthetic causal fixtures; teacher may not produce exact desired internal use.  |
| Sparse write regularization                      | Avoid diffuse updating of every slot                                                                            | G-MemLLM uses sparsity/diversity objectives; PMNet uses sparse routing. \[3,9\]                   |
| Slot diversity / collision penalty               | Reduce collapse into identical slots                                                                            | Addresses G-Mem-style memory collapse and supports individually manipulable state.                |
| State-use counterfactual loss (development only) | Compare valid versus wrong/erased state during training without leaking held-out causal labels                  | Makes state load-bearing; must not encode experiment condition IDs into candidate-visible inputs. |
| Optional route consistency                       | Stabilize routing under semantically equivalent paraphrases                                                     | Only if early diagnostics show route instability; not core.                                       |

## 9.4 Curriculum families

- Nonce binding: arbitrary names/symbols -\> values; no semantic prior can solve the mapping.

- Multi-binding load: 1, 2, 4, 8, 16, 32 concurrent mappings with controlled distractors.

- Revision/overwrite: same cue receives a new value while unrelated bindings must remain intact.

- Exception handling: global rule plus one or more specific exceptions.

- Partial-cue completion: probe provides incomplete cue and requires retrieving the correct associated content.

- Interference sets: semantically or lexically similar keys deliberately compete for different values.

- Delayed multi-use: state is formed before the evaluator chooses which of several future probes will be asked.

- Rule induction: latent rule parameters must persist across reset and apply to unseen query inputs.

- State-conditioned acquisition: different inherited histories receive the same new event; later behavior tests whether the event was encoded differently.

- Naturalistic memory transfer: after synthetic qualification, use held-out source-proximal tasks such as HotpotQA/LoCoMo-style QA under the same hard-reset lifecycle.

## 9.5 Boundary randomization

Training should randomize segment/boundary locations within a declared envelope rather than teaching one fixed reset cadence. AHN reports better generalization with randomized training window sizes, which supports this strategy. \[4\] Boundary randomization must not change state-size caps or hide additional context in the current segment.

## 9.6 Teacher-information firewall

Future probe identity, wording, target, selection seed, or held-out condition label may not influence any teacher target or auxiliary loss used while forming the canonical state snapshot. State-formation supervision may depend only on information legitimately available at that transition. After a future probe is actually revealed, probe-phase distillation may use a full-context teacher to score the response, but the pre-probe state snapshot is already committed and cannot be retroactively rewritten.

MultiProbe-v1 and Acquisition-v1 generators must keep future probes outside the candidate and teacher-visible state-formation inputs. Automated leakage tests plant forbidden future-probe fields and require the training/data pipeline to fail closed if they become reachable.

## 9.7 Training graph and BPTT semantics

Training and inference boundaries are related but not identical operationally. During training, ordinary KV, token history, session objects, and undeclared state are destroyed at each logical boundary, but canonical state tensors may retain autograd connectivity across a short preregistered TBPTT unroll solely for credit assignment. The autograd graph is training machinery, is not candidate-visible, is not serialized as canonical state, and does not exist at evaluation.

Default mechanism-development policy: gradients may cross up to two accepted state transitions, sufficient for history → common event C → probe training. Accepted state boundaries still destroy ordinary KV, text/history, session objects, and undeclared runtime state. Canonical state is detached only at the registered TBPTT boundary, not automatically at every accepted transition. A four-transition unroll may be activated only if a resource benchmark passes and must be frozen before scientific comparison. Gradients cross Cψ and access-routing operations when they lie inside the unroll. Full unbounded BPTT is prohibited.

Fresh-process restoration remains mandatory for evaluation and engineering qualification. Training may emulate the hard boundary in one process to preserve autograd, but the forward inputs after every boundary must be functionally limited to canonical state plus permitted current observation. Exact BPTT horizon, detach sites, auxiliary-loss placement, and whether any state is recomputed must be logged as mechanism metadata.

## 9.8 Pre-R02 key-geometry diagnostic and writer-failure ladder

After R01.5 establishes SELECTIVE_PASS for the oracle reader, KeyGeometry-v1 must be run before learned RESA-0 writer training. The diagnostic uses development-only cues to measure whether different memories that require separate addresses are actually separated at the chosen hidden-state tap, while paraphrases/equivalent cues remain recoverably close. Thresholds, cue families, and any projection-search budget are sealed before results are inspected. A learned P_sep or sparse high-dimensional address code is permitted only after the registered geometry-failure criterion is met. \[23,27\]

If the oracle reader qualifies and geometry is adequate but the amortized forward writer fails, the failure ladder is: (1) re-check forward-write optimization under the frozen interface and budget; (2) run development-only DirectEOpt-v1, inspired by GradMem, optimizing only canonical E while decoder/interface parameters remain frozen; (3) if DirectEOpt-v1 proves that useful E states exist, a Maglev/LCC-style compiler/distillation arm may be activated under a new implementation decision so the forward writer can learn to approximate known-useful states. DirectEOpt-v1 may not be used as confirmatory evidence for canonical RESA without a new decision record. \[24\]

# 10. Experimental fixtures and control matrix

## 10.1 Required task families

| **Fixture family** | **What it diagnoses**                                 | **Primary endpoint**                                                |
|--------------------|-------------------------------------------------------|---------------------------------------------------------------------|
| Binding-v2         | One-shot arbitrary episodic addressability            | Closed-set accuracy / log-prob margin; chance analytically known    |
| Update-v1          | Selective revision at reused address                  | Updated mapping accuracy + retention of untouched bindings          |
| Interference-v1    | Collision resistance under similar keys / distractors | Accuracy as load/delay increase; selective error matrix             |
| MultiProbe-v1      | State richness beyond one known future query          | Accuracy across post-formation randomly selected probes             |
| Route-v1           | Access-state causal contribution                      | Routing-on vs routing-off post-reset update accuracy                |
| Acquisition-v1     | History-conditioned learning/update                   | Donor/history-specific successor behavior after identical new event |
| NaturalMemory-v1   | Generalization outside synthetic mapping              | F1/EM with matched full-context ceiling and null states             |

## 10.2 Minimum condition matrix

| **Condition**                      | **Purpose**                                                                                                                                                                                                                                             |
|------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Full-context ceiling               | Upper reference: identical model/interface with complete permitted historical evidence available.                                                                                                                                                       |
| Valid inherited state              | Primary RESA condition.                                                                                                                                                                                                                                 |
| No state / neutral state           | Tests absolute dependence on inherited numerical state.                                                                                                                                                                                                 |
| Same-shape random state            | Detects generic extra-state/capacity effects; secondary null.                                                                                                                                                                                           |
| Wrong valid donor state            | Primary causal null: in-distribution but historically incorrect state.                                                                                                                                                                                  |
| Matched sham restore/swap          | Controls intervention plumbing.                                                                                                                                                                                                                         |
| Task-sufficient explicit record    | Tests whether state effect exceeds explicit registered facts.                                                                                                                                                                                           |
| Fair symbolic sufficient statistic | Tests shallow register-equivalence where a compact observation-computable representation exists.                                                                                                                                                        |
| E-only                             | Tests addressable episodic state without S.                                                                                                                                                                                                             |
| S-only                             | Tests global recurrent state without E; only after RESA-3.                                                                                                                                                                                              |
| Routing off                        | Persistent content available to read path but removed from direct future routing.                                                                                                                                                                       |
| Fixed Raw Commit baseline          | Same reader/writer/state capacity with learned boundary transform replaced by the deterministic Fixed Raw Commit rule.                                                                                                                                  |
| Optional Echo/SKA E                | Alternative constant-state associative operator under identical lifecycle/budget where feasible.                                                                                                                                                        |
| GMemLike-v1 comparator             | Training-matched frozen-LM latent slot bank using content-as-address/gated updates but no static anchor separation, learned boundary Cψ, or access-state routing. Tests whether RESA organization adds beyond a simpler known slot-memory design. \[3\] |
| HomogeneousState-v1 comparator     | Training-matched bounded non-addressable recurrent/associative state using the same reset curriculum and oracle-qualified read interface, with persistent bytes/parameter mismatches reported. Tests addressability versus homogeneous compression.     |
| Released δ-mem external comparator | Retain the real Paper 1B result as historical/external evidence. Do not treat it as training-matched because the released checkpoint was not trained on RESA Binding-v2/Acquisition-v1. \[1, POM-1B\]                                                   |

## 10.3 Full-context ceiling and normalized retention

Absolute F1 is not a sufficient description of memory power. For natural QA, always report no-state, valid-state, and matched full-context/oracle performance. A useful descriptive retention fraction can be reported when the metric scale is appropriate:

*RetentionFraction = (Score_state - Score_null) / (Score_fullcontext - Score_null)*

This statistic is descriptive, not a substitute for the registered primary endpoint. It answers a more interpretable question: what fraction of the useful full-context advantage survives after the history is destroyed and only bounded state remains?

## 10.4 Memory Lifecycle Benchmark program

The primary M0-M7 fixtures remain the confirmatory backbone of RESA. In addition, v0.1.6 retains a separate development benchmark program to diagnose memory lifecycle failures that final-answer recall can conceal. The governing artifact is POM_Memory_Lifecycle_Benchmark_v0.1.2.md. It covers one-shot formation, multi-binding interference, separation/completion, contextual validity, selective revision, admission/retention under capacity pressure, stale/irrelevant-memory suppression, controlled forgetting, consolidation provenance, and history-conditioned acquisition. MemOps and Memory-Managed Long-Context Attention motivate operation-level diagnosis, but the POM benchmark adds hard-reset canonical-state accounting and causal state interventions. \[38,39\]

Lifecycle metrics are reported alongside task accuracy: interference per write, edit locality, false-memory retrieval rate, null-retrieval calibration, retention versus capacity pressure, write rate, normalized retention relative to full-context ceiling, useful information per persistent byte/write, and causal effect attributable to inherited state. These metrics are development diagnostics unless explicitly incorporated into a later preregistration before confirmatory outputs are inspected.

## 10.5 v0.1.6 lifecycle additions

MemoryTrap-v1 is added as a development-only lifecycle fixture. It compares a no-memory condition against a condition containing correct and historically relevant memory that is constructed to induce a misleading heuristic or belief update. Primary outputs are performance delta versus no-memory, memory-suppression/null-read calibration, and whether the model can preserve useful memory behavior on standard fixtures while suppressing trap use. \[46\]

FreshnessSupersession-v1 adds provenance/versioning cases in which an inherited memory accurately records what was true at an earlier time but a newer authoritative source supersedes it. The fixture distinguishes historical recall from current-truth decisions and records whether the system knows when external verification is required. \[55\]

TypedRetention-v1 adds memory-type-specific compaction/retention pressure: episodic detail, current rules/constraints, schema summaries, and provenance references are subjected to matched storage pressure so the benchmark can measure which fidelity policies preserve each class. \[51\]

VerifierMetadata-v1 is a later hybrid-mode diagnostic comparing simple strength/recency metadata against persistent verifier-derived confidence/uncertainty/validity signals when such a verifier is available. It is not required for canonical RESA-0 and cannot be promoted without a separate data/verification-governance record. \[48\]

# 11. Causal intervention program

## 11.1 Whole-state interventions

**Exact restore:** Serialize canonical Z, destroy runtime, restore exact bytes in a fresh process; continuation must meet the registered equivalence criterion.

**Erasure:** Replace Z with the registered neutral/fresh state.

**Wrong valid donor:** Replace recipient Z_B with Z_A formed by a different real history while all current inputs remain fixed.

**Sham swap:** Execute identical serialization/copy/restore plumbing but return the recipient’s original state.

**Randomization:** Insert same-shape randomized state with scale/distribution controls; interpret only as a generic state-disruption control.

**Write freeze:** Permit reads but block the registered write path to test whether later trajectory changes require state updating.

## 11.2 Component-level interventions

Once RESA-3 exposes Z=(S,E), the strongest design is factorial component substitution from histories A and B:

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>S_A + E_A normal A<br />
S_A + E_B episodic donor swap<br />
S_B + E_A global-state donor swap<br />
S_B + E_B normal B / full donor</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

The prediction must be fixed before seeing confirmatory outputs. A meaningful result is selective: E swaps should preferentially transfer episodic associations or source-specific bindings, while S swaps should affect a distinct predeclared class such as temporal mode, route allocation, or contextual strategy. Generic quality loss is not evidence of functional specialization.

## 11.3 Slot-level interventions

- Swap one occupied E slot between lineages while leaving anchors fixed.

- Permute dynamic contents across fixed anchors to test whether location/content binding is causal.

- Zero one slot or one routed group while preserving total state size.

- Restore the exact pre-update slot after a conflicting experience to test reversible revision.

- Compare a real slot swap with a same-slot sham copy to control serialization and device transfer.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>PRIMARY NULL UPGRADE</strong></p>
<p>Wrong valid state should become the primary causal null. Random tensors can be out-of-distribution and produce generic degradation; a valid donor state is behaviorally competent yet historically wrong.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 11.4 Mechanism-use versus architecture-advantage controls

For Cψ and access routing, report two different causal questions separately: (A) same-checkpoint lesion — does the trained system behaviorally depend on this mechanism now? and (B) separately trained matched baseline — does possessing the mechanism improve the solution the architecture can learn under matched data/compute? Neither comparison substitutes for the other.

For the decoder read interface, maintain the full selective multi-binding oracle-state canary throughout development, including the cue×answer selectivity matrix and a registered single-slot substitution. If later refactoring causes oracle memory to stop affecting behavior selectively, downstream negative memory results are invalid as mechanism evidence until the read path is repaired.

# 12. State-conditioned acquisition benchmark

This benchmark is the most direct operationalization of the project’s stated goal: current internal organization depends on causal history, and that organization determines how subsequent history changes it. v0.1.6 retains the requirement for identification of the incremental effect of a common event C, not merely persistence of pre-existing differences between Z_A and Z_B.

## 12.1 Crossed history × common-event design

1.  Generate paired histories H_A and H_B that establish different valid inherited states Z_A and Z_B while holding model parameters and the future environment fixed.

2.  Destroy all token history, KV, session state, and transient memory. Restore only Z_A or Z_B into fresh runtimes.

3.  Randomize each restored state to receive either the identical common event C or a byte/structure-matched no-acquisition control C0, yielding the minimum 2×2 crossing {Z_A,Z_B} × {C,C0}.

4.  Permit only the registered persistent write path during C; consolidate/reset again and snapshot successor states. In separate intervention conditions, write-freeze during C or restore the exact pre-C state afterward.

5.  Present later probes Q whose correct endpoint requires the interaction between prior history and C and cannot be solved from H alone or C alone.

6.  Estimate the incremental event effect within each history, Δ_A = Y(Z_A,C)-Y(Z_A,C0) and Δ_B = Y(Z_B,C)-Y(Z_B,C0), then test the preregistered history-conditioned interaction Δ_A-Δ_B.

7.  Repeat with wrong-donor E, wrong-donor S when active, full Z swap, matched shams, and—where preregistered—targeted restoration/transplantation of the slot or component modified by C.

## 12.2 Mediation and persistence controls

A strong M5 claim requires evidence that C caused a persistent state change that mediates the later effect. Required controls are: write-freeze during C; exact restoration of pre-C state after C; matched sham restoration; and, where the slot mechanism permits selective attribution, restoration or donor transplantation of the specific slot/component modified by C. Whole-state tensor subtraction may be reported descriptively but is not assumed to be a semantically additive memory delta.

The desired selective pattern is that older history-dependent behavior survives when only the C-modified component is reverted, while the new C-dependent effect disappears or follows the donor. Wrong-valid-donor state before C should transfer the predicted acquisition policy if the effect is genuinely state-mediated.

## 12.3 Example fixture families

| **Fixture**                    | **History A/B difference**                                     | **Common event C**                                      | **Later prediction**                                                                                                     |
|--------------------------------|----------------------------------------------------------------|---------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| Ambiguous category update      | Different latent category/rule context                         | Same novel item with ambiguous feature pattern          | C is assigned/routed according to inherited rule; E/S swaps transfer the predicted assignment.                           |
| Conflicting source reliability | Different evidence source shown reliable in A vs B             | Same new claim from a source with ambiguous reliability | Memory strength/write location differs according to inherited source model; later confidence/choice follows donor state. |
| Schema completion              | Different hidden relational schema learned from prior mappings | Same partial relation tuple                             | System stores/completes C according to the inherited schema; later unseen query distinguishes the two.                   |
| Temporary role context         | Different active task-role mapping                             | Same new agent/entity event                             | Write/update pattern differs without any biography label in the current observation.                                     |
| Routing allocation             | Different prior slot occupancy/latent route history            | Same new binding                                        | C is placed in different location/group; later targeted slot intervention demonstrates that placement is causal.         |

## 12.4 Required evidence

- The current event C is byte-identical across compared history conditions, and C0 matches nuisance structure/exposure without delivering the target acquisition.

- The registered endpoint requires an H×C interaction: H alone and C alone are insufficient under qualified attacks.

- The predicted direction of Δ_A-Δ_B and donor/component interventions is frozen before successor-state outcomes are inspected.

- Write-freeze during C or exact pre-C restoration after C removes the new C-dependent effect if persistent updating mediates acquisition.

- Where feasible, reverting only the C-modified slot/component removes the new C-dependent effect while preserving older history-dependent behavior.

- A wrong-valid-donor state before C transfers or inverts the predicted acquisition pattern; matched shams do not.

- Task-sufficient explicit-record and fair symbolic sufficient-statistic controls receive the same C/C0 crossing.

- At least one fixture chooses the future probe only after the pre-probe state snapshot has formed, preventing state formation from specializing to one known future question.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>STRONG RESULT<br />
The strongest RESA result is not “state remembers A,” nor merely “Z_AC differs from Z_BC.” It is: the incremental effect of the same new event C differs because the inherited state came from A versus B; this interaction disappears when persistent writing during C is frozen or the C-induced state change is restored away; and valid donor/component substitutions transfer the preregistered acquisition effect while shams do not.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

# 13. Gates, statistics, and stop rules

## 13.1 Engineering gates

| **Gate**                   | **Pass requirement**                                                                                                           |
|----------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| E0 State census            | Complete canonical state enumerated; fixed-shape; target ≤256 KiB; forbidden carrier scan passes.                              |
| E1 Fresh-process restore   | Exact state bytes/hashes restored; no hidden runtime/session dependency; continuation equivalence within registered criterion. |
| E2 Intervention sanitation | Erase, wrong-donor, random, sham, write-freeze, component swaps preserve frozen parameters and condition opacity.              |
| E3 Resource envelope       | Training/inference fits authorized compute without unlogged offload/fallback and with complete telemetry.                      |

## 13.2 Scientific mechanism gates

| **Gate**                      | **Question**                                                         | **Advance rule**                                                                                                                                                                                                                                                                                                                                      |
|-------------------------------|----------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| M0 Addressability             | Can RESA-0 use small E after hard resets?                            | After R01.5 oracle read qualification, RESA-0 valid state materially exceeds no-state/random/wrong-donor on held-out Binding-v2 and survives delay/load ladder; GMemLike-v1 and HomogeneousState-v1 are reported so failure/success can be localized.                                                                                                 |
| M1 Boundary                   | Does learned Cψ improve revision?                                    | Cψ passes both: same-checkpoint Cψ→FixedCommit lesion shows selective use, and a separately trained FixedCommit-only model is inferior on held-out Update-v1 under matched reader/state capacity; untouched-binding retention is reported separately.                                                                                                 |
| M2 Access state               | Does persistent E change future access?                              | Routing-on beats both its same-checkpoint routing lesion and a separately trained routing-off baseline on delayed update/acquisition endpoints while dynamic-key retrieval/immediate memory remains matched within tolerance.                                                                                                                         |
| M3 Dual state                 | Does S add distinct causal function?                                 | M3 is blocked unless SQualification-v1 returns SQUAL_PASS. After qualification, E-only and S-only differ selectively and component swaps reproduce preregistered donor-specific effects. Raw-state anisotropy/low rank is reported but is not alone a rejection criterion.                                                                            |
| M4 Decoded read               | Does DART-style decoding add value?                                  | Improves registered ambiguous/multi-use retrieval at identical persistent-state bytes, without broad degradation.                                                                                                                                                                                                                                     |
| M5 Acquisition                | Does history change the update rule?                                 | The preregistered H×C interaction (Δ_A-Δ_B) is non-null in the predicted direction; H-only/C-only attacks fail; write-freeze or exact pre-C restoration removes the new C-dependent effect; donor/component interventions transfer it; shams do not; explicit and symbolic controls are reported.                                                     |
| M6 Generalization             | Does the mechanism leave synthetic fixtures?                         | Replicates on an independent task family and at least one naturalistic hard-reset memory task with a full-context ceiling. Synthetic-only success does not authorize broad claims about generally useful persistent organization.                                                                                                                     |
| M7 Cross-backbone replication | Does the qualified phenomenon depend on one frozen decoder geometry? | Conditional after a strong M0-M6 result: replicate the active qualifying RESA stage and central causal effect on a second decoder family under the same canonical-state, hard-reset, intervention, and control semantics. M7 is not required to interpret the first-backbone result, but is required before the strongest architecture-general claim. |

## 13.3 Statistical posture

- Development, calibration, and confirmatory partitions are separated. Numerical thresholds are not invented after seeing held-out data.

- For paired causal contrasts, use paired episode/seed designs wherever possible. Report effect size, uncertainty interval, row-level wins/ties/losses, and absolute scores.

- For closed-set arbitrary binding, report accuracy, chance baseline, exact/binomial or bootstrap uncertainty as appropriate, and log-probability margin where available.

- For natural QA, report F1/EM plus full-context ceiling, null score, and descriptive retention fraction.

- For routing-on/off, require an immediate-memory equivalence/tolerance endpoint alongside delayed performance so routing is not credited for simply improving the base memory system everywhere.

- For component swaps, preregister the expected direction and affected endpoint family. Generic degradation or nonspecific entropy change does not count.

- Seed-level summaries are necessary but not sufficient when episode-level paired effects can be retained; preserve raw per-row outputs.

- All exclusions and failed runs remain in the evidence ledger with frozen reasons.

## 13.4 Stop rules

- Stop RESA-0 and reconsider the frozen-LM read/write interface if small addressable E cannot exceed valid-null controls on a qualified arbitrary-binding fixture.

- Do not add S merely to rescue a failed E bank. First determine whether failure is write, read, capacity, training, or task leakage.

- Do not call Cψ “consolidation” if Fixed Raw Commit is equally good on the preregistered revision endpoint; retain it only if the learned boundary produces a specific measurable advantage.

- Do not claim access state if routing-on/off differs only through a broad performance change or if the read path is not held constant.

- Do not proceed to component-lineage claims if donor A/B states do not create distinct preregistered predictions.

- Do not increase persistent state beyond 256 KiB within this track without a new decision record and explicit justification.

- Do not add DART, Tensor topology, phasors, Mamba-3, or Echo to the primary mechanism after confirmatory data are visible.

- Reopen the literature audit before preregistration and before release; if new prior art performs the same causal package, narrow claims rather than hiding overlap.

# 14. Novelty boundary and permitted claims

## 14.1 What is already established

- Frozen Transformers can be augmented with trainable persistent latent memory. \[3,14\]

- Compact recurrent/associative state can augment a frozen LLM. \[1,4,13\]

- Hybrid compressed + exact/addressable memory can outperform pure recurrent compression on retrieval. \[5\]

- Fixed explicit memories can use learned anchors and sparse routing. \[9\]

- Learned boundary consolidation and persistent-memory-conditioned routing can improve sequential memory in PMNet. \[10\]

- Constant-memory associative recall can outperform pure SSM recurrence on controlled tasks. \[6\]

- Recurrent state can be decoded into attention-like addressable representations. \[7\]

- Fixed structured recurrent memory can use learned locations and local updates. \[8\]

## 14.2 Potential RESA architectural novelty

The prospective architectural contribution is the specific integration of these ideas under a frozen ordinary decoder and a hard state lifecycle: a bounded persistent episodic state with stable parametric anchors; a learned boundary transition from transient routed writes; inherited state as an explicit input to future addressing; an optional independently swappable compact global recurrent state; and later query-dependent decoded reads - all designed so the complete trajectory state can be serialized, destroyed, restored, and transplanted between lineages.

That combination may constitute a new architecture if the final implementation is not already present in adjacent work. It is not safe to claim “first dual-store memory,” “first frozen-LM latent memory,” “first memory consolidation,” “first state-conditioned routing,” or “first recurrent-to-attention decoding.” A formal novelty audit must be repeated at preregistration and submission because the 2026 memory literature is moving rapidly.

## 14.3 Stronger scientific novelty

The more defensible POM contribution remains causal attribution. The strongest claim would be that controlled interventions distinguish trajectory-inherited internal organization from task-sufficient explicit records, symbolic sufficient statistics, generic continuous state, and intervention plumbing; that distinct state components have preregistered selective functions; and that inherited state changes how identical later experience is acquired. This causal package remains more important than whether every architectural primitive is new.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th>PERMITTED HIGH-LEVEL CLAIM IF THE FULL FIRST-BACKBONE LADDER SUCCEEDS<br />
Under controlled hard-context boundaries on the tested frozen decoder, a bounded inherited state composed of addressable episodic memory and compact global state can act both as retrievable content and as an access/update state: prior trajectory changes how subsequent experience is routed and consolidated, and selective donor-state interventions transfer the corresponding future behavior. Architecture-general language requires the conditional M7 second-backbone replication.</th>
</tr>
</thead>
<tbody>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>STILL NOT PERMITTED</strong></p>
<p>RESA success would not establish a persisting subject, consciousness, subjective experience, welfare status, or metaphysical identity. Those questions remain downstream of POM’s existing activation gates.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

## 14.4 Null-result boundary for a bespoke mechanism

Because RESA is newly assembled and trained for this study, its null results have a narrower interpretation than Paper 1B results on a released externally validated checkpoint. Failure at R01.5 may identify a decoder-interface limitation; failure at RESA-0 may reflect writer/optimization/capacity or task-regime limits; failure at RESA-1/2 may reflect non-transfer of consolidation/routing hypotheses to the tested frozen decoder. No single RESA null may be promoted into a claim that addressable persistent memory, consolidation, or history-conditioned acquisition is impossible in general. The strongest permitted negative claim is always configuration-specific and must name the tested architecture, backbone, training exposure, state budget, interface, and resource ceiling.

This asymmetry is accepted because mechanism design has become the scientific question. To reduce ambiguity, the study retains the oracle read gate, matched GMemLike-v1 and HomogeneousState-v1 comparators, capacity ladder, multiple seeds, development/confirmatory firewall, independent fixtures, naturalistic M6, and conditional M7 replication rather than treating RESA as self-validating.

## 14.5 v0.1.4 claim discipline: lifecycle synthesis is a hypothesis, not a solved stack

The combined literature now motivates a plausible memory hierarchy—fast sparse episodic E, compact contextual/access S, explicit memory-control policy, contextual/validity-aware retrieval, non-destructive consolidation, separate slow plastic A, and optional explicit archival evidence. No cited work demonstrates that entire stack, and v0.1.4 does not claim that assembling these components will necessarily produce superior lifelong memory. The contribution of RESA remains empirical decomposition: activate one property only when a registered failure or gate justifies it, and distinguish validated evidence from architectural synthesis.

# 15. Implementation work packages and reproducibility

The implementation should follow the existing POM governance pattern: small gated milestones, immutable raw artifacts, state census before outcome claims, cumulative evidence ledgers, separate pilot versus confirmatory work, and explicit resource authorization. The full R00-R15 sequence is a decision tree, not a commitment to execute every work package. The sequence below is a planning proposal rather than Cursor prompts.

| **WP** | **Scope**                                                                                                                                                                                                                                                                                                       | **Required artifact**                                                                                                                                                                                          |
|--------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| R00    | Pin base model, environment, v0.1.6 literature/recurrent-state/lifecycle freeze, branch, source revisions, development/confirmatory data firewall, provider/GPU quote, throughput benchmark plan, and Memory Lifecycle Benchmark v0.1.2 version.                                                                | RESA_BASELINE.md + claim-to-literature matrix + sealed fixture manifest + provisional RESA_RESOURCE_BASELINE.md                                                                                                |
| R01    | Implement canonical RESA state schema with dynamic K/V slots, serializer, hash, fresh-process restore                                                                                                                                                                                                           | State census + byte manifest + restore equivalence report                                                                                                                                                      |
| R01.5  | Oracle-qualify and freeze frozen-decoder memory read/injection interface using injection-sensitivity plus eight-binding selective-addressability gates; freeze oracle payload builder; then execute KeyGeometry-v1 before R02 writer training.                                                                  | Oracle interface report + intact cue×answer selectivity matrix + single-slot donor/sham matrix + wrong/permuted/random/erase controls + chosen injection spec + oracle payload builder + KeyGeometry-v1 report |
| R02    | Implement RESA-0 E bank, static anchors, dynamic K/V content lookup, gated transient writer, Fixed Raw Commit, hard lifecycle                                                                                                                                                                                   | Unit/integration tests + no-KV sanitation + oracle-canary regression                                                                                                                                           |
| R03    | Train/calibrate Binding-v2; run canonical RESA-0, GMemLike-v1, HomogeneousState-v1, and matched SparseRoute-v1 development comparison. If R01.5 SELECTIVE_PASS + adequate key geometry are established but all forward writers fail, activate DirectEOpt-v1 only under the v0.1.4 diagnostic rule.              | Pilot report + state capacity ladder + writer/comparator matrix + optional DirectEOpt state-existence diagnostic                                                                                               |
| R04    | Implement learned boundary Cψ plus same-checkpoint FixedCommit lesion and separately trained FixedCommit baseline                                                                                                                                                                                               | Update-v1 causal-use + architecture-advantage report                                                                                                                                                           |
| R05    | Implement access-state allocation/write routing plus same-checkpoint and separately trained routing-off controls                                                                                                                                                                                                | Route-v1 paired causal-use + architecture-advantage report                                                                                                                                                     |
| R06    | Implement wrong-donor/sham/slot interventions                                                                                                                                                                                                                                                                   | Intervention sanitation + selective predictions                                                                                                                                                                |
| R07    | Add compact GDN2 S in development, census entire dual state, and execute SQualification-v1 before any M3 interpretation. Report geometry, deployed-readout discrimination, valid-donor S substitutions, shams, and state sanitation. Mamba-3 remains an alternative only under the registered reopen condition. | Dual-state bytes + SQualification-v1 report + E/S/full intervention pilot                                                                                                                                      |
| R08    | Implement strengthened Acquisition-v1 crossed H×C design with C0, write-freeze, pre-C restore, and targeted mediation                                                                                                                                                                                           | History-conditioned acquisition development report + interaction analysis                                                                                                                                      |
| R09    | Optional DART decoded read after gate                                                                                                                                                                                                                                                                           | Same-state-budget read-path ablation                                                                                                                                                                           |
| R10    | Optional Echo/SKA comparator                                                                                                                                                                                                                                                                                    | Alternative E-state comparison                                                                                                                                                                                 |
| R11    | Freeze confirmatory protocol, architecture, BPTT policy, thresholds, generators, and seeds                                                                                                                                                                                                                      | Preregistration + immutable configs/fixtures                                                                                                                                                                   |
| R12    | Blinded confirmatory causal study                                                                                                                                                                                                                                                                               | Blinded evidence package                                                                                                                                                                                       |
| R13    | Unblind/classify; independent fixture replication decision                                                                                                                                                                                                                                                      | Decision record + claim matrix                                                                                                                                                                                 |
| R14    | Naturalistic memory replication, independent task-family replication, and full-context ceiling                                                                                                                                                                                                                  | M6 generality report + claim-scope decision                                                                                                                                                                    |
| R15    | Conditional second-backbone replication after strong M0-M6 first-backbone result                                                                                                                                                                                                                                | M7 cross-backbone replication report + architecture-general claim decision                                                                                                                                     |

## 15.1 Minimum reproducibility package

- Exact base-model/tokenizer revisions and memory-module source commit.

- Complete trainable-parameter manifest and frozen-parameter hash/check.

- Canonical state schema, logical bytes, serialized bytes, dtype, device, shape, neutral state, and every auxiliary buffer.

- Raw train/dev/test fixture seeds and generators; held-out fixtures hash-sealed before confirmatory runs.

- Every context-boundary event logged with parent/child state hashes and runtime identity.

- Condition blinding map unavailable to the analysis path until registered unblinding.

- Raw per-row outputs, logits/probability margins where feasible, exclusions, failures, and compute telemetry.

- Exact implementation of wrong-donor, sham, erase, restore, write-freeze, slot permutation, E/S component swap, and routing-off interventions.

- Oracle read-interface qualification fixture, manually installed state payloads, candidate-interface configurations, selection criterion, and frozen post-R01.5 interface manifest.

- Training-graph manifest recording TBPTT horizon, detach sites, gradients across Cψ/routing, auxiliary-loss placement, and any training-only autograd state excluded from canonical Z.

- Development versus confirmatory fixture firewall: generator revisions, seeds, hashes, and access controls showing confirmatory tasks were not used for read-path/capacity/architecture selection.

- Separately trained baseline checkpoints/configs for FixedCommit-only and routing-off conditions, distinct from same-checkpoint lesion runs.

- Claim-to-literature audit updated immediately before preregistration and release.

- Resource ledger containing provider/GPU type, quoted and effective \$/accelerator-hour, accelerator-hours, wall-clock runtime, peak VRAM, tokens/examples per hour, retries, failed-run spend, and cumulative spend by authorization stage.

- Post-R01.5 resource forecast that converts measured throughput into expected cost per seed, per fixture family, and per activated mechanism stage before R02 authorization.

## 15.2 Compute and wall-clock authorization gates

RESA is a training study rather than a frozen-checkpoint inference qualification. Resource governance therefore uses two simultaneous hard ceilings: accelerator-hours and actual rental dollars. The dollar limits below are authorization maxima, not predicted spend. Whichever ceiling is reached first stops the stage. R00 must record the actual provider quote and measured throughput; R01.5 must issue RESA_RESOURCE_BASELINE.md with a revised run-count forecast before R02 can begin.

Wall-clock ranges below are planning ranges for active engineering and run execution after prerequisites are available; they are not commitments and do not include external queue delays, literature-review time, or manuscript preparation. The default cost-control posture is to qualify the smallest viable modern frozen decoder first. A larger 4B-class development backbone is not automatically authorized if a smaller model can answer the mechanism question.

| **Stage**                       | **WPs**   | **Authorization**                                   | **Cum. accel. h** | **Cum. rental \$** | **Wall-clock**       |
|---------------------------------|-----------|-----------------------------------------------------|-------------------|--------------------|----------------------|
| A - preflight                   | R00-R01.5 | Selective oracle reader qualification               | \<= 8 h           | \<= \$20           | 1-2 active days      |
| B - RESA-0                      | R02-R03   | After R01.5 SELECTIVE_PASS + resource forecast      | \<= 40 h          | \<= \$60           | 2-5 additional days  |
| C - consolidation/access        | R04-R06   | After M0; test Cpsi + access-state hypotheses       | \<= 100 h         | \<= \$150          | 3-7 additional days  |
| D - dual/optional development   | R07-R10   | Only if a prior gate activates S or an optional arm | \<= 180 h         | \<= \$250          | 4-10 additional days |
| E - confirmation/generalization | R11-R14   | Frozen architecture + power/run-count estimate      | \<= 300 h         | \<= \$400          | 5-14 additional days |
| F - second backbone             | R15 / M7  | Separate post-M0-M6 decision                        | \+ \<= 150 h      | \+ \<= \$200       | 3-10 additional days |

Authorization mechanics: (1) unused capacity from an earlier stage does not automatically transfer into an unqualified later stage; (2) exceeding a cumulative accelerator-hour or dollar ceiling requires a versioned decision record before additional spend; (3) failed or aborted runs count toward the ledger unless the provider did not charge them; (4) the R01.5 forecast may lower later ceilings without changing the scientific architecture; raising a ceiling requires explicit written authorization; and (5) R15/M7 always requires a separate resource decision even if the first-backbone study finishes under budget.

The provisional first-backbone hard ceiling is therefore 300 accelerator-hours and \$400 rental spend through R14. This is deliberately an authorization ceiling rather than an estimate that the study should consume the full amount. At the historically used A40-class rates, actual spend may be much lower, but the active provider quote at execution is the source of truth and must be recorded rather than assumed.

## 15.3 v0.1.4 development contingencies and resource accounting

The new v0.1.4 diagnostics and comparators do not raise the existing resource ceilings. KeyGeometry-v1 and the selective-reader work remain inside Stage A unless their charged runtime would exceed the 8-hour/\$20 ceiling. SparseRoute-v1 is counted inside Stage B and must be compute-/exposure-matched as closely as practical to canonical RESA-0. DirectEOpt-v1, if activated, counts against the active Stage B/C ceiling and requires its own run ledger because per-example optimization can dominate cost. ContextValidityRead-v1 and scalable-E branches remain Stage D-or-later arms activated only by registered failures. Any upward ceiling change requires a new resource decision record before spend.

## 15.4 v0.1.6 execution impact: canonical roadmap unchanged; MoNe arm separately activated

The canonical RESA Engineering Roadmap v0.1.0 remains governing for R00-R15 because v0.1.6 changes no immediate RESA gate or work-package order. MemoryTrap/Freshness/TypedRetention remain development benchmark additions until prospectively promoted. A MoNe-POM qualification is not implicitly authorized by the RESA resource ladder; it requires its own activation decision, code/checkpoint provenance record, state census, and resource ceiling.

# 16. Alternatives and deferred mechanisms

## 16.1 Echo/SKA as a parallel episodic-state arm

If RESA-0 slots fail arbitrary binding despite a validated read/write path, Echo/SKA is the most principled alternative because it directly demonstrates strong constant-state associative recall without a KV cache. \[6\] The comparison should match persistent-state bytes as closely as practical and use the identical POM hard-reset fixture. A positive Echo result with weak selective editability would identify a genuine storage-versus-surgery trade-off rather than simply “better memory.”

## 16.2 Tensor-style topology

Activate only if routing diagnostics show repeated collisions, diffuse writes, or unstable slot allocation. Replace a flat anchor set with a fixed learned low-dimensional topology and local soft writes inspired by Tensor Memory. \[8\] Keep topology dimension an engineering choice rather than a biological/spatial claim.

## 16.3 PMNet phasor dynamics

Activate only if long-unroll training exhibits recurrent instability or address drift that simpler anchors/gates cannot solve. PMNet’s unitary phasor recurrence and segment-aware gradient normalization are plausible remedies, but adopting them prematurely would confound the causal role of addressability with a change in state algebra. \[9\]

## 16.4 Mamba-3 global state

Use as a preregistered S-operator alternative after GDN2 if the global-state arm fails on state tracking despite intact E. Mamba-3 is more expressive and reports strong state-tracking gains, but it should not be added to solve episodic binding because that would test the wrong failure hypothesis. \[12\] Any promoted S operator must independently pass SQualification-v1 before M3.

## 16.5 TTT / fast weights

Test-Time Training and fast-weight state represent a different ontology: persistent experience changes a small learned function or parameter-like state rather than an activation-like memory. This is highly relevant to later developmental adaptation, but it blurs POM’s Z_t versus A_t distinction. Keep fast-weight persistence out of canonical RESA v0.1.6. MoNe is now registered as a separate fast-plastic POM carrier family requiring its own state census, activation decision, and resource gate; it remains prohibited as a hidden rescue path.

## 16.6 Metis / memory-native foundation models

Memory-native mid-trained foundation models are valuable later as a cross-architecture replication. They should not be the first RESA substrate because the frozen conventional decoder gives POM a cleaner attribution claim: the pretrained cognitive substrate is constant and the inherited state object is the manipulated trajectory variable.

## 16.7 Sparse routed and scalable episodic-memory branches

SparseRoute-v1 is a matched development comparator inspired by Raven, MoM, and RAM-Net. It preserves the same frozen decoder, qualified read path, canonical E schema, state budget, hard boundary, training exposure, and fixture family while changing only the write/allocation policy toward sparse selected-slot updates. It is intended to test whether isolated writes reduce interference; it is not presented as a reproduction of Raven. \[20,21,23\] If small E later demonstrates a genuine state-capacity ceiling, SDM-like sparse explicit state and FwPKM-like sparse fast-weight state become competing scalable-E branches. SDM is cleaner for POM state census; FwPKM may offer higher adaptive capacity but moves toward optimizer/fast-weight ontology and requires complete optimizer-state accounting. \[22,41\]

## 16.8 Context/validity/trust-gated readout

ContextValidityRead-v1 is registered only after simple qualified retrieval and RESA-2 write-routing have been independently characterized. The hypothesis is that mature recall should combine content similarity, inherited context, validity/trust, and a null-retrieval option rather than forcing the highest-scoring stored memory to influence the model. C-GAR, FocusMem, RaMem, TokenMem, and PersistBench motivate this arm. \[28-31,40\] It must be tested as its own causal module so read-side gating is not confused with RESA-2's write/allocation access-state effect.

## 16.9 Admission/retention under capacity pressure

Admission-v1 is deferred until the basic E store succeeds and a controlled capacity/write-pressure failure exists. The learned controller may use novelty, prediction residual, conflict, repetition, estimated future utility, source trust, current context, and capacity pressure, but no single proxy such as surprise is assumed sufficient. HAM, AURA, and MIRAS motivate explicit admission/retention as a separate operation. \[32-34\] Random/periodic/FIFO/weakest/recent baselines remain mandatory.

## 16.10 Slow plastic state A_t and provenance-preserving consolidation

The mature memory architecture may eventually include slower plastic adaptation A_t, but A_t remains outside fast latent Z_t and under the separate Paper 2/developmental-adaptation program. FwPKM, Palimpsa, MIRAS/Nested-Learning-style approaches are relevant prior art for later plastic state, not RESA-0. When fast episodes are consolidated into slower abstractions, the research system must preserve source lineage or recoverable episodic evidence because repeated consolidation can itself degrade memory. \[35,36,41\] A production system may additionally maintain explicit cold archival evidence M_ext; POM tests must hold that carrier fixed or disable it when attributing effects to Z_t.

## 16.11 Historical state anchors and read-during-reasoning policy

MARCH and Memory Caching motivate the possibility that selected prior recurrent organizations may sometimes be useful in addition to item-level episodes, but their growing memory banks violate the strict bounded-state default. \[25,26\] Memoir separately reports a learning-speed advantage from reading fast memory during iterative reasoning while deferring writes, which is directionally consistent with RESA's transient-proposal-then-boundary-commit discipline but does not establish a universal prohibition on intra-reasoning updates. \[42\] Both remain deferred unless the simpler lifecycle exposes the corresponding failure.

## 16.12 MoNe / fast-plastic distributed neural memory

MoNe is now a high-priority separate POM carrier family rather than an undifferentiated TTT note. Its attraction is strong frozen-Transformer retrieval from a bounded, reusable fast-weight state; its scientific cost is a much larger and more distributed state ontology than RESA E/S. Do not merge it into canonical RESA without a new architecture decision. \[45\]

## 16.13 Retrieval-experience state and memory-use governance

EARM suggests that retrieval policy itself can accumulate reusable history. Memory Is Not Always Needed, MemTrapBench, WMT, and MemGuard suggest that a mature system must learn whether memory should be used, retained, trusted, or suppressed. These mechanisms remain later controller hypotheses. If the controller becomes trajectory-dependent, its state must be added to the canonical POM census rather than hidden in orchestration. \[46-48,50,53\]

## 16.14 Typed retention, freshness, and hybrid skill/schema memory

The Compaction Cliff, Stale Constraints, Dual-Layer Agentic Memory, DG-Mem, and Recuris motivate typed retention, provenance/currentness checks, and heterogeneous episodic/schema/skill memory in production systems. They do not replace the fast latent-state experiment and belong primarily to the hybrid/slow-memory track. \[49,51,52,54,55\]

# 17. Final recommendation

Proceed with RESA as a prospectively separated mechanism-development program, and treat v0.1.6 as the active pre-implementation architecture, governance, and literature-contingency freeze. R00 and R01 may begin under Stage A authorization. R02 remains blocked until R01.5 establishes selective multi-binding oracle use through the chosen frozen-decoder interface, freezes the injection/read path and oracle payload builder, completes the prospectively defined KeyGeometry-v1 diagnostic, records the TBPTT/detach policy, seals the development/confirmatory firewall, and publishes the measured RESA_RESOURCE_BASELINE.md used to authorize Stage B. Canonical RESA-0 remains the minimal dynamic-key/value episodic bank with Fixed Raw Commit. SparseRoute-v1 is a matched development comparator rather than a replacement. Learned consolidation, inherited-state-conditioned future allocation, contextual/validity-aware readout, admission/retention, scalable sparse E, and slower plastic A are activated only through their separately registered gates. RESA-3/M3 is separately blocked until the exact trained S mechanism returns SQUAL_PASS under v0.1.6.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<thead>
<tr class="header">
<th><p><strong>WHY THIS IS THE RIGHT ORDER</strong></p>
<p>Each stage answers one scientific question. If RESA-0 solves arbitrary binding, addressability was the missing property. If Cψ improves only conflicting updates, boundary transformation was necessary for revision. If routing-on beats routing-off while immediate recall is matched, inherited state is an access state. If S then adds a distinct transplantable effect, dual-state organization is justified. This sequence turns architecture design into causal science rather than architecture accumulation.</p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

The strongest downstream experiment remains Acquisition-v1, now strengthened to identify a history × common-event interaction rather than simple post-C divergence. Two histories form Z_A/Z_B; history is destroyed; each state receives C or matched C0; the incremental effect of C differs in a preregistered direction; write-freeze or exact pre-C restoration removes that new effect; and valid donor/component substitutions transfer it while shams do not. A robust result would show that causal history is part of the bounded computational organization through which the system acquires its future, without implying consciousness or metaphysical identity.

M6 naturalistic replication is a load-bearing part of any broad functional claim. If M0-M6 are strongly positive, a conditional M7 second-backbone replication should follow before describing the result as architecture-general. This staging protects generality without turning cross-backbone compute into an early blocker.

## 17.1 Outside-view expectation calibration

The accumulated 2026 literature should reduce confidence in an uninterrupted first-pass sweep through the full RESA ladder. Strong published systems still report partial failures in multi-association retrieval, writer optimization, frozen-representation geometry, retention, and state use. The project therefore does not resource-plan on M0-M6 success. Early stop after R01.5, M0, M1, or M2 is an expected and scientifically useful outcome when the failure is localized by the frozen gates. Full M0-M6 success remains an upside scenario that would require subsequent M7 replication before architecture-general language.

No numerical success prior is treated as evidence, a stopping threshold, or a preregistered endpoint. This expectation calibration exists to prevent the governance documents from being read as a prediction that every registered mechanism will qualify merely because a path to test it exists.

## 17.2 v0.1.6 recommendation

Proceed with the canonical R00 -\> R01 -\> R01.5 sequence without adding MoNe, memory traps, verifier metadata, or conditional injection to RESA-0. The August 18-28 evidence strengthens the memory-lifecycle thesis but does not answer the current minimal causal question. MoNe should be prepared as a separate POM carrier qualification after a specific activation decision, while MemoryTrap-v1 and freshness/typed-retention fixtures expand development evaluation of later memory-control mechanisms.

# References

External sources are primary papers or official project pages where available. Status is stated because much of the 2026 literature is recent preprint work.

\[1\] Lei, J., Zhang, D., Li, J., et al. (2026). δ-mem: Efficient Online Memory for Large Language Models. arXiv:2605.12357. [<u>Source</u>](https://arxiv.org/abs/2605.12357) *Preprint.*

\[2\] Liu, Z., Sun, R., Yang, H., et al. (2026). LiveMem: Maintaining Memory State Continuity in Long-Running LLM Inference. arXiv:2608.02515. [<u>Source</u>](https://arxiv.org/abs/2608.02515) *Preprint.*

\[3\] Xu, X. (2026). G-MemLLM: Gated Latent Memory Augmentation for Long-Context Reasoning in Large Language Models. arXiv:2602.00015. [<u>Source</u>](https://arxiv.org/abs/2602.00015) *Preprint/course project as described by the paper.*

\[4\] Fang, Y., Yu, W., Zhong, S., Ye, Q., Xiong, X., & Wei, L. (2025/2026). Artificial Hippocampus Networks for Efficient Long-Context Modeling. arXiv:2510.07318. [<u>Source</u>](https://arxiv.org/abs/2510.07318) *Preprint; official ByteDance code available.*

\[5\] Cui, W. (2026). A Hippocampus for Linear Attention: An Exact Memory for What the Recurrent State Forgets. arXiv:2607.02303. [<u>Source</u>](https://arxiv.org/abs/2607.02303) *Preprint.*

\[6\] Sridhar, A., & Johansen, A. (2026). Echo: KV-Cache-Free Associative Recall with Spectral Koopman Operators. ACM Conference on AI and Agentic Systems (CAIS ’26). arXiv:2605.06997. DOI 10.1145/3786335.3813146. [<u>Source</u>](https://arxiv.org/abs/2605.06997) *Conference paper.*

\[7\] Qian, Y., Chen, S., Wang, P., Liu, J., Cai, S., & Xu, C. (2026). DART: Decoded Attention over Recurrent States for Efficient Long-Context Sequence Modeling. arXiv:2608.02032. [<u>Source</u>](https://arxiv.org/abs/2608.02032) *Preprint.*

\[8\] Swain, K., Han, S., Weidele, D. K. I., Martino, M., & Torralba, A. (2026). Tensor Memory: Fixed-Size Recurrent State for Long-Horizon Transformers. arXiv:2605.27686. [<u>Source</u>](https://arxiv.org/abs/2605.27686) *Preprint.*

\[9\] Goo, S., Yun, H.-y., & Jung, S. (2026). Phasor Memory Networks: Stable Backpropagation Through Time for Scalable Explicit Memory. arXiv:2605.13370. [<u>Source</u>](https://arxiv.org/abs/2605.13370) *Preprint; official code linked by paper.*

\[10\] Goo, S., Yun, H.-y., & Jung, S. (2026). Consolidator: Learning Persistent Routed Memory Across Context Boundaries. arXiv:2608.11701. [<u>Source</u>](https://arxiv.org/abs/2608.11701) *Preprint submitted 12 Aug 2026.*

\[11\] Hatamizadeh, A., Choi, Y., & Kautz, J. (2026). Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention. arXiv:2605.22791. [<u>Source</u>](https://arxiv.org/abs/2605.22791) *Preprint; official NVIDIA code available.*

\[12\] Lahoti, A., Li, K. Y., Chen, B., et al. (2026). Mamba-3: Improved Sequence Modeling using State Space Principles. arXiv:2603.15569. [<u>Source</u>](https://arxiv.org/abs/2603.15569) *Preprint/OpenReview; official Mamba repository supports Mamba-3.*

\[13\] Dokme, A., & Heck, L. (2026). Selective State-Space Adaptation and Retrieval for Language Model Reasoning. arXiv:2607.19326. [<u>Source</u>](https://arxiv.org/abs/2607.19326) *Preprint.*

\[14\] Jeong, H. (2026). Trained Persistent Memory for Frozen Decoder-Only LLMs. arXiv:2603.22329. [<u>Source</u>](https://arxiv.org/abs/2603.22329) *Preprint.*

\[15\] Wang, Y., Gao, Y., Chen, X., et al. (2024). MEMORYLLM: Towards Self-Updatable Large Language Models. ICML 2024 / PMLR; arXiv:2402.04624. [<u>Source</u>](https://arxiv.org/abs/2402.04624) *Peer-reviewed conference work.*

\[16\] Wang, Y., et al. (2025). Extending MemoryLLM with Scalable Long-Term Memory (M+). arXiv:2502.00592. [<u>Source</u>](https://arxiv.org/abs/2502.00592) *Preprint / subsequent conference lineage; cited here for retriever-augmented latent-memory result.*

\[17\] Dai, Z., Yang, Z., Yang, Y., et al. (2019). Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context. ACL 2019. [<u>Source</u>](https://arxiv.org/abs/1901.02860) *Peer-reviewed conference work.*

\[18\] Bulatov, A., Kuratov, Y., & Burtsev, M. (2022). Recurrent Memory Transformer. arXiv:2207.06881. [<u>Source</u>](https://arxiv.org/abs/2207.06881) *Preprint / recurrent-memory-token precedent.*

\[19\] Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to Memorize at Test Time. arXiv:2501.00663. [<u>Source</u>](https://arxiv.org/abs/2501.00663) *Preprint / test-time neural memory precedent.*

\[20\] Afzal, A., Bick, A., Xing, E. P., Cevher, V., & Gu, A. (2026). Raven: High-Recall Sequence Modeling with Sparse Memory Routing. arXiv:2607.25357. https://arxiv.org/abs/2607.25357

\[21\] Du, J., Sun, W., Lan, D., Hu, J., & Cheng, Y. (2025). MoM: Linear Sequence Modeling with Mixture-of-Memories. arXiv:2502.13685. https://arxiv.org/abs/2502.13685

\[22\] Cabannes, L., Mazaré, P.-E., Szilvasy, G., Douze, M., Lomeli, M., Auzina, I. A., Carpentier, J., Synnaeve, G., & Jégou, H. (2026). Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity. arXiv:2607.07386. https://arxiv.org/abs/2607.07386

\[23\] Xiao, K., Li, H., Dong, L., & Xing, G. (2026). RAM-Net: Expressive Linear Attention with Selectively Addressable Memory. arXiv:2602.11958. https://arxiv.org/abs/2602.11958

\[24\] Kuratov, Y., Kairov, M., Bulatov, A., Rodkin, I., & Burtsev, M. (2026). GradMem: Learning to Write Context into Memory with Test-Time Gradient Descent. arXiv:2603.13875 / ICML 2026. https://arxiv.org/abs/2603.13875

\[25\] Zhang, M., Yang, K., Yu, S., Hua, E., Ding, N., Hu, X., Zhou, B., Lu, C., & Sun, Y. (2026). MARCH: Scaling Recurrent Memory with Content-Routed State Anchors. arXiv:2608.12435, submitted 12 Aug 2026. https://arxiv.org/abs/2608.12435

\[26\] Behrouz, A., Li, Z., Deng, Y., Zhong, P., Razaviyayn, M., & Mirrokni, V. (2026). Memory Caching: RNNs with Growing Memory. arXiv:2602.24281. https://arxiv.org/abs/2602.24281

\[27\] Wind, M. (2026). Prometheus Mind: Retrofitting Memory to Frozen Language Models. arXiv:2601.15324. https://arxiv.org/abs/2601.15324

\[28\] Choraria, M., Gerogiannis, A., Jayaraman, V., Mani, A., & Varshney, L. R. (2026). Context-Gated Associative Retrieval: From Theory to Transformers. arXiv:2605.10970. https://arxiv.org/abs/2605.10970

\[29\] Zhang, Z., Li, B., Ju, J., Shi, Y., Wang, Q., Wang, H., Chen, W., & Wang, T. (2026). FocusMem: Factorizing Content, Readout, and Trust in Latent GUI Memory. arXiv:2608.04530. https://arxiv.org/abs/2608.04530

\[30\] Yu, C., Zheng, C., Lu, Z., He, Y., Huang, Y., Zhang, Y., Xu, Y., & Jin, Z. (2026). TokenMem: Faithful Knowledge Injection for Frozen LLMs. arXiv:2607.22625. https://arxiv.org/abs/2607.22625

\[31\] Yang, W., Kan, B., Li, S., Li, L., Qin, Y., Li, J., Bogdan, P., & Thomason, J. (2026). RaMem: Contextual Reinstatement for Long-term Agentic Memory. arXiv:2606.22844. https://arxiv.org/abs/2606.22844

\[32\] Lufkin, L., et al. (2026). Hybrid Associative Memories. arXiv:2603.22325. https://arxiv.org/abs/2603.22325

\[33\] Chen, J. (2026). AURA: Action-Gated Memory for Robot Policies at Constant VRAM. arXiv:2606.02775. https://arxiv.org/abs/2606.02775

\[34\] Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025/2026). It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization (MIRAS). arXiv:2504.13173. https://arxiv.org/abs/2504.13173

\[35\] Zhang, D., Lin, Y., Wu, Z., Sun, Y., Li, B., Li, D., & Peng, H. (2026). Useful Memories Become Faulty When Continuously Updated by LLMs. arXiv:2605.12978. https://arxiv.org/abs/2605.12978

\[36\] Bonnet, D., Lohoff, J., Finkbeiner, J., Skhikerujah, E., & Neftci, E. (2026). Learning to Remember, Learn, and Forget in Attention-Based Models (Palimpsa). arXiv:2602.09075. https://arxiv.org/abs/2602.09075

\[37\] Pandey, V., & Singh, G. (2026). Variational Linear Attention: Stable Associative Memory for Long-Context Transformers. arXiv:2605.11196. https://arxiv.org/abs/2605.11196

\[38\] Hao, X., Zhang, Z., Lin, Z., Sun, Y., Guo, Z., Zhang, X., Liang, Y., Xiong, F., & Li, Z. (2026). MemOps: Benchmarking Lifecycle Memory Operations in Long-Horizon Conversations. arXiv:2607.12893. https://arxiv.org/abs/2607.12893

\[39\] Zou, J., & Donz, A. (2026). Memory-Managed Long-Context Attention: A Preliminary Study of Editable Request-Local Memory. arXiv:2606.28876. https://arxiv.org/abs/2606.28876

\[40\] Pulipaka, S., Chen, O., Sharma, M., Bajwa, T. S., Raina, V., & Sheth, I. (2026). PersistBench: When Should Long-Term Memories Be Forgotten by LLMs? arXiv:2602.01146. https://arxiv.org/abs/2602.01146

\[41\] Zhao, T., & Jones, L. (2026). Fast-weight Product Key Memory. arXiv:2601.00671. https://arxiv.org/abs/2601.00671

\[42\] Jaber, J., & Jaber, O. (2026). Memoir: Should a Model Write to Its Memory While It Thinks? arXiv:2607.20792. https://arxiv.org/abs/2607.20792

\[43\] Wagh, B., & Singh, A. (2026). Lost in State Space: Probing Frozen Mamba Representations. arXiv:2605.00253. https://arxiv.org/abs/2605.00253

\[44\] Young, J. (2026). WriteSAE: Sparse Autoencoders for Recurrent State. arXiv:2605.12770. https://arxiv.org/abs/2605.12770

\[45\] Cho, W., Chae, K., Orekondy, T., et al. (2026). MoNe: Modular Neural Memory for Efficient Long Context Inference. arXiv:2608.17616. https://arxiv.org/abs/2608.17616

\[46\] Wang, M., Luo, H., Xu, Z., et al. (2026). MemTrapBench: Benchmarking Cognitive Traps in LLM Memory Use. arXiv:2608.20202. https://arxiv.org/abs/2608.20202

\[47\] Dao, Q., Kathalkar, P., & Eaton, K. (2026). Weighted Memory Tree: Remembering What Matters for Long-Horizon LLM Agents. arXiv:2608.20631. https://arxiv.org/abs/2608.20631

\[48\] Wang, H., Dong, G., Liang, H., et al. (2026). MemGuard: Persisting Verifier Signals for LLM-Agent Memory Governance. arXiv:2608.21867. https://arxiv.org/abs/2608.21867

\[49\] Li, W., Nie, D., Lan, R., et al. (2026). Dual-Layer Agentic Memory with Fast Write Routing and Slow Consolidation. arXiv:2608.22215. https://arxiv.org/abs/2608.22215

\[50\] Feng, Q., Ding, C., & Fan, J. (2026). The Retriever Should Remember: Experience-Amortized Reranking for Long-Term Agent Memory. arXiv:2608.22767. https://arxiv.org/abs/2608.22767

\[51\] Zerhoudi, S., Mitrovic, J., & Granitzer, M. (2026). The Compaction Cliff in Long-Running AI Agent Memory. arXiv:2608.22752. https://arxiv.org/abs/2608.22752

\[52\] Wang, J., Shen, T., Yang, Y., & Yang, M.-H. (2026). Dual-Grained Agent Memory and Shapley Context Attribution for Multimodal Agentic Learner. arXiv:2608.23268. https://arxiv.org/abs/2608.23268

\[53\] Bi, Z., Chen, X., Wang, Y., et al. (2026). Memory Is Not Always Needed: Characterizing Conditional Memory in Scientific Reasoning. arXiv:2608.23982. https://arxiv.org/abs/2608.23982

\[54\] Yu, Z., Wu, Y., Yin, Z., et al. (2026). Recursive Experiential-Working Memory Evolution for Long-Horizon Agent Harnesses (Recuris). arXiv:2608.24876. https://arxiv.org/abs/2608.24876

\[55\] Nakayashiki, K. (2026). When Stale Constraints Go Unchecked: Budgeted Verification Failures in Inherited Agent Memory. arXiv:2608.25553. https://arxiv.org/abs/2608.25553

# Internal POM project sources

**\[POM-CORE\]** POM Core Continuity Architecture v0.3.1 (2 Aug 2026). Governs bounded state, process/state separation, no-KV primary boundary, interventions, lineage, and claim limits.

**\[POM-1B\]** POM Paper 1B Rough Draft v0.1 (13 Aug 2026) and its underlying Paper 1B evidence chain. Used for δ-mem state census, restore semantics, HotpotQA lifecycle result, EpisodicBinding stop, and claim limits.

**\[POM-LM\]** DR-2026-08-11-007 LiveMem State-Only Admission Outcome and Native-Hybrid Follow-up v0.1 plus LM-A06 closure evidence. Used for FAIL_POM_LIFECYCLE interpretation and composite-state follow-up boundary.

**\[POM-AUDIT\]** POM Paper 1B Mechanism and Prior-Art Audit v0.5 and POM prior-art seed/audit documents. Used for mechanism-selection provenance and novelty discipline.

\[POM-1B-ACT\] DR-2026-08-07-005 Paper 1B Mechanism Qualification Activation v0.4/v0.5 and Paper 1B Engineering Roadmap v0.4. Used for the explicit “adopt rather than invent” rationale and historical \$20/\$40/\$60 compute-governance precedent.

**\[POM-DEEP\]** Deep Research: Persistent State Mechanisms for POM (13 Aug 2026). Used as a prior synthesis; this specification supersedes its architecture priority where the focused audit gives stronger guidance.

\[POM-RESA-REVIEW\] Independent skeptical design review of RESA v0.1 (13 Aug 2026). Used prospectively to identify dynamic-key/addressing, read-interface, baseline, acquisition-identification, BPTT, teacher-leakage, comparator, and data-firewall ambiguities before implementation. It is a review input, not external prior art.

\[POM-RESA-REVIEW-2\] Independent skeptical implementation-readiness review of RESA v0.1.1 (13 Aug 2026). Used prospectively to strengthen R01.5 selective multi-binding qualification, clarify TBPTT interpretation, reinforce E/S claim discipline, and stage naturalistic plus second-backbone generalization before implementation outputs were inspected.

\[POM-RESA-REVIEW-3\] Sonnet 5 skeptical evaluation of RESA v0.1.2 (13 Aug 2026), provided before implementation. Used prospectively to make the adopt-versus-invent transition explicit, restore compute/time authorization gates, and record the Consolidator scale/domain transfer risk. It is a governance review input, not external prior art.

\[POM-RESA-REVIEW-4\] Independent literature/architecture critique supplied 15 Aug 2026 and the subsequent primary-paper audit. Used prospectively to distinguish validated evidence from synthesis, retain canonical RESA-0, register sparse-routing and direct-state-optimization diagnostics, preserve Z_t/A_t ontology, and strengthen lifecycle/consolidation claim discipline before implementation.

\[POM-RESA-DR-004\] DR-2026-08-15-RESA-004 Memory Lifecycle and New Prior-Art Amendment. Governs the v0.1.4 literature-contingency additions and confirms no automatic resource-ceiling increase.

\[POM-RESA-DR-005\] DR-2026-08-15-RESA-005 Recurrent-State Qualification and Expectation Recalibration. Governs v0.1.5 SQualification-v1, recurrent-state prior art, and outside-view expectation calibration.

# Appendix A. RESA v0.1.6 decision register

| **ID** | **Decision**                                                                                                                                                                                                         | **Status**                            | **Reopen condition**                                                                                                                                                                                                               |
|--------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| D01    | Use addressable E slots before adding a larger recurrent state                                                                                                                                                       | Adopt                                 | RESA-0 fails because read/write interface, not addressability, is diagnosed as limiting.                                                                                                                                           |
| D02    | Use static anchors for stable physical slot identity while canonical E stores dynamic trajectory-written K/V content                                                                                                 | Adopt / strengthened in v0.1.1        | Development evidence shows dynamic keys are unnecessary or materially destabilize qualified retrieval.                                                                                                                             |
| D03    | Learned Cψ is a tested hypothesis against deterministic Fixed Raw Commit                                                                                                                                             | Adopt / clarified in v0.1.1           | Fixed Raw Commit is equivalent or better on preregistered revision tasks.                                                                                                                                                          |
| D04    | Explicit E→future allocation/write routing is the core access-state hypothesis; dynamic-key lookup exists earlier                                                                                                    | Adopt / clarified in v0.1.1           | Routing-off is equivalent after matched training and read-path control.                                                                                                                                                            |
| D05    | GDN2 is first S operator                                                                                                                                                                                             | Adopt conditional                     | RESA-2 qualifies and dual-state hypothesis is activated.                                                                                                                                                                           |
| D06    | Mamba-3 is alternative S operator                                                                                                                                                                                    | Deferred                              | GDN2 S exhibits state-tracking/expressivity limitation.                                                                                                                                                                            |
| D07    | DART read is RESA-4 only                                                                                                                                                                                             | Deferred                              | Simple read qualifies but ambiguous/multi-use retrieval remains limiting.                                                                                                                                                          |
| D08    | Echo/SKA is parallel E comparator                                                                                                                                                                                    | Deferred/high priority                | RESA-0 infrastructure exists; binding benchmark can be matched fairly.                                                                                                                                                             |
| D09    | Tensor topology deferred                                                                                                                                                                                             | Deferred                              | Flat slots show measurable collision/locality failure.                                                                                                                                                                             |
| D10    | PMNet phasors deferred                                                                                                                                                                                               | Deferred                              | Training stability/BPTT failure motivates unitary dynamics.                                                                                                                                                                        |
| D11    | TTT/fast weights excluded from RESA v0.1.3                                                                                                                                                                           | Adopt / carried forward               | Future study explicitly reopens Z_t versus A_t state class.                                                                                                                                                                        |
| D12    | Strengthened Acquisition-v1 H×C interaction is the strongest target benchmark                                                                                                                                        | Adopt / strengthened in v0.1.1        | Fixture cannot be qualified without leakage or lacks preregistered directional predictions.                                                                                                                                        |
| D13    | Oracle-qualified decoder read interface is mandatory before writer training                                                                                                                                          | Adopt v0.1.1                          | No candidate low-complexity interface passes oracle state-use gate; stop/redesign interface before RESA-0.                                                                                                                         |
| D14    | Cψ/routing claims require both same-checkpoint lesions and separately trained matched baselines                                                                                                                      | Adopt v0.1.1                          | A later formal identification argument shows one comparison fully subsumes the other; otherwise both remain required.                                                                                                              |
| D15    | Training uses preregistered TBPTT with explicit detach/gradient semantics; no unbounded BPTT                                                                                                                         | Adopt v0.1.1                          | Resource study or mechanism failure justifies a versioned amendment before scientific comparison.                                                                                                                                  |
| D16    | GMemLike-v1 and HomogeneousState-v1 are mandatory matched comparators; released δ-mem is external only                                                                                                               | Adopt v0.1.1                          | Comparator implementation is infeasible or scientifically mismatched and a replacement is prospectively approved.                                                                                                                  |
| D17    | Development/confirmatory architecture-selection firewall is mandatory                                                                                                                                                | Adopt v0.1.1                          | Never relaxed for confirmatory claims; only a new independent confirmatory set can replace a contaminated one.                                                                                                                     |
| D18    | R01.5 must prove eight-binding selective oracle addressability and single-slot causal specificity, not only state injection sensitivity                                                                              | Adopt v0.1.2                          | Only a prospective amendment before R01.5 outputs are inspected may change the oracle selectivity gate.                                                                                                                            |
| D19    | M6 naturalistic generalization is load-bearing; M7 second-backbone replication is conditional after a strong first-backbone result and required for architecture-general claims                                      | Adopt v0.1.2                          | May be narrowed only if the final claim is explicitly backbone-specific; may be strengthened if replication resources permit.                                                                                                      |
| D20    | E/S labels denote engineered state classes; biological or spontaneous-module interpretations require separate evidence and are not inferred from dissociation alone                                                  | Adopt v0.1.2                          | Not reopened by performance alone; only separate mechanistic/biological evidence can justify stronger language.                                                                                                                    |
| D21    | v0.1.2 froze the pre-implementation architecture; v0.1.3 adds governance/resource clarification without reopening that architecture                                                                                  | Carried forward / clarified v0.1.3    | Architecture may reopen only on registered failure conditions or an implementation-blocking contradiction documented before affected confirmatory evidence is inspected.                                                           |
| D22    | Custom RESA mechanism development is authorized as a separate post-Paper-1B scientific question because the released delta-mem carrier established a lifecycle-positive but arbitrary-binding-limited boundary       | Adopt v0.1.3                          | Reopen only if a directly adoptable external mechanism is shown before R02 to answer the same question with materially cleaner identification or if Paper 1B evidence provenance changes.                                          |
| D23    | A RESA null is configuration-specific and cannot falsify addressable persistent state, consolidation, or access-state memory in general                                                                              | Adopt v0.1.3                          | May be strengthened only after independent architectures/backbones fail under matched qualified interfaces and adequate training/resource conditions.                                                                              |
| D24    | Consolidator is a mechanistic precedent with a major scale/domain transfer gap; RESA-2 is a cross-architecture/domain test, not assumed replication                                                                  | Adopt v0.1.3                          | Reopen if new LLM-scale evidence directly validates the same state-conditioned routing lifecycle before RESA-2 preregistration.                                                                                                    |
| D25    | Resource stages use hard accelerator-hour and dollar ceilings; R01.5 must recalibrate the forecast before R02, and later ceiling increases require written authorization                                             | Adopt v0.1.3                          | Ceilings may be lowered from measured throughput without scientific amendment; increases require a versioned resource decision before spend.                                                                                       |
| D26    | First-backbone study through R14 has provisional hard ceilings of 300 accelerator-hours and \$400 rental spend; R15/M7 is separately authorized up to an additional 150 hours/\$200 only after strong M0-M6 evidence | Adopt v0.1.3                          | Any increase requires a new decision record; any decrease is allowed if it does not alter the scientific gate or power requirements.                                                                                               |
| D28    | Canonical RESA-0 remains the simple dynamic-K/V slot mechanism; Raven is a matched SparseRoute-v1 comparator, not a wholesale replacement                                                                            | Adopt v0.1.4                          | SparseRoute-v1 materially outperforms canonical writer under matched state/read/training conditions and a later decision promotes it.                                                                                              |
| D29    | Run KeyGeometry-v1 after R01.5 and before R02; P_sep/sparse address coding only on preregistered geometry failure                                                                                                    | Adopt v0.1.4                          | Selected backbone/tap already satisfies geometry criteria or a different failure is diagnosed.                                                                                                                                     |
| D30    | DirectEOpt-v1 is development-only state-existence diagnostic after oracle-read success + forward-writer failure                                                                                                      | Adopt conditional v0.1.4              | Forward writer qualifies; or a new decision promotes direct optimization into the mechanism ontology.                                                                                                                              |
| D31    | ContextValidityRead-v1 is separate from RESA-2 write-routing                                                                                                                                                         | Deferred / registered v0.1.4          | Simple retrieval qualifies but stale/irrelevant/context-conflict failure becomes limiting.                                                                                                                                         |
| D32    | SDM/RAM-Net/FwPKM scalable-E branches activate only after measured capacity/interference ceiling                                                                                                                     | Deferred / registered v0.1.4          | Small E hits preregistered capacity/interference criterion.                                                                                                                                                                        |
| D33    | Slow plastic A_t remains outside fast Z_t; explicit archive M_ext remains separate                                                                                                                                   | Adopt v0.1.4                          | Paper 2 or later state-ontology decision explicitly reopens classes.                                                                                                                                                               |
| D34    | Consolidation must preserve provenance/source evidence during research                                                                                                                                               | Adopt v0.1.4                          | A later validated mechanism demonstrates safe destructive compression under a separately approved protocol.                                                                                                                        |
| D35    | Memory Lifecycle Benchmark v0.1 is development diagnostic suite; M0-M7 remain primary confirmatory ladder                                                                                                            | Adopt v0.1.4                          | Later preregistration prospectively promotes a lifecycle endpoint before confirmatory outputs are inspected.                                                                                                                       |
| D36    | SQualification-v1 is mandatory before M3; raw-state geometry is diagnostic, while deployed-readout discrimination plus valid-donor causal use determine qualification                                                | Adopt v0.1.5                          | May be altered only prospectively before SQualification outputs are inspected, or if the chosen S operator has a state ontology for which these diagnostics are technically invalid and a replacement qualification is documented. |
| D37    | Full M0-M6 success is not the planning assumption; early gated failure is an expected and publishable localization outcome when executed prospectively                                                               | Adopt v0.1.5 governance clarification | No reopen needed for changing subjective confidence; scientific gates, thresholds, and claims remain governed independently of planning expectations.                                                                              |
| D38    | MoNe is registered as a separate fast-plastic POM carrier family F_t, not a canonical RESA component                                                                                                                 | Adopt v0.1.6                          | Requires separate activation decision, complete update-state census, and resource ceiling before execution.                                                                                                                        |
| D39    | MemoryTrap-v1 is a development lifecycle fixture; correct/relevant memory may still require suppression                                                                                                              | Adopt v0.1.6                          | May be promoted only prospectively before confirmatory outputs are inspected.                                                                                                                                                      |
| D40    | ContextValidityRead must eventually include an explicit null-memory action and whether/where/how-strongly control                                                                                                    | Register v0.1.6                       | Activates only after simple retrieval qualifies and memory-use interference becomes a measured limitation.                                                                                                                         |
| D41    | Retention/verifier metadata are later governance hypotheses; canonical RESA slot metadata is not expanded automatically                                                                                              | Register v0.1.6                       | Activates only after basic E formation and capacity/validity failure justify the added state.                                                                                                                                      |
| D42    | Retrieval-experience state is a future possible carrier and must be censused if trajectory dependent                                                                                                                 | Register v0.1.6                       | Requires new state-ontology decision before entering POM confirmation.                                                                                                                                                             |
| D43    | TypedRetention-v1 and FreshnessSupersession-v1 are added to lifecycle development                                                                                                                                    | Adopt v0.1.6                          | Promotion to confirmation requires separate preregistration.                                                                                                                                                                       |
| D44    | Canonical RESA roadmap order and resource ceilings remain unchanged by the August 18-28 literature amendment                                                                                                         | Adopt v0.1.6                          | Reopens only by new decision record tied to empirical failure or implementation-blocking evidence.                                                                                                                                 |

# Appendix B. Pre-implementation questions that must be resolved

- Which frozen decoder backbone is the cheapest substrate that still exposes stable hidden-state hooks and has an adequate full-context teacher path? Qwen3-0.6B/1.7B or a similarly small open model should be benchmarked before choosing a 4B training target.

- Which oracle-qualified decoder read interface and injection layer(s) pass the strengthened R01.5 selective multi-binding gate under the smallest reliable trainable parameter budget? Once chosen, the interface, oracle payload-construction rule, and selectivity thresholds are frozen before R02.

- Fixed Raw Commit is frozen as the RESA-0 boundary baseline. Remaining implementation question: what exact transient proposal fields (K, V, occupancy/strength) are committed, and how is untouched-slot byte identity verified?

- What is the smallest N×d configuration that passes Binding-v2? Capacity selection must be pilot-only and frozen before causal confirmation.

- How are teacher targets generated/cached so no target used during state formation can depend on a future probe, while later probe-phase teacher scoring remains valid after the state snapshot is committed?

- How are static anchors A_i initialized/regularized, and how are dynamic K_i initialized/written, so A_i remains shared infrastructure while K_i remains trajectory-specific canonical state?

- How will route-on/off be implemented so the read path is byte-equivalent and only the direct E contribution to routing changes?

- How will wrong-donor states be selected so they are in-distribution, prediction-distinct, and matched on non-target variables?

- Which TBPTT horizon (default two accepted transitions; optional four after resource qualification), detach sites, boundary randomization envelope, and gradient-through-Cψ policy are frozen before R03?

- Which independent fixture is generated by a separate seed/generator implementation to reduce tuning contamination?

- Which evidence would justify introducing S at all? The answer should be a failure/limitation of E-only, not architectural preference.

- What numerical criteria convert the development pilots into a frozen confirmatory protocol? These belong in the later preregistration, not this design document.

- What pre-output numerical thresholds qualify the eight-binding oracle interface for intact retrieval, single-slot donor transfer, unrelated-binding stability, and wrong/permuted/random/erased controls? These thresholds must be sealed before candidate-interface outputs are inspected.

- How will GMemLike-v1 and HomogeneousState-v1 be matched on backbone, training exposure, reset curriculum, persistent bytes, and compute, and which unavoidable mismatches will be reported rather than hidden as “equivalence”?

- Which Acquisition-v1 endpoints are mathematically H×C interactions, and what no-C/no-op-C control plus selective pre-C restore/write-freeze intervention is feasible for each fixture family?

- Which development generators/seeds are authorized for interface/capacity/architecture search, and where are confirmatory generators/seeds hash-sealed so they cannot influence those choices?

- Which second decoder family will serve as the conditional M7 replication target if M0-M6 qualify, and what minimum first-backbone evidence triggers that compute?

- What exact development backbone/GPU pairing, current provider \$/accelerator-hour, tokens/examples per hour, peak VRAM, and cost-per-seed are measured at R00/R01.5, and do those measurements keep Stage B inside the frozen resource ceilings?

- What minimum power/run-count estimate and expected failed-run allowance are required before authorizing the R11-R14 confirmatory/generalization budget?

- What exact language is permitted for E/S dissociation so functional specialization is reported without biological homology or spontaneous-module claims?

- What exact MoNe implementation/checkpoint and update-state census would be admitted for a separate MoNe-POM arm, and which trajectory-dependent fast-weight/momentum/optimizer variables must cross a hard boundary for exact continued updating?

- What development-only MemoryTrap-v1 construction demonstrates harmful use of correct/relevant memory without leaking the intended suppression strategy into training?

- What metrics distinguish semantic relevance, contextual applicability, currentness/supersession, verifier confidence, and “use no memory” so later ContextValidityRead claims do not collapse these distinct functions into one score?

# Appendix C. v0.1.1 amendment traceability

v0.1.1 is a prospective design-freeze amendment, not a change made after RESA scientific outcomes. It records the following reviewer-driven corrections before R02 training:

- Dynamic K/V episodic content replaces static-anchor-only retrieval.

- R01.5 oracle read-interface qualification blocks writer training until state use is demonstrated.

- Fixed Raw Commit replaces ambiguous IdentityMerge.

- Same-checkpoint lesion and separately trained architectural baseline are separated for Cψ/routing claims.

- Acquisition-v1 uses H×C interaction identification plus persistence/mediation controls.

- Teacher-information and TBPTT/detach semantics are explicit mechanism metadata.

- GMemLike-v1 and HomogeneousState-v1 become mandatory matched comparators.

- Development/confirmatory architecture-selection firewall is frozen before search.

No result produced under RESA v0.1 is being reinterpreted because implementation has not begun. If future evidence requires changing any item above, the change must receive a new version and decision record before the affected confirmatory data are inspected.

# Appendix D. v0.1.2 amendment traceability

v0.1.2 is a second prospective pre-implementation amendment. No RESA scientific training result or R01.5 candidate-interface output has been used to choose these changes. It records the following final gate/generalization clarifications:

- R01.5 is strengthened from oracle state-use to selective multi-binding oracle addressability with eight simultaneous nonce bindings and single-slot donor/sham specificity tests.

- The oracle payload-construction procedure becomes part of the frozen gate and explicitly bypasses the learned RESA writer.

- R01.5 reports INJECTION_FAILURE, NONSELECTIVE_USE, or SELECTIVE_PASS; R02 is blocked unless SELECTIVE_PASS is achieved.

- TBPTT language is clarified so canonical state may retain gradients within the registered short training unroll while all ordinary historical carriers are destroyed at every accepted boundary.

- Naturalistic M6 is explicitly load-bearing for broad claims; conditional M7 second-backbone replication is required before architecture-general language.

- E/S dissociation is reported as causal functional specialization of engineered state classes, not biological homology.

- No further architecture expansion is authorized absent the already registered failure conditions or a new evidence-driven decision record.

If future evidence requires changing any v0.1.2 freeze item, the change must receive a new version and decision record before the affected confirmatory data are inspected.

# Appendix E. v0.1.3 amendment traceability

v0.1.3 is a prospective governance/resource amendment made before R00 implementation outputs, R01.5 candidate-interface results, or any RESA scientific training results are inspected. It does not change the v0.1.2 architecture. It records:

- The Paper 1B “adopt rather than invent” decision is explicitly scoped to causal qualification of an externally validated carrier; RESA is authorized as a separate mechanism-development study after that carrier exposed a measured arbitrary-binding boundary.

- RESA is not a rescue of the released delta-mem checkpoint, and a RESA null is explicitly limited to the tested architecture/training/interface/capacity/resource regime.

- Consolidator’s approximately 30M synthetic PMNet evidence is recorded as a cross-scale/domain precedent; RESA-2 tests whether the access-state phenomenon transfers to a frozen decoder LLM.

- A staged resource ledger is frozen: 8/40/100/180/300 cumulative accelerator-hours and \$20/\$60/\$150/\$250/\$400 cumulative first-backbone rental authorization through R14, with R15/M7 separately authorized up to +150 hours/+ \$200.

- R00 records actual provider pricing and throughput; R01.5 must publish a measured resource forecast before R02 is authorized.

- Unused earlier budget does not auto-authorize later science, and any increase to a hard resource ceiling requires a new written decision before spend.

If future evidence requires changing an architectural freeze, the existing v0.1.2 failure/reopen conditions still govern. If only the resource forecast changes downward, no architecture amendment is required; upward ceiling changes require a new resource decision record.

# Appendix F. v0.1.4 amendment traceability

v0.1.4 is a prospective literature-and-contingency amendment made before RESA implementation outputs or confirmatory scientific results are inspected. It does not replace canonical RESA-0 or enlarge the resource ceilings. It records:

- Raven, MoM, SDM, RAM-Net, GradMem, MARCH, Memory Caching, Prometheus Mind, C-GAR, FocusMem, TokenMem, RaMem, HAM, AURA, MIRAS, consolidation-failure work, Palimpsa/VLA, MemOps, MMLA, PersistBench, FwPKM, and Memoir are added to the formal prior-art/contingency audit.

- Canonical RESA-0 remains unchanged; SparseRoute-v1 is a matched development comparator rather than a replacement writer.

- KeyGeometry-v1 is mandatory after oracle reader qualification and before R02; pattern-separation projection or sparse address coding remains conditional on a preregistered diagnostic failure.

- DirectEOpt-v1 is registered as a development-only state-existence diagnostic after oracle-read success plus forward-writer failure; it is not confirmatory RESA without a new decision.

- ContextValidityRead-v1, Admission-v1, scalable-E branches, and bounded historical-state anchors are separately gated later hypotheses, not silently incorporated into RESA-2.

- The mature-state notation preserves fast latent Z_t versus slow plastic A_t versus explicit archive M_ext; any trajectory-dependent controller/optimizer/replay state affecting future behavior must still be censused in the broader system state.

- Consolidation is subject to a provenance-preservation rule; slower abstraction may not silently erase source evidence during the research program.

- POM Memory Lifecycle Benchmark v0.1.1 becomes the development diagnostic suite for lifecycle operations and failure localization; primary M0-M7 confirmatory endpoints remain frozen unless separately preregistered before output inspection.

- Existing accelerator-hour and dollar ceilings remain unchanged; new diagnostics/comparators consume the active stage budgets.

If later evidence justifies promoting any v0.1.4 contingency into the confirmatory architecture, a new versioned decision must be recorded before the affected confirmatory data are inspected.

# Appendix G. v0.1.5 amendment traceability

v0.1.5 is a prospective recurrent-state-qualification and expectation-calibration amendment made before RESA implementation outputs, S-module development results, or confirmatory scientific results are inspected. It does not modify canonical RESA-0, R01.5, M0-M2, the 256 KiB fast-state target, the resource ceilings, or the existing development/confirmatory firewall.

- Lost in State Space and WriteSAE are added to the formal recurrent-state prior art with complementary interpretations: raw recurrent-state geometry can collapse, yet write-shaped recurrent interventions can still have precise causal effects.

- SQualification-v1 is inserted before M3 and requires geometry reporting, functional discrimination through the actual trained S readout/router, and valid-donor causal state use.

- Raw cosine anisotropy/effective-rank collapse alone is not a POM rejection criterion; failure requires lack of functional readout or lack of causal donor-specific effect under the registered conditions.

- R07 now produces an SQualification report, and M3/RESA-3 cannot advance unless SQUAL_PASS is achieved.

- The final recommendation explicitly treats full M0-M6 success as upside rather than a planning assumption; early gate-localized failure remains a complete scientific outcome.

- No resource ceiling, confirmatory endpoint, or lower-stage architecture is expanded by this amendment.

If future evidence requires changing SQualification-v1 after any S output has been inspected, the affected confirmatory S/M3 evidence must use a newly sealed protocol or independent confirmatory set; post-hoc threshold or diagnostic substitution is prohibited.

# Appendix H. v0.1.6 amendment traceability

Adopted by DR-2026-08-28-RESA-006. This appendix records that the August 18-28 literature update changed prior-art coverage and deferred lifecycle/parallel-carrier contingencies but did not modify canonical RESA-0, R01.5, M0-M2, the compact-state ceiling, the reader/interface freeze, or the existing resource authorization ladder.

- H1 - MoNe is registered as a separate fast-plastic carrier family requiring complete update-state census and separate activation; it is not inserted into RESA E/S.

- H2 - MemoryTrap-v1, FreshnessSupersession-v1, TypedRetention-v1, and optional VerifierMetadata-v1 are added to the development lifecycle program.

- H3 - ContextValidityRead is strengthened to include explicit memory suppression/null use and to distinguish relevance, currentness/provenance, confidence/trust, and injection strength/location.

- H4 - EARM-style retrieval experience is registered only as a future access-policy-state hypothesis; if activated and trajectory-dependent, it becomes part of the POM carrier census.

- H5 - Dual-Layer Agentic Memory, Recuris, DG-Mem, and Compaction Cliff strengthen hybrid/slow-memory and typed-retention prior art but do not authorize mixing slow A_t into fast RESA.

- H6 - Canonical execution remains R00 -\> R01 -\> R01.5; no new literature item is permitted to bypass the existing causal ladder without a new decision record.
