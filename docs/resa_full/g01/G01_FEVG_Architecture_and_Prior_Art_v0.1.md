# G01 FEVG-v1 Architecture and Prior-Art Rationale

Version: 0.1  
Literature cutoff: 2026-08-30  
Status: design hypothesis; not a novelty or qualification claim

# 1. Observed RESA failure

The current earned/stable architecture contains:

- E episodic K/V memory;
- Cpsi revision;
- S context/access state;
- frozen memory reader.

The deployed fallback policy is:

`always_use_e`

Two learned governance attempts failed.

F06:

`stateless_trust_v1`

collapsed to:

`always NONE`

F09:

`selective_use_v1`

also collapsed to:

`always NONE`

The F09 `force_content_ok` intervention was more diagnostic.

With content-use permission forced ON:

- ordinary memory succeeded;
- MemoryTrap succeeded;
- conflict succeeded;
- mixed NONE/E behavior appeared;
- irrelevant failed;
- stale failed.

This suggests that the old governance formulation combined distinct
problems into one generic "trust/usefulness" decision.

# 2. Prior-art findings

## MemArbiter

MemArbiter: Decision-Time Memory Arbitration for Long-Horizon LLM Agents  
arXiv:2608.02113

Key result:

memory accessibility does not imply that the memory should guide the
current action.

The paper describes this as a Memory-Action Gap and separates memory demand,
item relevance, and presentation.

G01 lesson:

retrieval and use must be distinct operations.

## Memory Is Not Always Needed

Memory Is Not Always Needed: Characterizing Conditional Memory in
Scientific Reasoning  
arXiv:2608.23982

Key result:

memory may repair missing knowledge but may also introduce distracting
shortcuts or regress reasoning.

G01 lesson:

whether memory is needed should be evaluated before memory influences
generation.

## MemTrapBench

MemTrapBench: Benchmarking Cognitive Traps in LLM Memory Use  
arXiv:2608.20202

Key result:

even faithful, semantically relevant memories can reduce performance.

G01 lesson:

relevance alone cannot determine memory use.

A separate memory-demand / harm-risk factor is necessary.

## RaMem

RaMem: Contextual Reinstatement for Long-term Agentic Memory  
arXiv:2606.22844

Key concept:

context collapse.

A memory can be content-relevant while being invalid evidence for the
current context.

G01 lesson:

relevance and contextual validity must be separate.

## MemConflict

MemConflict: Evaluating Long-Term Memory Systems Under Memory Conflicts  
arXiv:2605.20926

Memory fitness-for-use is analyzed across:

- temporal validity;
- factual correctness;
- contextual applicability.

G01 lesson:

governance evaluation should use separately controlled failure dimensions,
not one generic negative class.

## STALE / CUPMem

STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?  
arXiv:2605.06527

Key result:

retrieving an updated memory does not guarantee that a system resolves the
old state correctly or adapts behavior.

G01 lesson:

currentness/state validity should be an explicit adjudication problem.

## StateMem

Can Agent Memory Systems Track Evolving State?  
arXiv:2608.19652

Key result:

explicit supersession/state structure substantially improves current-state
tracking.

G01 lesson:

if the system observed that one memory supersedes another, this relation
should be represented structurally rather than rediscovered from embedding
similarity.

## Deterministic freshness resolution

Don't Ask the LLM to Track Freshness:
A Deterministic Recipe for Memory Conflict Resolution  
arXiv:2606.01435

Key result:

explicit version-aware resolution can outperform asking an LLM to infer
currentness.

G01 lesson:

where currentness is mechanically known, deterministic state logic is
preferable to another opaque classifier.

## Supersede

Supersede: Diagnosing and Training the Memory-Update Gap in LLM Agents  
arXiv:2606.27472

Key result:

supersession failure persists even as model and memory capacity increase.

G01 lesson:

stale-memory failure should not be treated primarily as a memory-capacity
problem.

## MemGate

Beyond Similarity: Trustworthy Memory Search for Personal AI Agents  
arXiv:2606.06054

Key architectural idea:

candidate memory is gated between retrieval and backbone use.

G01 lesson:

retrieve candidate first;
inject its value only after governance.

## Adaptive-RAG / Self-RAG

Adaptive-RAG: arXiv:2403.14403  
Self-RAG: arXiv:2310.11511

General lesson:

retrieval/no-retrieval is itself a legitimate inference action.

Explicit NONE is not an error state.

# 3. Architectural synthesis

The word "trust" currently hides at least four questions.

## Factor R — relevance

Does candidate E concern the current query?

Possible evidence:

- top-1 cosine;
- top-1 / top-2 margin;
- query-key relation;
- retrieval confidence.

## Factor C — contextual validity

Even if relevant, is candidate E applicable under the current context?

Possible evidence:

- candidate-conditioned query relation;
- qualified S context state;
- explicitly registered context metadata.

## Factor T — currentness

Even if relevant and context-valid, is the memory still operative?

Possible evidence:

- observed update relation;
- supersession;
- revision/version metadata;
- provenance/state status.

Currentness must not reduce to:

`low strength == stale`

## Factor D — memory demand / harm risk

Even if relevant, current, and valid, should memory influence this
computation?

Possible evidence must be available before memory injection:

- memory-free hidden state;
- memory-free confidence;
- entropy;
- output margin;
- current task/query representation.

# 4. FEVG-v1

FEVG means:

**Factorized Evidence-Veto Governance**

Pipeline:

current query
     |
     +----------------------+
     |                      |
memory-free path      E candidate retrieval
     |                      |
     |                 candidate metadata
     |                      |
     +----------+-----------+
                |
          EvidencePacket
                |
     +----------+-----------+-----------+-----------+
     |                      |           |           |
 relevance             context      currentness   demand/harm
 evidence               evidence      evidence      evidence
     |                      |           |           |
     +----------+-----------+-----------+-----------+
                |
          conservative veto
                |
           +----+----+
           |         |
         NONE      USE_E
                     |
                     v
               memory value
                 injection
                     |
                     v
                 decoder

# 5. Why conservative veto instead of positive AND

Do NOT use:

USE_E =
    relevance_ok
    AND context_ok
    AND current_ok
    AND demand_ok

with four independent positive thresholds.

That architecture multiplies false negatives and makes all-NONE an
attractive solution.

Instead:

action = USE_E

if strong_irrelevance_evidence:
    action = NONE

elif explicit_stale_or_superseded_evidence:
    action = NONE

elif strong_context_invalidity_evidence:
    action = NONE

elif strong_memory_harm_or_not_needed_evidence:
    action = NONE

Useful memory is therefore preserved unless a specialized failure detector
provides sufficient negative evidence.

# 6. Training strategy

Train/calibrate factors separately on G01 development data.

Suggested order:

1. relevance;
2. contextual validity;
3. structural currentness;
4. demand/harm.

Freeze each factor before final composition.

Do not train the entire architecture end-to-end on one generic USE/NONE
label in FEVG-v1.

# 7. State target

Target:

R_state = 0

FEVG learned parameters are static.

No persistent:

- retrieval history;
- adaptive gate history;
- online optimizer;
- learned threshold history;
- controller momentum.

If any such quantity is introduced, qualification must stop until it is
added to the canonical state census.

# 8. Currentness caveat

The current E state may not contain adequate structural currentness
information.

G01-D00 must inspect the actual serializer and Cpsi semantics.

If explicit supersession/currentness is absent, the smallest justified
canonical metadata extension must be prospectively registered.

This is a state-schema change and therefore requires full POM carrier
accounting.

# 9. Claim boundary

This document does not establish:

- G01 success;
- FEVG novelty;
- S causal contribution;
- currentness metadata validity;
- history-conditioned acquisition;
- complete functional memory.

Those remain experimental questions.