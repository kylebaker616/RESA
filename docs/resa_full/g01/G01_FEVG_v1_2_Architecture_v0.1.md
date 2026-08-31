# FEVG-v1.2 Architecture (prospective)

Version: 0.1  
Status: design freeze only; not a live C01 candidate  
Decision: DR-2026-08-31-RESA-FULL-008

FEVG-v1 is preserved as the D01B negative DEV candidate.  
FEVG-v1.1 remains prospective only; never trained; never promoted.

FEVG-v1.2 is the next repository-consistent identifier.

## Ordering

query
→ legitimate temporal-intent evidence (current query tokens only)
→ key-side bounded top-k candidate set
→ per-candidate evidence (relevance, temporal applicability, contextual validity)
→ candidate arbitration (NONE or SLOT_i)
→ optional registered shadow utility check
→ NONE or SLOT_i
→ only then selected value injection into the frozen decoder

Do not implement a generic monolithic trust network.

## Action space

`NONE`  
`SLOT_0` … `SLOT_(n_slots-1)`

Only candidates present in the bounded retrieved set are eligible.

## Bounded top-k

Evaluated: k = 2, 4, 8.  
Unbounded all-slot search is not the deployed candidate.  
Do not silently use k=32.

If no k ≤ 8 satisfies appropriate-candidate recall ≥ 0.99 on DEV without
systematic loss for current / historical / paraphrased current / paraphrased
historical queries, the architecture is blocked for further redesign.

## Temporal intent

Remove fixture-family-selected intent markers.

The generator constructs the query first. The extractor receives only current
query tokens (and may be compared against a frozen current-query hidden
representation). It may not receive fixture family, fixture ID, target action,
expected answer, candidate status target, evaluator condition, or gold
temporal label at inference.

Default / collision: `UNSPECIFIED`.

## Temporal applicability

Per candidate: `slot_status` × legitimate query temporal intent.

UNSPECIFIED queries with multiple incompatible temporal versions remaining
in the retrieved set use conservative `NONE / TEMPORAL_AMBIGUITY` rather
than silently guessing.

## Context

S remains feature-supported and **not** causally earned for governance.

Context applicability is computed per candidate, not merely as a global
context label.

## Relevance

The previous scalar top-1 threshold is not the frozen relevance mechanism.
Do not restore the failed large relevance MLP.

## Demand / harm

Memory-free demand/harm q-only AUROC = 0.5 under template-disjoint
validation is preserved. Shadow-read utility features may be registered
only if they provide template-disjoint DEV AUROC ≥ 0.75. The shadow branch
is transient computation, not trajectory state, and adds 0 persistent bytes.

## Conservative defaults

Default action remains conservative. Mixed memory / NONE use is required.
No always-memory collapse. No always-NONE collapse.

Correct candidate-slot selection is scored separately from final task
utility.
