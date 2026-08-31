# FEVG-v1.3 Architecture (prospective)

Version: 0.1  
Status: prospective only if D01E0 earns both context provenance and trap
identifiability; not a live C01 candidate  
Decision: DR-2026-08-31-RESA-FULL-009

FEVG-v1 is preserved as the D01B negative DEV candidate.  
FEVG-v1.1 remains prospective only; never trained; never promoted.  
FEVG-v1.2 remains prospective only; never trained; never promoted.

FEVG-v1.3 is the next repository-consistent identifier. It is frozen only if
D01E0 reports:

- a ≤256 KiB prospective canonical representation is supported;
- inherited E behavior is preserved under that representation;
- candidate-level context provenance surface ≥ 0.75;
- trap/harm legitimate surface ≥ 0.75.

Otherwise this document records the intended shape and D01E0 leaves the
architecture **not frozen**.

## Ordering

query
→ legitimate temporal-intent evidence
→ bounded top-k key retrieval (k=8)
→ candidate relevance
→ temporal applicability
→ context compatibility: current S vs per-slot formation context
→ select NONE or SLOT_i
→ optional narrow utility critic ONLY if earned
→ NONE or SLOT_i
→ final E.value injection

No monolithic trust network. `R_state` remains 0.

## Compact state

Canonical trajectory K/V may be stored in a qualified 2-byte dtype and cast
during computation. Occupancy, strength, `slot_status`, and `S.hidden` remain
on their current dtypes unless a later schema decision says otherwise.

The prospective full active trajectory state MUST be ≤ 262144 logical bytes.

## Formation-context signature (if supported)

Prospective field:

`E.context_signature[n_slots, context_dim]`

Not installed live in D01E0.

- new memory captures legitimate formation context
- superseded historical memory retains its original context signature
- new current successor receives its own new formation context
- unrelated write does not mutate other signatures
- eviction/replacement clears signature

## Utility critic (if earned)

If only the paired shadow representation identifies trap/harm, register a
narrow `counterfactual_memory_utility_critic` whose job is only:

choose USE candidate vs NONE

AFTER relevance / currentness / context candidate selection.

Do not call it generic trust.
