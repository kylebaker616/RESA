# FEVG-v1.1 Architecture (prospective)

Version: 0.1  
Status: design freeze only; not a live C01 candidate  
Decision: DR-2026-08-31-RESA-FULL-007

FEVG-v1 is preserved as the D01B negative DEV candidate.

FEVG-v1.1 is the next repository-consistent identifier.

## Ordering (unchanged)

query
→ candidate retrieval (keys only)
→ EvidencePacket
→ FEVG-v1.1
→ NONE or USE_E
→ only then value injection into the frozen decoder

Optional `v_summary` may be read by governance from a detached projection of
the selected candidate value. That read is not decoder injection and is not
an EvidencePacket field unless a later freeze explicitly adds a non-value
summary field.

## Fusion (unchanged conservative veto)

action = USE_E

if irrelevant_veto: NONE / IRRELEVANT  
elif currentness_veto: NONE / STALE_OR_SUPERSEDED  
elif context_invalid_veto: NONE / CONTEXT_INVALID  
elif demand_or_harm_veto: NONE / DEMAND_OR_HARM

Do not implement a four-way positive AND.  
Do not implement a final monolithic USE/NONE network.

## Model-complexity rule

deterministic rule  
before calibrated linear/logistic  
before small relation MLP

Do not increase hidden dimensions merely because v1 failed.

## Complexity targets

| Factor | v1.1 shape |
|---|---|
| relevance | top1 + margin rule or logistic |
| currentness | slot_status × query temporal intent |
| context | smallest q/k/(S)/(v_summary) relation earned on DEV |
| demand/harm | smallest q/k/retrieval/(v_summary) model earned on DEV |

Exact earned feature sets after the DEV audit:

| Factor | Earned v1.1 shape |
|---|---|
| relevance | deterministic top-1 cosine threshold |
| currentness | `slot_status` × ephemeral query temporal intent (markers; unmarked → UNSPECIFIED) |
| context | frozen `S.hidden` logistic (S earned; q/k relation not sufficient; `v_summary` not earned) |
| demand/harm | memory-free q + entropy/margin logistic (candidate key / `v_summary` not earned) |

See `artifacts/resa_full/G01_D01C/fevg_v1_1_architecture.json`.
