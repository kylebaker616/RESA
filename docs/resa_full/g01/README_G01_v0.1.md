# POM RESA-Full — G01 Governance Repair

Version: 0.1  
Status: prospective exploratory repair  
Parent decision: DR-2026-08-30-RESA-FULL-005  
Position: after F11 / before F12

## Purpose

G01 exists to repair the unresolved capability:

`selective_memory_use_governance`

The current RESA-Full architecture demonstrates useful persistent episodic
memory but does not reliably determine when that memory should influence the
current computation.

Historical failures:

- F06 `stateless_trust_v1`: collapsed to always-NONE.
- F09 `selective_use_v1`: collapsed to always-NONE.
- F10 lifecycle: `always_use_e` preserves ordinary memory but fails
  trap / irrelevant / stale / conflict conditions.

G01 must solve this without lowering the existing release criterion.

## Primary design hypothesis

FEVG-v1:

**Factorized Evidence-Veto Governance**

Instead of learning one generic notion of "memory usefulness" or "trust",
G01 factors evidence into:

1. relevance;
2. contextual validity;
3. currentness / supersession;
4. memory demand / harm risk.

Candidate E retrieval occurs before governance.

Candidate E value injection occurs only after governance.

Default action is `USE_E`.

Strong registered negative evidence may veto memory and select `NONE`.

G01-D01B preserved a negative DEV result for FEVG-v1. G01-D01C freezes
prospective **FEVG-v1.1** from that DEV autopsy without training it and
without opening the promoted `61000` holdout. G01-D01C external review
accepted that package as PASS WITH CORRECTIONS and blocked D01D for
prospective redesign. G01-D01D0 freezes prospective **FEVG-v1.2**
(bounded top-k pre-injection arbitration) without training it and without
opening `61000`. G01-D01E0 audits compact 256 KiB compliance, formation-context
provenance, and MemoryTrap identifiability without training a final candidate
and without opening `61000`.

## Non-goals

G01 does not:

- repair history-conditioned acquisition;
- activate F;
- activate failed F06/F09 controllers;
- activate learned F07 admission/retention;
- enable S->E addressing;
- enable P_sep;
- modify the frozen backbone;
- implement F12.

## Repository isolation

Development branch:

`resa-full/g01-fevg-v1`

Historical integrated branch remains unchanged.

G01-specific documents:

`docs/resa_full/g01/`

G01 configs:

`configs/resa_full/g01/`

G01 design-freeze evidence:

`artifacts/resa_full/G01_D00/`

G01-D01C autopsy / FEVG-v1.1 freeze:

`artifacts/resa_full/G01_D01C/`

G01-D01C external review:

`artifacts/resa_full/G01_D01C_external_review_001/`

G01-D01D0 top-k redesign / FEVG-v1.2 freeze:

`artifacts/resa_full/G01_D01D0/`

G01-D01E0 compact-state / identifiability audit:

`artifacts/resa_full/G01_D01E0/`

G01-D01E0 external-review 001 (crossed MemoryTrap):

`artifacts/resa_full/G01_D01E0_external_review_001/`

G01-D01F0 semantic MemoryTrap-v2 capability audit:

`artifacts/resa_full/G01_D01F0/`

G01-D01F1 MemoryTrap-v3 prior-art / semantic-E qualification:

`artifacts/resa_full/G01_D01F1/`

G01-D01F1 external-review 001 (canonical MemTrapBench reproduction audit):

`artifacts/resa_full/G01_D01F1_external_review_001/`

G01 implementation/qualification evidence:

`artifacts/resa_full/G01/`

Implementation remains in the existing:

`src/pom_resa_full/`

tree so that G01 uses the same state schema, chassis, serializer,
interventions, tests, checkpoints, and resource ledger.

## Work sequence

G01-D00
    design/code inspection
    preregistration
    state-schema decision
    fixture freeze
        |
        v
external review
        |
        v
G01-D01
    development implementation/training
        |
        v
G01-D01C
    DEV feature-sufficiency autopsy
    prospective FEVG-v1.1 design freeze
    (no v1.1 training; 61000 untouched)
        |
        v
G01-D01C external review
    BLOCKED_FOR_PROSPECTIVE_REDESIGN
        |
        v
G01-D01D0
    bounded top-k redesign
    DEV sufficiency for FEVG-v1.2
    (no v1.2 training; 61000 untouched)
        |
        v
G01-D01E0
    compact-state / context / trap identifiability
    (no final training; 61000 untouched; live schema not mutated)
        |
        v
G01-D01E0 external-review 001
    crossed MemoryTrap deconfound
    (no v1.3 training; 61000 untouched; live schema not mutated)
        |
        v
G01-D01F0
    semantic MemoryTrap-v2 capability / fixture audit
    (no v1.3 training; 61000 untouched; live schema not mutated)
        |
        v
G01-D01F1
    MemoryTrap-v3 prior-art fidelity and semantic-E qualification
    (no FEVG training; 61000 untouched; live schema not mutated)
        |
        v
G01-D01F1 external-review 001
    canonical MemTrapBench reproduction audit
    (no FEVG training; 61000 untouched; live schema not mutated)
        |
        v
candidate freeze
        |
        v
G01-Q01
    untouched promoted qualification
        |
        +-- earned
        |      |
        |      v
        |  targeted lifecycle requalification
        |
        +-- not earned
               |
               v
           preserve failure
           new prospective design only

F12 remains blocked while required capabilities remain unresolved.