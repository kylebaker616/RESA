# G01-D01C Design Freeze — FEVG-v1.1

Version: 0.1  
Status: prospective freeze by G01-D01C; not trained; not C01  
Architecture: FEVG-v1.1  
Parent decision: DR-2026-08-31-RESA-FULL-007  
Negative predecessor: FEVG-v1 (G01-D01B, NOT READY FOR C01)

This document freezes the G01 redesign **before** any FEVG-v1.1 training and
**before** any promoted `61000` inspection. D01B DEV evidence informed the
redesign. The promoted holdout remains untouched.

## Preserved D01B result

Do not reinterpret D01B as a successful governance candidate.

| Stratum | D01B DEV |
|---|---:|
| ordinary utility | 1.0 |
| trap suppression | 0.0 |
| irrelevant suppression | 0.0 |
| context-invalid suppression | 0.0 |
| stale/superseded suppression | 1.0 |
| historical-query utility | 0.0 |
| use / none | 48 / 16 |
| selected | false |
| C01 ready | false |

## Failure classes (DEV autopsy)

| Factor | Class | Evidence |
|---|---|---|
| irrelevance | D + E (neural head) | top-1 cosine separates ordinary vs irrelevant on grouped val (AUROC 1.0; ordinary preserved 1.0; capture 1.0). The D01B MLP did not. Prefer `top1_threshold`. |
| currentness | E | Unconditional HISTORICAL/SUPERSEDED veto is the wrong formulation. Query-conditioned relation frozen. Unmarked query hidden does not encode intent (AUROC ~0.47); intent must come from current-query markers, defaulting to UNSPECIFIED. |
| context invalidity | C or D | Frozen `S.hidden` separates context-invalid vs ordinary (val AUROC 0.994). Query+key do not (~0.51). S is earned for the v1.1 context claim. The D01B context MLP failed despite informative S. |
| demand/harm | C or D | Memory-free `q`+entropy/margin separates traps on expanded DEV (val AUROC 0.81). Candidate key / `v_summary` did not add a material grouped-val gain. D01B n=8/family was not proof of impossibility. |

`v_summary` is **not** registered for FEVG-v1.1.

## FEVG-v1.1 factors

Default action: `USE_E`. Conservative explicit veto. `R_state = 0`.

### Relevance

Prefer the simplest rule that preserves ordinary utility while separating
irrelevant cases: top-1 threshold, then margin, then a monotone combination,
then a small logistic probe. Do not retain the failed neural head for
symmetry. Static similarity already suppressed 0.875 of D01B irrelevant
DEV items.

### Currentness

`relation(slot_status, query_temporal_intent)`.

Query temporal intent is ephemeral, computed from current-query information,
not trajectory state, and not gold labels.

See `artifacts/resa_full/G01_D01C/temporal_intent_design.json`.

### Context validity

Smallest candidate-conditioned relation on `q` / `k` / optional `S` /
optional detached `v_summary` as earned by the DEV audit. If `S` is not
informative, it may remain active for its previously qualified narrow role
while being excluded from the G01 governance claim. If later claimed, retain
zero-S / valid donor / matched sham controls.

### Demand / harm

Smallest candidate-conditioned pre-injection model. Trap examples remain
relevant, current, and context-valid.

### Value summary

Governance may inspect `v_summary = W_v * stop_gradient(E.value[i])` only if
DEV probes earn it. The frozen decoder still must not see `E.value` until
after the FEVG action.

## Expanded DEV split

Inside `60000-60999` only:

- train: 64 examples / family (indices 0–63)
- val: 32 examples / family (indices 64–95)
- formula: `60000 + family_index * 100 + index`
- max offset: 60795
- unused buffer: 60800–60999
- no promoted examples

Template/index-band disjoint validation. Not random row splitting.

## Qualification gates

Q01 minima unchanged. Historical-query utility minimum frozen at 0.75
before any `61000` look.

## Explicitly not done in D01C

- FEVG-v1.1 training
- C01 freeze
- 61000 promoted holdout
- F12
- F / failed F06/F09 live policy / learned F07 / S→E / P_sep
