---
title: Prospective G01 FEVG-v1.2 bounded top-k pre-injection arbitration
id: DR-2026-08-31-RESA-FULL-008
version: 0.1
date: 2026-08-31
project: POM - Persistence of Mind
status: registered by G01-D01D0; not promoted; FEVG-v1.2 not trained
---

# Decision

Register **FEVG-v1.2** as a prospective Factorized Evidence-Veto Governance
candidate after the accepted G01-D01C external-review block
(`BLOCKED_FOR_PROSPECTIVE_REDESIGN`).

This amendment is allocated by G01-D01D0 after inspecting existing RESA-FULL
decision-record identifiers. DR-007 remains the latest prior record. The next
collision-free identifier is DR-008.

The redesign is activated by a measured DEV failure:

- top-1 temporal candidate selection = 0.40

while:

- appropriate candidate in top-k = 1.0

Promoted namespace `61000` remains untouched. Therefore FEVG-v1.2 remains
eligible for prospective qualification after a later candidate freeze.

This decision does **not** train FEVG-v1.2. It does **not** freeze C01. It
does **not** run promoted holdout. It does **not** implement F12.

# Preserved scientific findings

Do not reinterpret any of the following as successful governance:

1. FEVG-v1 remains the D01B negative DEV candidate.
2. FEVG-v1.1 remains prospective only; never trained; never promoted.
3. Template-disjoint S context-feature evidence is strong
   (`S.hidden` AUROC ~= 0.96875) but
   `S_causal_governance_contribution_earned = false`.
4. Template-disjoint DEV: relevance top-1 scalar AUROC ~= 0.7246; ordinary
   preservation = 1.0; irrelevant capture = 0.375; demand/harm q-only
   AUROC = 0.5.
5. Temporal-intent family-marker construction is invalid as inference evidence.
6. Dual-slot temporal selection: top-1 appropriate rate = 0.40; appropriate
   candidate in top-k = 1.0.
7. Promoted namespace 61000 is untouched.

# Amended architecture

Replace top-1 candidate then veto NONE / USE_E with bounded:

key-side top-k candidate retrieval
→ candidate metadata set
→ governance arbitration
→ NONE or selected slot i
→ only then selected `E.value[i]` is used by the main decoder

The action space is `NONE` and `SLOT_0 ... SLOT_(n_slots-1)`, but only
candidates present in the bounded retrieved set are eligible.

This remains E governance. It does not create an external archive or a new
persistent memory class.

Evaluated deployed k candidates: 2, 4, 8. Unbounded all-slot search is not
the deployed candidate. Do not silently use k=32.

# State ontology

Canonical trajectory state remains E (including `slot_status`) and S.

Target total remains 262656 logical bytes. Target `R_state = 0`.

Top-k candidate lists, temporal intent, shadow-read features, and shadow
branch activations are ephemeral. No retrieval history. No persistent gate
confidence. No online optimizer state.

# Qualification gates

Q01 minima are unchanged. Historical-query utility ≥ 0.75 remains. For the
revised slot-selecting action space, correct candidate-slot selection is
preregistered separately from final task utility. A correct NONE rate must
not hide wrong-slot arbitration.

# Non-goals

This decision does not:

- train FEVG-v1.2;
- freeze or run C01;
- inspect or generate promoted 61000 examples;
- implement F12;
- repair history-conditioned acquisition;
- activate F, failed F06/F09 controllers as live policies, learned F07,
  S→E addressing, or P_sep;
- overwrite FEVG-v1, FEVG-v1.1, or historical D00–D01C artifacts;
- modify the frozen F00–F13 roadmap.
