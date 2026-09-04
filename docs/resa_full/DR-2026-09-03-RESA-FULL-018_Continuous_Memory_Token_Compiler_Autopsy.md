---
title: Continuous Memory Token Compiler Autopsy — Binding Content, Conditioning, and Nonlinear Distillation
id: DR-2026-09-03-RESA-FULL-018
version: 0.1
date: 2026-09-03
project: POM - Persistence of Mind
status: registered by G01-D01F4-RI04-D01; does not rewrite sealed RI04, RI03, RI03-D01, RI03-D02, RI03-D02-R01, RI03-D02-R02, or DR-012 through DR-017; no semantic writer, governance, MemoryTrap, 61000, F12
---

# Decision

Allocate G01-D01F4-RI04-D01 as the next reader-architecture package after inspecting
existing RESA-FULL decision-record identifiers through DR-017:

- DR-014 — RI03 ephemeral memory-derived K/V
- DR-015 — RI03-D01 direct native K/V state-existence autopsy
- DR-016 — RI03-D02 real-prefill K/V transplant
- DR-017 — RI04 early continuous memory tokens V1

Identifier **018** is the next collision-free RESA-FULL ID. DR-017 was **not**
free. This package does **not** reuse or rewrite DR-014 through DR-017.

This decision does **not** amend the frozen RESA v0.1.6 document. It does
**not** edit DR-012 through DR-017. It does **not** rewrite sealed RI04
evidence `fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c` or classification
`E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE`.

Direct M=1 continuous-token state existence (RI04 TASK 3/4) is preserved
separately from the failed linear compiler.

This decision does **not** train a semantic history→E writer. It does **not**
train FEVG. It does **not** train governance. It does **not** score MemoryTrap.
It does **not** open 61000. It does **not** implement F12. It does **not**
merge branches.

No confirmatory data have been inspected.

# Prospective findings recorded here

1. RI04 demonstrated a direct M=1 continuous memory token (32/32 nonce;
   semantic mean ΔTF +2.816, 16/16 positive, free-generation lift positive)
   and deterministic E addressing (32/32).
2. The V1 compiler `E.value[1024] -> Linear -> token[4096]` generalized only
   17/32. The frozen Qwen consumer interface is therefore **not** the blocker.
3. Failure of `E.value -> Linear -> continuous token` is **not** assumed to be
   linear capacity (hypothesis A). This package distinguishes A/B/C/D
   prospectively.

# Architectural response recorded here

Authorize a **controlled compiler autopsy**, not a new canonical state field.

Canonical trajectory state remains schema 0.3 `{E, S}`:

- Expected E = 131456 bytes
- Expected S = 128 bytes
- Total = 131584 bytes
- Hard ceiling = 262144 bytes

`E.key` is already canonical. Using `concat(E.key, E.value)` as compiler
**input** adds **zero** inherited bytes. Compiler weights are shared static
parameters. The generated 4096-d token is ephemeral and must not cross the
POM boundary.

## Compiler family (frozen before outputs)

Three input arms, same architecture, matched training budget, output exactly
one 4096-d token:

- V: `E.value` [1024]
- K: `E.key` [1024]
- KV: `concat(E.key, E.value)` [2048]

```
Linear(input_dim -> 4096)
SiLU
Linear(4096 -> 4096)
RMSNorm
bound_row_l2
```

No bias (not mechanically required). Activation is SiLU (first listed option).
Qwen remains frozen. No query-conditioned compiler in this package.

## Behavioral distillation (frozen before outputs)

Do **not** primarily regress compiler outputs to a single oracle-token vector.
Oracle M=1 solutions may be non-unique.

Primary loss: answer-token NLL / cross-entropy through frozen Qwen.

Registered optional oracle-token representation loss weight = **0.0**
(registered unused). Reason: direct vector regression is the ill-conditioned
hypothesis under test and must not dominate behavioral learning.

Training includes: multiple query paraphrases, counterbalanced answers,
randomized physical slots, randomized occupancy, same-cue/different-value and
same-value/different-cue counterfactuals.

## Winner rule (frozen before qualification outputs)

- V preferred over KV if both pass (simpler).
- KV allowed if V fails and KV passes.
- Do not choose based on later semantic results.
- If K passes unexpectedly, audit for answer leakage or cue-answer
  memorization before accepting. A K-only pass is not adopted as A or B.

No choosing the best checkpoint after qualification. Compilers are frozen
before qualification.

## TASK 6 / 7 / 8 gating (frozen before outputs)

- TASK 6 (oracle learnability + per-binding E-function upper bound) runs only
  if V, K, and KV all fail fresh-nonce qualification.
- TASK 7 (compact semantic DirectEOpt through the frozen winning compiler)
  runs only if at least one compiler arm passes.
- TASK 8 (multi-slot + hard POM restore of `{E,S}` only) runs only after
  compact semantic single-slot PASS.

# Seed range

Preferred D01 seed range: 78000-78999. Does not reuse RI04 77000-77999.
Does not open 61000.

# Classification set (exactly one)

- A. `VALUE_ONLY_CONTINUOUS_COMPILER_PASS`
- B. `KEY_VALUE_CONTINUOUS_COMPILER_PASS`
- C. `CONTINUOUS_COMPILER_NONLINEAR_GENERALIZATION_FAILURE`
- D. `ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE`
- E. `COMPACT_E_INFORMATION_INSUFFICIENT_FOR_CONTINUOUS_STATE`
- F. `COMPACT_E_CONTINUOUS_SEMANTIC_STATE_FAILURE`
- G. `CONTINUOUS_READER_MULTI_SLOT_FAILURE`
- H. `CONTINUOUS_READER_POM_BOUNDARY_FAILURE`
- I. `INVALID_LEAKAGE_OR_TRAIN_TEST_CONTAMINATION`
