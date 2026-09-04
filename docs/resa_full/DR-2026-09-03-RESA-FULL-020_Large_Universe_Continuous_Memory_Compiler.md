---
title: Large-Universe Continuous Memory Compiler — Token-ID Payload Scaling and Causal Generalization
id: DR-2026-09-03-RESA-FULL-020
version: 0.1
date: 2026-09-04
project: POM - Persistence of Mind
status: registered by G01-D01F4-RI04-D03; does not rewrite sealed RI04-D02, RI04-D01, RI04, RI03, RI03-D01, RI03-D02, RI03-D02-R01, RI03-D02-R02, or DR-012 through DR-019; no semantic writer, governance, MemoryTrap, 61000, F12
---

# Decision

Allocate G01-D01F4-RI04-D03 as the next reader-architecture package after inspecting
existing RESA-FULL decision-record identifiers through DR-019:

- DR-014 — RI03 ephemeral memory-derived K/V
- DR-015 — RI03-D01 direct native K/V state-existence autopsy
- DR-016 — RI03-D02 real-prefill K/V transplant
- DR-017 — RI04 early continuous memory tokens V1
- DR-018 — RI04-D01 continuous memory token compiler autopsy
- DR-019 — RI04-D02 compact-E value decodability and shared compiler scaling

Identifier **020** is the next collision-free RESA-FULL ID. DR-019 was **not**
free. This package does **not** reuse or rewrite DR-014 through DR-019.

This decision does **not** amend the frozen RESA v0.1.6 document. It does
**not** edit DR-012 through DR-019. It does **not** rewrite sealed RI04-D02
evidence `211cc10aa7125fcc2dc2c681c683811e14aadf87` or classification
`E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE`.

RI04-D02's historical class
`E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE` is preserved, not reopened.

This decision does **not** train a semantic history→E writer. It does **not**
train FEVG. It does **not** train governance. It does **not** score MemoryTrap.
It does **not** open 61000. It does **not** implement F12. It does **not**
redesign the reader. It does **not** increase M beyond 1.

No confirmatory data have been inspected.

# Prospective interpretation corrections recorded here

These corrections are recorded **before** package outputs:

1. Compact `E.value` answer information is **HELD_OUT_DECODABLE** (RI04-D02 TASK 2).
2. RI04-D02 did **not** successfully test the registered 512/2048/8192 compiler scales,
   because the printable-context-stable answer surface firewall yielded only 510
   eligible answers.
3. RI04-D02 V accuracy 47/64 is descriptive only because the complete causal
   qualification battery failed.

Therefore RI04-D02 does **not** establish that shared compiler scaling fails.

# Architectural response recorded here

Authorize a **large-universe token-ID compiler-scaling** package, not a new
canonical state field and not a new reader.

Answers are arbitrary valid frozen-tokenizer TOKEN IDS. Candidate-set scoring
uses `logP(token_id_j | exact same query prefix)`. No decode→re-encode round
trip defines correctness.

Canonical trajectory state remains schema 0.3 `{E, S}`:

- Expected E = 131456 bytes
- Expected S = 128 bytes
- Total = 131584 bytes
- Hard ceiling = 262144 bytes

Compiler weights are shared static parameters.
Generated 4096-d tokens and Qwen K/V remain ephemeral.
Using `E.key` as compiler **input** adds **zero** inherited bytes.

## Exclusion rule (frozen before scientific outputs)

Exclude mechanically:

- tokenizer special tokens
- control tokens
- tokens invalid for ordinary model output
- model-specific reserved tokens (`<|...|>`)
- unembedding rows with non-finite or non-positive L2

Do **not** require printable single-token surfaces.
Do **not** require decode/re-encode round-trip.

If the sealed ALT-B reconstruction + frozen `lm_head` diagnostic fails
top-1 ≥ 0.95 on held-out token identities, apply exclusion rule V2
(unembed L2 ≥ 10th percentile of the V1 pool) and rerun the diagnostic.
Do **not** select tokens from compiler outcomes.

## Compiler (frozen)

Exact RI04-D01/D02 family, not enlarged:

```
Linear(1024 -> 4096) -> SiLU -> Linear(4096 -> 4096) -> RMSNorm -> bound_row_l2
```

No bias. M = 1. Qwen fully frozen. Primary arm = V only.
KV may be opened only under the registered fallback.

## Causal objective (frozen)

Every training unit is a paired counterfactual A/B that shares cue, query
wording, candidate set, selected slot, and the other seven distractor
bindings. The only trajectory-state difference is the selected `E.value`.

Auxiliary causal losses, registered before outputs:

- correct-vs-wrong candidate margin (τ = 1.0 nats, weight 0.5)
- donor/value swap (weight 0.5)
- null/random preservation (weight 0.5)

No direct-oracle-vector regression.
No final-qualification identities in training.

## Scale ladder (frozen)

Exactly 128 / 512 / 2048 / 8192 distinct training answer identities.
Optional 16384 is registered **before its outcomes** only if V candidate
accuracy at 8192 exceeds 2048 and wall time so far is under 10800 seconds.

Optimizer steps scale as `n_answers * 4` (minimum four selected-A exposures
per identity). Steps are not held fixed while dataset size increases.

Development-scale freeze: smallest scale meeting candidate accuracy,
held-out paraphrase, donor/swap ≥ 0.875 and clean erase / force_no_memory /
random controls; else the largest registered scale.

KV fallback: one matched arm at the frozen scale, only if V shows a clear
positive scale trend and then fails FINAL qualification.

## Qualification (frozen)

Open FINAL identities exactly once. At least 128 target-cue evaluations.
Complete causal battery is mandatory. Raw candidate accuracy alone is not
a pass.

Semantic DirectEOpt, multi-slot, and hard `{E,S}` restore are reached only
after a compiler passes complete fresh-nonce qualification.
