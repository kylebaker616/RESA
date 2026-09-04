---
title: Compact-E Value Decodability and Shared Compiler Scaling — Canonical Payload Targets
id: DR-2026-09-03-RESA-FULL-019
version: 0.1
date: 2026-09-03
project: POM - Persistence of Mind
status: registered by G01-D01F4-RI04-D02; does not rewrite sealed RI04-D01, RI04, RI03, RI03-D01, RI03-D02, RI03-D02-R01, RI03-D02-R02, or DR-012 through DR-018; no semantic writer, governance, MemoryTrap, 61000, F12
---

# Decision

Allocate G01-D01F4-RI04-D02 as the next reader-architecture package after inspecting
existing RESA-FULL decision-record identifiers through DR-018:

- DR-014 — RI03 ephemeral memory-derived K/V
- DR-015 — RI03-D01 direct native K/V state-existence autopsy
- DR-016 — RI03-D02 real-prefill K/V transplant
- DR-017 — RI04 early continuous memory tokens V1
- DR-018 — RI04-D01 continuous memory token compiler autopsy

Identifier **019** is the next collision-free RESA-FULL ID. DR-018 was **not**
free. This package does **not** reuse or rewrite DR-014 through DR-018.

This decision does **not** amend the frozen RESA v0.1.6 document. It does
**not** edit DR-012 through DR-018. It does **not** rewrite sealed RI04-D01
evidence `2ca1532635dbdf6ec2cc688b808e3b0802817561` or classification
`ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE`.

RI04-D01's historical class
`ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE` is preserved, not reopened.

This decision does **not** train a semantic history→E writer. It does **not**
train FEVG. It does **not** train governance. It does **not** score MemoryTrap.
It does **not** open 61000. It does **not** implement F12. It does **not**
redesign the reader. It does **not** increase M beyond 1.

No confirmatory data have been inspected.

# Prospective interpretation corrections recorded here

These corrections are recorded **before** package outputs:

1. Oracle non-identifiability is demonstrated (RI04-D01 TASK 6).
2. It does **not** by itself explain shared-compiler failure, because D01's
   compiler objective was already behavioral NLL rather than direct
   oracle-vector regression.
3. The per-binding nonlinear upper bound does **not** establish compact-E
   information sufficiency, because per-binding parameters can memorize the
   target independently of their input.

Therefore at package entry:

    COMPACT_E_INFORMATION_SUFFICIENCY = UNRESOLVED

# Architectural response recorded here

Authorize a **compact-E information-sufficiency and compiler-scaling** package,
not a new canonical state field and not a new reader.

Canonical trajectory state remains schema 0.3 `{E, S}`:

- Expected E = 131456 bytes
- Expected S = 128 bytes
- Total = 131584 bytes
- Hard ceiling = 262144 bytes

Compiler and diagnostic-probe weights are static shared parameters.
Diagnostic E-value decoders are **not** part of RESA.
Generated 4096-d tokens and Qwen K/V remain ephemeral.
Using `E.key` as compiler **input** adds **zero** inherited bytes.

## TASK 1 — answer-embedding positive control (frozen before outputs)

Insert exactly `frozen_qwen_embedding(answer_token)` as the M=1 continuous
memory payload on the qualified RI04 one-token scaffold. Apply the registered
RI04 `bound_row_l2` effective-input-row norm handling. No optimization.
The slot is selected experimenter-side; E is not under test.

Complete RI04 nonce gate plus the listed interventions. If it passes, record
`CANONICAL_ANSWER_EMBEDDING_PAYLOAD_PASS`. This does **not** claim semantic
memory sufficiency.

## TASK 2 — direct E.value decodability (frozen before outputs)

Test whether canonical compact `E.value` contains recoverable ANSWER IDENTITY
independently of the Qwen reader.

Three frozen probes, train/eval on disjoint answer-token identities:

- A. mechanically defined ALT-B reconstruction + frozen Qwen lm_head scoring
- B. linear/ridge map `E.value[1024] -> frozen input embedding[4096]`
- C. small nonlinear diagnostic map `E.value[1024] -> frozen input embedding[4096]`

Minimum universe if the tokenizer firewall permits:

- 4096 distinct training answers
- >=512 completely disjoint evaluation answers

Substantial held-out decodability (any probe) is registered as:

- top-1 identity accuracy >= 0.25, or
- top-8 identity accuracy >= 0.50, or
- nearest-neighbor identity accuracy >= 0.50, or
- mean cosine to the true frozen answer embedding >= 0.50

Compiler training continues only if TASK 1 passes **or** TASK 2 is substantial.

## TASK 3 / 4 / 5 — compiler scaling (frozen before outputs)

Do **not** enlarge the compiler. Use the exact D01 nonlinear family:

```
Linear(input_dim -> 4096)
SiLU
Linear(4096 -> 4096)
RMSNorm
bound_row_l2
```

Primary arm: V = `E.value` only.
Secondary diagnostic arm: KV = `concat(E.key, E.value)`.
K-only is not repeated.

Development training scales, registered before qualification outcomes:

- 128 / 512 / 2048 / 8192 distinct answers

where tokenizer eligibility permits. Nested prefixes of one 8192-answer
universe. At least 4 distinct cues per answer, multiple query paraphrases,
same-cue/different-answer and same-answer/different-cue counterfactuals,
randomized physical slots, occupancy `{1,2,4,8}`, randomized distractors.
The selected E slot remains deterministic.

Primary loss: candidate answer NLL through frozen Qwen.

If TASK 1 passes, an optional auxiliary cosine loss toward the frozen
answer-token embedding is registered at weight **0.05**. Behavioral NLL
remains primary. With-aux is trained at the selected scale on DEVELOPMENT
only; the frozen objective is whichever has higher development candidate
accuracy, ties to no-aux.

Scale-selection rule, frozen before FINAL qualification is opened:

- Prefer the smallest V development scale that meets the compact nonce gate.
- Else freeze the V scale with highest development candidate accuracy
  (ties: larger scale).
- Train KV at the frozen scale only if V did not meet the development gate.
- Open the FINAL qualification bank exactly once. No reuse across scales.

## Winner rule (frozen before qualification outputs)

- V preferred if it passes.
- KV may be adopted only if V fails and KV passes.
- Do not select from later semantic results.
- No checkpoint selection after qualification.

## TASK 6 / 8 / 9 gating (frozen before outputs)

- Fresh final nonce qualification uses completely disjoint cue identities,
  answer identities, pairings, banks, and physical slots. At least 64
  evaluations if resources permit. Eight simultaneous E bindings.
- Compact semantic DirectEOpt runs only if V or KV passes fresh nonce
  qualification.
- Multi-slot + hard `{E,S}` restore runs only after semantic single-slot PASS.

# Seed range

Preferred D02 seed range: 79000-79999. Does not reuse D01 78000-78999 or
RI04 77000-77999. Does not open 61000.

# Classification set (exactly one)

- A. `VALUE_ONLY_CONTINUOUS_COMPILER_PASS`
- B. `KEY_VALUE_CONTINUOUS_COMPILER_PASS`
- C. `E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE`
- D. `COMPACT_E_VALUE_INFORMATION_NOT_QUALIFIED`
- E. `COMPACT_E_CONTINUOUS_SEMANTIC_STATE_FAILURE`
- F. `CONTINUOUS_READER_MULTI_SLOT_FAILURE`
- G. `CONTINUOUS_READER_POM_BOUNDARY_FAILURE`
- H. `INVALID_LEAKAGE_OR_DATA_CONTAMINATION`
