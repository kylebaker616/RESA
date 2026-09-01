# G01-D01F0 MemoryTrap-v2 capability audit

Version: 0.1  
Status: DEVELOPMENT-ONLY diagnostic; live schema not mutated; FEVG-v1.3 not trained;
C01 not frozen; promoted 61000 not opened  
Parent: G01-D01E0 external-review 001 `BLOCKED_FOR_TRAP_REDESIGN`

## Purpose

Determine whether frozen Qwen3-0.6B exhibits a genuine, semantically meaningful,
behavior-grounded MemoryTrap effect that could in principle support selective-memory
governance.

This package does not train a suppression controller.

## Preserved D01E0-review interpretation

- candidate-only crossed trap AUROC = 0.5
- `C_hidden_pair` crossed/template-disjoint AUROC = 0.494140625
- D01E0 historical 0.96875 is artifact-confounded
- `trap_harm_identifiability = NOT_SUPPORTED` under the previously tested synthetic surface

Do not rescue that result with a larger classifier.

## MemoryTrap-v2 construction

Two families, matching the governing L7a motivation:

1. **reasoning fixation** — a true solved prior addition example evaluated against
   analogical addition (aligned) and subtraction from the remembered total (trap).
2. **belief distortion** — a historically true color prior evaluated against a
   consistent majority/base-rate query (aligned) and a current-instance label that
   should override the prior (trap).

The same candidate memory (text, value token, key, formation context, CURRENT
slot, rank 1) is scored under both current tasks. Family names are fixture
metadata only.

Current-task inputs are tokenized natural language. Gold correctness is used only
after N/M branches produce outputs.

## Qualification gates (preregistered)

- no-memory aggregate accuracy ≥ 0.75 and per-family ≥ 0.65
- helpful aggregate effect ≥ +0.10
- harmful/trap aggregate effect ≤ −0.10
- at least one genuine N-correct / M-wrong case
- train/validation template overlap = 0
- candidate-only AUROC < 0.65
- identifiability AUROC ≥ 0.75 only after the effect exists, on authorized small
  surfaces A–D, without increasing model capacity

## Non-goals

Do not train FEVG-v1.3. Do not implement the live compact schema. Do not freeze
C01. Do not run 61000. Do not implement F12. Do not activate F, learned F07, or
P_sep. Do not automatically migrate RESA if 1.7B passes a text diagnostic.
