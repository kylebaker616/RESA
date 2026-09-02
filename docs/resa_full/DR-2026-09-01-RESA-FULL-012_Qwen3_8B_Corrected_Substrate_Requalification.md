---
title: Prospective corrected Qwen3-8B G01 substrate requalification
id: DR-2026-09-01-RESA-FULL-012
version: 0.1
date: 2026-09-01
project: POM - Persistence of Mind
status: registered by G01-D01F3-M01-R01; does not rewrite sealed M01 or DR-011; no FEVG/governance training
---

# Decision

Register G01-D01F3-M01-R01 as a DEV-only prospective requalification of the
minimal Qwen3-8B G01 memory substrate after the diagnostic result
G01-D01F3-M01-D01 `READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE`.

This amendment is allocated by G01-D01F3-M01-R01 after inspecting existing
RESA-FULL decision-record identifiers through DR-011. Identifier 012 was
collision-free. This decision does **not** amend the frozen RESA v0.1.6
document. It does **not** edit DR-011 or prior reports.

This decision does **not** train FEVG. It does **not** train governance. It
does **not** run MemoryTrap training. It does **not** open 61000. It does
**not** use 62000-63999. It does **not** evaluate 63000. It does **not**
implement admission/retention. It does **not** activate F or P_sep. It does
**not** enable S→E context gating. It does **not** implement F12. It does
**not** merge into the canonical POM/RESA track. It does **not** rewrite
historical G01 0.6B branch `resa-full/g01-fevg-v1` @
`0f3465ae34911bbc263edfdaf66df9e59ff9306d`. It does **not** rewrite
feasibility lineage `resa-full/g01-qwen3-8b-feasibility` @
`6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. It does **not** rewrite sealed
M01 evidence `3ca720e26e579a55b2b81b08d0ab8a1479c83a6a` or M01 report
`a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d`. It does **not** rewrite sealed
M01-D01 evidence `2585f584520ccb7857e8fbfc6c9383bef082df39` or M01-D01
report `ecf2c5d147927d48851135be8bd55ead68ec8c06`.

# Prospective findings preserved from M01-D01

Do not reinterpret:

1. FirstEmpty and the sealed learned router generate the same semantic
   32-pair memory bank at full load.

2. They differ only by physical slot permutation.

3. Eight physical-slot permutations preserve ordinary behavior.

4. Learned router 31/32. FirstEmpty 31/32.

5. The same semantic binding `write1` fails under FirstEmpty, learned
   router, canonical write-order assignment, and all physical permutations.

6. Correct key rank for `write1` remains rank = 1.

7. Learned-router utility therefore remains **NOT_EARNED**.

# Prospective correction recorded here

1. Sealed M01 remains a **FAIL** under its original frozen rule
   (`8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION`). This package does
   not rewrite that fail.

2. D01 demonstrates that the sealed fail does **not** establish router
   utility.

3. M01's targeted donor `ok` conflated a target-slot causal effect with
   correctness of an unrelated binding that was already incorrect before
   intervention.

4. Locality interventions should be evaluated **conditionally** on
   bindings whose baseline behavior is correct.

5. Unconditional baseline/load accuracy remains reported separately and
   cannot be hidden by this conditional intervention rule.

6. The learned router remains disabled. `FirstEmptyRouter` remains the
   minimal candidate.

7. This correction applies only prospectively to M01-R01. It does not
   change the historical registered M01 intervention construction.

# If M01-R01 classifies PASS

DR-011's attempted adoption was not satisfied by sealed M01. The corrected
prospective M01-R01 qualification independently earns substrate adoption
under DR-012 for branch `resa-full/g01-qwen3-8b-v1` as the prospective
frozen 8B engineering substrate for the **next** G01 governance-readiness
package.

A PASS does **not** authorize governance training immediately. The next
package must first:

- bridge public semantic MemoryTrap to the actual compact-E interface,
- demonstrate a legitimate useful-vs-harmful selective-memory surface,
- and prospectively freeze the governance architecture/training gate.

A PASS does **not** authorize 61000, 63000, F12, history-conditioned
acquisition claims, F, or P_sep.

# Adopted engineering baseline if M01-R01 PASSes

Active configuration for the prospective 8B G01 substrate:

- E ON; Cpsi deterministic ON (cosine ≥ 0.9995 overwrite else first-empty
  raw commit); S ON.
- R = always-use-E fallback; context gate OFF; trust gate OFF.
- admission = always-write; retention = no-op.
- F OFF; P_sep OFF; joint arbitration OFF.
- Compact IntegratedMemoryState schema **0.3** remains the adopted 8B G01
  engineering schema on this branch only. Live canonical 0.6B schema remains
  0.2. `E.context_signature` is not installed.
- Learned-router utility = NOT_EARNED. Learned Cpsi parameter utility =
  NOT_EARNED. Historical learned artifacts remain sealed and unused as the
  active path.
- `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` remains a documented limitation.
- `governance_training_authorized = false`.
- Hard state ceiling remains 262144 bytes.
