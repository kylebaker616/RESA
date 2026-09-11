---
title: Infrastructure Recovery of G01-D01F4-RI04-D06-R01 after RunPod Balance Exhaustion — Preserve Frozen Fixtures, Restart OBJ0-C320 Construction from Zero
id: DR-2026-09-08-RESA-FULL-029
version: 0.1
date: 2026-09-08
project: POM - Persistence of Mind
status: infrastructure-recovery amendment to already-registered G01-D01F4-RI04-D06-R01 / DR-028; does not change D06-R01 scientific thresholds, hypotheses, datasets, objective, M, norm ceiling, or stopping rule; does not rewrite sealed D06, D05, or DR-012 through DR-028
---

# Decision

Allocate **DR-2026-09-08-RESA-FULL-029** as the next collision-free RESA-FULL
decision-record identifier after inspecting occupied identifiers through
DR-028:

- DR-014 through DR-027 — as inspected by D06-R01
- DR-028 — RI04-D06-R01 independent confirmation of frozen OBJ0-C320
  (scientific package; unchanged)

Identifier **029** is the next collision-free RESA-FULL ID. DR-028 was **not**
free. This record does **not** reuse or rewrite DR-014 through DR-028. It does
**not** replace DR-028. D06-R01 remains registered under DR-028.

This is **not** a new scientific package. It does **not** change the D06-R01
hypothesis, data, thresholds, construction procedure, or confirmation set.

This recovery record does **not** change D06-R01 scientific thresholds,
hypotheses, datasets, objective, M, norm ceiling, or stopping rule.

# Cause

The previous RunPod pod was involuntarily terminated because the account
balance reached zero.

# Persistence

The persistent network volume survived and has been mounted on a new pod.

# Last durable scientific stage

Full-context teacher ceiling complete and passed.

Recorded:

- full-context fraction = 0.984375
- gate = PASS
- final teacher row `d06r01-instruction_state-15` contained one failed
  direction; the preregistered aggregate and family ceiling gates passed
- failed teacher fixtures are retained; they must not be dropped or
  regenerated

# Interrupted stage

Frozen M=1 OBJ0-C320 construction.

Independent classification from `run.log`, surviving artifacts, and runner
source:

- interruption class = `M1_CONSTRUCTION_IN_PROGRESS`
- `confirm_holdout_opened = false`

The durable log reaches `d06r01-factual_relation-15 A` and does not show
completion of that pair. TASK 4 (`open CONFIRM_HOLDOUT once`) was not
reached. No confirmation-result artifacts exist.

# Confirmation exposure

None.

Searched logs and artifacts for CONFIRM_HOLDOUT prompt access, CONFIRM_HOLDOUT
labels, CONFIRM_HOLDOUT teacher outputs, confirmation scoring, and
confirmation correctness results. No such evidence exists. If any such
evidence had existed, recovery would stop with
`PARTIAL_CONFIRMATION_EXPOSURE_REQUIRES_RECOVERY_DR_REVIEW`.

# Partial construction state

No durable M=1 C320 states or optimizer states were serialized. There is no
`construction_diagnostics.csv`, no `*.pt` / `*.safetensors` payload, and no
snapshot/cache workspace. Lost in-memory construction is discarded. Partial
states, if any later appear, must not be mixed with newly reconstructed
states.

# Recovery action

- preserve original registered D06-R01 fixtures and hashes
- preserve completed full-context artifacts
- discard lost/partial construction workspace
- restart ALL M=1 construction from zero
- use exact frozen OBJ0-C320 procedure
- open CONFIRM_HOLDOUT only after all construction completes

Uniform restart of every D06-R01 history is required. Do not selectively
reuse states based on completion or behavior.

# Rationale

Infrastructure restart occurred before confirmation exposure and therefore
does not introduce outcome-conditioned selection.

# Frozen identities retained (verified)

Pre-interruption file SHA-256:

- `registration.json` =
  `507eb70248b0d6591e3d7c088024349f2811962c04c24f9b7db8e58cff6e41a7`
- `confirmation_fixture_manifest.json` =
  `aadc01c034b8e08d9551475c562bcb952df205a4fd3da5cfa0d0c189bb530139`
- `confirmation_partition_hashes.json` =
  `a4b4da28c395d6ababf7fd0f98cc79167c79f622f4adf941875eb30d69f38f34`
- `frozen_obj0_c320_registration.json` =
  `82439e9005130cf23ab88fb78eacdf58c48b7378783bd2726bca2e24febab1de`

Internal generator hashes (recomputed; match disk):

- identities / histories =
  `b0eeea4bd54b6ce72f1c6c9f0a9c0525783403c264a86c9e794b165c4525a68c`
- study templates =
  `5ea960ae4671ce668cb7154fc58a1fe2e582168004c9f515f79ab91ab3c85579`
- agnostic probes =
  `aa538a2fedbd95cdd69b596eab2741d87a758422cf813db58ef6815c1487df79`
- CONFIRM_HOLDOUT probes (hashed, not opened) =
  `950bac66ff79ce8043302d2693581fb94bdadbcd0895776c39ad0feb71523385`
- semantic targets =
  `26cfec4ad565a4b171550957c852e5a26401c8aeec2986fd64551743c2752b35`

Interrupted runner SHA-256 (pre-recovery orchestration) =
`1973f3678e7dcbc87f05e6414fba14da3853d9a335cf1a4af38a7693e20b6687`.

Interrupted `run.log` SHA-256 =
`671a134913ff2575702d8464fd59371495ca0eb6132dc368477d64ca71cdcbfd`.

Full-context artifacts preserved:

- `full_context_confirmation.csv` =
  `6f88347432022e4f31bb486cfa1a4a8a7d96e5b3482138c946e3ddc5c86d0dc8`
- `full_context_confirmation_gates.json` =
  `466f398b69d5f6e6c68543d15a5457c111a2f8b48f93caab88c40dbc5405f10c`

`d06r01-instruction_state-15` remains in the frozen population.

# Scientific procedure unchanged

Exact frozen D06-R01 / DR-028 procedure remains:

- M = 1
- OBJ0 exactly as registered
- 8 STUDY probes
- 4 context-agnostic probes
- lambda_kl = 1.0
- lambda_pref = 0.1
- lambda_agnostic = 0.25
- Adam
- lr = 0.05
- zero initialization
- exactly 320 optimizer steps
- norm ceiling = 1.787191

No checkpoint selection. No early stopping. No adaptive extension. No new
random seed. No replacement confirmation data. No compact E, M>1, writer,
Jeong/M.6, governance, MemoryTrap, 61000, or F12.

# Prospective interpretation recorded here

These statements are recorded **before** recovered construction resumes:

1. D06-R01 remains the scientific package; DR-028 remains its scientific
   decision record.
2. This recovery does not rewrite sealed D06 evidence
   `26046012c070345dac821b5c24869e1925032d43` or primary
   `M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE`.
3. Confirmation holdout had not been opened. Recovery is not conditioned on
   confirmation outcomes.
4. Construction of every registered history restarts from zero using the
   exact frozen OBJ0-C320 procedure.
5. The original D06-R01 gates remain exact: directional fidelity ≥0.875
   overall (≥56/64), ≥0.75 per family (≥12/16), empirical paired permutation
   p < 0.01.
6. The already recorded full-context ceiling PASS remains the ceiling result.
7. After recovered construction, the original D06-R01 protocol continues
   unchanged, including a single CONFIRM_HOLDOUT open.
