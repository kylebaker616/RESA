---
title: Prospective deterministic addressability repair (F02-R01)
id: DR-2026-08-29-RESA-FULL-004
version: 0.1
date: 2026-08-29
project: POM - Persistence of Mind
status: accepted for development-only qualification
---

# Decision

Authorize a **bounded development-only qualification** named **F02-R01** to
prospectively test the smallest deterministic repair that removes key-norm
dominance from Qwen3-0.6B address selection **before** introducing learned
`P_sep`.

This decision does **not**:

- alter, overwrite, amend, squash, or reinterpret sealed F02, F02-D01, or
  F02-D02 artifacts or conclusions;
- change the frozen backbone, EncodeValue, `value_scale`, injection location,
  gate, or canonical E representation;
- train E or implement P-F03;
- activate `P_sep` in this run;
- inspect canonical confirmatory fixtures or engineering-holdout results;
- add a candidate after viewing outputs, retune temperature, or add margins
  from these outputs;
- convert the historical raw KeyGeometry-v1 FAIL into a passing geometry
  claim.

# Preserved prior evidence (not reopened)

| Item | Value |
|---|---|
| Tiny-GPT2 F02 | `904fc9174f92835929477383d6410a52ca736495` / `artifacts/resa_full/F02/` |
| Qwen F02 FAIL | `da12c5dfe772964e864ba14898a551b2637cb640` / `artifacts/resa_full/F02_qwen06b/` |
| F02-D01 | `dafd842b85dc5489532f6960618ba4013188c938` / `artifacts/resa_full/F02_diag_qwen_injection_001/` |
| F02-D02 | `63034f10d8ec823e93d9932dc3e2c2b5fd759104` / `artifacts/resa_full/F02_diag_qwen_addressability_002/` |
| Sealed `value_scale` | 50.0 |
| Device / dtype | MPS / float16 |
| Model | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` |
| KeyGeometry-v1 | FAIL; mean distinct cosine ~0.959; `P_sep` off |
| D02 conclusion | `ADDRESSABILITY_FAILURE` |

Historical classifier behavior (8-slot O1 first gate → `INJECTION_FAILURE`)
remains the valid sealed F02 Qwen record. D02 established that the governing
single-memory O1 passes 8/8 on `gated_residual` and that ordinary raw
dot-product addressing collapses to slot 6 (largest key norm).

# Governing O1 / O2 (versioned qualifier)

The new qualifier implements the governing definitions. It does **not**
modify `qualify_interface` historical O1:

- **O1**: exactly **one** occupied oracle K/V binding (isolated slot;
  other slots zeroed and unoccupied). All eight single-memory cases are
  required. Do not call an 8-slot bank "O1."
- **O2**: **one** bank containing **eight** simultaneous bindings.

# Preserved value / injection path

For both repair candidates:

- injection interface = `gated_residual`;
- injection at the existing post-final-RMSNorm last-hidden location;
- gate = `fixed_one` / `1.0`;
- EncodeValue unchanged (`value_scale` × unit unembed);
- `value_scale = 50.0` (D01 scale grid is **not** used to retune);
- canonical E representation unchanged;
- backbone frozen;
- `use_cache=False`.

The only intended change is **address selection**.

# Mix-identity tolerance (from DR-003; unchanged)

For `gated_residual` with exactly one occupied slot, after occupancy masking:

```
mix(V) == stored V
```

in the reader compute dtype (MPS float16). Recorded tolerances:

- `max_abs(mix - V) <= 1.0e-3`
- `||mix - V||_2 / (||V||_2 + 1.0e-12) <= 1.0e-5`

If either bound fails for any of the eight single-slot banks on a candidate,
that candidate is not SELECTIVE_PASS (`READER_IMPLEMENTATION_BUG` for that
candidate). Do not interpret addressability for a candidate that fails
mix-identity.

# Candidate definitions (written before execution)

Test **exactly** these two candidates, **in this order**. No third candidate
may be added after viewing results. Temperature and margins are not altered
from these outputs.

Shared numeric constants (not trainable):

| Constant | Value | Role |
|---|---|---|
| `softmax_temperature` | `0.1` | sealed F02 temperature; Candidate A divisor only |
| `l2_eps` | `1.0e-12` | `max(\|\|x\|\|_2, eps)` in float32 workspace |
| address-score workspace | IEEE float32 | L2 norms, cosine, softmax/argmax; transient |
| retrieved-V dtype | reader compute dtype | residual add matches sealed injection |
| occupancy mask | existing `occupancy <= 0` | unoccupied scores excluded |

Normalization / top-1 workspace is **transient computation**, not persistent
reader state.

## Candidate A — `cosine_softmax_v1`

```
q_hat = q / max(||q||_2, eps)
k_hat_i = k_i / max(||k_i||_2, eps)
cosine_i = q_hat · k_hat_i
score_i = cosine_i / 0.1
unoccupied i: score_i <- dtype.min of the score workspace
alpha = softmax(score)
retrieved_V = alpha @ V
```

No `sqrt(hidden_dim)` divisor after L2 normalization.
No trainable parameters.
Soft mixture over occupied slots.

## Candidate B — `cosine_top1_v1`

```
q_hat = q / max(||q||_2, eps)
k_hat_i = k_i / max(||k_i||_2, eps)
score_i = cosine(q, k_i) = q_hat · k_hat_i
unoccupied i: score_i <- -inf (float32)
selected = argmax(score) over occupied slots
retrieved_V = V[selected]
```

No soft mixture.
No trainable parameters.
No temperature on the cosine score.

### Tie handling (deterministic; written before execution)

Among occupied slots, if two or more float32 cosine scores are exactly equal
and strictly greater than all other occupied scores, select the **lowest slot
index**. Implementation: masked `argmax` on the occupied-masked score vector,
which returns the first maximum. This rule is not revised after viewing
outputs.

# Existing F02 behavioral thresholds (unchanged)

Copied from the sealed Qwen F02 contract. Not retuned.

| Threshold | Value |
|---|---|
| `o1_require_argmax` | true |
| `o1_min_logprob_lift` | 0.25 |
| `o2_min_diagonal_accuracy` | 1.0 |
| `o2_min_logprob_margin` | 0.0 |
| `slot_swap_target_must_change` | true |
| `slot_swap_unrelated_argmax_must_hold` | true |
| `slot_swap_unrelated_max_logprob_abs_delta` | 2.0 |
| `control_max_accuracy` | 0.375 |
| `restore_logits_max_abs` | 1.0e-5 |

# SELECTIVE_PASS rule (written before execution)

A candidate is **SELECTIVE_PASS** only if all of the following hold:

1. Governing single-memory O1 passes for **all eight** isolated bindings
   (argmax = target and lift ≥ 0.25) on `gated_residual` with that candidate's
   addresser; one-slot retrieved V equals the occupied stored V within the
   mix-identity tolerances above.
2. Intact 8-binding O2 satisfies `o2_min_diagonal_accuracy` (1.0) and
   `o2_min_logprob_margin` (0.0).
3. Permuted / erased / random / wrong-donor control accuracy is each
   ≤ `control_max_accuracy` (0.375); the classifier uses the max of those
   four, which must be ≤ 0.375.
4. Single-slot donor substitution transfers the registered donor answer
   (`slot_swap_target_must_change`).
5. Matched sham does not transfer a donor answer: sham recovers the intact
   target answer.
6. Unrelated bindings satisfy the existing collateral-effect requirement
   (unrelated argmax holds; unrelated |logprob delta| ≤ 2.0).
7. Fresh-process restore reproduces the candidate behavior (see below).
8. No hidden carrier exists.
9. Reader trainable parameter count is 0. Persistent reader state is none
   unless explicitly declared (none is declared). `P_sep` remains off.

Classification labels are the existing F02 labels applied to the **versioned**
qualifier (governing O1, not historical 8-slot O1):

- O1 fail → `INJECTION_FAILURE`
- O1 pass but O2/controls/swap fail → `NONSELECTIVE_USE`
- all of the above → `SELECTIVE_PASS`

Candidate B **may** be evaluated whether or not Candidate A passes, so the
report can compare dense versus sparse deterministic retrieval. Evaluation
order remains A then B. Selection follows the freeze rule below and is **not**
revised after viewing outputs.

# Predeclared freeze / stop rule

If **both** candidates SELECTIVE_PASS:

freeze the simpler/sparser candidate:

```
cosine_top1_v1
```

because E is an explicitly addressable episodic store and top-1 avoids
blending unrelated episode values.

If only one passes: freeze that one.

If neither passes: **F02-R01 FAILS**. Do not train E. `P_sep` may then be
considered under a **new reviewed decision** because the registered
geometry-failure criterion has already fired. Do **not** activate `P_sep`
automatically in this run.

# Fresh-process restore (required for any SELECTIVE_PASS used in the gate)

The new process may receive only:

- pinned Qwen static model/revision;
- explicit current input (independent cue tensors; not token history);
- canonical serialized E;
- static reader configuration/parameters (injection interface, address mode,
  sealed scale/gate/temperature/eps).

No KV cache, Python session object, prior hidden state, or undeclared carrier
may cross the boundary. `use_cache=False`.

Restore must reproduce the candidate's intact O2 argmax behavior on all eight
cues and match parent logits within `restore_logits_max_abs`.

# Required telemetry (every O2 query)

For every O2 probe, record:

- q norm before normalization;
- every key norm before normalization;
- all cosine similarities;
- selected / top-1 slot;
- correct-slot rank;
- correct-slot score (cosine for both; Candidate A also records
  `cosine / 0.1`);
- top1−top2 margin;
- softmax alpha and entropy for `cosine_softmax_v1`;
- mixed-V norm and cosine(mixed_V, correct_V);
- selected V identity for `cosine_top1_v1` (slot, V norm, cosine to correct V,
  mix-identity vs correct V);
- prediction and target logprob.

Also record, for the intact bank, whether raw-dot top-1 remains the max-norm
slot (historical mechanism) and whether the candidate addresser still selects
that slot. Key-norm dominance **disappears** only if the candidate does not
systematically select the max-norm slot except when that slot is the correct
binding.

# Key geometry

Preserve the prior raw KeyGeometry-v1 FAIL as historical evidence. Do **not**
declare that normalized geometry erases that failure.

Additionally report deterministic **normalized address geometry** for the
candidate reader on the registered development fixture only:

- cosine distinct distribution of the eight oracle keys;
- self-versus-nearest-other margins;
- paraphrase / equivalent-cue cohesion via the registered `repeat_token`
  paraphrase family.

Do **not** train or activate `P_sep`.

# Protocol battery (same development fixture; not altered after viewing)

Fixture: `data/resa_full/dev/oracle_bindings.json`. Command role `dev`.

- all eight true single-memory O1 cases, both candidates;
- intact 8-way cue × answer matrix;
- valid wrong/permuted bank;
- erased bank;
- same-shape random bank;
- single-slot donor substitution;
- matched sham;
- collateral matrix.

Do not alter the fixture after seeing candidate results.

# Artifact / config namespace

- Decision record: this file (sealed before R01 outputs).
- Config: `configs/resa_full/frozen_reader_qwen06b_repair01.yaml`
  (do **not** modify `configs/resa_full/frozen_reader_qwen06b.yaml`).
- Artifacts: `artifacts/resa_full/F02_repair_addressability_001/` only.
  Do not write into `F02/`, `F02_qwen06b/`,
  `F02_diag_qwen_injection_001/`, or
  `F02_diag_qwen_addressability_002/`.
- Report: `docs/progress/resa_full/p_f02_addressability_repair_001.md`

# Resource / Stage B

Measure actual Qwen reader throughput and MPS allocation for the selected
candidate (or for the last evaluated candidate if none is selected).

Update `docs/resa_full/RESA_FULL_RESOURCE_FORECAST.md` using:

- selected repaired reader measurement;
- F00 Qwen sidecar/backprop measurement;
- explicit statement that learned-writer throughput remains estimated until
  the first F03 training measurement.

Stage B may be marked accepted **only if** F02-R01 SELECTIVE_PASSes and the
forecast is internally consistent.

# Result / stop rule

If at least one deterministic candidate achieves full SELECTIVE_PASS,
fresh-process restore, complete telemetry/state census, and accepted Stage B
forecast:

```
F02-R01 status = PASS
```

F03 is then eligible for **external-review authorization**. Do **not**
execute F03 in this run.

If neither candidate SELECTIVE_PASSes:

```
F02-R01 status = FAIL
```

Preserve evidence and stop. Do not train E. Do not activate `P_sep`
automatically.
