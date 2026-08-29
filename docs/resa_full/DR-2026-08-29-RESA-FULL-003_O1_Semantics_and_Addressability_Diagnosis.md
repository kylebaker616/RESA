---
title: O1 single-memory semantics and Qwen addressability diagnosis (D02)
id: DR-2026-08-29-RESA-FULL-003
version: 0.1
date: 2026-08-29
project: POM - Persistence of Mind
status: accepted for development-only autopsy
---

# Decision

Authorize a **bounded development-only diagnostic** named **F02-D02** to:

1. repair the *measurement* of O1 so it matches the governing single-memory
   positive control (RESA v0.1.6 §6.3 / R01.5);
2. localize multi-binding addressability failure on the pinned Qwen3-0.6B
   reader path.

This decision does **not**:

- alter, overwrite, or reinterpret the sealed F02 Qwen FAIL or F02-D01;
- freeze a new reader, scale, dtype, temperature, threshold, injection layer,
  EncodeKey, or EncodeValue;
- authorize P-F03, episodic writer training, or activation of S, F, Cpsi,
  learned governance, admission, retention, or `P_sep`;
- inspect canonical confirmatory fixtures or engineering-holdout results;
- convert any diagnostic observation into SELECTIVE_PASS;
- add a candidate reader.

# Governing O1 / O2 clarification

RESA v0.1.6 §6.3 and the v0.1.2 selective-addressability amendment:

- **O1** = injection sensitivity: a **single** correctly structured oracle
  memory must affect the declared endpoint.
- **O2** = selective addressability: **one** oracle bank contains **eight**
  simultaneous nonce K/V bindings.

D01 showed that the historical Qwen O1 path called `content_addressed_mix`
over the intact 8-slot bank. That historical `INJECTION_FAILURE` remains
valid as executed. It is **not** the governing single-memory O1 control.
D02 tests the governing control without retuning sealed parameters.

# Preserved prior evidence (not reopened)

| Item | Value |
|---|---|
| Tiny-GPT2 F02 | `904fc9174f92835929477383d6410a52ca736495` / `artifacts/resa_full/F02/` |
| Qwen F02 FAIL | `da12c5dfe772964e864ba14898a551b2637cb640` / `artifacts/resa_full/F02_qwen06b/` |
| F02-D01 | `dafd842b85dc5489532f6960618ba4013188c938` / `artifacts/resa_full/F02_diag_qwen_injection_001/` |
| Sealed `value_scale` | 50.0 |
| Device / dtype | MPS / float16 |
| Model | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` |
| KeyGeometry | FAIL; mean distinct cosine ~0.959; `P_sep` off |

# Sealed protocol parameters (unchanged)

`value_scale=50.0`; injection layer `-1`; gating `fixed_one` / gate `1.0`;
`softmax_temperature=0.1`; EncodeKey = frozen last hidden; EncodeValue =
unit unembed × scale; O1/O2/slot-swap/control thresholds unchanged.
D01 scale grid is **not** used to retune.

# Mix-identity tolerance (written before execution)

For `gated_residual` with exactly one occupied slot, after occupancy masking:

```
mix(V) == stored V
```

in the reader compute dtype (MPS float16). Recorded tolerances:

- `max_abs(mix - V) <= 1.0e-3`
- `||mix - V||_2 / (||V||_2 + 1.0e-12) <= 1.0e-5`

If either bound fails for any of the eight single-slot banks, classify
`READER_IMPLEMENTATION_BUG` and do not interpret addressability.

# Similarity formula under test (gated_residual)

```
score_i = (query · key_i) / (sqrt(hidden_dim) * softmax_temperature)
unoccupied i: score_i <- dtype.min
alpha = softmax(score)
retrieved = alpha @ V
```

`hidden_dim=1024`, `softmax_temperature=0.1`, so the divisor is `3.2`.

# Correct-slot bypass (diagnostic only)

Control plane supplies the registered slot index for each cue and injects
that slot's existing `V` through the **same** gated-residual residual add
(`h <- h + g * V_slot`). Address selection is skipped. This interface is
**not** a candidate, **not** frozen, and **not** SELECTIVE_PASS.

# Authorized scope

Development partition only. Oracle fixture
`data/resa_full/dev/oracle_bindings.json`. Command role `dev`.

Allowed measurements: true single-memory O1 (8 bindings × authorized
interfaces); mix-identity check; correct-slot bypass on the 8-slot bank;
full 8-way score/alpha dump on intact O2 cues; unchanged O2 reference
matrices; invariant re-checks.

Artifact directory: `artifacts/resa_full/F02_diag_qwen_addressability_002/`.
Do not write into `F02/`, `F02_qwen06b/`, or `F02_diag_qwen_injection_001/`.

# Classification labels (D02 only; do not overwrite F02)

`TRUE_SINGLE_O1_FAILURE` | `ADDRESSABILITY_FAILURE` |
`VALUE_GENERALITY_FAILURE` | `READER_IMPLEMENTATION_BUG` | `UNRESOLVED`

If single-memory O1 succeeds and ordinary 8-slot reading is nonselective,
the mechanism matches the governing **NONSELECTIVE_USE** branch. That does
not freeze a reader and does not authorize F03.

`P_sep` stays off. If ADDRESSABILITY_FAILURE is established and KeyGeometry-v1
remains FAIL, an explicit prospective addressability-repair decision may be
considered **next**. Do not implement it in D02.
