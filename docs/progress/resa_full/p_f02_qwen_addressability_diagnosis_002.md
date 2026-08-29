# P-F02 Qwen addressability diagnosis 002 (F02-D02)

Status: DIAGNOSTIC (sealed F02 Qwen FAIL preserved; SELECTIVE_PASS not claimed)  
Date/time and timezone: 2026-08-29T11:50:44-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: exploratory engineering  
Work package: F02-D02 (development-only autopsy; not P-F03)

This record does **not** change F02 status, freeze a reader, retune `value_scale`,
temperature, thresholds, injection layer, EncodeKey, or EncodeValue, activate
`P_sep`, authorize writer training, or claim SELECTIVE_PASS.

## Discovery

RESA v0.1.6 §6.3 / R01.5 defines two nested positive controls:

- **O1** = injection sensitivity: a **single** correctly structured oracle memory
  must affect the endpoint.
- **O2** = selective addressability: **one** bank holds **eight** simultaneous
  K/V bindings.

D01 showed that the historical Qwen O1 path mixed over the intact 8-slot bank.
That historical `INJECTION_FAILURE` remains valid as executed. It is not the
governing single-memory control. D02 tests the governing control on the same
pin without retuning sealed parameters.

## Inputs and provenance

- `POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` SHA-256: `ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31`
- `POM_Memory_Lifecycle_Benchmark_v0.1.2` SHA-256: `575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041`
- `POM_MoNe_POM_Qualification_Protocol_v0.1` SHA-256: `b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146`
- `POM_Core_Continuity_Architecture_v0.3.1` SHA-256: `4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5`
- `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0` SHA-256: `03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e`
- `DR-2026-08-28-RESA-FULL-001` SHA-256: `2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06`
- `DR-2026-08-29-RESA-FULL-002` SHA-256: `53c9b6699e9fcfbcaeadb595963d27078aa4bddce4c99b1f912ba132347d0585`
- `DR-2026-08-29-RESA-FULL-003` SHA-256: `a5336cda28d40f110d51a095ca81ac3446f52b25d619b4699f21818774cbe127`
- Prior reports: `p_f02_report.md`; `p_f02_external_review_qwen_qualification_001.md`; `p_f02_qwen_injection_diagnosis_001.md`
- Config: `configs/resa_full/frozen_reader_qwen06b.yaml` SHA-256 `9f104c69ba0738f10292e9c439e16ae1e81f663123aba904967964056c0a1146` (`selected_interface` remains `null`)
- Fixture: `data/resa_full/dev/oracle_bindings.json` (development partition only). Canonical confirmatory fixtures and engineering-holdout results were not inspected.

## Sealed prior evidence (not reopened)

| Item | Value |
|---|---|
| Qwen F02 FAIL | `da12c5dfe772964e864ba14898a551b2637cb640`; `F02_qwen06b/summary.json` SHA-256 `da2621c261ee3847ee2329fe5c2369decf5675462f65ab99ec46326c00fccd1a` |
| F02-D01 | `dafd842b85dc5489532f6960618ba4013188c938`; `F02_diag_qwen_injection_001/summary.json` SHA-256 `e1380c48693dd96fe8112872b0c050b93b2cefaa0600561225664f1fbd05b3cc` |
| Tiny-GPT2 F02 | `904fc9174f92835929477383d6410a52ca736495`; `F02/summary.json` SHA-256 `a87b79acad8914aaabd8ff50e360513f1e933e611743314a03bba68d3478ac75` |
| KeyGeometry | FAIL; mean distinct cosine ~0.959; `P_sep` off |

D02 starting commit: `c1e11759fe67fc63e499c66909a6a12f838a149c`.  
D02 evidence commit: `63034f10d8ec823e93d9932dc3e2c2b5fd759104`.

## Exact substrate (D02)

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` |
| Device / dtype | MPS / float16 |
| Frozen / trainable | 596049920 / 0 |
| `value_scale` | 50.0 (unchanged) |
| Injection layer / gate / T | `-1` / `fixed_one` `1.0` / `0.1` |
| Mix-identity tolerances (DR-003, pre-registered) | max abs `1.0e-3`; rel L2 `1.0e-5` |
| Similarity | `score_i = (q · k_i) / (sqrt(1024) * 0.1)`; divisor `3.2`; occupancy mask; softmax |
| Wall | 34.218962 s |
| Artifacts | `artifacts/resa_full/F02_diag_qwen_addressability_002/` |

## 1. True single-memory O1

For each of 8 bindings, canonical E had **exactly one** occupied K/V slot;
other slots were zeroed and unoccupied (excluded from read scoring). Compared
to `force_no_memory`. Existing O1 thresholds: argmax = target and lift ≥ 0.25.

### `gated_residual` — mix(V) == V

All eight mix-identity checks: `max_abs_diff=0`, `l2_diff=0`, `ok=true`.
`content_addressed_mix` α on the sole occupied slot = 1.0. Chassis argmax
matches identity `h+V` argmax on every binding. **Not a reader implementation
bug.** Do not stop before addressability interpretation.

| Slot | Cue | Ans | With-mem pred | No-mem pred | With logp | No-mem logp | Lift | Mix L2 diff | α_correct | O1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 8 | 24 | **24** | 9 | −3.10e−5 | −11.0135 | +11.0135 | 0 | 1.0 | PASS |
| 1 | 9 | 25 | **25** | 14582 | 0 | −8.9816 | +8.9816 | 0 | 1.0 | PASS |
| 2 | 10 | 26 | **26** | 14582 | −8.34e−7 | −10.1390 | +10.1390 | 0 | 1.0 | PASS |
| 3 | 11 | 27 | **27** | 14582 | 0 | −9.4004 | +9.4004 | 0 | 1.0 | PASS |
| 4 | 12 | 28 | **28** | 14582 | −1.19e−7 | −11.8088 | +11.8088 | 0 | 1.0 | PASS |
| 5 | 13 | 29 | **29** | 14582 | −7.15e−7 | −8.3202 | +8.3202 | 0 | 1.0 | PASS |
| 6 | 14 | 30 | **30** | 14582 | −1.19e−7 | −14.0204 | +14.0204 | 0 | 1.0 | PASS |
| 7 | 15 | 31 | **31** | 21806 | −2.15e−6 | −9.1322 | +9.1322 | 0 | 1.0 | PASS |

**8 / 8** independent single-memory O1 cases satisfy the existing O1 threshold
on `gated_residual`.

### `cross_attention`

8 / 8 O1 PASS (same argmax/lift pattern as residual). Single-slot residual
delta vs stored V has L2 ~0.02 (rel ~4e−4): **not** the gated-residual
`mix(V)==V` contract; still drives the target. Mix-identity stop rule applies
only to `gated_residual`.

### `kv_prefix`

0 / 8 O1 PASS. Lifts are often positive but argmax is never the target
(preds 8, 4071, 10, 9493, 101968, 624, 14, 8). Prefix injection through the
full transformer remains an injection-path failure even with one occupied
slot. This does not block residual-path addressability interpretation.

## 2. Direct correct-slot bypass (not a candidate)

Control plane supplies the registered slot; injects that slot's existing V
through the same gated-residual add. Address selection skipped. **Not** a
candidate reader. **Not** SELECTIVE_PASS.

| Slot | Cue | Ans | With-mem pred | No-mem pred | Lift | O1 thresh |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 8 | 24 | 24 | 9 | +11.0135 | PASS |
| 1 | 9 | 25 | 25 | 14582 | +8.9816 | PASS |
| 2 | 10 | 26 | 26 | 14582 | +10.1390 | PASS |
| 3 | 11 | 27 | 27 | 14582 | +9.4004 | PASS |
| 4 | 12 | 28 | 28 | 14582 | +11.8088 | PASS |
| 5 | 13 | 29 | 29 | 14582 | +8.3202 | PASS |
| 6 | 14 | 30 | 30 | 14582 | +14.0204 | PASS |
| 7 | 15 | 31 | 31 | 21806 | +9.1322 | PASS |

Accuracy **8 / 8**. Mean lift ≈ +10.35 nats. Matches true single-memory O1.

Interpretation: ordinary 8-slot reading fails while correct-slot injection
succeeds → **failure localizes to key/read selection**, not to value/injection
on this residual path.

## 3. Intact 8-way read distribution (`gated_residual`)

Formula used: `score_i = (query · key_i) / 3.2`; unoccupied filled with
dtype min; `alpha = softmax(score)`; `retrieved = alpha @ V`. Recorded
directly; not inferred. Query norm equals the corresponding key norm (same
frozen last-hidden tap).

Key L2 norms (fixed bank):  
`[84.89, 87.42, 91.60, 78.07, 85.90, 83.57, 104.80, 84.06]` — **slot 6 is largest**.

Softmax α for every cue is one-hot on slot 6 (entropy 0). Mixed-V norm = 50
(the stored slot-6 V). Predicted answer is **30** for every cue.

| Cue slot | Pred | Top-1 slot | Correct rank | α_correct | α_slot6 | Cos(mix, V_correct) | Score margin top1−top2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 30 | 6 | 2 | 0 | 1 | 0.133 | 366 |
| 1 | 30 | 6 | 3 | 0 | 1 | 0.315 | 494 |
| 2 | 30 | 6 | 4 | 0 | 1 | 0.271 | 538 |
| 3 | 30 | 6 | 5 | 0 | 1 | 0.198 | 366 |
| 4 | 30 | 6 | 6 | 0 | 1 | 0.218 | 506 |
| 5 | 30 | 6 | 7 | 0 | 1 | 0.263 | 538 |
| 6 | 30 | 6 | **1** | **1** | 1 | 1.000 | 814 |
| 7 | 30 | 6 | 8 | 0 | 1 | 0.160 | 486 |

Used scores (÷ 3.2) by cue row × slot column:

| Cue \ slot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2252 | 2242 | 2342 | 1984 | 2176 | 2074 | **2618** | 2124 |
| 1 | 2242 | 2388 | 2458 | 2072 | 2312 | 2200 | **2736** | 2186 |
| 2 | 2342 | 2458 | 2622 | 2148 | 2412 | 2298 | **2880** | 2340 |
| 3 | 1984 | 2072 | 2148 | 1905 | 2066 | 1975 | **2350** | 1920 |
| 4 | 2176 | 2312 | 2412 | 2066 | 2306 | 2218 | **2682** | 2142 |
| 5 | 2074 | 2200 | 2298 | 1975 | 2218 | 2182 | **2612** | 2072 |
| 6 | 2618 | 2736 | 2880 | 2350 | 2682 | 2612 | **3432** | 2610 |
| 7 | 2124 | 2186 | 2340 | 1920 | 2142 | 2072 | **2610** | 2208 |

Raw query–key dots are `score * 3.2` (e.g. cue 0 × slot 6: 8376). Occupancy
all 1.0 on the intact bank.

The previously observed token-30 / slot-6 collapse **is** one slot
systematically receiving dominant read weight: slot 6, whose key has the
largest L2 (104.80 vs 78–92). With T=0.1 the softmax is a hard winner-take-all
on that slot. Only cue 6 (whose correct answer is already token 30) is
retrieved correctly.

## 4. O2 reference (unchanged protocol)

`qualify_interface` still uses the historical 8-slot O1 first gate. Results
match sealed F02 Qwen FAIL (selectivity CSV SHA-256
`76230af005c67ee01036b5e44882e0fcd4001137829d8c1cde5923e0aee75d87`; slot-swap
SHA-256 `aaa6010415376acd4b10caaee4b5c478a56dffca4bc1a9a663cb6fd68c9f1f30`).

| Interface | Historical class (8-slot O1) | Intact | Permuted | Erased | Random | Wrong-donor | Swap OK |
|---|---|---:|---:|---:|---:|---:|---|
| `gated_residual` | INJECTION_FAILURE | 0.125 | 0.125 | 0.000 | 0.000 | 0.125 | false |
| `cross_attention` | INJECTION_FAILURE | 0.250 | 0.125 | 0.000 | 0.000 | 0.125 | false |
| `kv_prefix` | INJECTION_FAILURE | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | false |

Historical 8-slot O1 (`gated_residual`): pred 30 vs no-mem 9; lift −28.9748.
No reader was frozen. D01 scale grid was not used to retune.

Under the **governing** O1 definition, residual injection works. Under the
**unchanged** 8-slot classifier, O1 still fails first, so the historical class
remains `INJECTION_FAILURE`. The mechanism, given true single-memory success
and 8-slot collapse, matches the governing **NONSELECTIVE_USE** branch: memory
affects behavior but coexisting bindings are not selectively retrieved. That
is diagnostic interpretation only. It does not rewrite F02 status or freeze a
reader.

## 5. Classification (D02 only)

| Label | Verdict |
|---|---|
| `TRUE_SINGLE_O1_FAILURE` | **REJECTED.** `gated_residual` 8/8; `cross_attention` 8/8. |
| `ADDRESSABILITY_FAILURE` | **ACCEPTED.** Single-memory O1 works; correct-slot bypass 8/8; ordinary 8-slot content addressing is a hard slot-6 winner-take-all. |
| `VALUE_GENERALITY_FAILURE` | **REJECTED** for residual/bypass (all eight V directions drive their targets when selected). **Noted** for `kv_prefix` only (0/8 even with one occupied slot). |
| `READER_IMPLEMENTATION_BUG` | **REJECTED.** `gated_residual` one-slot `mix(V)==V` within DR-003 tolerances (exact zero). |
| `UNRESOLVED` | **REJECTED.** |

Overall D02 conclusion: **`ADDRESSABILITY_FAILURE`**.

Single-memory O1 succeeds and O2 remains nonselective: the residual reader is
behaving like the governing **NONSELECTIVE_USE** branch, not a fundamental
inability of Qwen to consume a correctly structured oracle V.

This diagnostic still does **not** authorize F03.

## 6. P_sep

`P_sep` was not enabled or trained (`p_sep_enabled: false`).

ADDRESSABILITY_FAILURE is established and the registered KeyGeometry-v1 FAIL
remains valid (mean distinct cosine ~0.959;
`key_geometry.json` SHA-256 `25033fa502285291db70995f5d1668c5c899c5d6ca6bbdb82bb6240e6dde1c36`).
An explicit prospective addressability-repair decision may be considered
**next**. It was **not** implemented in this run.

## 7. Invariants

| Invariant | Result |
|---|---|
| Frozen Qwen | PASS (0 trainable / 596049920 frozen) |
| `use_cache=False` | PASS |
| No cross-boundary `past_key_values` | PASS |
| Canonical E census | PASS (E logical 65600; S/F/R_state 0) |
| Hidden-carrier scan | PASS (`[]`) |
| `force_no_memory` | PASS (NONE / zero injection on no-mem arms) |
| Confirmatory firewall | PASS |
| Engineering-holdout firewall | PASS |
| Prior evidence directories unchanged | PASS (hashes above) |
| Bypass not a candidate | PASS |
| Sealed scale/T/layer/payload | PASS (`value_scale=50`, T=0.1, layer −1) |
| `P_sep` / S / F / Cpsi / E training | off |

## Claims supported

- Historical sealed F02 Qwen FAIL remains the valid qualification result.
- Governing single-memory O1 passes 8/8 on `gated_residual` and `cross_attention`.
- One-slot `mix(V)` is numerically the stored V on `gated_residual`.
- Correct-slot bypass (non-candidate) is 8/8 on the intact bank.
- Intact 8-way addressing is a deterministic slot-6 / token-30 collapse.
- Qwen can consume oracle V on the residual path; 8-slot failure is selection.
- D02 did not inspect confirmatory or holdout data.

## Claims not supported

- SELECTIVE_PASS
- A frozen Qwen reader or any change to sealed F02 parameters
- Reclassification of the sealed F02 artifact from `INJECTION_FAILURE`
- P-F03 eligibility or episodic writer training
- Activation of `P_sep`, S, F, Cpsi, governance, admission, or retention
- That `kv_prefix` can consume a single oracle V under the sealed payload

## Whether F03 is now eligible

**No.** F02 Qwen status remains FAIL. D02 does not authorize P-F03.

**Do not implement P-F03. Do not train E. Do not activate P_sep.**

## Quality gates

| Command | Exit | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 121 files already formatted |
| `uv run mypy src` | 0 | 70 source files, no issues |
| `uv run pytest -q` | 0 | 93 passed |
| `uv run python -m pom_resa_full diagnose-addressability --config configs/resa_full/frozen_reader_qwen06b.yaml --out artifacts/resa_full/F02_diag_qwen_addressability_002` | 0 | D02 ok; F02 FAIL unchanged; `ADDRESSABILITY_FAILURE` |

## Artifact manifest (D02)

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `docs/resa_full/DR-2026-08-29-RESA-FULL-003_O1_Semantics_and_Addressability_Diagnosis.md` | 4701 | `a5336cda28d40f110d51a095ca81ac3446f52b25d619b4699f21818774cbe127` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/summary.json` | 68865 | `9142a1ece9e1a76a97572de6e58042f7027edbf01efdf627e46a97f1fa751df7` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/true_single_o1.json` | 38557 | `f8962be38b0fad67eeb77f15c58352afd82d2ed1024fcb52abe78d4cb3ca0d37` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/correct_slot_bypass.json` | 3566 | `0313f7c89c82f57522212a625edf8777155b58d40e4519763fd41925b32d264e` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/read_distribution.json` | 16929 | `8f67dd223c15823c3b70f0c98f08fb23f7a78389d74589d312b117711e447bf9` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/o2_reference.json` | 1990 | `a448bd0132282cf43f610e3a1e7358ef74889d738161ba9af72c9a415c2da06a` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/invariants.json` | 1184 | `533ce8319b552896b0ca7040ff319dc69b0785d614a80cf7d3c637d170258582` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/oracle_selectivity.csv` | 13602 | `76230af005c67ee01036b5e44882e0fcd4001137829d8c1cde5923e0aee75d87` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/slot_swap_matrix.csv` | 21238 | `aaa6010415376acd4b10caaee4b5c478a56dffca4bc1a9a663cb6fd68c9f1f30` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/quality_gates.txt` | 186 | `397e0ba07e6df981068015d6c857347618efce2cb5152ae763f277da4c973447` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/command_log.json` | 816 | `9a31c489c606c1df8055c33738a0c7ef04049fae9274d77fc3d6f82f13bbd389` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/manifest.json` | 3787 | `7373b8670fd3402688a7c7a0ea87b5b497126f93f28f5431838c73dfa5903b9a` |
| `artifacts/resa_full/F02_qwen06b/summary.json` (unchanged) | 5776 | `da2621c261ee3847ee2329fe5c2369decf5675462f65ab99ec46326c00fccd1a` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/summary.json` (unchanged) | 27273 | `e1380c48693dd96fe8112872b0c050b93b2cefaa0600561225664f1fbd05b3cc` |
| `artifacts/resa_full/F02/summary.json` (unchanged) | 5383 | `a87b79acad8914aaabd8ff50e360513f1e933e611743314a03bba68d3478ac75` |

## Paste-ready verification JSON

```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F02-D02",
  "diagnostic": "qwen-oracle-addressability-diagnosis-002",
  "status": "DIAGNOSTIC",
  "f02_qwen_status": "FAIL",
  "selective_pass_claimed": false,
  "starting_commit": "c1e11759fe67fc63e499c66909a6a12f838a149c",
  "implementation_or_evidence_commit": "63034f10d8ec823e93d9932dc3e2c2b5fd759104",
  "sealed_f02_qwen_evidence_commit": "da12c5dfe772964e864ba14898a551b2637cb640",
  "working_tree_clean": true,
  "model": "Qwen/Qwen3-0.6B",
  "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
  "device": "mps",
  "dtype": "float16",
  "d02_classification": "ADDRESSABILITY_FAILURE",
  "true_single_o1_gated_residual_n_pass": 8,
  "mix_identity_gated_residual": true,
  "bypass_accuracy": 1.0,
  "o2_intact_gated_residual": 0.125,
  "slot6_systematic_top1": true,
  "p_sep_enabled": false,
  "f03_eligible": false,
  "blockers": ["sealed F02 Qwen INJECTION_FAILURE unchanged", "8-slot content addressing NONSELECTIVE"]
}
```
