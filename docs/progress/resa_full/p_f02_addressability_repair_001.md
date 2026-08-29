# P-F02 addressability repair 001 (F02-R01)

Status: PASS  
Date/time and timezone: 2026-08-29T12:21:13-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: exploratory engineering  
Work package: F02-R01 (prospective deterministic addressability repair; not P-F03)

This record does **not** overwrite sealed F02, F02-D01, or F02-D02 artifacts or
conclusions. It does **not** train E, activate `P_sep`, change the frozen
backbone, or execute F03.

## Discovery

D02 established `ADDRESSABILITY_FAILURE` on pinned Qwen3-0.6B: governing true
single-memory O1 passes 8/8 on `gated_residual`; correct-slot injection passes
8/8; ordinary 8-slot raw-dot addressing systematically selects slot 6 (largest
key norm). Roadmap v0.1.0 §10: oracle changes output + eight bindings
nonselective → reader/addressability problem → change interface before writer.

DR-004 prospectively sealed two deterministic addressers that remove key-norm
dominance **before** learned `P_sep`. Candidate A (`cosine_softmax_v1`) is
NONSELECTIVE_USE. Candidate B (`cosine_top1_v1`) is SELECTIVE_PASS and is
frozen.

## Inputs and provenance

- `POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` SHA-256: `ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31`
- `POM_Memory_Lifecycle_Benchmark_v0.1.2` SHA-256: `575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041`
- `POM_MoNe_POM_Qualification_Protocol_v0.1` SHA-256: `b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146`
- `POM_Core_Continuity_Architecture_v0.3.1` SHA-256: `4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5`
- `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0` SHA-256: `03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e`
- `DR-2026-08-28-RESA-FULL-001` SHA-256: `2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06`
- `DR-2026-08-29-RESA-FULL-002` SHA-256: `53c9b6699e9fcfbcaeadb595963d27078aa4bddce4c99b1f912ba132347d0585`
- `DR-2026-08-29-RESA-FULL-003` SHA-256: `a5336cda28d40f110d51a095ca81ac3446f52b25d619b4699f21818774cbe127`
- `DR-2026-08-29-RESA-FULL-004` SHA-256: `fa9b31724950ac6df7620fe5425633cc177ebcbde94c9153aa462e574e8fa7d8`
- Prior reports: `p_f02_report.md`; `p_f02_external_review_qwen_qualification_001.md`; `p_f02_qwen_injection_diagnosis_001.md`; `p_f02_qwen_addressability_diagnosis_002.md`
- Repair config: `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` SHA-256 `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3` (frozen `gated_residual` + `cosine_top1_v1`)
- Sealed historical Qwen FAIL config unchanged: `configs/resa_full/frozen_reader_qwen06b.yaml` SHA-256 `9f104c69ba0738f10292e9c439e16ae1e81f663123aba904967964056c0a1146`
- Fixture: `data/resa_full/dev/oracle_bindings.json` (development partition only). Canonical confirmatory fixtures and engineering-holdout results were not inspected.

## Sealed prior evidence (not reopened)

| Item | Value |
|---|---|
| Qwen F02 FAIL | `da12c5dfe772964e864ba14898a551b2637cb640`; `F02_qwen06b/summary.json` SHA-256 `da2621c261ee3847ee2329fe5c2369decf5675462f65ab99ec46326c00fccd1a` |
| F02-D01 | `dafd842b85dc5489532f6960618ba4013188c938`; `F02_diag_qwen_injection_001/summary.json` SHA-256 `e1380c48693dd96fe8112872b0c050b93b2cefaa0600561225664f1fbd05b3cc` |
| F02-D02 | `63034f10d8ec823e93d9932dc3e2c2b5fd759104`; `F02_diag_qwen_addressability_002/summary.json` SHA-256 `9142a1ece9e1a76a97572de6e58042f7027edbf01efdf627e46a97f1fa751df7` |
| Tiny-GPT2 F02 | `904fc9174f92835929477383d6410a52ca736495`; `F02/summary.json` SHA-256 `a87b79acad8914aaabd8ff50e360513f1e933e611743314a03bba68d3478ac75` |
| KeyGeometry-v1 | FAIL; mean distinct cosine ~0.959; `P_sep` off; `key_geometry.json` SHA-256 `25033fa502285291db70995f5d1668c5c899c5d6ca6bbdb82bb6240e6dde1c36` |

F02-R01 starting commit: `a99173577eda70c134688bca4e743a18ad85148d`.  
F02-R01 implementation/evidence commit: `801d296ac51ead9474c10ea02b1d849735a6be82`.

## Exact substrate (F02-R01)

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` |
| Device / dtype | MPS / float16 |
| Frozen / trainable | 596049920 / 0 |
| Value injection | `gated_residual`; layer `-1`; gate `fixed_one` `1.0`; `value_scale` 50.0 |
| EncodeValue / EncodeKey | unit unembed × 50; frozen last hidden (unchanged) |
| Address workspace | float32 L2/cosine; `l2_eps=1.0e-12`; transient |
| Tie rule | lowest occupied slot index |
| Versioned O1 | exactly one occupied slot; all eight bindings |
| Wall | 40.605066 s |
| Artifacts | `artifacts/resa_full/F02_repair_addressability_001/` |

## Chain of evidence (do not collapse)

### Historical F02 FAIL (sealed)

External-review Qwen qualification: all three interfaces `INJECTION_FAILURE`
under historical 8-slot O1. Intact `gated_residual` collapsed to token 30.
No Qwen reader was frozen. Stage B was not accepted.

### D01 diagnosis (sealed)

Identity `lm_head(h+V)` recovers the O1 target. Implemented 8-slot
`content_addressed_mix` does not deliver that V. Payload direction is
correct. `P_sep` was not activated.

### D02 ADDRESSABILITY_FAILURE (sealed)

Governing single-memory O1 passes 8/8 on `gated_residual`. Mix-identity
holds. Correct-slot bypass 8/8. Ordinary raw-dot scores select slot 6 on
every intact cue (key L2 104.80 vs 78–92). Historical classifier still
reports `INJECTION_FAILURE` because it uses 8-slot O1. Mechanism matches
governing NONSELECTIVE_USE. F03 remained blocked.

### F02-R01 repair qualification (this run)

Versioned qualifier implements governing O1 (one occupied slot) and intact
8-binding O2. Value path unchanged. Only address selection changed.

## Candidate classifications

Evaluated in DR-004 order. Temperature and margins were not altered.

| Candidate | O1 8/8 | Mix(V)==V | Intact O2 | Perm / erase / rand / wrong | Swap OK | Restore | Class |
|---|---|---|---:|---|---|---|---|
| `cosine_softmax_v1` | PASS | PASS | 0.375 | 0.25 / 0.00 / 0.00 / 0.25 | false | n/a (not SELECTIVE_PASS) | **NONSELECTIVE_USE** |
| `cosine_top1_v1` | PASS | PASS | 1.000 | 0.00 / 0.00 / 0.00 / 0.00 | true | PASS (logits max abs 0.0; 8/8 argmax) | **SELECTIVE_PASS** |

Both candidates: raw-dot top-1 remains slot 6 on every intact cue; cosine
top-1 is the correct slot on every intact cue. Key-norm dominance
**disappears** for address selection.

### Candidate A — `cosine_softmax_v1`

Single-memory O1 lifts match D02 residual O1
(`+11.01, +8.98, +10.14, +9.40, +11.81, +8.32, +14.02, +9.13` nats).
One-slot α = 1.0; mix-identity exact.

On the intact 8-slot bank, cosine rank of the correct slot is 1 for every
cue, but softmax α on the correct slot is only ~0.16–0.19 (entropy ~2.06).
Mixed-V cosine to correct V is ~0.52–0.68. Intact predictions:
25, 25, 25, 27, 25, 29, 9, 25 (3/8). Dense mixture blends unrelated episode
values. Not frozen.

### Candidate B — `cosine_top1_v1` (frozen)

Same O1 8/8 and mix-identity. Intact 8/8. α is one-hot; mixed-V cosine to
correct V is 1.0 within float32. Cosine self-versus-nearest-other margins
0.0116–0.0403 (all > 0). Donor substitution transfers the registered donor
answer; sham holds; unrelated argmax holds.

Predeclared freeze rule: if only one SELECTIVE_PASSes, freeze that one.
Frozen reader: `gated_residual` + `cosine_top1_v1`; 0 trainable parameters.

## Fresh-process restore (`cosine_top1_v1`)

Child process received pinned Qwen revision, independent cue tensors,
canonical serialized E, and static repair config. `use_cache=False`.

| Field | Value |
|---|---|
| Parent pid | 14619 |
| Worker pid | 14632 |
| State hash | `97b68393b30b335d7bb6c7b5c320c5fcc8c534fbdeac06fc1ac1573bd289a8e4` |
| Logits max abs | 0.0 |
| Worker O2 predictions | 24, 25, 26, 27, 28, 29, 30, 31 |
| Hidden carriers | `[]` |
| Pretrained static model | true |

## Key geometry

Historical raw KeyGeometry-v1 FAIL is preserved (`geometry_failure: true`;
mean distinct cosine 0.9593). Normalized address geometry on the same
development fixture:

| Metric | Value |
|---|---:|
| Mean / min / max distinct cosine | 0.9594 / 0.9192 / 0.9884 |
| Mean self−nearest-other margin | 0.02136 |
| Min self−nearest-other margin | 0.01158 |
| Mean paraphrase cosine (`repeat_token`) | 1.0000 |
| Paraphrase − distinct | 0.0406 |

This does **not** erase the historical raw failure. `P_sep` was not enabled
or trained.

## Canonical state / parameter census

- Schema 0.1; E present; S/F/R_state absent
- E logical / serialized bytes: 65600 / 65896
- Total logical / serialized: 65600 / 67010 (JSON 1114 + safetensors 65896)
- Reader trainable parameters: 0
- Persistent reader state: none (L2/top-1 workspace is transient)
- Static reader config: `gated_residual`, `cosine_top1_v1`, gate 1.0, T=0.1, `value_scale` 50.0, `l2_eps` 1e-12
- Hidden-carrier scan: PASS (`[]`)

## Resource forecast

Stage B is **accepted**.

| Quantity | Value |
|---|---|
| F02-R01 wall / accelerator | 40.605066 s / 40.605066 s |
| Selected-reader throughput | 22.3631 examples/s (8 timed probes) |
| F02-R01 MPS alloc | 1168.64 MiB |
| F00 Qwen sidecar | 16.2423 examples/s; 1039.51 tok/s; 1168.64 MiB peak |
| Writer-training throughput | estimated until first F03 training measurement |
| Stage B 80k-example estimate at F00 sidecar rate | 1.368 h / $0.00 local |
| Charged this run | $0.00 |
| Cumulative rental | $0.00 |
| Stage A remaining | $25 |

`docs/resa_full/RESA_FULL_RESOURCE_FORECAST.md` SHA-256
`e1d2392754b295ba7c571957a3df77247c8e30314754e82692c77c9c4d28bf0c`.

The forecast is internally consistent: selected repaired-reader measurement,
F00 sidecar/backprop measurement, and an explicit statement that learned-writer
throughput remains estimated until the first F03 training measurement.

## Invariants

| Invariant | Result |
|---|---|
| Frozen Qwen | PASS (0 trainable / 596049920 frozen) |
| `use_cache=False` | PASS |
| No cross-boundary `past_key_values` | PASS |
| Canonical E census | PASS |
| Hidden-carrier scan | PASS |
| `force_no_memory` | PASS (O1 no-mem arms) |
| Confirmatory firewall | PASS |
| Engineering-holdout firewall | PASS |
| Prior evidence directories unchanged | PASS (hashes above) |
| Sealed Qwen FAIL config unchanged | PASS |
| `P_sep` / S / F / Cpsi / E training | off |
| Historical 8-slot classifier untouched | PASS |

## Claims supported

- Historical F02 Qwen FAIL, D01, and D02 records remain valid.
- Governing single-memory O1 still passes 8/8 on the unchanged value path.
- Key-norm dominance of raw-dot scoring is still present and is removed by
  L2-normalized cosine selection.
- `cosine_top1_v1` SELECTIVE_PASSes O1/O2, donor/sham/collateral, restore,
  telemetry, and census.
- `cosine_softmax_v1` is NONSELECTIVE_USE: correct slot ranks first but dense
  softmax blends unrelated values.
- Stage B forecast is accepted on the frozen repaired reader.
- F03 is eligible for external-review authorization.

## Claims not supported

- That `cosine_softmax_v1` is a selective reader on this pin
- That normalized cosine geometry erases historical KeyGeometry-v1 FAIL
- That `P_sep` was needed or activated
- That E was trained, or that a learned writer exists
- POM causal continuity or confirmatory evidence
- Execution or implementation of P-F03

## Whether F03 is now eligible

**Yes, for external-review authorization only.** F02-R01 status is PASS with
frozen `gated_residual` + `cosine_top1_v1` on pinned Qwen3-0.6B.

**Do not implement P-F03. Do not train E. Do not activate P_sep.**

## Quality gates

| Command | Exit | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 128 files already formatted |
| `uv run mypy src` | 0 | 73 source files, no issues |
| `uv run pytest -q` | 0 | 102 passed |
| `uv run python -m pom_resa_full qualify-address-repair --config configs/resa_full/frozen_reader_qwen06b_repair01.yaml --out artifacts/resa_full/F02_repair_addressability_001` | 1* | summary `status=PASS`; selected `cosine_top1_v1` |

\*Process exit 1 was `ResourceLedger` `JSONDecodeError` on a truncated prior
F02 Qwen ledger entry after scientific artifacts were already written. The
ledger was reconstructed from the intact F00–F02 tiny entries, F02 Qwen
`summary.json` measurements, and this run. Qwen was not re-qualified.

## Artifact manifest (F02-R01)

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `docs/resa_full/DR-2026-08-29-RESA-FULL-004_Deterministic_Addressability_Repair.md` | 12157 | `fa9b31724950ac6df7620fe5425633cc177ebcbde94c9153aa462e574e8fa7d8` |
| `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` | 2805 | `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3` |
| `artifacts/resa_full/F02_repair_addressability_001/summary.json` | 15308 | `2bc05074f31e37fc4fac04830a920ec500b76a00ed5cd73c785c975ce46589a1` |
| `artifacts/resa_full/F02_repair_addressability_001/true_single_o1.json` | 60986 | `c949d24668298a44aa8ea1b0cbbf7b3e63427f4050b721f0669aa7798539882b` |
| `artifacts/resa_full/F02_repair_addressability_001/o2_telemetry.json` | 262654 | `2e8c12a5a1e92420bbe52e0d5310e34e202e04dd6fe0b140e1734530170c6d13` |
| `artifacts/resa_full/F02_repair_addressability_001/oracle_selectivity.csv` | 12153 | `bc7e407aabd4126aeca907e700e3969cc40efc56be2c41baa7521a0606567471` |
| `artifacts/resa_full/F02_repair_addressability_001/slot_swap_matrix.csv` | 17624 | `af13ac3af0ccc853f604dbc2d5501454842ab9aa763694a2a0028302efe72901` |
| `artifacts/resa_full/F02_repair_addressability_001/normalized_address_geometry.json` | 4147 | `892c29060bf2589a257e6f90cf3dd7f0c6cfb9320e2c4f7c505cf876f3790cf8` |
| `artifacts/resa_full/F02_repair_addressability_001/historical_key_geometry_ref.json` | 246 | `81c1ad23a46bcee1790a5882c4bec4c7dd2fb095dc393d4c358ea1636aea3f55` |
| `artifacts/resa_full/F02_repair_addressability_001/invariants.json` | 1517 | `86bbafe1ee6999a7ebe43b90dfdf1d989ea07948f7e6b9b55d52f04cf2457d49` |
| `artifacts/resa_full/F02_repair_addressability_001/quality_gates.txt` | 535 | `548429fc6fa263577d149abb222b01add90326ebf1155c4c06741b1cbd83a530` |
| `artifacts/resa_full/F02_repair_addressability_001/command_log.json` | 883 | `97db3fd31eed0e226d01dea14747d642fb6f9dcbcc31e9d1fcc122c7ea66e896` |
| `artifacts/resa_full/F02_repair_addressability_001/manifest.json` | 4605 | `4a600809171625d822a85cc8bd6ff21463845a086e7b0dfcfd1176007d9d7798` |
| `docs/resa_full/RESA_FULL_RESOURCE_FORECAST.md` | 1972 | `e1d2392754b295ba7c571957a3df77247c8e30314754e82692c77c9c4d28bf0c` |
| `artifacts/resa_full/resource_ledger.json` | 2977 | `242410ef355de96c7aba05560ed42addbb5d7dfd33cd11fa82bfd3fa23574408` |
| `artifacts/resa_full/F02_qwen06b/summary.json` (unchanged) | 5776 | `da2621c261ee3847ee2329fe5c2369decf5675462f65ab99ec46326c00fccd1a` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/summary.json` (unchanged) | 27273 | `e1380c48693dd96fe8112872b0c050b93b2cefaa0600561225664f1fbd05b3cc` |
| `artifacts/resa_full/F02_diag_qwen_addressability_002/summary.json` (unchanged) | 68865 | `9142a1ece9e1a76a97572de6e58042f7027edbf01efdf627e46a97f1fa751df7` |
| `artifacts/resa_full/F02/summary.json` (unchanged) | 5383 | `a87b79acad8914aaabd8ff50e360513f1e933e611743314a03bba68d3478ac75` |

## Deviations / decisions

- Deviation: `artifacts/resa_full/resource_ledger.json` contained a truncated
  F02 Qwen entry (invalid JSON) that crashed post-qualification ledger append.
- Why required: scientific artifacts were already written with `status=PASS`;
  re-running Qwen was unnecessary. The ledger was reconstructed from prior
  intact entries plus F02 Qwen `summary.json` measurements plus this run.
- Scientific impact: none on O1/O2/restore/classification.
- Decision-record ID: `DR-2026-08-29-RESA-FULL-004`.

## Gate decision

- Work-package acceptance: **PASS**
- Evidence: `cosine_top1_v1` SELECTIVE_PASS; fresh-process restore; complete
  telemetry/state census; accepted Stage B forecast; quality gates pass;
  historical F02/D01/D02 unchanged; `P_sep` off; E not trained.
- What this does **not** establish: no learned writer; no confirmatory POM
  evidence; normalized geometry does not rewrite KeyGeometry-v1 FAIL.

## Next-step readiness

- Ready for next work package: yes, pending external-review authorization
- Authorized next work package, if yes: P-F03 (not executed here)
- Blocking items: none for F02-R01
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON

```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F02-R01",
  "status": "PASS",
  "starting_commit": "a99173577eda70c134688bca4e743a18ad85148d",
  "implementation_or_evidence_commit": "801d296ac51ead9474c10ea02b1d849735a6be82",
  "working_tree_clean": true,
  "model": "Qwen/Qwen3-0.6B",
  "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
  "device": "mps",
  "dtype": "float16",
  "classifications": {
    "cosine_softmax_v1": "NONSELECTIVE_USE",
    "cosine_top1_v1": "SELECTIVE_PASS"
  },
  "selected_interface": "gated_residual",
  "selected_address_mode": "cosine_top1_v1",
  "restore_logits_max_abs": 0.0,
  "key_norm_dominance_disappears": true,
  "historical_raw_keygeometry_fail_preserved": true,
  "p_sep_enabled": false,
  "writer_trained": false,
  "f03_executed": false,
  "f03_eligible_for_external_review_authorization": true,
  "state_bytes": {"E": 65600, "S": 0, "F": 0, "R_state": 0, "total": 65600},
  "resource_delta": {"accelerator_hours": 0.011279184872777882, "rental_usd": 0.0},
  "first_failing_dependency": "",
  "blockers": []
}
```
