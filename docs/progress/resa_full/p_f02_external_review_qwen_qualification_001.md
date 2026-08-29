# P-F02 external-review qualification 001 (Qwen3-0.6B)

Status: FAIL  
Date/time and timezone: 2026-08-29T10:54:00-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: exploratory engineering  
Work package: F02 (narrow post-F02 correction; not P-F03)

## Discovery

External review of F02 found that SELECTIVE_PASS was obtained on the F01 tiny
randomly initialized GPT-2 chassis. That is insufficient to unlock F03 because
Roadmap v0.1.0 defines the default development backbone as initially
Qwen3-0.6B-class; F01 kept the 0.6B pin for later reader/training packages;
the RESA specification treats the reader interface, injection location,
gating, oracle payload rule, and selected decoder representations as part of
the scientific mechanism; and F03 requires P-F02 PASS with a frozen reader.

This correction re-ran the prospectively sealed F02 oracle protocol on the
pinned development backbone without changing thresholds or payload semantics.

## Original F02 commits (unchanged)

These remain the valid historical F02 implementation and report. They were not
rewritten, amended, squashed, or replaced. Tiny-GPT2 F02 artifacts under
`artifacts/resa_full/F02/` were not modified.

- Implementation/evidence: `904fc9174f92835929477383d6410a52ca736495`
  (`feat(resa-full): qualify selective memory reader and telemetry`)
- Milestone report: `4468ca902e1a6ff77faac0ac9fb294306e7a599d`
  (`docs(P-F02): record milestone report`)

Tiny-GPT2 result (historical engineering-canary only):

- Backbone: `tiny-gpt2-chassis` / `local-untrained`, CPU float32, 3792 frozen params
- Frozen interface: `gated_residual` SELECTIVE_PASS (O1 lift 2.8829; O2 intact 8/8)
- `cross_attention` NONSELECTIVE_USE; `kv_prefix` INJECTION_FAILURE
- Why it remains canary-only: the scientific reader is the interface **plus**
  the selected decoder representations. A 16-dim untrained GPT-2 last-hidden
  tap is not the Qwen3-0.6B last-hidden tap required by the roadmap pin.

Committed tiny F02 `summary.json` SHA-256 remains
`a87b79acad8914aaabd8ff50e360513f1e933e611743314a03bba68d3478ac75`.
Sealed tiny config `configs/resa_full/frozen_reader.yaml` SHA-256 remains
`f949c8b61de610ac567117c2595f91ca34b6857dd918ee840bd9f6054cfaec6d`
(`selected_interface: gated_residual` preserved as historical freeze only).

## Correction implementation/evidence commit

- `da12c5dfe772964e864ba14898a551b2637cb640`
  (`exp(resa-full): record Qwen3-0.6B F02 reader INJECTION_FAILURE`)

This is an audit/evidence commit, not a successful reader freeze.

## Exact Qwen substrate

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` |
| Revision | `c1899de289a04d12100db370d81485cdf75e47ca` |
| License | Apache-2.0 |
| Device / dtype | MPS / float16 |
| Hidden size | 1024 |
| Layers / heads | 28 / 16 |
| Vocab | 151936 |
| Frozen parameters | 596049920 |
| Trainable parameters | 0 |
| `use_cache` | false |
| Identity checksum | `9033ed4cb355c20d8af2c3eb5f1b6d84e9bfe60538260de427f2bc3892872a0c` |
| Config | `configs/resa_full/frozen_reader_qwen06b.yaml` SHA-256 `9f104c69ba0738f10292e9c439e16ae1e81f663123aba904967964056c0a1146` |
| Seed | 0 |

Sealed protocol copied unchanged from F02: candidates
`gated_residual`, `cross_attention`, `kv_prefix`; injection layer `-1`;
gating `fixed_one`; gate `1.0`; softmax temperature `0.1`; reader `n_heads` 2;
`value_scale` 50.0; EncodeKey = frozen last hidden; EncodeValue = unit unembed;
O1/O2/slot-swap/control thresholds unchanged. `selected_interface` remains
`null` (no Qwen interface was frozen).

## Interface classifications

Do not inherit `gated_residual` from tiny GPT-2.

| Interface | Classification | O1 passed | Intact acc | Permuted | Erased | Random | Wrong-donor | Swap OK |
|---|---|---|---:|---:|---:|---:|---:|---|
| `gated_residual` | INJECTION_FAILURE | no | 0.125 | 0.125 | 0.000 | 0.000 | 0.125 | false |
| `cross_attention` | INJECTION_FAILURE | no | 0.250 | 0.125 | 0.000 | 0.000 | 0.125 | false |
| `kv_prefix` | INJECTION_FAILURE | no | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | false |

No authorized interface reached SELECTIVE_PASS or NONSELECTIVE_USE. First
failing gate for every candidate is O1.

## O1 injection sensitivity

Cue 0 / answer token 24. Force-no-memory ID `force-no-memory:185e458146c801e6`
(deterministic).

| Interface | With-mem pred | No-mem pred | With-mem logp(target) | No-mem logp(target) | Lift (nats) |
|---|---:|---:|---:|---:|---:|
| `gated_residual` | 30 | 9 | -39.9883 | -11.0135 | -28.9748 |
| `cross_attention` | 30 | 9 | -39.9883 | -11.0135 | -28.9748 |
| `kv_prefix` | 8 | 9 | -14.7688 | -11.0135 | -3.7552 |

Sealed O1 requires argmax = target and lift ≥ 0.25. All three fail. Injection
**lowers** target logprob relative to force-no-memory.

## O2 selectivity (8 simultaneous nonce bindings)

Full cue×answer matrices: `artifacts/resa_full/F02_qwen06b/oracle_selectivity.csv`.

Intact `gated_residual` (target → predicted): 24→30, 25→30, 26→30, 27→30,
28→30, 29→30, 30→30 (only hit), 31→30. Predicted token 30 is answer slot 6.
Target logprobs collapse near float16 floor except that one hit
(`logprob_pred ≈ 0`).

Intact `cross_attention`: hits on slots 2 and 6 only (acc 0.25); remaining
probes collapse toward tokens 26 or 30.

Intact `kv_prefix`: 0/8.

Controls stay at or below the sealed `control_max_accuracy` 0.375 but this is
moot: O1 already classifies INJECTION_FAILURE.

## Single-slot donor / sham / collateral

Full matrix: `artifacts/resa_full/F02_qwen06b/slot_swap_matrix.csv`.

`swap_ok` is false for every interface. Donor substitution does not produce a
localized target-answer transfer with unrelated argmax held. Sham does not
recover intact retrieval because intact retrieval itself is not selective.

## Fresh-process restore

Canonical oracle E restored in a child process that received only the pinned
static Qwen3-0.6B revision, current input ids, and serialized canonical state.
No `backbone.pt` weight dump was passed; the worker loaded the HF pin.
`use_cache=False`; worker `hidden_carriers` `[]`.

| Field | Value |
|---|---|
| Parent pid | 10661 |
| Worker pid | 10686 |
| State hash | `7a0ea5c2d535969c3ef47f9d2ba3b6f853cd1bb53ee8ac60e5edf3a7307fe378` |
| Logits max abs | 0.0 (atol 1e-5) |
| Restore interface (autopsy, not frozen) | `gated_residual` |
| Pretrained static model | true |

Restore of the **failing** reader path is numerically exact. Restore does not
rescue SELECTIVE_PASS.

## KeyGeometry-v1 (Qwen last-hidden tap)

Tiny-GPT2 geometry was not reused.

| Metric | Value | Sealed threshold |
|---|---:|---|
| Tap | `last_hidden` | `last_hidden` |
| Mean cosine distinct | 0.9593 | fail if > 0.85 |
| Min / max distinct | 0.9189 / 0.9888 | — |
| Mean cosine paraphrase (`repeat_token`) | 0.9999 | — |
| Paraphrase − distinct | 0.0406 | fail if < 0.05 |
| `geometry_failure` | true | — |
| `p_sep_enabled` | false | not activated |

Distinct nonce last-hiddens are nearly collinear on Qwen3-0.6B (single-token
cues 8–15). Pattern-separation was **not** implemented: F02 authorizes P_sep
only conditionally, and this correction forbids activating it here. No writer
work.

## Canonical state census (oracle E)

- Schema 0.1; E present; S/F/R_state absent
- E logical / serialized bytes: 65600 / 65896 (8 × 1024 float32 keys and values + occupancy/strength)
- Total logical / serialized: 65600 / 67002 (JSON 1106 + safetensors 65896)
- Hidden-carrier scan: PASS; undeclared `[]`
- Parent hash genesis `0000…0000`

## Invariants re-checked

| Invariant | Result |
|---|---|
| Backbone frozen | PASS (0 trainable / 596049920 frozen) |
| `use_cache=False` | PASS |
| No `past_key_values` across boundary | PASS |
| Canonical E census | PASS |
| Hidden-carrier scan | PASS |
| `force_no_memory` | PASS (NONE / zero injection; O1 no-mem arm) |
| Deterministic intervention IDs | PASS |
| Confirmatory fixture firewall | PASS (dev oracle fixture; 82-pass suite) |
| Future-probe firewall | PASS (prior F00 tests remain) |
| Tiny F02 artifacts unchanged | PASS |
| P_sep disabled | PASS |
| Writer / P-F03 | not implemented |

## Resource forecast

Stage B is **not** accepted.

| Quantity | Value |
|---|---|
| Qwen F02 wall | 46.824627 s |
| Qwen F02 accelerator time | 46.824627 s (MPS-bound wall) |
| Qwen F02 reader throughput | 23.6074 examples/s (8 timed probes) |
| Qwen F02 MPS alloc API | 8.62 MiB after decoder release (undercount) |
| F00 Qwen sidecar peak | 1168.64 MiB (binding memory proxy) |
| F00 sidecar throughput | 16.2423 examples/s; 1039.51 tok/s |
| Writer-training throughput | estimate only, until an F03 microbenchmark |
| Stage B 80k-example estimate at F00 sidecar rate | 1.368 h / $0.00 local |
| Charged this run | $0.00 |
| Cumulative rental | $0.00 |
| Stage A remaining | $25 |

`docs/resa_full/RESA_FULL_RESOURCE_FORECAST.md` SHA-256
`f230517acc9db1f838a7fdfe3bebebaff177dbdb7e23acc2f26e903ef9f601a4`.

## First failing dependency

Qwen last-hidden oracle injection under the **sealed** EncodeValue rule
(`value_scale=50` × unit unembedding row added at the last-hidden residual /
cross-attn / prefix). On MPS float16 this saturates the next-token distribution
(O1 lift −28.97 nats for residual/cross-attn; intact argmax collapses). That
is INJECTION_FAILURE, not a classification-threshold miss.

Parallel geometry finding: distinct-nonce keys at the Qwen last-hidden tap
have mean cosine 0.959, above the sealed 0.85 geometry-failure line, so
content addressing is not operating in a separated key space.

Do not retune `value_scale`, temperature, or thresholds post hoc. Do not add a
fourth interface. Do not train E.

## Claims supported

- Tiny-GPT2 F02 SELECTIVE_PASS is real engineering-canary evidence on that
  decoder only.
- The sealed F02 protocol is executable on `Qwen/Qwen3-0.6B` @
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- All three authorized 0-parameter interfaces are INJECTION_FAILURE on that
  backbone with the sealed payload/thresholds.
- Canonical oracle E + pinned static Qwen + current input restore with logits
  max abs 0.0 in a fresh process.
- Telemetry, force-no-memory, sanitation, and fixture firewalls hold.
- KeyGeometry-v1 fails on the Qwen last-hidden tap; P_sep remains off.
- Stage A spend remains $0.

## Claims not supported

- Qwen3-0.6B oracle SELECTIVE_PASS
- A frozen Qwen reader interface, layer, or gating choice for F03
- Inheritance of tiny-GPT2 `gated_residual` as the development-backbone reader
- Stage B acceptance
- P-F03 eligibility or any trained episodic writer
- POM causal continuity or confirmatory evidence
- That geometry failure by itself licenses P_sep on this correction

## Whether F03 is now eligible

**No.** Correction status is FAIL. F03 may not become eligible for external
review authorization until at least one authorized interface SELECTIVE_PASSes
on this pinned Qwen3-0.6B reader path under the sealed protocol, with restore,
telemetry, and an accepted Stage B forecast.

**Do not implement P-F03. Do not train E.**

## Quality gates

| Command | Exit | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 109 files already formatted |
| `uv run mypy src` | 0 | 66 source files, no issues |
| `uv run pytest -q` | 0 | 82 passed |
| `uv run python -m pom_resa_full qualify-reader --config configs/resa_full/frozen_reader_qwen06b.yaml --out artifacts/resa_full/F02_qwen06b` | 1 | FAIL; all INJECTION_FAILURE |

## Artifact manifest (Qwen correction)

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `configs/resa_full/frozen_reader_qwen06b.yaml` | 2815 | `9f104c69ba0738f10292e9c439e16ae1e81f663123aba904967964056c0a1146` |
| `artifacts/resa_full/F02_qwen06b/oracle_selectivity.csv` | 13602 | `76230af005c67ee01036b5e44882e0fcd4001137829d8c1cde5923e0aee75d87` |
| `artifacts/resa_full/F02_qwen06b/slot_swap_matrix.csv` | 21238 | `aaa6010415376acd4b10caaee4b5c478a56dffca4bc1a9a663cb6fd68c9f1f30` |
| `artifacts/resa_full/F02_qwen06b/key_geometry.json` | 1281 | `25033fa502285291db70995f5d1668c5c899c5d6ca6bbdb82bb6240e6dde1c36` |
| `artifacts/resa_full/F02_qwen06b/summary.json` | 5776 | `da2621c261ee3847ee2329fe5c2369decf5675462f65ab99ec46326c00fccd1a` |
| `artifacts/resa_full/F02_qwen06b/quality_gates.txt` | 186 | `9dcfafcb42d070db563998f73ab0da75e6a08825241e870ffd6706b6be969fd5` |
| `artifacts/resa_full/F02_qwen06b/command_log.json` | 682 | `6aefe1cd6bb47a3058f2a8a3195fb43ccc8220e8ae9c5dc50591a8cc76816333` |
| `artifacts/resa_full/F02_qwen06b/manifest.json` | 2354 | `2b5b98a52e54d7539ca39eda3477783c12d65c4f3bfacd9348adeb8c8de17e80` |
| `docs/resa_full/RESA_FULL_RESOURCE_FORECAST.md` | 1582 | `f230517acc9db1f838a7fdfe3bebebaff177dbdb7e23acc2f26e903ef9f601a4` |
| `artifacts/resa_full/resource_ledger.json` | 2097 | `1fdeb51cebaa8a448beb97d1d7d5cde69d2c58e568f063afc128bb6e75a833ff` |

## Paste-ready verification JSON

```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F02",
  "correction": "qwen3-0.6b-external-review-qualification-001",
  "status": "FAIL",
  "starting_commit": "4468ca902e1a6ff77faac0ac9fb294306e7a599d",
  "original_f02_implementation_commit": "904fc9174f92835929477383d6410a52ca736495",
  "implementation_or_evidence_commit": "da12c5dfe772964e864ba14898a551b2637cb640",
  "working_tree_clean": true,
  "model": "Qwen/Qwen3-0.6B",
  "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
  "device": "mps",
  "dtype": "float16",
  "classifications": {
    "gated_residual": "INJECTION_FAILURE",
    "cross_attention": "INJECTION_FAILURE",
    "kv_prefix": "INJECTION_FAILURE"
  },
  "selected_interface": null,
  "restore_logits_max_abs": 0.0,
  "geometry_failure": true,
  "p_sep_enabled": false,
  "state_bytes": {"E": 65600, "S": 0, "F": 0, "R_state": 0, "total": 65600},
  "resource_delta": {"accelerator_hours": 0.013006840798610836, "rental_usd": 0.0},
  "first_failing_dependency": "Qwen last-hidden oracle injection (sealed EncodeValue) INJECTION_FAILURE",
  "f03_eligible": false,
  "blockers": ["no Qwen SELECTIVE_PASS under sealed F02 protocol"]
}
```
