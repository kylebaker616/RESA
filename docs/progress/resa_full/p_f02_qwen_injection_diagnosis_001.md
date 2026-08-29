# P-F02 Qwen injection diagnosis 001 (F02-D01)

Status: DIAGNOSTIC (sealed F02 Qwen FAIL preserved; SELECTIVE_PASS not claimed)  
Date/time and timezone: 2026-08-29T11:19:33-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: exploratory engineering  
Work package: F02-D01 (development-only autopsy; not P-F03)

This record does **not** change F02 status, freeze a reader, retune `value_scale`,
activate `P_sep`, authorize writer training, or claim SELECTIVE_PASS.

## Discovery

The sealed Qwen3-0.6B F02 qualification is a valid `INJECTION_FAILURE`: correctly
structured oracle memory **decreased** target log-probability under the frozen
protocol (`value_scale=50`, MPS float16). Roadmap v0.1.0 §10 requires
reader/interface/backbone diagnosis before any writer training.

D01 autopsies that failure on the same pin without reopening the FAIL record.

## Inputs and provenance

- `POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` SHA-256: `ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31`
- `POM_Memory_Lifecycle_Benchmark_v0.1.2` SHA-256: `575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041`
- `POM_MoNe_POM_Qualification_Protocol_v0.1` SHA-256: `b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146`
- `POM_Core_Continuity_Architecture_v0.3.1` SHA-256: `4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5`
- `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0` SHA-256: `03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e`
- `DR-2026-08-28-RESA-FULL-001` SHA-256: `2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06`
- `DR-2026-08-29-RESA-FULL-002` SHA-256: `53c9b6699e9fcfbcaeadb595963d27078aa4bddce4c99b1f912ba132347d0585`
- Prior reports: `docs/progress/resa_full/p_f02_report.md`; `docs/progress/resa_full/p_f02_external_review_qwen_qualification_001.md`
- Config: `configs/resa_full/frozen_reader_qwen06b.yaml` SHA-256 `9f104c69ba0738f10292e9c439e16ae1e81f663123aba904967964056c0a1146` (`selected_interface` remains `null`)
- Fixture: `data/resa_full/dev/oracle_bindings.json` (development partition only). Canonical confirmatory fixtures and engineering-holdout results were not inspected.

## Sealed F02 Qwen FAIL (not reopened)

| Item | Value |
|---|---|
| Evidence commit | `da12c5dfe772964e864ba14898a551b2637cb640` |
| Qualification report | `docs/progress/resa_full/p_f02_external_review_qwen_qualification_001.md` |
| Artifacts | `artifacts/resa_full/F02_qwen06b/` (not overwritten; `summary.json` SHA-256 `da2621c261ee3847ee2329fe5c2369decf5675462f65ab99ec46326c00fccd1a`) |
| Status | FAIL; all three interfaces `INJECTION_FAILURE` |
| Sealed `value_scale` | 50.0 |
| Device / dtype | MPS / float16 |
| Model | `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` |
| O1 (`gated_residual`) | pred 30 vs no-mem 9; lift −28.9748 nats |
| KeyGeometry | FAIL; mean distinct cosine ~0.959; `P_sep` off |

Tiny-GPT2 F02 SELECTIVE_PASS remains historical canary evidence only
(`904fc9174f92835929477383d6410a52ca736495`; `artifacts/resa_full/F02/summary.json`
SHA-256 `a87b79acad8914aaabd8ff50e360513f1e933e611743314a03bba68d3478ac75`).

D01 starting commit: `34cef9ad20ec134ccc85e4c745321f3edd3eca81`.  
D01 evidence commit: `dafd842b85dc5489532f6960618ba4013188c938`.

## Exact substrate (D01)

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` |
| Revision | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Device / dtype (primary) | MPS / float16 |
| Hidden / vocab | 1024 / 151936 |
| Frozen / trainable | 596049920 / 0 |
| O1 target | cue token 8 → answer token 24 |
| Scale grid (sealed in DR-002 **before** execution) | `0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0` |
| Wall | 31.648737 s |
| Diagnostic artifacts | `artifacts/resa_full/F02_diag_qwen_injection_001/` |

## 1. Injection-path map

Measured last-hidden tap: shape `[1, 1, 1024]`, dtype `float16`. Native logits
`[1, 1, 151936]`, dtype `float16`. `use_cache=False`. `past_key_values=null`.

```
input_ids [1, T] int64
  -> embed_tokens [1, T, 1024] float16
  -> 28 Qwen3 decoder blocks
  -> RMSNorm model.norm                         # FINAL NORM
  -> last_hidden_state h [1, T, 1024] float16   # FrozenDecoder.forward tap
  -> lm_head Linear(1024 -> 151936, bias=False, tied to embed_tokens)
  -> logits [1, T, 151936] float16
```

| Interface | Query | Where V enters | vs final RMSNorm | Extra block/norm after injection | lm_head applied to |
|---|---|---|---|---|---|
| `gated_residual` | `h[:, -1, :]` post-RMSNorm | last-token residual `h <- h + g * mix(V)` (`g=1`, identity projections) | after | no / no | injected last-hidden |
| `cross_attention` | `h[:, -1:, :]` post-RMSNorm | identity multi-head attn over occupied V, then residual add | after | no / no | injected last-hidden |
| `kv_prefix` | none at last-hidden; V rows become prefix `inputs_embeds` | `cat(V_occupied, token_embeds)` then full re-forward | before all 28 layers and RMSNorm | yes / yes (`model.norm` on re-forward) | re-forward logits with prefix positions dropped |

`mix(V)` is `content_addressed_mix`: softmax over **all occupied slots** of the
intact 8-slot oracle bank (`softmax_temperature=0.1`), not identity copy of the
bound value. Algebra canary below bypasses that mix.

## 2. Direct output-space algebra canary

One O1 target (answer token 24). Frozen Qwen hidden `h` and exact oracle `V`
(`value_scale=50` × L2-normalized unembedding row). `lm_head` applied to `h`,
`h+V`, `h-V` with **no** extra transformer block.

| Quantity | Value |
|---|---|
| `h` L2 / RMS / dtype | 84.8888 / 2.6528 / float16 |
| `V` L2 / RMS / dtype | 49.9998 / 1.5625 / float16 |
| Unit-unembed L2 | 1.0000 (float32 encode) |
| Unembedding-row norm (`W_24`) | 0.82359 |
| `dot(W_target, h)` | 1.9868 |
| `dot(W_target, V)` | 41.1793 |
| cosine(`h`, `V`) | 0.02843 |
| Target logit Δ (`h+V` − `h`) | +41.1699 |

| Variant | Target logit | Target logprob | Argmax | Finite / NaN / Inf / saturated |
|---|---:|---:|---:|---|
| `h` | 1.9863 | −11.0135 | 9 | true / false / false / false |
| `h+V` | 43.1563 | −3.10e−5 | **24** | true / false / false / false |
| `h−V` | −39.1875 | −57.3856 | 85926 | true / false / false / false |

Competing logit changes (`h` → `h+V`), selected:

| Token | Decode | logit `h` | logit `h+V` |
|---:|---|---:|---:|
| 24 | `9` (target) | 1.99 | 43.16 |
| 23 | `8` | 3.39 | 32.56 |
| 9 | `*` (no-mem argmax) | 8.70 | 15.23 |
| 353 | — | 8.38 | 13.63 |
| 3988 | — | 7.73 | 7.28 |

Algebra direction call: `A_REJECTED_direction_increases_target_logit`.

Distinction required by D01:

- **A. oracle value direction itself is wrong:** **rejected**. Identity add of `V`
  in post-RMSNorm last-hidden space raises the target logit by +41.17, drives
  argmax to 24, and raises target logprob from −11.01 to ~0.
- **B. direction is correct in output space but the implemented interface
  corrupts it before `lm_head`:** **accepted as the measured O1 mechanism**.
  Sealed `gated_residual` O1 at the same scale does **not** reproduce `h+V`
  (pred 30, lift −28.9748). Therefore `mix(V)` is not the bound `V`.

This canary does **not** change the sealed F02 classification.

## 3. Scale-response diagnostic (O1 only, `gated_residual`)

Grid written in DR-002 before execution; no values inserted after viewing
results. Scale 50 is a diagnostic replicate of sealed F02, not a replacement
FAIL record. Algebra columns are identity `h+V` at that scale; O1 columns are
the implemented 8-slot content-addressed reader.

| Scale | O1 lift (nats) | O1 with-mem pred | Algebra Δ logit | Algebra `h+V` argmax | Hidden L2 `h+V` | Max abs logit `h+V` | NaN/Inf/sat |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.01 | +0.0013 | 9 | +0.0059 | 9 | 84.89 | 11.09 | no |
| 0.05 | +0.0078 | 9 | +0.0410 | 9 | 84.89 | 11.10 | no |
| 0.1 | +0.0148 | 9 | +0.0820 | 9 | 84.89 | 11.11 | no |
| 0.5 | +0.0751 | 9 | +0.4121 | 9 | 84.90 | 11.16 | no |
| 1.0 | +0.1486 | 9 | +0.8242 | 9 | 84.93 | 11.22 | no |
| 2.0 | +0.2943 | 9 | +1.6484 | 9 | 84.97 | 11.34 | no |
| 5.0 | +0.6707 | 9 | +4.1191 | 9 | 85.18 | 11.70 | no |
| 10.0 | +0.9114 | 9 | +8.2324 | **24** | 85.76 | 12.31 | no |
| 25.0 | −8.9090 | **30** | +20.5918 | **24** | 89.17 | 22.58 | no |
| 50.0 | −28.9748 | **30** | +41.1699 | **24** | 99.74 | 43.16 | no |

O1 never produced argmax 24 on this grid. Algebra first produces argmax 24 at
scale 10. O1 lift is positive and increasing through scale 10, then reverses
sign at 25 and 50, collapsing to token 30 — the same sealed F02 attractor.

This grid cannot become the frozen F02 configuration without a later reviewed
qualification step.

## 4. Precision diagnostic

Sealed O1 canary (`gated_residual`, `value_scale=50`). No silent CPU fallback.

| Arm | Status | CPU fallback | Lift (nats) | With-mem pred | No-mem pred |
|---|---|---|---:|---:|---:|
| MPS float16 | RAN | false | −28.9748 | 30 | 9 |
| CPU float32 | RAN | false | −28.9789 | 30 | 9 |
| MPS float32 | RAN | false | −28.9789 | 30 | 9 |

Sign and magnitude of the memory effect do **not** change across these
precisions.

## 5. Tokenizer / fixture audit

Cue IDs 8–15 and answer IDs 24–31. All round-trip identity. None are
special/reserved/control/byte-like/empty/whitespace.

| ID | Decode | Labels | Round-trip |
|---:|---|---|---|
| 8 | `)` | ordinary | true |
| 9 | `*` | ordinary | true |
| 10 | `+` | ordinary | true |
| 11 | `,` | ordinary | true |
| 12 | `-` | ordinary | true |
| 13 | `.` | ordinary | true |
| 14 | `/` | ordinary | true |
| 15 | `0` | ordinary | true |
| 24 | `9` | ordinary | true |
| 25 | `:` | ordinary | true |
| 26 | `;` | ordinary | true |
| 27 | `<` | ordinary | true |
| 28 | `=` | ordinary | true |
| 29 | `>` | ordinary | true |
| 30 | `?` | ordinary | true |
| 31 | `@` | ordinary | true |

Tokenizer special IDs: `151643` `<|endoftext|>` (pad), `151644` `<|im_start|>`,
`151645` `<|im_end|>` (eos), `151646`–`151656` object/box/quad/vision pads.
`bos_token_id` / `unk_token_id` null. Cue/answer IDs are disjoint from specials.

Printable nonce strings were constructed and encoded for lengths only. **Not
used for qualification.**

| String | n tokens |
|---|---:|
| `resa-d01-nonce-00` … `resa-d01-nonce-07` | 9 each |

Current KeyGeometry / O1 results may be specific to the toy raw-token fixture
(single punctuation/digit IDs). That is a warning, not a new qualification.

## 6. Geometry interpretation

Existing KeyGeometry FAIL is preserved: mean distinct cosine ~0.959
(`artifacts/resa_full/F02_qwen06b/key_geometry.json` SHA-256
`25033fa502285291db70995f5d1668c5c899c5d6ca6bbdb82bb6240e6dde1c36`).

`P_sep` was **not** activated in D01 (`p_sep_enabled: false`).

`P_sep` addresses key/address geometry. It **cannot** be accepted as the
explanation for O1 value-injection failure, and is **not** authorized here,
until basic O1 injection of the bound value works. Algebra shows that identity
injection of that value already works in output space; the sealed O1 path still
does not deliver that value. Geometry remains a parallel FAIL, not an F03
license.

## 7. Invariants

| Invariant | Result |
|---|---|
| Frozen Qwen backbone | PASS (0 trainable / 596049920 frozen) |
| `use_cache=False` | PASS |
| No persistent `past_key_values` | PASS |
| No hidden carrier | PASS (`[]`) |
| Confirmatory firewall | PASS (dev oracle only; confirmatory not opened) |
| Future-probe / holdout firewall | PASS (engineering holdout not opened) |
| Sealed F02 Qwen artifacts unchanged | PASS |
| `P_sep` off | PASS |
| S / F / Cpsi / E training / admission / retention | off; writer not trained |
| Sanitation | PASS |

## Localized cause (from measured facts)

Most likely localized cause: **the sealed reader mix is not identity injection
of the bound oracle `V`**. Direct `lm_head(h+V)` recovers the target; the
implemented `gated_residual` O1 path, which residual-adds a content-addressed
mix over the intact 8-slot bank, does not. Post-RMSNorm residual location and
`lm_head` are capable. Payload direction is correct. Dtype is not the polarity
source. High sealed scale amplifies the mixed payload until O1 collapses to
token 30 (`?`), matching the preserved F02 FAIL.

## Possible conclusions (explicitly separated)

| Label | Verdict |
|---|---|
| `PAYLOAD_DIRECTION_FAILURE` | **REJECTED.** `h+V` raises target logit +41.17 and yields argmax 24. |
| `INJECTION_LOCATION/NORM_FAILURE` | **PRIMARY, in the B sense.** Location after final RMSNorm is sufficient for identity `V`. Implemented `mix(V)` corrupts the payload before `lm_head`. Residual/cross-attn have no extra block/norm after add; `kv_prefix` does (not the algebra canary). |
| `SCALE_SATURATION` | **REJECTED as NaN/Inf/overflow.** All algebra and O1 grid rows finite. **Noted:** implemented O1 polarity reverses at scales 25 and 50 without saturating identity `h+V`. |
| `PRECISION_FAILURE` | **REJECTED.** MPS fp16, CPU fp32, and MPS fp32 share sign and ~−28.97 nats. |
| `FIXTURE/TOKENIZER_WARNING` | **PRESENT, not the algebra failure.** Cue/answer IDs are ordinary punctuation/digits; O1 collapse token 30 decodes to `?`. Toy raw-token fixture may be specific; nonces unused. |
| `MULTIPLE` | **OVERALL D01 BUCKET.** Primary mix-corruption plus scale-dependent O1 polarity reversal plus fixture warning. |
| `UNRESOLVED` | Mix weights `alpha` were not dumped; exact occupied-slot mixture is inferred from O1 ≠ `h+V`, not from a recorded attention vector. |

Overall D01 conclusion: **`MULTIPLE`**, with primary localization
**`INJECTION_LOCATION/NORM_FAILURE` (B)** and **`PAYLOAD_DIRECTION_FAILURE` rejected**.

## Claims supported

- Sealed F02 Qwen FAIL remains the valid qualification result.
- Identity oracle `V` is the correct output-space direction on this pin.
- Implemented O1 `gated_residual` does not apply that identity residual.
- Precision is not the source of the negative O1 lift.
- D01 did not inspect confirmatory or holdout data.

## Claims not supported

- SELECTIVE_PASS
- A new frozen F02 scale, dtype, fixture, or interface
- P-F03 eligibility or episodic writer training
- Activation of S, F, Cpsi, governance, admission, retention, or `P_sep`
- Reinterpretation of KeyGeometry FAIL as an accepted O1 explanation or as a
  license to implement `P_sep`

## Whether F03 is now eligible

**No.** F02 Qwen status remains FAIL. D01 does not authorize P-F03.

**Do not implement P-F03. Do not train E.**

## Quality gates

| Command | Exit | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 115 files already formatted |
| `uv run mypy src` | 0 | 68 source files, no issues |
| `uv run pytest -q` | 0 | 86 passed |
| `uv run python -m pom_resa_full diagnose-injection --config configs/resa_full/frozen_reader_qwen06b.yaml --out artifacts/resa_full/F02_diag_qwen_injection_001` | 0 | D01 ok; F02 status unchanged FAIL; `selective_pass_claimed=false` |

## Artifact manifest (D01)

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `docs/resa_full/DR-2026-08-29-RESA-FULL-002_Qwen_Reader_Injection_Diagnosis.md` | 4836 | `53c9b6699e9fcfbcaeadb595963d27078aa4bddce4c99b1f912ba132347d0585` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/summary.json` | 27273 | `e1380c48693dd96fe8112872b0c050b93b2cefaa0600561225664f1fbd05b3cc` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/injection_path.json` | 1679 | `37c180337680c84371f01c5914df4824bb9dc30ccdfc66376c461ff4faebb0ff` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/algebra_canary.json` | 5920 | `e786faec5f8894de93f9ce4332d587a6dee39b9520da6ff749a588a9b0d074f6` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/scale_response.json` | 8983 | `37c88a948d4924a0911fae5bd8167583af6f79260dc9be4ad4034a4f212fe3d7` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/precision.json` | 1760 | `973bb2a78d7f9407b719ef99397d4760ddad268de538424a34d4a12b693d542e` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/tokenizer_audit.json` | 6433 | `f4aa5c0d066d31f3ee66712ed4fa12d30cd31ca69eb7293489d7c405aaa2c12b` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/invariants.json` | 401 | `ade5e96bbba6a9e9888c35266026d66414e11fb188986532e8c196919c4754c7` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/quality_gates.txt` | 186 | `416ad94faa8832a4214f5e2c7b6da66c48e1fc6bbd9b6ff14ef4415d3e8e5e6e` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/command_log.json` | 763 | `21f8d35d3d028bc635c95d2ce29e634c34ed7ecab69ef109287c8f13ca5da30b` |
| `artifacts/resa_full/F02_diag_qwen_injection_001/manifest.json` | 3206 | `6dfcfa5d066488ead527812575b4c1cb63f72ce2e6043eb5b21ab822e09825e5` |
| `artifacts/resa_full/F02_qwen06b/summary.json` (unchanged) | 5776 | `da2621c261ee3847ee2329fe5c2369decf5675462f65ab99ec46326c00fccd1a` |
| `artifacts/resa_full/F02_qwen06b/key_geometry.json` (unchanged) | 1281 | `25033fa502285291db70995f5d1668c5c899c5d6ca6bbdb82bb6240e6dde1c36` |
| `artifacts/resa_full/F02/summary.json` (unchanged) | 5383 | `a87b79acad8914aaabd8ff50e360513f1e933e611743314a03bba68d3478ac75` |

## Paste-ready verification JSON

```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F02-D01",
  "diagnostic": "qwen-reader-injection-diagnosis-001",
  "status": "DIAGNOSTIC",
  "f02_qwen_status": "FAIL",
  "selective_pass_claimed": false,
  "starting_commit": "34cef9ad20ec134ccc85e4c745321f3edd3eca81",
  "implementation_or_evidence_commit": "dafd842b85dc5489532f6960618ba4013188c938",
  "sealed_f02_qwen_evidence_commit": "da12c5dfe772964e864ba14898a551b2637cb640",
  "working_tree_clean": true,
  "model": "Qwen/Qwen3-0.6B",
  "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
  "device": "mps",
  "dtype": "float16",
  "overall_conclusion": "MULTIPLE",
  "payload_direction_failure": false,
  "injection_location_norm_failure": true,
  "scale_saturation": false,
  "precision_failure": false,
  "fixture_tokenizer_warning": true,
  "p_sep_enabled": false,
  "f03_eligible": false,
  "blockers": ["sealed F02 Qwen INJECTION_FAILURE unchanged"]
}
```
