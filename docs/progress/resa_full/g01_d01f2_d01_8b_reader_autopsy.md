# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F2-D01
- Status: **PASS** as a development-only causal autopsy. Primary diagnostic localization **PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE**. Sealed G01-D01F2 result remains **8B_READER_INTERFACE_NOT_QUALIFIED**. Native 4096-d output-space algebra is valid (8/8). True single-memory native O1 is 8/8 at the existing gated-residual / lm_head-input site. The D01F2 tied PCA 4096→1024→4096 reconstruction is functionally destructive at lm_head (recon argmax target 1/8 at sealed EncodeValue scale 50; reconstructed single-memory O1 0/8 at every preregistered scale except 1/8 at 25 and 50). Correct-slot bypass and cosine_top1 address diagnostics were not reached on the existing PCA path. This package does **not** claim F02 `SELECTIVE_PASS`, does **not** train E, does **not** repair the reader, does **not** migrate RESA, does **not** train FEVG, does **not** install schema 0.3, does **not** open 61000, does **not** evaluate 63000, does **not** freeze C01, does **not** implement F12, does **not** activate F / learned F07 / P_sep. Two STATIC diagnostic alternatives were evaluated only because PCA was established destructive: ALT-A (full-vocab unembed SVD, no centering) remained destructive; ALT-B (last-layer MLP down_proj SVD) reconstructed functionally at sealed scale in this diagnostic only and is **not** a frozen reader. Serving semantics remain `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` and are a separate capability from raw-logit F02. Canonical `resa-full/g01-fevg-v1` remains `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. User-observed cumulative rental remains `$42.34`. New local accelerator-active hours `0.050336`. Charged USD not estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T10:20:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-feasibility` at `/workspace/pom/pom-resa-full`
- Starting commit: `d54774ef51f9dc18c3aaf9ff33942d72351b71d7` (`docs(G01-D01F2): record Qwen3-8B feasibility`)
- Implementation/evidence commit: `5d0311d32e8482ceee369294347e919325048144` (`experiment(resa-full): diagnose Qwen3-8B reader projection failure`)
- Historical D01F2 evidence commit: `edd1cb6719e91a9ac437afc1ebbe9822c3e66090`
- Historical D01F2 report commit: `d54774ef51f9dc18c3aaf9ff33942d72351b71d7`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): diagnose Qwen3-8B reader projection failure`
- Suggested report commit message: `docs(G01-D01F2-D01): record 8B reader autopsy`

## Inputs and provenance
Authoritative sources (frozen DOCX / registered files):
- `docs/POM_Core_Continuity_Architecture_v0.3.1.docx` SHA-256: 4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5 (authoritative)
- `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx` SHA-256: ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31 (authoritative)
- `docs/POM_Memory_Lifecycle_Benchmark_v0.1.2.md` SHA-256: 575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041 (authoritative)
- `docs/POM_MoNe_POM_Qualification_Protocol_v0.1.md` SHA-256: b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146 (authoritative)
- `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx` SHA-256: 03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e (authoritative)
- `docs/DR-2026-08-28-RESA-FULL-001_Integrated_Memory_Chassis_Track.md` SHA-256: 2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06 (authoritative)
- `docs/POM_RESA_Full_Milestone_Report_Template_v0.1.0.md` SHA-256: e49963e444e9e9ea42789edc6d9a84bec6729ad3b7683a8da6931c6a006ca342 (authoritative)
- `docs/POM_RESA_Full_Cursor_Implementation_Prompts_v0.1.0.md` SHA-256: d36aface14d50df60a4bfe81458111bc6845725ea8c66958781af9377d127f3a (authoritative)
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-010`; no new decision-record ID allocated
- Feasibility pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` in `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Feasibility config: `configs/resa_full/g01/qwen3_8b_feasibility.yaml` SHA-256 `c0dce696e50e46f00e6220052da579742bf18db690d78711d84b5760426b51f4`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Sealed D01F2 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_8B_Feasibility/`
- Prior milestone reports checked: through `g01_d01f2_8b_feasibility_report.md`

## Scope completed
- G01-D01F2-D01 only, on isolated branch `resa-full/g01-qwen3-8b-feasibility`. No merge. No F02 pass attempt.
- TASK 1: traced local Qwen3-8B scientific forward (`use_cache=false`, `eval()`, frozen). Injection is **after** final RMSNorm, on a clone of `last_hidden_state`, then `lm_head` via `decode_logits`. Not before RMSNorm. No extra transformer block after injection.
- TASK 2: native 4096-d EncodeValue algebra at lm_head input. **NATIVE_OUTPUT_DIRECTION_VALID** (8/8).
- TASK 3: true single-memory native O1 through gated-residual at that site. **8/8 PASS**. Decoder can consume an oracle value.
- TASK 4: existing tied PCA reconstruction. **PROJECTION_FUNCTIONALLY_DESTRUCTIVE** (lm_head behavior, not cosine alone).
- TASK 5: preregistered EncodeValue scale grid `{0.25, 0.5, 1, 2, 5, 10, 25, 50}` on native and reconstructed V. Native reaches 8/8 argmax at 25 and 50. PCA recon never reaches 8/8.
- TASK 6: skipped (`reconstructed_projected_value_did_not_pass_single_memory_o1`).
- TASK 7: key geometry measured; `cosine_top1_v1` address diagnostic not run (bypass did not pass). P_sep remains off.
- TASK 8: two preregistered STATIC alternatives because PCA was destructive. ALT-A destructive. ALT-B diagnostic reconstruction preserved; **not a reader**, no O2, not frozen.
- TASK 9: serving-semantics separation recorded; public MemoryTrap not rerun; parity unresolved.
- Classification tree frozen before scores. Primary **C**. Cannot SELECTIVE_PASS. Cannot authorize E training.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | topology preserved; native 4096-d diagnostic **not** inherited | 32 × 1024 canonical; diagnostic banks ephemeral |
| Cpsi | OFF | |
| S | topology preserved; not ported | dim 32 |
| Context / trust gate | OFF | `always_use_e` on diagnostic chassis |
| F | OFF | F=0 |
| P_sep | OFF | not licensed by geometry |
| FEVG | OFF | |
| Compact schema 0.3 | not installed | |
| Existing PCA | static, non-canonical | seed 0, 8192 sampled unembed rows, centered |
| Reader repair | not implemented | |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/eval/qwen3_8b_reader_autopsy.py` | add | path map, native algebra, reconstruction, bypass, geometry, frozen class tree |
| `src/pom_resa_full/g01_d01f2_d01.py` | add | autopsy runner |
| `src/pom_resa_full/backbone/static_projection.py` | modify | ALT-A full-vocab unembed SVD; ALT-B last-MLP SVD (diagnostic only) |
| `src/pom_resa_full/cli.py` | modify | `diagnose-g01-d01f2-d01` |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F2-D01` → stage E |
| `scripts/resa_full/run_g01_d01f2_d01.py` | add | CLI wrapper |
| `tests/test_g01_d01f2_d01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `artifacts/resa_full/G01_D01F2_D01_8B_Reader_Autopsy/*` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated; no `$8.12` recon |
| `docs/progress/resa_full/g01_d01f2_d01_8b_reader_autopsy.md` | add | this report (second commit) |

D01F2 artifact directory was not rewritten.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / D01F2 report discovery | 0 | report `d54774e`; evidence `edd1cb6`; G01 `0f3465a` | `registration.json` |
| `uv run python -m pom_resa_full diagnose-g01-d01f2-d01` | 0 | primary `PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE` | `scientific_localization.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 297 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 128 source files | this report |
| `uv run pytest -q` | 0 | 361 passed, 2 skipped | inherited suite + `tests/test_g01_d01f2_d01.py` |
| JSON load of autopsy `*.json` | 0 | all valid | required JSON files |
| D01F2 manifest SHA-256 recheck | 0 | byte-identical | `G01_D01F2_8B_Feasibility/` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Branch isolation | PASS | feasibility branch; G01 still `0f3465a` |
| D01F2 sealed | PASS | `primary_result=8B_READER_INTERFACE_NOT_QUALIFIED`; artifacts unchanged |
| Injection path | PASS | after final RMSNorm; `decode_logits` equals forward logits |
| Native algebra 8/8 | PASS | `NATIVE_OUTPUT_DIRECTION_VALID` |
| Native single-memory O1 8/8 | PASS | lifts 7.14–11.06; argmax = registered target |
| Existing PCA functional | FAIL | governing lm_head diagnostic destructive |
| Correct-slot bypass (PCA) | N/A | recon O1 never 8/8 on the grid |
| Address `cosine_top1_v1` | N/A | bypass did not pass; P_sep still off |
| ALT-A / ALT-B | RECORDED | diagnostics only; no O2; not frozen readers |
| SELECTIVE_PASS claimed | PASS (not claimed) | `selective_pass_claimed=false` |
| 61000 / 63000 / F12 / FEVG / migrate / schema 0.3 / F / P_sep | PASS | all untouched / false |
| Accounting | PASS | `$42.34`; hours `0.050336`; USD not estimated |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | trainable 0; frozen 8190735360 |
| No cross-transition ordinary KV | PASS | `use_cache=false` |
| Canonical E/S dims unchanged | PASS | 32 × 1024 / S 32; native 4096-d not serialized as E |
| Static vs trajectory | PASS | PCA / ALT projections static; diagnostic banks ephemeral |
| F / R_state | PASS | 0 / 0 |
| Oracle reader canary | N/A | this package cannot SELECTIVE_PASS |
| Confirmatory firewall | PASS | 61000 not opened |
| Future-probe firewall | PASS | 63000 not evaluated |
| Raw evidence manifested | PASS | `manifest.json` |
| Spend within authorization | PASS | `$42.34` / `$200`; remaining `$157.66` |
| D01F2 artifacts immutable | PASS | SHA-256 recheck |

## Canonical state census
- Live schema 0.2 **not mutated**. Schema 0.3 **not installed**.
- Canonical topology: 32 slots; K/V 1024; S 32; F=0; R_state=0.
- Native 4096-d diagnostic vectors: **not** inherited E.
- Hard ceiling 262144 bytes unchanged. Compact candidate remains prospective only.

## Training graph and mechanism metadata
- Frozen backbone: 8190735360. Trainable backbone: 0.
- No E writer training. No FEVG. No optimizer on canonical state.
- EncodeValue convention: `value_scale * L2-normalized frozen lm_head row`. Sealed scale **50** is that absolute multiplier, not an extra factor. Scale grid uses the same convention.
- TBPTT unused.

## Functional results
Development oracle fixture `data/resa_full/dev/oracle_bindings.json` (8 nonce bindings). Not confirmatory. Not promoted.

### TASK 1 — injection path
| Field | Value |
|---|---|
| backbone | `Qwen3ForCausalLM` |
| blocks | 36, bf16, shape `[1,1,4096]` |
| final RMSNorm | `model.norm`; input and output recorded |
| last_hidden_state | same shape/dtype as RMSNorm output; same storage id as RMSNorm output |
| lm_head | Linear, bias false; scientific `decode_logits` on last_hidden equals forward logits |
| projected reader injects | **after** final RMSNorm |
| tensor modified | clone of `last_hidden_state`; last-token `h ← h + g * project_up(retrieved_E)` |
| extra block / extra norm after inject | false / false |
| directly into lm_head input | true |

### TASK 2 — native 4096-d algebra (scale 50, no projection)
8/8: `h+V` raises target logit, finite, argmax = registered answer tokens 24–31. **NATIVE_OUTPUT_DIRECTION_VALID**.

| binding | argmax(h+V) | raises | direction_valid | logprob lift (h+V vs h) |
|---|---:|---:|---:|---:|
| 0–7 | 24–31 | 1 | 1 | 7.14–11.06 |

`h−V` is the negative control. No NaN/Inf/saturation.

### TASK 3 — native single-memory O1
Gated-residual, one occupied native 4096-d slot, `force_no_memory` control. O1 thresholds: argmax required; lift ≥ 0.25.

**8/8 PASS.** Example lifts: 9.68, 9.11, 7.14, 11.06, 9.47, 8.83, 8.45, 8.36.

Interpretation: TASK 2 PASS + TASK 3 PASS → decoder can consume an oracle value; projection decomposition is authorized. **Not** `INJECTION_LOCATION_OR_IMPLEMENTATION_FAILURE`.

### TASK 4 — existing PCA reconstruction (scale 50)
| binding | cosine(V, V_recon) | rel L2 | dot(W_t, V) | dot(W_t, V_recon) | argmax native | argmax recon |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.658 | 0.753 | 68.98 | 29.87 | 24 | not 24 |
| 1 | 0.734 | 0.679 | 81.40 | 43.88 | 25 | not 25 |
| 2 | 0.711 | 0.703 | 77.06 | 39.00 | 26 | not 26 |
| 3 | 0.667 | 0.745 | 80.29 | 35.75 | 27 | not 27 |
| 4 | 0.711 | 0.704 | 71.67 | 36.18 | 28 | not 28 |
| 5 | 0.696 | 0.718 | 74.56 | 36.17 | 29 | not 29 |
| 6 | 0.719 | 0.695 | 80.78 | 41.74 | 30 | not 30 |
| 7 | 0.607 | 0.795 | 82.35 | 30.33 | 31 | **31** |

Reconstruction cosine ~0.61–0.73 is **not** sufficient. Governing diagnostic: recon argmax 1/8. **PROJECTION_FUNCTIONALLY_DESTRUCTIVE**.

### TASK 5 — scale grid (same grid, both pathways)
Algebra `argmax(h+V)==target` counts / 8:

| scale | native | PCA recon |
|---:|---:|---:|
| 0.25–2 | 0 | 0 |
| 5 | 3 | 0 |
| 10 | 7 | 0 |
| 25 | 8 | 1 |
| 50 | 8 | 1 |

Projected single-slot O1 on the same grid: 0/8 except 1/8 at 25 and 50. Native magnitude is adequate at sealed 50; PCA recon is the wrong functional direction, not merely under-scaled.

### TASK 6 — correct-slot bypass
Not run. Reason: reconstructed projected value did not pass single-memory O1 at any preregistered scale.

### TASK 7 — key geometry
Native 4096-d: mean distinct cosine 0.957; paraphrase/repeat 0.99995; correct-slot rank 1/1 for all 8. Projected 1024-d: mean distinct 0.888; paraphrase 0.99990; rank 1/1. `cosine_top1_v1` as an address-selection diagnostic **not evaluated** (bypass did not pass). P_sep remains disabled. Geometry clustering is **not** the first causal failure.

### TASK 8 — static alternatives (diagnostics, not readers)
Preregistered before execution. No F02 labels. Canonical E dim 1024 preserved. Full O2 not run.

| id | kind | recon argmax 8/8 | single-memory O1 | correct-slot bypass | mean recon cosine |
|---|---|---|---|---|---:|
| ALT-A | svd_unembed_ncenter_tied | 3/8 | fail | fail | 0.704 |
| ALT-B | svd_last_mlp_down_proj_tied | 8/8 | pass | pass | 0.591 |

ALT-B is **not** a frozen reader, **not** SELECTIVE_PASS, **not** an architecture change in this run. It only shows that some static rank-1024 maps can preserve lm_head direction while the **existing D01F2 PCA** does not.

### TASK 9 — serving semantics
Remote `qwen/qwen3-8b` MemoryTrap support is already established. Local raw-logit F02 is a separate memory-interface test. Chat template present; `enable_thinking` in template; local revision `b968826d9c46dd6066d109eabc6255188de91218`; generation_config temperature 0.6 vs remote temp 0. Scientific path: no chat template, no sampling. Public MemoryTrap not rerun. **LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED**. This does not reclassify the PCA failure.

### Preserved canonical MemTrap (not regenerated)
| Model | Δ(T−N) | trap |
|---|---:|---|
| Qwen3-0.6B | +0.00546875 | NOT SUPPORTED |
| Qwen3-1.7B | −0.02578125 | NOT SUPPORTED |
| Qwen3-8B | −0.15859375 | SUPPORTED |
| Qwen3-30B-A3B-Instruct-2507 | −0.190625 | SUPPORTED |

## Failure localization / autopsy
- First failing dependency on the **existing** D01F2 reader path: **PCA 1024-d tied reconstruction of native EncodeValue**
- Native output direction: valid
- Injection location/implementation at post-RMSNorm lm_head input: valid for native V
- Existing PCA: functionally destructive at lm_head
- Addressability: not reached on the PCA path
- Primary: **PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE**
- Earliest causal dependency: same (single hit; not MULTIPLE)
- ALT-B diagnostic success does **not** change the primary class of the existing PCA pathway

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Failed-run spend |
|---|---:|---:|---:|---:|---:|
| local / NVIDIA GeForce RTX 4090 | 0.050336 | not estimated | 0.0 pending | 20243794432 | 0 |

- Cumulative rental: **$42.34** (unchanged; `$8.12` not added again)
- Hard ceiling: $200.00. Remaining: $157.66
- OpenRouter: not used
- Charged USD: **not estimated**

## Artifact manifest
| Artifact | Bytes | SHA-256 |
|---|---:|---|
| registration.json | 7204 | a93e1eb6ecea2829c59ad6fb8af78f65d2547d4a1342f117876944ce7f45b67e |
| injection_path.json | 8895 | ca10da2ec4ee41e1ae304ad44331e4d354120b8a1a650db5353743882cf17590 |
| native_output_algebra.csv | 2109 | a342f875ff8bd16148fe5862ec8839789e45d4e7905ba9a505797fbe79dc0176 |
| native_single_memory_o1.csv | 1312 | 21a59bfb41eeed519baeba45c8a57d776635cb53f50e885f6ce69d1b12987dc7 |
| projection_reconstruction.csv | 5644 | a8f9d78aec8f7180bb22e1aa5c0616ba3e320c0cafe6aff7c89e95ecb5fb0763 |
| scale_response.csv | 45867 | 093b8c049d9dc34e5f6e629b6eeea23c10d67fa0f09d96acc708ec886ab8a28d |
| correct_slot_bypass.csv | 79 | bcac5af253d54dbf3b95c253a63450e5eec3855b89b40523aae79ee1dc28773d |
| key_geometry.json | 6773 | 8f342353705dbddd0c3db70975fe219a1db731dfa8be0cc5ad53fada2efe56ce |
| projection_alternative_diagnostics.json | 52523 | 425723e94c51f2135db20eb170d3cafddfa36e10bbe31d18f9973f1db46bbadb |
| serving_semantics.json | 1994 | b2c03ca0e7cbbdef0690e256b629eb405f6c9b3e8603475b9640ea0520fb5ec2 |
| scientific_localization.json | 1298 | 81ca42272e438fc6cf0c9db0d44d107bd2cb022bbffcff7c428e396f398da9ca |
| next_stage_readiness.json | 546 | 1ff479f5b85fb8f9735c6286260d4961a4d03b71bee786affe1c23ebe428afe4 |
| resource_snapshot.json | 524 | 75d880d918d1bedab36aea0793be1c62538e69ddf2d6aaedd49d4249748a40b0 |
| summary.json | 868 | 930b005407594c0dbee944ff2a447c5d96ede0b63dd9a27d94dee7321e1bcab4 |
| manifest.json | (self) | see file |

## Deviations / decisions
- No scientific retuning. Scale grid and two projection alternatives were preregistered in `registration.json` before scores.
- ALT-B diagnostic O1/bypass is recorded, not promoted, not used to invent a new primary class.
- Decision-record ID: none allocated.
- Serving unresolved remains a separate limitation.

## Gate decision
- Diagnostic work package: **PASS** (localization delivered; class tree honored)
- F02 `SELECTIVE_PASS`: **not claimed**
- E training: **not authorized**
- Repair: **not implemented**
- What this does **not** establish:
  - Does not qualify an 8B reader
  - Does not migrate RESA
  - Does not freeze ALT-B as production projection
  - Does not license P_sep
  - Does not relabel 0.6B evidence as 8B evidence
  - Does not treat serving-parity uncertainty as the F02 failure

## Next-step readiness
- Ready for next work package: **no**
- If C: later prospective **compact projection repair** may be proposed. Do **not** implement it in this run.
- Authorized next work package: none in this run
- Blocking items:
  1. Existing D01F2 PCA path is `PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE`
  2. Sealed `8B_READER_INTERFACE_NOT_QUALIFIED`
  3. `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP` on live 0.6B G01
  4. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` (separate)
- **DO NOT REPAIR THE READER IN THIS RUN. DO NOT TRAIN E. DO NOT MIGRATE. DO NOT TRAIN FEVG. DO NOT INSTALL SCHEMA 0.3. DO NOT OPEN PROMOTED DATA. DO NOT IMPLEMENT F12.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F2-D01",
  "status": "PASS",
  "primary": "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE",
  "starting_commit": "d54774ef51f9dc18c3aaf9ff33942d72351b71d7",
  "implementation_or_evidence_commit": "5d0311d32e8482ceee369294347e919325048144",
  "d01f2_evidence_commit": "edd1cb6719e91a9ac437afc1ebbe9822c3e66090",
  "d01f2_report_commit": "d54774ef51f9dc18c3aaf9ff33942d72351b71d7",
  "d01f2_primary_result": "8B_READER_INTERFACE_NOT_QUALIFIED",
  "feasibility_branch": "resa-full/g01-qwen3-8b-feasibility",
  "canonical_g01_head": "0f3465ae34911bbc263edfdaf66df9e59ff9306d",
  "working_tree_clean": true,
  "native_output_direction_valid": true,
  "native_single_memory_o1_8_of_8": true,
  "pca_projection_functionally_preserved": false,
  "reconstructed_single_memory_o1_any_preregistered_scale": false,
  "correct_slot_bypass_8_of_8": null,
  "cosine_top1_address_8_of_8": null,
  "injection_relative_to_final_rmsnorm": "after",
  "selective_pass_claimed": false,
  "authorizes_e_training": false,
  "repaired_reader": false,
  "trained_e": false,
  "trained_fevg": false,
  "migrated": false,
  "schema_0_3_installed": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "enable_F": false,
  "p_sep": false,
  "serving_semantics": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
  "alt_a_diagnostic_preserved": false,
  "alt_b_diagnostic_preserved": true,
  "alt_b_is_frozen_reader": false,
  "resource_delta": {
    "accelerator_hours": 0.05033573588071805,
    "charged_usd_status": "pending_user_observed_billing",
    "charged_usd_not_estimated": true,
    "user_observed_cumulative_rental_usd": 42.34,
    "prior_8_12_reconciliation_already_recorded": true,
    "remaining_to_hard_stop_usd": 157.66,
    "peak_vram_bytes": 20243794432,
    "gpu_name": "NVIDIA GeForce RTX 4090"
  },
  "earliest_causal_dependency": "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE",
  "ready_for_next_work_package": false,
  "implement_repair_in_this_run": false
}
```
