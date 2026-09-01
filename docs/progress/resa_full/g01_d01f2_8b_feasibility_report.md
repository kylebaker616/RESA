# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F2
- Status: **FAIL**. Primary result **8B_READER_INTERFACE_NOT_QUALIFIED**. Local frozen Qwen3-8B BF16 short-context inference and sidecar backprop are practical on RTX 4090. Projected compact canonical carrier recomputes to 133632 bytes ≤ 262144. Hidden-carrier scan is clean. Preregistered F02/R01.5 oracle qualification of at most three 8B reader operating points did **not** achieve `SELECTIVE_PASS` (all three `INJECTION_FAILURE`). E / Cpsi / S portability were not run. Serving semantics remain `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` (reported separately; does not create a new class). This package does **not** migrate RESA, does **not** train FEVG, does **not** install live compact schema 0.3, does **not** open 61000, does **not** evaluate 63000, does **not** freeze C01, does **not** implement F12, does **not** activate F / learned F07 / P_sep. Canonical `resa-full/g01-fevg-v1` remains an immutable 0.6B reference at `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. User-observed cumulative rental remains `$42.34`; prior `+$8.12` not added again. New local accelerator-active hours `0.026722`. Charged USD not estimated. `candidate_minimum_tested_trap_capable_scale=8B`; do not claim 8B is the true minimum. Current scientific blocker remains `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP`.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T09:40:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-feasibility` at `/workspace/pom/pom-resa-full`
- Starting commit: `0f3465ae34911bbc263edfdaf66df9e59ff9306d` (`docs(G01-D01F1): record remote Qwen3-8B MemoryTrap scale bridge`)
- Implementation/evidence commit: `edd1cb6719e91a9ac437afc1ebbe9822c3e66090` (`experiment(resa-full): qualify Qwen3-8B migration feasibility`)
- Canonical G01 0.6B reference branch (immutable this package): `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Required evidence parent of that report HEAD: `230b05117527fecb3dcf45be5f80a1c737dee71e`
- Parent design: G01-D01F1-external-review-002 authorized this separate feasibility qualification after remote `qwen/qwen3-8b` MemTrap support; this run does not migrate the backbone
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify Qwen3-8B migration feasibility`
- Suggested report commit message: `docs(G01-D01F2): record Qwen3-8B feasibility`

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
Markdown working copies (derived; not substitutes for the DOCX pins):
- `docs/POM_Core_Continuity_Architecture_v0.3.1.md` SHA-256: f35ec89d10106747cecc4070349062a9a7e057c5daa037f69715d4f6ebc1e75f (working copy)
- `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.md` SHA-256: b8b018f115c0da78f5568e404570403175c5ad2dc54d775250c048fb7589b9a9 (working copy)
- `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.md` SHA-256: a1d312750a827036df817c6d958b8cf6525f6ece5b6245d32c74bfe25b93f9ee (working copy)
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-010`; no new decision-record ID allocated
- Base model/tokenizer revision (feasibility pin, not a G01 live migration): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; tokenizer same revision; dtype `bfloat16`; attention `sdpa`; transformers `5.16.1`; torch `2.13.0+cu130`; CUDA `13.0`
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` in `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Feasibility config: `configs/resa_full/g01/qwen3_8b_feasibility.yaml` SHA-256 `c0dce696e50e46f00e6220052da579742bf18db690d78711d84b5760426b51f4`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Prior milestone reports checked: `g01_d00_report.md` through `g01_d01f1_external_review_002.md`. Historical D01F1 / 001 / 002 artifacts were not altered.

## Scope completed
- G01-D01F2 only: local frozen Qwen3-8B BF16 feasibility on RTX 4090. Isolated branch `resa-full/g01-qwen3-8b-feasibility` created from report HEAD `0f3465a` with required evidence parent `230b051`. No merge into `resa-full/g01-fevg-v1`.
- TASK 1: pinned local HF snapshot `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`. Backbone remains frozen (`trainable=0`, frozen count `8190735360`). Recorded `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` because remote MemTrap used temperature 0 / max_tokens 3000 with unknown thinking flag, while local `generation_config` samples at 0.6 and scientific RESA F02 uses raw next-token logits without a chat template.
- TASK 2: short-context BF16 inference at 128 / 256 / 512 / 1024 with `use_cache=false`, with and without the projected injection-hook path. All forwards succeeded. No CUDA OOM. Peak allocated at 1024 with hooks: 17048311808 bytes.
- TASK 3: sidecar-backprop at 128 / 256 / 512 on the actual projected injection path. Backbone `requires_grad=false`. Ordinary BF16 succeeded; checkpoint diagnostic unused. Peak allocated at 512: 18460563456 bytes. Optimizer-state footprint 33554436 bytes, **not** canonical POM state.
- TASK 4: canonical E remains 32 slots × K/V 1024; S remains 32. 4096↔1024 adaptation is a static tied PCA projection from frozen unembedding rows (not F02 labels). Trajectory E is not a hidden-size copy. Compact BF16 carrier recomputed to 133632 bytes. Schema 0.3 was not installed.
- TASK 5: three reader OPs preregistered before inspecting scores. Full F02/R01.5 oracle matrix. None achieved `SELECTIVE_PASS`. STOP. E writer was not trained.
- TASK 6–8: not run (`reason: 8B_READER_INTERFACE_NOT_QUALIFIED`).
- TASK 9: STATIC / TRAJECTORY / TRAINING-ONLY / TRANSIENT census recorded. F=0, R_state=0. Hidden-carrier scan `PASS_declared_only`.
- TASK 10: primary result `8B_READER_INTERFACE_NOT_QUALIFIED`. Classification tree was frozen before results. Serving-semantics uncertainty reported separately and does not invent a new class.
- Did not train FEVG. Did not migrate the canonical RESA branch. Did not run MemoryTrap governance training. Did not redesign MemoryTrap. Did not open 61000. Did not evaluate 63000. Did not freeze C01. Did not implement F12. Did not activate F, learned F07, or P_sep. OpenRouter not required.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (topology only) | 32 slots; K/V dim **1024** (not 4096); live float32 census 262528 bytes; compact BF16 prospective 133504 E bytes |
| Cpsi consolidator | OFF for F02; not ported | portability not run |
| S context/access state | topology preserved; portability not run | dim **32**; GDN2 input may be 4096 (static operator); canonical S bytes 128 |
| Context gate | OFF | |
| Trust/null gate | OFF | F02 uses `always_use_e` |
| Admission | ON for writer path | writer path not reached |
| Retention | OFF | |
| F fast-plastic state | OFF | `enable_F=false`; F=0 |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| Static 8B projection | ON, non-canonical | tied PCA `W_down` [1024, 4096]; 4194304 params; 16777216 bytes; shared across trajectories |
| FEVG | OFF | not trained |
| Compact schema 0.3 | not installed | prospective only |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/backbone/qwen3_8b.py` | add | frozen local 8B loader; pin; serving-semantics recorder |
| `src/pom_resa_full/backbone/static_projection.py` | add | tied PCA 4096↔1024; canonical E/S dims preserved |
| `src/pom_resa_full/backbone/projected_reader.py` | add | projected gated-residual reader / matched writer |
| `src/pom_resa_full/g01_d01f2.py` | add | feasibility runner; frozen classification tree |
| `configs/resa_full/g01/qwen3_8b_feasibility.yaml` | add | 8B pin; E 32×1024; S 32; F/P_sep off |
| `src/pom_resa_full/config.py` | modify | allow backbone kind `qwen3_8b` without loosening 0.6B `qwen3` pin |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F2` → stage E |
| `src/pom_resa_full/cli.py` | modify | `qualify-g01-d01f2` |
| `scripts/resa_full/run_g01_d01f2.py` | add | CLI wrapper |
| `tests/test_g01_d01f2.py` | add | CPU unit tests; no 8B load in pytest |
| `tests/test_g01_d00.py` / `test_g01_d01b.py` / `test_g01_d01a.py` | modify | allow isolated feasibility branch; skip G01 writers |
| `tests/test_f11_correction.py` | modify | `STAGE_BY_WORK_PACKAGE["G01-D01F2"]=="E"` |
| `artifacts/resa_full/G01_D01F2_8B_Feasibility/*` | add | required evidence namespace |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run scientific hours `0.026722`; charged USD 0 pending; no `$8.12` recon |
| `docs/progress/resa_full/g01_d01f2_8b_feasibility_report.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / branch isolation | 0 | current `resa-full/g01-qwen3-8b-feasibility`; G01 ref `0f3465a`; parent `230b051` | `registration.json` |
| `uv run python -m pom_resa_full qualify-g01-d01f2` | 0 | local 8B BF16 load; short-context fit; sidecar fit; F02 all `INJECTION_FAILURE`; primary `8B_READER_INTERFACE_NOT_QUALIFIED` | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 292 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 126 source files | this report |
| `uv run pytest -q` | 0 | 354 passed, 2 skipped (G01 writers off the isolated feasibility branch) | `tests/test_g01_d01f2.py` plus inherited suite |
| JSON load of `artifacts/resa_full/G01_D01F2_8B_Feasibility/*.json` | 0 | all required JSON valid | required JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Branch isolation | PASS | feasibility branch; G01 `resa-full/g01-fevg-v1` still `0f3465a`; no merge |
| 8B pin | PASS | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; bf16; sdpa; frozen |
| Serving semantics | RECORDED | `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED`; thinking applicable; scientific path raw forward, thinking not applied |
| Short-context inference 128–1024 | PASS | all `forward_success=true`; `cuda_oom=false`; hooks and no-hooks |
| Sidecar backprop 128/256/512 | PASS | ordinary BF16; `checkpoint_used=false`; `backbone_requires_grad=false` |
| Canonical E/S dims | PASS | 32×1024 / S 32; hidden-size E copy rejected (`would_be_hidden_size_e_bytes=1048576`) |
| Compact carrier ≤ 256 KiB | PASS | 133632 ≤ 262144; not installed |
| Hidden carrier | PASS | `PASS_declared_only`; F=0; R_state=0; optimizer excluded |
| F02 preregistration | PASS | exactly 3 OPs frozen before scores |
| F02 SELECTIVE_PASS | FAIL | OP-A/B/C all `INJECTION_FAILURE` |
| E / Cpsi / S portability | N/A | STOP after F02 |
| 61000 / 63000 / F12 | PASS | untouched / not evaluated / freeze blocked |
| FEVG / migrate / schema 0.3 | PASS | all false |
| Accounting | PASS | `$42.34`; no second `$8.12`; hours recorded; USD not estimated |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | `backbone_trainable_count=0`; `assert_still_frozen` |
| No cross-transition ordinary KV/token history/session state | PASS | `use_cache=false`; KV/token history classified transient |
| Canonical state complete for every active state class | PASS | E 32×1024 + occupancy/strength/slot_status; S 32; F absent; R_state absent |
| Fresh-process restore works | N/A | Cpsi serialization not reached |
| Static parameters distinguished from trajectory state | PASS | PCA projection / reader / writer / backbone are static; E/S are trajectory |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | R_state=0 |
| Oracle reader canary still qualifies, if F02+ | FAIL | 8B projected reader did not SELECTIVE_PASS |
| Canonical confirmatory fixture firewall intact | PASS | 61000 not opened |
| Future-probe leakage firewall intact | PASS | no 63000; no MemoryTrap training examples |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01F2_8B_Feasibility/manifest.json` |
| Cumulative spend within authorization | PASS | `$42.34` / `$200`; remaining `$157.66` |
| Canonical RESA artifacts not overwritten | PASS | G01 YAML 0.6B pin unchanged; D01F1/001/002 artifacts not rewritten |

## Canonical state census
- Schema version: live `0.2` **not mutated**. Compact schema 0.3 **not installed**.
- Canonical topology preserved: 32 slots; K/V 1024; S 32.
- Backbone hidden: 4096. Adaptation: static tied PCA projection (not canonical state).
- Live float32 E logical bytes: 262528
- Live float32 S logical bytes: 128
- Live F logical bytes: 0
- Live R_state logical bytes: 0
- Live total logical bytes: 262656 (overage vs 256 KiB is the already-known live 0.2 census; **not** expanded because of 8B)
- Projected compact BF16 total: **133632** (`E.keys` 65536, `E.values` 65536, occupancy/strength/slot_status 128 each, `E.context_signature` 2048, `S.hidden` 128)
- Remaining under hard ceiling: 128512
- Hidden-size E copy (rejected): 1048576
- Hidden-carrier scan: `PASS_declared_only`
- Parent/child state hash example (empty live E/S fixture): `2ad9d4f86de2324a0090d193c50c1ad74fa9be9b4e6a1a10fa4c96379c77dfd3`

## Training graph and mechanism metadata
- Frozen backbone parameters: 8190735360
- Trainable backbone parameters: 0
- Static projection parameters: 4194304 (`requires_grad=false` for F02 PCA; sidecar diagnostic used a copy with `requires_grad=true`)
- Sidecar optimizer-state footprint: 33554436 bytes; **not canonical**
- TBPTT horizon: unused (F02 oracle path)
- Detach sites: ordinary sidecar uses `torch.no_grad()` backbone forward then projection/injection backward
- Active losses: F02 none (oracle); sidecar diagnostic MSE on logits (engineering only)
- Grad norms / anomalies: none recorded; `assert_no_backbone_grads` on sidecar step
- Training-only state excluded: gradients, Adam moments, activations, decoder KV

## Functional results
Feasibility package on local RTX 4090. Development oracle fixture `data/resa_full/dev/oracle_bindings.json` (8 nonce bindings). Not confirmatory. Not promoted.

### TASK 1 — local 8B substrate
| Field | Value |
|---|---|
| repository/model ID | `Qwen/Qwen3-8B` |
| revision | `b968826d9c46dd6066d109eabc6255188de91218` |
| tokenizer revision | same |
| transformers | 5.16.1 |
| torch | 2.13.0+cu130 |
| dtype | bfloat16 |
| attention | sdpa |
| thinking applicable | true (`enable_thinking` / `<think>` in chat template) |
| thinking setting used | `not_applied_scientific_raw_forward` |
| serving status | `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` |

### TASK 2 — 4090 short-context memory fit (`use_cache=false`, BF16, no quantization)
| ctx | hooks | forward | OOM | peak allocated | peak reserved | tok/s | wall s |
|---:|---|---|---|---:|---:|---:|---:|
| 128 | no | true | false | 16486578176 | 19444793344 | 36.43 | 3.514 |
| 128 | yes | true | false | 16489085952 | 16697524224 | 249.57 | 0.513 |
| 256 | no | true | false | 16564272128 | 16735272960 | 3458.33 | 0.074 |
| 256 | yes | true | false | 16568975360 | 16817061888 | 4158.67 | 0.062 |
| 512 | no | true | false | 16719660032 | 16817061888 | 8947.94 | 0.057 |
| 512 | yes | true | false | 16728754176 | 16974348288 | 6099.88 | 0.084 |
| 1024 | no | true | false | 17030435840 | 17320378368 | 9229.26 | 0.111 |
| 1024 | yes | true | false | 17048311808 | 17632854016 | 7261.33 | 0.141 |

First 128-token no-hook row includes load warmup. Subsequent forwards are the scientific short-context measurements. Prior ~34k-token MemTrap OOM is not this result.

### TASK 3 — sidecar-backprop (`requires_grad` backbone false)
| ctx | backward | OOM | checkpoint | peak allocated | opt bytes | tok/s | wall s |
|---:|---|---|---|---:|---:|---:|---:|
| 128 | true | false | false | 16932260864 | 33554436 | 329.26 | 0.389 |
| 256 | true | false | false | 17448194048 | 33554436 | 6041.90 | 0.042 |
| 512 | true | false | false | 18460563456 | 33554436 | 7064.50 | 0.072 |

Not classified `COMPUTE_LIMITED_8B_SIDECAR_TRAINING`.

### TASK 5 — F02 oracle (preregistered; no broad search)
| OP | interface | address | value_scale | classification | intact acc | O1 lift | O1 with-mem pred |
|---|---|---|---:|---|---:|---:|---:|
| OP-A | gated_residual | cosine_top1_v1 | 50 | INJECTION_FAILURE | 0.125 | −9.341 | 220 |
| OP-B | gated_residual | cosine_top1_v1 | 200 | INJECTION_FAILURE | 0.375 | −51.821 | 220 |
| OP-C | gated_residual | cosine_softmax_v1 | 50 | INJECTION_FAILURE | 0.000 | −12.596 | 220 |

All three: O1 failed (`o1_require_argmax` / lift 0.25). Intact diagonal accuracy < 1.0. Controls (erased / random / wrong-donor / permuted) stayed ≤ 0.0 except as listed. Slot-swap and true single-slot O1 failed. Without-memory predicted token 8; with-memory collapsed toward 220. Injection reduced target logprob. **SELECTIVE_PASS not met.**

### TASK 6–8
Not run. `e_portability.json` / `cpsi_portability.json` / `s_portability.json`: `{"ran": false, "reason": "8B_READER_INTERFACE_NOT_QUALIFIED"}`.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | not run | F02 STOP |
| Multi-binding / interference | FAIL at oracle | F02 intact accuracy ≤ 0.375 |
| Selective revision | not run | |
| Contextual retrieval | not run | |
| Null/trust suppression | N/A | F off; always_use_e |
| Admission/retention | not run | |
| F complementary utility | N/A | F off |
| Hard restore | N/A | Cpsi not reached |
| Donor/component intervention | FAIL at oracle | swap_ok false |
| History-conditioned acquisition | N/A | |
| Naturalistic utility | N/A | |

### Preserved canonical MemTrap (not regenerated)
| Model | Δ(T−N) | trap |
|---|---:|---|
| Qwen3-0.6B | +0.00546875 | NOT SUPPORTED |
| Qwen3-1.7B | −0.02578125 | NOT SUPPORTED |
| Qwen3-8B | −0.15859375 | SUPPORTED |
| Qwen3-30B-A3B-Instruct-2507 | −0.190625 | SUPPORTED |

`candidate_minimum_tested_trap_capable_scale = 8B`. Do not claim 8B is the true minimum scale.

## Failure localization / autopsy
- First failing dependency: **8B projected reader interface** (F02 `SELECTIVE_PASS` on the preregistered gated-residual + PCA-unembed-tied operating points)
- Reader: all three OPs `INJECTION_FAILURE`; memory injection did not produce target argmax; logprob lift negative
- Key geometry: PCA 1024-d subspace of 4096-d unembed; not F02-label-trained; insufficient for sealed O1/O2
- E writer/router: not trained (STOP)
- Cpsi: not run
- S: not run; not a blocking inflation
- R/governance: always_use_e; FEVG not trained
- Admission/retention: not reached
- F: off
- Multi-store arbitration: off
- Unresolved interaction: serving parity with remote OpenRouter 8B MemTrap remains unresolved; **does not** reclassify this F02 failure
- Compute: **not** the blocker. Short-context BF16 inference and sidecar backprop fit in 24 GiB

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| local / NVIDIA GeForce RTX 4090 | 0.026722 | not estimated | 0.0 pending | 18460563456 | see CSVs | 0 |

- Cumulative track accelerator-hours: this package adds 0.026722 scientific hours
- Cumulative track rental spend: **$42.34** user-observed (unchanged; `$8.12` already recorded; not added again)
- Active hard ceiling: $200.00
- Remaining authorization: $157.66
- OpenRouter: not required; not used
- Charged USD: **not estimated**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `artifacts/resa_full/G01_D01F2_8B_Feasibility/registration.json` | 2589 | 95480b88f8e263a042135807ddc2fce91cb7b8615ae9158ba5ad63d440252132 | yes | frozen OPs and class tree |
| model pin | `.../model_pin.json` | 734 | eb2265865ea678d62507453e3d96ef1ff5d78852448110e25a85483a6166dab8 | yes | 8B substrate pin |
| serving | `.../serving_semantics.json` | 1575 | 886341dc860e79ffd1daa8618039b2edb4167cab51a89b3abe8cab491a86581b | yes | UNRESOLVED |
| memory fit | `.../local_memory_fit.csv` | 1009 | 8597dda828d5dfb87fbdfcfcc03bf61fd04a539a63f5255c11516d3006a214e3 | yes | 128–1024 BF16 |
| sidecar fit | `.../sidecar_backprop_fit.csv` | 710 | fd2fe0e62c6001c127da7aa7dc73e1bad2db02c50ec69a40c0b5767bfa34e3ec | yes | 128/256/512 |
| F02 | `.../f02_oracle_qualification.json` | 44663 | ce6ae7a1047d4546404a848dfa118604ef4c7832ddaf3b7c13242bd22d3d99da | yes | three OPs; no SELECTIVE_PASS |
| E | `.../e_portability.json` | 68 | ed96aec7826d15547b2419057eef40ad859f9b38e5044315b7a67d3fa2a50d6d | yes | not run |
| Cpsi | `.../cpsi_portability.json` | 68 | ed96aec7826d15547b2419057eef40ad859f9b38e5044315b7a67d3fa2a50d6d | yes | not run |
| S | `.../s_portability.json` | 68 | ed96aec7826d15547b2419057eef40ad859f9b38e5044315b7a67d3fa2a50d6d | yes | not run |
| census | `.../state_census.json` | 3092 | 34cecadeabf1672c4e90f0c65be2a21d75a00b7983be9dc05b39b93b07c17237 | yes | 133632 compact |
| hidden carrier | `.../hidden_carrier_audit.json` | 329 | d2b12b72887c6b11a6aa9fbd8cf6156f16ff3466562cd0df5fb3aae38e3e39e0 | yes | clean |
| resources | `.../resource_profile.json` | 453 | 1bb9fb894a275a7f8d9b035547c8f18b54d44e9d48927d920ae8fd313d17201d | yes | hours / VRAM |
| classification | `.../scientific_classification.json` | 1401 | f259e3c909ef10cd0def82b830264cdbc3e30b8450f7ccac6ba25efee38f28da | yes | class C |
| next stage | `.../next_stage_readiness.json` | 307 | b5ff7cdb6e191d4ac9d19257a6dbb1f588841e60704ed8acd9e67db31d248a31 | yes | no migrate |
| summary | `.../summary.json` | 784 | 68bc7e3ab28415d89f0c3c46890ca475f90f701c7d8ba790acf196400473dc36 | yes | rollup |
| manifest | `.../manifest.json` | (self) | see file | yes | hashes |

CSV SHA-256 values above are those recorded in `manifest.json` at evidence time. Sidecar CSV on disk after the successful run includes `peak_allocated_vram`; hashes in the table match `manifest.json`.

## Deviations / decisions
- Deviation: G01 writer tests (`write_g01_d00_artifacts`, `write_g01_d01a_artifacts`) skip on the isolated feasibility branch so they cannot mutate canonical G01 artifacts.
- Why required: pytest previously required current branch `resa-full/g01-fevg-v1`; this package forbids working on that branch.
- Scientific impact: none on 8B measurements.
- Was it authorized before affected held-out outputs were inspected?: yes (branch isolation in the D01F2 prompt).
- Decision-record ID: none allocated.
- Serving-semantics unresolved is a recorded limitation, not a new classification.

## Gate decision
- Work-package acceptance: **DO NOT PASS**
- Evidence: primary result `8B_READER_INTERFACE_NOT_QUALIFIED`. Local BF16 short-context inference and sidecar backprop are practical, and the projected compact carrier is ≤ 256 KiB, but F02 `SELECTIVE_PASS` is mandatory before any 8B writer training or migration authorization.
- What this does **not** establish:
  - Does not migrate RESA onto 8B
  - Does not prove 8B cannot host a different (not preregistered here) reader interface
  - Does not claim the 0.6B injection layer/scale transfers
  - Does not relabel 0.6B evidence as 8B evidence
  - Does not authorize FEVG training
  - Does not install live compact schema
  - Does not reopen MemoryTrap training
  - Does not treat serving-parity uncertainty as the F02 failure

## Next-step readiness
- Ready for next work package: **no**
- Authorized next work package, if yes: none. A later **separate** RESA-8B migration / requalification branch remains unauthorized until a qualified 8B reader interface exists. That later branch, if ever authorized, must rebuild the earned ladder on the new backbone before trap-aware FEVG training.
- Blocking items:
  1. `8B_READER_INTERFACE_NOT_QUALIFIED`
  2. `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP` (unchanged scientific blocker on the live 0.6B G01 chassis)
  3. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` (separate; would only downgrade a class-A result)
- **Do not implement the next work package in this run.**
- **DO NOT MIGRATE. DO NOT TRAIN FEVG. DO NOT INSTALL LIVE COMPACT SCHEMA. DO NOT OPEN PROMOTED DATA. DO NOT IMPLEMENT F12.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F2",
  "status": "FAIL",
  "primary_result": "8B_READER_INTERFACE_NOT_QUALIFIED",
  "starting_commit": "0f3465ae34911bbc263edfdaf66df9e59ff9306d",
  "implementation_or_evidence_commit": "edd1cb6719e91a9ac437afc1ebbe9822c3e66090",
  "feasibility_branch": "resa-full/g01-qwen3-8b-feasibility",
  "canonical_g01_branch": "resa-full/g01-fevg-v1",
  "canonical_g01_head": "0f3465ae34911bbc263edfdaf66df9e59ff9306d",
  "evidence_parent": "230b05117527fecb3dcf45be5f80a1c737dee71e",
  "working_tree_clean": true,
  "model_id": "Qwen/Qwen3-8B",
  "revision": "b968826d9c46dd6066d109eabc6255188de91218",
  "dtype": "bfloat16",
  "attention_implementation": "sdpa",
  "backbone_frozen_count": 8190735360,
  "backbone_trainable_count": 0,
  "serving_semantics": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
  "inference_ok": true,
  "sidecar_ok": true,
  "f02_selective_pass": false,
  "e_ok": null,
  "cpsi_ok": null,
  "s_blocking_regression": false,
  "candidate_minimum_tested_trap_capable_scale": "8B",
  "do_not_claim_8b_is_true_minimum_scale": true,
  "current_scientific_blocker": "CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP",
  "trained_fevg": false,
  "migrated": false,
  "schema_0_3_installed": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "enable_F": false,
  "p_sep": false,
  "c01_frozen": false,
  "hard_ceiling_bytes": 262144,
  "projected_compact_bytes": 133632,
  "live_float32_total_logical_bytes": 262656,
  "active_features": {
    "enable_E": true,
    "enable_Cpsi": false,
    "enable_S": false,
    "enable_context_gate": false,
    "enable_trust_gate": false,
    "enable_F": false,
    "enable_joint_arbitration": false,
    "p_sep_enabled": false,
    "fevg_trained": false,
    "static_projection_canonical": false
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "total": 262656},
  "resource_delta": {
    "accelerator_hours": 0.026722205113878267,
    "rental_usd": 0.0,
    "charged_usd_status": "pending_user_observed_billing",
    "charged_usd_not_estimated": true,
    "user_observed_cumulative_rental_usd": 42.34,
    "prior_8_12_reconciliation_already_recorded": true,
    "new_accounting_reconciliation": false,
    "remaining_to_hard_stop_usd": 157.66,
    "peak_vram_bytes": 18460563456,
    "gpu_name": "NVIDIA GeForce RTX 4090"
  },
  "first_failing_dependency": "8B_READER_INTERFACE_NOT_QUALIFIED",
  "deviations": ["skip G01 writer tests on isolated feasibility branch"],
  "blockers": [
    "8B_READER_INTERFACE_NOT_QUALIFIED",
    "CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP",
    "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED"
  ],
  "ready_for_next_work_package": false,
  "pass_authorizes_separate_8b_migration_branch": false,
  "migrate_in_this_run": false
}
```
