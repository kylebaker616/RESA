# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F2-R01
- Status: **PASS**. Primary classification **8B_READER_SELECTIVE_PASS_ALT_B**. This is an F02 reader repair qualification only. Fresh engineering-holdout native 4096-d O1 is 8/8. Frozen ALT-B 1024-d value reconstruction at sealed EncodeValue scale 50 is 8/8 on true single-memory O1, 8/8 on correct-slot bypass, 8/8 `cosine_top1_v1` address rank-1, and 8/8 intact O2 argmax. Donor / sham / permutation / erase / random / no-memory / force_no_memory / restore-replay / hidden-carrier / compact-census controls pass with historical `SELECTIVE_PASS` semantics. Sealed G01-D01F2 remains historically `8B_READER_INTERFACE_NOT_QUALIFIED` at evidence `edd1cb6719e91a9ac437afc1ebbe9822c3e66090`. Sealed G01-D01F2-D01 remains historically `PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE` at evidence `5d0311d32e8482ceee369294347e919325048144`; D01F2-D01 REPORT commit is `40694f7b3b383541dbd0fea5ed9cb95648097cb4`. This package does **not** train E, does **not** train FEVG, does **not** migrate canonical RESA, does **not** install schema 0.3, does **not** activate P_sep, does **not** redesign MemoryTrap, does **not** activate F / learned F07, does **not** open 61000, does **not** evaluate 63000, does **not** freeze C01, does **not** implement F12, and does **not** retune EncodeValue scale. External review may now consider 8B E-writer portability qualification. This run itself does **not** authorize that writer work. Canonical `resa-full/g01-fevg-v1` remains `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. User-observed cumulative rental remains `$42.34`. New local accelerator-active hours `0.126805`. Charged USD not estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T11:45:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-feasibility` at `/workspace/pom/pom-resa-full`
- Starting commit: `40694f7b3b383541dbd0fea5ed9cb95648097cb4` (`docs(G01-D01F2-D01): record 8B reader autopsy`)
- Implementation/evidence commit: `8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90` (`experiment(resa-full): qualify Qwen3-8B compact value projection repair`)
- Historical D01F2 evidence commit: `edd1cb6719e91a9ac437afc1ebbe9822c3e66090`
- Historical D01F2 report commit: `d54774ef51f9dc18c3aaf9ff33942d72351b71d7`
- Historical D01F2-D01 evidence commit: `5d0311d32e8482ceee369294347e919325048144`
- Historical D01F2-D01 report commit: `40694f7b3b383541dbd0fea5ed9cb95648097cb4`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify Qwen3-8B compact value projection repair`
- Suggested report commit message: `docs(G01-D01F2-R01): record 8B projection repair qualification`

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
- Sealed D01F2-D01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_D01_8B_Reader_Autopsy/`
- Prior milestone reports checked: through `g01_d01f2_d01_8b_reader_autopsy.md`

Sealed causal findings preserved and not retuned:
1. Native 4096-d EncodeValue direction: VALID, 8/8.
2. Post-final-RMSNorm / direct lm_head-input injection: VALID, native single-memory O1 8/8.
3. Existing D01F2 tied PCA value reconstruction: FUNCTIONALLY_DESTRUCTIVE.
4. Scale alone does not rescue PCA. Sealed EncodeValue absolute scale remains **50**.
5. Existing projected key geometry: correct candidate ranked first for all 8 D01 cues.
6. ALT-B was diagnostic-only on development `oracle_bindings.json` and is **not** itself a qualified reader until this package.

## Scope completed
- G01-D01F2-R01 only, on isolated branch `resa-full/g01-qwen3-8b-feasibility`. No merge. No E training.
- Repair principle: change only the first causally broken component (value path). Key path remains D01F2 deterministic PCA 4096→1024 + `cosine_top1_v1`. Value path is frozen ALT-B last-layer MLP `down_proj` SVD, rank 1024, reconstructed through the tied basis. Injection remains gated_residual after final RMSNorm at lm_head input; gate = fixed-one; scale = 50.
- STATIC freeze: ALT-B derived once from pinned `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`. Saved/hashed `.npy`. Fresh-process reload byte-identical. Projection is a static model/interface parameter, not trajectory state, not canonical POM memory.
- Fresh engineering holdout: new collision-free namespace `resa-full-g01-d01f2-r01-engineering-holdout-v0.1`. Governing seed offset **64000**. Replicate offset **64100** preregistered as **secondary robustness evidence, not required corroboration**, and was **not run**. Did not qualify on `data/resa_full/dev/oracle_bindings.json`.
- TASK 1: label-free 256-token projection audit. Descriptive only. No threshold tuned. F02 targets not selected from the audit.
- TASK 2: native 4096-d single-memory O1 on the fresh holdout. **8/8 PASS**.
- TASK 3: ALT-B 1024-d single-memory O1. **8/8 PASS**. `force_no_memory` control held. No native 4096-d persistent vector survived.
- TASK 4: correct-slot bypass on the intact 8-slot bank. **8/8 PASS**.
- TASK 5: `cosine_top1_v1` addressability. Correct slot ranks first 8/8. Intact O2 argmax 8/8. Full cue × slot score matrix recorded. No dense softmax. No raw-dot. No P_sep.
- TASK 6: full registered reader qualification. Historical `SELECTIVE_PASS`.
- TASK 7: fresh-process static projection reload and declared-state restore/replay. Logits max-abs 0.0. O2 predictions match. No hidden carriers.
- TASK 8: canonical topology 32 × 1024; S 32; F=0; R_state=0. Compact prospective bytes recomputed from tensors: **131584** ≤ 262144. Schema 0.3 not installed.
- Primary **A**. Classification tree frozen before scores.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON for F02 reader topology | 32 slots × K/V **1024**; native 4096-d O1 is ephemeral, not inherited E |
| Cpsi | OFF | |
| S | topology preserved | dim 32; not serialized in the restore snapshot |
| Context / trust gate | OFF | `always_use_e` on F02 chassis |
| Admission / retention | OFF for this reader qualification | |
| F | OFF | F=0 |
| P_sep | OFF | |
| FEVG | OFF | |
| Compact schema 0.3 | not installed | |
| Key PCA | STATIC, non-canonical | seed 0, 8192 sampled unembed rows, centered; 4096→1024 |
| Value ALT-B | STATIC, non-canonical | last MLP `down_proj` SVD rank 1024; 1024→4096 tied reconstruct |
| EncodeValue scale | frozen | absolute L2-unit unembed multiplier **50** |
| Address | `cosine_top1_v1` | no dense softmax; no raw-dot |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/backbone/projected_reader.py` | modify | `DualProjectedGatedResidualInterface`; PCA keys, ALT-B values |
| `src/pom_resa_full/backbone/static_projection.py` | modify | canonical last-MLP SVD, sign freeze, `.npy` save/load |
| `src/pom_resa_full/fixtures/g01_d01f2_r01_holdout.py` | add | engineering-holdout generator; offsets 64000/64100/64256 |
| `src/pom_resa_full/g01_d01f2_r01.py` | add | qualification runner; frozen class tree |
| `src/pom_resa_full/cli.py` | modify | `qualify-g01-d01f2-r01` and fresh-process workers |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F2-R01` → stage E |
| `scripts/resa_full/run_g01_d01f2_r01.py` | add | CLI wrapper |
| `tests/test_g01_d01f2_r01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `data/resa_full/engineering_holdout/g01_d01f2_r01_oracle_bindings.json` | add | frozen governing 8 bindings |
| `artifacts/resa_full/G01_D01F2_R01_8B_Projection_Repair/*` | add | required evidence + frozen `.npy` |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated; no `$8.12` recon |
| `docs/progress/resa_full/g01_d01f2_r01_8b_projection_repair.md` | add | this report (second commit) |

D01F2 and D01F2-D01 artifact directories were not rewritten.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / D01F2-D01 report discovery | 0 | report `40694f7`; evidence `5d0311d`; D01F2 `edd1cb6`; G01 `0f3465a` | `registration.json` |
| `uv run python -m pom_resa_full qualify-g01-d01f2-r01` | 0 | primary `8B_READER_SELECTIVE_PASS_ALT_B` | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 302 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 130 source files | this report |
| `uv run pytest -q` | 0 | 369 passed, 2 skipped | inherited suite + `tests/test_g01_d01f2_r01.py` |
| JSON load of R01 `*.json` | 0 | all valid | required JSON files |
| D01F2 and D01F2-D01 SHA-256 recheck | 0 | byte-identical vs `registration.json` | sealed artifact dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Branch isolation | PASS | feasibility branch; G01 still `0f3465a` |
| D01F2 sealed | PASS | `primary_result=8B_READER_INTERFACE_NOT_QUALIFIED`; artifacts unchanged |
| D01F2-D01 sealed | PASS | `primary=PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE`; artifacts unchanged |
| Fresh holdout firewall | PASS | namespace offset 64000; disjoint from D01/D01F2 development oracle; 61000/63000 unused |
| Native O1 8/8 | PASS | lifts 10.62–16.93; argmax = registered answers |
| ALT-B projected O1 8/8 | PASS | lifts 10.62–16.93; `force_no_memory` held; no persistent 4096-d V |
| Correct-slot bypass 8/8 | PASS | `correct_slot_bypass.csv` |
| `cosine_top1_v1` address 8/8 | PASS | rank 1/1; nearest-other margins 0.034–0.185 |
| Intact O2 argmax 8/8 | PASS | predictions match registered answers |
| SELECTIVE_PASS | PASS | intact 1.0; permute/erase/random/donor/no-memory 0.0; `swap_ok` true |
| Restore/replay | PASS | fresh PID; logits_max_abs 0.0; O2 preds match |
| Hidden-carrier | PASS | `PASS_declared_only` |
| Compact census | PASS | 131584 ≤ 262144; recomputed from tensors |
| 61000 / 63000 / F12 / FEVG / migrate / schema 0.3 / F / P_sep / E training | PASS | all untouched / false |
| Accounting | PASS | `$42.34`; hours `0.126805`; USD not estimated |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | pinned 8B; scientific `use_cache=false` |
| No cross-transition ordinary KV | PASS | `use_cache=false`; restore without KV / token history |
| Canonical E/S dims unchanged | PASS | 32 × 1024 / S 32; native 4096-d not serialized as E |
| Static vs trajectory | PASS | ALT-B and key PCA static; E.keys/values occupancy/strength/slot_status only |
| F / R_state | PASS | 0 / 0 |
| Oracle reader canary | PASS | F02 `SELECTIVE_PASS` on this 8B feasibility branch |
| Confirmatory firewall | PASS | 61000 not opened |
| Future-probe firewall | PASS | 63000 not evaluated |
| Raw evidence manifested | PASS | `manifest.json` |
| Spend within authorization | PASS | `$42.34` / `$200`; remaining `$157.66` |
| D01F2 / D01F2-D01 artifacts immutable | PASS | SHA-256 recheck |

## Canonical state census
- Live schema 0.2 **not mutated**. Schema 0.3 **not installed**.
- Canonical topology: 32 slots; `E.keys` [32,1024]; `E.values` [32,1024]; S 32; F=0; R_state=0.
- ALT-B and key PCA: STATIC parameters, not trajectory state.
- Live float32 census total logical bytes: 262656 (fp32 K/V plus occupancy/strength/slot_status/S).
- Prospective compact BF16 bytes **recomputed from actual tensors**: **131584** (E 131456 + S 128). Remaining under hard ceiling: 130560. This is the same order of magnitude as the prior 133632 figure; the 2048-byte difference is the absent `E.context_signature` because Cpsi/context is off. The 133632 value was not copied.
- Hard ceiling 262144 bytes unchanged. Compact candidate remains prospective only (schema 0.3 not installed).
- Parent/child restore state hash: `87d8706364062bc7654c9eefd179d9e44841340b650f276388a97805a97cee8d`.
- Hidden-carrier scan: `PASS_declared_only`.

## Training graph and mechanism metadata
- Frozen backbone: Qwen3-8B pin above. No E writer training. No FEVG. No optimizer on canonical state. Projection not trained. Oracle answer labels not used to construct the projection.
- EncodeValue convention: `value_scale * L2-normalized frozen lm_head row`. Sealed scale **50** is that absolute multiplier. Not retuned.
- TBPTT unused.

## Functional results
Engineering holdout fixture `data/resa_full/engineering_holdout/g01_d01f2_r01_oracle_bindings.json` SHA-256 `cca92481729bc343401cebe73df6932e4b0fb4c6f2330548c296840a64fc6a0b`. Partition `engineering_holdout`. Eligible pool 144630 tokens. Not confirmatory. Not promoted. Not `data/resa_full/dev/oracle_bindings.json`.

Governing 8 bindings (seed offset 64000):

| slot | cue | answer | id |
|---|---:|---:|---|
| 0 | 31350 | 53066 | eh-g01-d01f2-r01-gov-0 |
| 1 | 138297 | 57213 | eh-g01-d01f2-r01-gov-1 |
| 2 | 116581 | 94889 | eh-g01-d01f2-r01-gov-2 |
| 3 | 18753 | 4111 | eh-g01-d01f2-r01-gov-3 |
| 4 | 142653 | 51543 | eh-g01-d01f2-r01-gov-4 |
| 5 | 14752 | 49822 | eh-g01-d01f2-r01-gov-5 |
| 6 | 20731 | 44728 | eh-g01-d01f2-r01-gov-6 |
| 7 | 91561 | 136176 | eh-g01-d01f2-r01-gov-7 |

Disjoint from historical F02/D01/D01F2 development oracle (cue overlap empty; answer overlap empty; pair overlap empty; id overlap empty). Replicate 64100 frozen before scores as secondary robustness; **not required corroboration**; **not inspected**.

### STATIC ALT-B freeze
| Field | Value |
|---|---|
| source tensor name | `model.layers.35.mlp.down_proj.weight` |
| source tensor SHA-256 | `a7ac691470014ddd7307c72f6eaeda57a5c68cdc06bf80dd08185fcd0c6e1aaf` |
| source weight shape | [4096, 12288] |
| SVD algorithm | `torch.linalg.svd(full_matrices=False)` on CPU |
| dtype used to derive | float32 |
| rank | 1024 |
| sorting | descending singular values as returned by `torch.linalg.svd` |
| sign convention | each `W_down` row flipped so the leftmost max-abs component is strictly positive; zero-sign rows unchanged |
| `W_down` shape | [1024, 4096] |
| `W_up` shape | [4096, 1024] |
| `W_down` SHA-256 | `325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a` |
| npy SHA-256 | `d329c9b6cdd6689770eed3ba86b0048cb974b706a024a4b1fcf67412c432b3c4` |
| uses F02 labels | false |
| canonical POM memory | false |
| fresh-process reload match | true (worker PID 384658) |

Key PCA remains the D01F2 map: seed 0, 8192 sampled unembed rows, centered. `W_down` SHA-256 `b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342`. npy SHA-256 `ed0347f2b12a06cb276ca430f31ed98e610fdc24657efa730c2a8e254f246f14`. Fresh-process reload match true.

### TASK 1 — global projection sanity (descriptive only)
n=256 eligible vocabulary tokens, seed offset 64256, independently of F02 outcomes. No threshold tuned. F02 targets not selected or removed from these measurements.

| metric | min | p10 | median | mean | p90 | max |
|---|---:|---:|---:|---:|---:|---:|
| target-direction contribution preservation | 0.196 | 0.240 | 0.270 | 0.275 | 0.316 | 0.451 |
| relative L2 error | 0.741 | 0.827 | 0.855 | 0.851 | 0.872 | 0.897 |
| cosine | 0.442 | 0.490 | 0.519 | 0.523 | 0.562 | 0.672 |
| self-logit contribution ratio | 0.196 | 0.240 | 0.270 | 0.275 | 0.316 | 0.451 |
| top competing-logit distortion | 9.49 | 16.90 | 31.07 | 31.63 | 47.96 | 55.21 |

### TASK 2 — native holdout positive control
Registered O1: argmax required; target-logprob lift ≥ 0.25. Pathway: native 4096-d gated residual, one occupied slot, not canonical state.

**8/8 PASS.** Lifts: 11.92, 12.69, 12.71, 11.08, 16.93, 15.04, 13.32, 10.62. `force_no_memory` matches the no-memory argmax. Holdout is mechanically valid for the pinned model. Class B was not entered.

### TASK 3 — ALT-B single-memory O1
Store value only as 1024-d ALT-B coordinates. Reconstruct through frozen `W_up`. Inject after final RMSNorm. No native 4096-d persistent vector.

**8/8 PASS.** Lifts: 11.91, 12.67, 12.71, 11.06, 16.93, 15.04, 13.31, 10.62. `force_no_memory` control held. Class C was not entered.

### TASK 4 — correct-slot bypass
Intact 8-slot bank. Cue i injects slot i, bypassing address scoring.

**8/8 PASS.** Same lifts as projected O1. Multi-slot storage does not alter the value path. Class D was not entered.

### TASK 5 — addressability
Keys: frozen hidden EncodeKey through existing PCA. Address: `cosine_top1_v1` only.

| cue slot | correct-slot rank | nearest-other margin | key/query norm |
|---:|---:|---:|---:|
| 0 | 1 | 0.0344 | 25.60 |
| 1 | 1 | 0.0961 | 24.03 |
| 2 | 1 | 0.0961 | 22.19 |
| 3 | 1 | 0.0344 | 28.50 |
| 4 | 1 | 0.0774 | 26.30 |
| 5 | 1 | 0.1853 | 31.16 |
| 6 | 1 | 0.0410 | 26.54 |
| 7 | 1 | 0.0394 | 24.27 |

Correct slot ranks first **8/8**. Intact O2 argmax **8/8**. Class E was not entered. P_sep remains off.

### TASK 6 — full F02 selectivity
| condition | accuracy | notes |
|---|---:|---|
| true single-memory O1 | 1.0 | TASK 3 |
| intact eight-binding O2 | 1.0 | predictions 53066, 57213, 94889, 4111, 51543, 49822, 44728, 136176 |
| no memory | 0.0 | |
| erased memory | 0.0 | |
| random memory | 0.0 | |
| wrong-valid donor | 0.0 | follows donor, not original target |
| permuted memory | 0.0 | |
| single-slot substitution | local | donor substitution changes only the target slot; collateral slots unchanged |
| sham substitution | pass | sham leaves the original target |
| unrelated-binding / collateral | pass | donor collateral=1 on untargeted slots |
| restore / deterministic replay | pass | TASK 7 |
| force_no_memory | pass | TASK 2/3 |

Reader report classification: **SELECTIVE_PASS**. `swap_ok=true`. The repaired candidate selectively follows the correct/donor slot and does not merely produce generic output perturbation. Class F was not entered.

### TASK 7 — fresh-process static + state replay
Serialized declared candidate state only: `E.keys`, `E.values`, occupancy, strength, `slot_status`. No new trajectory field. No previous token history, KV cache, native 4096-d oracle vector, Python session carrier, or retrieved slot history crossed the boundary.

| Field | Value |
|---|---|
| parent PID | 384209 |
| worker PID | 385083 |
| state hash match | true |
| logits_max_abs | 0.0 |
| worker O2 predictions | identical to parent |
| native 4096 present in worker | false |
| hidden carriers | none |
| ALT-B sha256 in worker | `325bc7f4…93dc3a` |

Class G was not entered.

### TASK 8 — state census
See Canonical state census. Compact 131584 ≤ 262144.

## Failure localization / autopsy
- First causally broken D01F2 component (value PCA) was replaced by frozen ALT-B.
- Key path was not replaced.
- Native holdout O1 valid; projected O1 valid; bypass valid; address valid; selectivity valid; restore valid; census valid.
- Primary: **8B_READER_SELECTIVE_PASS_ALT_B**
- No other class was invented after scores.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Failed-run spend |
|---|---:|---:|---:|---:|---:|
| local / NVIDIA GeForce RTX 4090 | 0.126805 | not estimated | 0.0 pending | 19282340352 | 0 |

- Cumulative rental: **$42.34** (unchanged; `$8.12` not added again)
- Hard ceiling: $200.00. Remaining: $157.66
- OpenRouter: not used
- Charged USD: **not estimated**

## Artifact manifest
| Artifact | Bytes | SHA-256 |
|---|---:|---|
| registration.json | 13859 | 919a91bbdc370a46742386c29412c5ed23348f6480e5192cd60e47eb4b5eaeec |
| static_projection_manifest.json | 4167 | 3f9db8d52eee5b25de8ed9d49189ff4b45dfe4c792050c35b2294c9994d71e9b |
| fresh_holdout_manifest.json | 3993 | e41445d56e6404527f2e12c223c2979c983b8215302fdaa3f71f145c38bfecbd |
| projection_global_sanity.json | 1504 | 29b880f78333c4f8a085d5993eedf3a6adbfcabf0ceb0cd81308935e951f7f58 |
| native_o1.csv | 1732 | fcaf21606c3262ac8bda07d4958d016f6d4e0055cd4ce1eec69646dcde4bbbb5 |
| projected_o1.csv | 1877 | 5e2161f863bbe6e56c4f7c4e37ce410b8ffb1906e4ca812dc264c996dd1623a8 |
| correct_slot_bypass.csv | 1710 | ddd05994881e07ce13edd6e404d8199c72dcc81edd63bd71dad05aea8d1781b1 |
| address_score_matrix.csv | 2007 | 30ed4188380c14cdf729f1becf00868982f574fd7999edae5d112308cbbfa89a |
| full_reader_controls.csv | 4302 | 5ff8e311972302efe33bf5769b4d37a07af42a7f3f85f6116620e07c984b638f |
| slot_interventions.csv | 2406 | 978edb4ecb6bb58525c26dce1ba8e6fbe06b6783938cff3431fd20e0509423b2 |
| restore_replay.json | 706 | f13680db5a2c7abbfcf64c639d8bf52ca6f7cc7a937ef391b7eaff23669932a3 |
| state_census.json | 2797 | 6d570705ffdd54991c56360ca3e6f46f01e490505f0c67c2bb6d5d4986c9cef0 |
| hidden_carrier_audit.json | 133 | a1b47a4f32ffd85d5124adce5db10a389d10ba32370eafd3b4e31e5b2c44a288 |
| scientific_classification.json | 1500 | c45d4bdc5e8a2b65480b3c9c42f29c15097a26e6cf09a812319beb77269b2c1e |
| next_stage_readiness.json | 458 | 07ea80575c08e943c7a461f0f47bbe30945cc3bc6423966706d8322242e6976a |
| resource_snapshot.json | 419 | b2b9a695b10897a80133baae7aa6eecebf2687f585f3c6acbaf5bfba60beae0c |
| summary.json | 713 | f1b1f9dbd14dc1e53e483abb8cb47e542df6d6b48c363c8408387e6eb45121a9 |
| alt_b_w_down.npy | 16777344 | d329c9b6cdd6689770eed3ba86b0048cb974b706a024a4b1fcf67412c432b3c4 |
| pca_key_w_down.npy | 16777344 | ed0347f2b12a06cb276ca430f31ed98e610fdc24657efa730c2a8e254f246f14 |
| manifest.json | (self) | see file |

## Deviations / decisions
- Replicate 8-binding set was preregistered as secondary robustness evidence and was not run. That role was frozen before either result was inspected.
- Compact census is 131584 rather than the historical 133632 order-of-magnitude example because `E.context_signature` is absent with Cpsi off. Value recomputed from tensors; not copied.
- Decision-record ID: none allocated.
- Serving-semantics uncertainty from D01F2 (`LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED`) was not reopened and does not reclassify this F02 result.

## Gate decision
- Work-package acceptance: **PASS**
- F02 `SELECTIVE_PASS` on the 8B feasibility branch: **yes** (`8B_READER_SELECTIVE_PASS_ALT_B`)
- E training in this run: **not authorized**
- Backbone migration: **not authorized**
- FEVG / C01 / F12 / schema 0.3: **not authorized**
- What this does **not** establish:
  - Does not train E
  - Does not migrate canonical RESA
  - Does not train FEVG
  - Does not install schema 0.3
  - Does not activate P_sep / F / learned F07
  - Does not open 61000 or evaluate 63000
  - Does not freeze C01
  - Does not implement F12
  - Does not relabel 0.6B evidence as 8B evidence
  - Does not resolve local 8B serving-semantics parity

## Next-step readiness
- Ready for next work package: **no** (this run does not implement the next package)
- External review may consider: 8B E-writer portability qualification
- Authorized next work package in this run: none
- Blocking items remaining for canonical G01:
  1. `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP` on live 0.6B G01
  2. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` (separate from this F02 pass)
  3. E-writer portability is not itself qualified here
- **DO NOT TRAIN E. DO NOT MIGRATE RESA. DO NOT TRAIN FEVG. DO NOT INSTALL SCHEMA 0.3. DO NOT OPEN PROMOTED DATA. DO NOT IMPLEMENT F12.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F2-R01",
  "status": "PASS",
  "primary": "8B_READER_SELECTIVE_PASS_ALT_B",
  "starting_commit": "40694f7b3b383541dbd0fea5ed9cb95648097cb4",
  "implementation_or_evidence_commit": "8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90",
  "d01f2_evidence_commit": "edd1cb6719e91a9ac437afc1ebbe9822c3e66090",
  "d01f2_report_commit": "d54774ef51f9dc18c3aaf9ff33942d72351b71d7",
  "d01f2_primary_result": "8B_READER_INTERFACE_NOT_QUALIFIED",
  "d01f2_d01_evidence_commit": "5d0311d32e8482ceee369294347e919325048144",
  "d01f2_d01_report_commit": "40694f7b3b383541dbd0fea5ed9cb95648097cb4",
  "d01f2_d01_primary": "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE",
  "feasibility_branch": "resa-full/g01-qwen3-8b-feasibility",
  "canonical_g01_head": "0f3465ae34911bbc263edfdaf66df9e59ff9306d",
  "working_tree_clean": true,
  "fresh_holdout_namespace": "resa-full-g01-d01f2-r01-engineering-holdout-v0.1",
  "governing_seed_offset": 64000,
  "replicate_seed_offset": 64100,
  "replicate_role": "secondary_robustness_evidence",
  "replicate_required_corroboration": false,
  "replicate_ran": false,
  "native_o1_8_of_8": true,
  "alt_b_projected_o1_8_of_8": true,
  "correct_slot_bypass_8_of_8": true,
  "cosine_top1_address_8_of_8": true,
  "intact_o2_argmax_8_of_8": true,
  "f02_selective_pass": true,
  "hidden_carrier_scan": "PASS_declared_only",
  "restore_ok": true,
  "compact_state_bytes": 131584,
  "hard_ceiling_bytes": 262144,
  "schema_0_3_installed": false,
  "authorizes_e_training_in_this_run": false,
  "authorizes_e_writer_portability_review": true,
  "authorizes_backbone_migration": false,
  "authorizes_fevg": false,
  "authorizes_c01": false,
  "authorizes_f12": false,
  "trained_e": false,
  "trained_fevg": false,
  "migrated": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "enable_F": false,
  "p_sep": false,
  "sealed_encode_value_scale": 50.0,
  "value_path": "ALT-B_svd_last_mlp_down_proj_tied",
  "key_path": "pca_unembed_tied_cosine_top1_v1",
  "alt_b_source_tensor_name": "model.layers.35.mlp.down_proj.weight",
  "alt_b_w_down_sha256": "325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a",
  "resource_delta": {
    "accelerator_hours": 0.1268049924629223,
    "charged_usd_status": "pending_user_observed_billing",
    "charged_usd_not_estimated": true,
    "user_observed_cumulative_rental_usd": 42.34,
    "prior_8_12_reconciliation_already_recorded": true,
    "remaining_to_hard_stop_usd": 157.66,
    "peak_vram_bytes": 19282340352,
    "gpu_name": "NVIDIA GeForce RTX 4090"
  },
  "ready_for_next_work_package": false,
  "train_e_in_this_run": false
}
```
