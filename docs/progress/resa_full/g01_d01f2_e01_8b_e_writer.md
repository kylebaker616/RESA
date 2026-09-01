# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F2-E01
- Status: **PASS**. Primary classification **8B_E_WRITER_PORTABILITY_PASS**. This is the 8B analogue of RESA-Full F03: a one-shot forward episodic writer portability qualification on the frozen R01 reader. The frozen 8B reader remains `SELECTIVE_PASS` (R01 canary intact 1.0 / permute 0.0 / erase 0.0 / random 0.0 / wrong-donor 0.0 / force_no_memory 0.0). Deployed 1024-d PCA key geometry is selective (correct-slot rank 1/1 on 8 development cues; all nearest-other margins > 0; mean distinct cosine 0.880 ≤ 0.99). Raw 4096-d anisotropy is a warning only and did not block. The DualProjected F03-port writer forms held-out one-shot memories: weighted plain load-ladder accuracy **1.000** vs null **0.000**, above the frozen F03 gate 0.75. Distractor / partial-cue / delayed-probe / similar-key conditions all meet the preregistered 0.75 > null replacement gate. Targeted slot substitution is localized. Untouched slots remain byte-identical. Fresh-process compact restore: state hash match, logits_max_abs 0.0, hidden-carrier scan `PASS_declared_only`. Inherited compact E is **131456** bytes (BF16 K/V [32,1024] plus occupancy/strength/slot_status); not the R01 131584 figure; ≤ 262144. No native 4096-d memory crosses the boundary. Backbone hash unchanged. Learned sparse router and deterministic first-empty **tie** at 1.000 on the plain ladder; learned-router utility is **explicitly NOT EARNED**. DirectEOpt was not run. This package does **not** train FEVG, does **not** migrate canonical RESA, does **not** activate Cpsi beyond Fixed Raw Commit, does **not** activate S / F / learned F07 / P_sep, does **not** install schema 0.3, does **not** open 61000, does **not** use 62000-63999, does **not** freeze C01, does **not** implement F12, and does **not** run MemoryTrap training. Canonical `resa-full/g01-fevg-v1` remains `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. User-observed cumulative rental remains `$42.34`. New local accelerator-active hours `0.454013`. Charged USD not estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T13:15:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-feasibility` at `/workspace/pom/pom-resa-full`
- Starting commit: `0232772ae1147b0b34c0e63a9af70d31fcae82eb` (`docs(G01-D01F2-R01): record 8B projection repair qualification`)
- Implementation/evidence commit: `e56fb375dabcc73e628c05bec3f10e634d9db9f1` (`experiment(resa-full): qualify Qwen3-8B episodic writer portability`)
- Exact R01 REPORT commit (discovered): `0232772ae1147b0b34c0e63a9af70d31fcae82eb`
- R01 evidence commit: `8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90`
- Historical D01F2 evidence commit: `edd1cb6719e91a9ac437afc1ebbe9822c3e66090`
- Historical D01F2 report commit: `d54774ef51f9dc18c3aaf9ff33942d72351b71d7`
- Historical D01F2-D01 evidence commit: `5d0311d32e8482ceee369294347e919325048144`
- Historical D01F2-D01 report commit: `40694f7b3b383541dbd0fea5ed9cb95648097cb4`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify Qwen3-8B episodic writer portability`
- Suggested report commit message: `docs(G01-D01F2-E01): record 8B episodic writer qualification`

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
- Feasibility pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
- E01 config: `configs/resa_full/g01/qwen3_8b_e01.yaml` SHA-256 `706492c4cb76f3f76486ea8d3fe4f06b7837669b987425be317b00d7339e795b`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Sealed D01F2 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_8B_Feasibility/` (`scientific_classification.json` SHA-256 `f259e3c909ef10cd0def82b830264cdbc3e30b8450f7ccac6ba25efee38f28da`)
- Sealed D01F2-D01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_D01_8B_Reader_Autopsy/` (`scientific_localization.json` SHA-256 `81ca42272e438fc6cf0c9db0d44d107bd2cb022bbffcff7c428e396f398da9ca`)
- Sealed D01F2-R01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_R01_8B_Projection_Repair/` (`scientific_classification.json` SHA-256 `c45d4bdc5e8a2b65480b3c9c42f29c15097a26e6cf09a812319beb77269b2c1e`; PCA npy `ed0347f2b12a06cb276ca430f31ed98e610fdc24657efa730c2a8e254f246f14`; ALT-B npy `d329c9b6cdd6689770eed3ba86b0048cb974b706a024a4b1fcf67412c432b3c4`)
- Prior milestone reports checked: through `g01_d01f2_r01_8b_projection_repair.md`

Entry gate G01-D01F2-R01 PASS, primary `8B_READER_SELECTIVE_PASS_ALT_B`, evidence `8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90`. Exact R01 REPORT commit discovered as the unique `docs(G01-D01F2-R01): record 8B projection repair qualification` child of that evidence: `0232772ae1147b0b34c0e63a9af70d31fcae82eb`.

Frozen R01 reader (not retuned):
- Key PCA 4096→1024, `W_down` SHA-256 `b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342`, address `cosine_top1_v1`
- Value ALT-B last-layer MLP `model.layers.35.mlp.down_proj.weight` SVD rank 1024, `W_down` SHA-256 `325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a`
- Injection: gated_residual after final RMSNorm at lm_head input; gate = 1; EncodeValue scale = 50

## Scope completed
- G01-D01F2-E01 only, on isolated branch `resa-full/g01-qwen3-8b-feasibility`. No merge. No FEVG. No Cpsi port. No schema 0.3.
- TASK 0: KeyGeometry-v1-style diagnostic on the **deployed** 1024-d PCA key path, thresholds frozen before inspection. Not blocked.
- TASK 1: Ported F03 DualProjected matched EncodeKey/EncodeValue + `IndependentScoreTopKRouter` Linear(1024, 32) Top-K=1 among empty slots. GMem-like `FirstEmptyRouter` comparator. Static router parameters are not canonical trajectory state.
- TASK 2: Compact inherited E at every persistence boundary: `E.keys`/`E.values` [32,1024] BF16 + occupancy/strength float32 + slot_status int32. S OFF. F=0. R_state=0. No `E.context_signature`. 131456 ≤ 262144. Transient float32 P destroyed after commit.
- TASK 3: Training policy frozen before results. Adam lr=0.001, entropy 0.05, seed 0, episodes_per_load=2, last-step checkpoint, TBPTT horizon 1, no early stop. Only router static parameters train.
- TASK 4: New engineering-holdout namespace `resa-full-g01-d01f2-e01-engineering-holdout-v0.1`, governing offset **65000** (verified collision-free vs 61000, 62000-63999, R01 64000/64100/64256). Development offsets 65200 geometry / 65300 training. Tokens not selected by ALT-B reconstruction quality.
- TASK 5: One-shot formation curriculum loads 1/2/4/8/16/32 with plain, distractor, partial-cue, delayed-probe, similar-key. Hard boundary destroys ordinary tokens/KV/workspace/transient P/W; `use_cache=false`.
- TASK 6: Per-write telemetry including E hashes, selected slot, occupancy/eligible masks, norms, router scores, entropy, churn, untouched checksum, interference, compact bytes. Untouched unselected slots byte-identical.
- TASK 7: Held-out engineering evaluation of sparse writer, first-empty, no-state, erased, random, wrong-valid donor, sham restore, full-context ceiling, `force_no_memory`.
- TASK 8: Causal slot interventions on **forward-writer** held-out E (n=32 plain), not oracle-filled state.
- TASK 9: Fresh-process compact restore. Worker received pinned 8B, frozen reader, frozen PCA, frozen ALT-B, frozen router `.pt`, current probe, serialized compact E. Did not receive old tokens/KV/transcript/4096-d values/optimizer/training graph.
- TASK 10: DirectEOpt **not executed** (writer gate passed).
- Primary **A**. Classification tree A–H frozen before scores. No class invented after seeing results.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | 32 slots × K/V **1024** BF16 at persistence boundary |
| Cpsi | Fixed Raw Commit only | `enable_Cpsi=false` |
| S | OFF | not serialized |
| Context / trust gate | OFF | R = trivial always-use-E |
| Admission | always-write | |
| Retention | no-op | |
| F | OFF | F=0 |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| FEVG | OFF | |
| Compact schema 0.3 | not installed | live schema 0.2 |
| Writer | DualProjected matched F03 port | EncodeKey = frozen last-hidden → PCA; EncodeValue = sealed unembed×50 → ALT-B |
| Router | `IndependentScoreTopKRouter` | Linear(1024, 32), Top-K=1, empty-slot mask |
| Comparator | GMem-like first-empty | same DualProjected writer |
| EncodeValue scale | frozen | **50** |
| Address | `cosine_top1_v1` | no dense softmax; no raw-dot |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/backbone/projected_reader.py` | modify | `DualProjectedMatchedKVWriter` (PCA keys, ALT-B values, 1024-d only) |
| `src/pom_resa_full/chassis.py` | modify | router input dim = `key_dim`; route on encoded key; compact BF16 `_materialize_compact_e` |
| `src/pom_resa_full/state/schema.py` | modify | `empty_episodic(..., kv_dtype=)` so K/V can be BF16 while occupancy stays float32 |
| `src/pom_resa_full/eval/deployed_key_geometry.py` | add | TASK 0 raw 4096 vs deployed 1024 geometry |
| `src/pom_resa_full/fixtures/g01_d01f2_e01_holdout.py` | add | 65000 holdout + 65200/65300 development namespaces |
| `src/pom_resa_full/g01_d01f2_e01.py` | add | qualification runner; frozen class tree A–H |
| `src/pom_resa_full/cli.py` | modify | `qualify-g01-d01f2-e01` and restore worker |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F2-E01` → stage E |
| `configs/resa_full/g01/qwen3_8b_e01.yaml` | add | E-only compact BF16 chassis |
| `scripts/resa_full/run_g01_d01f2_e01.py` | add | CLI wrapper |
| `tests/test_g01_d01f2_e01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `artifacts/resa_full/G01_D01F2_E01_8B_E_Writer/*` | add | required evidence; `router_static.pt` hashed, not git-tracked |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated; no `$8.12` recon |
| `docs/progress/resa_full/g01_d01f2_e01_8b_e_writer.md` | add | this report (second commit) |

D01F2, D01F2-D01, and D01F2-R01 artifact directories were not rewritten. Canonical 0.6B G01 branch was not merged.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / R01 report discovery | 0 | report `0232772`; evidence `8f446a3`; G01 `0f3465a` | `registration.json` |
| `uv run python -m pom_resa_full qualify-g01-d01f2-e01` | 0 | primary `8B_E_WRITER_PORTABILITY_PASS` | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 308 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 133 source files | this report |
| `uv run pytest -q` | 0 | 380 passed, 2 skipped | inherited suite + `tests/test_g01_d01f2_e01.py` |
| JSON load of E01 `*.json` | 0 | all valid | required JSON files |
| D01F2 / D01F2-D01 / D01F2-R01 SHA-256 recheck | 0 | byte-identical vs sealed dirs; PCA/ALT-B `W_down` hashes match | sealed artifact dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Branch isolation | PASS | feasibility branch; G01 still `0f3465a`; no merge |
| D01F2 sealed | PASS | `8B_READER_INTERFACE_NOT_QUALIFIED`; artifacts unchanged |
| D01F2-D01 sealed | PASS | `PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE`; artifacts unchanged |
| D01F2-R01 sealed | PASS | `8B_READER_SELECTIVE_PASS_ALT_B`; PCA/ALT-B `W_down` hashes match |
| Deployed key geometry | PASS | rank-1 all 8/8; min nearest-other margin 0.0383; mean distinct 0.880 |
| Raw 4096 geometry | WARNING only | mean distinct 0.962 > 0.85; does not block |
| Writer plain load ladder | PASS | 1.000 vs null 0.000; all loads 1–32 are 1.000 |
| Variant / interference gate | PASS | all ≥ 0.75 and > null; lowest is similar-key n=8 at 0.750 |
| First-empty comparator | TIE | GMem also 1.000 plain; learned-router utility not earned |
| Slot interventions | PASS | wrong-valid donor 0.0; targeted slot 9 changes pred0; sham holds; isolate-slot still correct; untouched identity |
| Fresh-process restore | PASS | PID 397262 → 400463; hash `828b65e8…`; logits_max_abs 0.0 |
| R01 oracle canary | PASS | `SELECTIVE_PASS` in the same checkpoint environment |
| Compact census | PASS | 131456 ≤ 262144; BF16 K/V; not copied 131584 |
| Hidden-carrier | PASS | `PASS_declared_only`; backbone hash `52646e40…` unchanged |
| Native 4096-d | PASS | none present on inherited E |
| DirectEOpt | N/A | writer gate did not fail |
| 61000 / 62000-63999 / F12 / FEVG / migrate / schema 0.3 / S / F / P_sep | PASS | all untouched / false |
| Accounting | PASS | `$42.34`; hours `0.454013`; USD not estimated |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | pinned 8B; scientific `use_cache=false` |
| No cross-transition ordinary KV | PASS | hard boundary; restore without KV / token history |
| Canonical E dims | PASS | 32 × 1024; native 4096-d not serialized as E |
| Static vs trajectory | PASS | PCA, ALT-B, and Linear(1024,32) router are static; E K/V/occupancy/strength/slot_status only |
| F / R_state / S | PASS | 0 / 0 / OFF |
| Oracle reader canary | PASS | R01 `SELECTIVE_PASS` on holdout 64000 (canary only; not used to train or select) |
| Confirmatory firewall | PASS | 61000 not opened; 62000-63999 unused |
| Future-probe firewall | PASS | no training against future probe identity; 63000 not evaluated |
| Teacher-information firewall | PASS | answer tokens not selected by ALT-B reconstruction quality |
| Raw evidence manifested | PASS | `manifest.json`; router `.pt` hashed, git-untracked |
| Spend within authorization | PASS | `$42.34` / `$200`; remaining `$157.66` |
| D01F2 / D01F2-D01 / R01 artifacts immutable | PASS | SHA-256 recheck |

## Canonical state census
- Live schema 0.2 **not mutated**. Schema 0.3 **not installed**.
- Compact inherited E (S OFF): `E.keys` [32,1024] BF16 65536; `E.values` [32,1024] BF16 65536; occupancy float32 128; strength float32 128; slot_status int32 128. **Total logical 131456**. Serialized E 131816; total serialized 133047.
- F=0. R_state=0. S absent. No `E.context_signature`.
- Prospective tensor bytes recomputed from actual tensors: 131456. Hard ceiling 262144. Remaining under ceiling: 130688.
- Did **not** copy R01's 131584 (that figure included S.hidden 128).
- Qualifying restore state hash: `828b65e8a882f6d2709a399ebb88948518aa9a5dcb7ea2f7b08d89ec93275e09`.
- Hidden-carrier scan: `PASS_declared_only`. Undeclared tensors: none.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, DualProjected gated-residual reader, key PCA, ALT-B. No FEVG. No Cpsi weights. No S. No F.
- Trainable: `IndependentScoreTopKRouter.scorer` Linear(1024, 32) only. 32800 parameters. Static, not trajectory state.
- Optimizer Adam lr=0.001, no scheduler, seed 0, batch 1, one pass over 12 registered development episodes (2 per load 1/2/4/8/16/32). Auxiliary router entropy weight 0.05. TBPTT horizon 1. Detach sites: `hard_boundary`, `workspace`, `write_proposal`. Checkpoint = last registered training step. No early stop. Comparator not used for selection.
- Teacher-information firewall: does not train against future probe identity.
- 8B-specific deviations from historical F03 (frozen before inspection): router input is frozen PCA 1024 not raw 4096 hidden; EncodeValue is frozen ALT-B 1024 not native unembed; inherited E K/V is BF16 at the persistence boundary; eligible round-trip token pools replace sequential 1000–3000; new holdout namespace 65000.
- DirectEOpt not run.

Development training curves (not used for held-out selection): loads 1–16 accuracy 1.0; load 32 plain 1.0; load 32 distractor 0.96875. Unique slots used: 32/32. Collapse: false.

## Functional results
Engineering holdout namespace `resa-full-g01-d01f2-e01-engineering-holdout-v0.1`. Governing seed offset **65000**. Variant offset 65100. Development geometry 65200 / training 65300. Device: NVIDIA GeForce RTX 4090. Dtype: backbone BF16; inherited E K/V BF16. Partition `engineering_holdout`. Not confirmatory. Not promoted. Not R01 64000 (64000 used only as reader canary).

### TASK 0 — deployed key geometry (development fixtures)
Thresholds frozen before inspection. P_sep OFF. Governing path = deployed PCA 1024.

| quantity | raw 4096 | deployed 1024 |
|---|---:|---:|
| mean cosine distinct | 0.962 | 0.880 |
| max cosine distinct | 0.993 | 0.962 |
| mean cosine paraphrase (repeat token) | 1.000 | 1.000 |
| paraphrase minus distinct | 0.038 | 0.119 |
| correct-slot rank | n/a (warning only) | 1,1,1,1,1,1,1,1 |
| nearest-other margin min / mean / max | n/a | 0.0383 / 0.0650 / 0.159 |
| geometry_blocked | false (warning) | false |

Raw anisotropy warning is **not** sufficient to fail the deployed reader/writer. Class B was not entered.

### TASK 7 — held-out plain load ladder
Frozen F03 writer_min_accuracy=0.75 and must exceed null. Weighted over n=1+2+4+8+16+32 probes.

| n | sparse-E | GMem first-empty | no-state | erased | random | wrong-donor | sham | force_none | ceiling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 2 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| 4 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.250 |
| 8 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.125 |
| 16 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.438 |
| 32 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.312 |

Weighted plain sparse-E **1.0000**. Weighted plain GMem **1.0000**. Null **0.000**. n=1 wrong-donor 1.000 is the identity permutation of a single occupied slot; n≥2 wrong-donor is 0.000. Full-context ceiling is ordinary-token history without compact E and is not the governing E gate.

### Interference / variant conditions
Preregistered replacement (historical F03 holdout was plain-only): each variant must be ≥ 0.75 and > null. Frozen before holdout inspection.

| n | distractor | partial_cue | delayed_probe | similar_key |
|---:|---:|---:|---:|---:|
| 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| 8 | 1.000 | 1.000 | 0.875 | 0.750 |
| 16 | 1.000 | 1.000 | 1.000 | 1.000 |
| 32 | 0.969 | 0.969 | 1.000 | 1.000 |

All beat no-state 0.000. Sparse-E and first-empty match on every cell. Learned-router superiority is **unearned**.

### TASK 8 — causal slot interventions (forward-writer E, n=32 plain)
| kind | result |
|---|---|
| wrong-valid whole E donor | accuracy 0.0, ok |
| targeted correct-slot donor | target slot 9; pred0 changed from the registered answer; unrelated binding held |
| sham substitution | accuracy 1.0, matches baseline |
| slot erase (keep only target) | target still correct |
| untouched-slot identity | byte-identical |

### TASK 9 — fresh-process compact restore
| Field | Value |
|---|---|
| parent PID | 397262 |
| worker PID | 400463 |
| state hash match | true (`828b65e8…93275e09`) |
| parent / worker pred | 23591 / 23591 |
| logits_max_abs | 0.0 |
| native 4096 present | false |
| hidden carriers | none |
| compact bytes | 131456 |

Class G was not entered. R01 oracle canary in the same environment: `SELECTIVE_PASS`.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | plain ladder 1.000 after hard boundary |
| Multi-binding / interference | PASS | variants ≥ 0.75 > null through load 32 |
| Selective revision | N/A | Cpsi not ported |
| Contextual retrieval | N/A | S / context gate OFF |
| Null/trust suppression | N/A | R = always-use-E |
| Admission/retention | N/A | always-write / no-op |
| F complementary utility | N/A | F OFF |
| Hard restore | PASS | TASK 9 |
| Donor/component intervention | PASS | TASK 8 |
| History-conditioned acquisition | N/A | not in scope |
| Naturalistic utility | N/A | nonce engineering holdout only |
| Learned-router utility | NOT EARNED | tie with first-empty |

## Failure localization / autopsy
- No failing dependency. Deployed key geometry adequate. Reader canary still `SELECTIVE_PASS`. Forward writer produced compact E the frozen reader uses after a hard boundary.
- Routing: first-empty matches sparse-E exactly on the held-out ladder. Do not claim learned routing superiority.
- DirectEOpt not indicated.
- Primary: **8B_E_WRITER_PORTABILITY_PASS**
- No other class was invented after scores.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Failed-run spend |
|---|---:|---:|---:|---:|---:|
| local / NVIDIA GeForce RTX 4090 | 0.454013 | not estimated | 0.0 pending | 16522164736 | 0.0 |

- Wall time: 1634.446 s
- Cumulative rental: **$42.34** (unchanged; `$8.12` not added again)
- Hard ceiling: $200.00. Remaining: $157.66
- OpenRouter: not used
- Charged USD: **not estimated**

## Artifact manifest
| Artifact | Bytes | SHA-256 | Git tracked? |
|---|---:|---|---|
| registration.json | 6444 | 25fc5a5af3411d95020ba06ad4a9045e0b7cb2edfddb492e9daa93a1483cc52e | yes |
| reader_pin.json | 1243 | fd661c5a0d9b1da45cac696ed5c6f8aa07019b7a7b4d65d63de98452c4111283 | yes |
| writer_training_manifest.json | 1392 | d962c7b3b9fb9a88f8fa9f3a17ef88bab33c93976753b0f9791860a8d437ef0f | yes |
| deployed_key_geometry.json | 5903 | 0ebcf4fdbe4f2b0090bd722273244d93d2b4182c45699ce64e01cb57d081d23e | yes |
| development_training_curves.json | 2741 | 805e67d415b1ba1913201e854935c665ed2a2a8840ca624882f868a973b4f7f9 | yes |
| holdout_manifest.json | 4394 | 83cf1fbe768cacb43e55b7ab326e3ae91fa36936fce8c7ed79e3a769e732cbe7 | yes |
| heldout_binding.csv | 2102 | 864ea186a6213a83515c6b3bd7ffe8a0c3c4d28ac88f7651f5d7b58f45b241c0 | yes |
| load_ladder.csv | 500 | c1e74e930e1ba480c6263b0b2cb438fa47702275986f86c20e39c4a50113d8b6 | yes |
| interference_per_write.csv | 2027678 | d676de1669431f41779ef677c5ff14b220de0bf2e4e2d0b010b7b4f53f15d9b7 | yes |
| routing_diagnostics.json | 392 | 221f71f336cb5b2dbf474903de903397ef75a4847511e32bd125325cde36da5f | yes |
| comparator_summary.md | 3245 | b0e3a9f30b15137c5c2d83a25b6ba0b0ed1b2bc40547c7ae3cac2e8f762723f7 | yes |
| slot_interventions.csv | 256 | 5897a30cd1ab0abea99381250766270dfa659795b6562424afd0695785d16254 | yes |
| compact_boundary_audit.json | 320 | e42eb3a8ed336a1dbbdaa7e3681608bcbdda54aa68a376250e89d3220a640453 | yes |
| restore_replay.json | 387 | c7dc049dc9ea8214f157789d1767e97dbac62122eb85211ccf819f614ff0c604 | yes |
| oracle_reader_regression.json | 309 | 18659a4346525540849501504ed837b372b5dbb1c5736a4c2708ff259f9e014e | yes |
| optional_direct_eopt.json | 57 | 46eb2c6fe9da57ee4cdec6dd7db349aca7cbe709b1630d631f8d251491473cea | yes |
| state_census.json | 1662 | 51fd1ea80947a0c402ea57d36c9fa04f07c0813ac57553ece78c7636d8f55eba | yes |
| hidden_carrier_audit.json | 302 | a306398805dc12aebb87b11ed42f1b619511fbb72e3dda545f28623d33ef720d | yes |
| resource_snapshot.json | 490 | ef2473e603a1818872ce28d71ac2ea78e0cde91d222c97b5a54589702003bac1 | yes |
| scientific_classification.json | 1470 | 48cbaa4ecb5da477fca55bd96b410ed71b48ff3453ef59b58e0ec94db9c425fb | yes |
| next_stage_readiness.json | 350 | 22a61b9af643a6baed9a7628b5e104ca340d1f7cf9a387a9f0d342b0b3a418ff | yes |
| summary.json | 413 | b53cbb326c3d0267b75cbabb4bd5c20ef13d5a43f7ccb03a796a45923ef4aeac | yes |
| router_static.pt | 133077 | e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a | **no** (hashed; outside ordinary Git) |
| manifest.json | 6166 | (self) | yes |

## Deviations / decisions
- Variant numerical gate 0.75 > null was registered before holdout inspection because historical F03 holdout episodes were plain-only.
- Compact inherited bytes are 131456, not R01 131584, because S is OFF. Recomputed from tensors; not copied.
- Router input is the frozen 1024-d PCA key, not raw 4096 hidden, so the parameter class remains Linear(1024, 32) as specified.
- Learned router tied first-empty. Pass is still earned. Learned-router utility is not earned.
- Decision-record ID: none allocated.

## Gate decision
- Work-package acceptance: **PASS**
- Primary: **8B_E_WRITER_PORTABILITY_PASS**
- Episodic E writer capability has ported to the 8B feasibility branch.
- What this does **not** mean:
  - Canonical RESA has not migrated to 8B
  - Cpsi has not ported
  - S has not ported
  - Governance has not succeeded
  - MemoryTrap suppression has not succeeded
  - FEVG may not be trained immediately
  - History-conditioned acquisition is not solved
  - F12 is not authorized
  - Schema 0.3 is not installed
  - Learned routing superiority is not earned

After A, return for external review. The next dependency would be Cpsi/revision portability, not full-system training.

## Next-step readiness
- Ready for next work package: **no** (this run does not implement the next package)
- External review may consider: Cpsi/revision portability on this 8B feasibility branch
- Authorized next work package in this run: none
- `next_stage_readiness.json`: `authorizes_cpsi_portability=true`; FEVG / canonical migration / schema 0.3 / F12 remain false
- Blocking items remaining for canonical G01:
  1. `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP` on live 0.6B G01
  2. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` (separate from this E pass)
  3. Cpsi/revision portability is not itself qualified here
- **DO NOT PORT CPSI IN THIS RUN. DO NOT MIGRATE. DO NOT TRAIN FEVG. DO NOT INSTALL LIVE SCHEMA 0.3. DO NOT OPEN PROMOTED DATA. DO NOT IMPLEMENT F12.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F2-E01",
  "status": "PASS",
  "primary": "8B_E_WRITER_PORTABILITY_PASS",
  "starting_commit": "0232772ae1147b0b34c0e63a9af70d31fcae82eb",
  "implementation_or_evidence_commit": "e56fb375dabcc73e628c05bec3f10e634d9db9f1",
  "r01_evidence_commit": "8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90",
  "r01_report_commit": "0232772ae1147b0b34c0e63a9af70d31fcae82eb",
  "r01_primary": "8B_READER_SELECTIVE_PASS_ALT_B",
  "d01f2_evidence_commit": "edd1cb6719e91a9ac437afc1ebbe9822c3e66090",
  "d01f2_report_commit": "d54774ef51f9dc18c3aaf9ff33942d72351b71d7",
  "d01f2_d01_evidence_commit": "5d0311d32e8482ceee369294347e919325048144",
  "d01f2_d01_report_commit": "40694f7b3b383541dbd0fea5ed9cb95648097cb4",
  "feasibility_branch": "resa-full/g01-qwen3-8b-feasibility",
  "canonical_g01_head": "0f3465ae34911bbc263edfdaf66df9e59ff9306d",
  "working_tree_clean": true,
  "holdout_namespace": "resa-full-g01-d01f2-e01-engineering-holdout-v0.1",
  "governing_seed_offset": 65000,
  "writer_plain_accuracy": 1.0,
  "gmem_accuracy": 1.0,
  "null_accuracy": 0.0,
  "learned_router_utility_earned": false,
  "interference_pass": true,
  "geometry_blocked": false,
  "canary": "SELECTIVE_PASS",
  "restore_ok": true,
  "hidden_carrier_scan": "PASS_declared_only",
  "compact_state_bytes": 131456,
  "hard_ceiling_bytes": 262144,
  "native_4096_present": false,
  "schema_0_3_installed": false,
  "authorizes_cpsi_portability_review": true,
  "authorizes_backbone_migration": false,
  "authorizes_fevg": false,
  "authorizes_c01": false,
  "authorizes_f12": false,
  "trained_fevg": false,
  "migrated": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "enable_S": false,
  "enable_F": false,
  "enable_Cpsi": false,
  "p_sep": false,
  "sealed_encode_value_scale": 50.0,
  "value_path": "ALT-B_svd_last_mlp_down_proj_tied",
  "key_path": "pca_unembed_tied_cosine_top1_v1",
  "router": "IndependentScoreTopKRouter_Linear_1024_32",
  "router_checkpoint_sha256": "e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a",
  "alt_b_w_down_sha256": "325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a",
  "pca_w_down_sha256": "b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342",
  "resource_delta": {
    "accelerator_hours": 0.4540128731318853,
    "wall_time_s": 1634.446343274787,
    "failed_run_compute_hours": 0.0,
    "charged_usd_status": "pending_user_observed_billing",
    "charged_usd_not_estimated": true,
    "user_observed_cumulative_rental_usd": 42.34,
    "prior_8_12_reconciliation_already_recorded": true,
    "remaining_to_hard_stop_usd": 157.66,
    "peak_vram_bytes": 16522164736,
    "gpu_name": "NVIDIA GeForce RTX 4090"
  },
  "ready_for_next_work_package": false,
  "port_cpsi_in_this_run": false
}
```
