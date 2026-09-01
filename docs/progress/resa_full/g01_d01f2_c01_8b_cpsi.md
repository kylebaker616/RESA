# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F2-C01
- Status: **PASS**. Primary classification **8B_CPSI_REVISION_PORTABILITY_PASS**. This is the 8B analogue of RESA-Full F04: a Cpsi / selective revision portability qualification on the frozen R01 reader and earned E01 DualProjected writer. Entry gate G01-D01F2-E01 PASS, primary `8B_E_WRITER_PORTABILITY_PASS`, evidence `e56fb375dabcc73e628c05bec3f10e634d9db9f1`. Exact E01 REPORT commit discovered: `ae03b5636af3f48291b9b108d15ae8f979f3a3ac`. The frozen 8B reader remains `SELECTIVE_PASS` (R01 canary intact 1.0 / permute 0.0 / erase 0.0 / random 0.0 / wrong-donor 0.0 / force_no_memory 0.0). Deployed 1024-d PCA match geometry is interpretable at the fixed historical threshold 0.9995: same-item min cosine ≈ 1.0; distinct-item max cosine 0.9705 < 0.9995; class **B** not entered; threshold not moved; P_sep OFF. Historical three-parameter Cpsi (near-identical-key match-and-overwrite; otherwise Fixed Raw Commit) ports. Governing 66000 engineering holdout weighted revision/update accuracy **1.000** vs matched raw **0.567** vs same-checkpoint lesion **0.567**; lift **0.433** ≥ 0.25; lesion drop **0.433** ≥ 0.25. Exception is non-degraded (0.933 vs raw 0.933). Basic E regression loads 1/4/8 remain **1.000**. Similar-key n=8 remains **0.75** (prior floor 0.75; frozen min 0.70). `max_touched` = 1; unselected slots byte-identical. Targeted slot interventions are local. Fresh-process compact restore: state hash match `699bb6fda77f0bd772ecadc7e013874c30a49a49c451865b3b94c13332262a76`, logits_max_abs 0.0, revised and unrelated answers persist, hidden-carrier scan `PASS_declared_only`. Inherited compact E is **131456** bytes (BF16 K/V [32,1024] plus occupancy/strength/slot_status) ≤ 262144. Provenance is research telemetry only (mode A), never read by reader/writer/Cpsi/router/probe. Backbone hash unchanged. Learned Cpsi parameter utility is **explicitly NOT EARNED** (functionally identical to deterministic cosine ≥ 0.9995 overwrite). Learned-router utility remains **NOT EARNED**. This package does **not** train FEVG, does **not** migrate canonical RESA, does **not** activate S / F / learned F07 / P_sep, does **not** install schema 0.3, does **not** open 61000, does **not** use 62000-63999, does **not** freeze C01 release candidate, does **not** implement F12, and does **not** run MemoryTrap training. Canonical `resa-full/g01-fevg-v1` remains `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. User-observed cumulative rental remains `$42.34`. New local accelerator-active hours `0.195802`. Charged USD not estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T14:30:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-feasibility` at `/workspace/pom/pom-resa-full`
- Starting commit: `ae03b5636af3f48291b9b108d15ae8f979f3a3ac` (`docs(G01-D01F2-E01): record 8B episodic writer qualification`)
- Implementation/evidence commit: `999d99c495366d49bda96d391e70f7b5995b5d29` (`experiment(resa-full): qualify Qwen3-8B Cpsi portability`)
- Exact E01 REPORT commit (discovered): `ae03b5636af3f48291b9b108d15ae8f979f3a3ac`
- E01 evidence commit: `e56fb375dabcc73e628c05bec3f10e634d9db9f1`
- R01 evidence commit: `8f446a3f3e9739f9e0f70b7b18bfe1298b16ac90`
- R01 report commit: `0232772ae1147b0b34c0e63a9af70d31fcae82eb`
- Historical D01F2 evidence commit: `edd1cb6719e91a9ac437afc1ebbe9822c3e66090`
- Historical D01F2 report commit: `d54774ef51f9dc18c3aaf9ff33942d72351b71d7`
- Historical D01F2-D01 evidence commit: `5d0311d32e8482ceee369294347e919325048144`
- Historical D01F2-D01 report commit: `40694f7b3b383541dbd0fea5ed9cb95648097cb4`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify Qwen3-8B Cpsi portability`
- Suggested report commit message: `docs(G01-D01F2-C01): record 8B Cpsi qualification`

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
- C01 config: `configs/resa_full/g01/qwen3_8b_c01.yaml` SHA-256 `9a155a1f0c343afb06668f16be35e744a1741fc9429f2564907198e63ae636bd`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Sealed D01F2 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_8B_Feasibility/` (`scientific_classification.json` SHA-256 `f259e3c909ef10cd0def82b830264cdbc3e30b8450f7ccac6ba25efee38f28da`)
- Sealed D01F2-D01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_D01_8B_Reader_Autopsy/` (`scientific_localization.json` SHA-256 `81ca42272e438fc6cf0c9db0d44d107bd2cb022bbffcff7c428e396f398da9ca`)
- Sealed D01F2-R01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_R01_8B_Projection_Repair/` (`scientific_classification.json` SHA-256 `c45d4bdc5e8a2b65480b3c9c42f29c15097a26e6cf09a812319beb77269b2c1e`; PCA npy `ed0347f2b12a06cb276ca430f31ed98e610fdc24657efa730c2a8e254f246f14`; ALT-B npy `d329c9b6cdd6689770eed3ba86b0048cb974b706a024a4b1fcf67412c432b3c4`)
- Sealed D01F2-E01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F2_E01_8B_E_Writer/` (`scientific_classification.json` SHA-256 `48cbaa4ecb5da477fca55bd96b410ed71b48ff3453ef59b58e0ec94db9c425fb`)
- Prior milestone reports checked: through `g01_d01f2_e01_8b_e_writer.md`

Entry gate G01-D01F2-E01 PASS, primary `8B_E_WRITER_PORTABILITY_PASS`, evidence `e56fb375dabcc73e628c05bec3f10e634d9db9f1`. Exact E01 REPORT commit discovered as the unique `docs(G01-D01F2-E01): record 8B episodic writer qualification` child of that evidence: `ae03b5636af3f48291b9b108d15ae8f979f3a3ac`.

Frozen 8B substrate (not retrained):
- Backbone: `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, frozen
- Reader: G01-D01F2-R01 `8B_READER_SELECTIVE_PASS_ALT_B`
- Key path: frozen PCA 4096→1024, `W_down` SHA-256 `b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342`, address `cosine_top1_v1`
- Value path: frozen ALT-B 1024→4096, `W_down` SHA-256 `325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a`
- EncodeValue scale: 50
- Writer: exact E01 DualProjected writer
- Router: exact E01 `IndependentScoreTopKRouter` Linear(1024,32) checkpoint SHA-256 `e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a`
- Learned-router utility remains **NOT EARNED**

Historical F04 pin (TASK 0; functional reference, not claimed as semantics):
- Mechanism: near-identical-key match-and-overwrite
- `match_min_cosine = 0.9995` (never moved)
- Init: `match_scale = 10000.05859375`, `match_bias = -9994.94140625`, `residual_scale = 0.0`
- Interpretation: match existing near-identical key → update/overwrite that slot; otherwise Fixed Raw Commit into a new eligible slot
- Do **not** claim semantic abstraction, summarization, or broad memory reorganization

## Scope completed
- G01-D01F2-C01 only, on isolated branch `resa-full/g01-qwen3-8b-feasibility`. No merge. No FEVG. No S port. No schema 0.3.
- TASK 0: Historical Cpsi pin recorded. Three-parameter match-and-overwrite. Threshold 0.9995 frozen.
- TASK 1: Development-only match geometry on the **deployed** 1024-d key space. Classes: exact repeat, paraphrase/equivalent cue (`repeat_token`), legitimate revision of same item, similar-but-distinct, unrelated. Frozen threshold 0.9995 interpretable. Not blocked. Threshold not moved. P_sep OFF.
- TASK 2: Ported historical three-parameter `LearnedBoundaryConsolidator`. Occupied key match ≥ 0.9995 → overwrite that slot only (`max_touched=1`); else E01 DualProjected raw-commit into an eligible empty slot. Global rewrite forbidden. No learned cross-slot mixing.
- TASK 3: Compact inherited E at every persistence boundary: `E.keys`/`E.values` [32,1024] BF16 + occupancy/strength float32 + slot_status int32. Cpsi weights are static parameters, not trajectory state. S OFF. F=0. R_state=0. No hidden float32 E mirror. Transient P destroyed after commit. 131456 ≤ 262144.
- TASK 4: Provenance mode A — research telemetry only; never read by reader, writer, Cpsi, router, or probe. Unit tests in `tests/test_g01_d01f2_c01.py`. Restore snapshot contains no provenance.
- TASK 5: Training policy frozen before results. Adam lr=0.001, seed 0, episodes_per_load=2, last-step checkpoint, TBPTT horizon 1, no early stop. Only the three Cpsi scalars train. Backbone/reader/PCA/ALT-B/writer/router frozen. No future-probe identity in training features.
- TASK 6: New engineering-holdout namespace `resa-full-g01-d01f2-c01-engineering-holdout-v0.1`, governing offset **66000** (verified collision-free vs 61000, 62000-63999, R01 64000/64100/64256, E01 65000/65100/65200/65300, historical F04 heldout, confirmatory). Variant 66100. Geometry 66200. Training 66300. Intervention 66400.
- TASK 7: Revision curriculum: revision / conflict / exception / delayed_correction / partial_cue_update at loads 1/2/4/8; basic one-shot regression 1/4/8; targeted E01 similar-key load 8 (prior 0.75; not tuned against).
- TASK 8: Three conditions: trained/ported Cpsi ON; same-checkpoint lesion Cpsi→Fixed Raw Commit; separately executed raw-commit baseline with Cpsi disabled throughout.
- TASK 9: Governing revision gate applied prospectively: weighted revision/update ≥ 0.75 AND Cpsi−raw ≥ 0.25 AND Cpsi−lesion ≥ 0.25; exception non-degraded vs raw. Thresholds not changed after holdout inspection.
- TASK 10: Locality / slot surgery: targeted revision, sham revision, similar-but-distinct, unrelated, whole-E wrong donor, targeted revised-slot donor. `max_touched≤1`; unselected slots byte-identical.
- TASK 11: Basic E regression and R01 oracle canary. Similar-key n=8 not below frozen 0.70 floor.
- TASK 12: Fresh-process compact restore of a state with one novel raw commit and one Cpsi revision. Worker received frozen 8B, frozen reader/PCA/ALT-B, frozen E writer/router, Cpsi static checkpoint, explicit new probe, serialized compact E. Did not receive prior tokens/KV/transcript/optimizer/training graph/Python session/transient P/provenance/native 4096-d values.
- TASK 13: Static Cpsi comparator: learned scalars remain functionally identical to deterministic cosine ≥ 0.9995 overwrite. `learned_cpsi_parameter_utility = NOT_EARNED`. Comparator is descriptive, not a governing gate.
- Primary **A**. Classification tree A–G frozen before scores. No class invented after seeing results.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | 32 slots × K/V **1024** BF16 at persistence boundary |
| Cpsi consolidator | ON | historical three-parameter match-and-overwrite; threshold 0.9995 |
| S | OFF | not serialized |
| Context / trust gate | OFF | R = trivial always-use-E |
| Admission | always-write | |
| Retention | no-op | |
| F | OFF | 0 |
| Joint arbitration | OFF | |
| P_sep | OFF | |
| External archive | OFF | |
| Learned F07 | OFF | |
| Schema | 0.2 live | 0.3 **not installed** |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f2_c01.py` | add | C01 qualification runner |
| `src/pom_resa_full/fixtures/g01_d01f2_c01_holdout.py` | add | 66000+ holdout / geometry / training fixtures |
| `src/pom_resa_full/eval/cpsi_match_geometry.py` | add | TASK 1 deployed 1024-d match geometry |
| `src/pom_resa_full/config.py` | modify | `load_g01_d01f2_c01_config` |
| `src/pom_resa_full/cli.py` | modify | `qualify-g01-d01f2-c01` and restore worker `--cpsi` |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map G01-D01F2-C01 → stage E |
| `configs/resa_full/g01/qwen3_8b_c01.yaml` | add | frozen C01 config |
| `scripts/resa_full/run_g01_d01f2_c01.py` | add | thin wrapper |
| `tests/test_g01_d01f2_c01.py` | add | provenance / chassis unit tests |
| `tests/test_f11_correction.py` | modify | stage map |
| `artifacts/resa_full/G01_D01F2_C01_8B_Cpsi/` | add | evidence artifacts |
| `artifacts/resa_full/resource_ledger.json` | modify | C01 resource delta |
| `docs/progress/resa_full/g01_d01f2_c01_8b_cpsi.md` | add | this report (report-only commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed (315 files) | quality gate |
| `uv run ruff format --check .` | 0 | pass | quality gate |
| `uv run mypy src` | 0 | Success: 136 source files | quality gate |
| `uv run pytest -q` | 0 | pass | quality gate |
| `HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 uv run python -m pom_resa_full qualify-g01-d01f2-c01` | 0 | primary `8B_CPSI_REVISION_PORTABILITY_PASS` | `artifacts/resa_full/G01_D01F2_C01_8B_Cpsi/` |
| JSON validation of C01 `*.json` | 0 | all valid | artifact dir |
| Sealed D01F2 / D01F2-D01 / D01F2-R01 / D01F2-E01 SHA recheck | 0 | unchanged | scientific_classification / localization / npy |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 315 files |
| mypy src | PASS | 136 source files |
| pytest -q | PASS | including `tests/test_g01_d01f2_c01.py` |
| JSON artifacts | PASS | all C01 `*.json` parse |
| Sealed D01F2 SHA | PASS | `f259e3c9…` |
| Sealed D01F2-D01 SHA | PASS | `81ca4227…` |
| Sealed R01 SHA | PASS | `c45d4bdc…`; PCA `ed0347f2…`; ALT-B `d329c9b6…` |
| Sealed E01 SHA | PASS | `48cbaa4e…` |
| Qualification CLI | PASS | exit 0; primary A |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | pinned 8B; scientific `use_cache=false`; backbone hash `52646e40…` unchanged |
| No cross-transition ordinary KV | PASS | hard boundary; restore without KV / token history |
| Canonical E dims | PASS | 32 × 1024; native 4096-d not serialized as E |
| Static vs trajectory | PASS | PCA, ALT-B, E01 router Linear(1024,32), and Cpsi three scalars are static; E K/V/occupancy/strength/slot_status only |
| F / R_state / S | PASS | 0 / 0 / OFF |
| Oracle reader canary | PASS | R01 `SELECTIVE_PASS` on holdout 64000 (canary only; not used to train or select) |
| Confirmatory firewall | PASS | 61000 not opened; 62000-63999 unused; E01 65000+ not used as governing Cpsi holdout |
| Future-probe firewall | PASS | no training against future probe identity |
| Teacher-information firewall | PASS | answer tokens not selected by ALT-B reconstruction quality |
| Provenance not a hidden carrier | PASS | mode A telemetry; unit tests; restore snapshot has no provenance |
| Raw evidence manifested | PASS | `manifest.json`; Cpsi `.pt` hashed, git-untracked |
| Spend within authorization | PASS | `$42.34` / `$200`; remaining `$157.66` |
| D01F2 / D01F2-D01 / R01 / E01 artifacts immutable | PASS | SHA-256 recheck |

## Canonical state census
- Live schema 0.2 **not mutated**. Schema 0.3 **not installed**.
- Compact inherited E (S OFF): `E.keys` [32,1024] BF16 65536; `E.values` [32,1024] BF16 65536; occupancy float32 128; strength float32 128; slot_status int32 128. **Total logical 131456**. Serialized E 131816; total serialized 133048.
- F=0. R_state=0. S absent. No `E.context_signature`.
- Cpsi weights are STATIC parameters (`cpsi_static.pt`, 2117 bytes). They are not canonical trajectory state.
- Prospective tensor bytes recomputed from actual tensors: 131456. Hard ceiling 262144. Remaining under ceiling: 130688.
- Qualifying restore state hash: `699bb6fda77f0bd772ecadc7e013874c30a49a49c451865b3b94c13332262a76`.
- Hidden-carrier scan: `PASS_declared_only`. Undeclared tensors: none. No native 4096. No hidden float32 E mirror.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, DualProjected gated-residual reader, key PCA, ALT-B, E01 DualProjected writer, E01 IndependentScoreTopKRouter. No FEVG. No S. No F.
- Trainable: `LearnedBoundaryConsolidator.match_scale`, `match_bias`, `residual_scale` only. 3 parameters. Static, not trajectory state.
- Optimizer Adam lr=0.001, no scheduler, seed 0, batch 1, one pass over 8 registered development episodes (2 per load 1/2/4/8, variants revision then conflict). Gate aux weight 1.0. TBPTT horizon 1. Detach sites: `hard_boundary`, `workspace`, `write_proposal`. Checkpoint = last registered training step. No early stop.
- Historical init retained: match_scale 10000.05859375, match_bias −9994.94140625, residual_scale 0.0, match_min_cosine 0.9995.
- After training: match_scale 10000.109375, match_bias −9994.890625, residual_scale 0.0. Threshold still 0.9995.
- Teacher-information firewall: does not train against future probe identity.
- Learned-router utility remains NOT EARNED (E01 pin). Router not retrained.

Development training curves (not used for held-out selection): all 8 registered episodes accuracy 1.0; unrelated 1.0.

## Functional results
Engineering holdout namespace `resa-full-g01-d01f2-c01-engineering-holdout-v0.1`. Governing seed offset **66000**. Variant offset 66100. Development geometry 66200 / training 66300 / intervention 66400. Device: NVIDIA GeForce RTX 4090. Dtype: backbone BF16; inherited E K/V BF16. Partition `engineering_holdout`. Not confirmatory. Not promoted. Not R01 64000 (64000 used only as reader canary). Not E01 65000 as governing Cpsi holdout (65000 used only as E basic / similar-key regression).

### TASK 1 — 8B match geometry (development fixtures)
Threshold 0.9995 frozen before inspection. P_sep OFF. Governing path = deployed PCA 1024. n_occupied = 8.

| Class | min cosine | mean cosine | max cosine | at/above 0.9995 |
|---|---:|---:|---:|---|
| exact repeat | 0.99999976 | 1.000 | 1.000 | yes |
| paraphrase / equivalent cue (`repeat_token`) | 0.999775 | 0.999894 | 0.999955 | yes |
| legitimate revision of same item | 0.99999976 | 1.000 | 1.000 | yes |
| similar-but-distinct | 0.8405 | 0.9267 | **0.9705** | no |
| unrelated | 0.9500 | 0.9500 | 0.9500 | no |

Distinct-item max cosine 0.9705 < 0.9995. Same-item revision remains above threshold. Interpretable Cpsi test: **yes**. Geometry blocked: **false**. Threshold **not moved**. Paraphrase here is `repeat_token` equivalent cue, not claimed as semantic abstraction.

### TASK 9 — governing revision gate (held-out)
Metric variants `{revision, conflict, delayed_correction, partial_cue_update}` weighted by n. Exception scored separately.

| Condition | Weighted revision/update accuracy | Exception |
|---|---:|---:|
| trained/ported Cpsi ON | **1.000** | 0.933 |
| same-checkpoint lesion (Cpsi → Fixed Raw Commit) | 0.567 | 0.933 |
| separately executed raw-commit baseline | 0.567 | 0.933 |

- Cpsi − raw = **0.433** ≥ 0.25
- Cpsi − lesion = **0.433** ≥ 0.25
- Exception non-degraded vs raw (equal 0.933). Load-8 exception cell 0.875; loads 1/2/4 = 1.0. `n_revisions=0` on exception cells (exception does not overwrite).
- Lesion CSV SHA-256 equals raw-commit CSV SHA-256 (`306af160…`): same-checkpoint lesion is byte-identical to the separately executed raw path on this holdout.
- Unrelated bindings remain 1.0 on Cpsi revision cells.
- `max_touched=1` on every Cpsi transition.

### TASK 10 — locality / slot surgery
- Targeted revision: cosine ≈ 1.0, overwrite, ok.
- Sham revision: accuracy 1.0, ok.
- Similar-but-distinct: cosine 0.778, **no** false overwrite, ok.
- Unrelated item: cosine 0.742, **no** false overwrite, ok.
- Whole-E wrong donor: accuracy 0.0, ok (destroys binding).
- Targeted revised-slot donor: local, ok.
- Untouched unselected slots remain byte-identical.

### TASK 11 — basic E regression
- R01 oracle canary: `SELECTIVE_PASS`
- Forward-writer E basic binding (E01 holdout plain): load 1 = 1.0; load 4 = 1.0; load 8 = 1.0. Frozen min 0.95.
- Similar-key n=8: **0.75** (prior floor 0.75; frozen min 0.70). Not tuned against.

### TASK 12 — fresh-process compact restore
- Parent PID 408289 → worker PID 409673.
- State hash match: `699bb6fda77f0bd772ecadc7e013874c30a49a49c451865b3b94c13332262a76`.
- logits_max_abs = 0.0. parent_pred = worker_pred = 21933. parent_unrelated_pred = worker_unrelated_pred = 28288.
- Revised answer persists. Unrelated answer persists.
- Worker did not receive provenance. Native 4096 absent. Hidden carriers: none.

### TASK 13 — static Cpsi comparator
Ported/trained Cpsi and deterministic `cosine ≥ 0.9995 → overwrite` are functionally identical on this substrate. Cpsi revision function still **PASS**. Report: `learned_cpsi_parameter_utility = NOT_EARNED`. Do not keep additional learned complexity on the basis of novelty. Comparator was descriptive, not a governing gate.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | E01 compact writer still functional; basic E 1.000 |
| Multi-binding / interference | PASS | similar-key n=8 remains 0.75 |
| Selective revision | PASS | governing 1.000 vs raw/lesion 0.567; locality ok |
| Contextual retrieval | N/A | S / context gate OFF |
| Null/trust suppression | N/A | R = always-use-E |
| Admission/retention | N/A | always-write / no-op |
| F complementary utility | N/A | F OFF |
| Hard restore | PASS | TASK 12 |
| Donor/component intervention | PASS | TASK 10 |
| History-conditioned acquisition | N/A | not in scope |
| Naturalistic utility | N/A | nonce engineering holdout only |
| Learned-router utility | NOT EARNED | E01 pin; router frozen |
| Learned Cpsi parameter utility | NOT EARNED | TASK 13 |

## Failure localization / autopsy
- No failing dependency. Match geometry interpretable at 0.9995. Reader canary still `SELECTIVE_PASS`. E01 compact writer remains functional. Cpsi overwrite is local (`max_touched=1`). Same-checkpoint lesion shows causal use. Compact restore passes. Provenance is not a hidden carrier.
- Learned Cpsi scalars did not earn unique necessity versus a fixed cosine threshold. Pass is still earned. Learned-Cpsi-parameter utility is not earned.
- Primary: **8B_CPSI_REVISION_PORTABILITY_PASS**
- Classes B–G were not entered. No other class was invented after scores.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Failed-run spend |
|---|---:|---:|---:|---:|---:|
| local / NVIDIA GeForce RTX 4090 | 0.195802 | not estimated | 0.0 pending | 16394569728 | 0.0 |

- Wall time: 704.889 s
- Cumulative rental: **$42.34** (unchanged; `$8.12` not added again)
- Hard ceiling: $200.00. Remaining: $157.66
- OpenRouter: not used
- Charged USD: **not estimated**

## Artifact manifest
| Artifact | Bytes | SHA-256 | Git tracked? |
|---|---:|---|---|
| registration.json | 6307 | 1e0baba6dd895f2284f848ddfb4bf24e143eeb9d999cd75feeddbb0a5e46c111 | yes |
| e01_pin.json | 1286 | 440018886e11de365e382c4fb948e70e222a5a3bc69000e3799720d8325e5534 | yes |
| cpsi_training_manifest.json | 3253 | c07d9ff10a033527e866af8cbc8fc3881d4b5029839b10d5e0fd937b52b4d78b | yes |
| match_geometry.json | 15214 | 2ae4af3a0359c87c0d3442d55320020b80f42659650d235e83018d85574b0e24 | yes |
| revision_results.csv | 1781 | 39fb308ab5e9cec38ac08e51bb00855b425da001c754ce7c2329277758af1a21 | yes |
| cpsi_lesion.csv | 1764 | 306af160c95bb98d2c37451c661a52daf98a4c72c02b63e67a895c2c52773e26 | yes |
| raw_commit_baseline.csv | 1764 | 306af160c95bb98d2c37451c661a52daf98a4c72c02b63e67a895c2c52773e26 | yes |
| exception_results.csv | 427 | e81cf78ccff0a58fff945bc4b11bc966857ec23faae59a3fa5b67ea609c89ce2 | yes |
| locality_results.csv | 130149 | 28c59642510f81825ef529049b81231498b3e4609f1c5d352a1db290113be4c4 | yes |
| basic_e_regression.csv | 203 | 666eee7a6734bc106c5f7d98e43d27090fb3724676e88b1099da30558564c28a | yes |
| similar_key_regression.csv | 132 | de43a30d1eba43837ac3c1da86f834d2397099042faaadc819590d1eb8426f95 | yes |
| slot_interventions.csv | 319 | 53eaab91fdf1aeaf8efb9efbf80b65c85e332e2aac6b82bc083ba0ddb90e1df7 | yes |
| provenance_audit.json | 498 | e43f7bd03d9607c9758248778a272ef4090e79bfcf8bc62cb8ff8aa4b26d7b10 | yes |
| compact_boundary_audit.json | 497 | 589040ddd319f17900454c3d8447c17a9dd3fdac55234e825a264347a6c2487b | yes |
| restore_replay.json | 559 | 2a00c1716725ecf6dfce7320d4e3536246ee0f40049a59dd474483f9e26a4de8 | yes |
| oracle_reader_regression.json | 309 | 18659a4346525540849501504ed837b372b5dbb1c5736a4c2708ff259f9e014e | yes |
| state_census.json | 1663 | e5e5ef210be84f7bfcfd42e62128b081221107aed9735493387c8129cec8b260 | yes |
| hidden_carrier_audit.json | 338 | 38ae61109a044a6a47eb8d93d6076f6f570801a8e1576edd5bb214f06e0de89f | yes |
| resource_snapshot.json | 489 | 3a83481991bd0b67547a3d2bb090a5dd8356e6c4294f4c50d2fc94df17fa739e | yes |
| scientific_classification.json | 2001 | d5a18ce8cc4b23afe759857280513a846183c9fa04b0f3ff57c94121bea96581 | yes |
| next_stage_readiness.json | 480 | 8384c9900842adc9d0be6e6f5bffaf72f08e75f2ab12b5b5e2bf43827b9b6847 | yes |
| summary.json | 525 | 4c7a3ef67a0da0610dd6009d7131c747aef3a66bec694717b659e1424241c2af | yes |
| cpsi_static.pt | 2117 | a2018bc51d8ade132b37511be89125d2d9c9c8a5347e7596a9a7c3d9259defec | **no** (hashed; outside ordinary Git) |
| manifest.json | 6039 | 450e03901aed367e19fbbd868942365fdafe8f0910a28c4de5f5b4bc675ad347 | yes |

## Deviations / decisions
- Paraphrase / equivalent-cue class uses `repeat_token` (registered), not a free paraphrase generator. Do not claim semantic abstraction from cosine ≥ 0.9995.
- Compact inherited bytes are 131456, same E-only census as E01 (S OFF). Recomputed from tensors; not copied from R01 131584.
- Learned Cpsi scalars moved slightly under Adam but remain functionally identical to the fixed 0.9995 overwrite rule. Pass is still earned. Learned-Cpsi-parameter utility is not earned.
- Same-checkpoint lesion CSV is SHA-identical to the separately executed raw-commit CSV on this holdout.
- Decision-record ID: none allocated.

## Gate decision
- Work-package acceptance: **PASS**
- Primary: **8B_CPSI_REVISION_PORTABILITY_PASS**
- Selective revision / boundary consolidation capability has ported to the 8B feasibility branch.
- What this does **not** mean:
  - General semantic consolidation has not been shown
  - Canonical RESA has not migrated to 8B
  - S has not ported
  - Governance has not succeeded
  - MemoryTrap suppression has not succeeded
  - FEVG is not authorized
  - Learned Cpsi parameters are not uniquely necessary
  - History-conditioned acquisition is not solved
  - F12 is not authorized
  - Schema 0.3 is not installed
  - C01 release candidate is not frozen

After A, return for external review. The next dependency would be **S context/access portability**, not governance/FEVG yet.

## Next-step readiness
- Ready for next work package: **no** (this run does not implement the next package)
- External review may consider: S context/access portability on this 8B feasibility branch
- Authorized next work package in this run: none
- `next_stage_readiness.json`: `authorizes_s_context_access_portability=true`; FEVG / canonical migration / schema 0.3 / F12 / MemoryTrap training remain false
- Blocking items remaining for canonical G01:
  1. `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP` on live 0.6B G01
  2. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` (separate from this Cpsi pass)
  3. S context/access portability is not itself qualified here
- **DO NOT PORT S IN THIS RUN. DO NOT MIGRATE. DO NOT TRAIN FEVG. DO NOT INSTALL LIVE SCHEMA 0.3. DO NOT OPEN PROMOTED DATA. DO NOT IMPLEMENT F12.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F2-C01",
  "status": "PASS",
  "primary": "8B_CPSI_REVISION_PORTABILITY_PASS",
  "starting_commit": "ae03b5636af3f48291b9b108d15ae8f979f3a3ac",
  "implementation_or_evidence_commit": "999d99c495366d49bda96d391e70f7b5995b5d29",
  "e01_evidence_commit": "e56fb375dabcc73e628c05bec3f10e634d9db9f1",
  "e01_report_commit": "ae03b5636af3f48291b9b108d15ae8f979f3a3ac",
  "e01_primary": "8B_E_WRITER_PORTABILITY_PASS",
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
  "holdout_namespace": "resa-full-g01-d01f2-c01-engineering-holdout-v0.1",
  "governing_seed_offset": 66000,
  "revision_accuracy": 1.0,
  "raw_commit_accuracy": 0.5666666666666667,
  "lesion_accuracy": 0.5666666666666667,
  "revision_lift_vs_raw": 0.43333333333333335,
  "lesion_drop": 0.43333333333333335,
  "exception_accuracy": 0.9333333333333333,
  "exception_raw_accuracy": 0.9333333333333333,
  "geometry_blocked": false,
  "match_min_cosine": 0.9995,
  "distinct_item_max_cosine": 0.9705074429512024,
  "learned_cpsi_parameter_utility": "NOT_EARNED",
  "learned_router_utility_earned": false,
  "canary": "SELECTIVE_PASS",
  "basic_e_accuracy": 1.0,
  "similar_key_n8_accuracy": 0.75,
  "restore_ok": true,
  "hidden_carrier_scan": "PASS_declared_only",
  "compact_state_bytes": 131456,
  "hard_ceiling_bytes": 262144,
  "native_4096_present": false,
  "schema_0_3_installed": false,
  "authorizes_s_context_access_portability_review": true,
  "authorizes_backbone_migration": false,
  "authorizes_fevg": false,
  "authorizes_c01_release_candidate": false,
  "authorizes_f12": false,
  "trained_fevg": false,
  "migrated": false,
  "opened_61000": false,
  "f12_implemented": false,
  "enable_S": false,
  "enable_F": false,
  "enable_Cpsi": true,
  "p_sep": false,
  "sealed_encode_value_scale": 50.0,
  "value_path": "ALT-B_svd_last_mlp_down_proj_tied",
  "key_path": "pca_unembed_tied_cosine_top1_v1",
  "router": "IndependentScoreTopKRouter_Linear_1024_32",
  "router_checkpoint_sha256": "e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a",
  "cpsi_checkpoint_sha256": "a2018bc51d8ade132b37511be89125d2d9c9c8a5347e7596a9a7c3d9259defec",
  "cpsi_weights": {
    "match_bias": -9994.890625,
    "match_scale": 10000.109375,
    "residual_scale": 0.0
  },
  "alt_b_w_down_sha256": "325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a",
  "pca_w_down_sha256": "b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342",
  "resource_delta": {
    "accelerator_hours": 0.1958024544374914,
    "wall_time_s": 704.888835974969,
    "failed_run_compute_hours": 0.0,
    "charged_usd_status": "pending_user_observed_billing",
    "charged_usd_not_estimated": true,
    "user_observed_cumulative_rental_usd": 42.34,
    "prior_8_12_reconciliation_already_recorded": true,
    "remaining_to_hard_stop_usd": 157.66,
    "peak_vram_bytes": 16394569728,
    "gpu_name": "NVIDIA GeForce RTX 4090"
  },
  "ready_for_next_work_package": false,
  "port_s_in_this_run": false
}
```
