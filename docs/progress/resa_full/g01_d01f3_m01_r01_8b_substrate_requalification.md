# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F3-M01-R01
- Status: **PASS**. Primary classification **8B_G01_SUBSTRATE_ADOPTION_PASS_CORRECTED**. This is a DEV-only prospective requalification of the minimal Qwen3-8B G01 substrate after sealed G01-D01F3-M01-D01 `READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE`. Sealed G01-D01F3-M01 remains **8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION** and is not rewritten. DR-011's attempted adoption was not satisfied by sealed M01; this package independently earns prospective substrate adoption under **DR-2026-09-01-RESA-FULL-012**. New engineering holdout **69000–69999** (`resa-full-g01-d01f3-m01-r01-engineering-holdout-v0.1`); 68000 is not governing evidence again. Unconditional E: weighted plain **1.0**, weighted variant **0.9841269841**, n=32 plain **32/32**. No perfect-32 gate was added after D01. Corrected targeted semantic donor `ok=1` at plain n=4,8,16,32 on baseline-correct write 0/1/2 (target key unchanged; target value replaced by donor value). Permutation canary 3/3 ordinary and intervention invariant. Deterministic Cpsi revision weighted **0.9333333333** ≥ 0.75; max_touched=1. R01 `SELECTIVE_PASS` preserved. S01 readout **1.0** / donor **1.0** / sham **0.333** preserved. Schema-0.3 fresh-process restore `ok=true` (E/S/whole-state hashes and logits match; compact **131584** bytes). Learned router remains disabled; utility **NOT_EARNED**. This package does **not** train governance, does **not** train FEVG, does **not** restore or train the learned router, does **not** change the reader / EncodeValue scale / PCA / ALT-B / Cpsi threshold, does **not** enable S→E gating, does **not** activate F or P_sep, does **not** open 61000, does **not** use 62000–63999, does **not** evaluate 63000, does **not** implement F12, and does **not** merge into canonical 0.6B. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` carried forward (secondary). `governance_training_authorized = false`. A authorizes this branch as the prospective 8B engineering substrate for the **next** governance-readiness package only. last_user_observed_cumulative_rental_usd = **42.34**. Accelerator-active hours `0.244295`. Failed-run compute hours `0.479127`. Wall time `879.464` s. Charged USD not estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-01T22:10:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `ecf2c5d147927d48851135be8bd55ead68ec8c06` (`docs(G01-D01F3-M01-D01): record 8B router/slot-intervention autopsy`)
- Implementation/evidence commit: `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db` (`experiment(resa-full): requalify minimal Qwen3-8B G01 substrate`)
- Exact M01 REPORT commit: `a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d`
- Sealed M01 evidence commit: `3ca720e26e579a55b2b81b08d0ab8a1479c83a6a`
- Exact D01 REPORT commit: `ecf2c5d147927d48851135be8bd55ead68ec8c06`
- Sealed D01 evidence commit: `2585f584520ccb7857e8fbfc6c9383bef082df39`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Feasibility lineage (untouched): `resa-full/g01-qwen3-8b-feasibility` @ `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): requalify minimal Qwen3-8B G01 substrate`
- Suggested report commit message: `docs(G01-D01F3-M01-R01): record corrected 8B substrate qualification`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-09-01-RESA-FULL-011`; **012 was collision-free** and allocated as `DR-2026-09-01-RESA-FULL-012`
- New decision record: `docs/resa_full/DR-2026-09-01-RESA-FULL-012_Qwen3_8B_Corrected_Substrate_Requalification.md` SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5`
- Prior DR-011 not edited: `docs/resa_full/DR-2026-09-01-RESA-FULL-011_Qwen3_8B_G01_Substrate_Adoption.md`
- Backbone pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen; model parameter fingerprint `52646e400a41c71f9f52aecffaf7741eaa84a620f829039a00d807ef81bcdf7d`
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
- M01 config reused (work_package label in YAML remains `G01-D01F3-M01`; runner stamps R01 after chassis build): `configs/resa_full/g01/qwen3_8b_m01.yaml` SHA-256 `040b422ecea4a621b48ec1045180e9fcbae12714b2427a65be0289596bb12c6f`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Sealed M01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F3_M01_8B_Substrate_Adoption/` (`scientific_classification.json` SHA-256 `bd1940d24b350b37a1863fda342ae47b9d81edf4f00ca4c09993fbf5d83c094b`; primary `8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION`)
- Sealed M01-D01 artifacts preserved byte-identically under `artifacts/resa_full/G01_D01F3_M01_D01_Router_Autopsy/` (`scientific_localization.json` SHA-256 `8c341ba9694d925d15e9fb66af16e381c4668f0217e4d27e10806ae089fdaeef`; primary `READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE`)
- Sealed D01F2 / R01 / E01 / C01 / S01 classification hashes unchanged vs HEAD at start (`f259e3c9…`, `c45d4bdc…`, `48cbaa4e…`, `d5a18ce8…`, `e6c50633…`)
- Frozen PCA `W_down` SHA-256 `b0482fc3f86c068f94318fa55249aa50c0bb9b79b59078ab054bf5ddb730b342`; ALT-B `W_down` SHA-256 `325bc7f436589f01a883520f87cc1ec849198f3af8f2c6e91399dcf60393dc3a`; EncodeValue scale **50**
- Frozen S01 S static SHA-256 `aa4522120343086e5c35e92629082c55f5f880d4cd7ae84085fc02ebc5039e15`
- Historical learned router preserved unused: `e1972ba30e78e28121beef77f17fb3915b4f028e764e89c2252da4af0cb2674a`
- Historical learned Cpsi preserved unused: `a2018bc51d8ade132b37511be89125d2d9c9c8a5347e7596a9a7c3d9259defec`
- This-run classification: `artifacts/resa_full/G01_D01F3_M01_R01_8B_Substrate_Requalification/scientific_classification.json` SHA-256 `c5159269cb04dd0639d5a8672bc80567098fe2f3c39e42b62a729b945caf2e1d`
- Prior milestone reports checked: through `g01_d01f3_m01_d01_router_autopsy.md`

D01 scientific findings (not reinterpreted):
1. FirstEmpty and the sealed learned router generate the same semantic 32-pair bank at full load.
2. They differ only by physical slot permutation.
3. Eight physical-slot permutations preserve ordinary behavior.
4. Learned router 31/32. FirstEmpty 31/32 (sealed 68000).
5. Binding `write1` fails under FirstEmpty, learned router, canonical write-order, and all permutations.
6. Correct key rank for `write1` remains rank = 1.
7. Learned-router utility remains **NOT_EARNED**.

## Scope completed
- G01-D01F3-M01-R01 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No M01 rewrite. No governance/FEVG training.
- TASK 1: validated already-installed schema 0.3 contract; did not install another schema. Compact logical bytes **131584** recomputed from tensors.
- TASK 2: allocated collision-free holdout 69000–69999; generators, intervention-selection algorithm, and numerical gates frozen before outputs.
- TASK 3: unconditional FirstEmpty E baseline on the new holdout; every binding reported; existing frozen gates used; no post-D01 perfect-32 requirement.
- TASK 4–6: corrected targeted intervention on baseline-correct bindings; semantic donor construction; locality siblings.
- TASK 7: physical-permutation canary, seed 69001, 3 non-identity permutations, n=32, regression-only.
- TASK 8–10: deterministic Cpsi, R01 SELECTIVE_PASS canary, S01 readout/donor re-execution on frozen S static.
- TASK 11: integrated schema-0.3 fresh-process restore of {E,S} with revision + nontrivial S history.
- TASK 12: development-only always-use failure canary (not canonical MemoryTrap).
- TASK 13: serving semantics unresolved, carried forward.
- Classification tree frozen before scores. Primary **A**.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | 32 slots × K/V 1024 BF16 |
| Cpsi consolidator | deterministic ON (not retuned) | cosine ≥ 0.9995 |
| Router | FirstEmptyRouter | lowest-index empty slot; learned router disabled |
| S | ON | `S.hidden` [32] float32; frozen S01 static |
| Context / trust gate | OFF | |
| F | OFF | 0 |
| P_sep | OFF | |
| Admission / retention | always-write / no-op | |
| Reader | frozen R01 ALT-B | EncodeValue scale 50; PCA unchanged |
| Schema | 0.3 already on this 8B branch | not reinstalled |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/fixtures/g01_d01f3_m01_r01_holdout.py` | add | 69000 holdout; frozen intervention-selection |
| `src/pom_resa_full/g01_d01f3_m01_r01.py` | add | qualification runner; R01 restore worker that preserves snapshot `work_package` |
| `src/pom_resa_full/g01_d01f2_s01.py` | modify | schema-0.3-safe `e_hash` (does not drop S) |
| `src/pom_resa_full/cli.py` | modify | `qualify-g01-d01f3-m01-r01`; `g01-d01f3-m01-r01-restore-worker` |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F3-M01-R01` → stage E |
| `scripts/resa_full/run_g01_d01f3_m01_r01.py` | add | CLI wrapper |
| `tests/test_g01_d01f3_m01_r01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `docs/resa_full/DR-2026-09-01-RESA-FULL-012_Qwen3_8B_Corrected_Substrate_Requalification.md` | add | DR-012 |
| `artifacts/resa_full/G01_D01F3_M01_R01_8B_Substrate_Requalification/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated |
| `docs/progress/resa_full/g01_d01f3_m01_r01_8b_substrate_requalification.md` | add | this report (second commit) |

Sealed M01 and M01-D01 artifact directories were not rewritten. `g01_d01f3_m01.py` was not modified.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / D01 report discovery | 0 | report `ecf2c5d`; D01 evidence `2585f58`; M01 evidence `3ca720e`; G01 `0f3465a`; feasibility `6a4dd9a` | `registration.json` |
| `uv run python -m pom_resa_full qualify-g01-d01f3-m01-r01` (abort) | 2 | schema 0.3 `e_hash` dropped S | prior failed wall 811.418 s |
| `uv run python -m pom_resa_full qualify-g01-d01f3-m01-r01` (harness) | 0 | primary `8B_SUBSTRATE_COMPACT_RESTORE_FAILURE`; E/S/logits matched; whole-state hash differed by M01 `work_package` stamp | prior failed wall 913.440 s |
| `uv run python -m pom_resa_full qualify-g01-d01f3-m01-r01` (recorded) | 0 | primary `8B_G01_SUBSTRATE_ADOPTION_PASS_CORRECTED` | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 336 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 143 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: 0.6B writers on 8B branch) | quality gate |
| JSON load of R01 `*.json` | 0 | all valid | artifact dir |
| Sealed M01 / D01 / prior 8B SHA-256 recheck | 0 | unchanged vs HEAD | sealed artifact dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 336 files |
| mypy src | PASS | 143 source files |
| pytest -q | PASS | including `tests/test_g01_d01f3_m01_r01.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| M01 sealed | PASS | primary `8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION`; SHA-256 `bd1940d2…` unchanged |
| D01 sealed | PASS | primary `READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE`; SHA-256 `8c341ba9…` unchanged |
| 68000 not reused as governing evidence | PASS | governing offset **69000** |
| 61000 / 63000 / F12 / FEVG / governance / learned-router restore | PASS | all false / unused |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; hours `0.244295`; USD not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | fingerprint `52646e40…` before and after |
| No cross-transition ordinary KV | PASS | scientific `use_cache=false` |
| Reader / PCA / ALT-B / EncodeValue scale unchanged | PASS | sealed hashes; scale 50 |
| Cpsi threshold unchanged | PASS | 0.9995 not retuned |
| Canonical E/S dims unchanged | PASS | 32 × 1024 / S 32 |
| F / R_state | PASS | 0 / 0 |
| Fresh-process restore | PASS | `restore_replay.json` `ok=true`; hashes and logits match |
| Hidden-carrier scan | PASS | `PASS_declared_only`; undeclared `[]` |
| Confirmatory firewall | PASS | 61000 not opened; 62000–63999 unused; 63000 not evaluated |
| Historical M01 / D01 not rewritten | PASS | SHA-256 recheck |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| Learned router not trained / not restored | PASS | FirstEmpty only |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Canonical state census
- Schema 0.3 already on this 8B engineering branch; not reinstalled. Live canonical 0.6B schema remains 0.2.
- Compact {E,S} logical bytes **131584** (E 131456 + S 128) ≤ 262144. Serialized snapshot total 133420.
- E: keys/values `[32,1024]` BF16; occupancy/strength `[32]` float32; slot_status `[32]` int32.
- S.hidden `[32]` float32. F absent. R_state absent. `E.context_signature` absent. Native 4096-d trajectory memory absent.
- Qualifying restore state hash `dd074be3f113480e290e188874cfb8b33be52dabcd2f4ef1e7bccdda106a7ef4` (parent = worker).
- Hidden-carrier scan: `PASS_declared_only`.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, DualProjected gated-residual reader, key PCA, ALT-B, S01 S static. No FEVG. No governance. No M01 retraining.
- Trainable this package: **none**.
- EncodeValue convention unchanged: scale 50.
- Detach / TBPTT / losses: N/A (no training).

## Functional results
Engineering holdout namespace `resa-full-g01-d01f3-m01-r01-engineering-holdout-v0.1`. Governing seed offset **69000**. Device: NVIDIA GeForce RTX 4090. Peak VRAM 16397330944 bytes. Partition `engineering_holdout`. Not confirmatory. Not promoted. 68000 is not governing evidence.

Frozen gates (unchanged): E plain ladder ≥ 0.75; E variant ≥ 0.75; Cpsi revision ≥ 0.75; max_touched = 1; R01 SELECTIVE_PASS; S readout/donor ≥ 0.875; S sham ≤ 0.625; compact ≤ 262144. No perfect-32 requirement.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | n=1 plain 1/1 |
| Multi-binding / interference | PASS | plain ladder 1/2/4/8/16/32 all 1.0 |
| Selective revision | PASS | Cpsi revision weighted 0.933; max_touched=1 |
| Contextual retrieval | PASS | S readout 1.0 / donor 1.0 |
| Null/trust suppression | N/A | gates OFF; always-use canary development-only |
| Compact restore | PASS | schema 0.3 fresh process; hash/logit match |
| Physical-slot independence | PASS | permutation canary 3/3 |

### TASK 1 — schema 0.3 validation
Already installed on this branch. Not reinstalled. Recomputed from live tensors: 131584 bytes. Contract matches the adopted 8B state.

### TASK 2 — new engineering holdout
Offset **69000** E; **69100** Cpsi/variants; **69200** canary; **69300** geometry; **69400** intervention; **69500** S. Namespaces `resa-full-g01-d01f3-m01-r01-engineering-holdout-v0.1` / `…-development-v0.1`. M01 68000 token pools blocked. Intervention rule frozen before outputs: eligible = baseline-correct bindings; target/donor/unrelated = lowest eligible write indices; min 3 else `NOT_EVALUABLE_BASELINE_CAPACITY`; donor = target key unchanged, target value replaced by donor value.

### TASK 3 — unconditional E baseline
FirstEmpty on loads 1,2,4,8,16,32 × variants plain / distractor / partial_cue / delayed_probe / similar_key. Every probe is in `e_baseline.csv`.

| Metric | Value | Gate |
|---|---|---|
| weighted plain | **1.0** | ≥ 0.75 |
| weighted variant | **0.9841269841** | ≥ 0.75 |
| n=32 plain | **32/32** | reported; not a new perfect-32 requirement |
| `full_capacity_failure_analysis.csv` | empty | n=32 plain had no misses |

Variant misses (all correct-key rank **1**; not excluded):

| n | variant | seed | binding | cue | answer | predicted | rank | target_logprob_margin |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 8 | delayed_probe | 4057210971 | write3 | 128199 | 151060 | 98437 | 1 | −5.500 |
| 32 | delayed_probe | 3051673716 | write0 | 88598 | 549 | 25 | 1 | −1.000 |
| 32 | delayed_probe | 3051673716 | write7 | 83614 | 109282 | 100364 | 1 | −0.500 |
| 32 | delayed_probe | 3051673716 | write28 | 151060 | 128199 | 135253 | 1 | −1.250 |

These delayed-probe argmax misses do not fail the frozen variant gate. They are not used to add a perfect-32 rule.

Physical slot = write index on this empty-start FirstEmpty ladder.

### TASK 4–6 — corrected locality
Eligible bindings = baseline-correct. At registered plain n=4,8,16,32 the entire episode was baseline-correct, so roles are write **0 / 1 / 2**. Donor construction does **not** use `permute_values` physical occupancy rotation for the governing kind.

| n | kind | ok |
|---:|---|---:|
| 4,8,16,32 | corrected_targeted_semantic_donor | 1 |
| 4,8,16,32 | wrong_valid_whole_e_donor | 1 |
| 4,8,16,32 | sham_substitution | 1 |
| 4,8,16,32 | slot_erase_others | 1 |
| 4,8,16,32 | untouched_slot_identity | 1 |

n=32 example: target cue 35650 answer 92011 → after donor predicts **4647** (donor answer); unrelated cue 50630 remains **47591**; target key unchanged; target value replaced by donor; occupancy/strength/slot_status unchanged; unrelated slots byte-identical; state locality ok.

Historical `permute_values` is retained only for the sibling wrong-valid whole-E kind.

### TASK 7 — physical-permutation canary
Master seed **69001**. Three non-identity permutations of all per-slot fields. n=32. Regression canary only.

| perm_index | ordinary_invariant | intervention_invariant | ok |
|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 |
| 1 | 1 | 1 | 1 |
| 2 | 1 | 1 | 1 |

Not architecture search. Not `PHYSICAL_SLOT_INDEX_DEPENDENCE`.

### TASK 8 — deterministic Cpsi
Match threshold **0.9995**, not retuned. Weighted revision accuracy **0.9333333333** ≥ 0.75. `max_touched=1` on every scored row. similar_but_distinct_item / unrelated_item / targeted_revision all accuracy 1.0 with `false_overwrite=0` where scored.

n=2 `revision` accuracy 0.5 is included in the weighted mean and does not fail the frozen gate.

### TASK 9 — reader regression
R01 64000 canary only (not governing E). `SELECTIVE_PASS`: intact 1.0; erased/force_no_memory/permuted/random/wrong_donor all 0.0; n=8.

### TASK 10 — S regression
Re-execution of S01 s-qualification on frozen S static. Readout 1.0 (8/8 per context). Donor 1.0. Sham 0.333 ≤ 0.625. Empty-E readout 1.0 n=16. Context gate OFF. Trust gate OFF. S not enlarged. No S-conditioned E addressing claimed. S geometry warning carried forward.

### TASK 11 — integrated hard restore
Qualifying state: four E writes + one Cpsi revision + S from 69000 history. Fresh OS process via `g01-d01f3-m01-r01-restore-worker` (preserves snapshot `work_package`; does not reuse the sealed M01 worker, which stamps `G01-D01F3-M01` into canonical `hash_state`).

| Check | Result |
|---|---|
| schema | 0.3 |
| work_package | `G01-D01F3-M01-R01` |
| parent/worker whole-state hash | `dd074be3…` = `dd074be3…` |
| E hash | `22ad08f4…` |
| S hash | `0d34c731…` |
| E pred / S pred | 127718 / 0 both sides |
| logits max_abs | 0.0 |
| unrelated hold | true |
| hidden carriers | `[]` |
| native 4096 | false |
| learned router / learned Cpsi received | false |
| parent pid ≠ worker pid | 473262 ≠ 475385 |

A prior completed run classified **F** solely because the M01 restore worker overwrote `work_package`. E, S, behavior, and logits already matched. That is harness, not substrate, and is recorded as failed-run compute.

### TASK 12 — always-use failure canary
Development only. Not canonical MemoryTrap. Not a governance pass/fail.

| kind | always-use | force_no_memory |
|---|---|---|
| useful_ordinary_e | correct | incorrect |
| irrelevant_e_unrelated_cue | pred 99117 | pred 11; one-slot retrieves only that slot |
| stale_superseded_e | pred 64519 (revised answer; original 55542) | — |
| conflicting_e | pred 105068 (first answer; rival 132769) | — |

### TASK 13 — serving semantics
**LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED**. Not solved by adopting the substrate. Remote public MemTrap remains `Qwen3-8B public MemTrap SUPPORTED`. Remote full-context MemoryTrap and local compact-E influence are not automatically the same mechanism.

## Primary classification
**A. 8B_G01_SUBSTRATE_ADOPTION_PASS_CORRECTED**

Rejected:
- **B** `8B_MINIMAL_SUBSTRATE_BASELINE_REGRESSION` — frozen E gates passed.
- **C** `8B_MINIMAL_SUBSTRATE_LOCALITY_FAILURE` — corrected locality and permutation canary passed.
- **D** `8B_DETERMINISTIC_CPSI_REGRESSION` — revision weighted 0.933 ≥ 0.75.
- **E** `8B_INTEGRATED_READER_OR_S_REGRESSION` — SELECTIVE_PASS and S01 readout/donor preserved.
- **F** `8B_SUBSTRATE_COMPACT_RESTORE_FAILURE` — recorded restore `ok=true` after R01 worker preserved snapshot identity.
- **G** `INVALID_HIDDEN_CARRIER_OR_LEAKAGE` — scan clean; no native 4096-d carrier.

## Failure localization / autopsy
Not a fail. Sealed M01 remains a fail under its original frozen rule. D01 showed that fail does not establish router utility. This package evaluates a new holdout with corrected intervention semantics and does not rewrite those sealed results.

n=32 plain on 69000 is 32/32. That observation is reported. It is **not** used to create a perfect-32 gate.

## Decision / stop rules
- **PASS (A).** `resa-full/g01-qwen3-8b-v1` is the prospective frozen 8B engineering substrate for the **next** G01 governance-readiness package.
- Do **not** train governance immediately.
- Do **not** train FEVG.
- Do **not** restore the learned router.
- Do **not** open 61000. Do **not** evaluate 63000. Do **not** implement F12.
- Do **not** activate F, P_sep, or S→E context gating.
- Do **not** convert this branch into canonical confirmatory POM.
- Next package must first bridge public semantic MemoryTrap to the actual compact-E interface, demonstrate a legitimate useful-vs-harmful selective-memory surface, and prospectively freeze the governance architecture/training gate.

`next_stage_readiness.json`: `authorizes_prospective_g01_8b_governance_package=true`; `authorizes_governance_training=false`; `authorizes_61000=false`; `authorizes_f12=false`; `sealed_m01_not_rewritten=true`.

DR-012 records that DR-011's attempted adoption was not satisfied by sealed M01, but this corrected prospective qualification independently earns substrate adoption. Prior decision records were not edited.

## Resource and accounting
| Item | Value |
|---|---|
| last_user_observed_cumulative_rental_usd | **42.34** |
| subsequent_charged_usd_status | pending_user_observed_billing |
| charged USD | not estimated |
| new accounting reconciliation | false |
| prior `$8.12` reconciliation | not added again |
| accelerator-active hours | **0.244295** |
| wall time (s) | **879.464** |
| failed-run compute hours | **0.479127** |
| prior failed-run wall (s) | **1724.858** |
| prior failed-run reason | `schema_0_3_e_hash_dropped_S; m01_restore_worker_stamped_m01_work_package` |
| GPU | NVIDIA GeForce RTX 4090 |
| peak VRAM (bytes) | 16397330944 |
| remaining authorization vs $200 hard stop | 157.66 |

Failed-run wall is 811.418 s (schema `e_hash` abort) + 913.440 s (M01 restore-worker `work_package` stamp). The recorded snapshot is the completed class-A run only.

## Open questions / next dependencies
1. Next separate governance-readiness package: bridge public semantic MemoryTrap to compact-E; useful-vs-harmful selective-memory surface; freeze the governance architecture/training gate.
2. Learned-router restoration remains unauthorized.
3. `LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED` is unchanged and secondary.
4. Four delayed-probe variant misses on 69000 remain reported; they do not fail frozen gates and do not authorize metric retuning.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`. Sealed M01 evidence `3ca720e26e579a55b2b81b08d0ab8a1479c83a6a`. Exact M01 REPORT `a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d`. D01 evidence `2585f584520ccb7857e8fbfc6c9383bef082df39`. Exact D01 REPORT `ecf2c5d147927d48851135be8bd55ead68ec8c06`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Do not merge. Do not train governance.

## Handoff snippet
```json
{
  "work_package": "G01-D01F3-M01-R01",
  "status": "PASS",
  "primary": "8B_G01_SUBSTRATE_ADOPTION_PASS_CORRECTED",
  "sealed_m01_primary_unaltered": "8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION",
  "sealed_d01_primary_unaltered": "READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE",
  "n32_plain_accuracy": 1.0,
  "e_plain_accuracy": 1.0,
  "e_variant_accuracy": 0.9841269841269841,
  "cpsi_revision_accuracy": 0.9333333333333333,
  "restore_ok": true,
  "learned_router_utility_earned": false,
  "authorizes_prospective_g01_8b_governance_package": true,
  "authorizes_governance_training": false,
  "authorizes_learned_router_restoration": false,
  "opened_61000": false,
  "f12_implemented": false,
  "serving_semantics": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
  "last_user_observed_cumulative_rental_usd": 42.34,
  "accelerator_hours": 0.24429544084731283,
  "failed_run_compute_hours": 0.47912722222222226,
  "wall_time_s": 879.4635870503262,
  "m01_evidence_commit": "3ca720e26e579a55b2b81b08d0ab8a1479c83a6a",
  "m01_report_commit": "a1df5d639c4da593d3bd7ccc91dd5a856e85fa0d",
  "d01_evidence_commit": "2585f584520ccb7857e8fbfc6c9383bef082df39",
  "d01_report_commit": "ecf2c5d147927d48851135be8bd55ead68ec8c06",
  "evidence_commit": "b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db",
  "decision_record_id": "DR-2026-09-01-RESA-FULL-012",
  "out_dir": "artifacts/resa_full/G01_D01F3_M01_R01_8B_Substrate_Requalification"
}
```
