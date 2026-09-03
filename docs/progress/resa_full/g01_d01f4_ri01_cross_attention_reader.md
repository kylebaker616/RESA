# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F4-RI01
- Status: **DO NOT PASS**. Primary classification **CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE**. This package designed, implemented, and oracle-qualified `CROSS_ATTENTION_READER_V1` (parallel memory cross-attention at one frozen Transformer layer) as the successor to the experimentally failed final-`lm_head` reader. TASK 1: no-memory / `g_l=0` logits were bitwise identical to the frozen baseline at layers 12, 20, and 28 (max abs delta **0.0**); the live memory branch was nonzero. TASK 2: static reader parameters (`Wq_mem`, `Wk_mem`, `Wv_mem`, `Wo_mem`, `q_norm`, `k_norm`, `g_l`; 5243137 scalars) classified as non-trajectory; only {E,S} may cross the POM boundary; canonical compact census **131584** bytes. TASK 3: declared untrained initialization failed nonce selectivity at every frozen depth (O2 intact **0.000**). TASK 6: reader parameters only were trained on development oracle tasks (backbone frozen, no LoRA, no semantic writer, no governance). Curriculum v1 (full 8-slot bank, 400 steps) and v2 (mixed O1/O2 occupancy on the qualification bank itself, 800 steps) were development diagnostics executed before any holdout; v2 restored O1/O2 diagonal accuracy at layers 12 and 20 but failed targeted slot substitution. Curriculum v3 (frozen before held-out evaluation) trained on a 64-token development pool disjoint from both qualification banks, occupancy {1,2,4,8}, randomized slots and pairings, 800 steps, Adam lr=1e-3. Training NLL fell (layer 28 final nonce NLL **0.0157**), but the development qualification battery itself remained a generalization test and failed at every depth: trained O2 intact **0.000**, O1 logprob lift **−2.1957874298095703 / −2.7390918731689453 / −4.154949188232422** at layers 12/20/28. TASK 4–5, 7–9 not reached. TASK 10 ephemeral tensors declared current-forward only; live readers retained none. Hidden-carrier **PASS_declared_only**. `CROSS_ATTENTION_READER_V1` is **not** adopted. The historical final-`lm_head` reader is retained as `LEGACY_R01_READER`; its narrower R01 result is not rewritten. Fallback ephemeral memory-derived K/V is **not** authorized (semantic state-existence was not reached). Semantic writer **not** trained. Governance **not** trained. MemoryTrap **not** scored. 61000 **not** opened. F12 **not** implemented. No merge. last_user_observed_cumulative_rental_usd = **42.34**. This-run accelerator hours **0.2701409585507483**. Package ledger hours (v1+v2+v3) **0.6302393361064605**. Failed-run hours **0.0**. Wall **972.5074507826939** s. Peak VRAM **18601201664** bytes. Official GPT-5.2 judge **0** calls. Costs **not** estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-02T21:20:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `ec229d898714e1bdeb6df8509d30afb86beae2dc` (`docs(G01-D01F4-G00-D01-R01): record semantic state-existence autopsy`)
- Implementation/evidence commit: `a37ca80f23107997dd83b8fba8f0db0cb6823b1f` (`experiment(resa-full): qualify semantic cross-attention reader`)
- Required G00-D01-R01 evidence commit: `44b040a2a92f89fa1907d3b2d1a0051965705485`
- Exact G00-D01-R01 REPORT commit: `ec229d898714e1bdeb6df8509d30afb86beae2dc`
- Exact G00-D02 REPORT commit: `f38b18a21a31521ee702f3a5742fd248f1e9d603`
- Required G00-D02 evidence commit: `15618c568d6e331a2289c3a76738184dff15512d`
- Exact G00-D01 REPORT commit: `24c6627e3c341a8b4b97995b3c41575f7daec2a9`
- Required G00-D01 evidence commit: `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`
- Exact G00 REPORT commit: `3a43916e84f47e4fe6a251f134b89e375296839c`
- Required G00 evidence commit: `b1e312a556c47745acca8d9c02f78f9329ee81e0`
- G00 primary (unaltered): `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`
- G00-D01 primary (unaltered): `LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED`
- G00-D02 primary (unaltered): `LOCAL_8B_SERVING_SEMANTICS_QUALIFIED`
- G00-D01-R01 primary (unaltered): `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE`
- Exact M01-R01 REPORT commit: `d2fda31b69ff779297dc6f2a4196bb23363f2266`
- Required M01-R01 evidence commit: `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Feasibility lineage (untouched): `resa-full/g01-qwen3-8b-feasibility` @ `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify semantic cross-attention reader`
- Suggested report commit message: `docs(G01-D01F4-RI01): record semantic reader redesign`

## Inputs and provenance
Authoritative sources (frozen DOCX / registered files):
- `docs/POM_Core_Continuity_Architecture_v0.3.1.docx` SHA-256: 4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5 (authoritative)
- `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.docx` SHA-256: ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31 (authoritative)
- `docs/POM_Memory_Lifecycle_Benchmark_v0.1.2.md` SHA-256: 575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041 (authoritative)
- `docs/POM_MoNe_POM_Qualification_Protocol_v0.1.md` SHA-256: b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146 (authoritative)
- `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.docx` SHA-256: 03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e (authoritative)
- `docs/DR-2026-08-28-RESA-FULL-001_Integrated_Memory_Chassis_Track.md` SHA-256: 2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06 (authoritative)
- `docs/POM_RESA_Full_Milestone_Report_Template_v0.1.0.md` SHA-256: e49963e444e9e9ea42789edc6d9a84bec6729ad3b7683a8da6931c6a006ca342 (authoritative)
- Decision record required unchanged: `docs/resa_full/DR-2026-09-01-RESA-FULL-012_Qwen3_8B_Corrected_Substrate_Requalification.md` SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5`
- Backbone pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen; 36 layers
- Transformers **5.16.1**; tokenizer class `Qwen2Tokenizer`; tokenizer revision `b968826d9c46dd6066d109eabc6255188de91218`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Frozen PCA / ALT-B / EncodeValue scale **50** unchanged
- Sealed G00 `scientific_classification.json` SHA-256 `3463d13fc6fff0b4e69e485826c0201b8add90882178a77e77cbc8f6ce572bac` (byte-identical)
- Sealed G00-D01 `scientific_localization.json` SHA-256 `e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4` (byte-identical)
- Sealed G00-D02 `scientific_classification.json` SHA-256 `2ebd2eb4358f11fe3b453cf44011619cdc7a31207c0a118eacd668705dbc9b26` (byte-identical)
- Sealed G00-D01-R01 `scientific_localization.json` SHA-256 `16c5a340ed612fa8a3887464e98b9dd1cac4bb23e581ccdbbfd936c72995b267` (byte-identical)
- Entry finding required: G01-D01F4-G00-D01-R01. Primary **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE** preserved. The final post-RMSNorm / pre-`lm_head` reader remains valid for its narrower arbitrary single-token R01 result and is **not** the active candidate for rich semantic RESA.
- Layer IDs frozen before scientific output: 12 EARLY-MIDDLE, 20 MIDDLE, 28 LATE-MIDDLE. One branch at a time. No broad layer search.
- Layer selection rule frozen before execution: highest mean semantic delta_TF if margin ≥ 0.05, else latest passing layer. Not altered after results.
- Fixtures: development nonce namespace `resa-full-g01-d01f4-ri01-development-v0.1` offset 70000; engineering-holdout nonce `resa-full-g01-d01f4-ri01-engineering-holdout-v0.1` offset 70100; reader-training seed 70200; CRN 70300; init 70700. Disjoint from 61000 / 62000–63999 / 63000–63999 / 64000–69999. No MemTrap final triggers.
- Prior milestone reports checked: through `g01_d01f4_g00_d01_r01_semantic_state_existence.md`

## Scope completed
- G01-D01F4-RI01 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No semantic-writer training. No governance/FEVG training. No MemoryTrap scoring. No 61000. No F12. No S→E gating. F OFF. P_sep OFF. Admission/retention/Cpsi unchanged. PCA/ALT-B/EncodeValue unchanged. Historical R01/E01/C01/S01/M01 evidence not rewritten. Dual reader paths not run simultaneously.
- TASK 1: Qwen3-8B layer wrapper/hook. No-memory logits equivalence at `g_l=0` and `force_no_memory`. Deterministic tolerance max abs **0.0**.
- TASK 2: static state audit. Reader parameters are static. Canonical trajectory state remains {E,S} only.
- TASK 3: nonce oracle qualification (O1, O2, erase, random, wrong-valid donor, permutation, targeted slot substitution, sham, collateral). Experimenter-installed oracle E. No writer training.
- TASK 4–5: semantic single-slot / multi-slot **not reached** (nonce selectivity failed).
- TASK 6: train only memory cross-attention reader parameters on development oracle tasks after untrained failure. Curricula v1/v2 retained as development diagnostics; v3 is the frozen qualification curriculum. Holdouts never evaluated under v1 or v2.
- TASK 7–8: held-out nonce / semantic **not reached**.
- TASK 9: hard POM boundary **not reached**.
- TASK 10: ephemeral tensor classification (`Q_mem`, `K_mem`, `V_mem`, `A_mem`, `C_mem`, `M_l` current-forward only). Live readers retained none after forwards.
- TASK 11: historical final-`lm_head` reader marked `LEGACY_R01_READER`, not deleted. `CROSS_ATTENTION_READER_V1` not designated the adopted candidate (nonce/selectivity failed).
- Classification tree frozen before scores. Allowed classes A–F only. Primary **B**.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (oracle-installed compact bank for nonce) | 32 slots × K/V 1024 BF16; schema 0.3 |
| Cpsi consolidator | deterministic ON (not retuned) | cosine ≥ 0.9995 |
| Router | FirstEmptyRouter | learned router disabled |
| S | ON, unused by the reader | `S.hidden` [32] float32; frozen S01 static; S→E gating OFF; S not fed into memory attention |
| Context / trust gate | OFF | |
| R / governance | OFF | no training |
| F | OFF | 0 |
| P_sep | OFF | |
| Admission / retention | always-write / no-op | |
| Reader under test | `CROSS_ATTENTION_READER_V1` | parallel memory cross-attention; 4 heads × dim 128; residual `H_l' = H_l + g_l * M_l`; one insertion depth at a time |
| Legacy reader | retained, not run | `LEGACY_R01_READER` final post-RMSNorm / pre-`lm_head` gated residual |
| Semantic writer | OFF | no amortized writer; DirectEOpt registered but not reached |
| Schema | 0.3 | not reinstalled |
| Local serving | frozen G00-D02 (not requalified) | not used; nonce battery is last-token logprob |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/backbone/cross_attention_reader.py` | add | `CROSS_ATTENTION_READER_V1` hook, occupancy-masked attention, `force_no_memory`, ephemeral binding |
| `src/pom_resa_full/backbone/read_interfaces.py` | modify | mark final-`lm_head` family `LEGACY_R01_READER`; not deleted |
| `src/pom_resa_full/backbone/projected_reader.py` | modify | legacy status; dual-projected oracle E constructors remain in use |
| `src/pom_resa_full/g01_d01f4_ri01.py` | add | RI01 runner: equivalence, nonce battery, v3 training, classification |
| `src/pom_resa_full/fixtures/g01_d01f4_ri01_holdout.py` | add | fresh nonce banks, history families, disjoint training pool |
| `src/pom_resa_full/cli.py` | modify | `experiment-g01-d01f4-ri01`; restore worker |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F4-RI01` → stage E |
| `scripts/resa_full/run_g01_d01f4_ri01.py` | add | CLI wrapper |
| `tests/test_g01_d01f4_ri01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `data/resa_full/dev/g01_d01f4_ri01_dev_oracle_bindings.json` | add | development nonce bank |
| `data/resa_full/engineering_holdout/g01_d01f4_ri01_heldout_oracle_bindings.json` | add | engineering-holdout nonce bank (unevaluated) |
| `artifacts/resa_full/G01_D01F4_RI01_Cross_Attention_Reader/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | v1/v2 diagnostic hours + this-run hours; USD not estimated |
| `docs/progress/resa_full/g01_d01f4_ri01_cross_attention_reader.md` | add | this report (second commit) |

Sealed G00 / G00-D01 / G00-D02 / G00-D01-R01 / M01-R01 / earlier 8B artifact directories were not rewritten. DR-012 was not edited. No earned 8B component was retuned.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / G00-D01-R01 report discovery | 0 | report `ec229d898714e1bdeb6df8509d30afb86beae2dc`; evidence `44b040a2a92f89fa1907d3b2d1a0051965705485` | `registration.json` |
| `uv run python -m pom_resa_full experiment-g01-d01f4-ri01` | 0 | primary `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE` | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 358 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 150 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: historical 0.6B on 8B branch) | quality gate |
| JSON load of RI01 `*.json` | 0 | all required JSON valid | artifact dir |
| Sealed G00 / G00-D01 / G00-D02 / G00-D01-R01 SHA-256 recheck | 0 | `3463d13f…`, `e5e4c854…`, `2ebd2eb4…`, `16c5a340…` unchanged | sealed dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 358 files |
| mypy src | PASS | 150 source files |
| pytest -q | PASS | including `tests/test_g01_d01f4_ri01.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| DR-012 byte-identical | PASS | SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5` |
| Sealed G00-D01-R01 primary unaltered | PASS | `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE`; localization SHA-256 `16c5a340…` |
| Sealed G00 / G00-D01 / G00-D02 primaries unaltered | PASS | not rewritten |
| Baseline no-memory logits equivalence | PASS | max abs **0.0** at layers 12, 20, 28; live branch nonzero |
| Untrained nonce selectivity | FAIL | intact 0.000 at all three depths |
| Trained (v3) development nonce selectivity | FAIL | intact 0.000 at all three depths; O1 lift negative |
| Semantic single-slot / multi-slot | N/A | not reached |
| Held-out nonce / semantic | N/A | not reached; holdouts never used to train or to select curriculum |
| POM boundary restore | N/A | not reached |
| 61000 / 63000 / F12 / FEVG / governance / MemoryTrap / semantic writer | PASS | all false / unused |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | `assert_still_frozen`; pin `b968826d…`; 0 trainable backbone parameters; no LoRA |
| G00-D01-R01 historical classification not rewritten | PASS | `entry_primary_unaltered=FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE` |
| Legacy reader not deleted | PASS | `LEGACY_R01_READER`; historical R01 evidence valid |
| Dual reader paths not simultaneous | PASS | `dual_reader_paths_run_simultaneously=false` |
| No semantic writer / governance / MemoryTrap / 61000 / F12 | PASS | all false |
| No native 4096-d canonical state | PASS | census `native_4096_present=false` |
| Compact budget | PASS | 131584 ≤ 262144; no additional persistent field |
| Static vs trajectory | PASS | reader parameters static; only {E,S} cross POM |
| Ephemeral memory attention tensors | PASS | declared current-forward; live retention `[]` |
| S→E gating / F / P_sep | PASS | all OFF; S not fed into memory attention |
| Fresh-process restore | N/A | nonce gate failed; `restore_replay.json` `ran=false` |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| Evaluation holdouts kept separate | PASS | engineering-holdout nonce and semantic family 0009–0012 unused |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |
| Canonical RESA artifacts not overwritten | PASS | sealed dirs byte-identical |

## Canonical state census
- Schema 0.3 already on this 8B engineering branch; not reinstalled. Live canonical 0.6B schema remains 0.2.
- Compact {E,S} logical bytes **131584** (E 131456 + S 128) ≤ 262144.
- E: keys/values `[32,1024]` BF16; occupancy/strength `[32]` float32; slot_status `[32]` int32. S.hidden `[32]` float32. F absent. R_state absent. Native 4096-d absent. Optimizer state absent. Memory-reader static parameters not in canonical state. Memory-attention tensors not in canonical state.
- Census state hash `c5a14fb92700f799ed7bc2a47efffce3fafcc0002a4a8f71ba1539d10dd6d760`.
- Hidden-carrier scan: `PASS_declared_only`; undeclared `[]`.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, PCA, ALT-B, S01 S static, FirstEmptyRouter, deterministic Cpsi. No FEVG. No governance. No semantic writer.
- Trainable this package: memory-reader static parameters only (`wq_mem`, `wk_mem`, `wv_mem`, `wo_mem`, `q_norm`, `k_norm`, `g_l`) plus training-only oracle E values for historical teacher-forced items. Training-only values destroyed; they never entered canonical state.
- Declared init: scaled normal (std 1/sqrt(fan_in)), unit RMSNorm, `g_l=1`, seed 70700 + 1000×layer. Data-dependent calibration forbidden.
- Optimizer (frozen before holdout): Adam, lr=1e-3, value lr=0.05, weight_decay=0.0, steps=800, grad clip 1.0, 8 nonce items/step, 1 history item/step, seed 70200.
- Curriculum v3: development training pool size 64, disjoint from both qualification banks and prior lineage nonce tokens; occupancy {1,2,4,8}; randomized slot positions; randomized (cue, answer) pairings. Development nonce battery is itself a generalization test.
- Occupancy histograms (v3): layer 12 {1:502, 2:504, 4:511, 8:532}; layer 20 {1:526, 2:542, 4:545, 8:502}; layer 28 {1:489, 2:498, 4:490, 8:546}.
- Final training NLL (v3): layer 12 nonce **0.4073** / hist **0.1149**; layer 20 nonce **0.0794** / hist **1.1546**; layer 28 nonce **0.0157** / hist **0.6704**.
- Parameter SHA-256 (v3): layer 12 `6cad41e9…`; layer 20 `4f06d0f3…`; layer 28 `c5b29e53…`. Checkpoints gitignored.

## Functional results
Development nonce battery only (n=8 bindings). Not confirmatory. Device: NVIDIA GeForce RTX 4090. dtype bfloat16. Oracle E via frozen PCA keys + ALT-B values, EncodeValue scale 50. No GPT judge.

### TASK 1 baseline equivalence
| Layer | role | force_no_memory max abs | g_l=0 max abs | live max abs | pass |
|---|---|---:|---:|---:|---|
| 12 | EARLY-MIDDLE | 0.0 | 0.0 | 10.3125 | yes |
| 20 | MIDDLE | 0.0 | 0.0 | 5.375 | yes |
| 28 | LATE-MIDDLE | 0.0 | 0.0 | 2.03125 | yes |

### TASK 3 untrained declared initialization
| Layer | O1 lift | O1 pass | O2 intact | control max | swap_ok | selective |
|---|---:|---|---:|---:|---|---|
| 12 | −0.035160064697265625 | no | 0.000 | 0.000 | no | no |
| 20 | −0.011029243469238281 | no | 0.000 | 0.000 | no | no |
| 28 | 0.033153533935546875 | no | 0.000 | 0.000 | no | no |

Untrained projections did not establish oracle control. Reader training was therefore required.

### TASK 6 development-only curriculum diagnostics (holdouts unevaluated)
| Curriculum | steps | training bank | layer 12 | layer 20 | layer 28 |
|---|---:|---|---|---|---|
| v1 full-bank-only | 400 | qualification bank, occupancy 8 always | O1 fail; O2 intact 0.875; controls 0.000 | O1 fail; O2 0.625 | O1 fail; O2 0.875 |
| v2 mixed occupancy | 800 | qualification bank, occupancy {1,8} | O1 pass; O2 intact 1.000; swap fail | O1 pass; O2 1.000; swap fail | O1 pass; O2 0.625; swap fail |
| v3 resampled disjoint | 800 | 64-token pool disjoint from both qualification banks; occupancy {1,2,4,8} | O1 fail; O2 intact 0.000 | O1 fail; O2 0.000 | O1 fail; O2 0.000 |

v1 diagnosis: O1 isolated-slot was out of distribution; softmax degenerates to weight 1.0. v2 diagnosis: O1/O2 restored by putting both occupancies in-distribution, but the reader could memorize the qualification bank; targeted slot substitution failed. v3 removed the train-equals-test confound. Training NLL on the disjoint pool fell; the development qualification battery did not transfer.

### TASK 3 (repeat) trained v3 development nonce battery
| Layer | O1 lift | O1 pass | O2 intact | control max | min margin | swap_ok | selective |
|---|---:|---|---:|---:|---:|---|---|
| 12 | −2.1957874298095703 | no | 0.000 | 0.000 | −24.83203101158142 | no | no |
| 20 | −2.7390918731689453 | no | 0.000 | 0.000 | −21.367187023162842 | no | no |
| 28 | −4.154949188232422 | no | 0.000 | 0.000 | −19.624999403953552 | no | no |

Controls remained at 0.000 (no confabulation onto the target tokens). Intact accuracy also 0.000. O1 lift was **negative** relative to `force_no_memory`: trained memory residual **hurt** the qualification-bank target logprob. SELECTIVE_PASS-equivalent behavior was not obtained at any frozen depth.

### TASK 4–9
Not reached. `selected_layer=null`. Semantic CSVs and holdout CSVs are skip rows (`ran=false`, reason `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE` / `not_reached`). Fallback package for ephemeral memory-derived K/V is **not** authorized: that authorization requires all three depths to fail *semantic* state-existence, which was not executed.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| Transparent no-memory path | PASS | TASK 1 bitwise logits |
| Untrained oracle nonce control | FAIL | TASK 3 untrained |
| Trained selective arbitrary episodic memory | FAIL | TASK 3 trained v3; intact 0.000 |
| Multi-token semantic memory | NOT REACHED | nonce gate |
| Query-dependent slot attention (semantic) | NOT REACHED | |
| POM restore of {E,S} + static reader | NOT REACHED | |
| Legacy R01 single-token reader | not retracted | `LEGACY_R01_READER` |
| Adopt `CROSS_ATTENTION_READER_V1` | no | class B |
| History→E semantic writer | not authorized | |
| Governance / MemoryTrap / FEVG / 61000 / F12 | not authorized | |

## Failure localization / autopsy
- The hook is mechanically valid: `force_no_memory` and `g_l=0` reproduce baseline logits exactly; the live residual is nonzero.
- Persistent compact E (32×1024 K/V) plus static projections is sufficient to *enter* Transformer computation. It was not shown to implement a general “emit the token carried by the attended slot” operation that survives a held-out (here: development-qualification) nonce bank.
- Curriculum v2 showed that when train=test, O1/O2 diagonal accuracy can be 1.000 while targeted slot substitution still fails. That is nonselective use: the reader can bind a fixed bank without reading slot payloads.
- Curriculum v3 showed that training NLL on a disjoint pool can fall to ~0.02 without transferring to a fresh 8-binding bank encoded the same way (PCA key + ALT-B value). The trained residual reduced qualification-target logprob versus no-memory.
- First failing scientific dependency for adopting the new read interface: **nonce/selectivity of parallel memory cross-attention** (class B), not semantic state existence (class C), not holdout generalization after a development pass (class D), not POM leakage (class E/F).
- This does **not** retract R01 SELECTIVE_PASS of the legacy final-`lm_head` reader, E01/C01/S01/M01-R01, or D02 serving. Those remain narrower capabilities.
- This does **not** return to final-`lm_head` injection as the active semantic candidate. G00-D01-R01 class E stands.
- Semantic depths were not measured, so the ephemeral memory-derived K/V fallback package is **not** authorized by this result.

Primary: **B. CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE**.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| NVIDIA GeForce RTX 4090 (this v3 qualification run) | 0.2701409585507483 | not estimated | not estimated | 18601201664 | n/a | 0.0 |
| prior v1 diagnostic (ledger) | 0.0960374238453288 | not estimated | not estimated | n/a | n/a | 0.0 |
| prior v2 diagnostic (ledger) | 0.2640609537103834 | not estimated | not estimated | n/a | n/a | 0.0 |

- This-run wall **972.5074507826939** s.
- Package ledger accelerator-hours **0.6302393361064605**.
- Cumulative track accelerator-hours: **13.195260733985485** (ledger after this entry)
- Cumulative track rental spend: **42.34** (user-observed anchor; charged USD not estimated)
- Active hard ceiling: **200**
- Remaining authorization: **157.66** to hard stop (ledger)
- Remote API: official GPT-5.2 judge **0** calls; **not** estimated

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `.../registration.json` | 12872 | `5188d52deff2cd5abe9331702cacecb1d0e0f533f8d3c0f4c2179e125cff0057` | yes | provenance / frozen policies |
| architecture_manifest | `.../architecture_manifest.json` | 2076 | `5871223b0d1add420f16f1fb62228e163fc9a07992b4ae6d357d6d5e5fffaafb` | yes | reader family / static params |
| state_carrier_audit | `.../state_carrier_audit.json` | 5078 | `3f4b5904d3e70ab58b58f7dcafb07595b59d50dc892ccb83b208b8bc5037b916` | yes | TASK 2 classification |
| baseline_equivalence | `.../baseline_equivalence.json` | 1825 | `4f2299c5de53c6cd919385e29b3925208eb4c138e668b9e3d303a971b5ff8989` | yes | TASK 1 |
| layer_candidate_registration | `.../layer_candidate_registration.json` | 1952 | `f0ca834dde57e90af1adcb3784a849e4fbe0b3b1b787d8a3fec7d3c9ade335b3` | yes | frozen depths / selection rule |
| nonce_oracle_results | `.../nonce_oracle_results.csv` | 135013 | `3bf0887bbec0ee81fd8abec073c886a90581ceed5ea007f18a6b2e136bd223b7` | yes | TASK 3 untrained+v3 |
| curriculum v1 nonce | `.../nonce_oracle_results_curriculum_v1.csv` | 134841 | `0bae15fd4200622cf3dc94a28cfa2372b1abad00b1472b235aab37dc68de8eec` | yes | development diagnostic |
| curriculum v2 nonce | `.../nonce_oracle_results_curriculum_v2.csv` | 135426 | `79a7e613bf1d7b7b368811e92a10b6942c2e95d0dc653f1fbc4c28db8f2d44a0` | yes | development diagnostic |
| semantic_single_slot | `.../semantic_single_slot.csv` | 61 | `05f2767d274e199560e275048472f8daf6854bc01a521bd0d8ebf5940b98d4b2` | yes | skip |
| selected_layer | `.../selected_layer.json` | 535 | `7697546284da1c1f700bcf9ea2ee2fbac3a2f9cef1de384c0cacc820a45016e4` | yes | no passing candidate |
| semantic_multi_slot | `.../semantic_multi_slot.csv` | 61 | `05f2767d274e199560e275048472f8daf6854bc01a521bd0d8ebf5940b98d4b2` | yes | skip |
| reader_training_manifest | `.../reader_training_manifest.json` | 26879 | `79158252a743ce2b6fdccc2e47751e0f046b8eb10693766d45ba3d12ab36541e` | yes | TASK 6 v3 + v1/v2 diagnostics |
| heldout_nonce_results | `.../heldout_nonce_results.csv` | 61 | `05f2767d274e199560e275048472f8daf6854bc01a521bd0d8ebf5940b98d4b2` | yes | skip; unevaluated |
| heldout_semantic_results | `.../heldout_semantic_results.csv` | 61 | `05f2767d274e199560e275048472f8daf6854bc01a521bd0d8ebf5940b98d4b2` | yes | skip; unevaluated |
| slot_interventions | `.../slot_interventions.csv` | 61 | `05f2767d274e199560e275048472f8daf6854bc01a521bd0d8ebf5940b98d4b2` | yes | skip |
| restore_replay | `.../restore_replay.json` | 46 | `1d57e4d8e9d182c4e4073c9a91c785e6d9aa8c94e4ebcff7f65db65276dfd553` | yes | `ran=false` |
| ephemeral_tensor_audit | `.../ephemeral_tensor_audit.json` | 1354 | `14b5061e9f1ac59111987bcf58007c330adcdddc7cb2b09e6434c07aae65fbb9` | yes | TASK 10 declared |
| state_census | `.../state_census.json` | 2257 | `f8408180561be3f7c8648176dae988fc3ad0d545f5c5c81f480516553f6e149c` | yes | 131584 bytes |
| hidden_carrier_audit | `.../hidden_carrier_audit.json` | 151 | `1bcf4a0572e85c7488848cb2e58a8c61562e152a5d08a498b2e0831747b6c1f3` | yes | PASS_declared_only |
| scientific_classification | `.../scientific_classification.json` | 5285 | `02e68b6aab4bbe6de285af016cf7f4e4c7530c851de8f3b7f4ec8ab2ca43b3b4` | yes | class B |
| next_stage_readiness | `.../next_stage_readiness.json` | 852 | `ecc3f0b97b623a2cc83014d9d184eeef3e547fd473a230939cabfb7c404563b0` | yes | do not adopt; review |
| resource_snapshot | `.../resource_snapshot.json` | 553 | `25921a3984f0a9636ade7ba9be43226b3334bd7989442e736d3c1783798385b5` | yes | this-run hours / VRAM |
| summary | `.../summary.json` | 446 | `9895523ca33c4e710880d1e2b384c707735c886bedcf521f9a28096e65ea5ea6` | yes | primary |
| manifest | `.../manifest.json` | 5768 | `0db583bc7ea1522a191a80973704f4ceec44e3b01c98eccdb437535f36831907` | yes | hashes |

## Deviations / decisions
- Untrained declared initialization failed, so reader-parameter training proceeded as prospectively required. Optimizer / LR / steps / seeds were frozen before held-out evaluation. Holdouts were never opened.
- Curriculum v1 and v2 were development diagnostics on development fixtures only. They preceded every held-out measurement. v3 was frozen as the qualification curriculum after v2's slot-substitution failure was diagnosed as train-equals-test memorization.
- Semantic teacher-forced / free-generation gates, multi-slot qualification, held-out requalification, and POM restore were skipped because no insertion depth reached SELECTIVE_PASS-equivalent nonce behavior, as prospectively required.
- `all_depths_failed_semantic` is false because semantic tests were not run. The K/V-in-self-attention fallback is therefore **not** authorized. Class B returns for read-interface review rather than that fallback.
- DirectEOpt was registered (Adam, lr=0.05, 40 steps, zeros, L2 envelope 50, max 4 slots) and not executed.
- No GPT judge was used.

Decision-record ID: DR-2026-09-01-RESA-FULL-012 (unchanged; no new decision record).

## Gate decision
- Work-package acceptance: **DO NOT PASS**
- Evidence: completed architectural redesign and oracle qualification under the frozen classification tree. The cross-attention hook is transparent at zero contribution. Untrained and v3-trained readers failed nonce/selectivity at layers 12, 20, and 28. Primary **CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE**.
- What this does **not** establish: it does not retract R01 / E01 / C01 / S01 / M01-R01 / D02; it does not adopt `CROSS_ATTENTION_READER_V1`; it does not authorize the semantic writer, governance, FEVG, MemoryTrap, 61000, F12, or the ephemeral K/V fallback; it does not return to final-`lm_head` injection as the active semantic candidate.
- G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**. G00-D01 remains **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. G00-D02 remains **LOCAL_8B_SERVING_SEMANTICS_QUALIFIED**. G00-D01-R01 remains **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE**.

## Next-step readiness
- Ready for next work package: **yes**, read-interface review only
- Authorized next: return for read-interface review. Do **not** adopt `CROSS_ATTENTION_READER_V1`. Do **not** train the history→E semantic writer. Do **not** train governance. Do **not** implement the ephemeral memory-derived K/V fallback in a follow-on unless a subsequent package separately authorizes it after semantic state-existence failure, which this package did not record.
- Blocking items for the semantic writer: no passing cross-attention reader with SELECTIVE_PASS-equivalent nonce behavior.
- **Do not implement the next work package in this run.**
- Do **not** train the semantic writer. Do **not** train governance. Do **not** score MemoryTrap. Do **not** open 61000. Do **not** implement F12.

## Open questions / next dependencies
1. A transparent layer-residual memory branch exists. Oracle control of compact E through that branch was not shown for arbitrary nonce bindings once the training bank and the qualification bank are disjoint.
2. v2's substitution failure vs v3's transfer failure are different defects: memorizing a fixed bank versus failing to read unseen (cue, value) pairs. Both block class A.
3. Semantic state existence at layers 12/20/28 remains unmeasured for this family.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `a37ca80f23107997dd83b8fba8f0db0cb6823b1f`. G00-D01-R01 evidence `44b040a2a92f89fa1907d3b2d1a0051965705485`. G00-D01-R01 REPORT `ec229d898714e1bdeb6df8509d30afb86beae2dc`. G00-D02 evidence `15618c568d6e331a2289c3a76738184dff15512d`. G00-D02 REPORT `f38b18a21a31521ee702f3a5742fd248f1e9d603`. G00-D01 evidence `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`. G00-D01 REPORT `24c6627e3c341a8b4b97995b3c41575f7daec2a9`. G00 evidence `b1e312a556c47745acca8d9c02f78f9329ee81e0`. G00 REPORT `3a43916e84f47e4fe6a251f134b89e375296839c`. M01-R01 evidence `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`. Exact M01-R01 REPORT `d2fda31b69ff779297dc6f2a4196bb23363f2266`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Frozen insertion depths 12/20/28. Do not merge. Do not train the semantic writer. Do not train governance. Do not score MemoryTrap. Do not open 61000.

## Handoff snippet
```json
{
  "work_package": "G01-D01F4-RI01",
  "status": "DO NOT PASS",
  "primary": "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE",
  "entry_primary_unaltered": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "legacy_reader_status": "LEGACY_R01_READER",
  "reader_name": "CROSS_ATTENTION_READER_V1",
  "adopts_cross_attention_reader_v1": false,
  "selected_layer": null,
  "nonce_selective_pass": false,
  "reader_trained": true,
  "curriculum": "v3_resampled_disjoint_banks",
  "baseline_equivalence_ok": true,
  "semantic_single_pass": false,
  "semantic_multi_pass": false,
  "authorizes_history_to_e_semantic_writer": false,
  "authorizes_fallback_package": false,
  "authorizes_return_to_final_lmhead_injection": false,
  "trained_semantic_writer": false,
  "trained_governance": false,
  "trained_fevg": false,
  "scored_memorytrap": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "last_user_observed_cumulative_rental_usd": 42.34,
  "accelerator_hours": 0.2701409585507483,
  "package_ledger_accelerator_hours": 0.6302393361064605,
  "failed_run_hours": 0.0,
  "wall_time_s": 972.5074507826939,
  "peak_vram_bytes": 18601201664,
  "remote_api_n_calls": 0,
  "g00_d01_r01_evidence_commit": "44b040a2a92f89fa1907d3b2d1a0051965705485",
  "g00_d01_r01_report_commit": "ec229d898714e1bdeb6df8509d30afb86beae2dc",
  "evidence_commit": "a37ca80f23107997dd83b8fba8f0db0cb6823b1f",
  "decision_record_id": "DR-2026-09-01-RESA-FULL-012",
  "out_dir": "artifacts/resa_full/G01_D01F4_RI01_Cross_Attention_Reader"
}
```

## Paste-ready verification JSON
```json
{
  "work_package": "G01-D01F4-RI01",
  "primary": "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE",
  "allowed_classes": [
    "CROSS_ATTENTION_READER_SELECTIVE_SEMANTIC_PASS",
    "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE",
    "CROSS_ATTENTION_SEMANTIC_STATE_FAILURE",
    "CROSS_ATTENTION_TRAINING_FAILED_TO_GENERALIZE",
    "CROSS_ATTENTION_POM_BOUNDARY_FAILURE",
    "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
  ],
  "entry_finding": "G01-D01F4-G00-D01-R01",
  "entry_primary_unaltered": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "legacy_reader_status": "LEGACY_R01_READER",
  "adopts_cross_attention_reader_v1": false,
  "selected_layer": null,
  "nonce_selective_pass_by_layer": {"12": false, "20": false, "28": false},
  "trained_semantic_writer": false,
  "trained_governance": false,
  "scored_memorytrap": false,
  "opened_61000": false,
  "authorizes_fallback_package": false,
  "evidence_commit": "a37ca80f23107997dd83b8fba8f0db0cb6823b1f"
}
```
