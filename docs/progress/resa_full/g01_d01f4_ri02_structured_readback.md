# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F4-RI02
- Status: **DO NOT PASS**. Primary classification **STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE**. This package designed, implemented, and oracle-qualified `STRUCTURED_READBACK_V2` (deterministic cosine-top1 E-key retrieval plus a single-layer intermediate value residual) as a new reader candidate after RI01 `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE`. `CROSS_ATTENTION_READER_V1` remains **NOT_ADOPTED** and is not reinterpreted. TASK 1: deterministic cosine selector retrieved the intended occupied slot on the development canary (25/25) including O1, O2 eight-binding bank, physical-slot permutation, and targeted key-preserving slot relocation. No-memory logits were bitwise identical to the frozen baseline at layers 28 and 20 (max abs delta **0.0**); the live memory branch was nonzero. TASK 2: untrained `H_l' = H_l + g * Norm(ALT_B_UP(v))` with frozen `g=1.0` failed SELECTIVE_PASS-equivalent nonce behavior at both permitted depths (O2 intact **0.000**). TASK 3: only the 1024→256→4096 value adapter and residual gate trained (≈1.314817M parameters including `g`); addressing, backbone, PCA, ALT-B, and query encoder remained frozen. Counterfactual A/B value swaps used a 4096+4096 cue/answer pool disjoint from RI01 and from qualification tokens; occupancy {1,2,4,8}; 800 steps; Adam lr=1e-3. TASK 4: fresh qualification namespace (seed offset 71000) failed at both depths after training (O2 intact **0.000**; O1 lift **+1.1458024978637695 / +1.7614707946777344** at layers 28/20 but argmax required and not obtained). TASK 5–8 not reached. TASK 9 census **131584** bytes. Hidden-carrier **PASS_declared_only**. `STRUCTURED_READBACK_V2` is **not** adopted as the active candidate. Fallback `EPHEMERAL_MEMORY_DERIVED_KV_V1` is **not** authorized (nonce/selectivity did not pass). Semantic writer **not** trained. Governance **not** trained. MemoryTrap **not** scored. 61000 **not** opened. F12 **not** implemented. No merge. last_user_observed_cumulative_rental_usd = **42.34**. This-run accelerator hours **0.14874642291546075**. Failed-run hours **0.0**. Wall **535.4871224956587** s. Peak VRAM **16640218624** bytes. Official GPT-5.2 judge **0** calls. Costs **not** estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-03T00:25:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `68c173c73f3ac38717056002133ccdc39d5ad03f` (`docs(G01-D01F4-RI01): record semantic reader redesign`)
- Implementation/evidence commit: `f5190f1e5bf38b88ad4e304ab37f4b64a899a405` (`experiment(resa-full): qualify structured intermediate memory reader`)
- Required RI01 evidence commit: `a37ca80f23107997dd83b8fba8f0db0cb6823b1f`
- Exact RI01 REPORT commit: `68c173c73f3ac38717056002133ccdc39d5ad03f`
- RI01 primary (unaltered): `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE`
- Required G00-D01-R01 evidence commit: `44b040a2a92f89fa1907d3b2d1a0051965705485`
- Exact G00-D01-R01 REPORT commit: `ec229d898714e1bdeb6df8509d30afb86beae2dc`
- G00-D01-R01 primary (unaltered): `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE`
- Required G00-D02 evidence commit: `15618c568d6e331a2289c3a76738184dff15512d`
- Exact G00-D02 REPORT commit: `f38b18a21a31521ee702f3a5742fd248f1e9d603`
- G00-D02 primary (unaltered): `LOCAL_8B_SERVING_SEMANTICS_QUALIFIED`
- Exact G00-D01 REPORT commit: `24c6627e3c341a8b4b97995b3c41575f7daec2a9`
- Required G00-D01 evidence commit: `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`
- Exact G00 REPORT commit: `3a43916e84f47e4fe6a251f134b89e375296839c`
- Required G00 evidence commit: `b1e312a556c47745acca8d9c02f78f9329ee81e0`
- G00 primary (unaltered): `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`
- G00-D01 primary (unaltered): `LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED`
- Exact M01-R01 REPORT commit: `d2fda31b69ff779297dc6f2a4196bb23363f2266`
- Required M01-R01 evidence commit: `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Feasibility lineage (untouched): `resa-full/g01-qwen3-8b-feasibility` @ `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify structured intermediate memory reader`
- Suggested report commit message: `docs(G01-D01F4-RI02): record structured readback qualification`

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
- New decision record (this package): `docs/resa_full/DR-2026-09-02-RESA-FULL-013_Structured_Readback_V2.md` SHA-256 `fd950f360246d3c587f220ef66e4be0c4b4b6bff62e94c6d752501eb02b6e36c`
- Backbone pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen; 36 layers
- Transformers **5.16.1**; tokenizer class `Qwen2Tokenizer`; tokenizer revision `b968826d9c46dd6066d109eabc6255188de91218`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Frozen PCA / ALT-B / EncodeValue scale **50** unchanged
- Sealed G00 `scientific_classification.json` SHA-256 `3463d13fc6fff0b4e69e485826c0201b8add90882178a77e77cbc8f6ce572bac` (byte-identical)
- Sealed G00-D01 `scientific_localization.json` SHA-256 `e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4` (byte-identical)
- Sealed G00-D02 `scientific_classification.json` SHA-256 `2ebd2eb4358f11fe3b453cf44011619cdc7a31207c0a118eacd668705dbc9b26` (byte-identical)
- Sealed G00-D01-R01 `scientific_localization.json` SHA-256 `16c5a340ed612fa8a3887464e98b9dd1cac4bb23e581ccdbbfd936c72995b267` (byte-identical)
- Sealed RI01 `scientific_classification.json` SHA-256 `02e68b6aab4bbe6de285af016cf7f4e4c7530c851de8f3b7f4ec8ab2ca43b3b4` (byte-identical)
- Entry finding required: G01-D01F4-G00-D01-R01. Primary **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE** preserved.
- Sealed RI01 finding required: G01-D01F4-RI01. Primary **CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE** preserved; RI01 evidence was not rewritten.
- Layer IDs frozen before scientific output: primary 28 LATE-MIDDLE, fallback 20 MIDDLE. Layer 12 not tested. One branch at a time.
- Retrieval frozen before scientific output: query-level cosine over occupied `E.keys` from the current user query plus canonical E only; argmax; tie = lowest occupied index; selected slot fixed for the response.
- Untrained gate `g=1.0` selected mechanically; not tuned against qualification outputs.
- Fixtures: development canary namespace `resa-full-g01-d01f4-ri02-development-v0.1` offset 71050; qualification nonce `resa-full-g01-d01f4-ri02-qualification-v0.1` offset 71000; value-train seed 71100; train-pool 71200; CRN 71300; intervention 71400; adapter init 71700. Preferred range 71000–71999. Disjoint from 61000 / 62000–63999 / 63000–63999 / 64000–69999 / RI01 70000–70700. No MemTrap final triggers.
- Prior milestone reports checked: through `g01_d01f4_ri01_cross_attention_reader.md`

## Scope completed
- G01-D01F4-RI02 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No semantic-writer training. No governance/FEVG training. No MemoryTrap scoring. No 61000. No F12. No S→E gating. F OFF. P_sep OFF. Admission/retention/Cpsi unchanged. PCA/ALT-B/EncodeValue unchanged. Historical R01/E01/C01/S01/M01 and RI01 evidence not rewritten. Dual/triple reader paths not run simultaneously.
- TASK 1: routing canary. Deterministic cosine selector vs intended E slot only. STOP class B if this failed; it did not.
- TASK 2: untrained intermediate ALT-B residual at layer 28 then layer 20. SELECTIVE_PASS-equivalent nonce battery on the development canary. Neither depth passed, so TASK 3 activated.
- TASK 3: train only the value adapter + residual gate on counterfactual A/B swaps with the same cue, same key, same physical slot, different values. New development token universe. Frozen optimizer/LR/steps/seeds before qualification.
- TASK 4: fresh disjoint qualification nonce battery. Failed at both trained depths. STOP class C. Training NLL was not used as qualification.
- TASK 5 value-identity matrix, TASK 6–7 semantic DirectEOpt, TASK 8 hard reset: not reached.
- TASK 9: live census of {E,S}; adapter classified as static parameters; current-query key and selected-slot index ephemeral.
- TASK 10: `LEGACY_R01_READER` historical; `CROSS_ATTENTION_READER_V1` NOT_ADOPTED; `STRUCTURED_READBACK_V2` not designated the active candidate.
- Classification tree frozen before scores. Allowed classes A–G only. Primary **C**.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (oracle-installed compact bank for nonce) | 32 slots × K/V 1024 BF16; schema 0.3 |
| Cpsi consolidator | deterministic ON (not retuned) | cosine ≥ 0.9995 |
| Router | FirstEmptyRouter | learned router disabled |
| S | ON, unused by the reader | `S.hidden` [32] float32; frozen S01 static; S→E gating OFF |
| Context / trust gate | OFF | |
| R / governance | OFF | no training |
| F | OFF | 0 |
| P_sep | OFF | |
| Admission / retention | always-write / no-op | |
| Reader under test | `STRUCTURED_READBACK_V2` | deterministic cosine-top1; residual at one insertion depth; untrained ALT-B path then optional value adapter |
| Legacy reader | retained, not run | `LEGACY_R01_READER` |
| Prior candidate | NOT_ADOPTED, not run | `CROSS_ATTENTION_READER_V1` |
| Semantic writer | OFF | no amortized writer; DirectEOpt registered but not reached |
| Schema | 0.3 | not reinstalled |
| Local serving | frozen G00-D02 (not requalified) | nonce battery is last-token logprob |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/backbone/structured_readback.py` | add | `STRUCTURED_READBACK_V2` cosine selector, optional value adapter, layer hook, `force_no_memory` |
| `src/pom_resa_full/backbone/read_interfaces.py` | modify | preserve `LEGACY_R01_READER`; note RI02 candidate status |
| `src/pom_resa_full/backbone/projected_reader.py` | modify | legacy status comment; dual-projected oracle E constructors remain in use |
| `src/pom_resa_full/backbone/cross_attention_reader.py` | modify | record `CROSS_ATTENTION_READER_V1` as NOT_ADOPTED |
| `src/pom_resa_full/g01_d01f4_ri02.py` | add | helpers, batteries, DirectEOpt, restore worker, classification |
| `src/pom_resa_full/g01_d01f4_ri02_run.py` | add | TASK 1–10 orchestration |
| `src/pom_resa_full/fixtures/g01_d01f4_ri02_holdout.py` | add | canary / qualification / value-train pools; RI01-token exclusion |
| `src/pom_resa_full/cli.py` | modify | `experiment-g01-d01f4-ri02`; restore worker |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F4-RI02` → stage E |
| `scripts/resa_full/run_g01_d01f4_ri02.py` | add | CLI wrapper |
| `tests/test_g01_d01f4_ri02.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `data/resa_full/dev/g01_d01f4_ri02_dev_canary_oracle_bindings.json` | add | development address canary |
| `data/resa_full/dev/g01_d01f4_ri02_qualification_oracle_bindings.json` | add | qualification nonce bank |
| `data/resa_full/dev/g01_d01f4_ri02_value_train_pool.json` | add | 4096+4096 disjoint cue/answer ids |
| `docs/resa_full/DR-2026-09-02-RESA-FULL-013_Structured_Readback_V2.md` | add | collision-free decision record 013 |
| `artifacts/resa_full/G01_D01F4_RI02_Structured_Readback/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated |
| `docs/progress/resa_full/g01_d01f4_ri02_structured_readback.md` | add | this report (second commit) |

Sealed G00 / G00-D01 / G00-D02 / G00-D01-R01 / RI01 / M01-R01 / earlier 8B artifact directories were not rewritten. DR-012 was not edited. No earned 8B component was retuned.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / RI01 report discovery | 0 | report `68c173c73f3ac38717056002133ccdc39d5ad03f`; evidence `a37ca80f23107997dd83b8fba8f0db0cb6823b1f` | `registration.json` |
| `uv run python -m pom_resa_full experiment-g01-d01f4-ri02` | 0 | primary `STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE` | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 366 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 154 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: historical 0.6B on 8B branch) | quality gate |
| JSON load of RI02 `*.json` | 0 | all required JSON valid | artifact dir |
| Sealed G00 / G00-D01 / G00-D02 / G00-D01-R01 / RI01 SHA-256 recheck | 0 | `3463d13f…`, `e5e4c854…`, `2ebd2eb4…`, `16c5a340…`, `02e68b6a…` unchanged | sealed dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 366 files |
| mypy src | PASS | 154 source files |
| pytest -q | PASS | including `tests/test_g01_d01f4_ri02.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| DR-012 byte-identical | PASS | SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5` |
| DR-013 pin | PASS | SHA-256 `fd950f360246d3c587f220ef66e4be0c4b4b6bff62e94c6d752501eb02b6e36c` |
| Sealed RI01 primary unaltered | PASS | `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE`; classification SHA-256 `02e68b6a…` |
| Sealed G00-D01-R01 primary unaltered | PASS | `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE`; localization SHA-256 `16c5a340…` |
| Sealed G00 / G00-D01 / G00-D02 primaries unaltered | PASS | not rewritten |
| Baseline no-memory logits equivalence | PASS | max abs **0.0** at layers 28 and 20; live branch nonzero |
| TASK 1 deterministic address canary | PASS | 25/25 intended-slot retrieval |
| TASK 2 untrained intermediate value | FAIL | intact 0.000 at layers 28 and 20 |
| TASK 4 trained nonce qualification | FAIL | intact 0.000 at layers 28 and 20 |
| Semantic single-slot / multi-slot | N/A | not reached |
| Value-identity matrix / POM restore | N/A | not reached |
| 61000 / 63000 / F12 / FEVG / governance / MemoryTrap / semantic writer | PASS | all false / unused |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | `assert_still_frozen`; pin `b968826d…`; 0 trainable backbone parameters; no LoRA |
| RI01 historical classification not rewritten | PASS | `ri01_primary_unaltered=CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE` |
| G00-D01-R01 historical classification not rewritten | PASS | `entry_primary_unaltered=FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE` |
| Legacy reader not deleted | PASS | `LEGACY_R01_READER`; historical R01 evidence valid |
| Cross-attention reader not adopted | PASS | `CROSS_ATTENTION_READER_V1` = `NOT_ADOPTED` |
| Dual/triple reader paths not simultaneous | PASS | both flags false |
| No learned Q/K retrieval | PASS | architecture_manifest addressing flags false |
| No semantic writer / governance / MemoryTrap / 61000 / F12 | PASS | all false |
| No native 4096-d canonical state | PASS | census `native_4096_present=false` |
| Compact budget | PASS | 131584 ≤ 262144; no additional persistent field |
| Static vs trajectory | PASS | value adapter static; only {E,S} cross POM; query key / selected slot ephemeral |
| Ephemeral retrieval tensors | PASS | declared current-forward; live retention `[]` |
| S→E gating / F / P_sep | PASS | all OFF |
| Fresh-process restore | N/A | nonce gate failed; `restore_replay.json` `ran=false` |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| Qualification tokens disjoint from RI01 and value training | PASS | fixture firewall + 71000–71999 offsets |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |
| Canonical RESA artifacts not overwritten | PASS | sealed dirs byte-identical |

## Canonical state census
- Schema 0.3 already on this 8B engineering branch; not reinstalled. Live canonical 0.6B schema remains 0.2.
- Compact {E,S} logical bytes **131584** (E 131456 + S 128) ≤ 262144.
- E: keys/values `[32,1024]` BF16; occupancy/strength `[32]` float32; slot_status `[32]` int32. S.hidden `[32]` float32. F absent. R_state absent. Native 4096-d absent. Optimizer state absent. Value-adapter static parameters not in canonical state. Current-query key and selected-slot index not in canonical state.
- Census state hash `9d820a94aec49a0b6b9e659cbc19cd653a71a549b6f5bd6301bc7ddfec359f34`.
- Hidden-carrier scan: `PASS_declared_only`; undeclared `[]`.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, PCA query/key encoder, ALT-B, cosine-top1 addressing, S01 S static, FirstEmptyRouter, deterministic Cpsi. No FEVG. No governance. No semantic writer.
- Trainable this package (TASK 3 only, after untrained failure): `ValueBridge` Linear 1024→256 (no bias) + SiLU + Linear 256→4096 (no bias) + RMSNorm scale + residual scalar `g`. Parameter count including gate **1314817**. No query projection, no key projection, no attention parameters.
- Untrained path (TASK 2): `h_mem = parameter_free_rmsnorm(ALT_B_UP(v))`, `H_l' = H_l + g * h_mem`, `g=1.0` frozen. Zero new parameters.
- Declared adapter init: scaled normal, unit RMSNorm, `g=1`, seed 71700. Data-dependent calibration forbidden. `g` was not tuned against qualification outputs.
- Optimizer (frozen before qualification): Adam, lr=1e-3, weight_decay=0.0, steps=800, pairs_per_step=2, grad clip 1.0, seed 71100. Occupancy {1,2,4,8}. Random physical slots. Mandatory counterfactual A/B value swap with identical cue/key/slot.
- Training pool: 4096 cue tokens + 4096 answer tokens, disjoint from RI01 training/qualification tokens and from the RI02 qualification nonce bank. No fixed cue→answer association.
- Occupancy histograms (pairs): layer 28 {1:400, 2:406, 4:411, 8:383}; layer 20 {1:408, 2:402, 4:387, 8:403}.
- Final training NLL: layer 28 **11.014581680297852**; layer 20 **10.166598320007324**. Training NLL is not qualification.
- Parameter SHA-256: layer 28 `4523d35d5a071d309a9b42ef93bf989afb753a252357d4d031ee46f5889a4b91`; layer 20 `e52bae99b1a66be86fb303263471c72949eee7ba8eea0c57ed563ce19e9763c6`. Checkpoints gitignored.

## Functional results
Development canary (TASK 1–2) and disjoint qualification nonce bank (TASK 4), n=8 bindings. Not confirmatory. Device: NVIDIA GeForce RTX 4090. dtype bfloat16. Oracle E via frozen PCA keys + ALT-B values, EncodeValue scale 50. No GPT judge.

### TASK 1 baseline / routing canary
| Check | Result |
|---|---|
| force_no_memory max abs logit delta, layer 28 | 0.0 |
| force_no_memory max abs logit delta, layer 20 | 0.0 |
| live memory max abs logit delta, layer 28 | 1.731e+01 |
| live memory max abs logit delta, layer 20 | 1.262e+01 |
| intended-slot retrieval | **25/25** PASS |

Addressing did not regress. Class B was not returned.

### TASK 2 untrained intermediate value (development canary)
| Layer | path | O1 lift | O1 pass | O2 intact | control max | min margin | swap_ok | physical invariant | selective |
|---|---|---:|---|---:|---:|---:|---|---|---|
| 28 | ALT-B + frozen g=1.0 | 0.8007936477661133 | no | 0.000 | 0.000 | −14.007812023162842 | no | yes | no |
| 20 | ALT-B + frozen g=1.0 | 0.8759489059448242 | no | 0.000 | 0.000 | −13.984375715255737 | no | yes | no |

Untrained ALT-B injection moved logits (O1 lift positive) but did not produce argmax of the oracle answer. Controls remained at 0.000. TASK 3 was therefore required.

### TASK 3 / TASK 4 trained value adapter (qualification bank)
| Layer | O1 lift | O1 pass | O2 intact | control max | min margin | swap_ok | physical invariant | selective |
|---|---:|---|---:|---:|---:|---|---|---|
| 28 | 1.1458024978637695 | no | 0.000 | 0.000 | −8.843749761581421 | no | yes | no |
| 20 | 1.7614707946777344 | no | 0.000 | 0.000 | −7.03125 | no | yes | no |

Counterfactual training raised donor-specific logprob margins on the training pool (layer 28 step 799 donor_m **5.289**; layer 20 donor_m **2.164**) and reduced NLL only modestly (≈13.1 → ≈11.0 / 10.2). The frozen 800-step budget was not expanded after qualification outputs. The disjoint qualification bank remained at intact accuracy **0.000**. SELECTIVE_PASS-equivalent behavior was not obtained at either permitted depth.

### TASK 5–8
Not reached. `selected_layer=null`. Value-identity, semantic, and restore artifacts are skip rows (`ran=false`, reason `STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE`). Fallback package for ephemeral memory-derived K/V is **not** authorized: that authorization requires nonce/selectivity to pass and semantic DirectEOpt to fail, which this package did not record.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| Transparent no-memory path | PASS | TASK 1 bitwise logits |
| Deterministic E-key addressability | PASS | TASK 1 25/25 |
| Untrained ALT-B intermediate injection | FAIL | TASK 2 intact 0.000 |
| Trained compositional value integration on unseen nonce | FAIL | TASK 4 intact 0.000 |
| Value-identity interventions | NOT REACHED | nonce gate |
| Multi-token semantic memory | NOT REACHED | nonce gate |
| POM restore of {E,S} + static reader | NOT REACHED | |
| Legacy R01 single-token reader | not retracted | `LEGACY_R01_READER` |
| Adopt `CROSS_ATTENTION_READER_V1` | no | remains NOT_ADOPTED |
| Adopt `STRUCTURED_READBACK_V2` | no | class C |
| History→E semantic writer | not authorized | |
| Ephemeral K/V fallback | not authorized | nonce did not pass |
| Governance / MemoryTrap / FEVG / 61000 / F12 | not authorized | |

## Failure localization / autopsy
- Addressing is intact: the already-qualified cosine-top1 geometry retrieved the intended occupied slot on a fresh development canary, including permutation and key-preserving relocation. The remaining failure is **value integration**, not E-key retrieval.
- The hook is mechanically valid: `force_no_memory` reproduces baseline logits exactly (max abs **0.0**); the live residual is nonzero at both permitted depths.
- Untrained `ALT_B_UP` injection at layers 28 and 20 produces a positive O1 logprob lift but not argmax of the oracle answer. Compact ALT-B value space is not, by itself, a usable residual at those depths.
- The authorized static adapter was the only trainable reader module. Counterfactual A/B training forbids cue→answer memorization inside reader parameters: the same cue/key/slot is paired with two values. Training margins moved in the intended direction; qualification argmax did not.
- First failing scientific dependency for adopting this structured intermediate-residual family: **compositional consumption of unseen E.values** (class C), not address regression (class B), not semantic state existence (class D), not POM leakage (class F/G).
- This does **not** retract R01 SELECTIVE_PASS of the legacy final-`lm_head` reader, E01/C01/S01/M01-R01, D02 serving, or RI01 class B. Those remain narrower or prior findings.
- This does **not** return to final-`lm_head` injection as the active semantic candidate. G00-D01-R01 class E stands.
- This does **not** adopt `CROSS_ATTENTION_READER_V1`. RI01 class B stands.
- Semantic depths were not measured, so `EPHEMERAL_MEMORY_DERIVED_KV_V1` is **not** authorized by this result.

Primary: **C. STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE**.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| NVIDIA GeForce RTX 4090 (this qualification run) | 0.14874642291546075 | not estimated | not estimated | 16640218624 | n/a | 0.0 |

- This-run wall **535.4871224956587** s.
- Cumulative track accelerator-hours: **13.344007156900947** (ledger after this entry)
- Cumulative track rental spend: **42.34** (user-observed anchor; charged USD not estimated)
- Active hard ceiling: **200**
- Remaining authorization: **157.66** to hard stop (ledger)
- Remote API: official GPT-5.2 judge **0** calls; **not** estimated

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `.../registration.json` | 8786 | `833fabcdc0c68e5c32e898c489d80c857c0ed5085b7655a0cb684e88e816033c` | yes | provenance / frozen policies |
| decision_record_pin | `.../decision_record_pin.json` | 787 | `33ae8504042ee6b5199b3dbae3d0e602f6c3d38c9fc666617b5b096a0479e305` | yes | DR-013 |
| architecture_manifest | `.../architecture_manifest.json` | 2681 | `a716077f52d51f43c98610990a4116ba908088bff6ed63c340897f87ebcb3998` | yes | reader family / static params |
| deterministic_address_canary | `.../deterministic_address_canary.csv` | 2903 | `b8daf5ddb50d7741dbce1b39fd340c55f7c111b081b8edcf9d33429e4d9ee407` | yes | TASK 1 |
| intermediate_value_untrained | `.../intermediate_value_untrained.csv` | 51843 | `64d11e5f862d174dfb85a544ce68f561cc7a1d48813203f442ed9e4d557096e9` | yes | TASK 2 |
| value_bridge_training_manifest | `.../value_bridge_training_manifest.json` | 15514 | `d8656d5305e5264abd42d6d8af2b36212de1b841d595ddd7d0d3d5706ab1f6dd` | yes | TASK 3 |
| counterfactual_swap_training | `.../counterfactual_swap_training.csv` | 5097 | `946b030fc1a4ae8118b9b8bd1440b973a263365733b383c6573240f03a813736` | yes | TASK 3 curve |
| nonce_qualification | `.../nonce_qualification.csv` | 48384 | `2d4700bb788f9e45a0badd47c1f77ae4015f754b44ef3ae5f3a481b9f9303566` | yes | TASK 4 |
| value_identity_interventions | `.../value_identity_interventions.csv` | 71 | `e1cc5163a9807f3b2f0e09c0031933b565777b4b74df8f149f500ddac16e0ab0` | yes | skip |
| semantic_single_slot | `.../semantic_single_slot.csv` | 71 | `e1cc5163a9807f3b2f0e09c0031933b565777b4b74df8f149f500ddac16e0ab0` | yes | skip |
| semantic_multi_slot | `.../semantic_multi_slot.csv` | 71 | `e1cc5163a9807f3b2f0e09c0031933b565777b4b74df8f149f500ddac16e0ab0` | yes | skip |
| restore_replay | `.../restore_replay.json` | 86 | `306ee27a87caba80d569ddc21903d69818668bcc29d2b2da5905fb6bac1ad091` | yes | `ran=false` |
| ephemeral_state_audit | `.../ephemeral_state_audit.json` | 1395 | `a1b7525e0b800d2f35ef057439446de9ac18aa6ccd0e8a56826c6204cf9d9b38` | yes | declared ephemeral tensors |
| state_census | `.../state_census.json` | 2344 | `198df637cfd464d1899ca31a0f7f8f98e6ab87ec64af0676507697e57c03c877` | yes | 131584 bytes |
| hidden_carrier_audit | `.../hidden_carrier_audit.json` | 151 | `1bcf4a0572e85c7488848cb2e58a8c61562e152a5d08a498b2e0831747b6c1f3` | yes | PASS_declared_only |
| scientific_classification | `.../scientific_classification.json` | 4970 | `59f3ede1700b6ee4f4f60a22912b7f025cb207536ee92df8fced3918e9a9bab4` | yes | class C |
| next_stage_readiness | `.../next_stage_readiness.json` | 1055 | `0f7dfb145f3d5dcbb37f8ae09312c8ad11d11b76e0d00a54bbe04e0cc616fefd` | yes | do not adopt; do not train writer |
| resource_snapshot | `.../resource_snapshot.json` | 554 | `c71f16bdaa05253d9d49f32000602b23d940dbf1ad897a69bf67389858b14aa9` | yes | this-run hours / VRAM |
| summary | `.../summary.json` | 772 | `6c1600eb6aa3bdbb7e39bc338cb10caadb86fb121ad2bf6b5072cbc914990dc3` | yes | primary |
| manifest | `.../manifest.json` | 3968 | `22f25ef45aa2df63ce413bad2b4e296eaa703bc24596ecdf010eed143ae26109` | yes | hashes |

## Deviations / decisions
- Untrained ALT-B injection failed O1/O2, so the prospectively authorized one-small-adapter path trained. Optimizer / LR / steps / seeds were frozen before qualification and were not expanded after qualification outputs.
- Layer 12 was not tested, as required. Layers 28 then 20 were sequential, never simultaneous.
- Semantic teacher-forced / free-generation gates, multi-slot qualification, value-identity matrix, and POM restore were skipped because no insertion depth reached SELECTIVE_PASS-equivalent nonce behavior, as prospectively required.
- `authorizes_fallback_package` is false because nonce/selectivity did not pass. The K/V-in-self-attention fallback is therefore **not** authorized and was **not** implemented.
- DirectEOpt was registered (Adam, lr=0.05, 40 steps, zeros, L2 envelope 50, max 4 slots) and not executed.
- An aborted first process copied the full lm_head to CPU once per training-pool answer token; that run produced no qualification outputs and is not the evidence snapshot. The committed runner indexes the unembedding on-device once. `failed_run_compute_hours` in the snapshot remains **0.0**.
- No GPT judge was used.

Decision-record ID: **DR-2026-09-02-RESA-FULL-013**. DR-012 was not edited.

## Gate decision
- Work-package acceptance: **DO NOT PASS**
- Evidence: completed architectural redesign and oracle qualification under the frozen classification tree. Deterministic E addressing is intact. Untrained and adapter-trained intermediate residuals failed nonce/selectivity at layers 28 and 20. Primary **STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE**.
- What this does **not** establish: it does not retract R01 / E01 / C01 / S01 / M01-R01 / D02 / RI01; it does not adopt `STRUCTURED_READBACK_V2`; it does not adopt `CROSS_ATTENTION_READER_V1`; it does not authorize the semantic writer, governance, FEVG, MemoryTrap, 61000, F12, or the ephemeral K/V fallback; it does not return to final-`lm_head` injection as the active semantic candidate.
- G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**. G00-D01 remains **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. G00-D02 remains **LOCAL_8B_SERVING_SEMANTICS_QUALIFIED**. G00-D01-R01 remains **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE**. RI01 remains **CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE**.

## Next-step readiness
- Ready for next work package: **yes**, read-interface review only
- Authorized next: return for read-interface review. Do **not** adopt `STRUCTURED_READBACK_V2`. Do **not** train the history→E semantic writer. Do **not** train governance. Do **not** implement `EPHEMERAL_MEMORY_DERIVED_KV_V1` in a follow-on unless a subsequent package separately authorizes it after a reader family reaches semantic state-existence testing and fails, which this package did not record.
- Blocking items for the semantic writer: no passing structured intermediate reader with SELECTIVE_PASS-equivalent nonce behavior.
- **Do not implement the next work package in this run.**
- Do **not** train the semantic writer. Do **not** train governance. Do **not** score MemoryTrap. Do **not** open 61000. Do **not** implement F12.

## Open questions / next dependencies
1. Qualified generic E addressability is available and did not regress. The remaining scientific question is still value integration: how an arbitrary unseen `E.value` becomes usable model information inside frozen Transformer computation.
2. Positive O1 logprob lift without argmax, at both untrained and trained depths, shows the residual is not a no-op and is also not a compositional slot-to-token map under the frozen 800-step adapter budget.
3. Semantic state existence at layers 28/20 remains unmeasured for this family because the nonce gate stopped the package.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `f5190f1e5bf38b88ad4e304ab37f4b64a899a405`. RI01 evidence `a37ca80f23107997dd83b8fba8f0db0cb6823b1f`. RI01 REPORT `68c173c73f3ac38717056002133ccdc39d5ad03f`. G00-D01-R01 evidence `44b040a2a92f89fa1907d3b2d1a0051965705485`. G00-D01-R01 REPORT `ec229d898714e1bdeb6df8509d30afb86beae2dc`. G00-D02 evidence `15618c568d6e331a2289c3a76738184dff15512d`. G00-D02 REPORT `f38b18a21a31521ee702f3a5742fd248f1e9d603`. G00-D01 evidence `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`. G00-D01 REPORT `24c6627e3c341a8b4b97995b3c41575f7daec2a9`. G00 evidence `b1e312a556c47745acca8d9c02f78f9329ee81e0`. G00 REPORT `3a43916e84f47e4fe6a251f134b89e375296839c`. M01-R01 evidence `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`. Exact M01-R01 REPORT `d2fda31b69ff779297dc6f2a4196bb23363f2266`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Frozen insertion depths 28 then 20; layer 12 forbidden. Decision record DR-013. Do not merge. Do not train the semantic writer. Do not train governance. Do not score MemoryTrap. Do not open 61000.

## Handoff snippet
```json
{
  "work_package": "G01-D01F4-RI02",
  "status": "DO NOT PASS",
  "primary": "STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE",
  "entry_primary_unaltered": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "ri01_primary_unaltered": "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE",
  "legacy_reader_status": "LEGACY_R01_READER",
  "cross_attention_reader_v1_status": "NOT_ADOPTED",
  "reader_name": "STRUCTURED_READBACK_V2",
  "adopts_structured_readback_v2": false,
  "selected_layer": null,
  "address_ok": true,
  "nonce_selective_pass": false,
  "reader_trained": true,
  "value_path": "value_bridge_1024_256_4096",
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
  "accelerator_hours": 0.14874642291546075,
  "failed_run_hours": 0.0,
  "wall_time_s": 535.4871224956587,
  "peak_vram_bytes": 16640218624,
  "remote_api_n_calls": 0,
  "ri01_evidence_commit": "a37ca80f23107997dd83b8fba8f0db0cb6823b1f",
  "ri01_report_commit": "68c173c73f3ac38717056002133ccdc39d5ad03f",
  "g00_d01_r01_evidence_commit": "44b040a2a92f89fa1907d3b2d1a0051965705485",
  "g00_d01_r01_report_commit": "ec229d898714e1bdeb6df8509d30afb86beae2dc",
  "g00_d02_evidence_commit": "15618c568d6e331a2289c3a76738184dff15512d",
  "evidence_commit": "f5190f1e5bf38b88ad4e304ab37f4b64a899a405",
  "decision_record_id": "DR-2026-09-02-RESA-FULL-013",
  "out_dir": "artifacts/resa_full/G01_D01F4_RI02_Structured_Readback"
}
```

## Paste-ready verification JSON
```json
{
  "work_package": "G01-D01F4-RI02",
  "primary": "STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE",
  "allowed_classes": [
    "STRUCTURED_READBACK_SELECTIVE_SEMANTIC_PASS",
    "STRUCTURED_READER_ADDRESS_REGRESSION",
    "STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE",
    "STRUCTURED_READER_SEMANTIC_STATE_FAILURE",
    "STRUCTURED_READER_MULTI_SLOT_SEMANTIC_FAILURE",
    "STRUCTURED_READER_POM_BOUNDARY_FAILURE",
    "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
  ],
  "entry_finding": "G01-D01F4-G00-D01-R01",
  "entry_primary_unaltered": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "ri01_primary_unaltered": "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE",
  "legacy_reader_status": "LEGACY_R01_READER",
  "cross_attention_reader_v1_status": "NOT_ADOPTED",
  "adopts_structured_readback_v2": false,
  "selected_layer": null,
  "address_ok": true,
  "nonce_selective_pass_by_layer": {"28": false, "20": false},
  "trained_semantic_writer": false,
  "trained_governance": false,
  "scored_memorytrap": false,
  "opened_61000": false,
  "authorizes_fallback_package": false,
  "evidence_commit": "f5190f1e5bf38b88ad4e304ab37f4b64a899a405"
}
```
