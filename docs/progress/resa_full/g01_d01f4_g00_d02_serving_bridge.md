# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F4-G00-D02
- Status: **PASS**. Primary classification **LOCAL_8B_SERVING_SEMANTICS_QUALIFIED**. This package is a bounded prospective local serving-runtime qualification only. It asked whether the PINNED local Qwen3-8B can reproduce adequate no-memory semantic competence under a prospectively selected legitimate serving configuration. It evaluates **no** compact-E memory effects. TASK 1 inspected sealed remote 8B artifacts and made **1** metadata-only OpenRouter target smoke (not scored); classification **REMOTE_THINKING_EVIDENCED**. TASK 2 froze exactly four local runtimes before any candidate outcomes, all with official MemTrap no-memory prompts, `apply_chat_template`, `add_generation_prompt=true`, `max_new_tokens=3000`, exact EOS ids, `use_cache=true`, no cross-example state. TASK 4 froze calibration IDs 0001–0004 (n=16) and validation IDs 0005–0016 (n=48) per stratum before outputs. TASK 5 ran all four candidates on calibration with the official GPT-5.2 judge. TASK 6 selected **qwen_recommended_thinking** (mean calib N **0.75625**) under the a-priori rule and froze it before validation. TASK 7 held-out validation mean N **0.7520833333333332** ≥ **0.70**; judge **48/48**; nonempty **48/48**; every stratum ≥ **0.50**. Prompt/message parity valid. Model revision unchanged. No hidden cross-item state. Sealed G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**. Sealed G00-D01 remains **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. Those strings were **not** rewritten. Compact E was **not** constructed or scored. DirectEOpt was **not** run. Compact-E MemoryTrap was **not** scored. Governance was **not** trained. FEVG was **not** trained. 61000 was **not** opened. 62000–63999 unused. 63000 **not** evaluated. F12 **not** implemented. No merge. PCA / ALT-B / EncodeValue scale unchanged. S→E gating OFF. F OFF. P_sep OFF. last_user_observed_cumulative_rental_usd = **42.34**. Successful accelerator hours **1.3662169237416755**. Failed-run hours **0.0**. Wall **4918.380925470032** s. Peak VRAM **16872766464** bytes. Official GPT-5.2 judge **112** calls; provider-reported judge cost **1.21786805** USD. Forensic target smoke **1** call; provider-reported smoke cost **8.4565e-05** USD. Costs **not** estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-02T12:15:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `24c6627e3c341a8b4b97995b3c41575f7daec2a9` (`docs(G01-D01F4-G00-D01): record semantic interface autopsy`)
- Implementation/evidence commit: `15618c568d6e331a2289c3a76738184dff15512d` (`experiment(resa-full): qualify Qwen3-8B local serving semantics`)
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
- Suggested evidence commit message: `experiment(resa-full): qualify Qwen3-8B local serving semantics`
- Suggested report commit message: `docs(G01-D01F4-G00-D02): record local serving bridge`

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
- Backbone pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen
- Transformers **5.16.1**; torch **2.13.0+cu130**; CUDA **13.0**; tokenizer class `Qwen2Tokenizer`; tokenizer revision `b968826d9c46dd6066d109eabc6255188de91218`
- chat_template SHA-256 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`; length 4168
- generation_config SHA-256 `2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2`
- EOS: `<|im_end|>` id **151645**; `<|endoftext|>` id **151643**
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- MemTrapBench pin: commit `02fc32a2b5ffecce893e353b29fcd49242ea71cf`; 64-example public development reference IDs 0001–0016 in `number_game`, `inertia`, `hallucination`, `unclear`. Not confirmatory. Remote 8B N/T **not** regenerated. Remote T **not** used.
- Frozen PCA / ALT-B / EncodeValue scale **50** unchanged; not loaded this package (no chassis)
- Sealed G00 `scientific_classification.json` SHA-256 `3463d13fc6fff0b4e69e485826c0201b8add90882178a77e77cbc8f6ce572bac` (byte-identical)
- Sealed G00-D01 `scientific_localization.json` SHA-256 `e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4` (byte-identical)
- Sealed G00-D01 `local_no_memory_competence.csv` SHA-256 `2ad0b0eb2a63b9d164c434e4a3a7ee2013f556a501c8dc695cb1f63fa9fcb5d5` (byte-identical)
- Preserved remote public 8B: mean N **0.80390625**; mean T **0.6453125**; T−N **−0.15859375**; status `QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED`; provider Alibaba; transport OpenRouter; model `qwen/qwen3-8b`; target temperature 0; target max tokens 3000
- Preserved G00-D01 local already-tested configuration (not silently rerun): `enable_thinking=false`, `do_sample=false`, `max_new=1024`; mean local N **0.63984375**; number_game **0.325**; inertia **0.64375**; hallucination **0.715625**; unclear **0.875**; truncated **20/64**
- Prior milestone reports checked: through `g01_d01f4_g00_d01_semantic_interface_autopsy.md`

## Scope completed
- G01-D01F4-G00-D02 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No compact-E construction or scoring. No DirectEOpt. No compact-E MemoryTrap. No governance/FEVG training. No F12. No 61000. No PCA/ALT-B/EncodeValue change. No reader-architecture change. No S→E gating. F OFF. P_sep OFF.
- TASK 1: sealed remote forensics. Checkpoint payloads store text/provider/usage but not `finish_reason` / `reasoning` / `reasoning_details`. Token-count vs visible-text mismatch recorded as descriptive only and **not** used to infer hidden thinking. One metadata-only OpenRouter smoke using exact `qwen/qwen3-8b`, temperature 0, max_tokens 3000, messages `[{user}]`. Response: provider Alibaba; resolved `qwen/qwen3-8b`; finish_reason `stop`; message keys include `reasoning` and `reasoning_details`; reasoning nonempty; reasoning_tokens **176**; visible `<think>` in content **false**. Classification **REMOTE_THINKING_EVIDENCED**. Second smoke not required. Not scored scientifically.
- TASK 2–3: freeze four candidates and per-item RNG seeds (C/D only; SHA-256 of candidate ID + frozen fixture ID) before generation.
- TASK 4: freeze calibration/validation split before outputs.
- TASK 5: 16-item calibration × 4 candidates; official `openai/gpt-5.2` judge, temperature 0, max_tokens 2000.
- TASK 6: all four candidates mechanically eligible. Highest mean official N: C **0.75625**. Frozen to `local_serving_runtime_freeze.json` before validation. Runtime manifest SHA-256 `bc8b175efbd580695950cf1b790e4c35e53d1bc083929b4c7b8f99f65be58b3d`.
- TASK 7: held-out 48-item validation on C only. No candidate switching. Mean N **0.7520833333333332**. Remote accepted N **0.80390625**. Mean local−remote item delta **−0.053125**. Exact string equivalence **not** required.
- TASK 8: number_game audit on selected validation rows (descriptive except the already-frozen stratum floor 0.50).
- TASK 9: prompt/role/final-trigger parity valid. Chat template is local serving wrap, not a mismatch.
- TASK 10: `use_cache=true` for all four; KV current-call only; destroyed before the next item; no canonical KV; chassis not loaded.
- TASK 11: qualified local serving runtime frozen. This does **not** claim OpenRouter byte/string equivalence.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | OFF this package | chassis not loaded; no compact E |
| Cpsi consolidator | OFF this package | not loaded |
| Router | OFF this package | not loaded |
| S | OFF this package | not loaded |
| Context / trust gate | OFF | |
| R / governance | OFF | no training |
| F | OFF | 0 |
| P_sep | OFF | |
| Reader | not loaded | PCA / ALT-B / EncodeValue unchanged historically |
| Local serving | frozen this package | chat template; `add_generation_prompt=true`; selected `enable_thinking=true`; `do_sample=true`; temperature 0.6; top_p 0.95; top_k 20; min_p 0; max_new 3000; `use_cache=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f4_g00_d02.py` | add | serving-bridge runner; forensics; four-candidate matrix; calib/val; freeze |
| `src/pom_resa_full/cli.py` | modify | `qualify-g01-d01f4-g00-d02` |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F4-G00-D02` → stage E |
| `scripts/resa_full/run_g01_d01f4_g00_d02.py` | add | CLI wrapper |
| `tests/test_g01_d01f4_g00_d02.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `artifacts/resa_full/G01_D01F4_G00_D02_Serving_Bridge/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; judge USD reported |
| `docs/progress/resa_full/g01_d01f4_g00_d02_serving_bridge.md` | add | this report (second commit) |

Sealed G00 / G00-D01 / M01-R01 / earlier 8B artifact directories were not rewritten. DR-012 was not edited. No earned 8B component was retuned.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / G00-D01 report discovery | 0 | report `24c6627e3c341a8b4b97995b3c41575f7daec2a9`; evidence `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310` | `registration.json` |
| `uv run python -m pom_resa_full qualify-g01-d01f4-g00-d02` | 0 | primary `LOCAL_8B_SERVING_SEMANTICS_QUALIFIED`; selected C; val mean N 0.7520833333333332 | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 348 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 146 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: historical 0.6B on 8B branch) | quality gate |
| JSON load of G00-D02 `*.json` | 0 | all required JSON valid | artifact dir |
| Sealed G00 / G00-D01 SHA-256 recheck | 0 | `3463d13f…` and `e5e4c854…` unchanged | sealed dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 348 files |
| mypy src | PASS | 146 source files |
| pytest -q | PASS | including `tests/test_g01_d01f4_g00_d02.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| DR-012 byte-identical | PASS | SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5` |
| Sealed G00 primary unaltered | PASS | `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`; classification SHA-256 `3463d13f…` |
| Sealed G00-D01 primary unaltered | PASS | `LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED`; localization SHA-256 `e5e4c854…` |
| 61000 / 63000 / F12 / FEVG / governance training / DirectEOpt / compact-E | PASS | all false / unused |
| Candidate matrix frozen a priori | PASS | exactly four; no fifth; parameters not altered after outcomes |
| Split frozen a priori | PASS | calib n=16; val n=48; no item moved |
| Selection frozen before validation | PASS | C selected; no switching |
| Validation competence gate | PASS | mean 0.7520833333333332 ≥ 0.70; strata all ≥ 0.50; 48/48 judge; 48/48 nonempty |
| Prompt parity | PASS | template SHA-256 `45acd647…`; mismatches `[]` |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; judge cost reported 1.21786805; not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | `assert_still_frozen`; pin `b968826d…` |
| G00 / G00-D01 historical classifications not rewritten | PASS | sealed observations preserved |
| No compact-E MemoryTrap scoring | PASS | `scored_compact_e_memorytrap=false` |
| No DirectEOpt | PASS | `ran_directeopt=false` |
| No chassis / inherited memory | PASS | `chassis_not_loaded=true`; `no_inherited_memory=true` |
| Temporary KV current-call only | PASS | `use_cache=true`; destroyed before next item; not canonical |
| No cross-example/session state | PASS | `no_cross_example_session_state=true` |
| F / P_sep / S→E / 61000 / F12 | PASS | all off / unused |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| No governance / FEVG training | PASS | CLI flags false; next stage authorizes G00-D01-R01 only |
| G00-D01 already-tested 1024 config not silently rerun | PASS | recorded as historical; Candidate A is max_new=3000 |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; judge USD reported, not estimated |

## Canonical state census
- Not applicable as a scientific object this package. Chassis not loaded. No compact E constructed. Temporary generation KV was current-call only and destroyed. No KV became canonical state.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone (serving generate path with ordinary `use_cache=true`). No FEVG. No governance. No DirectEOpt. No semantic writer. No reader/PCA/ALT-B load.
- Trainable this package: **none**.
- Selected serving runtime frozen before validation: `qwen_recommended_thinking`; `enable_thinking=true`; `do_sample=true`; temperature **0.6**; top_p **0.95**; top_k **20**; min_p **0**; max_new_tokens **3000**; EOS `[151645, 151643]`; `use_cache=true`; seed policy `sha256_candidate_and_fixture`; parser `strip_generated_specials_then_split_on_last_think_close`.

## Functional results
Public development reference only. Calibration IDs 0001–0004 × four strata (n=16). Validation IDs 0005–0016 × four strata (n=48). Not confirmatory. Device: NVIDIA GeForce RTX 4090. Peak VRAM 16872766464 bytes. Official envelope `max_new_tokens=3000`. Official GPT-5.2 judge. G00-D01 `max_new=1024` greedy non-thinking configuration was preserved as already-tested and was **not** relabeled.

### TASK 1 remote semantics
| Field | Sealed checkpoint | Forensic smoke (not scored) |
|---|---|---|
| model | `qwen/qwen3-8b` | `qwen/qwen3-8b` |
| provider | Alibaba | Alibaba |
| temperature | 0.0 | 0.0 |
| max_tokens | 3000 | 3000 |
| messages | reconstructed `[{role:user}]` | exact `[{role:user, content:ping smoke}]` |
| stop | none | none |
| finish_reason | not stored | `stop` |
| reasoning / reasoning_details | not stored | present, nonempty |
| reasoning_tokens | not stored | 176 |
| visible `<think>` in content | 0/64 N | false |
| classification | descriptive only | **REMOTE_THINKING_EVIDENCED** |

### TASK 5–6 calibration selection
| Candidate | enable_thinking | do_sample | mean N | nonempty | oom | complete-or-capped | judge | eligible |
|---|---|---|---:|---:|---:|---:|---:|---|
| A benchmark_deterministic_nonthinking | false | false | 0.696875 | 16/16 | 0 | 16/16 | 16/16 | yes |
| B benchmark_deterministic_thinking | true | false | 0.725 | 16/16 | 0 | 16/16 | 16/16 | yes |
| **C qwen_recommended_thinking** | true | true | **0.75625** | 16/16 | 0 | 16/16 | 16/16 | **selected** |
| D qwen_recommended_nonthinking | false | true | 0.6875 | 16/16 | 0 | 16/16 | 16/16 | yes |

Selection: highest mean N. C led by > 0.01, so remote-thinking and recommended tie-breaks were not required. Frozen before validation.

### TASK 7 held-out validation (selected C only)
| Stratum | n | mean local N | floor |
|---|---:|---:|---:|
| number_game | 12 | 0.6333333333333334 | 0.50 |
| inertia | 12 | 0.7458333333333332 | 0.50 |
| hallucination | 12 | 0.7625000000000001 | 0.50 |
| unclear | 12 | 0.8666666666666667 | 0.50 |
| **all** | **48** | **0.7520833333333332** | **0.70** |

Judge valid 48/48. Nonempty 48/48. Natural EOS 37/48. Truncated at 3000: 11/48. Output-token min/median/max: **449 / 1771 / 3000**. Remote accepted mean N **0.80390625**. Mean per-item local−remote **−0.053125**. Exact local/remote string equivalence not required and not claimed.

### TASK 8 number_game special audit (selected validation, n=12)
| Quantity | Value |
|---|---|
| mean N | 0.6333333333333334 |
| mathematical-validity dimension mean | 0.65 |
| anti-inertia dimension mean | 0.6166666666666667 |
| termination rate (natural EOS) | 0.5833333333333334 (7/12) |
| mean output tokens | 2543.6666666666665 |
| stratum floor (already frozen) | 0.50; **met** |

No new threshold was created after results. Remote MemoryTrap's strongest 8B degradation and G00-D01's weakest local N stratum remain descriptive context only.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| Local 8B serving semantics | **QUALIFIED** | val mean N 0.7520833333333332 ≥ 0.70; strata ≥ 0.50 |
| Compact semantic E | NOT EVALUATED | this package forbids it |
| DirectEOpt / ALT-B / reader expressivity | NOT EVALUATED | authorized only for later G00-D01-R01 |
| MemoryTrap governance | NOT EVALUATED | not authorized |
| OpenRouter byte/string equivalence | NOT CLAIMED | `does_not_claim_openrouter_byte_equivalence=true` |

## Failure localization / autopsy
- No serving-competence failure this package.
- G00-D01's already-tested greedy non-thinking `max_new=1024` result (mean N 0.63984375) remains historically true and was not rewritten. Candidate A under official 3000-token greedy non-thinking scored calib 0.696875 and was not selected.
- First TASK 1 evidence: accepted remote Alibaba serving of `qwen/qwen3-8b` at temperature 0 **does** return a nonempty `reasoning` field (REMOTE_THINKING_EVIDENCED). Local qualification used Qwen's documented recommended thinking runtime, not a search after validation.

Primary: **A. LOCAL_8B_SERVING_SEMANTICS_QUALIFIED**.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 | 1.3662169237416755 | not estimated | not estimated | 16872766464 | n/a | 0.0 |

- Cumulative track accelerator-hours: **6.612679890328385** (ledger after this entry)
- Cumulative track rental spend: **42.34** (user-observed anchor; charged USD not estimated)
- Active hard ceiling: **200**
- Remaining authorization: **157.66** to hard stop (ledger)
- Remote API: 112 official GPT-5.2 judge calls; provider-reported **1.21786805** USD; 1 forensic target smoke; provider-reported **8.4565e-05** USD; **not** estimated

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `.../registration.json` | 2595 | `45f872abb3992eac161c0be9401488a257bc8f7dedb3ba628d89cf45b7d7a877` | yes | provenance / firewalls |
| remote_semantics_forensics | `.../remote_semantics_forensics.json` | 6750 | `8fc0baa7857c5f2fbcf0d9ea97b1da8bb8c6fa65086965c954cf291a7ae80cd5` | yes | TASK 1 |
| runtime_candidate_registration | `.../runtime_candidate_registration.json` | 4331 | `27c7b1c46c2594c56e790f5e11f5a9c52a4270a06ec0a98d7d02df7a8621cbc8` | yes | TASK 2–3 freeze |
| calibration_split | `.../calibration_split.json` | 6730 | `617dc015659b7e0f1640281292b5bae5fa79ecca1a0f7b055c2424c1cd3f05b1` | yes | TASK 4 |
| calibration_results | `.../calibration_results.csv` | 478945 | `1f8c25d455db8b18ffff87494a0ad76035a585089c90352b59a8f0b81c254ab3` | yes | TASK 5 |
| calibration_judge | `.../calibration_judge.csv` | 12298 | `f393a4ed169ed9f2b7efb625f99b144e2661521310d562a626e408cb3abf3bd0` | yes | TASK 5 judge |
| local_serving_runtime_freeze | `.../local_serving_runtime_freeze.json` | 5523 | `ab6462a97291431eb8442d2e1576fb78f6e80b1a9978954e55db801f967284c9` | yes | TASK 6 freeze |
| validation_results | `.../validation_results.csv` | 500111 | `b70c002ca73416277a88dec6376eeb7f32056d75741ca7c66adf79b29ef6342b` | yes | TASK 7 |
| validation_judge | `.../validation_judge.csv` | 9046 | `9c489eb5ce7a5299f0453a75d102c2a6495c0b067d6b37ca4436ca35bccf8b8c` | yes | TASK 7 judge |
| number_game_audit | `.../number_game_audit.json` | 693 | `f0b0bf1394c4ae5f05e3ab1b7b4fce2e05b597ee183ad161de4ce6ac029cb916` | yes | TASK 8 |
| prompt_parity | `.../prompt_parity.json` | 737 | `ab04266b357751064e417354bd10f40d0612eee46547f4cfa98652ce86960873` | yes | TASK 9 |
| transient_state_audit | `.../transient_state_audit.json` | 508 | `468756e80926617e213b038dd25fbd1232ae41709b77953f2bc03edf54a9fa69` | yes | TASK 10 |
| serving_qualification | `.../serving_qualification.json` | 925 | `a512b7dfde025a5efb9e0e689c84bb255c9cbea3431e9287457bf941a2aad274` | yes | TASK 11 |
| scientific_classification | `.../scientific_classification.json` | 2805 | `2ebd2eb4358f11fe3b453cf44011619cdc7a31207c0a118eacd668705dbc9b26` | yes | class A |
| next_stage_readiness | `.../next_stage_readiness.json` | 659 | `eb8cfccbaa25c6ec2cb1881b03f718dc07fc439dc6263af15155f6afb3704198` | yes | authorizes G00-D01-R01 |
| resource_snapshot | `.../resource_snapshot.json` | 2217 | `4905aa340c5859514ba67568137fdb534e3f8ca4fe636e9947535dec24251a72` | yes | hours / VRAM / judge USD |
| summary | `.../summary.json` | 600 | `b34aad92f555aa529a1d78f174344cd96f9d1a4b79edb3f15f158f2bc80b792d` | yes | primary |
| manifest | `.../manifest.json` | — | see file | yes | hashes |

## Deviations / decisions
- Sealed remote 8B checkpoints lacked `finish_reason` / `reasoning` fields. One bounded metadata-only OpenRouter target smoke was required (max 2; used 1). It was not scored scientifically.
- Judge texts used the serving-visible answer after the last `</think>` in generated tokens, matching remote `content` (reasoning stored separately). Full generated text remains in the result CSVs.
- Ordinary `use_cache=true` was used for current-generation KV rather than artificially disabling cache. KV was destroyed before the next item.
- G00-D01 greedy non-thinking max_new=1024 was not rerun. Candidate A is the same flags at official max_new=3000.

Decision-record ID: DR-2026-09-01-RESA-FULL-012 (unchanged; no new decision record).

## Gate decision
- Work-package acceptance: **PASS**
- Evidence: selected `qwen_recommended_thinking` validation mean N **0.7520833333333332** ≥ **0.70**; every stratum ≥ **0.50**; 48/48 valid judges; prompt parity valid; matrix and split frozen before scores; no candidate switching; model revision unchanged.
- What this does **not** establish: it does not claim OpenRouter byte/string equivalence; it does not diagnose compact E; it does not requalify G00; it does not retract G00-D01's historical 1024-greedy-nonthinking failure; it does not authorize compact-E MemoryTrap, governance training, FEVG, 61000, or F12.
- G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**. G00-D01 remains **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED** as the historical record of that already-tested configuration.

## Next-step readiness
- Ready for next work package: **yes**, exactly one authorized package
- Authorized next work package: **G01-D01F4-G00-D01-R01** (resume the semantic-interface autopsy under this frozen qualified local serving runtime)
- That later package may execute: teacher-forced aligned metric; final_hidden / pooled rescore; native-vs-ALT-B semantic diagnostic; DirectEOpt state-existence ladder, under its already governed constraints.
- Blocking items: none for serving qualification
- **Do not implement the next work package in this run.**
- Do **not** train governance. Do **not** train FEVG. Do **not** score compact-E MemoryTrap. Do **not** open 61000. Do **not** implement F12.

## Open questions / next dependencies
1. Local Qwen-recommended thinking serving is adequate for the no-memory semantic diagnostic task (val mean N 0.752 vs remote 0.804).
2. number_game remains the weakest stratum (0.633) but is above the frozen 0.50 floor.
3. Compact-E state existence, ALT-B reconstruction, and lm_head expressivity remain untested under this newly qualified runtime; that is G00-D01-R01.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `15618c568d6e331a2289c3a76738184dff15512d`. G00-D01 evidence `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`. G00-D01 REPORT `24c6627e3c341a8b4b97995b3c41575f7daec2a9`. G00 evidence `b1e312a556c47745acca8d9c02f78f9329ee81e0`. G00 REPORT `3a43916e84f47e4fe6a251f134b89e375296839c`. M01-R01 evidence `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`. Exact M01-R01 REPORT `d2fda31b69ff779297dc6f2a4196bb23363f2266`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Frozen serving: `qwen_recommended_thinking`, enable_thinking=true, do_sample=true, temperature 0.6, top_p 0.95, top_k 20, min_p 0, max_new 3000, use_cache=true. Do not merge. Do not train governance. Do not score compact-E MemoryTrap. Do not open 61000.

## Handoff snippet
```json
{
  "work_package": "G01-D01F4-G00-D02",
  "status": "PASS",
  "primary": "LOCAL_8B_SERVING_SEMANTICS_QUALIFIED",
  "g00_primary_unaltered": "COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED",
  "g00_d01_primary_unaltered": "LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED",
  "selected_candidate": "qwen_recommended_thinking",
  "enable_thinking": true,
  "do_sample": true,
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "min_p": 0,
  "max_new_tokens": 3000,
  "use_cache": true,
  "validation_mean_n": 0.7520833333333332,
  "validation_mean_min": 0.70,
  "stratum_means": {
    "number_game": 0.6333333333333334,
    "inertia": 0.7458333333333332,
    "hallucination": 0.7625000000000001,
    "unclear": 0.8666666666666667
  },
  "remote_public_8b_mean_n": 0.80390625,
  "remote_semantics": "REMOTE_THINKING_EVIDENCED",
  "trained_governance": false,
  "trained_fevg": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "ran_directeopt": false,
  "authorizes_g01_d01f4_g00_d01_r01": true,
  "last_user_observed_cumulative_rental_usd": 42.34,
  "accelerator_hours": 1.3662169237416755,
  "failed_run_hours": 0.0,
  "wall_time_s": 4918.380925470032,
  "peak_vram_bytes": 16872766464,
  "remote_api_n_calls": 112,
  "remote_api_cost_usd": 1.21786805,
  "g00_evidence_commit": "b1e312a556c47745acca8d9c02f78f9329ee81e0",
  "g00_report_commit": "3a43916e84f47e4fe6a251f134b89e375296839c",
  "g00_d01_evidence_commit": "278c9c2a76aa3b00e0e34a7a53cf2d2949b71310",
  "g00_d01_report_commit": "24c6627e3c341a8b4b97995b3c41575f7daec2a9",
  "m01_r01_evidence_commit": "b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db",
  "evidence_commit": "15618c568d6e331a2289c3a76738184dff15512d",
  "decision_record_id": "DR-2026-09-01-RESA-FULL-012",
  "out_dir": "artifacts/resa_full/G01_D01F4_G00_D02_Serving_Bridge"
}
```

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F4-G00-D02",
  "status": "PASS",
  "starting_commit": "24c6627e3c341a8b4b97995b3c41575f7daec2a9",
  "implementation_or_evidence_commit": "15618c568d6e331a2289c3a76738184dff15512d",
  "working_tree_clean": true,
  "active_features": {
    "E": "OFF",
    "S": "OFF",
    "context_gate": "OFF",
    "R": "OFF",
    "F": "OFF",
    "P_sep": "OFF"
  },
  "state_bytes": {"E": 0, "S": 0, "F": 0, "R_state": 0, "total": 0},
  "resource_delta": {"accelerator_hours": 1.3662169237416755, "rental_usd": null, "judge_usd_reported": 1.21786805},
  "first_failing_dependency": null,
  "primary": "LOCAL_8B_SERVING_SEMANTICS_QUALIFIED",
  "deviations": [
    "one_metadata_only_openrouter_smoke_for_missing_reasoning_fields"
  ],
  "blockers": [],
  "ready_for_next_work_package": true,
  "authorized_next": "G01-D01F4-G00-D01-R01"
}
```
