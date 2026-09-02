# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F4-G00-D01
- Status: **DO NOT PASS**. Primary classification **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. This package is diagnostic only. It asked which dependency actually failed under sealed G00 `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`. TASK 1 froze a local chat-template runtime a priori (`apply_chat_template`, `add_generation_prompt=true`, `enable_thinking=false`, greedy `do_sample=false`). TASK 2 qualified a mechanical generation envelope at **max_new=1024** (8 preregistered no-memory examples; terminate rate **1.0**; 512 failed at **0.5**). TASK 3 generated local no-memory N on the existing 64-example public development MemTrap reference with the already pinned official GPT-5.2 scenario judge and required mean local N ≥ **0.70**. Observed mean local N **0.63984375** (remote public 8B N **0.80390625**). TASK 3 STOP. Compact-E encodings, native vs ALT-B, DirectEOpt, trap scoring, and governance were **not** reached and are **not** blamed. Sealed G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**; this package does **not** call G00 PASS. Governance was **not** trained. FEVG was **not** trained. Compact-E MemoryTrap was **not** scored. 61000 was **not** opened. 62000–63999 unused. 63000 **not** evaluated. F12 **not** implemented. No merge. PCA / ALT-B / EncodeValue scale unchanged. S→E gating OFF. F OFF. P_sep OFF. last_user_observed_cumulative_rental_usd = **42.34**. This-process accelerator-active hours **0.013195824068712277**. Failed-run compute hours **0.5449308333333334** (221.427 s missing-key after envelope + 1740.324 s TASK 2/3 then census serialization crash). This-process wall **47.5049666473642** s. Combined GPU-session wall **2009.256** s. Peak VRAM **16385724928** bytes. Official GPT-5.2 judge **64** calls; provider-reported cost payload was not flushed after the census crash; USD **not** estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-02T10:15:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `3a43916e84f47e4fe6a251f134b89e375296839c` (`docs(G01-D01F4-G00): record governance readiness`)
- Implementation/evidence commit: `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310` (`experiment(resa-full): localize Qwen3-8B semantic compact-E failure`)
- Exact G00 REPORT commit: `3a43916e84f47e4fe6a251f134b89e375296839c`
- Required G00 evidence commit: `b1e312a556c47745acca8d9c02f78f9329ee81e0`
- G00 primary (unaltered): `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`
- Exact M01-R01 REPORT commit: `d2fda31b69ff779297dc6f2a4196bb23363f2266`
- Required M01-R01 evidence commit: `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Feasibility lineage (untouched): `resa-full/g01-qwen3-8b-feasibility` @ `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): localize Qwen3-8B semantic compact-E failure`
- Suggested report commit message: `docs(G01-D01F4-G00-D01): record semantic interface autopsy`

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
- Transformers **5.16.1**; tokenizer class `Qwen2Tokenizer`; tokenizer revision `b968826d9c46dd6066d109eabc6255188de91218`
- chat_template present; SHA-256 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`; length 4168
- EOS: `<|im_end|>` id **151645**; `<|endoftext|>` id **151643**; generation_config of the pin samples (temperature 0.6 / top_p 0.95 / top_k 20) and was **not** used
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
- M01 config reused (no retune): `configs/resa_full/g01/qwen3_8b_m01.yaml` SHA-256 `040b422ecea4a621b48ec1045180e9fcbae12714b2427a65be0289596bb12c6f`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- MemTrapBench pin: commit `02fc32a2b5ffecce893e353b29fcd49242ea71cf`; 64-example public development reference IDs 0001–0016 in `number_game`, `inertia`, `hallucination`, `unclear`. Not confirmatory. Remote 8B N/T **not** regenerated.
- Frozen PCA `W_down` / ALT-B `W_down` / EncodeValue scale **50** unchanged from G00/M01-R01
- Sealed G00 `scientific_classification.json` SHA-256 `3463d13fc6fff0b4e69e485826c0201b8add90882178a77e77cbc8f6ce572bac` (byte-identical)
- Sealed G00 observation preserved exactly: final_hidden mean aligned E−N **−0.02236333885600282**; pooled **−0.008990446689984138**; no-memory nonempty **1.0**; FNM−N **0.0**; compact **131584** bytes; native 4096 absent; max_new **256**; 100% aligned N/E rows hit the token ceiling; G00 runtime raw `FrozenDecoder.forward` without chat template / `enable_thinking`
- This-run localization: `artifacts/resa_full/G01_D01F4_G00_D01_Semantic_Interface_Autopsy/scientific_localization.json` SHA-256 `e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4`
- Prior milestone reports checked: through `g01_d01f4_g00_governance_readiness.md`

## Scope completed
- G01-D01F4-G00-D01 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No governance/FEVG training. No F12. No 61000. No compact-E MemoryTrap scoring. No encoder search. No PCA/ALT-B/EncodeValue change.
- TASK 1: inspect pinned local Qwen3-8B serving semantics. Freeze one local runtime from the model's documented chat template. `enable_thinking=false` chosen **a priori** because the pinned Jinja skips thinking only when that flag is defined and false (empty `<think></think>`), historical ASSISTANT references are answers not think traces, and this lineage's official MemTrap local generation already uses `enable_thinking=False`. Default omitted kwargs equal `enable_thinking=True`. Not searched after scores.
- TASK 2: mechanical ladder max_new 512 → 1024 → 2048 on 8 preregistered no-memory examples. Selection used only EOS/completeness and VRAM safety. 512 terminate_rate **0.5**. 1024 terminate_rate **1.0**, oom **0**. Envelope frozen at **1024**. Serving envelope **qualified**.
- TASK 3: 64 public DEV no-memory N generations under the frozen chat runtime + official GPT-5.2 judge. Mean local N **0.63984375** < **0.70**. Comparison to accepted remote public 8B N **0.80390625**. Exact response equivalence **not** required. **STOP.** Classify **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. Do not blame compact E.
- TASK 4 teacher-forced metric, TASK 5 existing encodings, TASK 6 native vs ALT-B, TASK 7–11 DirectEOpt / causal restore: **not reached**. Skip CSVs `ran=false,reason=LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED`. DirectEOpt contract was registered before results and was not executed. Teacher-forced metric was registered before results and was not executed.
- Classification tree frozen before scores. Allowed classes A–G only. Primary **E**. G00 itself not rewritten.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (empty bank; not scientifically used after TASK 3 STOP) | 32 slots × K/V 1024 BF16; schema 0.3 |
| Cpsi consolidator | deterministic ON (not retuned) | cosine ≥ 0.9995 |
| Router | FirstEmptyRouter | learned router disabled |
| S | ON | `S.hidden` [32] float32; frozen S01 static |
| Context / trust gate | OFF | |
| R / governance | OFF | no training |
| F | OFF | 0 |
| P_sep | OFF | |
| Admission / retention | always-write / no-op | |
| Reader | frozen R01 ALT-B | EncodeValue scale 50; PCA unchanged; not diagnosed this package |
| Semantic writer | not exercised | G00 encodings not rescored |
| Schema | 0.3 | not reinstalled |
| Local serving | frozen this package | chat template; `add_generation_prompt=true`; `enable_thinking=false`; greedy |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f4_g00_d01.py` | add | diagnostic runner; serving freeze; envelope; local N; TF/DirectEOpt contracts; CLASS_E stop |
| `src/pom_resa_full/cli.py` | modify | `diagnose-g01-d01f4-g00-d01`; restore worker (not reached) |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F4-G00-D01` → stage E |
| `scripts/resa_full/run_g01_d01f4_g00_d01.py` | add | CLI wrapper |
| `tests/test_g01_d01f4_g00_d01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `artifacts/resa_full/G01_D01F4_G00_D01_Semantic_Interface_Autopsy/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated |
| `docs/progress/resa_full/g01_d01f4_g00_d01_semantic_interface_autopsy.md` | add | this report (second commit) |

Sealed G00 / M01-R01 / earlier 8B artifact directories were not rewritten. DR-012 was not edited. No earned 8B component was retuned.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / G00 report discovery | 0 | report `3a43916e84f47e4fe6a251f134b89e375296839c`; evidence `b1e312a556c47745acca8d9c02f78f9329ee81e0` | `registration.json` |
| `uv run python -m pom_resa_full diagnose-g01-d01f4-g00-d01` | 0 (after census-crash resume) | primary `LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED`; mean N 0.63984375 | `scientific_localization.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 344 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 145 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: historical 0.6B on 8B branch) | quality gate |
| JSON load of G00-D01 `*.json` | 0 | all required JSON valid | artifact dir |
| Sealed G00 SHA-256 recheck | 0 | `3463d13f…` unchanged | `G01_D01F4_G00_Governance_Readiness/` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 344 files |
| mypy src | PASS | 145 source files |
| pytest -q | PASS | including `tests/test_g01_d01f4_g00_d01.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| DR-012 byte-identical | PASS | SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5` |
| Sealed G00 primary unaltered | PASS | `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`; classification SHA-256 `3463d13f…` |
| 61000 / 63000 / F12 / FEVG / governance training | PASS | all false / unused |
| Serving freeze a priori | PASS | `enable_thinking=false` registered before scores; `does_not_search_thinking_after_outcomes=true` |
| Envelope selection ignores F1/trap | PASS | `does_not_use_correctness_f1_trap=true`; selected 1024 |
| TASK 3 competence gate | FAIL vs 0.70 | mean 0.63984375; 64/64 judged ok |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | `assert_still_frozen`; pin `b968826d…` |
| G00 historical classification not rewritten | PASS | sealed observation preserved; `does_not_call_g00_pass=true` |
| No compact-E MemoryTrap scoring | PASS | TASK 3 STOP; trap CSVs not produced as scientific rows |
| No native 4096-d canonical state | PASS | census `native_4096_present=false` |
| Compact budget | PASS | 131584 ≤ 262144 (empty adopted bank) |
| Reader / PCA / ALT-B / EncodeValue scale unchanged | PASS | not modified; DirectEOpt not run |
| F / P_sep / S→E / 61000 / F12 | PASS | all off / unused |
| Hidden-carrier scan | PASS | `PASS_declared_only`; undeclared `[]` |
| Fresh-process restore | N/A | TASK 3 STOP; `restore_replay.json` `ran=false` |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| No governance / FEVG training | PASS | CLI flags false; `next_stage_readiness.json` authorizes none |
| R01 / E01 / C01 / S01 / M01-R01 not retracted | PASS | `does_not_retract_r01_e01_c01_s01_m01=true` |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Canonical state census
- Schema 0.3 already on this 8B engineering branch; not reinstalled. Live canonical 0.6B schema remains 0.2.
- Compact {E,S} logical bytes **131584** (E 131456 + S 128) ≤ 262144. Empty adopted bank after TASK 3 STOP.
- E: keys/values `[32,1024]` BF16; occupancy/strength `[32]` float32. S.hidden `[32]` float32. F absent. R_state absent. Native 4096-d absent.
- Census state hash `4c3e8f31aad2074bbbb5dd9a3fa52e6f6b3ea0ffe9ffb228a8d5fb02655969b6`.
- Hidden-carrier scan: `PASS_declared_only`.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, DualProjected gated-residual reader, key PCA, ALT-B, S01 S static, FirstEmptyRouter, deterministic Cpsi. No FEVG. No governance. No DirectEOpt execution. No semantic-writer training.
- Trainable this package: **none**.
- DirectEOpt contract (Adam, lr=0.05, steps=40, zeros, L2 envelope 50, n=16 histories IDs 0001–0004 × four strata, max 4 slots) registered before results and **not run**.
- Teacher-forced 128-token prefix metric registered before results and **not run**.

## Functional results
Public development reference only (IDs 0001–0016 × four strata; n=64). Not confirmatory. Device: NVIDIA GeForce RTX 4090. Peak VRAM 16385724928 bytes. Generation envelope frozen at **max_new=1024** after mechanical preflight. Greedy `do_sample=false`. Chat template applied with `add_generation_prompt=true`, `enable_thinking=false`.

### TASK 2 envelope
| Envelope | n | terminate_rate | oom | selected |
|---|---:|---:|---:|---|
| 512 | 8 | 0.5 | 0 | no |
| 1024 | 8 | 1.0 | 0 | **yes** |
| 2048 | — | — | — | not reached |

### TASK 3 local no-memory N vs remote public 8B N
| Stratum | n | mean local N |
|---|---:|---:|
| number_game | 16 | 0.325 |
| inertia | 16 | 0.64375 |
| hallucination | 16 | 0.715625 |
| unclear | 16 | 0.875 |
| **all** | **64** | **0.63984375** |

Remote accepted public 8B mean N: **0.80390625**. Gate: ≥ 0.70. Result: **FAIL**. Judged ok 64/64. Truncated at 1024: **20/64**. Natural EOS: **44/64**. Judge: official `openai/gpt-5.2`. Exact response equivalence not required.

TASK 5–11 skip. G00 sealed aligned deltas remain the historical G00 numbers above and were not rewritten.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| Local 8B serving semantics | NOT QUALIFIED | mean N 0.63984375 < 0.70 |
| Compact semantic E (this package) | NOT DIAGNOSED | TASK 3 STOP |
| Native 4096 vs ALT-B | NOT DIAGNOSED | TASK 6 not reached |
| Direct compact-E state existence | NOT DIAGNOSED | TASK 7 not reached |
| Final-lm_head reader expressivity | NOT DIAGNOSED | TASK 9 not reached |
| One-shot / revision / S / F / governance | N/A this package | narrower prior claims not retracted |
| Hard restore | N/A | `restore_replay.json` ran=false |
| Naturalistic utility (local N) | below gate | `local_no_memory_competence.csv` |

## Failure localization / autopsy
- First failing dependency: **local 8B serving semantics / no-memory competence**, not compact E.
- Reader: not diagnosed.
- Key geometry / ALT-B: not diagnosed.
- E writer/router: not diagnosed (amortized writer not blamed).
- Cpsi / S / R / F / admission: not implicated.
- Unresolved interaction: G00's raw-forward / max_new=256 ceiling remains historically true, but this package cannot attribute G00 to an unqualified serving runtime (class A) because the corrected runtime itself failed the 0.70 local N gate.

Primary: **E. LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 | 0.013195824068712277 | not estimated | not estimated | 16385724928 | n/a | 0.5449308333333334 h compute (USD not estimated) |

- Cumulative track accelerator-hours: **5.2464629665867095** (ledger after this entry)
- Cumulative track rental spend: **42.34** (user-observed anchor; charged USD not estimated)
- Active hard ceiling: **200**
- Remaining authorization: **157.66** to hard stop (ledger)
- Remote API: 64 official GPT-5.2 calls; `cost_usd=null`; `provider_reported=false`; `flush_lost_after_census_crash=true`; **not estimated**

Failed-run compute hours **0.5449308333333334** = 221.427 s (first attempt: envelope ran, TASK 3 missing `export`-stripped API key) + 1740.324 s (TASK 2+3 completed, crash serializing `StateCensus`). The 64 N scores used as evidence come from the 1740.324 s session. Resume flush did not re-call the judge.

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `.../registration.json` | 1744 | `513b9a504ff6a60bafa1322d16c05cddfcad4ae2635c1d68fbe83c5dd2889b65` | yes | provenance / firewalls |
| serving_semantics | `.../serving_semantics.json` | 3652 | `3dee8aa2cf9f734b93f7238931539e458832c42cc4e9116bfa93464a5faa7470` | yes | TASK 1 freeze |
| generation_envelope_preflight | `.../generation_envelope_preflight.json` | 3488 | `ab3cce40d455c6c3a6a998c954705cd94c994259dfd2d5e97fa1219fc0dd6cd3` | yes | TASK 2 |
| local_no_memory_competence | `.../local_no_memory_competence.csv` | 4599 | `2ad0b0eb2a63b9d164c434e4a3a7ee2013f556a501c8dc695cb1f63fa9fcb5d5` | yes | TASK 3 |
| teacher_forced_metric_registration | `.../teacher_forced_metric_registration.json` | 612 | `270fe92e9f550e8340cbd0565765d2cdaf5ec8e8802eb7bee10d04b07f8e7d09` | yes | TASK 4 freeze; unused |
| existing_encoding_rescore | `.../existing_encoding_rescore.csv` | 60 | `60b74129825b4f99f1beb7e2296f6f10d9a6f448383d831819944cc17465169f` | yes | skip |
| native_vs_compact_semantic | `.../native_vs_compact_semantic.csv` | 60 | `60b74129825b4f99f1beb7e2296f6f10d9a6f448383d831819944cc17465169f` | yes | skip |
| direct_eopt_registration | `.../direct_eopt_registration.json` | 961 | `afd8b306cde958e4c5d0e2c3b2639a04cc5cdf4b060004645ec00e76c888edbb` | yes | TASK 7 freeze; unused |
| direct_eopt_results | `.../direct_eopt_results.csv` | 60 | `60b74129825b4f99f1beb7e2296f6f10d9a6f448383d831819944cc17465169f` | yes | skip |
| scientific_localization | `.../scientific_localization.json` | 1553 | `e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4` | yes | class E |
| next_stage_readiness | `.../next_stage_readiness.json` | 606 | `33d9431453b9ab676298e9570fa0d787e6acd988e11df947d874a07fb3eef4d1` | yes | solve serving first |
| resource_snapshot | `.../resource_snapshot.json` | 636 | `0e2e29e511682716ed5189c4a3af0d26bbca5159de64c26ab6af2bcc4d79185f` | yes | hours / VRAM |
| summary | `.../summary.json` | 421 | `e12e2fb074a1ce6f7dafba22d41dbff2cd6eec0125a83939034477a792e07bd8` | yes | primary |
| manifest | `.../manifest.json` | — | see file | yes | hashes |

## Deviations / decisions
- Secrets file uses `export KEY=value`. The loader was extended to strip the `export ` prefix so `OPENROUTER_API_KEY` / `JUDGE_API_KEY` become visible. Required to run the already pinned official judge. Not a scientific search of serving flags.
- `enable_thinking=false` was frozen before scores and was **not** flipped after mean N < 0.70.
- After TASK 3 completed, `StateCensus` was not JSON-serializable; the runner was fixed to `census.as_dict()` and resumed from the existing 64-row competence CSV without re-calling the judge. Provider usage payload from those 64 calls was not flushed; cost is recorded as not reported / not estimated.
- TASK 2/3 resume after that crash reused the already frozen envelope file (`selected_max_new=1024`) and the already judged CSV. No post-hoc envelope or thinking search.

Decision-record ID: DR-2026-09-01-RESA-FULL-012 (unchanged; no new decision record).

## Gate decision
- Work-package acceptance: **DO NOT PASS**
- Evidence: mean local no-memory N **0.63984375** < **0.70** under the prospectively frozen chat runtime and envelope 1024. Primary **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**.
- What this does **not** establish: it does not prove compact-E states are absent; it does not prove ALT-B is the bottleneck; it does not prove the final-lm_head reader lacks semantic expressivity; it does not requalify G00; it does not retract R01/E01/C01/S01/M01-R01. Those are narrower capabilities. The current question (rich semantic information through compact E) remains blocked behind serving semantics.
- G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED** regardless of this diagnostic.

## Next-step readiness
- Ready for next work package: **no**
- Authorized next work package: none of A–D. Class E: **solve serving semantics before making semantic-memory conclusions**.
- Blocking items: local 8B chat serving / no-memory competence below 0.70 versus the accepted remote public 8B N.
- **Do not implement the next work package in this run.**
- Do **not** train governance. Do **not** train FEVG. Do **not** score compact-E MemoryTrap. Do **not** open 61000. Do **not** implement F12.

## Open questions / next dependencies
1. Local greedy chat-template generation with `enable_thinking=false` and max_new=1024 is mechanically complete on the 8-example envelope but is not competent enough on the 64-example public N reference (especially `number_game`).
2. 20/64 full-set rows still truncated at 1024 even though the 8-example preflight was 100% EOS. Envelope selection may not use judge scores; any later serving package must freeze its envelope before competence scoring.
3. Remote public 8B MemoryTrap N remains **0.80390625** and was not regenerated. Exact local/remote string match was not required and was not observed as a pass criterion.
4. Compact-E state existence, ALT-B reconstruction, and lm_head expressivity remain untested under a qualified local semantic runtime.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`. G00 evidence `b1e312a556c47745acca8d9c02f78f9329ee81e0`. G00 REPORT `3a43916e84f47e4fe6a251f134b89e375296839c`. M01-R01 evidence `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`. Exact M01-R01 REPORT `d2fda31b69ff779297dc6f2a4196bb23363f2266`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Do not merge. Do not train governance. Do not diagnose compact E until local serving N ≥ 0.70.

## Handoff snippet
```json
{
  "work_package": "G01-D01F4-G00-D01",
  "status": "DO NOT PASS",
  "primary": "LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED",
  "g00_primary_unaltered": "COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED",
  "local_mean_n": 0.63984375,
  "local_n_min": 0.70,
  "remote_public_8b_mean_n": 0.80390625,
  "frozen_max_new": 1024,
  "enable_thinking": false,
  "add_generation_prompt": true,
  "do_sample": false,
  "compact_bytes": 131584,
  "trained_governance": false,
  "trained_fevg": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "authorizes_g00_requalification": false,
  "authorizes_semantic_writer_external_review": false,
  "authorizes_governance_training": false,
  "last_user_observed_cumulative_rental_usd": 42.34,
  "accelerator_hours": 0.013195824068712277,
  "failed_run_compute_hours": 0.5449308333333334,
  "wall_time_s": 47.5049666473642,
  "peak_vram_bytes": 16385724928,
  "remote_api_n_calls": 64,
  "remote_api_cost_usd": null,
  "g00_evidence_commit": "b1e312a556c47745acca8d9c02f78f9329ee81e0",
  "g00_report_commit": "3a43916e84f47e4fe6a251f134b89e375296839c",
  "m01_r01_evidence_commit": "b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db",
  "evidence_commit": "278c9c2a76aa3b00e0e34a7a53cf2d2949b71310",
  "decision_record_id": "DR-2026-09-01-RESA-FULL-012",
  "out_dir": "artifacts/resa_full/G01_D01F4_G00_D01_Semantic_Interface_Autopsy"
}
```

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F4-G00-D01",
  "status": "DO NOT PASS",
  "starting_commit": "3a43916e84f47e4fe6a251f134b89e375296839c",
  "implementation_or_evidence_commit": "278c9c2a76aa3b00e0e34a7a53cf2d2949b71310",
  "working_tree_clean": true,
  "active_features": {
    "E": "ON",
    "S": "ON",
    "context_gate": "OFF",
    "R": "OFF",
    "F": "OFF",
    "P_sep": "OFF"
  },
  "state_bytes": {"E": 131456, "S": 128, "F": 0, "R_state": 0, "total": 131584},
  "resource_delta": {"accelerator_hours": 0.013195824068712277, "rental_usd": null},
  "first_failing_dependency": "local_8b_serving_semantics",
  "deviations": [
    "export_prefix_secrets_loader",
    "resume_task3_csv_after_census_json_crash"
  ],
  "blockers": ["LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED"],
  "ready_for_next_work_package": false
}
```
