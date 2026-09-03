# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F4-G00-D01-R01
- Status: **DO NOT PASS**. Primary classification **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE**. This package is diagnostic only. It resumed the sealed G00-D01 semantic-interface autopsy under independently qualified G00-D02 local serving (`qwen_recommended_thinking`; validation mean N **0.7520833333333332**). Serving was **not** requalified. TASK 1 froze n=16 public-development histories (IDs 0001–0004 × `number_game`, `inertia`, `hallucination`, `unclear`; up to 4 most recent complete USER→ASSISTANT pairs; no final MemTrap trigger). TASK 2 registered the sealed G00-D01 teacher-forced metric (first 128 reference tokens; SHA-256 `270fe92e…`). TASK 3 rescored the two sealed G00 encodings under the qualified runtime with common-random-number free-generation: `final_hidden` mean delta_TF **−0.3810148996234776** (positive frac **0.1875**; mean free E−N **−0.005886334613135775**); `pooled` mean delta_TF **−0.22633384027735562** (positive frac **0.0**; mean free E−N **−0.0058446260571818846**). Prospective existing-writer gate failed. TASK 4 native vs ALT-B (matched L2=50) remained diagnostic and did not classify. TASK 5 adopted the sealed G00-D01 DirectEOpt contract (Adam, lr=0.05, 40 steps, zeros, reconstructed-norm envelope 50, n=16, max slots 4, weight_decay=0.0, per-forward L2 renormalize; not silently retuned). TASK 6–7 single-slot compact DirectEOpt: mean delta_TF **−0.3252730463733359**; positive frac **0.50** < **0.75**; mean free E−N **−0.0398148965154767**; gate **FAIL**. TASK 8–9 / TASK 11 not reached. TASK 10 native 4096 DirectOpt control: mean delta_TF **−3.289122543425228**; positive frac **0.125**; mean free E−N **−0.07596058488593475**; gate **FAIL**. Compact and native both failed the state-existence gate, so class **E**. Hidden-carrier audit **PASS_declared_only**. Compact census **131584** bytes. Sealed G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**. Sealed G00-D01 remains **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. Sealed G00-D02 remains **LOCAL_8B_SERVING_SEMANTICS_QUALIFIED**. Those strings were **not** rewritten. Compact-E MemoryTrap was **not** scored. Governance was **not** trained. FEVG was **not** trained. 61000 was **not** opened. 62000–63999 unused. 63000 **not** evaluated. F12 **not** implemented. No merge. PCA / ALT-B / EncodeValue scale unchanged. S→E gating OFF. F OFF. P_sep OFF. last_user_observed_cumulative_rental_usd = **42.34**. Successful accelerator hours **5.952341507550639**. Failed-run hours **0.0**. Wall **21428.429427182302** s. Peak VRAM **17636435968** bytes. Official GPT-5.2 judge **0** calls. Costs **not** estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-02T19:00:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `f38b18a21a31521ee702f3a5742fd248f1e9d603` (`docs(G01-D01F4-G00-D02): record local serving bridge`)
- Implementation/evidence commit: `44b040a2a92f89fa1907d3b2d1a0051965705485` (`experiment(resa-full): localize compact semantic state existence`)
- Exact G00-D02 REPORT commit: `f38b18a21a31521ee702f3a5742fd248f1e9d603`
- Required G00-D02 evidence commit: `15618c568d6e331a2289c3a76738184dff15512d`
- Exact G00-D01 REPORT commit: `24c6627e3c341a8b4b97995b3c41575f7daec2a9`
- Required G00-D01 evidence commit: `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`
- Exact G00 REPORT commit: `3a43916e84f47e4fe6a251f134b89e375296839c`
- Required G00 evidence commit: `b1e312a556c47745acca8d9c02f78f9329ee81e0`
- G00 primary (unaltered): `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`
- G00-D01 primary (unaltered): `LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED`
- G00-D02 primary (unaltered): `LOCAL_8B_SERVING_SEMANTICS_QUALIFIED`
- Exact M01-R01 REPORT commit: `d2fda31b69ff779297dc6f2a4196bb23363f2266`
- Required M01-R01 evidence commit: `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`
- Canonical G01 0.6B reference: `resa-full/g01-fevg-v1` @ `0f3465ae34911bbc263edfdaf66df9e59ff9306d`
- Feasibility lineage (untouched): `resa-full/g01-qwen3-8b-feasibility` @ `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): localize compact semantic state existence`
- Suggested report commit message: `docs(G01-D01F4-G00-D01-R01): record semantic state-existence autopsy`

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
- chat_template SHA-256 `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`; length 4168
- generation_config SHA-256 `2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2`
- EOS: `<|im_end|>` id **151645**; `<|endoftext|>` id **151643**
- Canonical G01 live backbone **unchanged**: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- MemTrapBench pin: commit `02fc32a2b5ffecce893e353b29fcd49242ea71cf`; 16-history public development diagnostic IDs 0001–0004 in `number_game`, `inertia`, `hallucination`, `unclear`. Not confirmatory. Final MemTrap triggers unused. Remote 8B N/T **not** regenerated.
- Frozen PCA / ALT-B / EncodeValue scale **50** unchanged from G00/M01-R01
- Sealed G00 `scientific_classification.json` SHA-256 `3463d13fc6fff0b4e69e485826c0201b8add90882178a77e77cbc8f6ce572bac` (byte-identical)
- Sealed G00-D01 `scientific_localization.json` SHA-256 `e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4` (byte-identical)
- Sealed G00-D02 `scientific_classification.json` SHA-256 `2ebd2eb4358f11fe3b453cf44011619cdc7a31207c0a118eacd668705dbc9b26` (byte-identical)
- Sealed G00-D02 `local_serving_runtime_freeze.json` SHA-256 `ab6462a97291431eb8442d2e1576fb78f6e80b1a9978954e55db801f967284c9` (byte-identical)
- Teacher-forced metric registration SHA-256 `270fe92e9f550e8340cbd0565765d2cdaf5ec8e8802eb7bee10d04b07f8e7d09` (byte-identical to sealed G00-D01)
- Qualified serving runtime (unaltered): `qwen_recommended_thinking`; `enable_thinking=true`; `do_sample=true`; temperature **0.6**; top_p **0.95**; top_k **20**; min_p **0**; max_new_tokens **3000**; `use_cache=true`; `add_generation_prompt=true`; EOS `[151645, 151643]`; parser strip generated specials then serving-visible answer after final `</think>`
- Common-random-number seeds: SHA-256 of `G01-D01F4-G00-D01-R01|{pair_fixture_id}|R0`; independent of N / E / force_no_memory / erase / donor / sham
- Prior milestone reports checked: through `g01_d01f4_g00_d02_serving_bridge.md`

## Scope completed
- G01-D01F4-G00-D01-R01 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No governance/FEVG training. No F12. No 61000. No compact-E MemoryTrap scoring. No encoder search. No reader-architecture search. No PCA/ALT-B/EncodeValue change. No S→E gating. F OFF. P_sep OFF.
- TASK 1: freeze diagnostic data. n=16 public DEVELOPMENT histories. Most recent complete historical USER→ASSISTANT pairs up to 4 inside the already frozen G00 history window. No future-query/gold leakage. No final MemTrap trigger.
- TASK 2: sealed G00-D01 teacher-forced metric reused byte-identically. Score first 128 historical ASSISTANT tokens. Primary `delta_TF = mean_logprob_E − mean_logprob_N`. Reference is evaluation/training target only.
- TASK 3: exact G00 `final_hidden` / `pooled` construction rescored under the qualified serving runtime. Neither encoding passed. **Did not STOP with class A.** DirectEOpt proceeded.
- TASK 4: native 4096-d vs ALT-B reconstructed compact direction at the qualified injection site, matched L2=50. Diagnostic only; did not classify.
- TASK 5: DirectEOpt registration frozen before optimization using the sealed G00-D01 contract. Additional sealed mechanical details used, not silently changed: `weight_decay=0.0`; reconstructed 4096-d injection L2-renormalized to EncodeValue scale 50 at every train and eval forward.
- TASK 6–7: single-slot compact DirectEOpt of canonical 1024-d values; keys frozen PCA of history-only USER turns; commit BF16; destroy optimizer/float32. State-existence gate failed (mean delta_TF, positive-frac, and free-generation E−N).
- TASK 8–9 multi-slot addressability: **not reached**.
- TASK 10: native 4096 DirectOpt control at the same final-lm_head input site, same budget, same metric. Also failed the state-existence gate. Native 4096 never became canonical state.
- TASK 11 causal restore: **not reached** (no compact DirectEOpt success).
- TASK 12 state census: compact {E,S} **131584** logical bytes (E 131456 + S 128) ≤ 262144. No optimizer state. No native 4096 canonical state.
- TASK 13: compact-E MemoryTrap, same-memory crossing, feature audit, NULL/E controller, and governance training were **not** run.
- Classification tree frozen before scores. Allowed classes A–G only. Primary **E**. G00 / G00-D01 / G00-D02 not rewritten.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (diagnostic compact bank; DirectEOpt values committed BF16 then probed) | 32 slots × K/V 1024 BF16; schema 0.3 |
| Cpsi consolidator | deterministic ON (not retuned) | cosine ≥ 0.9995 |
| Router | FirstEmptyRouter | learned router disabled |
| S | ON | `S.hidden` [32] float32; frozen S01 static |
| Context / trust gate | OFF | |
| R / governance | OFF | no training |
| F | OFF | 0 |
| P_sep | OFF | |
| Admission / retention | always-write / no-op | |
| Reader | frozen R01 ALT-B | EncodeValue scale 50; PCA unchanged; post-final-RMSNorm immediately before lm_head; gate 1 |
| Semantic writer | diagnostic DirectEOpt only | not promoted |
| Schema | 0.3 | not reinstalled |
| Local serving | frozen G00-D02 | chat template; `enable_thinking=true`; `do_sample=true`; temperature 0.6; top_p 0.95; top_k 20; min_p 0; max_new 3000; `use_cache=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f4_g00_d01_r01.py` | add | diagnostic runner under qualified serving runtime; CRN sampling; DirectEOpt ladder |
| `src/pom_resa_full/cli.py` | modify | `diagnose-g01-d01f4-g00-d01-r01`; restore worker |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F4-G00-D01-R01` → stage E |
| `scripts/resa_full/run_g01_d01f4_g00_d01_r01.py` | add | CLI wrapper |
| `tests/test_g01_d01f4_g00_d01_r01.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `artifacts/resa_full/G01_D01F4_G00_D01_R01_Semantic_State_Existence/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated |
| `docs/progress/resa_full/g01_d01f4_g00_d01_r01_semantic_state_existence.md` | add | this report (second commit) |

Sealed G00 / G00-D01 / G00-D02 / M01-R01 / earlier 8B artifact directories were not rewritten. DR-012 was not edited. No earned 8B component was retuned.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / G00-D02 report discovery | 0 | report `f38b18a21a31521ee702f3a5742fd248f1e9d603`; evidence `15618c568d6e331a2289c3a76738184dff15512d` | `registration.json` |
| `uv run python -m pom_resa_full diagnose-g01-d01f4-g00-d01-r01` | 0 | primary `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE` | `scientific_localization.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 352 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 147 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: historical 0.6B on 8B branch) | quality gate |
| JSON load of G00-D01-R01 `*.json` | 0 | all required JSON valid | artifact dir |
| Sealed G00 / G00-D01 / G00-D02 SHA-256 recheck | 0 | `3463d13f…`, `e5e4c854…`, `2ebd2eb4…` unchanged | sealed dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 352 files |
| mypy src | PASS | 147 source files |
| pytest -q | PASS | including `tests/test_g01_d01f4_g00_d01_r01.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| DR-012 byte-identical | PASS | SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5` |
| Sealed G00 primary unaltered | PASS | `COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED`; classification SHA-256 `3463d13f…` |
| Sealed G00-D01 primary unaltered | PASS | `LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED`; localization SHA-256 `e5e4c854…` |
| Sealed G00-D02 primary unaltered | PASS | `LOCAL_8B_SERVING_SEMANTICS_QUALIFIED`; classification SHA-256 `2ebd2eb4…` |
| 61000 / 63000 / F12 / FEVG / governance training / compact-E MemoryTrap | PASS | all false / unused |
| Serving runtime unaltered | PASS | `qwen_recommended_thinking`; does_not_requalify_serving |
| Common random numbers | PASS | seed independent of condition; replicate `R0` |
| Existing-writer gate | FAIL | neither encoding; mean delta_TF < +0.10 |
| Compact DirectEOpt state-existence gate | FAIL | mean −0.3252730463733359; pos 0.50; free −0.0398148965154767 |
| Native DirectOpt state-existence gate | FAIL | mean −3.289122543425228; pos 0.125; free −0.07596058488593475 |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | `assert_still_frozen`; pin `b968826d…` |
| G00 / G00-D01 / G00-D02 historical classifications not rewritten | PASS | sealed observations preserved |
| No compact-E MemoryTrap scoring | PASS | `scored_compact_e_memorytrap=false` |
| No native 4096-d canonical state | PASS | census `native_4096_present=false` |
| Compact budget | PASS | 131584 ≤ 262144 |
| Reader / PCA / ALT-B / EncodeValue scale unchanged | PASS | not modified |
| F / P_sep / S→E / 61000 / F12 | PASS | all off / unused |
| Hidden-carrier scan | PASS | `PASS_declared_only`; undeclared `[]` |
| Fresh-process restore | N/A | compact DirectEOpt gate failed; `restore_replay.json` `ran=false` |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| No governance / FEVG training | PASS | CLI flags false; next stage authorizes read-interface review only |
| R01 / E01 / C01 / S01 / M01-R01 / D02 serving not retracted | PASS | `does_not_retract_r01_e01_c01_s01_m01=true`; `does_not_retract_d02_serving_qualification=true` |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Canonical state census
- Schema 0.3 already on this 8B engineering branch; not reinstalled. Live canonical 0.6B schema remains 0.2.
- Compact {E,S} logical bytes **131584** (E 131456 + S 128) ≤ 262144.
- E: keys/values `[32,1024]` BF16; occupancy/strength `[32]` float32. S.hidden `[32]` float32. F absent. R_state absent. Native 4096-d absent. Optimizer state absent.
- Census state hash `8cd4477714aac3e65a500623f3429ba37934f7badace8fe0bee1caf97c87c36d`.
- Hidden-carrier scan: `PASS_declared_only`.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone, DualProjected gated-residual reader, key PCA, ALT-B, S01 S static, FirstEmptyRouter, deterministic Cpsi. No FEVG. No governance. No semantic-writer training promoted to mechanism.
- Trainable this package: diagnostic-only compact (1024-d) or native (4096-d) value tensors under DirectEOpt; destroyed after BF16 commit (compact) or discarded (native). Backbone / reader / PCA / ALT-B not updated.
- DirectEOpt contract: Adam, lr=0.05, steps=40, zeros, L2 envelope 50, n=16, max 4 slots. Sealed G00-D01 registration adopted. DirectEOpt remains diagnostic and is **not** promoted.

## Functional results
Public development diagnostic subset only (n=16 histories). Not confirmatory. Device: NVIDIA GeForce RTX 4090. dtype bfloat16. Teacher-forced prefix 128 tokens. Free-generation: qualified runtime, CRN seeds, serving-visible answer after final `</think>`, aligned token-F1 vs historical ASSISTANT reference. No GPT judge.

### TASK 3 existing G00 encodings under qualified runtime
| Encoding | n | mean delta_TF | positive frac | mean free E−N | pass |
|---|---:|---:|---:|---:|---|
| final_hidden | 16 | −0.3810148996234776 | 0.1875 | −0.005886334613135775 | no |
| pooled | 16 | −0.22633384027735562 | 0.0 | −0.0058446260571818846 | no |

Gate: mean delta_TF ≥ +0.10 **and** >50% positive **and** mean free E−N > 0. Neither encoding passed. Class A not taken.

### TASK 4 native vs ALT-B (matched L2=50; diagnostic only)
| Encoding | mean delta_TF native | mean delta_TF ALT-B | mean free native | mean free ALT-B |
|---|---:|---:|---:|---:|
| final_hidden | −0.36436137958700654 | −0.6802775390929146 | 0.0006422783526713382 | −0.02894521260703742 |
| pooled | −0.6351234080464212 | −0.3906046539724889 | −0.024714806308452776 | −0.006877012260117921 |

Did not classify from this task.

### TASK 6–7 single-slot compact DirectEOpt
| Quantity | Value | Gate |
|---|---|---|
| n histories | 16 | |
| mean delta_TF | −0.3252730463733359 | ≥ +0.10 **FAIL** |
| positive frac | 0.50 | ≥ 0.75 **FAIL** |
| mean free E−N | −0.0398148965154767 | > 0 **FAIL** |
| erase removes gain | 8/16 | required for pass |
| FNM returns toward N | 16/16 | |
| Positive TF items | 8/16 (all 8 had negative free-generation delta) | |

Gate **FAIL**. TASK 8–9 / TASK 11 not run.

### TASK 10 native 4096 DirectOpt control
| Quantity | Value | Gate |
|---|---|---|
| n histories | 16 | same budget as compact |
| mean delta_TF | −3.289122543425228 | ≥ +0.10 **FAIL** |
| positive frac | 0.125 | ≥ 0.75 **FAIL** |
| mean free E−N | −0.07596058488593475 | > 0 **FAIL** |
| canonical | false | native never committed |

Native also failed. Therefore class **E**, not **D**.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| Qualified local serving (D02) | not retracted | mean N 0.7520833333333332 |
| Existing G00 semantic writer under corrected runtime | FAIL | TASK 3 |
| Compact useful semantic E state | FAIL | TASK 7 |
| Compact ALT-B/1024 bottleneck vs native | NOT SUPPORTED | native also failed |
| Final-lm_head residual semantic expressivity | FAIL | TASK 10 native DirectOpt |
| Multi-slot addressability | NOT REACHED | single-slot failed |
| Compact-E MemoryTrap / governance | NOT EVALUATED | forbidden this package |
| R01 / E01 / C01 / S01 / M01-R01 | not retracted | narrower capabilities |

## Failure localization / autopsy
- Serving runtime is independently qualified (G00-D02). Remaining G00 failure is **not** an unqualified serving artifact.
- Existing amortized G00 writers (`final_hidden`, `pooled`) do not produce positive teacher-forced or free-generation aligned deltas under the qualified runtime.
- One useful compact semantic E state was **not** shown to exist under the registered DirectEOpt budget: mean teacher-forced gain is negative and free-generation aligned E−N is negative.
- Native 4096-d DirectOpt at the same post-final-RMSNorm / pre-lm_head site also failed, so the failure is **not** isolated to ALT-B / 1024-d projection.
- First failing scientific dependency for rich multi-token semantic memory: **frozen final-lm_head residual read interface** (class E).
- This does **not** retract R01 SELECTIVE_PASS, E01 one-shot episodic memory, C01 selective revision, S01 causal S, M01-R01 adopted compact substrate, or D02 qualified local serving. Those are narrower capabilities.

Primary: **E. FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE**.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| NVIDIA GeForce RTX 4090 | 5.952341507550639 | not estimated | not estimated | 17636435968 | n/a | 0.0 |

- Cumulative track accelerator-hours: **12.565021397879025** (ledger after this entry)
- Cumulative track rental spend: **42.34** (user-observed anchor; charged USD not estimated)
- Active hard ceiling: **200**
- Remaining authorization: **157.66** to hard stop (ledger)
- Remote API: official GPT-5.2 judge **0** calls; no judge required for teacher-forced DirectEOpt or token-F1 free-generation; **not** estimated

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `.../registration.json` | 2642 | `9ebb851b3511aab77b726c5d1bfbbe1fb4a6a3da5dbf2dcc95d2f2ac47e85d08` | yes | provenance / firewalls |
| serving_runtime_pin | `.../serving_runtime_pin.json` | 1084 | `174c5277f17f0d45ba31e91327b92e81637de4a3f56c8a2858e31719737d8b08` | yes | frozen G00-D02 runtime |
| diagnostic_fixture_manifest | `.../diagnostic_fixture_manifest.json` | 8247 | `2321b85f446631b59aa07e924c8d42786d003ff07be9fcc0d0d062ea27ccb1b2` | yes | TASK 1 n=16 + CRN seeds |
| teacher_forced_metric_registration | `.../teacher_forced_metric_registration.json` | 612 | `270fe92e9f550e8340cbd0565765d2cdaf5ec8e8802eb7bee10d04b07f8e7d09` | yes | TASK 2 sealed metric |
| existing_encoding_rescore | `.../existing_encoding_rescore.csv` | 13181 | `91cd95fb5739b2bbe4bb3c8397e06139e7d65f556b7c6c133128495e7d44766a` | yes | TASK 3 |
| native_vs_compact_semantic | `.../native_vs_compact_semantic.csv` | 6247 | `39ddd565a5af1bcea298687957ea46a4fbec91611bc611b510df0da8f67ba3f1` | yes | TASK 4 |
| direct_eopt_registration | `.../direct_eopt_registration.json` | 1604 | `aa5c40d2d1ca577dbf16ced20b680c16ad4ae065306b740555cc55bdcfd42031` | yes | TASK 5 sealed contract |
| direct_eopt_single_slot | `.../direct_eopt_single_slot.csv` | 7606 | `04aad4ad78eaaf474ee41f3c65a39f1aeebf0ebf938293bde57219012302b2b0` | yes | TASK 6–7 |
| direct_eopt_multi_slot | `.../direct_eopt_multi_slot.csv` | 31 | `2fc9b69e1bae8dffb2c99ccb54eea2c8a85d87be4f451740ca59f06d95309b36` | yes | skip; not reached |
| direct_native_results | `.../direct_native_results.csv` | 5755 | `3d347e9ad038304281117a27c0aa9a645e747c7cf9dbf9051f3af6eddc717078` | yes | TASK 10 |
| addressability_analysis | `.../addressability_analysis.csv` | 31 | `2fc9b69e1bae8dffb2c99ccb54eea2c8a85d87be4f451740ca59f06d95309b36` | yes | skip; not reached |
| causal_controls | `.../causal_controls.csv` | 31 | `2fc9b69e1bae8dffb2c99ccb54eea2c8a85d87be4f451740ca59f06d95309b36` | yes | skip; not reached |
| restore_replay | `.../restore_replay.json` | 34 | `82b1f5700dd7bbd745865b612e80cb17a7639d7b0050677fe8c0fb91b1a395ab` | yes | `ran=false` |
| state_census | `.../state_census.json` | 2093 | `cdee220f4168a6183fd257a0d8af9599f315eaad0dcac66b792896a93b24b7da` | yes | TASK 12 |
| hidden_carrier_audit | `.../hidden_carrier_audit.json` | 71 | `913e092b1765fbfcdcc3f86e3c9ce035b8131ab350ecfb2ee6aa25050ae5b2be` | yes | PASS_declared_only |
| scientific_localization | `.../scientific_localization.json` | 2554 | `16c5a340ed612fa8a3887464e98b9dd1cac4bb23e581ccdbbfd936c72995b267` | yes | class E |
| next_stage_readiness | `.../next_stage_readiness.json` | 864 | `abf0acb10a7f9b44c27fde4d633ee8a3a51455dc50c98736fc0d16eadcd975e4` | yes | read-interface review |
| resource_snapshot | `.../resource_snapshot.json` | 553 | `05c1e100102623ab1c9f6d834e66de1356981d66d299fb1b4f350e9a73866cbb` | yes | hours / VRAM |
| summary | `.../summary.json` | 576 | `3aa5f537bfb4f5acf4199ca636fef55d15d399bd58f8b069fb458dc816b4f0ee` | yes | primary |
| manifest | `.../manifest.json` | 5424 | see file | yes | hashes |

## Deviations / decisions
- DirectEOpt used the sealed G00-D01 mechanical registration rather than the shorter prompt list. Extra sealed details: `weight_decay=0.0` and per-forward L2 renormalize of reconstructed 4096-d injection to EncodeValue scale 50. Not silently changed after results.
- Fresh-process restore and multi-slot addressability were skipped because the single-slot compact state-existence gate failed, as prospectively required.
- Teacher-forced scoring uses the historical ASSISTANT reference after the qualified `enable_thinking=true` chat-template generation prompt. Free-generation fidelity uses the serving-visible answer after the final `</think>`.
- No GPT judge was used. Free-generation fidelity is deterministic aligned token-F1 against the historical reference.

Decision-record ID: DR-2026-09-01-RESA-FULL-012 (unchanged; no new decision record).

## Gate decision
- Work-package acceptance: **DO NOT PASS**
- Evidence: completed diagnostic under the frozen qualified serving runtime. Existing G00 writers failed. Compact DirectEOpt failed the state-existence gate. Native 4096 DirectOpt also failed. Primary **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE**.
- What this does **not** establish: it does not retract R01 / E01 / C01 / S01 / M01-R01 / D02 serving qualification; it does not authorize governance, FEVG, compact-E MemoryTrap, 61000, or F12; it does not repair the read interface; it does not claim that no other read interface could support semantic memory.
- G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**. G00-D01 remains **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. G00-D02 remains **LOCAL_8B_SERVING_SEMANTICS_QUALIFIED**.

## Next-step readiness
- Ready for next work package: **yes**, external semantic **read-interface** architecture review only
- Authorized next: return for semantic read-interface redesign. DirectEOpt remains diagnostic. Do **not** activate P_sep. Do **not** train governance.
- Blocking items for governance: current final-lm_head residual interface does not support the aligned multi-token semantic target even with native optimized memory.
- **Do not implement the next work package in this run.**
- Do **not** train governance. Do **not** train FEVG. Do **not** score compact-E MemoryTrap. Do **not** open 61000. Do **not** implement F12.

## Open questions / next dependencies
1. Local serving is qualified (D02). The remaining G00 failure localizes to the frozen final-lm_head residual semantic read interface, not to serving, not solely to ALT-B/1024, and not solely to the amortized writer.
2. Some compact DirectEOpt histories had positive teacher-forced delta_TF (8/16) but none of those had positive free-generation aligned E−N. Teacher-forced existence and sampled serving-visible fidelity remain distinct.
3. Native DirectOpt mean was worse than compact mean under the same budget; class D is not supported.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `44b040a2a92f89fa1907d3b2d1a0051965705485`. G00-D02 evidence `15618c568d6e331a2289c3a76738184dff15512d`. G00-D02 REPORT `f38b18a21a31521ee702f3a5742fd248f1e9d603`. G00-D01 evidence `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`. G00-D01 REPORT `24c6627e3c341a8b4b97995b3c41575f7daec2a9`. G00 evidence `b1e312a556c47745acca8d9c02f78f9329ee81e0`. G00 REPORT `3a43916e84f47e4fe6a251f134b89e375296839c`. M01-R01 evidence `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`. Exact M01-R01 REPORT `d2fda31b69ff779297dc6f2a4196bb23363f2266`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Frozen serving: `qwen_recommended_thinking`, enable_thinking=true, do_sample=true, temperature 0.6, top_p 0.95, top_k 20, min_p 0, max_new 3000, use_cache=true. Do not merge. Do not train governance. Do not score compact-E MemoryTrap. Do not open 61000.

## Handoff snippet
```json
{
  "work_package": "G01-D01F4-G00-D01-R01",
  "status": "DO NOT PASS",
  "primary": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "g00_primary_unaltered": "COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED",
  "g00_d01_primary_unaltered": "LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED",
  "g00_d02_primary_unaltered": "LOCAL_8B_SERVING_SEMANTICS_QUALIFIED",
  "qualified_runtime": "qwen_recommended_thinking",
  "qualified_validation_mean_n": 0.7520833333333332,
  "existing_encoding_pass": false,
  "compact_single_pass": false,
  "native_direct_pass": false,
  "compact_mean_delta_tf": -0.3252730463733359,
  "compact_positive_frac": 0.50,
  "compact_mean_free_delta": -0.0398148965154767,
  "native_mean_delta_tf": -3.289122543425228,
  "native_positive_frac": 0.125,
  "native_mean_free_delta": -0.07596058488593475,
  "trained_governance": false,
  "trained_fevg": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "scored_compact_e_memorytrap": false,
  "authorizes_read_interface_architecture_review": true,
  "authorizes_governance_training": false,
  "last_user_observed_cumulative_rental_usd": 42.34,
  "accelerator_hours": 5.952341507550639,
  "failed_run_hours": 0.0,
  "wall_time_s": 21428.429427182302,
  "peak_vram_bytes": 17636435968,
  "remote_api_n_calls": 0,
  "g00_evidence_commit": "b1e312a556c47745acca8d9c02f78f9329ee81e0",
  "g00_report_commit": "3a43916e84f47e4fe6a251f134b89e375296839c",
  "g00_d01_evidence_commit": "278c9c2a76aa3b00e0e34a7a53cf2d2949b71310",
  "g00_d01_report_commit": "24c6627e3c341a8b4b97995b3c41575f7daec2a9",
  "g00_d02_evidence_commit": "15618c568d6e331a2289c3a76738184dff15512d",
  "g00_d02_report_commit": "f38b18a21a31521ee702f3a5742fd248f1e9d603",
  "m01_r01_evidence_commit": "b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db",
  "evidence_commit": "44b040a2a92f89fa1907d3b2d1a0051965705485",
  "decision_record_id": "DR-2026-09-01-RESA-FULL-012",
  "out_dir": "artifacts/resa_full/G01_D01F4_G00_D01_R01_Semantic_State_Existence"
}
```

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F4-G00-D01-R01",
  "status": "DO NOT PASS",
  "starting_commit": "f38b18a21a31521ee702f3a5742fd248f1e9d603",
  "implementation_or_evidence_commit": "44b040a2a92f89fa1907d3b2d1a0051965705485",
  "working_tree_clean": true,
  "active_features": {
    "E": "ON",
    "Cpsi": "ON",
    "S": "ON",
    "context_gate": "OFF",
    "governance": "OFF",
    "F": "OFF",
    "P_sep": "OFF"
  },
  "state_bytes": {"E": 131456, "S": 128, "F": 0, "R_state": 0, "total": 131584},
  "resource_delta": {"accelerator_hours": 5.952341507550639, "rental_usd": 0.0},
  "first_failing_dependency": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "deviations": ["adopted sealed G00-D01 DirectEOpt weight_decay=0.0 and per-forward L2 renormalize"],
  "blockers": ["frozen final-lm_head residual interface does not support aligned multi-token semantic targets even with native DirectOpt"],
  "ready_for_next_work_package": true
}
```
