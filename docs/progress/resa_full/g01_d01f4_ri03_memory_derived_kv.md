# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F4-RI03
- Status: **DO NOT PASS**. Primary classification **NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED**. This package designed, implemented, and oracle-qualified `EPHEMERAL_MEMORY_DERIVED_KV_V1` (native frozen-Qwen self-attention memory prefix: occupied E slots become ephemeral `K_mem`/`V_mem` concatenated after token RoPE at one layer) as the third prospectively permitted RESA read-interface family. `LEGACY_R01_READER` remains historical. `CROSS_ATTENTION_READER_V1` remains **NOT_ADOPTED**. `STRUCTURED_READBACK_V2` remains **NOT_ADOPTED**. Those classifications are not rewritten. TASK 1: no-memory logits were bitwise identical to the frozen baseline at layers 20 and 28 (max abs delta **0.0**); the live memory branch was nonzero (`0.5078125` / `0.359375`). Ordinary `use_cache` remained current-call only; no memory K/V was retained after the forward. TASK 2: experimenter-only native attention-head K/V (frozen layer-l `k_proj`/`k_norm` of cue hidden and `v_proj` of answer hidden) failed SELECTIVE_PASS at both permitted depths (O2 intact **0.000**; O1 lift **+0.0204620361328125** / **+0.00180816650390625** at layers 20/28; argmax required and not obtained). STOP class B. Compact E→K/V bridge, optional linear adapter, fresh compact nonce qualification, value-identity, semantic DirectEOpt, and POM restore were not reached. Census **131584** bytes. Hidden-carrier **PASS_declared_only**. `EPHEMERAL_MEMORY_DERIVED_KV_V1` is **not** adopted as `ACTIVE_CANDIDATE_READER`. Semantic writer **not** trained. Governance **not** trained. MemoryTrap **not** scored. 61000 **not** opened. F12 **not** implemented. No merge. last_user_observed_cumulative_rental_usd = **42.34**. This-run accelerator hours **0.02028290648608365**. Failed-run hours **0.0**. Wall **73.01846334990114** s. Peak VRAM **16500107776** bytes. Official GPT-5.2 judge **0** calls. Costs **not** estimated.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-09-03T08:57:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-qwen3-8b-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `3b56dd247e953f7adb1eec6a38b98d00b1dfe2f7` (`docs(G01-D01F4-RI02): record structured readback qualification`)
- Implementation/evidence commit: `39385346431741963361b508fec2b4fcbf35a1a3` (`experiment(resa-full): qualify memory-derived kv reader`)
- Required RI02 evidence commit: `f5190f1e5bf38b88ad4e304ab37f4b64a899a405`
- Exact RI02 REPORT commit: `3b56dd247e953f7adb1eec6a38b98d00b1dfe2f7`
- RI02 primary (unaltered): `STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE`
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
- Suggested evidence commit message: `experiment(resa-full): qualify memory-derived kv reader`
- Suggested report commit message: `docs(G01-D01F4-RI03): record memory-derived kv qualification`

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
- Decision record required unchanged: `docs/resa_full/DR-2026-09-02-RESA-FULL-013_Structured_Readback_V2.md` SHA-256 `fd950f360246d3c587f220ef66e4be0c4b4b6bff62e94c6d752501eb02b6e36c`
- New decision record (this package): `docs/resa_full/DR-2026-09-03-RESA-FULL-014_Ephemeral_Memory_Derived_KV_V1.md` SHA-256 `9d01557f52d394bd11e7e0fa9c0268573b4cf60b3bd725aed5c6de37c4d91944`
- Backbone pin (unchanged): `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; dtype `bfloat16`; attention `sdpa`; completely frozen; 36 layers; all `layer_types` = `full_attention` (layers 20 and 28 are not sliding-window)
- Transformers **5.16.1**; tokenizer class `Qwen2Tokenizer`; tokenizer revision `b968826d9c46dd6066d109eabc6255188de91218`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Frozen PCA / ALT-B / EncodeValue scale **50** unchanged
- Sealed G00 `scientific_classification.json` SHA-256 `3463d13fc6fff0b4e69e485826c0201b8add90882178a77e77cbc8f6ce572bac` (byte-identical)
- Sealed G00-D01 `scientific_localization.json` SHA-256 `e5e4c854ac95a6f4108df01c3e6cf861bf913b716c56ea062c228761b8d780b4` (byte-identical)
- Sealed G00-D02 `scientific_classification.json` SHA-256 `2ebd2eb4358f11fe3b453cf44011619cdc7a31207c0a118eacd668705dbc9b26` (byte-identical)
- Sealed G00-D01-R01 `scientific_localization.json` SHA-256 `16c5a340ed612fa8a3887464e98b9dd1cac4bb23e581ccdbbfd936c72995b267` (byte-identical)
- Sealed RI01 `scientific_classification.json` SHA-256 `02e68b6aab4bbe6de285af016cf7f4e4c7530c851de8f3b7f4ec8ab2ca43b3b4` (byte-identical)
- Sealed RI02 `scientific_classification.json` SHA-256 `59f3ede1700b6ee4f4f60a22912b7f025cb207536ee92df8fced3918e9a9bab4` (byte-identical)
- Entry finding required: G01-D01F4-G00-D01-R01. Primary **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE** preserved.
- Sealed RI01 finding required: G01-D01F4-RI01. Primary **CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE** preserved; RI01 evidence was not rewritten.
- Sealed RI02 finding required: G01-D01F4-RI02. Primary **STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE** preserved; RI02 evidence was not rewritten.
- Insertion depths frozen before scientific output: primary 20 MIDDLE, then 28 LATE-MIDDLE only if 20 fails. Layer 12 not tested. One memory-K/V insertion layer at a time.
- RoPE policy frozen before scientific output: position-neutral post-RoPE concatenation; memory keys receive identity/zero-phase (no fake historical token positions). If sliding_window had been set, the wrapper would have stopped for review rather than silently selecting another policy. Layers 20 and 28 are `full_attention`.
- Attention mask frozen before scientific output: occupied memory slots visible to every current response token; ordinary current-token causal masking unchanged; unoccupied slots omitted; memory slots do not attend or write.
- Zero-parameter compact path (not reached scientifically): `K = k_norm(k_proj(PCA_UP(E.key)))`, `V = v_proj(ALT_B_UP(E.value))`. Optional linear 1024→`d_kv_total` bridges registered but not trained because native K/V failed first.
- Fixtures: development canary namespace `resa-full-g01-d01f4-ri03-development-v0.1` offset 72050; qualification nonce `resa-full-g01-d01f4-ri03-qualification-v0.1` offset 72000; value-train seed 72100; train-pool 72200; CRN 72300; intervention 72400; adapter init 72700. Preferred range 72000–72999. Disjoint from 61000 / 62000–63999 / 63000–63999 / 64000–71999 / RI01 / RI02. No confirmatory seeds. No MemTrap final triggers.
- Prior milestone reports checked: through `g01_d01f4_ri02_structured_readback.md`

## Scope completed
- G01-D01F4-RI03 only, on `resa-full/g01-qwen3-8b-v1`. No merge. No semantic-writer training. No governance/FEVG training. No MemoryTrap scoring. No 61000. No F12. No S→E gating. F OFF. P_sep OFF. Admission/retention/Cpsi unchanged. PCA/ALT-B/EncodeValue unchanged. Historical R01/E01/C01/S01/M01 and RI01/RI02 evidence not rewritten. Dual/triple reader paths not run simultaneously.
- DR-014 allocated as collision-free `DR-2026-09-03-RESA-FULL-014`. It prospectively authorizes the already-predeclared ephemeral memory-derived K/V prefix. It supersedes the narrower self-imposed RI01/RI02 condition that K/V fallback required a residual semantic-state failure. It does not rewrite RI01 or RI02.
- TASK 1: attention implementation parity. Memory absent and `force_no_memory=true` vs original Qwen attention. Max abs logit difference **0**. Live dummy native K/V nonzero. `use_cache` current-call only. No ephemeral retention.
- TASK 2: native-KV mechanical canary at layer 20 then layer 28. Development-only nonce fixtures. Oracle K/V constructed in the exact layer attention-head space from known cue/answer hidden states. O1 injection sensitivity, O2 eight-binding selectivity, donor substitution, sham, erase, random, wrong-valid donor, slot permutation, unrelated-binding stability. Both depths failed SELECTIVE_PASS. STOP class B. This localizes failure to the native attention-memory interface and prevents blaming E compression.
- TASK 3 compact E→K/V zero-parameter canary: not reached.
- TASK 4 optional linear K/V bridge: not reached. Policy (Adam, lr=1e-3, 800 steps, counterfactual A/B value swaps, occupancy {1,2,4,8}, 4096+4096 disjoint pool) was frozen and recorded; `ran=false`.
- TASK 5 fresh compact nonce qualification (seed offset 72000): not reached.
- TASK 6 value-identity, TASK 7–8 semantic DirectEOpt, TASK 9 hard POM restore: not reached.
- TASK 10: live census of {E,S}; memory-derived K/V classified ephemeral current-forward; ordinary generation KV classified ephemeral current-call; neither is canonical memory.
- Classification tree frozen before scores. Allowed classes A–H only. Primary **B**.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (oracle native K/V for TASK 2; compact E not consumed scientifically) | 32 slots × K/V 1024 BF16; schema 0.3; no new persistent field |
| Cpsi consolidator | deterministic ON (not retuned) | cosine ≥ 0.9995 |
| Router | FirstEmptyRouter | learned router disabled |
| S | ON, unused by the reader | `S.hidden` [32] float32; frozen S01 static; S→E gating OFF |
| Context / trust gate | OFF | |
| R / governance | OFF | no training |
| F | OFF | 0 |
| P_sep | OFF | |
| Admission / retention | always-write / no-op | |
| Reader under test | `EPHEMERAL_MEMORY_DERIVED_KV_V1` | post-RoPE `K_total=[K_mem;K_current]`, `V_total=[V_mem;V_current]` at one insertion depth; frozen `q_proj`/`k_proj`/`v_proj`/`o_proj`/head structure; no `Wq_mem`; no external cross-attention |
| Legacy reader | retained, not run | `LEGACY_R01_READER` |
| Prior candidates | NOT_ADOPTED, not run | `CROSS_ATTENTION_READER_V1`, `STRUCTURED_READBACK_V2` |
| Semantic writer | OFF | no amortized writer; DirectEOpt registered but not reached |
| Optional K/V bridge | registered, not trained | Linear 1024→1024 key and value; 0 live parameters on the untrained path |
| Schema | 0.3 | not reinstalled |
| Local serving | frozen G00-D02 (not requalified) | nonce battery is last-token logprob |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/backbone/memory_derived_kv.py` | add | `EPHEMERAL_MEMORY_DERIVED_KV_V1` post-RoPE concat wrapper, native/compact derive, optional linear bridges, `force_no_memory` |
| `src/pom_resa_full/backbone/read_interfaces.py` | modify | preserve `LEGACY_R01_READER`; note RI03 candidate status |
| `src/pom_resa_full/backbone/projected_reader.py` | modify | legacy status comment; dual-projected oracle E constructors remain in use |
| `src/pom_resa_full/backbone/cross_attention_reader.py` | modify | record `CROSS_ATTENTION_READER_V1` remains NOT_ADOPTED |
| `src/pom_resa_full/backbone/structured_readback.py` | modify | record `STRUCTURED_READBACK_V2` remains NOT_ADOPTED |
| `src/pom_resa_full/g01_d01f4_ri03.py` | add | helpers, native/compact batteries, DirectEOpt, restore worker, classification |
| `src/pom_resa_full/g01_d01f4_ri03_run.py` | add | TASK 1–10 orchestration |
| `src/pom_resa_full/fixtures/g01_d01f4_ri03_holdout.py` | add | canary / qualification / value-train pools; RI01/RI02-token exclusion |
| `src/pom_resa_full/cli.py` | modify | `experiment-g01-d01f4-ri03`; restore worker |
| `src/pom_resa_full/telemetry/resource_ledger.py` | modify | map `G01-D01F4-RI03` → stage E |
| `scripts/resa_full/run_g01_d01f4_ri03.py` | add | CLI wrapper |
| `tests/test_g01_d01f4_ri03.py` | add | CPU unit tests; no 8B load |
| `tests/test_f11_correction.py` | modify | stage map |
| `data/resa_full/dev/g01_d01f4_ri03_dev_canary_oracle_bindings.json` | add | development native-KV canary |
| `data/resa_full/dev/g01_d01f4_ri03_qualification_oracle_bindings.json` | add | qualification nonce bank (unused scientifically after class B) |
| `data/resa_full/dev/g01_d01f4_ri03_value_train_pool.json` | add | 4096+4096 disjoint cue/answer ids (unused scientifically after class B) |
| `docs/resa_full/DR-2026-09-03-RESA-FULL-014_Ephemeral_Memory_Derived_KV_V1.md` | add | collision-free decision record 014 |
| `artifacts/resa_full/G01_D01F4_RI03_Memory_Derived_KV/` | add | required evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | this-run hours; USD not estimated |
| `docs/progress/resa_full/g01_d01f4_ri03_memory_derived_kv.md` | add | this report (second commit) |

Sealed G00 / G00-D01 / G00-D02 / G00-D01-R01 / RI01 / RI02 / M01-R01 / earlier 8B artifact directories were not rewritten. DR-012 and DR-013 were not edited. No earned 8B component was retuned.

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git rev-parse` / RI02 report discovery | 0 | report `3b56dd247e953f7adb1eec6a38b98d00b1dfe2f7`; evidence `f5190f1e5bf38b88ad4e304ab37f4b64a899a405` | `registration.json` |
| `uv run python -m pom_resa_full experiment-g01-d01f4-ri03` | 0 | primary `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED` | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | quality gate |
| `uv run ruff format --check .` | 0 | 374 files already formatted | quality gate |
| `uv run mypy src` | 0 | Success: 158 source files | quality gate |
| `uv run pytest -q` | 0 | pass (2 skipped: historical 0.6B on 8B branch) | quality gate |
| JSON load of RI03 `*.json` | 0 | all required JSON valid | artifact dir |
| Sealed G00 / G00-D01 / G00-D02 / G00-D01-R01 / RI01 / RI02 SHA-256 recheck | 0 | `3463d13f…`, `e5e4c854…`, `2ebd2eb4…`, `16c5a340…`, `02e68b6a…`, `59f3ede1…` unchanged | sealed dirs |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| ruff check | PASS | All checks passed |
| ruff format --check | PASS | 374 files |
| mypy src | PASS | 158 source files |
| pytest -q | PASS | including `tests/test_g01_d01f4_ri03.py`; 2 skipped |
| Branch isolation | PASS | `resa-full/g01-qwen3-8b-v1`; G01 still `0f3465a`; feasibility still `6a4dd9a` |
| DR-012 byte-identical | PASS | SHA-256 `fb81980cda249afb07daf6dc25d1b1e96b2d28ab324f182fbf4a843bdd8224f5` |
| DR-013 byte-identical | PASS | SHA-256 `fd950f360246d3c587f220ef66e4be0c4b4b6bff62e94c6d752501eb02b6e36c` |
| DR-014 pin | PASS | SHA-256 `9d01557f52d394bd11e7e0fa9c0268573b4cf60b3bd725aed5c6de37c4d91944` |
| Sealed RI02 primary unaltered | PASS | `STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE`; classification SHA-256 `59f3ede1…` |
| Sealed RI01 primary unaltered | PASS | `CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE`; classification SHA-256 `02e68b6a…` |
| Sealed G00-D01-R01 primary unaltered | PASS | `FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE`; localization SHA-256 `16c5a340…` |
| Sealed G00 / G00-D01 / G00-D02 primaries unaltered | PASS | not rewritten |
| Baseline no-memory logits equivalence | PASS | max abs **0.0** at layers 20 and 28; live branch nonzero |
| TASK 2 native-KV SELECTIVE_PASS | FAIL | intact 0.000 at layers 20 and 28 |
| Compact E→K/V / trained bridge / compact nonce | N/A | native gate |
| Semantic single-slot / multi-slot | N/A | not reached |
| Value-identity matrix / POM restore | N/A | not reached |
| 61000 / 63000 / F12 / FEVG / governance / MemoryTrap / semantic writer | PASS | all false / unused |
| Accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | `assert_still_frozen`; pin `b968826d…`; 0 trainable backbone parameters; no LoRA |
| RI02 historical classification not rewritten | PASS | `ri02_primary_unaltered=STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE` |
| RI01 historical classification not rewritten | PASS | `ri01_primary_unaltered=CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE` |
| G00-D01-R01 historical classification not rewritten | PASS | `entry_primary_unaltered=FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE` |
| Legacy reader not deleted | PASS | `LEGACY_R01_READER`; historical R01 evidence valid |
| Cross-attention reader not adopted | PASS | `CROSS_ATTENTION_READER_V1` = `NOT_ADOPTED` |
| Structured readback not adopted | PASS | `STRUCTURED_READBACK_V2` = `NOT_ADOPTED` |
| Dual/triple reader paths not simultaneous | PASS | both flags false |
| No learned Wq_mem / no new attention mechanism | PASS | architecture_manifest `learned_wq_mem=false`, `new_attention_mechanism=false`, `external_cross_attention_branch=false` |
| Post-RoPE position-neutral memory keys | PASS | `rope_policy` recorded; sliding_window not set at layers 20/28 |
| Memory K/V not written into `past_key_values` | PASS | prepend after cache update; `use_cache_current_call_only=true` |
| No semantic writer / governance / MemoryTrap / 61000 / F12 | PASS | all false |
| No native 4096-d canonical state | PASS | census `native_4096_present=false` |
| Compact budget | PASS | 131584 ≤ 262144; no additional persistent field |
| Static vs trajectory | PASS | unused adapter buffers not trajectory; only {E,S} would cross POM; K_mem/V_mem ephemeral |
| Ephemeral memory-derived K/V | PASS | declared current-forward; live retention `[]` |
| Ordinary generation KV | PASS | classified ephemeral current-call |
| S→E gating / F / P_sep | PASS | all OFF |
| Fresh-process restore | N/A | native gate failed; `restore_replay.json` `ran=false` |
| Historical 0.6B branch untouched | PASS | `0f3465ae34911bbc263edfdaf66df9e59ff9306d` |
| Historical 8B feasibility untouched | PASS | `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0` |
| Qualification tokens disjoint from RI01/RI02 and value training | PASS | fixture firewall + 72000–72999 offsets |
| Spend accounting | PASS | last_user_observed_cumulative_rental_usd=42.34; charged USD not estimated |
| Canonical RESA artifacts not overwritten | PASS | sealed dirs byte-identical |

## Canonical state census
- Schema 0.3 already on this 8B engineering branch; not reinstalled. Live canonical 0.6B schema remains 0.2.
- Compact {E,S} logical bytes **131584** (E 131456 + S 128) ≤ 262144.
- E: keys/values `[32,1024]` BF16; occupancy/strength `[32]` float32; slot_status `[32]` int32. S.hidden `[32]` float32. F absent. R_state absent. Native 4096-d absent. Optimizer state absent. Optional K/V-bridge weights not in canonical state and were not live. Memory-derived K/V and ordinary current-call attention KV not in canonical state.
- Census state hash `aaa0d78c81344df6116d464f7eb80b6b56c1aaedb4b0fc353d50c7d2cdf8bd59`.
- Hidden-carrier scan: `PASS_declared_only`; undeclared `[]`.

## Training graph and mechanism metadata
- Frozen: Qwen3-8B backbone (`q_proj`/`k_proj`/`v_proj`/`o_proj`/qk RMSNorm/head structure/attention computation), PCA, ALT-B, S01 S static, FirstEmptyRouter, deterministic Cpsi. No FEVG. No governance. No semantic writer. No learned query path.
- Trainable this package: none live. Native-KV TASK 2 used zero new parameters. Optional Linear 1024→1024 key and value bridges (2,097,152 weights) exist as unused adapter buffers (`use_adapter=false`; `static_parameter_count_current_path=0`) and were not trained because native K/V failed first.
- Native oracle construction (TASK 2, experimenter-only, development canary only): capture selected-layer pre-attention hidden of the known cue token → frozen `k_norm(k_proj(·))`; capture pre-attention hidden of the known answer token → frozen `v_proj(·)`. No compact E. Qualification holdout bindings were not inspected for this construction.
- Compact zero-parameter path and counterfactual bridge training were registered (Adam, lr=1e-3, 800 steps, seed 72100, occupancy {1,2,4,8}, 4096+4096 disjoint pool) and not executed.
- DirectEOpt was registered (Adam, lr=0.05, 40 steps, zeros, L2 envelope 50, max 4 slots) and not executed.

## Functional results
Development canary (TASK 1–2), n=8 bindings. Not confirmatory. Device: NVIDIA GeForce RTX 4090. dtype bfloat16. Native oracle K/V in layer attention-head space. No GPT judge.

### TASK 1 attention implementation parity
| Check | Layer 20 | Layer 28 |
|---|---:|---:|
| force_no_memory max abs logit delta | 0.0 | 0.0 |
| memory-absent max abs logit delta | 0.0 | 0.0 |
| live memory max abs logit delta | 0.5078125 | 0.359375 |
| use_cache current-call only | true | true |
| no memory K/V retained | true | true |
| passed | true | true |

The wrapper is transparent when memory is absent or `force_no_memory=true`. The live native-KV branch is nonzero. Tolerance was declared **0.0** before outputs and was not loosened.

### TASK 2 native-KV mechanical canary
| Layer | path | O1 lift | O1 pass | O2 intact | control max | min margin | swap_ok | physical invariant | selective |
|---|---|---:|---|---:|---:|---:|---|---|---|
| 20 | native layer attention-head space | 0.0204620361328125 | no | 0.000 | 0.000 | −14.390625238418579 | no | yes | no |
| 28 | native layer attention-head space | 0.00180816650390625 | no | 0.000 | 0.000 | −14.375000476837158 | no | yes | no |

Correctly structured ephemeral K/V in the frozen Qwen attention-head space moved logits slightly (O1 lift positive but far below the O1 gate; live logit delta 0.51/0.36) and did not produce argmax of the oracle answer for O1 or for any of eight simultaneous bindings. Controls remained at 0.000. Physical-permutation “invariant” is true because predicted ids were already uniformly wrong, not because retrieval transferred. STOP: do not blame compact E reconstruction.

### TASK 3–9
Not reached. `selected_layer=null`. Compact canary, bridge training, compact nonce qualification, value-identity, semantic, and restore artifacts are skip rows (`ran=false`, reason `NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED`).

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| Transparent no-memory path | PASS | TASK 1 bitwise logits (max abs 0.0) |
| Live native K/V injection site | PASS (mechanical) | live logit delta nonzero; no cache leak |
| Native ephemeral K/V oracle selectivity | FAIL | TASK 2 intact 0.000 at layers 20 and 28 |
| Compact E→native K/V zero-param bridge | NOT REACHED | native gate |
| Trained compact→K/V bridge | NOT REACHED | native gate |
| Fresh compact nonce SELECTIVE_PASS | NOT REACHED | native gate |
| Value-identity interventions | NOT REACHED | native gate |
| Multi-token semantic memory | NOT REACHED | native gate |
| POM restore of {E,S} + static reader | NOT REACHED | |
| Legacy R01 single-token reader | not retracted | `LEGACY_R01_READER` |
| Adopt `CROSS_ATTENTION_READER_V1` | no | remains NOT_ADOPTED |
| Adopt `STRUCTURED_READBACK_V2` | no | remains NOT_ADOPTED |
| Adopt `EPHEMERAL_MEMORY_DERIVED_KV_V1` | no | class B |
| History→E semantic writer | not authorized | |
| Governance / MemoryTrap / FEVG / 61000 / F12 | not authorized | |

## Failure localization / autopsy
- The wrapper is mechanically valid: `force_no_memory` and memory-absent reproduce baseline logits exactly (max abs **0.0**); the live post-RoPE concat is nonzero at both permitted depths; memory K/V is not stored in `past_key_values`; no ephemeral tensors are retained on the reader after the forward.
- Qwen3-8B layers 20 and 28 are `full_attention`. Post-RoPE concatenation did not require changing the attention equation for sliding window. Occupied memory keys were visible to every current query; causal masking on current tokens was preserved.
- TASK 2 used correctly structured native K/V in the exact layer attention-head space, built from frozen `k_proj`/`k_norm` of the cue’s selected-layer pre-attention hidden and frozen `v_proj` of the answer’s selected-layer pre-attention hidden. No compact PCA/ALT-B, no learned writer, no learned `Wq_mem`, no external cross-attention branch.
- That native construction did not earn SELECTIVE_PASS at layer 20 or layer 28. O1 logprob lift was tiny (`+0.0205` / `+0.0018`) and argmax of the oracle answer was not obtained. O2 intact accuracy was **0.000**. The failure is therefore **the native attention-memory interface itself**, not E compression.
- Compact E→K/V, the optional linear bridge, and semantic DirectEOpt were not executed. Class C/D/E/F/G are not returned.
- First failing scientific dependency for adopting this family: **NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED** (class B). Stop and reassess the frozen-backbone memory architecture.
- This does **not** retract R01 SELECTIVE_PASS of the legacy final-`lm_head` reader, E01/C01/S01/M01-R01, D02 serving, G00-D01-R01 class E, RI01 class B, or RI02 class C. Those remain narrower or prior findings.
- This does **not** return to final-`lm_head` injection as the active semantic candidate. G00-D01-R01 class E stands.
- This does **not** adopt `CROSS_ATTENTION_READER_V1` or `STRUCTURED_READBACK_V2`.
- This does **not** authorize a history→E semantic writer.

Primary: **B. NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED**.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| NVIDIA GeForce RTX 4090 (this qualification run) | 0.02028290648608365 | not estimated | not estimated | 16500107776 | n/a | 0.0 |

- This-run wall **73.01846334990114** s.
- Cumulative track accelerator-hours: **13.364290063387031** (ledger after this entry)
- Cumulative track rental spend: last_user_observed_cumulative_rental_usd = **42.34** used only as the stale user-observed billing anchor; charged USD not estimated; rental is not claimed to remain $42.34
- Active hard ceiling: **200**
- Remaining authorization: **157.66** to hard stop (ledger; not an estimate of missing charged USD)
- Remote API: official GPT-5.2 judge **0** calls; **not** estimated

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `.../registration.json` | 9348 | `1b9a008dd0b754c019b7a8c98c1f36f4fb65dc8cdfbe2d00e993580da4f59789` | yes | provenance / frozen policies |
| decision_record_pin | `.../decision_record_pin.json` | 1113 | `9bb972fdcd657eb1a0208b367791dab053f001f42faab7a4cfc6b64551199b83` | yes | DR-014 |
| architecture_manifest | `.../architecture_manifest.json` | 2736 | `13864c5bff402f0a3b01f33e55258bfb7b0268879665a11af5450d1fba5cb8b1` | yes | reader family / RoPE / mask |
| native_attention_parity | `.../native_attention_parity.json` | 1012 | `4d8f7d0a836c6b88d0e4eb93929070e7c9ea4e7d8360ebff94d0f333ceb70221` | yes | TASK 1 |
| native_kv_oracle_results | `.../native_kv_oracle_results.csv` | 53502 | `b7528afd317005560bd596aac8ee96c52c59d7c64bc0a90b21f87884455256b9` | yes | TASK 2 |
| compact_kv_bridge_canary | `.../compact_kv_bridge_canary.csv` | 60 | `aeb0343fafd02f13eaa6d26e0d882f419765cf04b8c700617f29c19a3737f9d5` | yes | skip |
| kv_bridge_training_manifest | `.../kv_bridge_training_manifest.json` | 1307 | `0c89e14759c15b24684915f152810993630c7599eda55aee89103d0bdb6ad1c4` | yes | `ran=false` |
| compact_nonce_qualification | `.../compact_nonce_qualification.csv` | 60 | `aeb0343fafd02f13eaa6d26e0d882f419765cf04b8c700617f29c19a3737f9d5` | yes | skip |
| value_identity_interventions | `.../value_identity_interventions.csv` | 60 | `aeb0343fafd02f13eaa6d26e0d882f419765cf04b8c700617f29c19a3737f9d5` | yes | skip |
| semantic_single_slot | `.../semantic_single_slot.csv` | 60 | `aeb0343fafd02f13eaa6d26e0d882f419765cf04b8c700617f29c19a3737f9d5` | yes | skip |
| semantic_multi_slot | `.../semantic_multi_slot.csv` | 60 | `aeb0343fafd02f13eaa6d26e0d882f419765cf04b8c700617f29c19a3737f9d5` | yes | skip |
| restore_replay | `.../restore_replay.json` | 75 | `a913ca9627e0ddf4cbdf305c578e92a07f01273c6d15a7cf6ff875445bda224b` | yes | `ran=false` |
| ephemeral_kv_audit | `.../ephemeral_kv_audit.json` | 1600 | `87cc1b7fc71b63669c4ee6c3203b694deea016d5da218aedefb52f6a3a46808b` | yes | declared ephemeral tensors |
| state_census | `.../state_census.json` | 2342 | `83b2b0baa6b17e0eaaa92939f9d87480ad38ac8fade8b757fd16d84b56f50fa8` | yes | 131584 bytes |
| hidden_carrier_audit | `.../hidden_carrier_audit.json` | 301 | `90b78b8c5f396ec44349d56700bc48bbc3e86abf872e4ee18949247cf1c9352f` | yes | PASS_declared_only |
| scientific_classification | `.../scientific_classification.json` | 3948 | `31183c019b71fd9a67089cf9c2de24c4d219684b3068196c3c6ec8862ab968fc` | yes | class B |
| next_stage_readiness | `.../next_stage_readiness.json` | 1172 | `78995d8b273e9c51d11f757b46ac9a63eacceb7e1eca3421e30167329f5a6308` | yes | do not adopt; do not train writer |
| resource_snapshot | `.../resource_snapshot.json` | 554 | `5d45d8de2de7428432a5732146e899743c4110c1f0dacdcc34980c692e7fc4a4` | yes | this-run hours / VRAM |
| summary | `.../summary.json` | 987 | `c8c7a9fcd8dd89dec56c1e3f4a6bfcf5d8fc7c3731ca85010abec70edc525cc7` | yes | primary |
| manifest | `.../manifest.json` | 5144 | `edb41cf02e99f532414a9316c129d0dd4b999b45a97ea40a95142ed26b582a68` | yes | hashes |

## Deviations / decisions
- Native K/V failed SELECTIVE_PASS at the first tested depth (layer 20). Layer 28 was then tested as required and also failed. Compact reconstruction and the optional linear bridge were therefore not run, as prospectively required.
- Layer 12 was not tested, as required. Layers 20 then 28 were sequential, never simultaneous.
- The RI01/RI02 self-imposed condition that K/V fallback required a residual semantic-state failure is superseded by DR-014. RI01 and RI02 results are not rewritten.
- Sliding-window was not present at the selected layers; post-RoPE concat was used as registered. No silent positional-policy search.
- Semantic teacher-forced / free-generation gates, multi-slot qualification, value-identity matrix, compact nonce, and POM restore were skipped because native K/V did not reach SELECTIVE_PASS.
- DirectEOpt was registered and not executed.
- No GPT judge was used.

Decision-record ID: **DR-2026-09-03-RESA-FULL-014**. DR-012 and DR-013 were not edited.

## Gate decision
- Work-package acceptance: **DO NOT PASS**
- Evidence: completed architectural redesign and oracle qualification under the frozen classification tree. The native self-attention memory prefix wrapper is transparent without memory and mechanically live with memory. Correctly structured native ephemeral K/V failed nonce/selectivity at layers 20 and 28. Primary **NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED**.
- What this does **not** establish: it does not retract R01 / E01 / C01 / S01 / M01-R01 / D02 / G00-D01-R01 / RI01 / RI02; it does not adopt `EPHEMERAL_MEMORY_DERIVED_KV_V1`; it does not adopt `CROSS_ATTENTION_READER_V1` or `STRUCTURED_READBACK_V2`; it does not authorize the semantic writer, governance, FEVG, MemoryTrap, 61000, or F12; it does not return to final-`lm_head` injection as the active semantic candidate; it does not blame compact E compression for this failure.
- G00 remains **COMPACT_E_SEMANTIC_INTERFACE_NOT_QUALIFIED**. G00-D01 remains **LOCAL_8B_SERVING_SEMANTICS_NOT_QUALIFIED**. G00-D02 remains **LOCAL_8B_SERVING_SEMANTICS_QUALIFIED**. G00-D01-R01 remains **FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE**. RI01 remains **CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE**. RI02 remains **STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE**.

## Next-step readiness
- Ready for next work package: **yes**, frozen-backbone memory-architecture review only
- Authorized next: stop and reassess the frozen-backbone memory architecture. Do **not** adopt `EPHEMERAL_MEMORY_DERIVED_KV_V1`. Do **not** train the history→E semantic writer. Do **not** train governance. Do **not** treat compact-E reconstruction as the failed object.
- Blocking items for the semantic writer: no passing native attention-memory interface with SELECTIVE_PASS.
- **Do not implement the next work package in this run.**
- Do **not** train the semantic writer. Do **not** train governance. Do **not** score MemoryTrap. Do **not** open 61000. Do **not** implement F12.

## Open questions / next dependencies
1. External residual readers (RI01/RI02) failed arbitrary-value integration. Native ephemeral K/V in frozen Qwen self-attention now also fails oracle selectivity, even when K/V are constructed in the exact layer attention-head space from known cue/answer hidden states.
2. Tiny positive O1 lift with live nonzero logit deltas shows the concat site is not a no-op and is also not a usable cue→answer map under frozen Qwen attention at layers 20 and 28.
3. Compact E representation, linear K/V bridges, and semantic state existence remain unmeasured for this family because the native interface gate stopped the package.

## Operator notes for resume
Remain on `resa-full/g01-qwen3-8b-v1`. Evidence `39385346431741963361b508fec2b4fcbf35a1a3`. RI02 evidence `f5190f1e5bf38b88ad4e304ab37f4b64a899a405`. RI02 REPORT `3b56dd247e953f7adb1eec6a38b98d00b1dfe2f7`. RI01 evidence `a37ca80f23107997dd83b8fba8f0db0cb6823b1f`. RI01 REPORT `68c173c73f3ac38717056002133ccdc39d5ad03f`. G00-D01-R01 evidence `44b040a2a92f89fa1907d3b2d1a0051965705485`. G00-D01-R01 REPORT `ec229d898714e1bdeb6df8509d30afb86beae2dc`. G00-D02 evidence `15618c568d6e331a2289c3a76738184dff15512d`. G00-D02 REPORT `f38b18a21a31521ee702f3a5742fd248f1e9d603`. G00-D01 evidence `278c9c2a76aa3b00e0e34a7a53cf2d2949b71310`. G00-D01 REPORT `24c6627e3c341a8b4b97995b3c41575f7daec2a9`. G00 evidence `b1e312a556c47745acca8d9c02f78f9329ee81e0`. G00 REPORT `3a43916e84f47e4fe6a251f134b89e375296839c`. M01-R01 evidence `b62f5144bd837ec5926d8f7dc5aa61f3cf4bc1db`. Exact M01-R01 REPORT `d2fda31b69ff779297dc6f2a4196bb23363f2266`. Feasibility `6a4dd9ab7baab1e2e7ec2190469de6fdf77f2fc0`. Canonical 0.6B `0f3465ae34911bbc263edfdaf66df9e59ff9306d`. Frozen insertion depths 20 then 28; layer 12 forbidden. Decision record DR-014. Do not merge. Do not train the semantic writer. Do not train governance. Do not score MemoryTrap. Do not open 61000.

## Handoff snippet
```json
{
  "work_package": "G01-D01F4-RI03",
  "status": "DO NOT PASS",
  "primary": "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED",
  "entry_primary_unaltered": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "ri01_primary_unaltered": "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE",
  "ri02_primary_unaltered": "STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE",
  "legacy_reader_status": "LEGACY_R01_READER",
  "cross_attention_reader_v1_status": "NOT_ADOPTED",
  "structured_readback_v2_status": "NOT_ADOPTED",
  "reader_name": "EPHEMERAL_MEMORY_DERIVED_KV_V1",
  "adopts_ephemeral_memory_derived_kv_v1": false,
  "selected_layer": null,
  "native_selective_pass": false,
  "compact_zero_param_pass": false,
  "compact_qual_pass": false,
  "reader_trained": false,
  "value_path": "frozen_pca_altb_qwen_kv_proj",
  "baseline_equivalence_ok": true,
  "semantic_single_pass": false,
  "semantic_multi_pass": false,
  "authorizes_history_to_e_semantic_writer": false,
  "authorizes_return_to_final_lmhead_injection": false,
  "trained_semantic_writer": false,
  "trained_governance": false,
  "trained_fevg": false,
  "scored_memorytrap": false,
  "opened_61000": false,
  "evaluated_63000": false,
  "f12_implemented": false,
  "last_user_observed_cumulative_rental_usd": 42.34,
  "accelerator_hours": 0.02028290648608365,
  "failed_run_hours": 0.0,
  "wall_time_s": 73.01846334990114,
  "peak_vram_bytes": 16500107776,
  "remote_api_n_calls": 0,
  "ri02_evidence_commit": "f5190f1e5bf38b88ad4e304ab37f4b64a899a405",
  "ri02_report_commit": "3b56dd247e953f7adb1eec6a38b98d00b1dfe2f7",
  "ri01_evidence_commit": "a37ca80f23107997dd83b8fba8f0db0cb6823b1f",
  "ri01_report_commit": "68c173c73f3ac38717056002133ccdc39d5ad03f",
  "g00_d01_r01_evidence_commit": "44b040a2a92f89fa1907d3b2d1a0051965705485",
  "g00_d01_r01_report_commit": "ec229d898714e1bdeb6df8509d30afb86beae2dc",
  "g00_d02_evidence_commit": "15618c568d6e331a2289c3a76738184dff15512d",
  "evidence_commit": "39385346431741963361b508fec2b4fcbf35a1a3",
  "decision_record_id": "DR-2026-09-03-RESA-FULL-014",
  "out_dir": "artifacts/resa_full/G01_D01F4_RI03_Memory_Derived_KV"
}
```

## Paste-ready verification JSON
```json
{
  "work_package": "G01-D01F4-RI03",
  "primary": "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED",
  "allowed_classes": [
    "MEMORY_DERIVED_KV_SELECTIVE_SEMANTIC_PASS",
    "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED",
    "COMPACT_TO_NATIVE_KV_BRIDGE_NOT_QUALIFIED",
    "MEMORY_DERIVED_KV_NONCE_GENERALIZATION_FAILURE",
    "MEMORY_DERIVED_KV_SEMANTIC_STATE_FAILURE",
    "MEMORY_DERIVED_KV_MULTI_SLOT_SEMANTIC_FAILURE",
    "MEMORY_DERIVED_KV_POM_BOUNDARY_FAILURE",
    "INVALID_HIDDEN_CARRIER_OR_LEAKAGE"
  ],
  "entry_finding": "G01-D01F4-G00-D01-R01",
  "entry_primary_unaltered": "FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE",
  "ri01_primary_unaltered": "CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE",
  "ri02_primary_unaltered": "STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE",
  "legacy_reader_status": "LEGACY_R01_READER",
  "cross_attention_reader_v1_status": "NOT_ADOPTED",
  "structured_readback_v2_status": "NOT_ADOPTED",
  "adopts_ephemeral_memory_derived_kv_v1": false,
  "selected_layer": null,
  "native_selective_pass_by_layer": {"20": false, "28": false},
  "trained_semantic_writer": false,
  "trained_governance": false,
  "scored_memorytrap": false,
  "opened_61000": false,
  "authorizes_history_to_e_semantic_writer": false,
  "evidence_commit": "39385346431741963361b508fec2b4fcbf35a1a3"
}
```
