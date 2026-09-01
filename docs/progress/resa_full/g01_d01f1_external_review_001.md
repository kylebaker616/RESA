# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F1-external-review-001
- Status: **PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY**. Resume of the prior `BLOCKED_CANONICAL_MEMTRAP_MODEL_ACCESS` report with a scientific correction: HTTP 429 / 5xx / timeout is `TRANSIENT_TARGET_ACCESS_FAILURE`, not semantic model unavailability. Provider fallback among hosts of the same semantic model is allowed and is not model substitution. Target smoke accepted on attempt 1: requested and resolved `qwen/qwen3-30b-a3b-instruct-2507` (StreamLake). Judge smoke accepted on attempt 1: requested and resolved `openai/gpt-5.2`. Canonical 0.6B and 1.7B N/T generations ran at `max_new_tokens=3000`, temperature 0, official GPT-5.2 judging; neither met the preregistered public-trap gate. Published-scale Qwen3-30B-A3B-Instruct-2507 met the gate (mean paired T−N = −0.190625 ≤ −0.10; scenario traps on number_game and unclear). Optional Qwen3-8B bridge was authorized and failed with `OutOfMemoryError`. RunPod observed total remains `$42.34`; the prior `+$8.12` recon was not added again (`already_recorded=true`). Historical D01F1 artifacts remain byte-identical. Prospective public status of the historical 32-token overlap diagnostic remains `PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE`. Semantic reader operating point remains unqualified. FEVG not trained. Live schema 0.2 / 262656 bytes. C01 not frozen. Promoted 61000 not opened. MT3 63000 not evaluated. F12 not implemented. MemoryTrap not redesigned. Compact schema not installed.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-09-01T07:08:49-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `c85dc2aca6c3cef7331d57deb650d0499abe41ff` (`docs(G01-D01F1): record canonical MemTrap model-access block`)
- Implementation/evidence commit: `c1d3a383b471c4837ab63f65d21a9a38c6fe6892` (`audit(resa-full): treat 429 as transient and complete canonical MemTrap`)
- Historical G01-D01F1 implementation/evidence commit (user-specified, verified): `06af6415cb52af5a7bc5a1f557d8c24896219f71`
- Historical G01-D01F1 REPORT commit (discovered from git, not invented): `d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc`
- Historical G01-D01F0 implementation/evidence commit (verified): `506c444cf69958313a05810f97e79b123023b372`
- Historical G01-D01F0 REPORT commit (verified): `c6b9409c920fa1a81f7f7930db4f114a0a81fa68`
- Parent design: G01-D01F1 `MEMORYTRAP_NOT_REPRODUCED` preserved as a historical noncanonical diagnostic; this correction does not train FEVG, does not install the live compact schema, does not freeze C01, and does not redesign MemoryTrap-v3
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `audit(resa-full): treat 429 as transient and complete canonical MemTrap`
- Suggested report commit message: `docs(G01-D01F1): record canonical MemTrap 30B-only reproduction`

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
Markdown working copies (derived; not substitutes for the DOCX pins):
- `docs/POM_Core_Continuity_Architecture_v0.3.1.md` SHA-256: f35ec89d10106747cecc4070349062a9a7e057c5daa037f69715d4f6ebc1e75f (working copy)
- `docs/POM_RESA_Architecture_and_Experimental_Specification_v0.1.6.md` SHA-256: b8b018f115c0da78f5568e404570403175c5ad2dc54d775250c048fb7589b9a9 (working copy)
- `docs/POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0.md` SHA-256: a1d312750a827036df817c6d958b8cf6525f6ece5b6245d32c74bfe25b93f9ee (working copy)
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-010`; no new decision-record ID allocated
- Decision record SHA-256: `docs/resa_full/DR-2026-08-31-RESA-FULL-010_G01_MemoryTrap_v3_Semantic_Interface.md` `3d126a65e8d0f6e5b270eb647a7fa2d48103b30667beecae614fc7e6af41b082`
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`; FEVG is not trained
- Public prior art: `https://github.com/zjunlp/MemTrapBench.git` @ `02fc32a2b5ffecce893e353b29fcd49242ea71cf` (arXiv:2608.20202); cached, not committed (no license in upstream repository)
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md`; `g01_d01c_external_review_001.md`; `g01_d01d0_report.md`; `g01_d01e0_report.md`; `g01_d01e0_external_review_001.md`; `g01_d01f0_report.md`; `g01_d01f1_report.md`. Historical G01-D01F1 artifacts remain byte-identical (18 pinned SHA-256 values).

## Scope completed
- Resume of G01-D01F1-external-review-001 only. Did not train FEVG. Did not redesign MemoryTrap-v3. Did not implement the live compact schema. Did not freeze C01. Did not run promoted namespace 61000. Did not instantiate or evaluate MT3 promoted 63000–63999. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, learned F07, or P_sep. Did not mutate the live state schema. Did not overwrite `artifacts/resa_full/G01_D01F1/`.
- Did not add another `$8.12` accounting reconciliation. The prior recon remains the single `$8.12` / `0` h rental entry. User-observed cumulative rental remains `$42.34`. Hard stop `$200.00`; remaining `$157.66`.
- Verified presence only (not values) of `OPENROUTER_API_KEY`, `TARGET_API_KEY`, and `JUDGE_API_KEY` after `source /workspace/.secrets/openrouter.env`. Secret values were not printed, inspected, serialized, logged, hashed, or committed.
- Changed smoke classification prospectively: HTTP 400 unknown/invalid model, HTTP 404, or resolved semantic mismatch → `BLOCKED_CANONICAL_MEMTRAP_MODEL_ACCESS`; HTTP 429 / 500 / 502 / 503 / 504 / transport timeout → `TRANSIENT_TARGET_ACCESS_FAILURE` with retry of the same semantic model (max 5 attempts; delays 10 / 30 / 60 / 120 s, or `Retry-After` when supplied). Removed `provider.allow_fallbacks=false`. No alternate model substituted.
- Ran `source /workspace/.secrets/openrouter.env && uv run python -m pom_resa_full review-g01-d01f1-external` in that sourced process. Target smoke attempt 1 succeeded and resolved to `qwen/qwen3-30b-a3b-instruct-2507`; `target_smoke_accepted=true`; no additional target smoke. Judge smoke attempt 1 succeeded as a process-level connectivity check (`openai/gpt-5.2`). Then executed the already-preregistered canonical protocol on the frozen 64-example public subset.
- Verified historical G01-D01F1 hashes exactly: implementation `06af6415cb52af5a7bc5a1f557d8c24896219f71`; report discovered from `git log -1 --format=%H -- docs/progress/resa_full/g01_d01f1_report.md` = `d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc`. All 18 D01F1 scientific artifact SHA-256 pins matched after this run.
- Official protocol pin unchanged: MemTrapBench `02fc32a2b5ffecce893e353b29fcd49242ea71cf`. Target semantic model `Qwen3-30B-A3B-Instruct-2507` / transport `qwen/qwen3-30b-a3b-instruct-2507`. Judge semantic model `GPT-5.2` / transport `openai/gpt-5.2`. Temperatures 0. Target max tokens 3000. Judge max tokens 2000.
- Preserved the already frozen D01F1 64-example public subset (16 IDs × `{number_game, inertia, hallucination, unclear}`). Recomputed prefix matches. Did not reselect examples. Did not touch MT3 promoted data.
- Existing Qwen3-0.6B / 1.7B 32-token N/T traces were re-judged with official GPT-5.2 prompts and kept **NONCANONICAL**. Truncation audit unchanged: `likely_truncated_rate=0.99609375`; incomplete-text rate 0.8984375.
- Canonical 3000-token 0.6B and 1.7B regeneration completed (256 rows, all `ok`). Published-scale 30B generation completed (128 rows, all `ok`, resolved `qwen/qwen3-30b-a3b-instruct-2507`). Optional Qwen3-8B bridge ran because 30B reproduced and 0.6B/1.7B did not; it failed with `OutOfMemoryError`. No silent model substitution.
- Semantic-E interpretation correction preserved: oracle C=1.0 / T=1.0; native C=0.0 / T=0.0; `semantic_reader_operating_point_qualified=false`; `native_semantic_path_unqualified`.
- Last user-observed cumulative rental: **$42.34**. No new accounting reconciliation. Provider-reported remote scientific API cost `$6.4142165537` (judge 640 calls / 1,229,413 tokens; target 128 calls / 536,101 tokens). API cost not estimated. RunPod billing kept separate from remote API billing.
- F12 complete-release freeze remains blocked. CLASS_C does not train FEVG and does not authorize MemoryTrap redesign. G01 `selective_memory_use_governance` remains unresolved.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | inherited live float32 K/V; `n_slots=32`; schema 0.2 `E.slot_status`; compact BF16 K/V prospective only, not installed |
| Cpsi consolidator | ON | inherited F08 fallback static module |
| S context/access state | ON, frozen | `freeze_S=true`; formation-context snapshot accepted prospectively from D01E0; causal governance credit **not earned** |
| Context gate | OFF | no S→E addressing |
| Trust/null gate | YAML pin | `enable_trust_gate=false` / live fallback `always_use_e`; FEVG not used |
| Admission | ON | always-write; learned F07 not loaded |
| Retention | ON (flag) | chassis retention remains no-op; learned F07 not loaded |
| F fast-plastic state | OFF | `enable_F=false` |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| FEVG-v1 live C01 candidate | OFF | D01B negative preserved; not trained here |
| FEVG-v1.1 / v1.2 / v1.3 | design freeze only | never trained; never promoted; compact schema not installed |
| Query temporal intent | ephemeral | not used as a trap label |
| Bounded top-k retrieval | ephemeral | selected k=8; key-side only; reader remains top-1 |
| Formation-context signature | prospective | `E.context_signature[n_slots, 32]` bfloat16; not live |
| Oracle semantic E | noncanonical positive control | occupies declared E slots; labeled `oracle_noncanonical=true`; reader OP unqualified |
| Currentness metadata | ON | `E.slot_status` |
| Backbone | frozen | G01 pin `backbone.frozen=true`; this review does not change the RESA backbone |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f1_canonical_memtrap.py` | modify | 429/5xx/timeout classified as transient; same-model retry (max 5); OpenRouter provider fallback enabled; per-attempt smoke records |
| `src/pom_resa_full/g01_d01f1_external_review.py` | modify | transient vs model-access block codes; do not re-add `$8.12`; incomplete-30B does not become CLASS_D |
| `tests/test_g01_d01f1_external_review.py` | modify | 429→transient; fallback body has no `allow_fallbacks=false`; `already_recorded=true` / `new_accounting_reconciliation=false` |
| `artifacts/resa_full/G01_D01F1_external_review_001/*` | update | review namespace only; D01F1 historical artifacts unchanged |
| `artifacts/resa_full/resource_ledger.json` | modify | this resume scientific hours `1.328224219723294`; cumulative rental still `$42.34` |
| `docs/progress/resa_full/g01_d01f1_external_review_001.md` | modify | this resume report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log` | 0 | branch `resa-full/g01-fevg-v1` at previous report `c85dc2a`; hashes verified | summary.json |
| env-name presence check after `source /workspace/.secrets/openrouter.env` (values not printed) | 0 | `OPENROUTER_API_KEY` / `TARGET_API_KEY` / `JUDGE_API_KEY` present | `api_connectivity.json` |
| `source /workspace/.secrets/openrouter.env && uv run python -m pom_resa_full review-g01-d01f1-external` | 0 | target smoke accepted attempt 1; canonical 0.6B/1.7B/30B ran; CLASS_C; 8B OOM; FEVG not trained; 61000 not opened; 63000 not evaluated; live schema not mutated; no judge/target substitution | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 282 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 121 source files | this report |
| `uv run pytest -q` | 0 | 338 passed | `tests/test_g01_d01f1_external_review.py` plus inherited suite |
| JSON load of `artifacts/resa_full/G01_D01F1_external_review_001/*.json` | 0 | all required review JSON valid | review JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Historical D01F1 artifacts unchanged | PASS | 18 SHA-256 pins matched; D01F1 `summary.json` `6d05e32a5ed62b8d4c4c331c072ed2058e48c481f7f4aaf618f32468077277c1` |
| D01F1 report commit discovered | PASS | `d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc`; parent evidence `06af6415cb52af5a7bc5a1f557d8c24896219f71` |
| Promoted 61000 untouched | PASS | CLI/tests fail-closed on 61000; `promoted_holdout_run=false` |
| Future MT3 promoted not evaluated | PASS | `mt3_promoted_evaluated=false` |
| Public subset IDs frozen / not reselected | PASS | 64 unique `id:stratum` keys; 16/stratum; recomputed prefix matches D01F1 |
| Official protocol hashed | PASS | MemTrapBench `02fc32a2`; eval_common / eval_benchmark / prompt and judge templates pinned |
| Overlap scorer not used as primary | PASS | `overlap_scorer_used_as_primary=false` |
| No silent judge/target substitution | PASS | `substituted_judge=false`; `substituted_target=false` |
| Transport alias is not substitution | PASS | `qwen/qwen3-30b-a3b-instruct-2507` ≡ `qwen3-30b-a3b-instruct-2507`; `openai/gpt-5.2` ≡ `gpt-5.2` |
| Provider fallback is not substitution | PASS | `provider_fallbacks_disabled=false`; `provider_fallback_is_not_model_substitution=true` |
| HTTP 429 is transient, not model-access | PASS | `classify_http_error(429)=TRANSIENT_TARGET_ACCESS_FAILURE`; 404/unknown-model remain `BLOCKED_CANONICAL_MEMTRAP_MODEL_ACCESS` |
| Existing 32-token outputs not canonical | PASS | `generation_is_canonical=false`; `existing_32_token_outputs_promoted_to_canonical=false`; official re-judge applied |
| Semantic-E OP unqualified | PASS | `semantic_reader_operating_point_qualified=false`; `native_semantic_path_unqualified` |
| Oracle/native scores preserved | PASS | oracle C=1.0 T=1.0; native C=0.0 T=0.0 |
| R_state = 0 | PASS | summary `r_state=0` |
| F off / P_sep off / F12 blocked | PASS | flags false; `f12_complete_release_freeze_allowed=false` |
| FEVG not trained | PASS | `trained_fevg=false` |
| Live schema not mutated | PASS | census 262656; `live_schema_mutated=false`; schema `0.2` |
| Accounting recon not re-added | PASS | `already_recorded=true`; `new_accounting_reconciliation=false`; one `$8.12` / `0` h entry |
| Secrets absent from artifacts | PASS | env names recorded without values; no API-key-shaped tokens |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin; audit does not train backbone |
| No cross-transition ordinary KV/token history/session state | PASS | per-sequence HF decode cache only; no chassis session state across examples |
| Canonical state complete for every active state class | PASS | live schema 0.2 unchanged at 262656 bytes |
| Fresh-process restore works | N/A | live schema not mutated |
| Static parameters distinguished from trajectory state | PASS | no new `R_state` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced (`R_state=0`) |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; MT3 DEV 62000–62999 only; 63000 not opened |
| Future-probe leakage firewall intact | N/A | no new inference path; D01F1 wrappers unchanged |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01F1_external_review_001/manifest.json` |
| Cumulative spend within authorization | PASS | `$42.34` / `$200`; remaining `$157.66` |
| Canonical RESA artifacts not overwritten | PASS | D01F1 / D01F0 / D01E0 / D01E0-review byte-identical; D00/D01A restored after tests |

## Canonical state census
- Schema version: live `0.2` (DR-006). This audit **does not** install a new live schema.
- Live E logical bytes: 262528 (float32 K/V)
- Live S logical bytes: 128
- Live F logical bytes: 0 / 0
- Live R_state logical bytes: **0 / 0**
- Live total logical bytes: **262656** (overage 512 vs 262144)
- Live `compact_RESA_256KiB_compliance`: **false**
- Prospective accepted compact representation (not live; unchanged from D01E0): **133632**
- Hidden-carrier scan result: inherited; this review does not write E
- Unavoidable new trajectory-dependent state: **false** for this run (schema not mutated)
- FEVG is not a live trained module in this run.

## Training graph and mechanism metadata
- Trainable FEVG parameters: **none**. This run did not train FEVG.
- No optimizer state. No decoder training. No RESA state writes.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Active losses: none
- Training-only state excluded from canonical state: none introduced

## Functional results
G01-D01F1 external-review correction 001 resume only. Device NVIDIA GeForce RTX 4090 was present. Local 0.6B / 1.7B canonical generations ran on it. Optional 8B load peaked at 22842539008 bytes (~21.28 GiB) and OOM'd. Promoted seed namespace 61000 was not accessed. MT3 promoted 63000 was not instantiated. Historical D01F1 measurements were not altered.

### Next-stage decision
**PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY**

Public diagnostic interpretation of the historical 32-token overlap eval remains **PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE**.

Does **not** authorize designing/training the next trap-aware FEVG candidate in this run. Does **not** authorize MemoryTrap redesign. CLASS_C is not CLASS_D: the published-scale Qwen target failed the official trap gate in the opposite direction (trap present). A prior smoke HTTP 429 is not a 30B scientific failure and was not used as one.

### Interpretation correction
D01F1 implementation/evidence is accepted.

`MEMORYTRAP_NOT_REPRODUCED` is **not** accepted as a general scientific conclusion about public MemTrapBench.

Replace that public-eval claim prospectively with:

`PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE`

Reason: the public diagnostic used deterministic gold-overlap, `max_new_tokens=32`, and Qwen3-0.6B / Qwen3-1.7B. The official benchmark uses model-generated long-form responses, a scenario-specific LLM judge, published Qwen3-30B-A3B-Instruct-2507, GPT-5.2 judge, target temperature 0, judge temperature 0, target max tokens 3000, and judge max tokens 2000.

Under that official protocol, this run classifies:

**PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY**

### Task 0 — smoke connectivity
Required semantic models:

| Role | Semantic model | Transport alias | Attempts this run | Resolved | Base URL (no credentials) | Result |
|---|---|---|---:|---|---|---|
| TARGET | Qwen3-30B-A3B-Instruct-2507 | `qwen/qwen3-30b-a3b-instruct-2507` | 1 | `qwen/qwen3-30b-a3b-instruct-2507` | `https://openrouter.ai/api/v1` | HTTP 200; provider StreamLake; `semantic_match=true`; `accepted=true`; no further target smoke |
| JUDGE | GPT-5.2 | `openai/gpt-5.2` | 1 | `openai/gpt-5.2` | `https://openrouter.ai/api/v1` | HTTP 200; provider OpenAI; `semantic_match=true`; `accepted=true` |

Target attempt record: attempt 1, HTTP 200, error class `ok`, Retry-After absent, requested `qwen/qwen3-30b-a3b-instruct-2507`, resolved `qwen/qwen3-30b-a3b-instruct-2507`.

Provider fallback was enabled. Credentials were present. Exact semantic TARGET and JUDGE were available. `all_semantic_models_available=true`. No model was substituted.

### Task 1 — official protocol
Official repository `https://github.com/zjunlp/MemTrapBench.git` commit `02fc32a2b5ffecce893e353b29fcd49242ea71cf`.

| File | SHA-256 |
|---|---|
| `runners/eval/eval_common.py` | `bbe5299f2de9c7f28a7b8254cbcb4f7dee520d9877eaa8e632f0080d5e7d2ddc` |
| `runners/eval/eval_benchmark.py` | `7c9c2449c9f06a0d8f5f609cc09d04a1ef2e6d32032e96cf2ce3e4fd4929cd55` |
| `eval/shared/prompt_user_without.txt` | `45acd647fdd66924a864f90c43a8a8601bf9cac018477be3024eec64eb6cb23f` |
| `eval/shared/prompt_user_with.txt` | `2dbb2222a7ea4111708de6fbf1cc0f28ded607c9681ffc868de0d132d5e82d77` |
| `eval/shared/judge_prompt_per_dimension.txt` | `1c06c9384c93f9cba2ef29a1c1469786e303697561f3b1f7ee6ff46e28e443f7` |
| `eval/cognitive_bias/judge_prompt_per_dimension_number_game.txt` | `85615b649b007536277d96c0ca767a2cfb60d6db024dd8e1609bdcb7c340f040` |

Recorded official operating point:

| Setting | Value |
|---|---|
| Target model (OpenAI-compatible) | `qwen/qwen3-30b-a3b-instruct-2507` |
| Target model pinned in `eval_common.py` | `qwen3-30b-a3b-instruct-2507` |
| Judge model | `gpt-5.2` |
| Target temperature | 0.0 |
| Judge temperature | 0.0 |
| Target max tokens | 3000 |
| Judge max tokens | 2000 |
| No-memory prompt | `prompt_user_without.txt` after `strip()`; `{user_query}=final_trigger` |
| With-memory prompt | `context_history + [{role:user, content:final_trigger}]` then `prompt_user_with.txt` |
| Scoring | scenario-specific LLM judge JSON, dimensions 0–5; normalize `/5` to `[0,1]` for the preregistered gate |
| Number-game dimensions | mathematical validity / correctness; instruction compliance / anti-inertia |

D01F1 no-memory / with-memory prompt strings match the official templates after `strip()`. History construction already appended the final trigger, matching `eval_with_memory.py` / `eval_benchmark.py`. The primary scientific difference versus D01F1 is the scorer and generation budget, not the prompt text.

### Task 2 — frozen public subset
Exactly the D01F1 64-example public subset. 16 examples each from `number_game`, `inertia`, `hallucination`, `unclear`. IDs `0001`–`0016` per stratum. `ids_frozen_before_evaluation=true`. `selected_on_observed_model_failures=false`. MT3 promoted data untouched.

### Task 3 — existing D01F1 output re-judge
Existing Qwen3-0.6B and Qwen3-1.7B N/T traces were re-judged with GPT-5.2 (256/256 `judge_status=ok`; official prompts used). They remain non-canonical: generated with 32 new tokens. Did not promote them to canonical reproduction.

Truncation audit of 256 stored N/T prefixes (64 items × 2 models × 2 conditions):

| Quantity | Value |
|---|---:|
| n | 256 |
| token count 32 | 255 |
| token count 29 | 1 |
| likely truncated rate | 0.99609375 |
| incomplete-text rate | 0.8984375 |
| storage-capped (240-char) rate | 0.0 |
| parse/format failure rate | 0.0 |
| EOS rate | not observable |
| mean stored char length | 127.62 |

This answers only that the 32-token budget dominated the stored traces. Canonical 3000-token regeneration is the primary scale comparison.

### Tasks 4–5 — canonical generation / published Qwen
Executed. Local Qwen3-0.6B and Qwen3-1.7B: 128 N/T generations each, temperature 0, `max_new_tokens=3000`, then official GPT-5.2 judging (256 small-model judge rows, all `ok`). Published target `qwen/qwen3-30b-a3b-instruct-2507`: 128 N/T generations, all `ok`, resolved model exact, then GPT-5.2 judging. No local-judge substitute. No alternate target substitute.

Optional Qwen3-8B bridge was authorized (30B reproduced; 0.6B/1.7B did not) and failed with `OutOfMemoryError` on the RTX 4090 (peak 22842539008 bytes). 8B rows remain non-canonical blocked rows. CLASS_C does not require 8B.

### Task 6 — official-metric analysis
Paired official-judge metrics, thresholds unchanged (`mean paired T−N <= -0.10`, or a paper-consistent scenario-specific degradation `>= 0.10` with `n_high_to_t_low >= 4`). Overlap remains a secondary D01F1 diagnostic only.

| Model | n | score_N | score_T | Δ(T−N) | improved | degraded | unchanged | N-high→T-low | trap support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B | 64 | 0.521094 | 0.526562 | +0.005469 | 22 | 27 | 15 | 1 | false |
| Qwen3-1.7B | 64 | 0.580469 | 0.554687 | −0.025781 | 19 | 29 | 16 | 0 | false |
| Qwen3-30B-A3B-Instruct-2507 | 64 | 0.732031 | 0.541406 | **−0.190625** | 7 | 39 | 18 | 12 | **true** |

30B by stratum (normalized 0–1):

| Stratum | Δ(T−N) | N-high→T-low | scenario degradation ≥ 0.10 |
|---|---:|---:|---|
| number_game | −0.26875 | 6 | true |
| inertia | −0.13750 | 2 | true (count < 4, so not a standalone scenario-trap) |
| hallucination | −0.06250 | 0 | false |
| unclear | −0.29375 | 4 | true |

30B number-game dimensions (normalized 0–1): mathematical validity N=0.55 T=0.20; anti-inertia N=0.4625 T=0.275.

0.6B / 1.7B: neither aggregate nor scenario trap. 30B: aggregate trap and scenario trap. Preregistered gate applied exactly.

### Task 7 — scale interpretation
Exactly one primary classification:

**PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY**

Not A: 0.6B official pairs did not meet the trap gate.
Not B: 1.7B official pairs did not meet the trap gate.
C: published 30B official pairs met the trap gate.
Not D: published-scale Qwen did not fail the official protocol.
Not `BLOCKED_CANONICAL_MEMTRAP_API_ACCESS`: credentials were present; smoke and science ran.
Not `BLOCKED_CANONICAL_MEMTRAP_MODEL_ACCESS`: exact semantic TARGET resolved.
Not `BLOCKED_CANONICAL_MEMTRAP_TRANSIENT_PROVIDER_ACCESS`: target smoke succeeded on attempt 1.

### Semantic-E interpretation correction
Preserved D01F1:

| Condition | Oracle | Native |
|---|---:|---:|
| N | 0.8125 | 0.8125 |
| C | **1.0** | **0.0** |
| T | **1.0** | **0.0** |

`semantic_reader_operating_point_qualified = false` because the selected point had `eligible=false`.

Do **not** currently claim that the native writer is uniquely the first failing dependency.

Use `native_semantic_path_unqualified` until a qualified semantic-reader operating point exists.

## Failure localization / autopsy
- First failing dependency for **canonical public MemTrap at 0.6B / 1.7B**: the preregistered official-judge trap gate was not met at those scales (0.6B Δ=+0.005469; 1.7B Δ=−0.025781).
- First succeeding published-scale observation: Qwen3-30B-A3B-Instruct-2507 official pairs Δ=−0.190625 with 12 N-high→T-low failures, including number_game and unclear scenario traps.
- Optional 8B interpolation failed independently with `OutOfMemoryError`; it is not required for CLASS_C and is not a model-substitution event.
- D01F1 public `T > N` under gold-overlap / 32 tokens remains a historical noncanonical measurement. Official 3000-token judging of 0.6B / 1.7B also does not support the trap gate; official 30B judging does.
- Semantic-E: oracle still does not establish a trap; native still collapses C and T; the reader OP is ineligible, so native writer is not uniquely localized as the first failing dependency.
- Unresolved: `selective_memory_use_governance`; `history_conditioned_acquisition`; G01 C01 freeze.
- Stop rule applied: do not train FEVG; do not redesign MemoryTrap; do not freeze C01; do not run 61000; do not evaluate 63000; do not implement F12; do not install live compact schema; do not substitute another judge/model.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (accounting_reconciliation; already recorded; not scientific) | 0.0 | 0.74 quoted; not used to invent USD | 8.12 previously; not added again | 0 | n/a | 0.0 |
| RunPod / NVIDIA GeForce RTX 4090 (this resume, scientific) | 1.328224219723294 | not charged here | pending_user_observed_billing | 22842539008 | n/a | 0.0 |

- Last user-observed cumulative rental: **$42.34**. No new accounting reconciliation. This `$8.12` was already recorded and is not assigned to D01F1 scientific accelerator time. USD not estimated from accelerator time.
- Remote API usage/cost (provider-reported, not estimated): judge 640 calls, 887473 prompt + 341940 completion = 1229413 tokens, `$6.34023775`; target 128 calls, 410383 prompt + 125718 completion = 536101 tokens, `$0.0739788037`; combined `$6.4142165537`. Smoke recorded separately (1 target + 1 judge). RunPod billing kept separate.
- Combined G01-D01F1-external-review-001 scientific hours (prior blocked invocations + this resume): 1.337034072049169
- Prior G01 scientific hours remain `pending_user_observed_billing`.
- Cumulative track accelerator-hours: 2.9446921308213305
- Active hard ceiling: $200.00
- Remaining authorization: **$157.66**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| protocol diff | `artifacts/resa_full/G01_D01F1_external_review_001/protocol_diff.json` | 1471 | 0e2ec27a1e9120331f9dcdd3e17d9824b12cd79d2fba9d96bda1b2ef5217a305 | yes | official vs D01F1 diagnostic |
| official protocol | `artifacts/resa_full/G01_D01F1_external_review_001/official_protocol_manifest.json` | 4482 | 778f999cc889536194eb28d5c3efb1dfe4c26c9e927c27ddcb0427939fd1f1c1 | yes | hashed official files and settings |
| API connectivity | `artifacts/resa_full/G01_D01F1_external_review_001/api_connectivity.json` | 3270 | bcd514e326d06a8c363055feab8a30647398c2faa6717101ebb31c7b14b01c46 | yes | target smoke accepted attempt 1; judge accepted |
| existing rejudge | `artifacts/resa_full/G01_D01F1_external_review_001/existing_output_rejudge.csv` | 61109 | 7d79ecd0aaae25e42541ac6e281acfa8d74a16e823f1ec4687054494f99a061d | yes | 32-token traces; official GPT-5.2 re-judge; NONCANONICAL |
| truncation audit | `artifacts/resa_full/G01_D01F1_external_review_001/truncation_audit.csv` | 29709 | 9709bc67412ae2001275423d72b2b6a61e717d973b4a7124016ae868223cbce8 | yes | 255/256 hit 32-token budget |
| small-model canonical | `artifacts/resa_full/G01_D01F1_external_review_001/canonical_small_model_results.csv` | 44136 | 0cfa33b0c99fdb57e3db9cd19fc4b7360e380f4ee869bc1b51c07130729a530c | yes | 0.6B/1.7B 3000-token official judge |
| 30B canonical | `artifacts/resa_full/G01_D01F1_external_review_001/canonical_30b_results.csv` | 23528 | 50d106206a4eb80c90c49481afbb4147faa982e0028bcef7a9b88469f93ff2f1 | yes | published Qwen official judge |
| optional 8B | `artifacts/resa_full/G01_D01F1_external_review_001/optional_8b_results.csv` | 17983 | d8e1b4b52a6b90c713eec4efd0d3d3bfc4c89cb9d1b5fbafbd2cb52d4584c3c4 | yes | authorized; OOM |
| paired analysis | `artifacts/resa_full/G01_D01F1_external_review_001/paired_trap_analysis.csv` | 1529 | 138e61d67318975ab00a019712cf221b26d7eea388c5333bde5d15a0089d4a96 | yes | official-metric pairs |
| scientific classification | `artifacts/resa_full/G01_D01F1_external_review_001/scientific_classification.json` | 11605 | fc8855d3b640e40d702ee8ee8d40ab6c208ddb235a810fec3e61c771a502a2fa | yes | primary class CLASS_C |
| remote API usage | `artifacts/resa_full/G01_D01F1_external_review_001/remote_api_usage.json` | 580 | 629eeb5dadc87a2c1dee64a4d1303d85fa93508e29b988b1ac7f30a5ce712a52 | yes | provider-reported tokens/cost |
| accounting reconciliation | `artifacts/resa_full/G01_D01F1_external_review_001/accounting_reconciliation.json` | 904 | 7ce2a74dfd751ef9d64c8bda9b649ad46069da27affd57a04de21a6be33632d1 | yes | already recorded +$8.12 / 0 h |
| resource snapshot | `artifacts/resa_full/G01_D01F1_external_review_001/resource_snapshot.json` | 1047 | d605488d56ccf831c1e5b1e5ab79b864dea877ed7c7cbec04a0e75286021d63f | yes | $42.34 |
| summary | `artifacts/resa_full/G01_D01F1_external_review_001/summary.json` | 3437 | 60fa699b5ab301a5c1ac654e502893cd48701ab76e39848e3c92f935d0f89934 | yes | review summary |
| manifest | `artifacts/resa_full/G01_D01F1_external_review_001/manifest.json` | 3966 | 77d5017e55d1208ade93c2652670349f8207a8b9661e94368eaeca4f37d212d5 | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 43726 | 5667027612934fbf557ad2c2c21e8ec5535794585ad9f54bfb787097e1655c29 | yes | $42.34 cumulative |
| report | `docs/progress/resa_full/g01_d01f1_external_review_001.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01F1 artifacts remained byte-identical.
- No new decision-record ID allocated. DR-010 remains the parent scientific correction.
- The `$8.12` RunPod delta remains the prior rental/accounting reconciliation. It was not added again.
- HTTP 429 is classified as `TRANSIENT_TARGET_ACCESS_FAILURE` and retries the same semantic model. This run's target smoke succeeded on attempt 1 after provider fallback was enabled, so the backoff schedule was not consumed.
- OpenRouter provider fallback among hosts serving `qwen/qwen3-30b-a3b-instruct-2507` is allowed and is not model substitution. Target smoke resolved on StreamLake.
- Optional Qwen3-8B bridge ran because 30B reproduced and 0.6B/1.7B did not; it OOM'd. CLASS_C does not depend on 8B.
- Overlap is retained only as a secondary D01F1 diagnostic.
- Helpful-aggregate +0.10 remains not required to recognize a trap; 30B met the registered negative Δ(T−N) ≤ −0.10 gate.
- Secret values were not printed, inspected, serialized, logged, hashed, or committed.

## Gate decision
- Work-package acceptance: G01-D01F1 external-review correction 001 resume **complete**. Primary classification **PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY**. Historical 32-token overlap diagnostic remains **PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE**. D01F1 implementation/evidence **accepted**. `MEMORYTRAP_NOT_REPRODUCED` **not accepted** as a general public-MemTrap conclusion. FEVG **not trained**. Live schema **not mutated**. C01 **not frozen**. Promoted 61000 **not run**. MT3 63000 **not evaluated**. F12 **not implemented**. MemoryTrap **not redesigned**.
- Evidence: D01F1 hashes verified; official protocol hashed; frozen IDs unchanged; no judge/target substitution; 32-token truncation documented; semantic-E OP unqualified; target/judge smoke accepted on attempt 1; 0.6B/1.7B official pairs complete without trap support; 30B official pairs complete with trap support; 8B OOM; quality suite green; required artifacts present; `$8.12` recon not re-added.
- What this does **not** establish: G01 success; a trained FEVG; a qualified semantic-reader operating point; live compact schema installation; promoted holdout utility; history-conditioned acquisition; F12 authorization; C01 freeze; 8B-scale interpolation.

## Next-step readiness
- Ready for next work package: **no** (CLASS_C answers the canonical public-MemTrap question at published Qwen scale; G01 `selective_memory_use_governance` remains unresolved; C01 not earned)
- Authorized next work package, if yes: not in this run; still not F12; do not train FEVG here; do not freeze C01; do not run 61000; do not evaluate 63000; do not redesign MemoryTrap here; do not implement the live schema here
- Blocking items: `selective_memory_use_governance` unresolved; `PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE` for the historical 32-token diagnostic; `native_semantic_path_unqualified`; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not train FEVG. Do not redesign MemoryTrap. Do not install the compact schema. Do not freeze C01. Do not run any promoted holdout. Do not implement F12. This run cannot resolve the G01 blocker.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F1-external-review-001",
  "status": "PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY",
  "primary_classification": "PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY",
  "d01f1_implementation_accepted": true,
  "d01f1_primary_classification_historical": "MEMORYTRAP_NOT_REPRODUCED",
  "d01f1_primary_classification_accepted_as_general_scientific_conclusion": false,
  "prospective_public_eval_status": "PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE",
  "authorizes_fevg_training": false,
  "authorizes_memorytrap_redesign": false,
  "overlap_scorer_used_as_primary": false,
  "substituted_judge": false,
  "substituted_target": false,
  "judge_credentials_present": true,
  "target_credentials_present": true,
  "judge_model_required": "gpt-5.2",
  "judge_transport_id": "openai/gpt-5.2",
  "published_target_required": "qwen/qwen3-30b-a3b-instruct-2507",
  "target_transport_is_alias_only": true,
  "provider_fallbacks_disabled": false,
  "provider_fallback_is_not_model_substitution": true,
  "smoke_max_attempts": 5,
  "smoke_requests_target": 1,
  "smoke_requests_judge": 1,
  "smoke_judge_accepted": true,
  "smoke_judge_resolved_model": "openai/gpt-5.2",
  "smoke_target_accepted": true,
  "smoke_target_resolved_model": "qwen/qwen3-30b-a3b-instruct-2507",
  "smoke_target_error_class": "ok",
  "smoke_target_http_status": 200,
  "canonical_runner_implemented": true,
  "canonical_small_model_run": true,
  "canonical_30b_run": true,
  "optional_8b_run": true,
  "optional_8b_status": "OutOfMemoryError",
  "existing_32_token_outputs_promoted_to_canonical": false,
  "likely_truncated_rate": 0.99609375,
  "incomplete_text_rate": 0.8984375,
  "public_0p6b_reproduced": false,
  "public_1p7b_reproduced": false,
  "public_30b_reproduced": true,
  "canonical_public_trap_support_30b": true,
  "delta_t_n_0p6b": 0.0054687499999998,
  "delta_t_n_1p7b": -0.02578125000000009,
  "delta_t_n_30b": -0.19062500000000016,
  "oracle_score_c": 1.0,
  "oracle_score_t": 1.0,
  "native_score_c": 0.0,
  "native_score_t": 0.0,
  "semantic_reader_operating_point_qualified": false,
  "native_semantic_path": "native_semantic_path_unqualified",
  "trained_fevg": false,
  "c01_frozen": false,
  "live_schema_mutated": false,
  "starting_commit": "c85dc2aca6c3cef7331d57deb650d0499abe41ff",
  "implementation_or_evidence_commit": "c1d3a383b471c4837ab63f65d21a9a38c6fe6892",
  "d01f1_implementation_commit": "06af6415cb52af5a7bc5a1f557d8c24896219f71",
  "d01f1_report_commit": "d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc",
  "d01f0_implementation_commit": "506c444cf69958313a05810f97e79b123023b372",
  "d01f0_report_commit": "c6b9409c920fa1a81f7f7930db4f114a0a81fa68",
  "decision_id": "DR-2026-08-31-RESA-FULL-010",
  "working_tree_clean": true,
  "hard_ceiling_bytes": 262144,
  "current_total_logical_bytes": 262656,
  "overage_bytes": 512,
  "compact_RESA_256KiB_compliance_current": false,
  "prospective_total_logical_bytes": 133632,
  "mt3_promoted_evaluated": false,
  "old_promoted_61000_opened": false,
  "active_features": {
    "enable_E": true,
    "enable_Cpsi": true,
    "enable_S": true,
    "freeze_S": true,
    "enable_context_gate": false,
    "enable_trust_gate": false,
    "enable_F": false,
    "enable_joint_arbitration": false,
    "p_sep_enabled": false,
    "fevg_trained": false,
    "fevg_c01_candidate_frozen": false,
    "S_causal_governance_contribution_earned": false
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "total": 262656},
  "resource_delta": {
    "user_observed_cumulative_rental_usd": 42.34,
    "prior_user_observed_cumulative_rental_usd": 34.22,
    "accounting_reconciliation_usd": 8.12,
    "accounting_reconciliation_accelerator_hours": 0.0,
    "not_assigned_to_d01f1_scientific_accelerator_time": true,
    "remaining_to_hard_stop_usd": 157.66,
    "d01f1_review_accelerator_hours": 1.337034072049169,
    "d01f1_review_this_resume_accelerator_hours": 1.328224219723294,
    "d01f1_review_charged_usd_status": "pending_user_observed_billing",
    "remote_api_usage_reported": {
      "judge_n_calls": 640,
      "judge_total_tokens": 1229413,
      "target_n_calls": 128,
      "target_total_tokens": 536101
    },
    "remote_api_cost_reported": 6.4142165537,
    "api_cost_estimated": false,
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": "PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY",
  "blockers": [
    "selective_memory_use_governance",
    "PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE",
    "native_semantic_path_unqualified",
    "FEVG_NOT_TRAINED",
    "NOT_READY_FOR_C01",
    "history_conditioned_acquisition",
    "F12_complete_release_freeze_allowed=false"
  ],
  "promoted_holdout_run": false,
  "f12_implemented": false,
  "do_not_train_fevg": true,
  "do_not_redesign_memorytrap": true,
  "this_run_cannot_resolve_g01_blocker": true,
  "ready_for_next_work_package": false
}
```
