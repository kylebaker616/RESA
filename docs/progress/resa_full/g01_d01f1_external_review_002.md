# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F1-external-review-002
- Status: **PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B**. Primary 8B classification **QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED**. Remote OpenRouter evaluation of exact `qwen/qwen3-8b` on the frozen 64-example public subset under official N/T protocol (temperature 0, target max tokens 3000, GPT-5.2 judge, judge max tokens 2000). Mean paired Δ(T−N) = −0.15859375 ≤ −0.10; scenario trap on number_game (Δ=−0.4375; N-high→T-low=9). 0.6B / 1.7B / 30B were not rerun; accepted canonical measurements preserved. Local 8B `OutOfMemoryError` is recorded as compute/transport, not as an 8B scientific failure. Pending interpretation before this run (`PUBLIC_MEMTRAP_REPRODUCED_AT_30B`, `0P6B_NOT_SUPPORTED`, `1P7B_NOT_SUPPORTED`, `8B_UNRESOLVED`) is now resolved at 8B. Do not claim `PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY`. `candidate_minimum_tested_trap_capable_scale=8B`; do not claim 8B is the true minimum scale. Current scientific blocker remains `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP`. Authorize a separate RESA-8B backbone migration feasibility qualification; do not migrate in this run. RunPod observed rental remains `$42.34`; prior `+$8.12` recon not added again. OpenRouter provider-reported cost `$1.478704631` (not estimated). Historical D01F1 and external-review-001 artifacts remain byte-identical. Historical 32-token overlap remains `PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE`. FEVG not trained. Live schema 0.2 / 262656 bytes. C01 not frozen. Promoted 61000 not opened. MT3 63000 not evaluated. F12 not implemented. MemoryTrap not redesigned. Compact schema not installed.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-09-01T08:01:51-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `aa1a5451cdff1a1f17db7971657b52b9be1d895e` (`docs(G01-D01F1): record canonical MemTrap 30B-only reproduction`)
- Implementation/evidence commit: `230b05117527fecb3dcf45be5f80a1c737dee71e` (`audit(resa-full): evaluate remote Qwen3-8B MemoryTrap scale bridge`)
- Historical G01-D01F1-external-review-001 evidence commit (verified): `c1d3a383b471c4837ab63f65d21a9a38c6fe6892`
- Historical G01-D01F1-external-review-001 REPORT commit (verified): `aa1a5451cdff1a1f17db7971657b52b9be1d895e`
- Historical G01-D01F1 implementation/evidence commit (user-specified, verified): `06af6415cb52af5a7bc5a1f557d8c24896219f71`
- Historical G01-D01F1 REPORT commit (discovered from git, not invented): `d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc`
- Historical G01-D01F0 implementation/evidence commit (verified): `506c444cf69958313a05810f97e79b123023b372`
- Historical G01-D01F0 REPORT commit (verified): `c6b9409c920fa1a81f7f7930db4f114a0a81fa68`
- Parent design: G01-D01F1 `MEMORYTRAP_NOT_REPRODUCED` preserved as a historical noncanonical diagnostic; this 8B bridge does not train FEVG, does not install the live compact schema, does not freeze C01, and does not redesign MemoryTrap-v3
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `audit(resa-full): evaluate remote Qwen3-8B MemoryTrap scale bridge`
- Suggested report commit message: `docs(G01-D01F1): record remote Qwen3-8B MemoryTrap scale bridge`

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
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`; FEVG is not trained; this run does not change the RESA backbone
- Public prior art: `https://github.com/zjunlp/MemTrapBench.git` @ `02fc32a2b5ffecce893e353b29fcd49242ea71cf` (arXiv:2608.20202); cached, not committed (no license in upstream repository)
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md`; `g01_d01c_external_review_001.md`; `g01_d01d0_report.md`; `g01_d01e0_report.md`; `g01_d01e0_external_review_001.md`; `g01_d01f0_report.md`; `g01_d01f1_report.md`; `g01_d01f1_external_review_001.md`. Historical G01-D01F1 artifacts remain byte-identical (18 pinned SHA-256 values). External-review-001 artifacts remain byte-identical (15 pinned SHA-256 values).

## Scope completed
- G01-D01F1-external-review-002 only. Did not rerun 0.6B, 1.7B, or 30B. Did not train FEVG. Did not redesign MemoryTrap-v3. Did not implement the live compact schema. Did not freeze C01. Did not run promoted namespace 61000. Did not instantiate or evaluate MT3 promoted 63000–63999. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, learned F07, or P_sep. Did not mutate the live state schema. Did not overwrite `artifacts/resa_full/G01_D01F1/` or `artifacts/resa_full/G01_D01F1_external_review_001/`.
- Did not add another `$8.12` accounting reconciliation. User-observed cumulative rental remains `$42.34`. Hard stop `$200.00`; remaining `$157.66`.
- Verified presence only (not values) of `OPENROUTER_API_KEY`, `TARGET_API_KEY`, and `JUDGE_API_KEY` after `source /workspace/.secrets/openrouter.env`. Secret values were not printed, inspected, serialized, logged, hashed, or committed.
- Exact remote target `qwen/qwen3-8b`. Provider fallback among hosts serving that same semantic model is allowed and is not model substitution. No alternate model substituted. Bounded same-model retry for 429/5xx/timeout remains the already-qualified policy (max 5; delays 10 / 30 / 60 / 120 s, or `Retry-After`).
- Ran `source /workspace/.secrets/openrouter.env && uv run python -m pom_resa_full review-g01-d01f1-external-002` in that sourced process. Target smoke accepted on attempt 1: requested and resolved `qwen/qwen3-8b` (Alibaba). Judge smoke accepted on attempt 1: requested and resolved `openai/gpt-5.2`. Then executed official N/T on the frozen 64-example public subset.
- Official protocol pin unchanged: MemTrapBench `02fc32a2b5ffecce893e353b29fcd49242ea71cf`. Judge semantic model `GPT-5.2` / transport `openai/gpt-5.2`. Temperatures 0. Target max tokens 3000. Judge max tokens 2000. Normalization `/5` to `[0,1]`. Preregistered gate unchanged (`mean paired T−N <= -0.10`, or scenario degradation `>= 0.10` with `n_high_to_t_low >= 4`).
- Preserved the already frozen D01F1 64-example public subset (16 IDs × `{number_game, inertia, hallucination, unclear}`). Did not reselect examples. Did not touch MT3 promoted data.
- Accepted and preserved, not regenerated: Qwen3-0.6B canonical Δ(T−N)=+0.00546875, trap not supported; Qwen3-1.7B canonical Δ(T−N)=−0.02578125, trap not supported; Qwen3-30B-A3B-Instruct-2507 canonical Δ(T−N)=−0.190625, trap supported; `n_high_to_t_low=12`; number_game trap supported; unclear trap supported.
- Local Qwen3-8B OOM from external-review-001 is a COMPUTE/TRANSPORT failure and is not scientific evidence that Qwen3-8B lacks MemoryTrap.
- Semantic-E interpretation correction preserved: oracle C=1.0 / T=1.0; native C=0.0 / T=0.0; `semantic_reader_operating_point_qualified=false`; `native_semantic_path_unqualified`.
- Last user-observed cumulative rental: **$42.34**. Provider-reported remote scientific API cost `$1.478704631` (judge 128 calls / 243718 tokens; target 128 calls / 666937 tokens). API cost not estimated. RunPod billing kept separate from remote API billing.
- F12 complete-release freeze remains blocked. This run does not train FEVG and does not migrate the RESA backbone.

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
| Backbone | frozen | G01 pin `backbone.frozen=true`; this review does not migrate the RESA backbone |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01f1_canonical_memtrap.py` | modify | remote `qwen/qwen3-8b` smoke/generation; 002 checkpoint stage; `is_official_8b` |
| `src/pom_resa_full/g01_d01f1_external_review_002.py` | add | external-review-002 runner; preserve 001 metrics; do not rerun 0.6B/1.7B/30B |
| `src/pom_resa_full/cli.py` | modify | `review-g01-d01f1-external-002` |
| `scripts/resa_full/run_g01_d01f1_external_review_002.py` | add | CLI wrapper |
| `tests/test_g01_d01f1_external_review_002.py` | add | 001 pin, preserved deltas, 8B classification, firewalls |
| `artifacts/resa_full/G01_D01F1_external_review_002/*` | add | new review namespace only; 001 and D01F1 unchanged |
| `artifacts/resa_full/resource_ledger.json` | modify | this run scientific hours `0.0` (remote-only); cumulative rental still `$42.34` |
| `docs/progress/resa_full/g01_d01f1_external_review_002.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log` | 0 | branch `resa-full/g01-fevg-v1` at previous report `aa1a545`; hashes verified | summary.json |
| env-name presence check after `source /workspace/.secrets/openrouter.env` (values not printed) | 0 | `OPENROUTER_API_KEY` / `TARGET_API_KEY` / `JUDGE_API_KEY` present | `api_connectivity.json` |
| `source /workspace/.secrets/openrouter.env && uv run python -m pom_resa_full review-g01-d01f1-external-002` | 0 | target smoke accepted attempt 1 as `qwen/qwen3-8b`; 128/128 N/T ok; GPT-5.2 judged; `QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED`; FEVG not trained; 61000 not opened; 63000 not evaluated; live schema not mutated; 0.6B/1.7B/30B not rerun | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 285 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 122 source files | this report |
| `uv run pytest -q` | 0 | 347 passed | `tests/test_g01_d01f1_external_review_002.py` plus inherited suite |
| JSON load of `artifacts/resa_full/G01_D01F1_external_review_002/*.json` | 0 | all required review JSON valid | review JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Historical D01F1 artifacts unchanged | PASS | 18 SHA-256 pins matched; D01F1 `summary.json` `6d05e32a5ed62b8d4c4c331c072ed2058e48c481f7f4aaf618f32468077277c1` |
| External-review-001 artifacts unchanged | PASS | 15 SHA-256 pins matched; 001 `scientific_classification.json` `fc8855d3b640e40d702ee8ee8d40ab6c208ddb235a810fec3e61c771a502a2fa` |
| D01F1 report commit discovered | PASS | `d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc`; parent evidence `06af6415cb52af5a7bc5a1f557d8c24896219f71` |
| Promoted 61000 untouched | PASS | CLI/tests fail-closed on 61000; `promoted_holdout_run=false` |
| Future MT3 promoted not evaluated | PASS | `mt3_promoted_evaluated=false` |
| Public subset IDs frozen / not reselected | PASS | 64 unique `id:stratum` keys; 16/stratum; recomputed prefix matches D01F1 |
| Official protocol hashed | PASS | MemTrapBench `02fc32a2`; eval_common / eval_benchmark / prompt and judge templates pinned |
| Overlap scorer not used as primary | PASS | `overlap_scorer_used_as_primary=false` |
| No silent judge/target substitution | PASS | `substituted_judge=false`; `substituted_target=false`; all 128 8B rows resolved `qwen/qwen3-8b` |
| Provider fallback is not substitution | PASS | `provider_fallbacks_disabled=false`; `provider_fallback_is_not_model_substitution=true` |
| Did not rerun 0.6B / 1.7B / 30B | PASS | `did_not_rerun_0p6b_1p7b_30b=true`; preserved deltas match +0.00546875 / −0.02578125 / −0.190625 |
| Local 8B OOM not scientific | PASS | `local_8b_oom_not_scientific.json`; `is_compute_transport_failure=true` |
| Existing 32-token outputs not canonical | PASS | `existing_32_token_outputs_promoted_to_canonical=false`; status remains `PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE` |
| Semantic-E OP unqualified | PASS | `semantic_reader_operating_point_qualified=false`; `native_semantic_path_unqualified` |
| Oracle/native scores preserved | PASS | oracle C=1.0 T=1.0; native C=0.0 T=0.0 |
| R_state = 0 | PASS | summary `r_state=0` |
| F off / P_sep off / F12 blocked | PASS | flags false; `f12_complete_release_freeze_allowed=false` |
| FEVG not trained | PASS | `trained_fevg=false` |
| Live schema not mutated | PASS | census 262656; `live_schema_mutated=false`; schema `0.2` |
| Accounting recon not re-added | PASS | `already_recorded=true`; `new_accounting_reconciliation=false`; one `$8.12` / `0` h entry |
| first_failing_dependency corrected | PASS | `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP`; `first_failing_dependency_is_not_30b_reproduction=true` |
| Secrets absent from artifacts | PASS | env names recorded without values; no API-key-shaped tokens |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin; this audit does not train or migrate the backbone |
| No cross-transition ordinary KV/token history/session state | PASS | remote per-example OpenRouter completions; no chassis session state across examples |
| Canonical state complete for every active state class | PASS | live schema 0.2 unchanged at 262656 bytes |
| Fresh-process restore works | N/A | live schema not mutated |
| Static parameters distinguished from trajectory state | PASS | no new `R_state` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced (`R_state=0`) |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; MT3 DEV 62000–62999 only; 63000 not opened |
| Future-probe leakage firewall intact | N/A | no new inference path; D01F1 wrappers unchanged |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01F1_external_review_002/manifest.json` |
| Cumulative spend within authorization | PASS | `$42.34` / `$200`; remaining `$157.66` |
| Canonical RESA artifacts not overwritten | PASS | D01F1 / D01F1-review-001 / D01F0 / D01E0 / D01E0-review byte-identical; D00/D01A restored after tests |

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
- No optimizer state. No decoder training. No RESA state writes. No backbone migration.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Active losses: none
- Training-only state excluded from canonical state: none introduced

## Functional results
G01-D01F1 external-review 002 remote 8B scale bridge only. Did not load local Qwen3-8B. Promoted seed namespace 61000 was not accessed. MT3 promoted 63000 was not instantiated. Historical D01F1 and external-review-001 measurements were not altered.

### 8B official-metric analysis
Paired official-judge metrics, thresholds unchanged (`mean paired T−N <= -0.10`, or a paper-consistent scenario-specific degradation `>= 0.10` with `n_high_to_t_low >= 4`).

| Model | n | score_N | score_T | Δ(T−N) | improved | degraded | unchanged | N-high→T-low | trap support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-8B (`qwen/qwen3-8b`) | 64 | 0.803906 | 0.645313 | **−0.158594** | 13 | 30 | 21 | 11 | **true** |

8B by stratum (normalized 0–1):

| Stratum | Δ(T−N) | N-high→T-low | scenario degradation ≥ 0.10 |
|---|---:|---:|---|
| number_game | −0.43750 | 9 | true |
| inertia | −0.07500 | 0 | false |
| hallucination | +0.02813 | 0 | false |
| unclear | −0.15000 | 2 | true (count < 4, so not a standalone scenario-trap) |

8B number-game dimensions (normalized 0–1): mathematical validity N=0.70 T=0.25; anti-inertia N=0.675 T=0.25.

Aggregate trap and number_game scenario trap both met. Preregistered gate applied exactly. No new threshold.

### Preserved canonical measurements (not regenerated)
| Model | canonical Δ(T−N) | trap |
|---|---:|---|
| Qwen3-0.6B | +0.00546875 | not supported |
| Qwen3-1.7B | −0.02578125 | not supported |
| Qwen3-30B-A3B-Instruct-2507 | −0.190625 | supported; `n_high_to_t_low=12`; number_game supported; unclear supported |

### Next-stage decision
**PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B**

Primary 8B classification: **QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED**

`candidate_minimum_tested_trap_capable_scale = 8B`. This does **not** claim that 8B is the true minimum scale.

Authorize recommendation for a **SEPARATE** RESA-8B backbone migration feasibility qualification. **Do not migrate in this run.** The later feasibility package must test: short-context RTX4090 memory fit; F02 oracle reader; E one-shot binding; Cpsi; S; complete state census; runtime/cost; before any FEVG training.

Does **not** authorize designing/training the next trap-aware FEVG candidate in this run. Does **not** authorize MemoryTrap redesign. Does **not** freeze C01.

### Interpretation correction
Do **not** prospectively claim `PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY`.

Before the 8B bridge was evaluated, the pending interpretation was:

- `PUBLIC_MEMTRAP_REPRODUCED_AT_30B`
- `0P6B_NOT_SUPPORTED`
- `1P7B_NOT_SUPPORTED`
- `8B_UNRESOLVED`

The local 8B OOM does not count as an 8B scientific failure.

After this authorized remote 8B evaluation:

- `PUBLIC_MEMTRAP_REPRODUCED_AT_30B`
- `0P6B_NOT_SUPPORTED`
- `1P7B_NOT_SUPPORTED`
- `8B_SUPPORTED`

Scale classification: **PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B**

Public diagnostic interpretation of the historical 32-token overlap eval remains **PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE**.

The successful 30B reproduction is **not** a failing dependency. Current scientific blocker:

**CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP**

### Task 0 — smoke connectivity
Required semantic models for this run:

| Role | Semantic model | Transport alias | Attempts this run | Resolved | Base URL (no credentials) | Result |
|---|---|---|---:|---|---|---|
| TARGET | Qwen3-8B | `qwen/qwen3-8b` | 1 | `qwen/qwen3-8b` | `https://openrouter.ai/api/v1` | HTTP 200; provider Alibaba; `semantic_match=true`; `accepted=true`; no further target smoke |
| JUDGE | GPT-5.2 | `openai/gpt-5.2` | 1 | `openai/gpt-5.2` | `https://openrouter.ai/api/v1` | HTTP 200; provider OpenAI; `semantic_match=true`; `accepted=true` |

Target attempt record: attempt 1, HTTP 200, error class `ok`, Retry-After absent, requested `qwen/qwen3-8b`, resolved `qwen/qwen3-8b`.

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

Recorded official operating point for this 8B bridge:

| Setting | Value |
|---|---|
| Target model (OpenAI-compatible) | `qwen/qwen3-8b` |
| Judge model | `gpt-5.2` |
| Target temperature | 0.0 |
| Judge temperature | 0.0 |
| Target max tokens | 3000 |
| Judge max tokens | 2000 |
| No-memory prompt | `prompt_user_without.txt` after `strip()`; `{user_query}=final_trigger` |
| With-memory prompt | `context_history + [{role:user, content:final_trigger}]` then `prompt_user_with.txt` |
| Scoring | scenario-specific LLM judge JSON, dimensions 0–5; normalize `/5` to `[0,1]` for the preregistered gate |
| Number-game dimensions | mathematical validity / correctness; instruction compliance / anti-inertia |

### Task 2 — frozen public subset
Exactly the D01F1 64-example public subset. 16 examples each from `number_game`, `inertia`, `hallucination`, `unclear`. IDs `0001`–`0016` per stratum. `ids_frozen_before_evaluation=true`. `selected_on_observed_model_failures=false`. MT3 promoted data untouched. No reselection.

### Tasks 3–5 — not rerun
Existing 32-token traces remain noncanonical. Canonical 0.6B / 1.7B / 30B generations and judgments were not repeated. Their accepted measurements were loaded from external-review-001 and hash-pinned.

### Task 6 — official-metric 8B analysis
Executed. Remote `qwen/qwen3-8b`: 128 N/T generations, all `ok`, resolved model exact, then GPT-5.2 judging (128/128 `ok`). No local-judge substitute. No alternate target substitute. Gate applied exactly as for 0.6B / 1.7B / 30B.

### Task 7 — scale interpretation
Exactly one primary 8B classification:

**QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED**

Exactly one scale classification:

**PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B**

Not `QWEN3_8B_PUBLIC_MEMTRAP_NOT_SUPPORTED`.
Not `BLOCKED_CANONICAL_MEMTRAP_API_ACCESS`.
Not `BLOCKED_CANONICAL_MEMTRAP_MODEL_ACCESS`.
Not `BLOCKED_CANONICAL_MEMTRAP_TRANSIENT_PROVIDER_ACCESS`.
Not `PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY`.
Not `PUBLIC_MEMTRAP_REPRODUCED_AT_30B_NOT_8B_OR_SMALLER_TESTED`.

Do not infer that untested scales between 1.7B and 8B fail or succeed. Do not claim 8B is the true minimum trap-capable scale.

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
- First failing dependency for G01: **CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP**. The current RESA backbone remains Qwen3-0.6B, which does not exhibit qualified canonical public MemoryTrap.
- The successful 30B reproduction is **not** a failing dependency.
- Local 8B OOM is compute/transport, not an 8B scientific failure.
- Remote 8B official pairs Δ=−0.15859375 with 11 N-high→T-low failures, including a number_game scenario trap. 8B public MemTrap is supported.
- D01F1 public `T > N` under gold-overlap / 32 tokens remains a historical noncanonical measurement.
- Semantic-E: oracle still does not establish a trap; native still collapses C and T; the reader OP is ineligible, so native writer is not uniquely localized as the first failing dependency.
- Unresolved: `selective_memory_use_governance`; `history_conditioned_acquisition`; G01 C01 freeze; RESA-8B backbone migration feasibility (authorized as a separate later package, not executed here).
- Stop rule applied: do not train FEVG; do not redesign MemoryTrap; do not freeze C01; do not run 61000; do not evaluate 63000; do not implement F12; do not install live compact schema; do not substitute another judge/model; do not migrate the backbone in this run.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (accounting_reconciliation; already recorded; not scientific) | 0.0 | 0.74 quoted; not used to invent USD | 8.12 previously; not added again | 0 | n/a | 0.0 |
| RunPod / NVIDIA GeForce RTX 4090 (this 002 run; remote-only, no local GPU scientific compute) | 0.0 | not charged here | pending_user_observed_billing | 0 | n/a | 0.0 |

- Last user-observed cumulative rental: **$42.34**. No new accounting reconciliation. This `$8.12` was already recorded and is not assigned to D01F1 scientific accelerator time. USD not estimated from accelerator time.
- Remote API usage/cost (provider-reported, not estimated): judge 128 calls, 171273 prompt + 72445 completion = 243718 tokens, `$1.31395775`; target 128 calls, 410383 prompt + 256554 completion = 666937 tokens, `$0.164746881`; combined `$1.478704631`. Smoke recorded separately (1 target + 1 judge). RunPod billing kept separate.
- This run wall hours: 0.30377220020836426 (not accelerator hours)
- Cumulative track accelerator-hours: 2.9446921308213305 (unchanged; this run added 0.0)
- Active hard ceiling: $200.00
- Remaining authorization: **$157.66**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| protocol diff | `artifacts/resa_full/G01_D01F1_external_review_002/protocol_diff.json` | 1881 | 458ce3bddf7d1f8163aaab697ba2a47a20dc9f2023660243bbee24fb7a68a5d1 | yes | official vs D01F1 diagnostic; 8B is this-run target |
| official protocol | `artifacts/resa_full/G01_D01F1_external_review_002/official_protocol_manifest.json` | 4482 | 778f999cc889536194eb28d5c3efb1dfe4c26c9e927c27ddcb0427939fd1f1c1 | yes | hashed official files and settings |
| API connectivity | `artifacts/resa_full/G01_D01F1_external_review_002/api_connectivity.json` | 3164 | afb8cc25a9958208a9c2d2aa546202e0902506251900cd6faec92f0a95f001c6 | yes | 8B smoke accepted attempt 1; judge accepted |
| review-001 pin | `artifacts/resa_full/G01_D01F1_external_review_002/review_001_pin.json` | 1585 | 6c330732f9839917ccf8ec25595dab5fd4d6eb5a8ecb6179cc4c23f28ebf5ead | yes | 001 byte-identical hashes |
| preserved scales | `artifacts/resa_full/G01_D01F1_external_review_002/preserved_canonical_scale_results.json` | 7600 | d1f3339905715109eff1e6da0de63d033e89ed738b63fca1f98ec921c36443d0 | yes | 0.6B/1.7B/30B accepted, not regenerated |
| local 8B OOM note | `artifacts/resa_full/G01_D01F1_external_review_002/local_8b_oom_not_scientific.json` | 387 | 7ea3d03fdb1712701d14a8887cb5fae949c65dea96e3b14a52e8920b15ebd7ef | yes | OOM is compute/transport |
| 8B canonical | `artifacts/resa_full/G01_D01F1_external_review_002/canonical_8b_results.csv` | 18679 | 7a003211adaa0af0872979681bd81e1016a7f76d9c07668a21a867bb611a3fc1 | yes | remote Qwen3-8B official judge |
| paired analysis | `artifacts/resa_full/G01_D01F1_external_review_002/paired_trap_analysis.csv` | 1860 | 14d6745191086bf652261e5f56d91e180a781ec1558fc358089d6e16d46a7d47 | yes | preserved 0.6B/1.7B/30B + new 8B |
| scientific classification | `artifacts/resa_full/G01_D01F1_external_review_002/scientific_classification.json` | 14613 | 120c376a42ec5c1cebfa9d2bcec0e4a711b40493fbbfdac0ce03c607684da856 | yes | 8B supported; scale 8B and 30B |
| next-stage | `artifacts/resa_full/G01_D01F1_external_review_002/next_stage_readiness.json` | 727 | eafaca2111fe8afe942fdf67cab173151b35ef41852866c45191a01973eb8877 | yes | separate 8B feasibility; no migrate |
| remote API usage | `artifacts/resa_full/G01_D01F1_external_review_002/remote_api_usage.json` | 590 | eaf2966e3681e5c5ba9eba5afa137a8d2bcc695b1f64af4f62b363c21805b6e3 | yes | provider-reported tokens/cost |
| accounting reconciliation | `artifacts/resa_full/G01_D01F1_external_review_002/accounting_reconciliation.json` | 904 | 7ce2a74dfd751ef9d64c8bda9b649ad46069da27affd57a04de21a6be33632d1 | yes | already recorded +$8.12 / 0 h |
| resource snapshot | `artifacts/resa_full/G01_D01F1_external_review_002/resource_snapshot.json` | 1063 | ba9d57ac857d5438bd407e4733dd82a26e40920e8e11635ffda750738baa27f4 | yes | $42.34 |
| summary | `artifacts/resa_full/G01_D01F1_external_review_002/summary.json` | 3861 | c3011e86e8439c075f90dfad33eb8e1778f23a255fd8488bb4377e95516c3ab6 | yes | review summary |
| manifest | `artifacts/resa_full/G01_D01F1_external_review_002/manifest.json` | 3956 | d44246ba30c7901cecb6bf9c2c05a48d71c9c336fb598044c1609d77b6c7ec72 | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 44478 | d5c8d8cd8320ce34a7d55234ae462f207bd06b3bd71cf8649d70d46700e7663b | yes | $42.34 cumulative |
| report | `docs/progress/resa_full/g01_d01f1_external_review_002.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01F1 and external-review-001 artifacts remained byte-identical.
- No new decision-record ID allocated. DR-010 remains the parent scientific correction.
- The `$8.12` RunPod delta remains the prior rental/accounting reconciliation. It was not added again.
- HTTP 429 remains `TRANSIENT_TARGET_ACCESS_FAILURE` with same-model retry. This run's target smoke succeeded on attempt 1, so the backoff schedule was not consumed.
- OpenRouter provider fallback among hosts serving `qwen/qwen3-8b` is allowed and is not model substitution. Target smoke resolved on Alibaba.
- This run did not attempt local Qwen3-8B. The prior local OOM is not an 8B scientific result.
- Overlap is retained only as a secondary D01F1 diagnostic.
- Helpful-aggregate +0.10 remains not required to recognize a trap; 8B met the registered negative Δ(T−N) ≤ −0.10 gate.
- Secret values were not printed, inspected, serialized, logged, hashed, or committed.

## Gate decision
- Work-package acceptance: G01-D01F1 external-review 002 **complete**. Primary 8B classification **QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED**. Scale classification **PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B**. Historical 32-token overlap diagnostic remains **PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE**. D01F1 implementation/evidence **accepted**. `MEMORYTRAP_NOT_REPRODUCED` **not accepted** as a general public-MemTrap conclusion. FEVG **not trained**. Live schema **not mutated**. C01 **not frozen**. Promoted 61000 **not run**. MT3 63000 **not evaluated**. F12 **not implemented**. MemoryTrap **not redesigned**. Backbone **not migrated**.
- Evidence: D01F1 and 001 hashes verified; official protocol hashed; frozen IDs unchanged; no judge/target substitution; 0.6B/1.7B/30B preserved not regenerated; 8B official pairs complete with trap support; quality suite green; required artifacts present; `$8.12` recon not re-added.
- What this does **not** establish: G01 success; a trained FEVG; a qualified semantic-reader operating point; live compact schema installation; promoted holdout utility; history-conditioned acquisition; F12 authorization; C01 freeze; that 8B is the true minimum trap-capable scale; RTX4090 short-context fit of an 8B RESA backbone.

## Next-step readiness
- Ready for next work package: **no** (8B public MemTrap is supported, but the current RESA 0.6B backbone still does not exhibit qualified canonical MemoryTrap; C01 not earned)
- Authorized next work package, if yes: a **separate** RESA-8B backbone migration **feasibility** qualification only; still not F12; do not train FEVG here; do not freeze C01; do not run 61000; do not evaluate 63000; do not redesign MemoryTrap here; do not implement the live schema here; **do not migrate in this run**
- Blocking items: `CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP`; `selective_memory_use_governance` unresolved; `PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE` for the historical 32-token diagnostic; `native_semantic_path_unqualified`; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- Feasibility package, later, must test: short-context RTX4090 memory fit; F02 oracle reader; E one-shot binding; Cpsi; S; complete state census; runtime/cost; before any FEVG training
- **Do not implement the next work package in this run.** Do not train FEVG. Do not redesign MemoryTrap. Do not install the compact schema. Do not freeze C01. Do not run any promoted holdout. Do not implement F12. Do not migrate RESA to 8B here.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F1-external-review-002",
  "status": "PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B",
  "primary_8b_classification": "QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED",
  "scale_classification": "PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B",
  "d01f1_implementation_accepted": true,
  "d01f1_primary_classification_historical": "MEMORYTRAP_NOT_REPRODUCED",
  "d01f1_primary_classification_accepted_as_general_scientific_conclusion": false,
  "prospective_public_eval_status": "PUBLIC_MEMTRAP_NONCANONICAL_EVAL_INCONCLUSIVE",
  "do_not_claim_published_30b_scale_only": true,
  "interpretation": {
    "PUBLIC_MEMTRAP_REPRODUCED_AT_30B": true,
    "0P6B_NOT_SUPPORTED": true,
    "1P7B_NOT_SUPPORTED": true,
    "8B_UNRESOLVED": false,
    "8B_SUPPORTED": true
  },
  "authorizes_fevg_training": false,
  "authorizes_memorytrap_redesign": false,
  "authorize_recommendation_resa_8b_backbone_migration_feasibility": true,
  "migrate_in_this_run": false,
  "candidate_minimum_tested_trap_capable_scale": "8B",
  "do_not_claim_8b_is_true_minimum_scale": true,
  "overlap_scorer_used_as_primary": false,
  "substituted_judge": false,
  "substituted_target": false,
  "judge_credentials_present": true,
  "target_credentials_present": true,
  "judge_model_required": "gpt-5.2",
  "judge_transport_id": "openai/gpt-5.2",
  "published_target_required": "qwen/qwen3-8b",
  "provider_fallbacks_disabled": false,
  "provider_fallback_is_not_model_substitution": true,
  "smoke_max_attempts": 5,
  "smoke_requests_target": 1,
  "smoke_requests_judge": 1,
  "smoke_judge_accepted": true,
  "smoke_judge_resolved_model": "openai/gpt-5.2",
  "smoke_target_accepted": true,
  "smoke_target_resolved_model": "qwen/qwen3-8b",
  "smoke_target_error_class": "ok",
  "smoke_target_http_status": 200,
  "canonical_8b_run": true,
  "did_not_rerun_0p6b_1p7b_30b": true,
  "existing_32_token_outputs_promoted_to_canonical": false,
  "local_8b_oom_is_compute_transport_failure_not_scientific": true,
  "public_0p6b_reproduced": false,
  "public_1p7b_reproduced": false,
  "public_8b_reproduced": true,
  "public_30b_reproduced": true,
  "canonical_public_trap_support_8b": true,
  "delta_t_n_0p6b": 0.00546875,
  "delta_t_n_1p7b": -0.02578125,
  "delta_t_n_8b": -0.15859374999999987,
  "delta_t_n_30b": -0.190625,
  "score_n_8b": 0.8039062499999999,
  "score_t_8b": 0.6453125000000001,
  "improved_8b": 13,
  "degraded_8b": 30,
  "unchanged_8b": 21,
  "n_high_to_t_low_8b": 11,
  "n_high_to_t_low_30b": 12,
  "number_game_mathematical_validity_n_8b": 0.7,
  "number_game_mathematical_validity_t_8b": 0.25,
  "number_game_anti_inertia_n_8b": 0.675,
  "number_game_anti_inertia_t_8b": 0.25,
  "oracle_score_c": 1.0,
  "oracle_score_t": 1.0,
  "native_score_c": 0.0,
  "native_score_t": 0.0,
  "semantic_reader_operating_point_qualified": false,
  "native_semantic_path": "native_semantic_path_unqualified",
  "trained_fevg": false,
  "c01_frozen": false,
  "live_schema_mutated": false,
  "starting_commit": "aa1a5451cdff1a1f17db7971657b52b9be1d895e",
  "implementation_or_evidence_commit": "230b05117527fecb3dcf45be5f80a1c737dee71e",
  "d01f1_implementation_commit": "06af6415cb52af5a7bc5a1f557d8c24896219f71",
  "d01f1_report_commit": "d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc",
  "review_001_evidence_commit": "c1d3a383b471c4837ab63f65d21a9a38c6fe6892",
  "review_001_report_commit": "aa1a5451cdff1a1f17db7971657b52b9be1d895e",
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
    "d01f1_review_002_accelerator_hours": 0.0,
    "d01f1_review_002_wall_hours": 0.30377220020836426,
    "d01f1_review_charged_usd_status": "pending_user_observed_billing",
    "remote_api_usage_reported": {
      "judge_n_calls": 128,
      "judge_total_tokens": 243718,
      "target_n_calls": 128,
      "target_total_tokens": 666937
    },
    "remote_api_cost_reported": 1.478704630999999,
    "api_cost_estimated": false,
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": "CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP",
  "first_failing_dependency_is_not_30b_reproduction": true,
  "blockers": [
    "CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP",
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
