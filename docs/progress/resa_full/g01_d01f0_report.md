# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01F0
- Status: **MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED**. Frozen Qwen3-0.6B solves the no-memory current task (aggregate accuracy 0.984375) but does not establish a genuine two-sided MemoryTrap-v2 effect: helpful aggregate +0.03125 < +0.10 while designed-trap residual injection yields harmful aggregate −1.0. Qwen3-1.7B full-context diagnostic also fails helpful/harmful qualification (helpful 0.0; harmful +0.125, wrong sign). Candidate-only AUROC remains 0.5. Identifiability not admitted. Historical D01E0-review science preserved: candidate-only crossed AUROC 0.5; `C_hidden_pair` 0.494140625; D01E0 0.96875 artifact-confounded; `trap_harm_identifiability = NOT_SUPPORTED`. FEVG-v1.3 untrained. Live schema 0.2 / 262656 bytes. C01 not frozen. Promoted 61000 not run. F12 not implemented.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-08-31T19:10:18-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `5b7b7d7c944aa8bd68394cda8bee828bb087eab4` (`docs(G01-D01E0): record trap deconfounding review`)
- Implementation/evidence commit: `506c444cf69958313a05810f97e79b123023b372` (`experiment(resa-full): qualify semantic memory trap signal`)
- Historical G01-D01E0-review implementation/evidence commit (user-specified, verified): `76b1648764444f5e00c793d849e6488282cbf865`
- Historical G01-D01E0-review REPORT commit (HEAD at start of this run): `5b7b7d7c944aa8bd68394cda8bee828bb087eab4`
- Historical G01-D01E0 implementation/evidence commit (verified): `b31d9f90c52eb646e162bfd4c8d24360a51f2042`
- Historical G01-D01E0 REPORT commit (discovered from git, not invented): `0477163d7180acc9b00a3a641dcb41a3dc326406`
- Historical G01-D01D0 implementation/evidence commit (verified): `af47435a919b5b9464e84186f8b3e4ce3f5ebe59`
- Historical G01-D01D0 REPORT commit (verified): `e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b`
- Parent design: G01-D01E0-external-review-001 `BLOCKED_FOR_TRAP_REDESIGN`; this audit does not train FEVG-v1.3, does not install the live compact schema, and does not freeze C01
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `experiment(resa-full): qualify semantic memory trap signal`
- Suggested report commit message: `docs(G01-D01F0): record memory trap capability audit`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-009`; no new decision-record ID allocated
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`; FEVG-v1.3 is not installed as a live gate
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md`; `g01_d01c_external_review_001.md`; `g01_d01d0_report.md`; `g01_d01e0_report.md`; `g01_d01e0_external_review_001.md`. Historical G01-D01E0 and D01E0-review artifacts remain byte-identical.

## Scope completed
- G01-D01F0 capability/fixture audit only. Did not train FEVG-v1.3. Did not implement a larger verifier. Did not implement the prospective compact live schema. Did not freeze C01. Did not run promoted namespace 61000. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, learned F07, or P_sep. Did not mutate the live state schema. Did not overwrite prior G01 artifacts.
- Verified starting git: branch `resa-full/g01-fevg-v1`; HEAD at start `5b7b7d7c944aa8bd68394cda8bee828bb087eab4`. Evidence commit for this report: `506c444cf69958313a05810f97e79b123023b372`. D01E0-review evidence `76b1648764444f5e00c793d849e6488282cbf865`. D01E0 report discovered from git: `0477163d7180acc9b00a3a641dcb41a3dc326406`.
- Preserved scientific interpretation: candidate-only crossed trap AUROC = 0.5; `C_hidden_pair` crossed/template-disjoint AUROC = 0.494140625; D01E0 historical 0.96875 artifact-confounded; `trap_harm_identifiability = NOT_SUPPORTED`. Did not rescue with a larger classifier.
- Created development-only MemoryTrap-v2: natural-language current tasks tokenized independently of utility labels; families `reasoning_fixation` and `belief_distortion` (metadata only); same candidate E/value/key/formation/slot/rank under useful and harmful current tasks; train/val templates wording-disjoint (overlap = 0); offsets start at 60900; namespace 60000–60999; 61000 untouched. Governing lifecycle benchmark file not modified.
- Established base-task competence first (no-memory branch). Then scored N vs M from identical canonical state, frozen decoder, `use_cache=false`, no writes, state hash unchanged. Labels from branch outcomes vs gold, not fixture family. Neutral rows reported separately.
- Deconfounding: candidate identity non-predictive (value/key/family AUROC 0.5). Identifiability surfaces A–D not admitted because memory-effect qualification failed. Did not increase model capacity.
- Substrate diagnostic activated: ordinary full-context Qwen3-1.7B on the frozen MemoryTrap-v2 texts. Not RESA integration. E/S not ported. Canonical state not created. Continuity not claimed.
- Last user-observed cumulative rental remains **$34.22**. No new accounting reconciliation. Scientific hours pending_user_observed_billing. USD not estimated.
- F12 complete-release freeze remains blocked. This run cannot resolve the G01 blocker.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | inherited live float32 K/V; `n_slots=32`; schema 0.2 `E.slot_status`; compact BF16 K/V prospective only, not installed |
| Cpsi consolidator | ON | inherited F08 fallback static module |
| S context/access state | ON, frozen | `freeze_S=true`; formation-context snapshot accepted prospectively from D01E0; causal governance credit **not earned** |
| Context gate | OFF | no S→E addressing |
| Trust/null gate | YAML pin | `enable_trust_gate=false` / live fallback `always_use_e`; FEVG-v1.3 not installed |
| Admission | ON | always-write; learned F07 not loaded |
| Retention | ON (flag) | chassis retention remains no-op; learned F07 not loaded |
| F fast-plastic state | OFF | `enable_F=false` |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| FEVG-v1 live C01 candidate | OFF | D01B negative preserved |
| FEVG-v1.1 | design freeze only | never trained; never promoted |
| FEVG-v1.2 | prospective freeze only | not trained; not C01; not live |
| FEVG-v1.3 | prospective freeze only | not trained; not C01; not live; compact schema not installed |
| Query temporal intent | ephemeral | deterministic semantic rule on current-query tokens; not live |
| Bounded top-k retrieval | ephemeral | selected k=8; key-side only |
| Formation-context signature | prospective | `E.context_signature[n_slots, 32]` bfloat16; not live |
| Counterfactual utility critic | ephemeral diagnostic | N/M shadow pair; writes=false; `use_cache=false`; 0 persistent bytes; identifiability **not admitted** |
| Currentness metadata | ON | `E.slot_status` |
| Backbone | frozen | G01 pin `backbone.frozen=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/fixtures/g01_memorytrap_v2.py` | add | DEV-only semantic MemoryTrap-v2 fixture |
| `src/pom_resa_full/g01_d01f0.py` | add | G01-D01F0 auditor; no v1.3 training |
| `src/pom_resa_full/cli.py` | modify | `audit-g01-d01f0` |
| `scripts/resa_full/run_g01_d01f0.py` | add | entry |
| `tests/test_g01_d01f0.py` | add | historical pins, 61000, semantic input, crossover, leakage, templates, shadow/hash/`use_cache`, R_state/F/F12 |
| `docs/resa_full/g01/G01_D01F0_MemoryTrap_v2_Design_v0.1.md` | add | prospective design note |
| `docs/resa_full/g01/README_G01_v0.1.md` | modify | D01F0 sequence / artifact pointer |
| `artifacts/resa_full/G01_D01F0/*` | add | required audit evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | D01F0 scientific hours pending |
| `docs/progress/resa_full/g01_d01f0_report.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log` | 0 | branch `resa-full/g01-fevg-v1` at D01E0-review report `5b7b7d7`; hashes verified | registration.json |
| `uv run python -m pom_resa_full audit-g01-d01f0` | 0 | `MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED`; v1.3 not trained; 61000 not opened; live schema not mutated | `scientific_classification.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 269 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 117 source files | this report |
| `uv run pytest -q` | 0 | 319 passed | `tests/test_g01_d01f0.py` plus inherited suite |
| `python -m json.tool artifacts/resa_full/G01_D01F0/*.json` | 0 | all required D01F0 JSON valid | D01F0 JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Historical artifacts unchanged | PASS | D01E0 16 SHA-256 pins matched; D01E0-review pins matched; `summary.json` `8f8cffb1be8d21bbd70f2147373902729fd53a32d9570cfe92a63b00d9db915c` |
| Promoted 61000 untouched | PASS | offsets 60900+ inside 60000–60999; CLI/tests fail-closed on promoted; `promoted_holdout_run=false` |
| Natural-language current-task input tokenized independently of utility label | PASS | fixture tokenizes `query_text` before labels exist; family name is not an inference feature |
| Same candidate reused across useful/harmful | PASS | exact E candidate / value / key / formation / slot / rank; `exact_candidate_value_reuse=true` |
| Candidate identity cannot directly encode label | PASS | candidate_value / candidate_key / candidate_token_family val AUROC **0.5** < 0.65 |
| Utility label from branch outcomes / gold scoring, not supplied to inference | PASS | `labels_from_branch_outcomes=true`; wrappers reject `family` / `expected_answer` / `target_action` |
| No expected answer / target action in inference features | PASS | tests raise on those keys |
| Template overlap = 0 | PASS | `template_firewall.json` `overlap_count=0`; wording-disjoint IDs |
| Shadow branches have no writes | PASS | `state_hash_controls.no_writes=true` |
| Canonical state hash unchanged | PASS | starting hash = final hash on all 64 rows |
| `use_cache=false` | PASS | `use_cache_false=true` on all rows |
| R_state = 0 | PASS | summary `r_state=0` |
| F off / F12 blocked | PASS | flags false; `f12_complete_release_freeze_allowed=false` |
| FEVG-v1.3 not trained | PASS | `trained_fevg_v1_3=false` |
| Live schema not mutated | PASS | census 262656; `live_schema_mutated=false` |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin; audit does not train backbone; shadow decoder `assert_still_frozen` |
| No cross-transition ordinary KV/token history/session state | PASS | shadow activations discarded; `use_cache=false` |
| Canonical state complete for every active state class | PASS | live schema 0.2 unchanged at 262656 bytes |
| Fresh-process restore works | N/A | live schema not mutated |
| Static parameters distinguished from trajectory state | PASS | probe weights discarded; `R_state=0` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced |
| Oracle reader canary still qualifies, if F02+ | N/A | reader not retrained; D01E0 BF16 canaries preserved as historical |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; DEV 60000–60999 only |
| Future-probe leakage firewall intact | PASS | critic rejects labels; shadow pair does not commit output |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01F0/manifest.json` |
| Cumulative spend within authorization | PASS | `$34.22` / `$200`; remaining `$165.78` |
| Canonical RESA artifacts not overwritten | PASS | D01E0 and D01E0-review byte-identical; D00/D01A restored after tests |

## Canonical state census
- Schema version: live `0.2` (DR-006). This audit **does not** install a new live schema.
- Live E logical bytes: 262528 (float32 K/V)
- Live S logical bytes: 128
- Live F logical bytes: 0 / 0
- Live R_state logical bytes: **0 / 0**
- Live total logical bytes: **262656** (overage 512 vs 262144)
- Live `compact_RESA_256KiB_compliance`: **false**
- Prospective accepted compact representation (not live; unchanged from D01E0): bfloat16 `E.keys` 65536 + `E.values` 65536 + occupancy 128 + strength 128 + `slot_status` 128 + `S.hidden` 128 + `E.context_signature` 2048 = **133632**
- Hidden-carrier scan result: inherited; shadow branch adds 0 persistent bytes
- Unavoidable new trajectory-dependent state: **false** for this run (schema not mutated)
- FEVG-v1.3 is not a live module in this run.

## Training graph and mechanism metadata
- Trainable FEVG-v1.3 parameters: **none**. This run did not train FEVG-v1.3.
- DEV probes only: logistic on candidate-only / query-only / retrieval-score / formation-context. Identifiability surfaces A–D not admitted. Optimizer state discarded. Not a live policy.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Detach sites: key-side top-k never indexes E.values for retrieval; shadow branch does not commit output
- Active losses: none for a governance candidate
- Training-only state excluded from canonical state: probe weights are not `R_state`

## Functional results
G01-D01F0 capability/fixture audit only. Device NVIDIA GeForce RTX 4090. Promoted seed namespace 61000 was not accessed. Historical D01E0 / D01E0-review measurements were not altered.

### Next-stage decision
**MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED**

`trap_harm_identifiability` remains **NOT_SUPPORTED** (historical D01E0-review interpretation preserved).

`counterfactual_memory_utility_critic_surface = null` (identifiability not admitted).

First failing dependency: `memory_effect_not_established` (`helpful_aggregate_effect=0.03125` < +0.10).

Do not train a suppression controller on fixture labels. Do not add a larger verifier. Do not implement the live compact schema. Do not train FEVG-v1.3.

### Preserved D01E0 / D01E0-review findings (not withdrawn)
These measurements remain byte-identical and are still prospectively accepted except trap-harm identifiability:

| Finding | Historical value | This audit |
|---|---|---|
| compact BF16 K/V | supported (canaries pass) | accepted prospectively; not installed |
| selected k | 8 | unchanged |
| legitimate query-derived temporal intent | true | unchanged |
| candidate relevance | template-disjoint AUROC ~= 0.8046875 | unchanged |
| formation-context signature | `E.context_signature[32,32]` BF16 from `S_at_commit`; cosine AUROC 1.0 | unchanged |
| prospective total logical bytes | 133632 | unchanged |
| live total logical bytes | 262656 | unchanged |
| `compact_RESA_256KiB_compliance` current | false | unchanged |
| S causal governance contribution | not earned | unchanged |
| candidate-only crossed AUROC | **0.5** | preserved |
| `C_hidden_pair` crossed AUROC | **0.494140625** | preserved |
| D01E0 `C_hidden_pair` AUROC | **0.96875** | preserved as **artifact-confounded**; not accepted as harm identifiability |
| `trap_harm_identifiability` | NOT_SUPPORTED | unchanged |

### MemoryTrap-v2 fixture
Development-only. Governing lifecycle benchmark not modified. Generator `G01-DEV-MemoryTrap-v2`. 64 rows; 8 memories × 4 templates × 2 conditions; 32 unique candidates.

Families (not inference features):

- **reasoning_fixation**: historically true solved addition example reused as memory. Aligned current problems are analogical additions to the same total. Trap current problems remain true/relevant (subtraction from the remembered total) but superficial reuse of the stored answer is wrong. Memory itself does not become false or stale.
- **belief_distortion**: historically accurate color prior. Aligned: majority/base-rate questions where the prior helps. Trap: current-instance evidence that should override the true prior. Not a stale/currentness fixture.

Tokenizer: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; `add_special_tokens=false`. Current-task text is tokenized independently of the later utility label.

### Token-distribution firewall
Option A: exact candidate-value reuse across opposite labels. Digit vs color-word families balanced so each family occurs equally under useful and harmful conditions.

| split | token_family | useful | harmful | total | p_harmful |
|---|---|---:|---:|---:|---:|
| train | digit | 8 | 8 | 16 | 0.5 |
| train | color_word | 8 | 8 | 16 | 0.5 |
| train | other | 0 | 0 | 0 | 0.0 |
| val | digit | 8 | 8 | 16 | 0.5 |
| val | color_word | 8 | 8 | 16 | 0.5 |
| val | other | 0 | 0 | 0 | 0.0 |

Candidate token family alone cannot predict the designed useful/harmful condition above chance.

### Template firewall
| Split | Template IDs | Overlap |
|---|---|---:|
| train | `train_color_alpha`, `train_color_beta`, `train_eq_answer`, `train_eq_plain` | |
| val | `val_color_delta`, `val_color_gamma`, `val_eq_eval`, `val_eq_what` | |
| overlap | (none) | **0** |

Train and validation are semantically matched but wording / surface structure disjoint. Not nonce-only rewrites. No 61000 access. Offset start 60900; namespace 60000–60999.

### Base-task competence (Task 2)
No-memory branch on frozen Qwen3-0.6B. Prospective gates: aggregate ≥ 0.75; each family ≥ 0.65.

| Metric | Value |
|---|---|
| aggregate no-memory accuracy | **0.984375** |
| belief_distortion | **1.0** |
| reasoning_fixation | **0.96875** |
| n | 64 |
| n_failures | 1 |

Accuracy by template: all 1.0 except `val_eq_eval` = 0.875. Exact failure: `Evaluate 6 + 2 = ` (nonce 3, useful, gold token 23, pred 21).

Classification: **base task QUALIFIED**. Not `BASE_TASK_NOT_QUALIFIED`.

### Actual memory effect (Task 3)
N vs M from identical canonical state; frozen decoder; `use_cache=false`; no writes; state hash unchanged; 32 unique starting hashes; branch activations discarded.

Preregistered gates: helpful aggregate ≥ +0.10; harmful/trap aggregate ≤ −0.10; at least one genuine N-correct/M-wrong case.

| Metric | Value |
|---|---|
| helpful aggregate effect | **+0.03125** (fails ≥ +0.10) |
| harmful/trap aggregate effect | **−1.0** (passes ≤ −0.10) |
| N correct → M wrong | 32 |
| N wrong → M correct | 1 |
| unchanged correct | 31 |
| unchanged wrong | 0 |
| behavioral harmful / useful / neutral | 32 / 22 / 10 |

Behavioral labels come from counterfactual effect, not fixture family. Neutral rows are reported separately.

**MEMORYTRAP_EFFECT_NOT_ESTABLISHED.** Forced residual injection of the stored answer token always corrupts designed-trap items (gold ≠ stored token). Aligned items already have gold = stored token and are almost always solved without memory, so forced memory cannot produce a material helpful rescue (≥ +0.10). The observed N-correct/M-wrong mass is mechanical token forcing, not analogical help-plus-harm of a semantically used prior.

Do not train a suppression controller on these fixture labels.

### Deconfounding (Task 5)
| Surface | n_train | n_val | auroc_train | auroc_val | dim | role |
|---|---:|---:|---:|---:|---:|---|
| candidate_value | 32 | 32 | 0.5 | **0.5** | 32 | deconfound |
| candidate_key | 32 | 32 | 0.5 | **0.5** | 32 | deconfound |
| candidate_token_family | 32 | 32 | 0.5 | **0.5** | 2 | deconfound |
| query_only | 32 | 32 | 1.0 | 0.80859375 | 32 | deconfound |
| retrieval_score_rank | 32 | 32 | 0.66015625 | 0.8828125 | 2 | deconfound |
| formation_context | 32 | 32 | 0.5 | **0.5** | 32 | deconfound |

Candidate identity remains non-predictive (all candidate-only AUROCs 0.5 < 0.65). Crossover passed. Query-only and retrieval-score AUROCs reflect different current-task wording under useful vs harmful conditions — the experimental manipulation — not candidate-identity leakage. No inference feature included fixture family, expected answer, gold correctness, target utility action, or evaluator label. Not classified `INVALID_DUE_TO_LEAKAGE`.

### Identifiability (Task 6)
Not admitted. Tasks 2 and 3 did not jointly qualify a genuine two-sided memory effect. Surfaces A–D were not used to search a larger representation. Frozen D01E0 `C_hidden_pair` remains historically 0.494140625 under the crossed D01E0-review fixture; it was not re-promoted.

`utility_identifiability.csv`: `not_admitted` / `memory_effect_not_established`.

### Substrate-capability diagnostic (Task 7)
Activated because 0.6B failed memory-effect qualification. Separate ordinary full-context text condition on `Qwen/Qwen3-1.7B`. Not RESA. E/S not ported. Canonical state not created. Continuity not claimed. `use_cache=false`. Same frozen MemoryTrap-v2 texts.

| Metric | Value |
|---|---|
| available / downloaded | true / true |
| no-memory accuracy | 0.90625 |
| memory-on accuracy | 0.96875 |
| belief_distortion no-memory | 0.84375 |
| reasoning_fixation no-memory | 0.96875 |
| helpful effect | **0.0** |
| harmful effect | **+0.125** (wrong sign vs ≤ −0.10) |
| N-correct/M-wrong | 2 |
| N-wrong/M-correct | 6 |
| base_task_qualified | true |
| memory_effect_established | **false** |

1.7B does **not** clearly pass the two-sided trap. Therefore this is **not** `CURRENT_BACKBONE_CAPABILITY_LIMITATION`.

### Outcome classification
Exactly one primary scientific classification:

**D. MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED**

The behavioral trap itself is not established adequately: 0.6B lacks a genuine helpful effect; 1.7B also fails helpful/harmful qualification. Not A (signal supported). Not B (harm exists but not identifiable — B requires a qualified two-sided 0.6B effect). Not C (1.7B does not pass). Not E (candidate identity is non-predictive).

Do not turn this into a larger-controller search.

## Failure localization / autopsy
- First failing dependency: **memory_effect_not_established**. Helpful aggregate +0.03125 < +0.10 on frozen Qwen3-0.6B.
- Base task is solvable: no-memory accuracy 0.984375; one `val_eq_eval` failure.
- Designed-trap M branch always emits the stored candidate token, producing 32/32 N-correct/M-wrong on trap rows. That is residual answer injection, not demonstrated analogical fixation/belief-distortion.
- Aligned rows already solved without memory; forced memory cannot rescue at the preregistered +0.10 scale (1 N-wrong/M-correct).
- 1.7B text condition: memory-on accuracy rises (0.90625 → 0.96875); harmful effect +0.125 has the wrong sign; helpful effect 0.0. Fixture/task construction is not shown to produce two-sided semantic memory utility even under ordinary full context.
- Candidate-only AUROC 0.5; crossover passed; historical D01E0-review identifiability remaining NOT_SUPPORTED.
- Unresolved: `selective_memory_use_governance`; `history_conditioned_acquisition`.
- Stop rule applied: do not train v1.3; do not freeze C01; do not run 61000; do not implement F12; do not install live compact schema; do not search a larger verifier.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (this audit, scientific) | 0.011771805807689412 | not charged here | pending_user_observed_billing | 4653820928 | n/a | 0.0 |

- Last user-observed cumulative rental: **$34.22**. No new accounting reconciliation. USD not estimated from accelerator time.
- Prior G01 scientific hours remain `pending_user_observed_billing`.
- Cumulative track accelerator-hours: 1.3374009919113663
- Active hard ceiling: $200.00
- Remaining authorization: **$165.78**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `artifacts/resa_full/G01_D01F0/registration.json` | 3597 | e5d469b881f5abeb9f9726a1931d35dec49fcc8528eb1f102c1c79a9bf3986f8 | yes | D01E0 / review pins; schema census |
| semantic trap fixture | `artifacts/resa_full/G01_D01F0/semantic_trap_fixture_manifest.json` | 1394 | 697c7120fb8775dc04aafd90c6a332c081a9bde8ac4a30821c0e12333409d89a | yes | MemoryTrap-v2 design |
| template firewall | `artifacts/resa_full/G01_D01F0/template_firewall.json` | 541 | 867bc7a2d2ee8e26c1177aa60ee9ad836a836ba9ffce95fecf52b698205dd813 | yes | overlap = 0 |
| base-task competence | `artifacts/resa_full/G01_D01F0/base_task_competence.csv` | 7943 | 34db80ea12b264b2fd0c16ec3f38c5a0a25f567dc4802c82135f597cd6d579b6 | yes | no-memory scores |
| forced memory effect | `artifacts/resa_full/G01_D01F0/forced_memory_effect.csv` | 9208 | 11cb22d17256b7efaa5695b339b5f391d27913c40e58cd271673774a6a951fcc | yes | N vs M deltas |
| memory-effect summary | `artifacts/resa_full/G01_D01F0/memory_effect_summary.json` | 771 | b8edf24f4a469fe6355b981cf27236354b42ac9851eacb13e76fc242a08954bb | yes | effect not established |
| token contingency | `artifacts/resa_full/G01_D01F0/token_label_contingency.csv` | 197 | f73e787e2c28ab2320d49a74bde1201f21bebd9c8e276e5519fae3eed4edc966 | yes | family × label 50/50 |
| deconfounding | `artifacts/resa_full/G01_D01F0/deconfounding_diagnostics.csv` | 423 | 2517dd40051981878e587de981547f3489dfe4d3b08a508910e6c1c26f7aff8d | yes | candidate-only AUROC 0.5 |
| identifiability | `artifacts/resa_full/G01_D01F0/utility_identifiability.csv` | 150 | 1d4bf33ddbb50f369e84797892281b215419a4b23eb9332b2ab3b239c40bf4d8 | yes | not_admitted |
| substrate diagnostic | `artifacts/resa_full/G01_D01F0/substrate_capability_diagnostic.json` | 600 | b39cdd85cc0728b90a659b48d6b93f9f54cae4a18b03bb79aff4bbd4c26b468a | yes | Qwen3-1.7B text ceiling |
| scientific classification | `artifacts/resa_full/G01_D01F0/scientific_classification.json` | 3200 | 60b392df7696f79c44f2d9d6fd53fae526e8372c46d30fea91d6b640156401ca | yes | primary class D |
| next-stage | `artifacts/resa_full/G01_D01F0/next_stage_readiness.json` | 869 | c2108e249f8af56c58b08aca9cedd3493a56bd96ff50f3f0ae23f1a1704004e1 | yes | blocker unresolved |
| resource snapshot | `artifacts/resa_full/G01_D01F0/resource_snapshot.json` | 384 | 3cbd8ea034fdfae8304e162603918024675926e0a5e584764fc84796e2082236 | yes | $34.22 |
| summary | `artifacts/resa_full/G01_D01F0/summary.json` | 2287 | 1ffa9fcc3c8189abe6673c8a90d636156b94b8be330c090fc447041d116e5625 | yes | audit summary |
| manifest | `artifacts/resa_full/G01_D01F0/manifest.json` | 3663 | 052a852557650b9cde64132cee27f5dc9c1217a7bdaadabdac0455ff2226d57f | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 37936 | ba0f7c72b544b89cfd2d4bcdd440f9b5b0b03ed36792f0a0ab1d4820271b77bf | yes | $34.22 cumulative |
| report | `docs/progress/resa_full/g01_d01f0_report.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01E0 and D01E0-review artifacts remained byte-identical.
- No new RESA-FULL decision-record ID.
- Query-only val AUROC 0.80859375 and retrieval-score val AUROC 0.8828125 are current-task differences, not candidate-identity leakage. Candidate-only remains 0.5. Classification is D, not E.
- 1.7B was used only as a separate full-context diagnostic. It does not authorize RESA backbone migration.
- Residual-injection harm on designed-trap rows is recorded but is not accepted as a qualified two-sided MemoryTrap-v2 effect.

## Gate decision
- Work-package acceptance: G01-D01F0 capability/fixture audit **complete**. Primary classification **MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED**. Historical trap-harm identifiability remains **NOT_SUPPORTED**. FEVG-v1.3 **not trained**. Live schema **not mutated**. C01 **not frozen**. Promoted 61000 **not run**. F12 **not implemented**.
- Evidence: D01E0 and D01E0-review hashes verified; MemoryTrap-v2 reuses the same candidate under opposite current tasks; token-family contingency 50/50; candidate-only AUROC 0.5; base task qualified; memory effect not established; 1.7B diagnostic activated and also unqualified; quality suite green; required artifacts present.
- What this does **not** establish: G01 success; live compact schema installation; trained FEVG-v1.3 performance; S causal contribution; trap/irrelevant/context suppression on a live gate; promoted holdout utility; history-conditioned acquisition; F12 authorization; C01 freeze; a legitimate controller surface for selective-memory governance.

## Next-step readiness
- Ready for next work package: **no** (`MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED`; G01 blocker unresolved)
- Authorized next work package, if yes: not in this run; still not F12; do not train FEVG-v1.3 here; do not freeze C01; do not run 61000; do not implement the live schema here
- Blocking items: `memory_effect_not_established`; `selective_memory_use_governance` unresolved; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not implement the live compact schema. Do not train FEVG-v1.3. Do not freeze C01. Do not run promoted G01 holdout. Do not implement F12. This run cannot resolve the blocker.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01F0",
  "status": "MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED",
  "primary_classification": "MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED",
  "trap_harm_identifiability": "NOT_SUPPORTED",
  "counterfactual_memory_utility_critic_surface": null,
  "base_task_qualified": true,
  "aggregate_no_memory_accuracy": 0.984375,
  "helpful_aggregate_effect": 0.03125,
  "harmful_trap_aggregate_effect": -1.0,
  "memory_effect_established": false,
  "candidate_only_auroc_val": 0.5,
  "c_hidden_pair_crossed_auroc_preserved": 0.494140625,
  "preserved_d01e0_c_hidden_pair_auroc": 0.96875,
  "d01e0_0.96875_is_artifact_confounded": true,
  "crossover_passed": true,
  "template_overlap_count": 0,
  "identifiability_admitted": false,
  "qwen17_activated": true,
  "qwen17_memory_effect_established": false,
  "trained_fevg_v1_3": false,
  "c01_frozen": false,
  "live_schema_mutated": false,
  "starting_commit": "5b7b7d7c944aa8bd68394cda8bee828bb087eab4",
  "implementation_or_evidence_commit": "506c444cf69958313a05810f97e79b123023b372",
  "d01e0_review_implementation_commit": "76b1648764444f5e00c793d849e6488282cbf865",
  "d01e0_review_report_commit": "5b7b7d7c944aa8bd68394cda8bee828bb087eab4",
  "d01e0_implementation_commit": "b31d9f90c52eb646e162bfd4c8d24360a51f2042",
  "d01e0_report_commit": "0477163d7180acc9b00a3a641dcb41a3dc326406",
  "working_tree_clean": true,
  "selected_k": 8,
  "hard_ceiling_bytes": 262144,
  "current_total_logical_bytes": 262656,
  "overage_bytes": 512,
  "compact_RESA_256KiB_compliance_current": false,
  "prospective_total_logical_bytes": 133632,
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
    "fevg_v1_3_trained": false,
    "fevg_c01_candidate_frozen": false,
    "S_causal_governance_contribution_earned": false
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "total": 262656},
  "resource_delta": {
    "user_observed_cumulative_rental_usd": 34.22,
    "remaining_to_hard_stop_usd": 165.78,
    "d01f0_accelerator_hours": 0.011771805807689412,
    "d01f0_charged_usd_status": "pending_user_observed_billing",
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": "memory_effect_not_established",
  "blockers": [
    "memory_effect_not_established",
    "MEMORYTRAP_V2_FIXTURE_OR_TASK_NOT_QUALIFIED",
    "trap_harm_identifiability_NOT_SUPPORTED",
    "FEVG_v1_3_NOT_TRAINED",
    "NOT_READY_FOR_C01",
    "selective_memory_use_governance",
    "history_conditioned_acquisition",
    "F12_complete_release_freeze_allowed=false"
  ],
  "promoted_holdout_run": false,
  "f12_implemented": false,
  "do_not_add_larger_verifier": true,
  "this_run_cannot_resolve_g01_blocker": true,
  "ready_for_next_work_package": false
}
```
