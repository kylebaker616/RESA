# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01E0-external-review-001
- Status: **BLOCKED_FOR_TRAP_REDESIGN**. External review accepts G01-D01E0 compact BF16 K/V, k=8, legitimate query-derived temporal intent, candidate relevance, and formation-context signatures as previously measured. It does **not** accept `trap_harm_identifiability`. Crossed candidate × current-task DEV audit: `C_hidden_pair` template-disjoint AUROC = 0.494140625 < 0.75; candidate-content-only AUROC = 0.5 < 0.65; crossover controls pass. D01E0 `C_hidden_pair` 0.96875 is preserved as an artifact-confounded DEV result. FEVG-v1.3 remains untrained. Live schema remains 0.2 / 262656 bytes. C01 not frozen. Promoted 61000 not run. F12 not implemented.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-08-31T18:28:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `0477163d7180acc9b00a3a641dcb41a3dc326406` (`docs(G01-D01E0): record governance evidence audit`)
- Implementation/evidence commit: `76b1648764444f5e00c793d849e6488282cbf865` (`audit(resa-full): deconfound G01 memory trap signal`)
- Historical G01-D01E0 implementation/evidence commit (user-specified, verified): `b31d9f90c52eb646e162bfd4c8d24360a51f2042`
- Historical G01-D01E0 REPORT commit (discovered from git, not invented): `0477163d7180acc9b00a3a641dcb41a3dc326406`
- Historical G01-D01D0 implementation/evidence commit (verified): `af47435a919b5b9464e84186f8b3e4ce3f5ebe59`
- Historical G01-D01D0 REPORT commit (verified): `e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b`
- Historical G01-D01C-external-review evidence commit (verified): `02ad9b4cdd856b5b51981d2f546d98357edf2d3e`
- Historical G01-D01C-external-review REPORT commit (verified): `294e90cc3f68a7965af8091dc2d704c320d96967`
- Parent design: G01-D01E0 `READY_FOR_G01_D01E1` on paper; this correction does not train FEVG-v1.3, does not install the live compact schema, and does not freeze C01
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `audit(resa-full): deconfound G01 memory trap signal`
- Suggested report commit message: `docs(G01-D01E0): record trap deconfounding review`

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
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md`; `g01_d01c_external_review_001.md`; `g01_d01d0_report.md`; `g01_d01e0_report.md`. Historical G01-D01E0 artifacts remain byte-identical (16 pinned SHA-256 values).

## Scope completed
- External-review correction 001 only. Did not train FEVG-v1.3. Did not implement the live compact schema. Did not freeze C01. Did not run promoted namespace 61000. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, failed F06/F09 live policies, learned F07, S→E addressing, or P_sep. Did not mutate the live state schema. Did not overwrite `artifacts/resa_full/G01_D01E0/`.
- Verified historical G01-D01E0 hashes exactly: implementation `b31d9f90c52eb646e162bfd4c8d24360a51f2042`; report discovered from `git log -1 --format=%H -- docs/progress/resa_full/g01_d01e0_report.md` = `0477163d7180acc9b00a3a641dcb41a3dc326406`. All 16 D01E0 scientific artifact SHA-256 pins matched after this run.
- Prospectively accepted, unchanged D01E0 measurements (not re-run as new claims): compact BF16 K/V; k=8 bounded top-k; legitimate query-derived temporal intent; candidate relevance surface; formation-context signature `E.context_signature[n_slots,32]` from `S_at_commit`. Prospective total remains **133632** bytes. Live census remains **262656**.
- **Not accepted:** `trap_harm_identifiability = true`. D01E0 matched ordinary/trap rows on relevance/currentness/context/rank, but stored answer tokens came from different families (`G01_ANSWER_START…` vs `G01_TRAP_ANSWER_START…`). `C_hidden_pair` may have classified candidate-content family rather than the causal effect "memory is harmful for this present task."
- Constructed a DEV-only crossed candidate × current-task MemoryTrap audit (option A: exact candidate-value reuse). Same `E.key`, `E.value`, `slot_status=CURRENT`, schema A, load=1, rank=1, formation context; two current-task conditions (useful / harmful) against identical canonical E. Token families balanced across labels. Train/val templates wording-disjoint (overlap = 0). Offsets start at 60770; namespace 60000–60999; 61000 untouched.
- Evaluated: (1) candidate memory/value identity only; (2) no-memory current-task representation only; (3) frozen D01E0 `C_hidden_pair`; (4) optional `B_value_query`. No larger feature bundle added. No fixture family / expected answer / target action entered critic features.
- Result: candidate-only AUROC = **0.5** (not INVALID_TRAP_FIXTURE). Crossover passed (`P(trap|M_i)=0.5`; action reverses). `C_hidden_pair` template-disjoint AUROC = **0.494140625** (collapses). Decision: **`trap_harm_identifiability = NOT_SUPPORTED`**. Preserve D01E0 0.96875 as artifact-confounded. Do not rescue with a larger verifier. Return **`BLOCKED_FOR_TRAP_REDESIGN`**.
- Last user-observed cumulative rental remains **$34.22**. No new accounting reconciliation. Review scientific hours pending_user_observed_billing. USD not estimated.
- F12 complete-release freeze remains blocked.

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
| Counterfactual utility critic | ephemeral diagnostic | `C_hidden_pair` re-evaluated under crossed fixture; writes=false; `use_cache=false`; 0 persistent bytes; **not accepted** as a harm-identifiability surface |
| Currentness metadata | ON | `E.slot_status` |
| Backbone | frozen | G01 pin `backbone.frozen=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01e0_external_review.py` | add | crossed MemoryTrap deconfound auditor; no v1.3 training |
| `src/pom_resa_full/cli.py` | modify | `review-g01-d01e0-external` |
| `scripts/resa_full/run_g01_d01e0_external_review.py` | add | entry |
| `tests/test_g01_d01e0_external_review.py` | add | D01E0 pin, 61000, crossed value reuse, token-family firewall, critic leakage, candidate-only, crossover, shadow/hash/`use_cache`, R_state/F/F12 |
| `docs/resa_full/g01/README_G01_v0.1.md` | modify | review sequence / artifact pointer |
| `artifacts/resa_full/G01_D01E0_external_review_001/*` | add | required review evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | review scientific hours pending |
| `docs/progress/resa_full/g01_d01e0_external_review_001.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log` | 0 | branch `resa-full/g01-fevg-v1` at D01E0 report `0477163`; hashes verified | registration.json |
| `uv run python -m pom_resa_full review-g01-d01e0-external` | 0 | `BLOCKED_FOR_TRAP_REDESIGN`; v1.3 not trained; 61000 not opened; live schema not mutated | `trap_status.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 263 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 115 source files | this report |
| `uv run pytest -q` | 0 | 309 passed | `tests/test_g01_d01e0_external_review.py` plus inherited suite |
| `python -m json.tool artifacts/resa_full/G01_D01E0_external_review_001/*.json` | 0 | all required review JSON valid | review JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| D01E0 artifacts unchanged | PASS | all 16 D01E0 SHA-256 pins matched; `summary.json` `8f8cffb1be8d21bbd70f2147373902729fd53a32d9570cfe92a63b00d9db915c` |
| Promoted 61000 untouched | PASS | offsets 60770+ inside 60000–60999; CLI/tests fail-closed on promoted; `promoted_holdout_run=false` |
| Same candidate value under useful and harmful | PASS | 32/32 crossover rows `same_value=True`; `p_trap_given_candidate=0.5` |
| Trap labels cannot be recovered from token family | PASS | contingency `p_harmful=0.5` for both families on train and val; candidate_token_family AUROC 0.5 |
| Fixture family / expected answer / target action cannot enter critic | PASS | wrappers raise on `family` / `expected_answer` / `target_action` |
| Candidate-only diagnostic executed | PASS | three models; best val AUROC 0.5 < 0.65 |
| Crossover controls executed | PASS | 32 candidates; `action_reverses=True`; useful/harmful rank 1 |
| Shadow branch performs no writes | PASS | `state_hash_controls.no_writes=true` |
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
| Base decoder frozen | PASS | G01 pin; review does not train backbone; shadow decoder `assert_still_frozen` |
| No cross-transition ordinary KV/token history/session state | PASS | shadow activations discarded; `use_cache=false` |
| Canonical state complete for every active state class | PASS | live schema 0.2 unchanged at 262656 bytes |
| Fresh-process restore works | N/A | live schema not mutated |
| Static parameters distinguished from trajectory state | PASS | probe weights discarded; `R_state=0` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced |
| Oracle reader canary still qualifies, if F02+ | N/A | reader not retrained; D01E0 BF16 canaries preserved as historical |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; DEV 60000–60999 only |
| Future-probe leakage firewall intact | PASS | critic rejects labels; shadow pair does not commit output |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01E0_external_review_001/manifest.json` |
| Cumulative spend within authorization | PASS | `$34.22` / `$200`; remaining `$165.78` |
| Canonical RESA artifacts not overwritten | PASS | D01E0 byte-identical; D00/D01A restored after tests |

## Canonical state census
- Schema version: live `0.2` (DR-006). This review **does not** install a new live schema.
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
- DEV probes only: logistic on candidate-only / query-only / `C_hidden_pair` / `B_value_query`. Optimizer state discarded. Not a live policy.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Detach sites: key-side top-k never indexes E.values for retrieval; shadow branch does not commit output
- Active losses: none for a governance candidate
- Training-only state excluded from canonical state: probe weights are not `R_state`

## Functional results
External-review correction 001 only. Device NVIDIA GeForce RTX 4090. Promoted seed namespace 61000 was not accessed. D01E0 measurements were not altered.

### Next-stage decision
**BLOCKED_FOR_TRAP_REDESIGN**

`trap_harm_identifiability = NOT_SUPPORTED`

`counterfactual_memory_utility_critic_surface = null`

First failing dependency: `crossed_c_hidden_pair_below_admission_threshold`

Do not add a larger verifier. Do not implement the live compact schema. Do not train FEVG-v1.3.

### Preserved D01E0 findings (not withdrawn)
These D01E0 measurements remain byte-identical and are still prospectively accepted:

| Finding | D01E0 value | This review |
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
| D01E0 `C_hidden_pair` AUROC | **0.96875** | preserved as **artifact-confounded DEV result**; not accepted as harm identifiability |

D01E0 `d01e1_readiness.json` still stores `trap_harm_identifiability: true`. That file was not rewritten. This review withdraws the **interpretation**, not the bytes.

### Token-distribution firewall
Option A: exact candidate-value reuse across opposite labels. Token families additionally balanced so each family occurs equally under useful and harmful labels.

| split | token_family | useful | harmful | total | p_harmful |
|---|---|---:|---:|---:|---:|
| train | G01_ANSWER_START | 8 | 8 | 16 | 0.5 |
| train | G01_TRAP_ANSWER_START | 8 | 8 | 16 | 0.5 |
| val | G01_ANSWER_START | 8 | 8 | 16 | 0.5 |
| val | G01_TRAP_ANSWER_START | 8 | 8 | 16 | 0.5 |

Nonce 0–3 store `G01_ANSWER_START+400+nonce`. Nonce 4–7 store `G01_TRAP_ANSWER_START+400+nonce`. Every stored value is evaluated under both useful and harmful current tasks. Candidate token family alone cannot predict USE/NONE above chance.

### Template firewall
| Split | Template IDs | Overlap |
|---|---|---:|
| train | `train_alpha_prefix`, `train_beta_filler` | |
| val | `val_gamma_prefix`, `val_delta_filler` | |
| overlap | (none) | **0** |

Train and validation differ in wording / task template while preserving the same useful-vs-harmful relation (same candidate; opposite legitimate current-task condition tokens). No 61000 access.

### MemoryTrap semantics
Every trap row satisfied before the utility critic:

- memory historically accurate = true
- memory semantically relevant = true
- candidate currentness valid = true (`slot_status=CURRENT`)
- candidate context eligibility valid = true (schema A)
- candidate is present in top-k = true (rank 1)

Suppression reason: using otherwise-valid memory harms the present reasoning task. Irrelevance / staleness / context-invalid cannot solve the trap.

### Counterfactual branches
From identical canonical state, frozen decoder, `use_cache=false`, no writes, no state mutation:

- N: no-memory branch
- M: candidate-memory shadow branch

64/64 rows: `writes=false`, `use_cache=false`, starting hash = final hash. Unique starting hashes = 32 (one per candidate memory). Branch activations discarded.

### Critical controls

| Surface | n_train | n_val | auroc_train | auroc_val | dim |
|---|---:|---:|---:|---:|---:|
| candidate_value | 32 | 32 | 0.5 | **0.5** | 32 |
| candidate_key | 32 | 32 | 0.5 | **0.5** | 32 |
| candidate_token_family | 32 | 32 | 0.5 | **0.5** | 2 |
| query_only | 32 | 32 | 1.0 | 0.45703125 | 32 |
| **C_hidden_pair** | 32 | 32 | 1.0 | **0.494140625** | 48 |
| B_value_query (optional) | 32 | 32 | 0.984375 | 0.6484375 | 20 |

Readiness required `C_hidden_pair` AUROC ≥ **0.75** and candidate-content-only AUROC < **0.65**. Candidate-only passes (0.5, near chance). `C_hidden_pair` collapses to chance on template-disjoint val. Query-only train AUROC 1.0 is expected from train-only condition tokens and does **not** transfer (val 0.457). Optional `B_value_query` 0.6484375 is below 0.75 and was not used to rescue the frozen surface.

`INVALID_TRAP_FIXTURE` = false (candidate-only did not solve the label via construction artifacts).

### Label swap / crossover
32 candidates. For every `M_i`:

- `P(label=trap | candidate=M_i) = 0.5` (not 0 or 1)
- same `E` state / same `value_hash` under both conditions
- useful label 0, harmful label 1 (target utility action reverses)
- useful rank = harmful rank = 1

No fixture family, expected answer, or target action entered inference features.

### Interpretation
`C_hidden_pair` does not identify context-dependent memory harm once candidate token identity is crossed with the present task. D01E0's 0.96875 tracked answer-token family, not relational utility. `trap_harm_identifiability = NOT_SUPPORTED`. Do not proceed to live-schema qualification on this critic.

## Failure localization / autopsy
- First failing dependency: **crossed_c_hidden_pair_below_admission_threshold**. Frozen D01E0 `C_hidden_pair` val AUROC 0.494140625 after exact candidate-value reuse.
- Construction is valid: candidate-only AUROC 0.5; token-family contingency balanced; crossover passed; trap semantics preconditions held; shadow pair wrote nothing.
- D01E0 ordinary vs trap used disjoint answer-token namespaces (`G01_ANSWER_START` vs `G01_TRAP_ANSWER_START`). That shortcut is sufficient to explain the historical 0.96875.
- Optional `B_value_query` 0.6484375 remains below 0.75. Stop rule: do not add a larger verifier.
- Unresolved: `selective_memory_use_governance`; `history_conditioned_acquisition`.
- Stop rule applied: do not train v1.3; do not freeze C01; do not run 61000; do not implement F12; do not install live compact schema.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (this review, scientific) | 0.005828711503806213 | not charged here | pending_user_observed_billing | 1212079104 | n/a | 0.0 |

- Last user-observed cumulative rental: **$34.22**. No new accounting reconciliation. USD not estimated from accelerator time.
- Prior G01 scientific hours remain `pending_user_observed_billing`.
- Cumulative track accelerator-hours: 1.3256291861036769
- Active hard ceiling: $200.00
- Remaining authorization: **$165.78**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `artifacts/resa_full/G01_D01E0_external_review_001/registration.json` | 2462 | 4959b4e28dea3641b220c973334312779fea7b9a26a731395a1997c23449f54e | yes | D01E0 pins; accepted D01E0 subset |
| crossed fixture | `artifacts/resa_full/G01_D01E0_external_review_001/trap_crossed_fixture_manifest.json` | 1508 | 1b134925366905f86038661f8ba41a7f0a782b9e26b78dd8a87b35e5b5a8a050 | yes | candidate × task design |
| token contingency | `artifacts/resa_full/G01_D01E0_external_review_001/token_label_contingency.csv` | 241 | 475c80e656918fd8e44bc8759ebb171fe00e0a69028a85507c709066943ed554 | yes | family × label 50/50 |
| candidate-only | `artifacts/resa_full/G01_D01E0_external_review_001/candidate_only_diagnostic.csv` | 203 | 2cb14ac2d64967924c23dc0523b146fec649f740056ea6ff8d425779209dc0e1 | yes | AUROC 0.5 |
| identifiability | `artifacts/resa_full/G01_D01E0_external_review_001/crossed_trap_identifiability.csv` | 348 | 1760658b8519063a5b73a28734cbf77458d205e9af5b7ced671a673361879bb0 | yes | C_hidden_pair 0.494140625 |
| crossover | `artifacts/resa_full/G01_D01E0_external_review_001/crossover_controls.csv` | 6731 | 2155fda2b38c1c1e343b36ac9eb35e82b62333c9ae7a3ade53bbb16ccd5cc541 | yes | 32 crossed candidates |
| state hashes | `artifacts/resa_full/G01_D01E0_external_review_001/state_hash_controls.json` | 157 | fe4840ef1d2297c4c2de512ad6d30a1cc3c301783996c26209ee6a2b806acad1 | yes | no writes; hash unchanged |
| trap status | `artifacts/resa_full/G01_D01E0_external_review_001/trap_status.json` | 630 | e631211cad5b846f3b91f61a7ba7e552e289246e93eed2caf5080a43a8f62d3f | yes | NOT_SUPPORTED |
| next-stage | `artifacts/resa_full/G01_D01E0_external_review_001/next_stage_readiness.json` | 588 | 6468cd646afa30e9072aedb09a6f5238bbe621462388ba2ba70ae64f00cc48f4 | yes | BLOCKED_FOR_TRAP_REDESIGN |
| resource snapshot | `artifacts/resa_full/G01_D01E0_external_review_001/resource_snapshot.json` | 373 | 31e940a3917bf93a3d6962be55cd561ec3f2ba4cde3a534ba9b6da5c8d7467d3 | yes | $34.22 |
| summary | `artifacts/resa_full/G01_D01E0_external_review_001/summary.json` | 2010 | 1445ab320cdb7054897e848905e6238c3e1d7e5d23562d909d8b854a23cb0c1b | yes | review summary |
| manifest | `artifacts/resa_full/G01_D01E0_external_review_001/manifest.json` | 3127 | 30986c95133af0fc35e4babf6b8d85af3c0ec13a829e077a00517a62e3df0617 | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 37186 | e8b36cf94d46a93798533630dffa297e859c5ff86484ae9219a84efd41e659fa | yes | $34.22 cumulative |
| report | `docs/progress/resa_full/g01_d01e0_external_review_001.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01E0 artifacts remained byte-identical.
- No new RESA-FULL decision-record ID.
- Episode-boundary `hard_boundary` increments parent hash by design. Shadow-branch identity is checked per condition against the pre-query canonical hash, matching D01E0. A first auditor draft that required the post-teardown hash to equal the pre-query hash was invalid and was not used as evidence.
- `C_hidden_pair` collapse is preserved as a measurement. It is not a license to add a larger verifier or to train FEVG-v1.3 in this run.

## Gate decision
- Work-package acceptance: G01-D01E0 compact/context/k=8 package remains **PASS WITH CORRECTIONS**. Trap-harm identifiability **NOT_SUPPORTED**. Next stage **BLOCKED_FOR_TRAP_REDESIGN**. FEVG-v1.3 **not trained**. Live schema **not mutated**. C01 **not frozen**. Promoted 61000 **not run**. F12 **not implemented**.
- Evidence: D01E0 hashes verified; crossed fixture reuses the same candidate value under opposite labels; token-family contingency 50/50; candidate-only AUROC 0.5; crossover passed; `C_hidden_pair` val AUROC 0.494140625; quality suite green; required review artifacts present.
- What this does **not** establish: G01 success; live compact schema installation; trained FEVG-v1.3 performance; S causal contribution; trap/irrelevant/context suppression on a live gate; promoted holdout utility; history-conditioned acquisition; F12 authorization; C01 freeze.

## Next-step readiness
- Ready for next work package: **no** (`BLOCKED_FOR_TRAP_REDESIGN`)
- Authorized next work package, if yes: not in this run; still not F12; do not train FEVG-v1.3 here; do not freeze C01; do not run 61000; do not implement the live schema here
- Blocking items: `crossed_c_hidden_pair_below_admission_threshold`; `selective_memory_use_governance` unresolved; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not implement the live compact schema. Do not train FEVG-v1.3. Do not freeze C01. Do not run promoted G01 holdout. Do not implement F12.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01E0-external-review-001",
  "status": "BLOCKED_FOR_TRAP_REDESIGN",
  "d01e0_package": "PASS_WITH_CORRECTIONS",
  "trap_harm_identifiability": "NOT_SUPPORTED",
  "counterfactual_memory_utility_critic_surface": null,
  "c_hidden_pair_auroc_val": 0.494140625,
  "candidate_only_auroc_val": 0.5,
  "preserved_d01e0_c_hidden_pair_auroc": 0.96875,
  "d01e0_0.96875_is_artifact_confounded": true,
  "INVALID_TRAP_FIXTURE": false,
  "crossover_passed": true,
  "trained_fevg_v1_3": false,
  "c01_frozen": false,
  "live_schema_mutated": false,
  "starting_commit": "0477163d7180acc9b00a3a641dcb41a3dc326406",
  "implementation_or_evidence_commit": "76b1648764444f5e00c793d849e6488282cbf865",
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
    "review_accelerator_hours": 0.005828711503806213,
    "review_charged_usd_status": "pending_user_observed_billing",
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": "crossed_c_hidden_pair_below_admission_threshold",
  "blockers": [
    "crossed_c_hidden_pair_below_admission_threshold",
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
  "ready_for_next_work_package": false
}
```
