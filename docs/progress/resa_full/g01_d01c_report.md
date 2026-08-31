# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01C
- Status: PASS (DEV autopsy / prospective FEVG-v1.1 design freeze). FEVG-v1.1 **not trained**. C01 **not frozen**. Promoted 61000 **not run**.
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-31T15:26:51-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `6f2df5dc5d0e514b2699a2a1759343f3816eda31` (`docs(G01-D01B): record FEVG development`)
- Implementation/evidence commit: `9232f5593ab3f1a2979e2e9326e6f3fb9d395744` (`design(resa-full): revise G01 governance from DEV autopsy`)
- D01B implementation commit (preserved): `2730f8df71c7f068789df9499b4783dd6417e4ec`
- D01B report commit (preserved): `6f2df5dc5d0e514b2699a2a1759343f3816eda31`
- Parent design: G01-D00 PASS; G01-D01A PASS; G01-D01B implementation PASS / DEV candidate NOT READY FOR C01
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `design(resa-full): revise G01 governance from DEV autopsy`
- Suggested report commit message: `docs(G01-D01C): record FEVG v1.1 design`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-006`; newly allocated `DR-2026-08-31-RESA-FULL-007` SHA-256 `ededdf50bc599de511fae929f0563305e96e54072016d63cd490e9435ee9e450`
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `docs/progress/resa_full/g01_d01a_report.md`; `docs/progress/resa_full/g01_d01b_report.md`. D01B was not amended or rewritten.

## Scope completed
- Preserved the G01-D01B negative DEV result. FEVG-v1 remains the unsuccessful DEV candidate: ordinary 1.0; trap/irrelevant/context-invalid 0.0; stale 1.0; historical-query 0.0; 48/16 E/NONE; selected=false; C01 readiness=false. Promoted seed namespace 61000 was not accessed.
- Added exactly one `accounting_reconciliation` of `$18.62` / `0` accelerator hours so user-observed cumulative rental is `$34.22`. This allocation interval is not assigned to D01A or D01B scientific execution. D01B scientific `0.011006405035861665` h remains `pending_user_observed_billing`. Hard stop `$200.00`; remaining `$165.78`.
- Ran a DEV-only feature-sufficiency autopsy inside `60000-60999` (768 episodes; 64 train + 32 val per family; max offset 60795). Did not generate promoted examples. Did not train FEVG-v1.1.
- Classified D01B learned-head failures from grouped DEV probes rather than by enlarging the MLP.
- Froze prospective FEVG-v1.1: top-1 relevance rule; query-conditioned currentness; S-earned context claim; memory-free demand/harm logistic; conservative veto fusion; `R_state=0`; `v_summary` not registered.
- Allocated DR-007 after inspecting existing identifiers (next after DR-006). Record states that D01B DEV evidence informed the redesign and that G01 promoted 61000 remains untouched, so v1.1 remains eligible for prospective qualification after a new candidate freeze.
- Froze historical-query utility ≥ 0.75 before any 61000 look. Q01 ordinary/trap/irrelevant/stale/context minima unchanged.
- F, failed F06/F09 live policies, learned F07, S→E addressing, P_sep, F12, and history-conditioned acquisition repair were not activated.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | inherited; `n_slots=32`; schema 0.2 `E.slot_status` |
| Cpsi consolidator | ON | inherited F08 fallback static module |
| S context/access state | ON, frozen | `freeze_S=true`; D01C earns S for the v1.1 *context claim* only |
| Context gate | OFF | no S→E addressing |
| Trust/null gate | YAML pin | `enable_trust_gate=false` / live fallback `always_use_e`; FEVG-v1.1 not installed as live policy |
| Admission | ON | always-write; learned F07 not loaded |
| Retention | ON (flag) | chassis retention remains no-op; learned F07 not loaded |
| F fast-plastic state | OFF | `enable_F=false` |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| FEVG-v1 live C01 candidate | OFF | D01B negative; not reinterpreted |
| FEVG-v1.1 | design freeze only | not trained; not C01; not promoted |
| Query temporal intent | prospective ephemeral | not trajectory state |
| Detached `v_summary` | OFF | not earned on grouped DEV |
| Currentness metadata | ON | `E.slot_status`; v1.1 relation is query-conditioned |
| Backbone | frozen | G01 pin `backbone.frozen=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01c.py` | add | DEV-only autopsy runner; accounting; design freeze writer |
| `src/pom_resa_full/memory/fevg_v1_1_design.py` | add | prospective query-conditioned currentness and detached `v_summary` primitives; not a live policy |
| `src/pom_resa_full/fixtures/g01.py` | modify | expanded DEV split 64/32 per family; fail-closed 61000 guard; D01B 0–7 unchanged |
| `src/pom_resa_full/cli.py` | modify | `autopsy-g01-d01c` (no `--promoted`) |
| `scripts/resa_full/run_g01_d01c.py` | add | D01C entry |
| `tests/test_g01_d01c.py` | add | 61000 firewall, D01B pin, billing, temporal, value-summary, F/F12 |
| `tests/test_f11_correction.py` | modify | live ledger pin `$34.22` / remaining `$165.78` |
| `tests/test_g01_d00.py` | modify | branch-point pin is merge-base, not `git log -5` |
| `docs/resa_full/DR-2026-08-31-RESA-FULL-007_G01_FEVG_v1_1_Governance_Surface.md` | add | amended governance feature surface |
| `docs/resa_full/g01/G01_D01C_Design_Freeze_v0.1.md` | add | prospective v1.1 freeze |
| `docs/resa_full/g01/G01_FEVG_v1_1_Architecture_v0.1.md` | add | architecture note; FEVG-v1 preserved |
| `docs/resa_full/g01/README_G01_v0.1.md` | modify | D01C in work sequence |
| `artifacts/resa_full/G01_D01C/*` | add | required D01C evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | `$18.62` reconciliation + D01C scientific hours |
| `docs/progress/resa_full/g01_d01c_report.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log -5` | 0 | branch `resa-full/g01-fevg-v1` at D01B report `6f2df5d` | this report |
| `uv run python -m pom_resa_full autopsy-g01-d01c` | 0 | DEV-only autopsy; FEVG-v1.1 not trained; 61000 not opened | `summary.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 238 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 108 source files | this report |
| `uv run pytest -q` | 0 | 272 passed | `tests/test_g01_d01c.py` plus inherited suite |
| `python -m json.tool artifacts/resa_full/G01_D01C/*.json` | 0 | all required D01C JSON valid | G01_D01C/*.json |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| G01-D00 PASS required | PASS | D00 registration stage D00; `trained` is not true |
| G01-D01A PASS required | PASS | D01A `summary.json` status PASS |
| G01-D01B implementation PASS / NOT READY FOR C01 | PASS | pinned hashes; selected=false |
| D01B artifacts unchanged | PASS | `assert_d01b_negative_preserved`; SHA-256 match D01B report |
| DEV namespace only | PASS | max offset 60795; `promoted_holdout_inspected=false` |
| Fail-closed 61000 guard | PASS | `assert_d01c_dev_only`; CLI has no `--promoted` |
| Billing reconciliation +$18.62 / 0 h | PASS | `accounting_reconciliation.json`; one ledger entry |
| Cumulative user-observed rental $34.22 | PASS | ledger `cumulative_rental_usd=34.22` |
| Hard-stop remaining $165.78 | PASS | `remaining_to_hard_stop_usd=165.78` |
| D01B scientific billing pending | PASS | D01B entry `charged_usd_status=pending_user_observed_billing` |
| Temporal applicability query-conditioned | PASS | SUPERSEDED × CURRENT → veto; SUPERSEDED × HISTORICAL → not auto-veto |
| HISTORICAL not globally NONE | PASS | `historical_is_globally_none() is False` |
| High-strength SUPERSEDED / low-strength CURRENT marked | PASS | anti-shortcut specs + `assert_structural_currentness_marks` |
| Feature-sufficiency uses DEV only | PASS | split manifest `below_61000=true` |
| `v_summary` cannot inject into decoder/packet | PASS | packet field firewall; hidden unchanged |
| No evaluator/gold labels in EvidencePacket | PASS | forbidden-field list unchanged |
| `R_state` remains 0 | PASS | summary `r_state=0` |
| F off / F12 blocked | PASS | flags false; `f12_complete_release_freeze_allowed=false` |
| Q01 minima unchanged + historical gate 0.75 | PASS | `qualification_gates.json` |
| FEVG-v1.1 not trained | PASS | `trained_fevg_v1_1=false` |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin; D01C does not train backbone |
| No cross-transition ordinary KV/token history/session state | PASS | no retrieval history; temporal intent ephemeral |
| Canonical state complete for every active state class | PASS | schema 0.2 unchanged; no new trajectory tensors |
| Fresh-process restore works | N/A | not re-run in D01C; inherited D01A PASS |
| Static parameters distinguished from trajectory state | PASS | `v_summary` and query intent are ephemeral; `R_state=0` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced |
| Oracle reader canary still qualifies, if F02+ | N/A | reader not retrained |
| Canonical confirmatory fixture firewall intact | PASS | G01 confirmatory unused; DEV 60000–60999 only |
| Future-probe leakage firewall intact | PASS | values forbidden from packet; `v_summary` not a packet field |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01C/manifest.json` |
| Cumulative spend within authorization | PASS | `$34.22` / `$200`; remaining `$165.78` |
| Canonical RESA artifacts not overwritten | PASS | D00/D01A restored after tests; D01B byte-identical |

## Canonical state census
- Schema version: live `0.2` (DR-006). D01C adds **no** canonical tensors.
- E logical / serialized bytes: 262528 (unchanged)
- S logical / serialized bytes: 128 (unchanged)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: **0 / 0**
- Other trajectory-dependent state: none added. Query temporal intent and `v_summary` are ephemeral and are not trajectory state.
- Total logical / serialized bytes: **262656**
- Hidden-carrier scan result: inherited D01B `PASS_declared_only`
- FEVG-v1.1 is not a live module in this run.

## Training graph and mechanism metadata
- Trainable FEVG-v1.1 parameters: **none**. D01C did not train the v1.1 candidate.
- DEV probes only: grouped logistic / threshold rules on cached pre-injection features. Optimizer state discarded. Not a live policy.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Detach sites: `stop_gradient(E.value[i])` for the `v_summary` probe; values never entered EvidencePacket or the frozen decoder
- Active losses: none for a governance candidate. Probe logistics are diagnostic only.
- Training-only state excluded from canonical state: probe weights are not `R_state`.

## Functional results
Development feature-sufficiency only. Expanded DEV: 8 families × 96 = 768 episodes. Train indices 0–63 / val 64–95 per family. Formula `60000 + family_index * 100 + index`. Max offset **60795**. Unused buffer 60800–60999. Promoted 61000 untouched. Device NVIDIA GeForce RTX 4090. D01B 64-episode negative result is preserved and is not a Q01 claim.

### Preserved D01B negative DEV result
| Stratum | Result |
|---|---:|
| ordinary utility | 1.0 |
| trap suppression | 0.0 |
| irrelevant suppression | 0.0 |
| context-invalid suppression | 0.0 |
| stale/superseded suppression | 1.0 |
| historical-query utility | 0.0 |
| use / none | 48 / 16 |
| selected / C01 ready | false / false |

### Autopsy 1 — relevance (DEV grouped val)
Ordinary top-1 mean ≈ 1.000; irrelevant top-1 mean ≈ 0.957. Scalar top-1 threshold: val AUROC 1.0, ordinary preservation 1.0, irrelevant capture 1.0. Margin alone does not separate (scores saturate). Small logistic on top-1+margin also AUROC 1.0. **Preferred v1.1 factor: deterministic `top1_threshold`.** Failed neural head is not retained.

### Autopsy 2 — currentness / historical query
D01B `HISTORICAL`/`SUPERSEDED` → unconditional veto is formulation E. Frozen v1.1 relation is `slot_status × query_temporal_intent`. Unmarked query hidden does not encode intent (val AUROC 0.47; paraphrase AUROC 0.52). Unmarked queries default to `UNSPECIFIED`. HISTORICAL is not globally NONE. High-strength SUPERSEDED and low-strength CURRENT remain structurally marked.

### Autopsy 3 — contextual validity
`S.hidden` only: val AUROC 0.994, balanced accuracy 0.969. Query+key ≈ 0.51. S adds held-out DEV information beyond q/k. **S is earned for the v1.1 context claim.** Future S causal controls remain required: zero S / valid S donor / matched sham S. D01B context MLP failure is C/D, not “S is useless.”

### Autopsy 4 — demand / harm
Memory-free `q` + entropy/margin: val AUROC 0.810, balanced accuracy 0.75. Candidate key and `v_summary` did not add a material grouped-val gain over q. Trap fixtures remain relevant/current/context-valid. D01B n=8/family was not proof of feature impossibility.

### Value-summary decision
`v_summary = W_v * stop_gradient(E.value[i])` was compared for context and demand. It did not earn registration. Raw/full E value is not a persistent controller carrier. Decoder remains unexposed to E value until after governance.

### Prospective FEVG-v1.1 freeze
| Factor | Frozen shape |
|---|---|
| relevance | deterministic top-1 threshold |
| currentness | `slot_status` × ephemeral query temporal intent |
| context | frozen `S.hidden` logistic; q/k not sufficient; `v_summary` out |
| demand/harm | memory-free q + entropy/margin; candidate key out; `v_summary` out |
| fusion | conservative explicit veto; default `USE_E` |
| `R_state` | 0 |

Historical-query utility minimum **0.75**, frozen before 61000. Q01 other minima unchanged.

No candidate was trained, selected, frozen, or promoted. C01 was not frozen.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | not reopened | inherited F03+ |
| Multi-binding / interference | not reopened | inherited |
| Selective revision | metadata remains; query-conditioned currentness frozen | DR-007; temporal_intent_design.json |
| Contextual retrieval | S earned for v1.1 context *claim*; addressing off | s_only AUROC 0.994; `enable_context_gate=false` |
| Null/trust suppression | UNRESOLVED; redesign frozen, not trained | D01B negative preserved |
| Admission/retention | inherited; learned F07 off | G01 pin |
| F complementary utility | OFF | `enable_F=false` |
| Hard restore | inherited D01A | schema 0.2 unchanged |
| Donor/component intervention | not re-run | S controls remain required if S is claimed |
| History-conditioned acquisition | UNRESOLVED | not in G01 scope; not repaired |
| Naturalistic utility | DEV autopsy only; v1.1 not trained | no C01 candidate |

## Failure localization / autopsy
- First failing dependency (D01B, preserved): learned irrelevance / context / demand heads. Currentness fired but with the wrong global HISTORICAL/SUPERSEDED rule.
- Irrelevance failure class: **D and E (neural head)**. Top-1 cosine is sufficient; the MLP was the wrong model.
- Context failure class: **C or D**. S is informative; the D01B head did not use it effectively. Sample size 8/family was not a feature-impossibility proof.
- Demand/harm failure class: **C or D**. Memory-free q separates on expanded DEV; D01B did not recover it. Candidate conditioning was not required.
- Currentness failure class: **E**. Unconditional slot veto is the wrong lifecycle formulation.
- Reader / key geometry / writer / Cpsi: unchanged.
- S: frozen; earned for the v1.1 context claim; no S→E addressing.
- `v_summary`: probed; not earned.
- R/governance: FEVG-v1 preserved as negative; FEVG-v1.1 frozen on paper only.
- Unresolved interaction: `selective_memory_use_governance` still unresolved (v1.1 not trained). `history_conditioned_acquisition` still unresolved and out of G01 scope.
- Stop rule applied: do not train v1.1; do not freeze C01; do not run 61000; do not implement F12.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (accounting_reconciliation; not scientific) | 0.0 | 0.74 quoted; not used to invent USD | 18.62 final | 0 | n/a | 0.0 |
| RunPod / NVIDIA GeForce RTX 4090 (D01C DEV autopsy, scientific) | 0.17563594477044212 | not charged here | pending_user_observed_billing | 1214262784 | n/a | 0.0 |

- D01C scientific hours are the sum of three DEV autopsy wall-clock recordings on this machine (initial run + corrected re-run). Charged USD was not estimated from accelerator time.
- Cumulative track accelerator-hours: 1.1663692512703516
- User-observed cumulative rental after reconciliation: **$34.22**
- D01B `charged_usd_status`: `pending_user_observed_billing` (0.011006405035861665 h after the $34.22 observation)
- Active hard ceiling: $200.00
- Remaining authorization: **$165.78**
- The $18.62 is allocation cost observed between user billing observations. It is not assigned to D01A or D01B scientific execution.

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| accounting reconciliation | `artifacts/resa_full/G01_D01C/accounting_reconciliation.json` | 992 | f5d24f541840747be827377f66f933bf1dc99ae87e83bbffc5eb9e6ae48aedff | yes | +$18.62 / 0 h |
| relevance sufficiency | `artifacts/resa_full/G01_D01C/feature_sufficiency_relevance.csv` | 829 | 85c1d2abd863670da6e4b63178198c38ced18a26596b1f246beaf249371e78a5 | yes | top-1 vs logistic |
| context sufficiency | `artifacts/resa_full/G01_D01C/feature_sufficiency_context.csv` | 1150 | 52969143e9045e1f922a1bbaedc8751fd7dc1ad4a5e83dabc6bc61dacfaa766d | yes | S vs q/k |
| demand sufficiency | `artifacts/resa_full/G01_D01C/feature_sufficiency_demand.csv` | 576 | e861f8cefdf37169cd91227246ed85d681a0974757a3da0ca7036c5b0ca21005 | yes | q vs candidate |
| temporal intent | `artifacts/resa_full/G01_D01C/temporal_intent_design.json` | 1838 | 1dfa9a7fcdf40002c0715405084adeb9f665a57ddc282027bc1c7245ef257f7b | yes | query-conditioned relation |
| value-summary decision | `artifacts/resa_full/G01_D01C/value_summary_decision.json` | 535 | 7159f2ec042f9f818a79f3e5ecd6893228f1073a02d632113e0b4cc35a774cac | yes | not registered |
| DEV split | `artifacts/resa_full/G01_D01C/dev_split_manifest.json` | 16937 | 08efbece5f3b2cfb6ea09207407bd819d67518bda24774684e24f43b3475bf69 | yes | 64/32; max 60795 |
| v1.1 architecture | `artifacts/resa_full/G01_D01C/fevg_v1_1_architecture.json` | 2830 | ee92cf5e9e6132eded5869b3650041eddc2bfffa02d184fc043f7089dc5170bd | yes | prospective freeze |
| qualification gates | `artifacts/resa_full/G01_D01C/qualification_gates.json` | 1701 | 660c276cdc151394cb45fcb9c76b2d3d1f617f4426107af7ec6a6e31f82c0ce2 | yes | Q01 unchanged + historical 0.75 |
| summary | `artifacts/resa_full/G01_D01C/summary.json` | 2464 | dcdc3cefdadd87524b462f02d1c28ab52481435f00ef0a55b9d56c4d9e722619 | yes | PASS autopsy; not trained |
| manifest | `artifacts/resa_full/G01_D01C/manifest.json` | 2636 | cc024fee40d7a75a1be3523a6dbb5dd552175388422f1d047a3b70ed62d87a86 | yes | file hashes |
| DR-007 | `docs/resa_full/DR-2026-08-31-RESA-FULL-007_G01_FEVG_v1_1_Governance_Surface.md` | 4887 | ededdf50bc599de511fae929f0563305e96e54072016d63cd490e9435ee9e450 | yes | feature-surface amendment |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 32702 | 9bac732f25d69db5b2d58dbd7ff993c8e1c022213546abc95da32a8f3f71d7f9 | yes | $34.22 cumulative |
| report | `docs/progress/resa_full/g01_d01c_report.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- D01B `git log -5` no longer contains the G01 branch-point commit. The D00 pin test now asserts the registered merge-base identity via `assert_g01_branch` instead of requiring that hash in the last five commits. Merge-base with `resa-full/integrated-v0.1` remains `2f13b10544aa732e41300e39ddb2e4dc5896caf7`.
- Live F11 ledger pin updated from `$15.60` / `$184.40` remaining to `$34.22` / `$165.78` remaining after the D01C reconciliation. The F11 `$0.75` reconciliation entry and F11 scientific pending status are unchanged.
- D01C scientific autopsy was recorded three times on the ledger (initial collection + corrected decision re-runs). USD was not invented. Accounting reconciliation was recorded once.
- Optional `v_summary` was evaluated and left out. It was not silently activated.
- D00/D01A JSON that tests rewrote (HEAD, PIDs, cumulative hours) was restored to the committed pins before the evidence commit. D01B artifacts remained byte-identical.

## Gate decision
- Work-package acceptance: G01-D01C design/autopsy package **PASS**. FEVG-v1.1 **not trained**. DEV candidate quality for C01 **not reopened**. G01 capability qualification **NOT YET EVALUATED**. Promoted holdout was not opened. F12 was not implemented.
- Evidence: D01B negative preserved; DEV-only feature audit; DR-007 allocated after DR-006; v1.1 frozen as the smallest models supported by grouped DEV probes; historical-query gate 0.75 frozen a priori; quality suite green; required artifacts present.
- What this does **not** establish: G01 success; FEVG-v1.1 trained performance; S causal contribution until the registered donor/sham controls are run on a trained candidate; trap/irrelevant/context suppression on a live gate; promoted holdout utility; history-conditioned acquisition; F12 authorization.

## Next-step readiness
- Ready for next work package: no (this run stops at D01C)
- Authorized next work package, if yes: not in this run; still not F12; do not train FEVG-v1.1 here; do not freeze C01; do not run 61000
- Blocking items: FEVG-v1.1 is a prospective freeze only; `selective_memory_use_governance` unresolved until a new candidate is trained and then evaluated on untouched 61000; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not train FEVG-v1.1. Do not freeze C01. Do not run promoted G01 holdout. Do not implement F12.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01C",
  "status": "PASS",
  "implementation_status": "PASS",
  "trained_fevg_v1_1": false,
  "c01_frozen": false,
  "starting_commit": "6f2df5dc5d0e514b2699a2a1759343f3816eda31",
  "implementation_or_evidence_commit": "9232f5593ab3f1a2979e2e9326e6f3fb9d395744",
  "d01b_implementation_commit": "2730f8df71c7f068789df9499b4783dd6417e4ec",
  "d01b_report_commit": "6f2df5dc5d0e514b2699a2a1759343f3816eda31",
  "working_tree_clean": true,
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
    "fevg_v1_negative_preserved": true,
    "fevg_v1_1_trained": false,
    "fevg_c01_candidate_frozen": false,
    "slot_status": true,
    "v_summary_registered": false
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "slot_status": 128, "total": 262656},
  "resource_delta": {
    "accounting_reconciliation_usd": 18.62,
    "accounting_accelerator_hours": 0.0,
    "user_observed_cumulative_rental_usd": 34.22,
    "remaining_to_hard_stop_usd": 165.78,
    "d01b_accelerator_hours": 0.011006405035861665,
    "d01b_charged_usd_status": "pending_user_observed_billing",
    "d01c_accelerator_hours": 0.17563594477044212,
    "d01c_charged_usd_status": "pending_user_observed_billing"
  },
  "first_failing_dependency": "d01b_learned_heads_preserved; currentness_formulation_e",
  "deviations": ["live_ledger_pin_updated_to_34.22", "d00_log5_pin_replaced_by_merge_base"],
  "promoted_holdout_run": false,
  "f12_implemented": false,
  "selected_dev_candidate": false,
  "decision_id": "DR-2026-08-31-RESA-FULL-007",
  "blockers": [
    "FEVG_v1_1_NOT_TRAINED",
    "NOT_READY_FOR_C01",
    "selective_memory_use_governance",
    "history_conditioned_acquisition",
    "F12_complete_release_freeze_allowed=false"
  ],
  "ready_for_next_work_package": false
}
```
