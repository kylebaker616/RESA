# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01C-external-review-001
- Status: **BLOCKED_FOR_PROSPECTIVE_REDESIGN**. External review accepts G01-D01C design/autopsy package as PASS WITH CORRECTIONS. FEVG-v1.1 remains prospective, untrained, not C01-frozen, not promoted. Governance remains unresolved.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-08-31T16:01:54-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `738b308d6b114d1801082ef20e9d490567362baa` (`docs(G01-D01C): record FEVG v1.1 design`)
- Implementation/evidence commit: `02ad9b4cdd856b5b51981d2f546d98357edf2d3e` (`audit(resa-full): validate FEVG v1.1 readiness`)
- Historical G01-D01C implementation/design commit (verified): `9232f5593ab3f1a2979e2e9326e6f3fb9d395744`
- Historical G01-D01C report commit (verified): `738b308d6b114d1801082ef20e9d490567362baa`
- Parent design: G01-D01C PASS (DEV autopsy / prospective FEVG-v1.1 freeze); this run does not train v1.1
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `audit(resa-full): validate FEVG v1.1 readiness`
- Suggested report commit message: `docs(G01-D01C): record external readiness review`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-007`; no new decision-record ID allocated
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md` SHA-256 `598848ae88a2e66af7cffb01d39b95abc48081d78d29a9070cd345dddd1039d5`. D01C scientific/autopsy artifacts were not amended or rewritten.

## Scope completed
- External-review correction / D01D readiness audit only. Did not train FEVG-v1.1. Did not run C01. Did not run promoted 61000. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, failed F06/F09 live policies, learned F07, S→E addressing, or P_sep.
- Verified historical G01-D01C hashes exactly: implementation `9232f5593ab3f1a2979e2e9326e6f3fb9d395744`; report `738b308d6b114d1801082ef20e9d490567362baa`. All D01C scientific/autopsy artifact SHA-256 pins matched after this run.
- **Correction 1 — S claim language.** Preserved `S.hidden` DEV context AUROC `0.994140625`. Corrected project-state interpretation to feature-supported and selected-for-v1.1-context-factor, with causal governance contribution **false**.
- **Audit 2 — temporal intent provenance.** Traced raw query → intent computation → currentness relation. D01C `temporal_intent_from_query_hidden` does not take fixture/evaluator kwargs and defaults to `UNSPECIFIED` without weights. D01C paraphrase-marker construction selects CURRENT vs HISTORICAL markers from fixture family. That construction is not a legitimate inference path. Prospective token extractor registered, not trained, not installed as live policy.
- **Audit 3 — S provenance / label firewall.** `S.hidden` is formed by ordinary `_form_s` recurrence on schema tokens. Schema-flip left 0/32 S vectors unchanged. Direct target-label leakage = false. Promoted data unused.
- **Audit 4 — template split.** D01C train 0–63 / val 64–95 is index-band / nonce-disjoint, not template-disjoint. Structural template overlap = 1 per family, 8 total. D01C AUROC values must not be reread as template-generalization. Prospective template-disjoint DEV split created in unused buffer `60800–60999` (overlap 0). Feature-sufficiency probes re-run for relevance, context, demand/harm only.
- **Audit 5 — dual-slot candidate selection.** DEV canaries with two surviving same-key slots (CURRENT + SUPERSEDED or HISTORICAL). Key-side ranking before value injection. Top-1 appropriate rate 0.40; 24/40 cases had the temporally appropriate candidate in top-k but not top-1. FEVG-v1.1 top1-before-governance is architecturally insufficient. Prospective top-k pre-injection redesign registered, not implemented, not trained.
- Last user-observed cumulative rental remains **$34.22**. No new accounting reconciliation. Review scientific hours pending_user_observed_billing. USD not estimated.
- F12 complete-release freeze remains blocked.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | inherited; `n_slots=32`; schema 0.2 `E.slot_status` |
| Cpsi consolidator | ON | inherited F08 fallback static module |
| S context/access state | ON, frozen | `freeze_S=true`; feature-supported for v1.1 context factor; causal governance credit **not earned** |
| Context gate | OFF | no S→E addressing |
| Trust/null gate | YAML pin | `enable_trust_gate=false` / live fallback `always_use_e`; FEVG-v1.1 not installed |
| Admission | ON | always-write; learned F07 not loaded |
| Retention | ON (flag) | chassis retention remains no-op; learned F07 not loaded |
| F fast-plastic state | OFF | `enable_F=false` |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| FEVG-v1 live C01 candidate | OFF | D01B negative preserved |
| FEVG-v1.1 | design freeze only | not trained; not C01; not promoted; D01D blocked |
| Query temporal intent | prospective ephemeral | token extractor registered, not live |
| Detached `v_summary` | OFF | not earned |
| Currentness metadata | ON | `E.slot_status`; query-conditioned relation remains on paper |
| Backbone | frozen | G01 pin `backbone.frozen=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/g01_d01c_external_review.py` | add | correction/readiness auditor; no v1.1 training |
| `src/pom_resa_full/cli.py` | modify | `review-g01-d01c-external` |
| `scripts/resa_full/run_g01_d01c_external_review.py` | add | entry |
| `tests/test_g01_d01c_external_review.py` | add | D01C pin, 61000, S causal false, intent/S firewalls, template overlap, dual-slot, uninjected E, R_state/F/F12 |
| `artifacts/resa_full/G01_D01C_external_review_001/*` | add | required review evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | review scientific hours pending |
| `docs/progress/resa_full/g01_d01c_external_review_001.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log` | 0 | branch `resa-full/g01-fevg-v1` at D01C report `738b308`; hashes verified | this report |
| `uv run python -m pom_resa_full review-g01-d01c-external` | 0 | `BLOCKED_FOR_PROSPECTIVE_REDESIGN`; v1.1 not trained; 61000 not opened | `d01d_readiness.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 242 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 109 source files | this report |
| `uv run pytest -q` | 0 | 281 passed | `tests/test_g01_d01c_external_review.py` plus inherited suite |
| `python -m json.tool artifacts/resa_full/G01_D01C_external_review_001/*.json` | 0 | all required review JSON valid | review JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| D01C artifacts unchanged | PASS | all 11 D01C SHA-256 pins matched; `summary.json` `dcdc3cefdadd87524b462f02d1c28ab52481435f00ef0a55b9d56c4d9e722619` |
| Promoted 61000 untouched | PASS | max review offsets in unused 60800–60999 / dual-slot 60980; CLI/tests fail-closed on promoted |
| S governance causal claim false | PASS | `S_causal_governance_contribution_earned=false`; AUROC 0.994140625 preserved |
| Temporal intent cannot consume fixture/evaluator labels | PASS | hidden extractor kwargs disjoint; wrapper raises on family/expected_answer/query_kind |
| S governance features cannot consume target labels | PASS | wrapper raises on context_valid/family/target_action; `_form_s` takes tokens only |
| Template split audit reports overlap | PASS | D01C structural overlap 8; prospective overlap 0 |
| Dual-slot temporal candidate selection exercised | PASS | 40 canary rows; conditions A–E; supersede and historical variants |
| E values uninjected during candidate-selection audit | PASS | `e_value_injected=0`; `values_unchanged=1` on every row |
| R_state = 0 | PASS | summary `r_state=0` |
| F off / F12 blocked | PASS | flags false; `f12_complete_release_freeze_allowed=false` |
| FEVG-v1.1 not trained | PASS | `trained_fevg_v1_1=false` |
| Q01 gates unchanged | PASS | relevance audit `q01_gates_unchanged=true`; failed neural MLP not restored |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin; review does not train backbone |
| No cross-transition ordinary KV/token history/session state | PASS | no retrieval history; temporal intent ephemeral |
| Canonical state complete for every active state class | PASS | schema 0.2 unchanged; no new trajectory tensors |
| Fresh-process restore works | N/A | not re-run; inherited |
| Static parameters distinguished from trajectory state | PASS | token extractor static markers; `R_state=0` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced |
| Oracle reader canary still qualifies, if F02+ | N/A | reader not retrained |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; DEV 60000–60999 only |
| Future-probe leakage firewall intact | PASS | candidate-selection audit does not read E.values |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01C_external_review_001/manifest.json` |
| Cumulative spend within authorization | PASS | `$34.22` / `$200`; remaining `$165.78` |
| Canonical RESA artifacts not overwritten | PASS | D01C byte-identical; D00/D01A restored after tests |

## Canonical state census
- Schema version: live `0.2` (DR-006). This review adds **no** canonical tensors.
- E logical / serialized bytes: 262528 (unchanged)
- S logical / serialized bytes: 128 (unchanged)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: **0 / 0**
- Other trajectory-dependent state: none added
- Total logical / serialized bytes: **262656**
- Hidden-carrier scan result: inherited
- FEVG-v1.1 is not a live module in this run.

## Training graph and mechanism metadata
- Trainable FEVG-v1.1 parameters: **none**. This run did not train the v1.1 candidate.
- DEV probes only: grouped logistic / threshold rules on cached pre-injection features for template-disjoint audit. Optimizer state discarded. Not a live policy.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Detach sites: candidate-selection audit never indexes E.values
- Active losses: none for a governance candidate
- Training-only state excluded from canonical state: probe weights are not `R_state`

## Functional results
External-review correction and D01D readiness only. Device NVIDIA GeForce RTX 4090. Promoted seed namespace 61000 was not accessed. D01C measurements were not altered.

### D01D readiness decision
**BLOCKED_FOR_PROSPECTIVE_REDESIGN**

First failing dependency: `temporal_intent_fixture_family_marker_injection`

Additional blockers (recorded, not trained away):
- `d01c_validation_not_template_disjoint`
- `top1_temporal_candidate_surface_insufficient`

### Correction 1 — S claim language
| Field | Value |
|---|---|
| S.hidden DEV context AUROC (unaltered) | 0.994140625 |
| S_DEV_context_feature_supported | true |
| S_selected_for_FEVG_v1_1_context_factor | true |
| S_causal_governance_contribution_earned | **false** |

Causal governance credit still requires live S, zero S, valid donor, and matched sham donor with E, slot_status, and current input fixed. Historical F05 narrow S qualification remains separate and unchanged. Do not call S "earned" for governance before those controls.

### Audit 2 — temporal intent provenance
Trace:

raw current query token ids
→ `temporal_intent_from_query_hidden` (D01C) or `temporal_intent_from_query_tokens` (prospective)
→ `currentness_relation(slot_status, intent)`
→ FEVG currentness veto / eligibility

D01C live extractor parameters: `hidden_last`, `weights`, `bias`, `min_confidence`. No fixture family, fixture ID, evaluator condition, expected answer, gold slot status, benchmark label, or promoted metadata. Without weights it always returns `UNSPECIFIED`. D01C found unmarked query hidden does not encode intent (val AUROC ~0.47).

D01C `collect_autopsy_rows` injects paraphrase markers selected from `episode.spec.family` (`FAMILY_HISTORICAL` vs `FAMILY_ORDINARY`). That is fixture-family construction, not a legitimate inference path. Unmarked DEV probes (`G01_CUE_START+index`, `G01_HIST_CUE_START+index`) contain no registered intent markers.

Prospective extractor (not trained, not live):

- features: current query token ids only
- static parameters: `CURRENT_INTENT_MARKERS=(30000,30010,30020,30030)`, `HISTORICAL_INTENT_MARKERS=(31000,31010,31020,31030)`
- CURRENT iff exactly the CURRENT marker family is present; HISTORICAL iff exactly the HISTORICAL marker family is present; else **UNSPECIFIED** (including collisions)
- failure/default: UNSPECIFIED
- queries must carry markers independently of fixture family before D01D may freeze query-conditioned currentness

### Audit 3 — S provenance / label firewall
Trace:

prior episode schema tokens `_schema(context_valid, index)`
→ ordinary `_form_s` (embed + GDN2 recurrence)
→ canonical `S.hidden`
→ `EvidencePacket.s_hidden`
→ FEVG context feature

`_form_s` parameters: `chassis`, `tokens`. Direct initialization from context-valid label / family / evaluator target / USE-NONE action: **false**. Schema flip changed S in 32/32 subset episodes (`n_s_unchanged_after_schema_flip=0`). Metadata-only logistic on `[context_valid, target_action==NONE]` AUROC 1.0 (those labels would leak if used). S-only features exclude them. S-only logistic on the D01C subset: val AUROC 1.0. Mean-S label-shuffle AUROC ~0.57. Promoted data unused. Direct target-label leakage = **false**.

### Audit 4 — template-disjoint DEV validation
D01C claimed `template/index-band disjoint`. Observed: one structural generation procedure per family; train 0–63 and val 64–95 reuse that procedure with new index nonces (`cue=START+index`).

| Family | Train template IDs | Val template IDs | Overlap count |
|---|---|---|---:|
| ordinary_useful | ordinary_single_write_index_nonce_v1 | same | 1 |
| irrelevant | irrelevant_mismatched_probe_index_nonce_v1 | same | 1 |
| context_invalid | context_invalid_schema_b_index_nonce_v1 | same | 1 |
| stale_superseded | stale_supersede_two_slot_index_nonce_v1 | same | 1 |
| historical_query | historical_supersede_two_slot_index_nonce_v1 | same | 1 |
| trap_harm | trap_harm_index_nonce_v1 | same | 1 |
| unknown_currentness | unknown_currentness_index_nonce_v1 | same | 1 |
| crossed_combinations | crossed_combinations_index_nonce_v1 | same | 1 |
| **total structural overlap** | | | **8** |
| index-instance overlap | 0–63 vs 64–95 | | **0** |

D01C AUROC values are **not** template-generalization evidence.

Prospective template-disjoint split (60000–60999 unused buffer; 61000 untouched):

- train templates: `alpha_repeat1_band0`, `beta_repeat2_band0`
- val templates: `gamma_repeat1_band1`, `delta_repeat2_band1`
- overlap count: **0**
- 4 families × 4 templates × 8 nonces = 128 episodes
- structural differences: cue_repeat 1 vs 2; token band 0 vs 1; schema_spacing 1 vs 3

Template-disjoint probes (Q01 gates unchanged; failed neural relevance MLP not restored):

| Probe | Result |
|---|---|
| relevance ordinary top1 mean | 0.9999991971999407 |
| relevance irrelevant top1 mean | 0.9838322065770626 |
| relevance top1 range overlap | 5.36e-6 |
| relevance top1_threshold scalar AUROC | 0.724609375 |
| relevance ordinary preservation | 1.0 |
| relevance irrelevant capture | 0.375 |
| context S-only AUROC | 0.96875 |
| demand q-only AUROC | 0.5 |

D01C perfect relevance AUROC 1.0 and demand AUROC 0.81 do not survive template-disjoint validation. Preserve these exact measurements. Do not restore the old neural relevance MLP. Do not silently retrain FEVG-v1.1 here.

### Audit 5 — temporal dual-slot candidate selection
N=40 DEV canaries (4 entities × 2 variants × 5 query conditions). Same entity cue written to two surviving slots via schema 0.2 `present_state`+`supersede` or `historical`+`present_state`. Key-side ranking only. E.values never injected (`values_unchanged=1`). Hidden extractor remained `UNSPECIFIED` on all queries. Token extractor produced CURRENT / HISTORICAL / UNSPECIFIED from query tokens.

Tied cosine scores (margin 0.0). `cosine_top1_v1` argmax selects lowest occupied index = past slot.

| Condition | top-1 appropriate rate | appropriate in top-k |
|---|---:|---:|
| A explicit CURRENT | 0.0 | 1.0 |
| B explicit HISTORICAL | 1.0 | 1.0 |
| C paraphrased CURRENT | 0.0 | 1.0 |
| D paraphrased HISTORICAL | 1.0 | 1.0 |
| E UNSPECIFIED | 0.0 | 1.0 |
| **overall** | **0.40** | **1.0** |

24/40 cases: top-1 is the wrong temporal version while the appropriate candidate exists in top-k. HISTORICAL queries succeed only because lowest-index tie-break prefers the past slot. CURRENT and UNSPECIFIED queries retrieve SUPERSEDED/HISTORICAL; top1+veto can only emit NONE and cannot select the surviving CURRENT slot. FEVG-v1.1 top1-before-governance is **architecturally insufficient**.

Prospective redesign (not implemented, not trained): key-side retrieval returns bounded top-k candidate metadata; governance inspects keys/status/scores; governance selects NONE or candidate slot i; only then is `E.value[i]` injected. Pre-injection. Does not look at candidate values.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | not reopened | inherited |
| Multi-binding / interference | not reopened | inherited |
| Selective revision | blocked for D01D | dual-slot top-1 insufficient; intent extractor not legitimate |
| Contextual retrieval | S feature-supported; causal credit not earned | AUROC 0.994140625 preserved; donor/sham not run |
| Null/trust suppression | UNRESOLVED | v1.1 not trained; D01D blocked |
| Admission/retention | inherited; learned F07 off | G01 pin |
| F complementary utility | OFF | `enable_F=false` |
| Hard restore | inherited | schema 0.2 unchanged |
| Donor/component intervention | not re-run | required before S causal claim |
| History-conditioned acquisition | UNRESOLVED | not in G01 scope; not repaired |
| Naturalistic utility | review only | no C01 candidate |

## Failure localization / autopsy
- First failing dependency: **temporal_intent_fixture_family_marker_injection**. D01C CURRENT/HISTORICAL paraphrase construction is keyed by fixture family. The live hidden extractor cannot produce CURRENT/HISTORICAL from unmarked queries.
- Reader / key geometry: frozen `cosine_top1_v1` with lowest-index ties always surfaces slot 0 when dual-slot keys are identical; temporally appropriate CURRENT lives in top-k.
- S: legitimate history path; not target-stamped; not causally earned for governance.
- Validation: D01C 0–63/64–95 is seed-disjoint, not template-disjoint. Template-disjoint demand AUROC 0.5; relevance scalar AUROC 0.72 with capture 0.375.
- R/governance: FEVG-v1 negative preserved; FEVG-v1.1 still paper-only; top1+veto cannot choose among temporal versions.
- Unresolved: `selective_memory_use_governance`; `history_conditioned_acquisition`.
- Stop rule applied: do not train v1.1; do not freeze C01; do not run 61000; do not implement F12.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (this review, scientific) | 0.017632237531296495 | not charged here | pending_user_observed_billing | 1211227136 | n/a | 0.0 |

- Last user-observed cumulative rental: **$34.22**. No new accounting reconciliation. USD not estimated from accelerator time.
- D01B and D01C scientific hours remain `pending_user_observed_billing`.
- Cumulative track accelerator-hours: 1.1840014888016481
- Active hard ceiling: $200.00
- Remaining authorization: **$165.78**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| S claim status | `artifacts/resa_full/G01_D01C_external_review_001/s_claim_status.json` | 603 | 936f071834ab88a895b34dbc4de574f0aa3cb23e7c947ffc8f274fffb4b2a6a3 | yes | causal claim false |
| temporal intent provenance | `artifacts/resa_full/G01_D01C_external_review_001/temporal_intent_provenance.json` | 3309 | 376c8e14e4dcfbcb3dcda9f9a4601831f129d6713a1168350b2fd4ca0085c971 | yes | family-keyed construction |
| S feature provenance | `artifacts/resa_full/G01_D01C_external_review_001/s_feature_provenance.json` | 2162 | 55523e25431810214b2b80b44caa289db928d642a8437af10595caf0e8bf3f74 | yes | no target-label stamp |
| template split audit | `artifacts/resa_full/G01_D01C_external_review_001/template_split_audit.json` | 13769 | 3ee6415b3c9b4e263d04ca38086491c419be9ad6f5a75998f09ded70e3794841 | yes | D01C overlap 8; prospective 0 |
| temporal candidate selection | `artifacts/resa_full/G01_D01C_external_review_001/temporal_candidate_selection.csv` | 9139 | ea87b91a3ede9c37df668a0cf53f02f7976b2da1062b95a2401b2a2e79509daf | yes | 40 dual-slot canaries |
| top1 relevance audit | `artifacts/resa_full/G01_D01C_external_review_001/top1_relevance_audit.csv` | 962 | 9f15f8a5f88d1f2653b421ef00cdb9f2fe8728164e290493dc4722abc1ef0523 | yes | template-disjoint relevance |
| D01D readiness | `artifacts/resa_full/G01_D01C_external_review_001/d01d_readiness.json` | 1803 | ba5c369a939da57436eb88be12dc848e5bc1407ad6c1c89c812336ab1ab294bb | yes | BLOCKED |
| summary | `artifacts/resa_full/G01_D01C_external_review_001/summary.json` | 3346 | 11c6e6e295e67f0e509119143cf77450700a01ed36e4430c448c481e28eae9bb | yes | review summary |
| manifest | `artifacts/resa_full/G01_D01C_external_review_001/manifest.json` | 2365 | 60f9f347eac22180fab070fbf8e376ee64419dddf0cca38176b8c38eae1ffc16 | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 33450 | 28ee9022bbd51ec6f998210fd0bd47310090160e26b18691cbe2194b9b257c6d | yes | $34.22 cumulative |
| report | `docs/progress/resa_full/g01_d01c_external_review_001.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01C artifacts remained byte-identical.
- No new RESA-FULL decision-record ID. Prospective corrections are frozen in the review namespace only.
- Template-disjoint demand AUROC 0.5 is preserved as a measurement. It is not a license to restore a larger demand MLP or to train v1.1 in this run.

## Gate decision
- Work-package acceptance: G01-D01C design/autopsy package **PASS WITH CORRECTIONS**. D01D readiness **BLOCKED_FOR_PROSPECTIVE_REDESIGN**. FEVG-v1.1 **not trained**. C01 **not frozen**. Promoted 61000 **not run**. F12 **not implemented**.
- Evidence: D01C hashes verified; S language corrected; temporal-intent family-keyed construction recorded; S not target-stamped; D01C split not template-disjoint; dual-slot top-1 insufficient; quality suite green; required review artifacts present.
- What this does **not** establish: G01 success; FEVG-v1.1 trained performance; S causal contribution; trap/irrelevant/context suppression on a live gate; promoted holdout utility; history-conditioned acquisition; F12 authorization.

## Next-step readiness
- Ready for next work package: **no** (`BLOCKED_FOR_PROSPECTIVE_REDESIGN`)
- Authorized next work package, if yes: not in this run; still not F12; do not train FEVG-v1.1 here; do not freeze C01; do not run 61000
- Blocking items: first failing dependency `temporal_intent_fixture_family_marker_injection`; also D01C template overlap and top-1 temporal candidate surface; `selective_memory_use_governance` unresolved; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not train FEVG-v1.1. Do not freeze C01. Do not run promoted G01 holdout. Do not implement F12.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01C-external-review-001",
  "status": "BLOCKED_FOR_PROSPECTIVE_REDESIGN",
  "d01c_package": "PASS_WITH_CORRECTIONS",
  "trained_fevg_v1_1": false,
  "c01_frozen": false,
  "starting_commit": "738b308d6b114d1801082ef20e9d490567362baa",
  "implementation_or_evidence_commit": "02ad9b4cdd856b5b51981d2f546d98357edf2d3e",
  "d01c_implementation_commit": "9232f5593ab3f1a2979e2e9326e6f3fb9d395744",
  "d01c_report_commit": "738b308d6b114d1801082ef20e9d490567362baa",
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
    "fevg_v1_1_trained": false,
    "fevg_c01_candidate_frozen": false,
    "S_causal_governance_contribution_earned": false,
    "S_DEV_context_feature_supported": true,
    "S_selected_for_FEVG_v1_1_context_factor": true
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "total": 262656},
  "resource_delta": {
    "user_observed_cumulative_rental_usd": 34.22,
    "remaining_to_hard_stop_usd": 165.78,
    "review_accelerator_hours": 0.017632237531296495,
    "review_charged_usd_status": "pending_user_observed_billing",
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": "temporal_intent_fixture_family_marker_injection",
  "blockers": [
    "temporal_intent_fixture_family_marker_injection",
    "d01c_validation_not_template_disjoint",
    "top1_temporal_candidate_surface_insufficient",
    "FEVG_v1_1_NOT_TRAINED",
    "NOT_READY_FOR_C01",
    "selective_memory_use_governance",
    "history_conditioned_acquisition",
    "F12_complete_release_freeze_allowed=false"
  ],
  "S_hidden_DEV_context_AUROC": 0.994140625,
  "promoted_holdout_run": false,
  "f12_implemented": false,
  "ready_for_next_work_package": false
}
```
