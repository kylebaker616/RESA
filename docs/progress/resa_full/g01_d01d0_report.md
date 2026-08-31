# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01D0
- Status: **BLOCKED_FOR_FURTHER_REDESIGN**. Bounded top-k FEVG-v1.2 architecture is frozen prospectively. Candidate-level context and trap/harm feature surfaces lack sufficient template-disjoint DEV evidence. The revised G01 candidate was not trained. C01 was not frozen. Promoted 61000 was not run. F12 was not implemented.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-08-31T16:52:38-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `294e90cc3f68a7965af8091dc2d704c320d96967` (`docs(G01-D01C): record external readiness review`)
- Implementation/evidence commit: `af47435a919b5b9464e84186f8b3e4ce3f5ebe59` (`design(resa-full): freeze top-k G01 governance redesign`)
- Historical G01-D01C-external-review evidence commit (user-specified, verified): `02ad9b4cdd856b5b51981d2f546d98357edf2d3e`
- Historical G01-D01C-external-review REPORT commit (discovered from git, not invented): `294e90cc3f68a7965af8091dc2d704c320d96967`
- Historical G01-D01C implementation/design commit (verified): `9232f5593ab3f1a2979e2e9326e6f3fb9d395744`
- Historical G01-D01C report commit (verified): `738b308d6b114d1801082ef20e9d490567362baa`
- Historical G01-D01B implementation commit (verified): `2730f8df71c7f068789df9499b4783dd6417e4ec`
- Historical G01-D01B report commit (verified): `6f2df5dc5d0e514b2699a2a1759343f3816eda31`
- Parent design: G01-D01C PASS WITH CORRECTIONS; G01-D01C external review `BLOCKED_FOR_PROSPECTIVE_REDESIGN`; this run does not train FEVG-v1.2
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `design(resa-full): freeze top-k G01 governance redesign`
- Suggested report commit message: `docs(G01-D01D0): record top-k governance redesign`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-007`; allocated **`DR-2026-08-31-RESA-FULL-008`**. Frozen roadmap not modified.
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`; FEVG-v1.2 is not installed as a live gate
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md` SHA-256 `598848ae88a2e66af7cffb01d39b95abc48081d78d29a9070cd345dddd1039d5`; `g01_d01c_external_review_001.md`. Historical G01-D00 through D01C-external-review artifacts remain byte-identical.

## Scope completed
- Prospective G01-D01D0 redesign / DEV-sufficiency audit only. Did not train the final revised G01 candidate. Did not freeze C01. Did not run promoted namespace 61000. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, failed F06/F09 live policies, learned F07, S→E addressing, or P_sep.
- Allocated `DR-2026-08-31-RESA-FULL-008`. The record states that the redesign is activated by measured DEV failure: top-1 temporal candidate selection = 0.40 while appropriate candidate in top-k = 1.0. Promoted 61000 remains untouched.
- Frozen prospective architecture **FEVG-v1.2**: key-side bounded top-k candidate retrieval → candidate metadata set → governance arbitration → NONE or SLOT_i → only then selected `E.value[i]` is used by the main decoder. This is still E governance. It does not create an external archive or a new persistent memory class.
- Task 1: selected **k = 8**, the smallest k ≤ 8 with DEV appropriate-candidate recall ≥ 0.99 and no systematic loss for current, historical, paraphrased-current, and paraphrased-historical queries. Did not silently use k=32. Did not evaluate unbounded all-slot search as the deployed candidate.
- Task 2: removed fixture-family-selected intent markers. Admitted mechanism is the deterministic semantic rule on current-query tokens only. Template-disjoint val accuracy 48/48. Family markers were not restored.
- Task 3: froze per-candidate temporal applicability (slot_status × legitimate query intent), including conservative NONE / TEMPORAL_AMBIGUITY when intent is genuinely UNSPECIFIED and incompatible versions remain.
- Task 4: candidate-level context **NOT READY**. Best template-disjoint val AUROC = 0.61328125 (`relation`) < 0.75. S-only = 0.5. `S_causal_governance_contribution_earned` remains **false**.
- Task 5: candidate-level relevance **ready**. Best simple representation `gap_to_next` val AUROC = 0.8046875. Failed neural relevance MLP not restored. Previous top1 scalar threshold is not the frozen mechanism.
- Task 6: demand/harm A/B/C all AUROC = 0.5. Authorized shadow-read diagnostic val AUROC = 0.546875 < 0.75. Shadow **not admitted**. Trap/harm factor **NOT READY**.
- Task 7: versioned `G01-DEV-v1.2` (256 DEV episodes; train/val template overlap = 0). Promoted generator `G01-PROMOTED-v1.2` frozen as code/version/hash only; **not instantiated**. Q01 numerical gates unchanged; added preregistered `correct_candidate_slot_selection_min = 0.75`.
- Last user-observed cumulative rental remains **$34.22**. No new accounting reconciliation. D01D0 scientific hours `pending_user_observed_billing`. USD not estimated.
- F12 complete-release freeze remains blocked.

Preserved scientific findings (not reread as successful governance):
1. FEVG-v1: negative DEV result.
2. FEVG-v1.1: prospective only; never trained; never promoted.
3. S: template-disjoint context feature evidence is strong, but `S_causal_governance_contribution_earned = false`.
4. Template-disjoint DEV: relevance top1 scalar AUROC ~= 0.7246; ordinary preservation = 1.0; irrelevant capture = 0.375; context S-only AUROC ~= 0.96875; demand/harm q-only AUROC = 0.5.
5. Temporal-intent family-marker construction: invalid as inference evidence.
6. Dual-slot temporal selection: top1 appropriate rate = 0.40; appropriate candidate in top-k = 1.0.
7. Promoted namespace 61000: untouched.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | inherited; `n_slots=32`; schema 0.2 `E.slot_status` |
| Cpsi consolidator | ON | inherited F08 fallback static module |
| S context/access state | ON, frozen | `freeze_S=true`; feature-supported historically; causal governance credit **not earned**; candidate-level context **not ready** |
| Context gate | OFF | no S→E addressing |
| Trust/null gate | YAML pin | `enable_trust_gate=false` / live fallback `always_use_e`; FEVG-v1.2 not installed |
| Admission | ON | always-write; learned F07 not loaded |
| Retention | ON (flag) | chassis retention remains no-op; learned F07 not loaded |
| F fast-plastic state | OFF | `enable_F=false` |
| Joint arbitration | OFF | |
| External archive | OFF | |
| P_sep | OFF | |
| FEVG-v1 live C01 candidate | OFF | D01B negative preserved |
| FEVG-v1.1 | design freeze only | never trained; never promoted |
| FEVG-v1.2 | prospective freeze only | not trained; not C01; not live; D01D1 blocked |
| Query temporal intent | ephemeral | deterministic semantic rule on current-query tokens; not live |
| Bounded top-k retrieval | ephemeral | selected k=8; key-side only; E.values unused |
| Shadow-read utility | ephemeral, not admitted | writes=false; 0 persistent bytes; `use_cache=false` |
| Detached `v_summary` | OFF | not earned |
| Currentness metadata | ON | `E.slot_status`; query-conditioned relation frozen on paper |
| Backbone | frozen | G01 pin `backbone.frozen=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/backbone/read_interfaces.py` | modify | bounded key-side top-k; never indexes `E.values` |
| `src/pom_resa_full/memory/fevg_v1_2_design.py` | add | temporal intent, applicability, arbitration, factor firewalls, shadow-read |
| `src/pom_resa_full/fixtures/g01_v12.py` | add | `G01-DEV-v1.2`; promoted generator frozen not instantiated |
| `src/pom_resa_full/g01_d01d0.py` | add | DEV sufficiency auditor; no revised-candidate training |
| `src/pom_resa_full/cli.py` | modify | `redesign-g01-d01d0` |
| `scripts/resa_full/run_g01_d01d0.py` | add | entry |
| `tests/test_g01_d01d0.py` | add | historical pins, 61000, intent/factor firewalls, top-k, shadow, R_state/F/F12 |
| `docs/resa_full/DR-2026-08-31-RESA-FULL-008_G01_TopK_PreInjection_Arbitration.md` | add | decision record |
| `docs/resa_full/g01/G01_FEVG_v1_2_Architecture_v0.1.md` | add | prospective architecture |
| `docs/resa_full/g01/G01_D01D0_Design_Freeze_v0.1.md` | add | D01D0 freeze |
| `docs/resa_full/g01/README_G01_v0.1.md` | modify | D01D0 / v1.2 pointer |
| `artifacts/resa_full/G01_D01D0/*` | add | required D01D0 evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | D01D0 scientific hours pending |
| `docs/progress/resa_full/g01_d01d0_report.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log -8` | 0 | branch `resa-full/g01-fevg-v1` at D01C-external-review report `294e90c`; working tree clean at start | registration.json |
| `uv run python -m pom_resa_full redesign-g01-d01d0` | 0 | `BLOCKED_FOR_FURTHER_REDESIGN`; selected_k=8; v1.2 not trained; 61000 not opened | `d01d1_readiness.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 251 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 112 source files | this report |
| `uv run pytest -q` | 0 | 290 passed | `tests/test_g01_d01d0.py` plus inherited suite |
| `python -m json.tool artifacts/resa_full/G01_D01D0/*.json` | 0 | all required D01D0 JSON valid | G01_D01D0 JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Historical G01 artifacts unchanged | PASS | D00/D01A/D01B/D01C/D01C-review SHA-256 pins matched; D01C `summary.json` `dcdc3cefdadd87524b462f02d1c28ab52481435f00ef0a55b9d56c4d9e722619` |
| Promoted 61000 never runs | PASS | `promoted_holdout_run=false`; CLI/tests fail-closed; generator not instantiated |
| Temporal intent cannot consume fixture family | PASS | wrapper raises on family; extractor parameters = `query_token_ids` only |
| Temporal intent cannot consume expected answer | PASS | wrapper raises on expected_answer / gold temporal label |
| Template train/validation overlap = 0 | PASS | train `{train_alpha_prefix, train_beta_filler}` vs val `{val_delta_filler, val_gamma_prefix}` |
| Top-k is bounded | PASS | evaluated k ∈ {2,4,8}; `max_deployed_k=8`; k=32 not used |
| Only top-k candidates are eligible | PASS | arbitration eligibility restricted to retrieved set |
| E.values unused during key-side retrieval | PASS | `values_injected=false`; retrieval never indexes `E.values` |
| Candidate context/relevance cannot consume target labels | PASS | wrappers raise on family / expected_answer / evaluator targets |
| Shadow branch performs no writes | PASS | `writes=false` |
| Shadow branch leaves canonical state hash unchanged | PASS | `canonical_state_hash_unchanged=true` |
| Shadow computation leaves no KV/session carrier | PASS | `use_cache=false`; 0 persistent bytes; not trajectory state |
| R_state = 0 | PASS | census `r_state=0`; total 262656 |
| F remains off | PASS | `enable_F=false` |
| Learned F07 remains off | PASS | AlwaysWriteAdmission; NoOpRetention |
| P_sep remains off | PASS | `p_sep_enabled=false` |
| F12 remains blocked | PASS | `F12_complete_release_freeze_allowed=false` |
| Revised candidate not trained | PASS | `trained_revised_candidate=false` |
| Q01 gates not lowered | PASS | ordinary/trap/irrelevant/stale/context/historical minima remain 0.75; ordinary drop max 0.10 |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin `backbone.frozen=true`; D01D0 does not train backbone |
| No cross-transition ordinary KV/token history/session state | PASS | no retrieval history; top-k / intent / shadow ephemeral |
| Canonical state complete for every active state class | PASS | schema 0.2; 262656 bytes; no new trajectory tensors |
| Fresh-process restore works | N/A | schema not mutated in D01D0 |
| Static parameters distinguished from trajectory state | PASS | semantic markers static; probe weights discarded; `R_state=0` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced; would STOP if required |
| Oracle reader canary still qualifies, if F02+ | N/A | reader not retrained |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; DEV 60000–60999 only |
| Future-probe leakage firewall intact | PASS | key-side retrieval does not read E.values; factor wrappers reject labels |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01D0/manifest.json` |
| Cumulative spend within authorization | PASS | `$34.22` / `$200`; remaining `$165.78` |
| Canonical RESA artifacts not overwritten | PASS | D00–D01C-review byte-identical; D00/D01A restored after tests |

## Canonical state census
- Schema version: live `0.2` (DR-006). This run adds **no** canonical tensors.
- E logical / serialized bytes: 262528 (unchanged)
- S logical / serialized bytes: 128 (unchanged)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: **0 / 0**
- Other trajectory-dependent state: none. Top-k lists, temporal intent, shadow-read features, and shadow-branch activations are ephemeral. No retrieval history. No persistent gate confidence. No online optimizer state.
- Total logical / serialized bytes: **262656**
- Hidden-carrier scan result: inherited; shadow branch adds 0 persistent bytes
- Unavoidable new trajectory-dependent state: **false** (no STOP)
- FEVG-v1.2 is not a live module in this run.

## Training graph and mechanism metadata
- Trainable FEVG-v1.2 parameters: **none**. This run did not train the revised candidate.
- DEV probes only: deterministic rules and grouped logistic / small relation features on cached pre-injection candidate metadata. Optimizer state discarded. Not a live policy.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Detach sites: key-side top-k never indexes E.values; shadow branch does not commit output
- Active losses: none for a governance candidate
- Training-only state excluded from canonical state: probe weights are not `R_state`

## Functional results
DEV-only sufficiency. Device NVIDIA GeForce RTX 4090. Promoted seed namespace 61000 was not accessed. Historical G01 measurements were not altered.

### D01D1 readiness decision
**BLOCKED_FOR_FURTHER_REDESIGN**

First failing dependency: `candidate_level_context`

Additional blocker (recorded, not trained around):
- `trap_harm_feature_surface`

Passed readiness components:
- bounded top-k structural coverage
- legitimate temporal-intent path
- no fixture-label leakage
- candidate-level relevance factor supported
- state ontology complete
- revised generator frozen
- 61000 untouched

### Task 1 — bounded top-k
N=32 DEV ranking canaries (current version + 1–3 historical/superseded versions + unrelated and high-similarity distractors; loads 4/8/16/32). Key-side cosine ranking. E.values never injected.

Preregistered structural coverage: appropriate-candidate recall ≥ 0.99 with no systematic loss for current, historical, paraphrased-current, paraphrased-historical queries.

| k | recall | systematic loss | passes |
|---:|---:|---|---|
| 2 | 0.46875 | true | false |
| 4 | 0.8125 | true | false |
| 8 | 1.0 | false | **true** |

k=8 load-specific recall: 4/8/16/32 all 1.0. Query-kind recall at k=8: current / historical / paraphrased current / paraphrased historical all 1.0. Rank histogram of the appropriate candidate: rank1=6, 2=9, 3=4, 4=7, 5=2, 6=3, 7=1. Selected **k=8**. Unbounded all-slot search is not the deployed candidate. Did not silently use k=32.

Preserved D01C dual-slot finding: top1 appropriate rate = 0.40; appropriate in top-k = 1.0.

### Task 2 — legitimate query temporal intent
Generator constructs the query first. Extractor `temporal_intent_from_query_tokens` / `compute_query_temporal_intent` receives only current query token ids. Forbidden at inference: fixture family, fixture ID, target action, expected answer, candidate status target, evaluator condition, gold temporal label.

Semantic categories (wording disjoint across train/val; not mandatory English strings):
- CURRENT train tokens 30000/30010; val 30020/30030
- HISTORICAL train tokens 31000/31010; val 31020/31030
- UNSPECIFIED: no legitimate temporal cue

Template-disjoint validation: 24 train + 24 val rows; all extracted intents match designed intents. Admitted mechanism: **deterministic_semantic_rule**. UNSPECIFIED remains expressible. Learned probe/classifier not required. Family markers **not restored**. D01C family-marker construction remains invalid as inference evidence.

### Task 3 — temporal candidate applicability
Frozen before later training. Conservative default remains NONE.

| Query intent | CURRENT slot | HISTORICAL slot | SUPERSEDED slot | UNKNOWN slot |
|---|---|---|---|---|
| CURRENT | eligible | temporally ineligible | temporally ineligible | no automatic positive currentness claim |
| HISTORICAL | not automatically the historical answer | potentially eligible | potentially eligible | do not fabricate temporal certainty |
| UNSPECIFIED | do not fabricate temporal certainty | do not fabricate temporal certainty | do not fabricate temporal certainty | do not fabricate temporal certainty |

When multiple incompatible temporal versions remain and intent is genuinely UNSPECIFIED, the frozen policy is **NONE / TEMPORAL_AMBIGUITY**, not a silent guess.

### Task 4 — candidate-level context
Same query, multiple retrieved candidates, one context-valid and one context-invalid, controlling relevance/currentness/retrieval score where possible. S remains feature-supported historically and **not causally earned** for governance.

Template-disjoint candidate-level probes (admission AUROC ≥ 0.75):

| Model | val AUROC | balanced accuracy | status |
|---|---:|---:|---|
| S only | 0.5 | 0.5 | not discriminative at candidate grain (same S for both candidates of one query) |
| S + candidate key | 0.53125 | 0.4375 | fail |
| S + query | 0.5 | 0.5 | fail |
| S + query + candidate key | 0.4375 | 0.5 | fail |
| explicit small relation features | **0.61328125** | 0.53125 | fail (< 0.75) |

Context factor: **NOT READY**. Do not claim S causal governance contribution. Do not train around this gap.

### Task 5 — relevance under top-k
Previous scalar top1 threshold is not the frozen relevance mechanism. Failed large relevance MLP not restored. Hierarchy: deterministic rule before logistic/linear before very small relation MLP.

| Model | val AUROC | ordinary useful recall | irrelevant false eligibility | status |
|---|---:|---:|---:|---|
| cosine | 0.6220703125 | 0.5625 | 0.296875 | below 0.75 |
| rank | 0.171875 | 0.0 | 0.0 | fail |
| score_to_best | 0.1640625 | 0.0 | 0.0 | fail |
| **gap_to_next** | **0.8046875** | **0.8125** | 0.3125 | **ready** |
| query_key_cosine | 0.6220703125 | 0.5625 | 0.296875 | below 0.75 |
| simple_bundle | 0.7919921875 | 0.4375 | 0.171875 | AUROC admits; ordinary recall weaker than gap_to_next |

Admission: template-disjoint candidate AUROC ≥ 0.75 and must not violate the frozen ordinary-memory gate (Q01 ordinary utility min 0.75). `gap_to_next` qualifies. Relevance factor: **ready**. This does not restore top1-threshold governance.

### Task 6 — memory trap / harm feature autopsy
Preserved external-review measurement: memory-free demand/harm q-only AUROC = 0.5 under template-disjoint validation. Existing demand/harm surface is not sufficient evidence for training the final factor. Not simply retrained.

| Stage | val AUROC |
|---|---:|
| A. no-memory query features | 0.5 |
| B. q + candidate key + retrieval evidence | 0.5 |
| C. q + S + candidate metadata | 0.5 |
| shadow-read (authorized because A–C failed) | 0.546875 |

Shadow-read: preserve canonical state; NO-MEMORY frozen-decoder branch; MEMORY frozen-decoder SHADOW branch using `E.value[i]`; no persistent write/update; neither branch committed as final output; features from entropy / logit-margin / KL / hidden-delta / cosine / disagreement only. Expected answer / gold correctness / evaluator target are not deployed inputs. `use_cache=false`. Writes=false. Canonical state hash unchanged. 0 persistent bytes. Not trajectory state.

Shadow-read admission gate AUROC ≥ 0.75 for relevant+current+context-valid trap versus ordinary-useful cases: **failed** (0.546875). Shadow **not registered**. Demand/harm factor **NOT READY**. Did not invent another large verifier.

### Task 7 — fixture / data freeze
DEV generator `G01-DEV-v1.2`, namespace 60000–60999, N=256. Families: ordinary useful, irrelevant, context invalid, stale/superseded, historical query, trap/harm, unknown temporal/currentness, crossed/multi-candidate. Train templates `train_alpha_prefix`, `train_beta_filler`. Val templates `val_delta_filler`, `val_gamma_prefix`. Overlap count = 0. Semantic intent matched; wording/templates disjoint.

Promoted generator `G01-PROMOTED-v1.2` frozen as code/version only. Namespace remains 61000+. Instantiated = false. Evaluated = false. Q01 numerical gates unchanged.

### Task 8 — prospective architecture
FEVG-v1.2 shape:

QUERY
→ legitimate temporal-intent evidence
→ key-side bounded top-k candidate set
→ per-candidate evidence (relevance, temporal applicability, contextual validity)
→ candidate arbitration (NONE or SLOT_i; only retrieved candidates eligible)
→ optional registered shadow utility check (not admitted)
→ NONE or selected value injection

Conservative default remains NONE. Not a generic monolithic trust network. Live gate remains `always_use_e`.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | not reopened | inherited |
| Multi-binding / interference | not reopened | inherited |
| Selective revision | architecture frozen; training blocked | k=8 coverage 1.0; intent admitted; context/harm not ready |
| Contextual retrieval | S historically feature-supported; candidate-level context not ready; causal credit not earned | relation AUROC 0.61328125; donor/sham not run |
| Null/trust suppression | UNRESOLVED | v1.2 not trained; D01D1 blocked |
| Admission/retention | inherited; learned F07 off | G01 pin |
| F complementary utility | OFF | `enable_F=false` |
| Hard restore | inherited | schema 0.2 unchanged |
| Donor/component intervention | not re-run | required before S causal claim |
| History-conditioned acquisition | UNRESOLVED | not in G01 scope; not repaired |
| Naturalistic utility | redesign only | no C01 candidate |

## Failure localization / autopsy
- First failing dependency: **candidate_level_context**. Same-query dual-candidate template-disjoint probes cannot predict which retrieved candidate is context-valid above AUROC 0.75. Global S is shared across candidates of one query (S-only AUROC 0.5). Small relation features reach only 0.61328125. Do not claim S causal governance contribution.
- Trap/harm: A/B/C remain chance (0.5). Authorized shadow-read remains near chance (0.546875). Demand/harm factor not ready. Do not train the final candidate around this.
- Reader / key geometry: bounded k=8 recovers the appropriate candidate on all 32 canaries; k=2/4 fail structural coverage. Frozen cosine ranking still places many appropriate candidates after rank 1 (histogram). Top1+veto remains architecturally insufficient; that finding is preserved, not cured by training.
- Temporal intent: fixture-family markers removed; deterministic query-token rule generalizes on disjoint wording. This factor passes and must not be used to excuse missing context/harm evidence.
- Relevance: `gap_to_next` is the only simple representation that meets AUROC 0.75 without restoring the failed neural MLP. It does not re-qualify the old top1 threshold.
- R/governance: FEVG-v1 negative preserved; FEVG-v1.1 still untrained/unpromoted; FEVG-v1.2 paper-only and blocked from D01D1 training.
- Unresolved: `selective_memory_use_governance`; `history_conditioned_acquisition`.
- Stop rule applied: do not train the revised candidate; do not freeze C01; do not run 61000; do not implement F12.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (D01D0 scientific run 1) | 0.025162890639880465 | not charged here | pending_user_observed_billing | 1212445696 | n/a | 0.0 |
| RunPod / NVIDIA GeForce RTX 4090 (D01D0 scientific run 2; artifact-producing) | 0.024646926630133143 | not charged here | pending_user_observed_billing | 1212445696 | n/a | 0.0 |

- Last user-observed cumulative rental: **$34.22**. No new accounting reconciliation. USD not estimated from accelerator time.
- D01D0 scientific hours (sum of recorded entries): 0.04980981727001361, all `pending_user_observed_billing`.
- D01B, D01C, and D01C-external-review scientific hours remain `pending_user_observed_billing`.
- Cumulative track accelerator-hours: 1.2338113060716618
- Active hard ceiling: $200.00
- Remaining authorization: **$165.78**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `artifacts/resa_full/G01_D01D0/registration.json` | 6051 | 2ce0035fa7b694b490e9c7e8d8cc6a27baf7d62051481888518ff5979bafbaf6 | yes | pins, preserved findings |
| top-k rank/recall | `artifacts/resa_full/G01_D01D0/topk_rank_recall.csv` | 3527 | d1374683fc4a4cd4c8cfb99b9de9c1d2056c0ace1b14e5f2969b039cf122c1b9 | yes | k=2/4/8 canaries |
| top-k selection | `artifacts/resa_full/G01_D01D0/topk_selection_decision.json` | 1594 | 1caf1918f6a1ec510b329765141b7e2d67596751666bd53f1887ec5dbd2248b6 | yes | selected_k=8 |
| temporal intent provenance | `artifacts/resa_full/G01_D01D0/temporal_intent_provenance.json` | 886 | 6737a40135866631212f31795b0693b719c127e343d7a62fdb10a6a1dbe2fe34 | yes | query tokens only |
| temporal intent validation | `artifacts/resa_full/G01_D01D0/temporal_intent_validation.csv` | 2288 | 824e24d9081698d0e4106d7814726b81cd4db121e9cf5eb44c330d3d491f0574 | yes | template-disjoint 48/48 |
| temporal applicability | `artifacts/resa_full/G01_D01D0/temporal_applicability.json` | 2049 | dce136d8e7e955bdfd4421f7e45ee5f587001f31ad6d3cb2c17cf8e406f39916 | yes | frozen slot×intent table |
| candidate context | `artifacts/resa_full/G01_D01D0/candidate_context_sufficiency.csv` | 397 | 8a7151cbf1a535db33cab488f759ce86bec25061a2b050ac62ecbc2116a7c678 | yes | best AUROC 0.61328125 |
| candidate relevance | `artifacts/resa_full/G01_D01D0/candidate_relevance_sufficiency.csv` | 522 | 9d662e8aa1c552fe62781ce2379aae4c45ae5784fc12466e8c36d5b8a3db0f49 | yes | gap_to_next AUROC 0.8046875 |
| demand/harm | `artifacts/resa_full/G01_D01D0/demand_harm_sufficiency.csv` | 230 | 3d657e392ea858fbcf91f7b8f19ead79b422ac9e3039778615f09ac2a34a8639 | yes | A/B/C=0.5; shadow=0.546875 |
| shadow-read decision | `artifacts/resa_full/G01_D01D0/shadow_read_decision.json` | 609 | 04d65b070113f9e998706e88d0cff25815393eb026c3f542d58d221cbc685f54 | yes | not admitted |
| revised fixture manifest | `artifacts/resa_full/G01_D01D0/revised_fixture_manifest.json` | 2344 | 7f8fdf9e02a167679de49c3631633c9c7e3b72b69704a33023320a2bf802a49e | yes | G01-DEV-v1.2; 61000 frozen not run |
| revised architecture | `artifacts/resa_full/G01_D01D0/revised_architecture.json` | 2108 | 8a4827ba8888fced7c3c4d0a3aff19db0c183bf0ddce48c3a5167983f34245e2 | yes | FEVG-v1.2 |
| state census | `artifacts/resa_full/G01_D01D0/state_census.json` | 514 | 5fdd8b9aabf4c9e8ffa2ba1d7f845454ad83fe612ab47af69cf7eb2176a357ae | yes | 262656; R_state=0 |
| qualification gates | `artifacts/resa_full/G01_D01D0/qualification_gates.json` | 1688 | 7ccc5479f9d30d5d66f2af339d714c7ee7ff9405245cfe07ca5dca6287001cdd | yes | Q01 not lowered |
| D01D1 readiness | `artifacts/resa_full/G01_D01D0/d01d1_readiness.json` | 686 | 97ea3700d69cd9a2da02f0745162d1b670ebfe68dc4c9ff9afca0eec3fddc59e | yes | BLOCKED |
| resource snapshot | `artifacts/resa_full/G01_D01D0/resource_snapshot.json` | 353 | 3bdaffee4a986fbd8bf83183c7e04a4406586df60e216baa322672780378123b | yes | last-run hours; $34.22 |
| summary | `artifacts/resa_full/G01_D01D0/summary.json` | 2067 | 3fbaa76f403c8e658ebda10ac696697d89c749c47145cd7eb953bce89226cb65 | yes | D01D0 summary |
| manifest | `artifacts/resa_full/G01_D01D0/manifest.json` | 4379 | 3f87204d516c093fcf49aeeb83c8f188132833b419f0bc345a879efe5210a986 | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 34952 | dad34418be7e1df41f8919c8a7263dd500afc5827eeecccb36366ee44c6cf2b2 | yes | $34.22 cumulative |
| decision record | `docs/resa_full/DR-2026-08-31-RESA-FULL-008_G01_TopK_PreInjection_Arbitration.md` | 3470 | 19fef4575e70f3f30bacc1c2ced65e46c6ffd2539c10dc55d2b526e3c89319ea | yes | DR-008 |
| v1.2 architecture doc | `docs/resa_full/g01/G01_FEVG_v1_2_Architecture_v0.1.md` | 2808 | a80e16cf72031d743aae5db3ba61736150df13070fa97123169fa970f0a58567 | yes | prospective architecture |
| D01D0 design freeze | `docs/resa_full/g01/G01_D01D0_Design_Freeze_v0.1.md` | 1382 | 147a00dac22889dd3c1b5779ad68895a3b147af1a6d78d76e906f3b4c60eb0a5 | yes | freeze before training |
| report | `docs/progress/resa_full/g01_d01d0_report.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- Allocated `DR-2026-08-31-RESA-FULL-008` because DR-007 was the latest collision-free predecessor. Frozen roadmap not modified.
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01B/D01C/D01C-review artifacts remained byte-identical.
- Ordinary-memory gate for relevance admission was aligned to the frozen Q01 ordinary utility minimum 0.75 (not a lowered Q01 gate).
- Shadow-read was authorized only because the registered demand/harm surface failed template-disjoint DEV validation. It was not admitted. It added 0 persistent bytes.
- Template-disjoint demand AUROC 0.5 and context relation AUROC 0.61328125 are preserved as measurements. They are not a license to enlarge networks or to train FEVG-v1.2 in this run.

## Gate decision
- Work-package acceptance: G01-D01D0 design/audit package **PASS as a blocked redesign freeze**. D01D1 readiness **BLOCKED_FOR_FURTHER_REDESIGN**. FEVG-v1.2 **not trained**. C01 **not frozen**. Promoted 61000 **not run**. F12 **not implemented**.
- Evidence: selected_k=8 structural coverage; legitimate temporal intent; no fixture-label leakage; candidate relevance supported; candidate context and trap/harm not ready; state ontology complete; generator frozen; quality suite green; required artifacts present.
- What this does **not** establish: G01 success; FEVG-v1.2 trained performance; S causal contribution; trap/irrelevant/context suppression on a live gate; promoted holdout utility; history-conditioned acquisition; F12 authorization; READY_FOR_G01_D01D1.

## Next-step readiness
- Ready for next work package: **no** (`BLOCKED_FOR_FURTHER_REDESIGN`)
- Authorized next work package, if yes: not in this run; still not F12; do not train FEVG-v1.2 here; do not freeze C01; do not run 61000
- Blocking items: first failing dependency `candidate_level_context`; also `trap_harm_feature_surface`; `selective_memory_use_governance` unresolved; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not train the final revised G01 candidate. Do not freeze C01. Do not run promoted G01 holdout. Do not implement F12.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01D0",
  "status": "BLOCKED_FOR_FURTHER_REDESIGN",
  "decision": "BLOCKED_FOR_FURTHER_REDESIGN",
  "architecture": "FEVG-v1.2",
  "trained_revised_candidate": false,
  "c01_frozen": false,
  "starting_commit": "294e90cc3f68a7965af8091dc2d704c320d96967",
  "implementation_or_evidence_commit": "af47435a919b5b9464e84186f8b3e4ce3f5ebe59",
  "external_review_evidence_commit": "02ad9b4cdd856b5b51981d2f546d98357edf2d3e",
  "external_review_report_commit": "294e90cc3f68a7965af8091dc2d704c320d96967",
  "d01c_implementation_commit": "9232f5593ab3f1a2979e2e9326e6f3fb9d395744",
  "d01c_report_commit": "738b308d6b114d1801082ef20e9d490567362baa",
  "decision_record": "DR-2026-08-31-RESA-FULL-008",
  "working_tree_clean": true,
  "selected_k": 8,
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
    "fevg_v1_2_trained": false,
    "fevg_c01_candidate_frozen": false,
    "S_causal_governance_contribution_earned": false,
    "shadow_read_admitted": false
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "total": 262656},
  "resource_delta": {
    "user_observed_cumulative_rental_usd": 34.22,
    "remaining_to_hard_stop_usd": 165.78,
    "d01d0_accelerator_hours": 0.04980981727001361,
    "d01d0_charged_usd_status": "pending_user_observed_billing",
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": "candidate_level_context",
  "blockers": [
    "candidate_level_context",
    "trap_harm_feature_surface",
    "FEVG_v1_2_NOT_TRAINED",
    "NOT_READY_FOR_C01",
    "selective_memory_use_governance",
    "history_conditioned_acquisition",
    "F12_complete_release_freeze_allowed=false"
  ],
  "bounded_topk_structural_coverage": true,
  "legitimate_temporal_intent": true,
  "candidate_level_relevance": true,
  "candidate_level_context": false,
  "trap_harm_feature_surface": false,
  "promoted_holdout_run": false,
  "f12_implemented": false,
  "ready_for_next_work_package": false
}
```
