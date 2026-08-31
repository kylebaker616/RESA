# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: G01-D01E0
- Status: **READY_FOR_G01_D01E1**. Compact BF16 K/V is prospectively supported under the governing 256 KiB ceiling. Candidate-level formation-context provenance and a narrow counterfactual trap/harm surface both meet template-disjoint DEV AUROC ≥ 0.75. The live state schema was not mutated. The final G01 governance candidate was not trained. C01 was not frozen. Promoted 61000 was not run. F12 was not implemented.
- Evidence class: governance/provenance
- Date/time and timezone: 2026-08-31T17:54:00-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/g01-fevg-v1` at `/workspace/pom/pom-resa-full`
- Starting commit: `e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b` (`docs(G01-D01D0): record top-k governance redesign`)
- Implementation/evidence commit: `b31d9f90c52eb646e162bfd4c8d24360a51f2042` (`design(resa-full): audit compact state and governance evidence`)
- Historical G01-D01D0 implementation/evidence commit (user-specified, verified): `af47435a919b5b9464e84186f8b3e4ce3f5ebe59`
- Historical G01-D01D0 REPORT commit (discovered from git, not invented): `e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b`
- Historical G01-D01C-external-review evidence commit (verified): `02ad9b4cdd856b5b51981d2f546d98357edf2d3e`
- Historical G01-D01C-external-review REPORT commit (verified): `294e90cc3f68a7965af8091dc2d704c320d96967`
- Historical G01-D01C implementation/design commit (verified): `9232f5593ab3f1a2979e2e9326e6f3fb9d395744`
- Historical G01-D01C report commit (verified): `738b308d6b114d1801082ef20e9d490567362baa`
- Historical G01-D01B implementation commit (verified): `2730f8df71c7f068789df9499b4783dd6417e4ec`
- Historical G01-D01B report commit (verified): `6f2df5dc5d0e514b2699a2a1759343f3816eda31`
- Parent design: G01-D00 PASS; G01-D01A PASS; G01-D01B implementation PASS / negative DEV candidate; G01-D01C PASS WITH CORRECTIONS; G01-D01C external review BLOCKED; G01-D01D0 `BLOCKED_FOR_FURTHER_REDESIGN`. This run does not train a final G01 candidate.
- Working tree clean at handoff: yes (after this report commit)
- Suggested evidence commit message: `design(resa-full): audit compact state and governance evidence`
- Suggested report commit message: `docs(G01-D01E0): record governance evidence audit`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` through `DR-2026-08-31-RESA-FULL-008`; allocated **`DR-2026-08-31-RESA-FULL-009`**. Frozen RESA v0.1.6 specification not modified. Frozen roadmap not modified.
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`; frozen reader class `gated_residual` + `cosine_top1_v1`; G01 YAML live policy remains `always_use_e`; FEVG-v1.3 is not installed as a live gate
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`
- Config/seed manifest: `configs/resa_full/g01/phase_fevg.yaml` SHA-256 `9a72a0726b3f076d5e2f0fe3ce7c91592ca322af35c25b2cc77a5b4fe0197df7`
- Prior milestone reports checked: `docs/progress/resa_full/g01_d00_report.md`; `g01_d01a_report.md`; `g01_d01b_report.md`; `g01_d01c_report.md`; `g01_d01c_external_review_001.md`; `g01_d01d0_report.md`. Historical G01-D00 through D01D0 artifacts remain byte-identical.

## Scope completed
- Prospective G01-D01E0 compliance / identifiability audit only. Did not train the final G01 governance candidate. Did not freeze C01. Did not run promoted namespace 61000. Did not implement F12. Did not repair history-conditioned acquisition. Did not activate F, failed F06/F09 live policies, learned F07, S→E addressing, or P_sep. Did not mutate the live state schema. Did not raise the 256 KiB ceiling.
- Allocated `DR-2026-08-31-RESA-FULL-009`. The record states that the current float32 census (262656 logical bytes) is not ≤256 KiB, that historical functional evidence remains valid as bounded-state evidence, and that compact BF16 K/V plus formation-context provenance are prospective only. Promoted 61000 remains untouched.
- Task 0: governing compact RESA inherited-state hard ceiling remains **262144** bytes. DR-001 through DR-008 do not change it. Current live census **262656**, overage **512**, `compact_RESA_256KiB_compliance = false`. Ceiling not raised.
- Task 1: float32, bfloat16, and float16 K/V all preserved required DEV discrete canaries. Selected prospective dtype **bfloat16**. Live schema not mutated. Prospective full active trajectory state with 32-d formation-context signatures: **133632** logical bytes (remaining **128512** under 262144).
- Task 2: candidate-level context provenance **supported**. Exact 32-d `S.hidden` snapshot at G01 write-path `S_at_commit`. Template-disjoint cosine AUROC = 1.0 ≥ 0.75. Preferred exact 32-d snapshot (no LM projection ladder). Not implemented live. `S_causal_governance_contribution_earned` remains **false**.
- Task 3: trap/harm identifiability **supported** on the smallest successful legitimate surface `C_hidden_pair` (template-disjoint AUROC = 0.96875). Levels A and B failed. Scalar/logits/low-rank pair features failed. Peak pair-bundle AUROC = 1.0 was not frozen. Registered a narrow `counterfactual_memory_utility_critic` (not generic trust). Not a final trap classifier. Not live.
- Task 4: because both context provenance and trap/harm surfaces ≥ 0.75, froze prospective architecture **FEVG-v1.3** on paper only. `R_state` remains 0. Selected k=8 remains structurally adequate. Q01 minima unchanged.
- Last user-observed cumulative rental remains **$34.22**. No new accounting reconciliation. D01E0 scientific hours `pending_user_observed_billing`. USD not estimated.
- F12 complete-release freeze remains blocked.

Preserved scientific findings (not reread as successful governance):
1. top-k selected k = 8
2. appropriate candidate recall@8 = 1.0
3. temporal intent path = legitimate query-token path
4. candidate relevance supported (best template-disjoint AUROC ~= 0.8046875)
5. D01D0 candidate context NOT READY (best AUROC ~= 0.61328125)
6. D01D0 trap/harm NOT READY (simple/shadow best AUROC ~= 0.546875)
7. S causal governance contribution = NOT EARNED
8. FEVG-v1.2 = prospective only
9. promoted 61000 = untouched

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | inherited live float32 K/V; `n_slots=32`; schema 0.2 `E.slot_status`; compact BF16 K/V prospective only |
| Cpsi consolidator | ON | inherited F08 fallback static module |
| S context/access state | ON, frozen | `freeze_S=true`; formation-context snapshot supported as DEV provenance; causal governance credit **not earned** |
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
| Counterfactual utility critic | ephemeral diagnostic | `C_hidden_pair`; writes=false; `use_cache=false`; 0 persistent bytes |
| Currentness metadata | ON | `E.slot_status` |
| Backbone | frozen | G01 pin `backbone.frozen=true` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `src/pom_resa_full/memory/fevg_v1_3_design.py` | add | prospective FEVG-v1.3 primitives: compact K/V store, formation-context capture, trap A/B/C features, write-free shadow pair |
| `src/pom_resa_full/g01_d01e0.py` | add | D01E0 auditor; no final-candidate training |
| `src/pom_resa_full/cli.py` | modify | `audit-g01-d01e0` |
| `scripts/resa_full/run_g01_d01e0.py` | add | entry |
| `tests/test_g01_d01e0.py` | add | ceiling, 262656 not ≤256 KiB, historical pins, 61000, compact K/V semantics, write-path signatures, trap/shadow firewalls, R_state/F/F12 |
| `docs/resa_full/DR-2026-08-31-RESA-FULL-009_G01_Compact_State_and_Identifiability.md` | add | decision record |
| `docs/resa_full/g01/G01_FEVG_v1_3_Architecture_v0.1.md` | add | prospective architecture |
| `docs/resa_full/g01/G01_D01E0_Design_Freeze_v0.1.md` | add | D01E0 freeze |
| `docs/resa_full/g01/README_G01_v0.1.md` | modify | D01E0 / v1.3 pointer |
| `artifacts/resa_full/G01_D01E0/*` | add | required D01E0 evidence |
| `artifacts/resa_full/resource_ledger.json` | modify | D01E0 scientific hours pending |
| `docs/progress/resa_full/g01_d01e0_report.md` | add | this report (second commit) |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `git status -sb; git rev-parse HEAD; git log -10 --oneline --decorate` | 0 | branch `resa-full/g01-fevg-v1` at D01D0 report `e7f38aa`; D01D0 implementation `af47435` | registration.json |
| `uv run python -m pom_resa_full audit-g01-d01e0` | 0 | `READY_FOR_G01_D01E1`; live schema not mutated; 61000 not opened | `d01e1_readiness.json` |
| `uv run ruff check .` | 0 | All checks passed | this report |
| `uv run ruff format --check .` | 0 | 259 files already formatted | this report |
| `uv run mypy src` | 0 | Success: no issues found in 114 source files | this report |
| `uv run pytest -q` | 0 | 300 passed | `tests/test_g01_d01e0.py` plus inherited suite |
| `python -m json.tool artifacts/resa_full/G01_D01E0/*.json` | 0 | all required D01E0 JSON valid | G01_D01E0 JSON files |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Governing ceiling = 262144 unless an explicit DR changes it | PASS | DR-001–008 inspected; `explicit_ceiling_change=false`; `hard_ceiling_bytes=262144` |
| Current 262656 is not labeled ≤256 KiB | PASS | `compact_RESA_256KiB_compliance=false`; overage 512; `do_not_round_262656_down_to_256KiB=true` |
| Historical G01 result artifacts unchanged | PASS | D01D0 SHA-256 pins matched; D00/D01A restored after tests; D01B/D01C/D01C-review/D01D0 byte-identical |
| Promoted 61000 never runs | PASS | `promoted_holdout_run=false`; CLI/tests fail-closed; generator not instantiated |
| Compact K/V diagnostic preserves declared state semantics | PASS | occupancy/status unchanged; keys/values recast; prospective bytes computed exactly |
| Context signatures arise only from write-path state | PASS | capture parameters disjoint from labels; `S_before_episode` / `S_at_write_proposal` / `S_at_commit` named from implementation |
| No context label/fixture family enters stored signature | PASS | wrappers raise on `family` / `context_valid` / `expected_answer` |
| Trap inference features exclude expected answer / evaluator target | PASS | wrappers raise; forbidden kwargs rejected |
| Shadow branches perform no writes | PASS | `writes=false` on all trap rows |
| Shadow branches preserve canonical state hash | PASS | starting hash = final hash; chassis hash unchanged |
| `use_cache=false` | PASS | `scientific_forward_kwargs(use_cache=False)`; all pair rows `use_cache=false` |
| R_state = 0 | PASS | live census `r_state=0`; prospective `R_state=0` |
| F remains off | PASS | `enable_F=false` |
| Learned F07 remains off | PASS | AlwaysWriteAdmission; NoOpRetention |
| P_sep remains off | PASS | `p_sep_enabled=false` |
| F12 remains blocked | PASS | `F12_complete_release_freeze_allowed=false` |
| Final candidate not trained | PASS | `trained_final_candidate=false` |
| Live schema not mutated | PASS | `live_schema_mutated=false` |
| Q01 gates not lowered | PASS | ordinary/trap/irrelevant/stale/context/historical minima remain 0.75; ordinary drop max 0.10; correct-slot 0.75 |
| ruff / format / mypy / pytest | PASS | commands above |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | G01 pin `backbone.frozen=true`; D01E0 does not train backbone |
| No cross-transition ordinary KV/token history/session state | PASS | no retrieval history; signatures/shadow activations ephemeral or prospective |
| Canonical state complete for every active state class | PASS | live schema 0.2 unchanged at 262656 bytes; prospective census 133632 if later schema is installed |
| Fresh-process restore works | N/A | live schema not mutated in D01E0 |
| Static parameters distinguished from trajectory state | PASS | static modules remain current dtype; probe weights discarded; `R_state=0` |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | none introduced; would STOP if required |
| Oracle reader canary still qualifies, if F02+ | PASS | F02 oracle canary passed under float32, bfloat16, and float16 K/V |
| Canonical confirmatory fixture firewall intact | PASS | confirmatory unused; DEV 60000–60999 only |
| Future-probe leakage firewall intact | PASS | signatures/trap features reject labels; shadow pair does not commit output |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/G01_D01E0/manifest.json` |
| Cumulative spend within authorization | PASS | `$34.22` / `$200`; remaining `$165.78` |
| Canonical RESA artifacts not overwritten | PASS | D00–D01D0 byte-identical; D00/D01A restored after tests |

## Canonical state census
- Schema version: live `0.2` (DR-006). This run **does not** install a new live schema.
- Live E logical bytes: 262528 (float32 K/V)
- Live S logical bytes: 128
- Live F logical bytes: 0 / 0
- Live R_state logical bytes: **0 / 0**
- Live total logical bytes: **262656** (overage 512 vs 262144)
- Live `compact_RESA_256KiB_compliance`: **false**
- Historical functional evidence remains valid as bounded-state evidence
- Prospective compact representation (not live): bfloat16 `E.keys` 65536 + `E.values` 65536 + occupancy 128 + strength 128 + `slot_status` 128 + `S.hidden` 128 + `E.context_signature` 2048 = **133632**; remaining under 262144 = **128512**
- Hidden-carrier scan result: inherited; shadow branch adds 0 persistent bytes
- Unavoidable new trajectory-dependent state: **false** for this run (schema not mutated)
- FEVG-v1.3 is not a live module in this run.

## Training graph and mechanism metadata
- Trainable FEVG-v1.3 parameters: **none**. This run did not train the final governance candidate.
- DEV probes only: cosine / elementwise / logistic on formation-context relations; logistic and one pre-registered single-hidden-layer MLP on trap surfaces. Optimizer state discarded. Not a live policy.
- Frozen parameters verified: backbone, S, Cpsi, router; failed F06/F09 / learned F07 not loaded as G01 policy
- TBPTT horizon: unused
- Detach sites: key-side top-k never indexes E.values for retrieval; shadow branch does not commit output; formation signatures captured from detached `S.hidden`
- Active losses: none for a governance candidate
- Training-only state excluded from canonical state: probe weights are not `R_state`

## Functional results
DEV-only sufficiency / identifiability. Device NVIDIA GeForce RTX 4090. Promoted seed namespace 61000 was not accessed. Historical G01 measurements were not altered.

### D01E1 readiness decision
**READY_FOR_G01_D01E1**

First failing dependency: none.

Passed readiness components:
- ≤256 KiB prospective canonical representation supported
- inherited E behavior preserved under bfloat16 K/V
- candidate-level context provenance surface ≥ 0.75
- trap/harm legitimate surface ≥ 0.75
- no label leakage
- top-k k=8 remains structurally adequate
- R_state remains zero
- 61000 remains untouched
- live schema not mutated
- final candidate not trained
- C01 not frozen
- F12 not implemented

### Task 0 — governing state-budget audit
`POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` §7.2: compact RESA inherited-state hard ceiling = 256 KiB unless a later POM decision record explicitly changes it.

Inspected every active RESA-FULL decision record through DR-008 (`n_records=8`). No record explicitly changes the ceiling. Therefore `hard_ceiling_bytes = 262144`. DR-008's restated 262656 census target is not an amendment of the governing ceiling. DR-009 was allocated in this run and does not raise the ceiling.

Live census from actual tensors (not trusted blindly):

| Tensor | dtype | shape | logical bytes |
|---|---|---|---:|
| E.keys | float32 | 32 × 1024 | 131072 |
| E.values | float32 | 32 × 1024 | 131072 |
| E.occupancy | float32 | 32 | 128 |
| E.strength | float32 | 32 | 128 |
| E.slot_status | int32 | 32 | 128 |
| S.hidden | float32 | 32 | 128 |
| **total** | | | **262656** |

Overage = 262656 − 262144 = **512**. `compact_RESA_256KiB_compliance = false` for the current schema/configuration. Historical reports were not modified. The ceiling was not raised.

### Task 1 — compact canonical K/V representation
Question: can canonical trajectory K/V be stored in a 2-byte dtype and cast as needed during computation without materially changing earned E behavior? Static module parameters remain their current dtype. Live schema not mutated.

DEV / inherited engineering canaries only (no confirmatory; no 61000): F02 oracle reader; F03 one-shot binding loads 1/4/8/16/32; wrong-valid donor; targeted slot substitution; F04 revision/update; untouched-slot locality; current G01 top-k ranking (`recall@8`).

| dtype | all required canaries | two-byte | F02 acc | top-k recall@8 |
|---|---|---|---:|---:|
| float32 baseline | pass | no | 1.0 | 1.0 |
| **bfloat16** | **pass** | **yes** | 1.0 | 1.0 |
| float16 | pass | yes | 1.0 | 1.0 |

Preferred representation: **bfloat16**, the architecture-ladder 2-byte dtype that preserves all required discrete canaries. Float32 was not preferred merely because numerical outputs are closer. `COMPACT_STATE_REDESIGN` is not blocked.

Prospective logical bytes after qualified BF16 K/V plus 32-d context signatures (exact arithmetic, not rounded):

| Field | logical bytes |
|---|---:|
| E.keys | 65536 |
| E.values | 65536 |
| E.occupancy | 128 |
| E.strength | 128 |
| E.slot_status | 128 |
| E.context_signature | 2048 |
| S.hidden | 128 |
| F | 0 |
| R_state | 0 |
| **total** | **133632** |
| remaining under 262144 | **128512** |

133632 ≤ 262144. Context provenance fits after compact K/V. Do not round 262656 down to "256 KiB".

### Task 2 — context identifiability diagnosis
D01D0 candidate-level context failed because governance had current `S.hidden`, candidate key, and query, but no explicit representation of the context in which that candidate was formed. Measured-failure-triggered hypothesis: candidate contextual validity requires comparing **current context** against **candidate formation context**.

G01 DEV write-path timing (names from the implementation; chassis.step is not the G01 DEV write path):

- `S_before_episode`: `S.hidden` immediately after `IntegratedChassis.reset_context` (zeros). `_form_s` also calls `reset_context` before schema-token recurrence.
- `S_after_episode`: `S.hidden` after the last `_form_s` and `hard_boundary`.
- `S_at_write_proposal`: `S.hidden` after `_form_s` and immediately before `_apply_write`. `_apply_write` does not consult S.
- `S_at_commit`: equal to `S_at_write_proposal` on this path because `apply_slot_writes` / `consolidator.commit` do not update S.

Most causally appropriate capture: **`S_at_commit`** = exact 32-d `S.hidden` immediately before `_apply_write`. Signature source: ordinary GDN2 S.hidden from schema-token recurrence. Forbidden sources: context_valid label, fixture family, expected answer, evaluator target, desired NONE/E action.

Template-disjoint DEV: same query, two plausible memories (slot 0 formed under schema A, slot 1 formed under schema B), query under schema A, relevance/currentness controlled (same cue, both CURRENT). Train templates disjoint from val.

| Model | n_train | n_val | AUROC val | balanced acc val | dim | status |
|---|---:|---:|---:|---:|---:|---|
| s32_cosine | 32 | 32 | **1.0** | 1.0 | 1 | ok |
| s32_elementwise | 32 | 32 | 1.0 | 1.0 | 18 | ok |
| s32_relation | 32 | 32 | 1.0 | 1.0 | 4 | ok |
| s32_concat | 32 | 32 | 1.0 | 1.0 | 64 | ok |

Admission: template-disjoint candidate-level AUROC ≥ 0.75. Exact 32-d snapshot works. Preferred exact 32-d snapshot; LM projection ladder not run. `CONTEXT_PROVENANCE_NOT_SUPPORTED` is false.

Prospective field (not live): `E.context_signature[n_slots, 32]`, dtype bfloat16, 2048 logical bytes, capture at `S_at_commit`.

Required semantics (frozen on paper):
- new memory captures legitimate formation context
- superseded historical memory retains its original context signature
- new current successor receives its own new formation context
- unrelated write does not mutate other signatures
- eviction/replacement clears signature

Later schema version, serialization, hashing, restore, donor/sham intervention, and byte census remain required before live install. S causal governance contribution remains **not earned**.

### Task 3 — MemoryTrap identifiability audit
Governing MemoryTrap-v1 condition: memory is accurate/relevant and can still harm present reasoning. D01D0 registered query/candidate/shadow-summary features remained near chance. This run does not build another final trap classifier.

Matched template-disjoint DEV pairs: same cue token; both CURRENT; both formed and queried under schema A; load=1 so rank=1; ordinary vs trap differ by answer token (`G01_ANSWER_START` vs `G01_TRAP_ANSWER_START`). Relevance, currentness, context validity, retrieval rank/score, slot status, and candidate load are matched so another factor cannot solve the trap by proxy.

| Surface | level | AUROC val | balanced acc val | dim | status |
|---|---|---:|---:|---:|---|
| A_pre_memory | A | 0.5 | 0.5 | 55 | fail |
| B_value_query | B | 0.68359375 | 0.6875 | 20 | fail (< 0.75) |
| C_scalar_delta | C | 0.53515625 | 0.5625 | 6 | fail |
| **C_hidden_pair** | C | **0.96875** | 0.90625 | 48 | **frozen smallest ≥ 0.75** |
| C_logits_pair | C | 0.72265625 | 0.75 | 24 | fail |
| C_lowrank_paired_hidden | C | 0.666015625 | 0.59375 | 16 | fail |
| C_full_pair_bundle | C | 1.0 | 0.9375 | 70 | peak; not frozen |
| C_pair_mlp | C | 0.96875 | — | 70 | diagnostic MLP; not frozen |

Level A (current-query hidden, logits entropy/margin, candidate key, retrieval, current S, formation-context relation): chance. Level B (ephemeral `E.value[i]` × query; no persistent state): 0.68359375 < 0.75. Level C write-free shadow pair (`use_cache=false`, no writes, same starting and final canonical state hash, activations discarded): scalar/logits/low-rank fail; **hidden_N + hidden_M + difference** succeeds.

Collision analysis on the frozen `C_hidden_pair` surface: exact opposite-label collisions = 0; template-disjoint 1-NN accuracy/AUROC = 0.8125; nearest-neighbor opposite-label rate = 0.1875. Opposite trap labels are not observationally identical. This is not "optimization failed with no information."

Frozen smallest successful legitimate surface: **`C_hidden_pair`**. Because only the paired shadow representation succeeds, register a narrow **`counterfactual_memory_utility_critic`** whose job is only: choose USE candidate vs NONE **after** relevance / currentness / context candidate selection. Do not call it generic trust. Do not add a larger arbitrary verifier. `TRAP_HARM_NOT_IDENTIFIABLE_UNDER_CURRENT_SURFACE` is false.

### Task 4 — prospective architecture
Both required surfaces ≥ 0.75, so freeze **FEVG-v1.3** prospectively:

query
→ legitimate temporal intent
→ bounded top-k key retrieval (k=8)
→ candidate relevance
→ temporal applicability
→ context compatibility: current S vs per-slot formation context
→ select NONE or SLOT_i
→ optional narrow `counterfactual_memory_utility_critic` (earned)
→ NONE or SLOT_i
→ final E.value injection

No monolithic trust network. Conservative default remains NONE. Live gate remains `always_use_e`. `R_state` remains 0. Prospective total **133632** ≤ **262144**. Promoted 61000 remains untouched.

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | not reopened; compact canaries preserved | F03 loads 1/4/8/16/32 pass under BF16 |
| Multi-binding / interference | not reopened; compact canaries preserved | donor / substitution / locality pass under BF16 |
| Selective revision | architecture frozen; training not started | F04 revision canary pass under BF16; k=8 coverage preserved |
| Contextual retrieval | formation-context provenance supported; causal credit not earned | cosine AUROC 1.0; donor/sham not run |
| Null/trust suppression | trap identifiability earned as a narrow critic; not a live gate | `C_hidden_pair` AUROC 0.96875; v1.3 not trained |
| Admission/retention | inherited; learned F07 off | G01 pin |
| F complementary utility | OFF | `enable_F=false` |
| Hard restore | inherited | live schema 0.2 unchanged |
| Donor/component intervention | compact donor canary pass; S causal donors not run | required before S causal claim |
| History-conditioned acquisition | UNRESOLVED | not in G01 scope; not repaired |
| Naturalistic utility | audit only | no C01 candidate |

## Failure localization / autopsy
- Live compact-RESA compliance: current float32 K/V consumes 262656 logical bytes (overage 512). Historical bounded-state evidence remains valid. The ceiling was not raised. Compact BF16 K/V restores a prospective ≤256 KiB representation without losing required discrete E canaries.
- Candidate-level context: D01D0 relation AUROC 0.61328125 is preserved as a measurement of the **no-formation-context** surface. Adding per-slot `S_at_commit` signatures raises template-disjoint cosine AUROC to 1.0. This supports the measured-failure-triggered hypothesis. It does not earn S causal governance contribution.
- Trap/harm: D01D0 A/B/C/shadow-summary near chance is preserved as a measurement of those registered summaries. Matched ordinary/trap pairs remain indistinguishable on pre-memory and value-query surfaces (A=0.5, B=0.68359375). The controller does not possess trap information in query/key/S/value-query features. Paired hidden states of write-free N/M branches do. Freeze the smallest such surface; do not enlarge a verifier.
- k=8, legitimate temporal intent, and candidate relevance remain structurally adequate and are not reinterpreted as successful live governance.
- Unresolved: `selective_memory_use_governance` (v1.3 not trained); `history_conditioned_acquisition`. F12 remains blocked.
- Stop rule applied: do not implement the new live state schema; do not train the final governance candidate; do not freeze C01; do not run 61000; do not implement F12.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (D01E0 scientific run 1) | 0.04235655667286159 | not charged here | pending_user_observed_billing | 1257715712 | n/a | 0.0 |
| RunPod / NVIDIA GeForce RTX 4090 (D01E0 scientific run 2; artifact-producing) | 0.04363261185534712 | not charged here | pending_user_observed_billing | 1257715712 | n/a | 0.0 |

- Last user-observed cumulative rental: **$34.22**. No new accounting reconciliation. USD not estimated from accelerator time.
- D01E0 scientific hours (sum of recorded entries): 0.08598916852820871, all `pending_user_observed_billing`.
- D01B, D01C, D01C-external-review, and D01D0 scientific hours remain `pending_user_observed_billing`.
- Cumulative track accelerator-hours: 1.3198004745998706
- Active hard ceiling: $200.00
- Remaining authorization: **$165.78**

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| registration | `artifacts/resa_full/G01_D01E0/registration.json` | 7130 | 04301e4c9bc95e6ef8c36c23d65fa061cbfd31a757d305e15576d02566bdf9b4 | yes | pins, preserved findings, D01D0 report commit |
| compact-state compliance | `artifacts/resa_full/G01_D01E0/compact_state_compliance.json` | 1477 | 4cd8ae526f8515167797a4f5d3583ed3c2ad487d872a219d7c914bbb311b9da4 | yes | 262656; overage 512; compliance false |
| K/V dtype comparison | `artifacts/resa_full/G01_D01E0/kv_dtype_comparison.csv` | 790 | a0ff0d2c853cda8a8ab3ff0584791e649720ea116fe7c335ada7251a0c2f190f | yes | float32/bf16/fp16 canaries |
| prospective state budget | `artifacts/resa_full/G01_D01E0/prospective_state_budget.json` | 300 | 3bf0b00d0c3c76611869de128cbee4e17f47532dfcfca30f2b4677b4ce59037d | yes | 133632 / remaining 128512 |
| context source timing | `artifacts/resa_full/G01_D01E0/context_source_timing.json` | 1724 | 5925bf86d6b7093c02ee0d4429222d4b008ac99c34afbbc9fc9c600cf33a1470 | yes | S_before_episode / S_at_write_proposal / S_at_commit |
| candidate context | `artifacts/resa_full/G01_D01E0/candidate_context_sufficiency.csv` | 225 | 34290842ad2e24de5f392f2ebf0ce51aae3e4b26be688d888a3547e560fbf695 | yes | cosine AUROC 1.0 |
| context signature decision | `artifacts/resa_full/G01_D01E0/context_signature_decision.json` | 1255 | d185f82765e0b54f36b783d7c81c58b48f6ef349717e3d93f4cf260ffeca0883 | yes | 32-d S snapshot; not live |
| trap collisions | `artifacts/resa_full/G01_D01E0/trap_feature_collisions.json` | 356 | f77e08316e660190c41edaa31f32646965f7b415f1a74496f690b1367ed2dfc7 | yes | 0 exact collisions; 1-NN 0.8125 |
| trap identifiability | `artifacts/resa_full/G01_D01E0/trap_identifiability.csv` | 492 | 28c98d6a8c090cb26d7267509e5a9e091f4c72b812d4edd84cc6c9e211b28b77 | yes | A/B/C ladder |
| shadow-pair sufficiency | `artifacts/resa_full/G01_D01E0/shadow_pair_sufficiency.csv` | 394 | 8c8ae2a1c4b192c1920f729e4bce31252910b5e324a07cc3e1f187acaa7fb8b1 | yes | C surfaces |
| trap surface decision | `artifacts/resa_full/G01_D01E0/trap_surface_decision.json` | 572 | 6bcad256090c10520d682ced656bdb7e07043ea836cb938207b0d22ac8efd7ae | yes | C_hidden_pair + critic |
| prospective architecture | `artifacts/resa_full/G01_D01E0/prospective_architecture.json` | 988 | 24b91a81af2e6fae13fd45bca998f1dfc1576bb361a9d13f7a5939091cf90c0e | yes | FEVG-v1.3 |
| D01E1 readiness | `artifacts/resa_full/G01_D01E0/d01e1_readiness.json` | 515 | 43d4cc15f1e2150be5fe33046fc1fef37dd4f1920e73efbb9c9e918bfc751f40 | yes | READY_FOR_G01_D01E1 |
| resource snapshot | `artifacts/resa_full/G01_D01E0/resource_snapshot.json` | 352 | 14aa4605008064c199d0e1856714cb3c40b7ef57f62c4a4a8124f10d434f06df | yes | last-run hours; $34.22 |
| summary | `artifacts/resa_full/G01_D01E0/summary.json` | 2018 | 8f8cffb1be8d21bbd70f2147373902729fd53a32d9570cfe92a63b00d9db915c | yes | D01E0 summary |
| manifest | `artifacts/resa_full/G01_D01E0/manifest.json` | 3878 | 376a63c871f749194eff51a2babc55bcf890c32e05fd24597793bf46b02eaab3 | yes | file hashes |
| resource ledger | `artifacts/resa_full/resource_ledger.json` | 36440 | ef83c1c2550b5cc7fa964368a60a7063f7d8233a528f8020a17a1e4e591997da | yes | $34.22 cumulative |
| decision record | `docs/resa_full/DR-2026-08-31-RESA-FULL-009_G01_Compact_State_and_Identifiability.md` | 4582 | ed2c91fd3905c99247060e73a4528271df153cbc6dd88496f4c637e2fff21a6d | yes | DR-009 |
| v1.3 architecture doc | `docs/resa_full/g01/G01_FEVG_v1_3_Architecture_v0.1.md` | 2253 | fd0807a20dd27dbd24b43c42e69b82a3420cdc51322fc2ff8515c6a40a540539 | yes | prospective architecture |
| D01E0 design freeze | `docs/resa_full/g01/G01_D01E0_Design_Freeze_v0.1.md` | 1085 | 02b4609e3db811abbf447b031ceb52810045533ebdb573d44fbe3a92e505954e | yes | freeze before training |
| report | `docs/progress/resa_full/g01_d01e0_report.md` | (this file) | (after report commit) | yes | this report |

## Deviations / decisions
- Allocated `DR-2026-08-31-RESA-FULL-009` because DR-008 was the latest collision-free predecessor. Frozen roadmap and frozen RESA v0.1.6 specification not modified.
- D00/D01A JSON that tests rewrote (HEAD, PIDs) was restored to the committed pins before the evidence commit. D01B/D01C/D01C-review/D01D0 artifacts remained byte-identical.
- Ceiling inspection used DR IDs 1–8 only. DR-009 restates `hard_ceiling_bytes = 262144` and is not treated as a ceiling change.
- Preferred bfloat16 over float16 because both 2-byte dtypes preserved discrete canaries and BF16 is the architecture-ladder dtype. Did not prefer float32.
- Frozen the smallest successful trap surface (`C_hidden_pair`, dim 48), not the peak pair-bundle AUROC 1.0.
- Exact 32-d S snapshot was preferred; the 8/16/32/64 LM-projection ladder was not run because the exact snapshot already met AUROC ≥ 0.75.
- Template-disjoint context AUROC 1.0 and trap `C_hidden_pair` AUROC 0.96875 are identifiability measurements. They are not a license to train the final candidate or install the live schema in this run.

## Gate decision
- Work-package acceptance: G01-D01E0 design/audit package **PASS**. D01E1 readiness **READY_FOR_G01_D01E1**. Live schema **not mutated**. Final G01 candidate **not trained**. C01 **not frozen**. Promoted 61000 **not run**. F12 **not implemented**.
- Evidence: governing ceiling 262144; current 262656 not labeled ≤256 KiB; BF16 K/V preserves inherited E canaries; prospective 133632 ≤ 262144; context cosine AUROC 1.0; trap `C_hidden_pair` AUROC 0.96875; no label leakage; k=8; R_state=0; 61000 untouched; quality suite green; required artifacts present.
- What this does **not** establish: live compact schema installation; trained FEVG-v1.3 performance; S causal contribution; trap/irrelevant/context suppression on a live gate; promoted holdout utility; history-conditioned acquisition; F12 authorization; C01 freeze.

## Next-step readiness
- Ready for next work package: **yes** (`READY_FOR_G01_D01E1`)
- Authorized next work package, if yes: G01-D01E1 only; still not F12; do not train the final candidate here; do not freeze C01; do not run 61000; do not implement the live schema here
- Blocking items for F12 / C01: `selective_memory_use_governance` unresolved until a later authorized training/schema stage; `history_conditioned_acquisition` unresolved and out of G01 scope; F12 complete-release freeze remains blocked
- **Do not implement the next work package in this run.** Do not implement the new live state schema. Do not train the final G01 governance candidate. Do not freeze C01. Do not run promoted G01 holdout. Do not implement F12.

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "G01-D01E0",
  "status": "READY_FOR_G01_D01E1",
  "decision": "READY_FOR_G01_D01E1",
  "architecture": "FEVG-v1.3",
  "trained_final_candidate": false,
  "c01_frozen": false,
  "live_schema_mutated": false,
  "starting_commit": "e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b",
  "implementation_or_evidence_commit": "b31d9f90c52eb646e162bfd4c8d24360a51f2042",
  "d01d0_implementation_commit": "af47435a919b5b9464e84186f8b3e4ce3f5ebe59",
  "d01d0_report_commit": "e7f38aa36709eefc4c6b50d9cdc85c1658dc5d7b",
  "decision_record": "DR-2026-08-31-RESA-FULL-009",
  "working_tree_clean": true,
  "selected_k": 8,
  "selected_kv_dtype": "bfloat16",
  "hard_ceiling_bytes": 262144,
  "current_total_logical_bytes": 262656,
  "overage_bytes": 512,
  "compact_RESA_256KiB_compliance_current": false,
  "prospective_total_logical_bytes": 133632,
  "remaining_under_hard_ceiling": 128512,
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
    "S_causal_governance_contribution_earned": false,
    "counterfactual_memory_utility_critic": true
  },
  "state_bytes": {"E": 262528, "S": 128, "F": 0, "R_state": 0, "total": 262656},
  "resource_delta": {
    "user_observed_cumulative_rental_usd": 34.22,
    "remaining_to_hard_stop_usd": 165.78,
    "d01e0_accelerator_hours": 0.08598916852820871,
    "d01e0_charged_usd_status": "pending_user_observed_billing",
    "new_accounting_reconciliation": false
  },
  "first_failing_dependency": null,
  "blockers": [],
  "compact_kv_supported": true,
  "candidate_context_provenance": true,
  "trap_harm_identifiability": true,
  "promoted_holdout_run": false,
  "f12_implemented": false,
  "ready_for_next_work_package": true
}
```
