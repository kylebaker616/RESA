# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F11
- Status: PARTIAL
- F11 implementation/evaluation: PASS
- E donor-specific causal effect (present-behavior): PASS
- S donor-specific causal effect (this F11 panel): FAIL (valid follows donor; shams not sham-safe)
- History-conditioned acquisition (H×C): FAIL
- Ordinary memory success (reported separately): YES
- Complete functional-memory release candidate: NO
- Architecture label: partial functional-memory architecture
- Selective-governance qualification: FAIL / UNRESOLVED
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-30T10:06:30-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `44bcc2453de30cd769553ed9b4e16ed29c58198a`
- Implementation/evidence commit: `ba94aaddebdbd681b7dca2d628ee7b6157ed40b7`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `experiment(resa-full): run causal state autopsy`
- Suggested report commit message: `docs(P-F11): record milestone report`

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
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` (`2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06`); `DR-2026-08-29-RESA-FULL-002` (`53c9b6699e9fcfbcaeadb595963d27078aa4bddce4c99b1f912ba132347d0585`); `DR-2026-08-29-RESA-FULL-003` (`a5336cda28d40f110d51a095ca81ac3446f52b25d619b4699f21818774cbe127`); `DR-2026-08-29-RESA-FULL-004` (`fa9b31724950ac6df7620fe5425633cc177ebcbde94c9153aa462e574e8fa7d8`)
- Authoritative F08 fallback / F10 selected handoff: `configs/resa_full/f08_fallback_handoff.yaml` SHA-256 `1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7`; checkpoint `artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1/`; F10 report `44bcc2453de30cd769553ed9b4e16ed29c58198a`; F10 evidence `ee4071c998b81e539212ec004ca0905baa41d82d`. F11 loaded this fallback. F09 `selective_use_v1` weights were not loaded.
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader `gated_residual` + `cosine_top1_v1`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_causal.yaml` SHA-256 `7449052a8bd28cdc691f23dc717382f030a8a8ef84b435db727f74bbbe89b276`; chassis seed `0`; `work_package: F11`; `enable_F: false`; `enable_trust_gate: false`; `enable_context_gate: false`; `enable_joint_arbitration: false`; `P_sep` disabled; recency 32; `AlwaysWriteAdmission`; selected reader `always_use_e`; no training; no new preregistration; results remain exploratory. Registration sealed in `artifacts/resa_full/F11/registration.json` SHA-256 `4be3ace0e321a67869c44b4b584ac2c89fd914ed88d87bfdccb6a8cd985176f5` before holdout inspection
- Historical F06-C01 blocker unchanged: `artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json` SHA-256 `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb`
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` through `docs/progress/resa_full/p_f10_report.md`

## Scope completed
- Diagnostic POM causal autopsy and strengthened Acquisition-v1. No training. No F12 naturalistic/release freeze. No governance repair. No R/S/F/admission/retention retuning from F11 holdout.
- Active state classes autopsied: E and S. F and R_state inactive (`f_earned=false`, `r_earned=false`); recorded N/A, not claimed.
- Exact restore, erasure/neutral, wrong-valid donor, matched sham, and component swaps on E; S valid/sham readout swaps with E held. Backbone, current input, and explicit archive held fixed (archive off).
- Acquisition-v1: engineering-holdout `{Z_A, Z_B} × {C, C0}` (N=8), C byte-identical across histories, C0 matched nuisance without the target pair. H-only and C-only attacks. Write-freeze during C, exact pre-C restore, targeted changed-slot mediation, and wrong-valid E donor before C.
- Claims sealed before holdout: predicted H×C interaction **null** under explicit-answer writes; C-alone sufficient for the C probe; write-freeze/pre-C restore/slot mediation remove the new C-dependent retrieval if C persisted. Ordinary memory reported separately from path-dependent learning.
- Distinguishes “old state changes current answer” (E donor transfer) from “old state changes how C is persistently encoded” (not shown).
- P-F12 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | 32 slots × 1024-d K/V float32; 262400 logical bytes |
| Cpsi consolidator | ON (frozen) | F04 `learned_boundary` |
| S context/access state | ON (frozen operator) | F05 GDN2; 128 logical bytes; freeze_S true; not S→E addressing |
| Context gate | OFF | `enable_context_gate: false` |
| Trust/null gate | OFF (not earned) | `enable_trust_gate: false`; deployed `always_use_e` |
| Admission | ON | `AlwaysWriteAdmission` |
| Retention | ON | inherited recency over 32 slots |
| F fast-plastic state | OFF | `enable_F: false`; 0 bytes; not autopsied as active |
| Joint arbitration | OFF | `enable_joint_arbitration: false` |
| External archive | OFF | held fixed / disabled |
| Reader interface | ON (frozen) | F02-R01 `gated_residual` + `cosine_top1_v1` |
| P_sep | OFF | `p_sep_enabled: false` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `configs/resa_full/phase_causal.yaml` | add | F11 pin copied from F08/F10 fallback |
| `src/pom_resa_full/config.py` | update | shared F10/F11 F08-fallback eval loader |
| `src/pom_resa_full/training/curriculum.py` | update | Acquisition-v1 holdout cases; no later_probe |
| `src/pom_resa_full/eval/acquisition.py` | update | crossed C/C0, freeze, restore, slot mediation |
| `src/pom_resa_full/eval/causal.py` | add | E/S donor matrix; F/R N/A |
| `src/pom_resa_full/f11_runner.py` | add | no-training autopsy + Acquisition-v1 |
| `src/pom_resa_full/cli.py` | update | `run-causal` |
| `scripts/resa_full/run_f11.py` | add | CLI wrapper |
| `tests/test_f11_causal.py` | add | F11 pin, inactive F/R, sealed claims, no future probes |
| `tests/test_f10_lifecycle.py` | update | F10 no longer fences acquisition behind a raise |
| `artifacts/resa_full/F11/*` | add | required CSVs, registration, summary, hard-reset |
| `docs/evidence/resa_full/F11_causal_note.md` | add | required causal note |
| `artifacts/resa_full/resource_ledger.json` | update | F11 scientific hours; charged USD pending |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F11/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 200 files already formatted | `artifacts/resa_full/F11/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: 96 source files | `artifacts/resa_full/F11/quality_gates.txt` |
| `uv run pytest -q` | 0 | 218 passed | `artifacts/resa_full/F11/quality_gates.txt` |
| `uv run python -m pom_resa_full run-causal --config configs/resa_full/phase_causal.yaml --out artifacts/resa_full/F11` | 0 | `impl=PASS`; `status=PARTIAL`; acquisition `FAIL` | `artifacts/resa_full/F11/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| F08 fallback inheritance | PASS | handoff SHA-256 `1844daa5…470b7`; F09/F06/F07 learned weights not loaded |
| No training | PASS | `registration.json` `no_training: true` |
| F / R_state inactive | PASS | not claimed; N/A rows in donor matrix |
| Registration before holdout | PASS | `holdout_inspected=false` at seal; predicted H×C null |
| Oracle canary | PASS | 8/8 |
| E exact / wrong-valid / sham / neutralize / component-swap | PASS | wrong-valid follow **1.0**; sham follow **0.0**; erase retrieval **0** |
| S valid donor readout | recorded | valid follow **1.0** |
| S matched sham | FAIL (this panel) | sham follow **1.0**; not sham-safe; F11 does not re-earn SQUAL |
| Acquisition H×C interaction | FAIL | mean Δ_A=0.875, Δ_B=0.875, Δ_A−Δ_B=**0.0**; schema interaction −0.125 |
| C-only / H-only attacks | recorded | C-alone sufficient **0.875**; H-only C-probe **0.0** |
| Write-freeze / pre-C restore / slot mediation | recorded | each removes new C retrieval at **0.875** (C persistence, not H×C) |
| Fresh-process restore | PASS | parent=worker `23b3f353…4fd4`; `use_cache=false`; hidden `[]` |
| Future-probe leakage | PASS | all Acquisition-v1 `later_probe=false` |
| Historical F06-C01 | PASS (unchanged) | SHA-256 `e7606cdb…4463cb` |
| `uv run pytest -q` | PASS | 218 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | F11 trains nothing; backbone checksum path unchanged |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; hard boundary |
| Canonical state complete for every active state class | PASS | E+S; F 0; R_state 0 |
| Fresh-process restore works | PASS | hard-reset hash match |
| Static parameters distinguished from trajectory state | PASS | Cpsi/GDN2/reader/router static |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | R_state 0 |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 |
| Canonical confirmatory fixture firewall intact | PASS | engineering-holdout namespace; confirmatory not opened |
| Future-probe leakage firewall intact | PASS | `assert_no_future_probe` |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F11/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental **$14.85** of $200; F11 scientific `charged_usd=0` pending |
| Canonical RESA artifacts not overwritten | PASS | F06-C01 unchanged; F08 hashes unchanged |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / (hard-reset snapshot tensors hashed)
- S logical / serialized bytes: 128
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none
- Total logical bytes: **262528**
- Parent/child state hash examples: hard-reset `23b3f353cfc0533915b61f5ddf5ef6365a52cd25f665be6d9581c4dcffdb4fd4`
- Hidden-carrier scan result: `PASS_declared_only`; undeclared `[]` on hard-reset parent/worker

## Training graph and mechanism metadata
- Trainable parameters by module: **0**; F11 is evaluation-only
- Frozen parameters verified: decoder frozen; router/Cpsi/GDN2 frozen; F not instantiated; F09 controller not loaded
- TBPTT horizon: 1 (unused)
- Detach sites: `hard_boundary`, `workspace`
- Active losses: none
- Training-only state excluded: no optimizer

## Functional results
Held-out engineering fixtures, CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; E/S/Cpsi float32. Exploratory; not confirmatory.

**Present-behavior (old state changes current answer).** E wrong-valid donor transfers donor retrieval (follow 1.0) and does not keep the recipient target; matched random-same-shape sham follow 0.0; neutralize/erase does not retrieve the erased binding. This is ordinary episodic retrieval transfer after hard reset, not acquisition.

**S.** Valid S_A/S_B swaps produce the registered readout label (follow 1.0) with E hash unchanged on those rows. Matched S shams on this two-row panel also produced the expected label (follow 1.0), so F11 does **not** treat S as sham-safe causal. F10 SQualification is not re-run here as a substitute.

**Acquisition-v1 (N=8).** Incremental C effect on the C-probe: Δ_A=0.875, Δ_B=0.875, interaction **0.0**. C-alone sufficient 0.875; H-only C-probe 0.0. Schema-composition probe interaction −0.125 (not in the stronger predicted useful direction as a history-conditioned encoding of C). Write-freeze, pre-C restore, and changed-slot mediation each remove the new C-dependent retrieval at 0.875 when live C retrieval succeeded. That is mediation of **C persistence**, not of an H×C encoding policy. `hx_c_claim_earned=false`.

- Wall / accelerator time: 98.975 s / 0.027493 h
- Peak allocated CUDA bytes: 1202695680
- Charged cost: $0.00 pending_user_observed_billing; last user-observed RunPod total **$14.85**

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS (ordinary) | oracle 8/8; C-probe Δ 0.875 both histories |
| Multi-binding / interference | N/A (not F11 earn axis) | inherited F10 |
| Selective revision | N/A | Cpsi frozen; not retuned |
| Contextual retrieval | N/A as S→E | context gate off |
| Null/trust suppression | FAIL (inherited) | always_use_e; not repaired |
| Admission/retention | inherited recency | not learned |
| F complementary utility | N/A | F off |
| Hard restore | PASS | fresh-process hash match |
| Donor/component intervention | PASS for E present-behavior; S sham-safe FAIL on this panel | donor_matrix.csv |
| History-conditioned acquisition | FAIL | interaction 0.0; C-alone sufficient |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency (stronger POM / Acquisition claim): **history-conditioned acquisition**. The incremental effect of C does not differ by inherited history (Δ_A−Δ_B=0). C-only already solves the C-probe. Write-freeze/pre-C restore remove C retrieval, showing C wrote a persistent E update, not that inherited organization changed the update rule.
- Reader: frozen F02-R01; oracle 8/8
- Key geometry: not re-earned; P_sep remains disabled
- E writer/router: explicit-answer `write_binding` stores C’s last-token answer independently of H; predicted null interaction confirmed
- Cpsi: frozen; not the H×C mechanism
- S: valid readout follows donor; F11 sham panel not sham-safe; context gate off so S does not condition E writes
- R/governance: unresolved; not deployed
- Admission/retention: recency; not claimed as learned
- F: inactive
- Unresolved interaction: selective memory-use governance remains a release-candidate blocker (F06-C01 unchanged). Acquisition failure additionally blocks the stronger path-dependent-learning claim. Ordinary E memory remains.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 | 0.027493 | 0.74 quoted; not used to invent USD | 0.00 pending_user_observed_billing | 1202695680 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.979727
- Cumulative track rental spend: **$14.85** (F11 scientific USD not estimated)
- Active hard ceiling: $200
- Remaining authorization: Stage D $135.15 of $150; hard-stop remaining $185.15
- Any RunPod use after the $14.85 observation remains `pending_user_observed_billing`

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Causal pin | `configs/resa_full/phase_causal.yaml` | 7139 | `7449052a8bd28cdc691f23dc717382f030a8a8ef84b435db727f74bbbe89b276` | yes | F11 eval pin |
| Registration | `artifacts/resa_full/F11/registration.json` | 1881 | `4be3ace0e321a67869c44b4b584ac2c89fd914ed88d87bfdccb6a8cd985176f5` | yes | sealed before holdout |
| Donor matrix | `artifacts/resa_full/F11/donor_matrix.csv` | 2012 | `8fa5e36d7ef154ebe862a59783807821215ae9d95a0964759a3dcd9c83e5eb6e` | yes | required |
| Acquisition interaction | `artifacts/resa_full/F11/acquisition_interaction.csv` | 1007 | `85b243a44c50029b5274af55c12679272b136324536c246680063b4bf2f35167` | yes | required |
| Mediation controls | `artifacts/resa_full/F11/mediation_controls.csv` | 474 | `daf15153fdd92bbc81cb02d8b520f4dc2b9172743aa86ee5418d6c29df2ad7d1` | yes | required |
| Causal note | `docs/evidence/resa_full/F11_causal_note.md` | 532 | `4f3377f3305e6d48060fa21908e7aa37b09c341ce4cff18a5dcc926cb7415158` | yes | required |
| Summary | `artifacts/resa_full/F11/summary.json` | 3520 | `4f55a5065910af41bf720fce5ff72cb9404516f62246f35488adcb9b8d96a6ee` | yes | sealed metrics |
| Manifest | `artifacts/resa_full/F11/manifest.json` | 2276 | `13a82042362d06fe48d0aa5c7bc1f1177a58732394b40ce4ce867f67bc67738e` | yes | hash list |
| Quality gates | `artifacts/resa_full/F11/quality_gates.txt` | 214 | `3dc47e5afce95af953dbfaad7011092f63f0560d31e27d61a326ce520839b124` | yes | ruff/mypy/pytest |
| Hard-reset snapshot | `artifacts/resa_full/F11/hard_reset_snapshot/state.json` | 1381 | `34a19234432f7a6587c28db06e236f48c4de4425f1ac9f99b0311c81681c5543` | yes | E+S census |
| Hard-reset worker | `artifacts/resa_full/F11/hard_reset_worker/worker_result.json` | 856 | `efbf2dca4af38292a6433b4b1638d1629cc22d02736cb6867e9efd53857a4863` | yes | fresh-process restore |
| Historical F06-C01 | `artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json` | 1502 | `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb` | yes | unchanged |
| Resource ledger | `artifacts/resa_full/resource_ledger.json` | 27547 | `8c0f180b40f32ebb8a150246335b502ab7d61d5a40e8e96473ba26bc2a50f180` | yes | F11 hours + pending USD |

## Deviations / decisions
- Deviation: F and R_state were not donor-swapped as active classes.
- Why required: F08-C01 / F09 / F10 `f_earned=false` and `r_earned=false`; swapping inactive classes would not be a claimed causal carrier.
- Scientific impact: autopsy covers E and S only; Acquisition uses explicit-answer E writes (the deployed write path).
- Was it authorized before affected held-out outputs were inspected?: yes; registration listed inactive classes and predicted null H×C under explicit-answer writes.
- Decision-record ID: none new; exploratory; no confirmatory promotion.
- No novel numeric Acquisition success threshold was invented after inspection; H×C remains unearned because interaction is 0 and C-alone is sufficient.

## Gate decision
- F11 implementation/evaluation: **PASS**
- Work-package acceptance: **PARTIAL**
- E donor-specific causal effect: **PASS** (present-behavior transfer after hard reset)
- History-conditioned acquisition: **FAIL** (no H×C interaction; not path-dependent learning)
- Ordinary memory: **success, reported separately** (oracle 8/8; C persists and is freeze/restore/slot mediated)
- Complete functional-memory release candidate: **NO**
- Evidence: required artifacts exist; no training; F09/F06/F07 weights not loaded; donor E works; Acquisition mediation of C persistence exists; stronger Acquisition claim not earned
- What this does **not** establish: inherited organization changing how C is encoded; S sham-safe causal use on this F11 panel; selective memory-use; F complementarity; a complete functional-memory release candidate

## Next-step readiness
- Ready for next work package: yes, subject to the P-F12 gate, with the limitation that F12 must not freeze a complete functional-memory release candidate while governance and Acquisition remain unearned
- Authorized next work package, if yes: P-F12 (naturalistic generalization / package), only as a **partial** architecture freeze matching this evidence
- Blocking items: H×C acquisition unearned; `selective_memory_use_governance` unresolved; F not earned; S not re-earned as sham-safe on this panel
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F11",
  "status": "PARTIAL",
  "f11_implementation_evaluation": "PASS",
  "donor_causal_e": "PASS",
  "donor_causal_s": "FAIL",
  "history_conditioned_acquisition": "FAIL",
  "ordinary_memory_success": true,
  "complete_functional_memory_release_candidate": false,
  "architecture_label": "partial functional-memory architecture",
  "starting_commit": "44bcc2453de30cd769553ed9b4e16ed29c58198a",
  "implementation_or_evidence_commit": "ba94aaddebdbd681b7dca2d628ee7b6157ed40b7",
  "working_tree_clean": true,
  "active_features": {
    "E": true,
    "Cpsi": true,
    "S": true,
    "enable_context_gate": false,
    "enable_trust_gate": false,
    "r_earned": false,
    "selected_reader_policy": "always_use_e",
    "selected_capacity_policy": "recency",
    "enable_F": false,
    "enable_joint_arbitration": false,
    "P_sep": false
  },
  "state_bytes": {"E": 262400, "S": 128, "F": 0, "R_state": 0, "total": 262528},
  "resource_delta": {
    "accelerator_hours": 0.027493,
    "rental_usd": 0.0,
    "charged_usd_status": "pending_user_observed_billing",
    "cumulative_rental_usd": 14.85
  },
  "first_failing_dependency": "history-conditioned acquisition (H×C interaction not earned)",
  "deviations": ["F and R_state inactive; not claimed as causal carriers"],
  "blockers": ["history_conditioned_acquisition", "selective_memory_use_governance"],
  "ready_for_next_work_package": true
}
```
