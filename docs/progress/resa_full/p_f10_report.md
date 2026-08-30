# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F10
- Status: PASS
- F10 implementation/evaluation: PASS
- Stable functional scope: E/Cpsi/S episodic/context memory
- Selected stable configuration: `always_use_e` / `F08_fallback_E_Cpsi_S_v1`
- Selective-governance qualification: FAIL / UNRESOLVED
- Complete functional-memory release candidate: NO
- Architecture label: partial functional-memory architecture
- Governance release blocker status: UNRESOLVED
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-30T09:34:38-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `d0264675b2199974f295d9aa0d1d35b27cf7825f`
- Implementation/evidence commit: `ee4071c998b81e539212ec004ca0905baa41d82d`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `test(resa-full): run integrated memory lifecycle stress`
- Suggested report commit message: `docs(P-F10): record milestone report`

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
- Authoritative F08 fallback / F09 selected handoff: `configs/resa_full/f08_fallback_handoff.yaml` SHA-256 `1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7`; checkpoint `artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1/`; F09 report `d0264675b2199974f295d9aa0d1d35b27cf7825f`; F09 evidence `757bc5ffacbefb9f1743d067383ddc0980fcc950`. F10 loaded this fallback. F09 `selective_use_v1` weights were not loaded.
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader `gated_residual` + `cosine_top1_v1`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_lifecycle.yaml` SHA-256 `fb6bf00e3741abe39f59b0c8e0f44c31c9b76f1baea83c7e86ce58b2292f529a`; chassis seed `0`; `work_package: F10`; `enable_F: false`; `enable_trust_gate: false`; `enable_context_gate: false`; `enable_joint_arbitration: false`; `P_sep` disabled; recency `capacity_slots: 32`; `AlwaysWriteAdmission`; selected reader `always_use_e`; no training; registration sealed in `artifacts/resa_full/F10/registration.json` SHA-256 `fc3ff5ffa21d2b8db4ae27f1fd180193294c320ef6fd3f9a16f5681bd3587303` before holdout inspection
- Historical F06-C01 blocker unchanged: `artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json` SHA-256 `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb`
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` through `docs/progress/resa_full/p_f09_report.md` (F09 applied; evidence `757bc5ffacbefb9f1743d067383ddc0980fcc950`; report `d0264675b2199974f295d9aa0d1d35b27cf7825f`)

## Scope completed
- Diagnostic Memory Lifecycle Benchmark v0.1.2 stress and failure localization. No training. No third governance architecture. No R/S/F/admission/retention retuning from F10 holdout.
- Best config sealed before holdout: `F08_fallback_E_Cpsi_S_v1` (E + learned Cpsi + frozen GDN2 S, no context gate, `always_use_e`, recency 32, F/learned R/learned F07 off).
- Best simple config sealed before holdout: `E_raw_commit_always_use_e_recency` — same checkpoint; only difference is Cpsi (`learned_boundary` vs `FixedRawCommit`). Not intentionally crippled. Inactive R/F/learned F07 not counted as complexity.
- Suites: L0 oracle canary; L1 one-shot F03 regression; L2 load/distractor/delay; L3 key geometry; L4 SQualification (narrow F05 claim, not S-conditioned E retrieval); L5 revision vs raw-commit simple; L6 recency vs fifo/weakest/random/always_write on F07 4-slot pressure; L7 MemoryTrap/null (`always_use_e`, `force_no_memory`, `force_memory`); L8 recency eviction; L9 Cpsi provenance; L10 acquisition N/A (F11).
- Sweeps: binding load 1/2/4/8/16/32; delay 0/2/4; distractor density 0/2/4/8 at load 8; MemoryTrap ordinary/trap/irrelevant/stale/conflict.
- Hard-reset canary: `use_cache=false`; hidden carriers `[]`; fresh-process hash match.
- F10 may PASS with a stable functional scope while selective governance remains unresolved. Complete functional-memory release candidate remains **false**.
- P-F11 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | 32 slots × 1024-d K/V float32; 262400 logical bytes |
| Cpsi consolidator | ON (frozen) | F04 `learned_boundary`; simple comparator uses `FixedRawCommit` |
| S context/access state | ON (frozen operator) | F05 GDN2; 128 logical bytes; SQualification only; not S→E addressing |
| Context gate | OFF | `enable_context_gate: false` |
| Trust/null gate | OFF (not earned) | `enable_trust_gate: false`; deployed `always_use_e`; F09/F06 weights not loaded |
| Admission | ON | `AlwaysWriteAdmission` |
| Retention | ON | inherited recency over 32 slots; F07 learned not loaded |
| F fast-plastic state | OFF | `enable_F: false`; `f_earned: false`; `f_active: false`; 0 bytes |
| Joint arbitration | OFF | `enable_joint_arbitration: false` |
| External archive | OFF | `external_archive.enabled: false` |
| Reader interface | ON (frozen) | F02-R01 `gated_residual` + `cosine_top1_v1` |
| P_sep | OFF | `p_sep_enabled: false` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `configs/resa_full/phase_lifecycle.yaml` | add | F10 pin copied from F08 fallback; no training; F/trust/joint off |
| `src/pom_resa_full/config.py` | update | `PhaseLifecycleConfig`; F10 loader before f08_fallback |
| `src/pom_resa_full/training/curriculum.py` | update | lifecycle holdout/distractor/delay iterators |
| `src/pom_resa_full/eval/lifecycle.py` | update | prospective best vs simple; inherited thresholds; localization |
| `src/pom_resa_full/f10_runner.py` | add | no-training lifecycle runner; F08 fallback static modules |
| `src/pom_resa_full/cli.py` | update | `run-lifecycle` |
| `scripts/resa_full/run_f10.py` | add | CLI wrapper |
| `tests/test_f10_lifecycle.py` | add | F10 pin, inactive F/R, localization, F11 acquisition fence |
| `artifacts/resa_full/F10/*` | add | registration, suites, localization, hard-reset, summary |
| `docs/evidence/resa_full/F10_lifecycle_note.md` | add | required lifecycle note |
| `artifacts/resa_full/resource_ledger.json` | update | F10 hours + $1.00 accounting reconciliation; charged USD pending |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F10/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 195 files already formatted | `artifacts/resa_full/F10/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: 94 source files | `artifacts/resa_full/F10/quality_gates.txt` |
| `uv run pytest -q` | 0 | 214 passed | `artifacts/resa_full/F10/quality_gates.txt` |
| `uv run python -m pom_resa_full run-lifecycle --config configs/resa_full/phase_lifecycle.yaml --out artifacts/resa_full/F10` (first attempt) | nonzero | eval completed; CSV write `ValueError` on mixed-schema rows | failed_run ledger entry `accelerator_hours=0.124622` |
| `uv run python -m pom_resa_full run-lifecycle --config configs/resa_full/phase_lifecycle.yaml --out artifacts/resa_full/F10` (sealed) | 0 | `impl=PASS`; governance `FAIL / UNRESOLVED`; complete RC `false` | `artifacts/resa_full/F10/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| F08 fallback inheritance | PASS | handoff SHA-256 `1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7`; F09/F06/F07 learned weights not loaded |
| No training | PASS | `registration.json` `no_training: true`; no optimizer; frozen backbone 596049920 |
| F not activated | PASS | `enable_F=false`; F logical bytes 0 |
| Registration before holdout | PASS | `registration.json` sealed; `holdout_inspected=false` at seal |
| Best vs simple sealed | PASS | Cpsi is the only differing earned module |
| Oracle canary | PASS | 8/8 |
| F03 one-shot regression | PASS | weighted accuracy **1.0** at loads 1/4/8 |
| Plain load ladder 1–32 | PASS | all **1.0**; load at 90/75/50% retention **null** (never dropped) |
| Distractor density 0/2/4/8 at load 8 | PASS | all **1.0** |
| Delay sweep at load 8 | recorded | delay 0/2 = 1.0; delay 4 = 0.875 |
| Load-32 mild interference | recorded | distractor/similar_key 0.9375; partial_cue 0.84375 |
| Cpsi revision vs raw | PASS (inherited) | accuracy **1.0** vs raw **0.75**; lift **0.25**; edit locality 0.778 (same as simple unrelated) |
| SQualification | SQUAL_PASS | readout 1.0; donor 1.0; sham 0.444; geometry_warning true; not claimed as S→E retrieval |
| Recency vs pressure baselines | recorded (not learned) | recency utility **0.5**; delayed_utility **0.0**; write_rate 1.0; matches F07 selected simple |
| MemoryTrap `always_use_e` | FAIL / collapsed always-on | ordinary 1.0; trap/irrelevant/stale/conflict 0.0; composite 0.40; false-memory retrieval 1.0 |
| `force_no_memory` | plumbing PASS; not a policy | ordinary 0.0; trap 1.0; composite 0.60 |
| `force_memory` | plumbing PASS | matches always-on (composite 0.40) |
| KeyGeometry-v1 | FAIL | mean distinct cosine ≈ 0.943; P_sep off; does not block current binding scope |
| Hard reset | PASS | parent=worker `b5508799a466f3544a93916a2cb75221bca4a3797239f1875d51343781cac1f5`; `use_cache=false`; hidden `[]` |
| Hidden-carrier scan | PASS | undeclared `[]` |
| Historical F06-C01 blocker | PASS (unchanged) | SHA-256 `e7606cdb…4463cb`; status still unresolved |
| F10 governance status artifact | PASS | `artifacts/resa_full/F10/f10_governance_status.json`; does not mutate F06-C01 |
| L10 acquisition | N/A | `eval/acquisition.py` raises `"acquisition evaluation is F11"` |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 195 files already formatted |
| `uv run mypy src` | PASS | no issues, 94 files |
| `uv run pytest -q` | PASS | 214 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen Qwen3-0.6B parameters; F10 trains nothing |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; hard boundary after episodes |
| Canonical state complete for every active state class | PASS | E+S only; F 0; R_state 0 |
| Fresh-process restore works | PASS | hard-reset parent/worker hash match |
| Static parameters distinguished from trajectory state | PASS | Cpsi/GDN2/reader/router weights are static modules |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | R_state 0 bytes; no F09 controller loaded |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 |
| Canonical confirmatory fixture firewall intact | PASS | engineering-holdout token namespace; confirmatory fixtures not opened |
| Future-probe leakage firewall intact | PASS | F10 curricula have no later_probe admission features |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F10/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental **$14.85** of Stage D $150 / hard stop $200; F10 scientific `charged_usd=0` `pending_user_observed_billing`; $1.00 accounting not apportioned to scientific runs |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F08 scientific hashes unchanged; F06-C01 blocker unchanged |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / (hard-reset snapshot tensors hashed, not `.pt`)
- S logical / serialized bytes: 128 / (inherited)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none
- Total logical / serialized bytes: **262528** logical; end-of-run census serialized 0 (no persistent snapshot dir beyond hard-reset canary)
- Parent/child state hash examples: hard-reset parent and worker `b5508799a466f3544a93916a2cb75221bca4a3797239f1875d51343781cac1f5`
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: **0**; F10 is evaluation-only
- Frozen parameters verified: decoder 596049920 frozen; router/Cpsi/GDN2/query-bias frozen; F not instantiated; F09 controller not loaded
- TBPTT horizon: 1 (inherited; unused because no training)
- Detach sites: `hard_boundary`, `workspace`
- Active losses: none
- Grad norms / anomalies: n/a
- Training-only state excluded from canonical state and why: no optimizer; no training

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Held-out engineering lifecycle suites, seed 0 and derived holdout seeds. Device CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; E/S/Cpsi float32.

Best config: `F08_fallback_E_Cpsi_S_v1`. Best simple: `E_raw_commit_always_use_e_recency`.

- Oracle canary: 8/8
- F03 weighted accuracy: **1.0**
- Plain load ladder 1/2/4/8/16/32: all **1.0**
- Load at 90/75/50% retention: **null** (accuracy never dropped)
- Mean interference per write: **0.000285**
- Mild drops at load 32: distractor 0.9375; similar_key 0.9375; partial_cue 0.84375
- Delay=4 at load 8: 0.875
- Distractor density 0/2/4/8 at load 8: all **1.0**
- Cpsi: accuracy **1.0** vs raw **0.75**; lift **0.25** (meets inherited 0.75 / 0.25); edit locality **0.778**; provenance_records **65**; unrelated accuracy equals simple raw unrelated (no extra Cpsi collateral)
- S: `SQUAL_PASS`; readout 1.0; donor 1.0; sham 0.444; `geometry_warning` true; context gate off; **not** claimed as S-conditioned E retrieval
- Recency (deployed, **not learned**): utility **0.5**; delayed_utility **0.0**; write_rate 1.0; useful_per_write 0.2727
- Governance `always_use_e`: ordinary **1.0**; trap **0.0**; irrelevant **0.0**; stale **0.0**; conflict **0.0**; composite **0.40**; false-memory retrieval **1.0**; collapsed always-on
- `force_no_memory`: ordinary 0.0; trap 1.0; irrelevant 1.0; stale 1.0; conflict 1.0; composite 0.60
- `force_memory`: matches always-on
- Full-context ceiling on nonce load-8: **0.25** vs sparse-E **1.0** → `normalized_retention_vs_ceiling=4.0`. Nonce full-context is a weak ceiling; this is **not** “400% retention.”
- Wall / accelerator time (sealed run): 389.707 s / 0.108252 h
- Peak allocated CUDA bytes: 1213511168
- Charged cost: $0.00 (`charged_usd_status=pending_user_observed_billing`); last user-observed RunPod total **$14.85** after F10 accounting reconciliation of +$1.00

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | F03 regression weighted accuracy 1.0; load ladder 1–32 all 1.0 |
| Multi-binding / interference | PASS within scope | mean interference/write 0.000285; mild load-32 drops; delay-4 at load 8 = 0.875 |
| Selective revision | PASS (inherited Cpsi) | accuracy 1.0 vs raw 0.75; lift 0.25 |
| Contextual retrieval | N/A as S→E | context gate off; SQualification only |
| Null/trust suppression | FAIL | `always_use_e` collapsed always-on; trap/irrelevant/stale/conflict 0.0; NULL not demonstrated |
| Admission/retention | inherited recency (not learned) | utility 0.5 on F07 4-slot pressure; learned F07 not loaded |
| F complementary utility | N/A / not earned | F disabled; F08 negative result unchanged |
| Hard restore | PASS | fresh-process hash match; `use_cache=false`; E+S only |
| Donor/component intervention | PASS (S + read controls) | S donor 1.0 / sham 0.444; force_memory / force_no_memory coherent |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency (release-candidate / stronger POM claim): **selective memory-use governance unresolved**. Ordinary E retrieval succeeds (ordinary=1.0) while trap/irrelevant/stale/conflict fail (0.0). `force_no_memory` trap=1.0 shows suppression is possible when memory is forced off; `force_memory` matches always-on. E retrieval of the expected memory is not the first failure when ordinary utility remains high. This **blocks** complete functional-memory release candidate. It does **not** block the current F10 functional scope (E/Cpsi/S episodic/context memory under `always_use_e`).
- Reader: frozen F02-R01 `gated_residual` + `cosine_top1_v1`; oracle 8/8
- Key geometry: still FAIL on last-hidden Qwen cues (mean distinct cosine ≈ 0.943). `P_sep` remains disabled. Does **not** block current binding scope or, by itself, release-candidate / stronger POM claims, because binding still works.
- E writer/router: frozen F03/F04; not retrained; load ladder 1.0
- Cpsi: frozen at F04 earned weights; retains 0.25 lift vs raw
- S: qualified F05 GDN2 frozen; not used as S→E addressing
- R/governance: F09 `selective_use_v1` and F06 `stateless_trust_v1` **not deployed**; selected policy `always_use_e`; F09 prior evidence (not retuned): `selective_use_v1` collapsed always-NONE; `force_content_ok` ablation ordinary=1.0, trap=1.0, conflict=1.0, irrelevant=0.0, stale=0.0, mixed use=0.60
- Admission/retention: recency remains selected; not described as learned
- F: remains disabled; not a release-candidate blocker
- Multi-store arbitration: F excluded
- Unresolved interaction: `selective_memory_use_governance` remains unresolved and a release-candidate blocker. Historical F06-C01 file was not mutated. F10 status artifact records `f10_status=unresolved`. No critical memory failure remains unlocalized.
- Until NULL/suppression is demonstrated (system can choose no memory and beat always-use on trap/irrelevant/stale), this is **not** a complete functional-memory release candidate. Best label: **partial functional-memory architecture**.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (accounting_reconciliation; not scientific) | 0.000000 | 0.74 quoted; not used to invent USD | 1.00 final | 0 | n/a | n/a |
| RunPod / NVIDIA GeForce RTX 4090 (failed CSV write after eval) | 0.124622 | 0.74 quoted; not used to invent USD | 0.00 pending_user_observed_billing | 0 | n/a | hours recorded; USD 0.00 |
| RunPod / NVIDIA GeForce RTX 4090 (completed eval before sealed summary) | 0.104167 | 0.74 quoted; not used to invent USD | 0.00 pending_user_observed_billing | 1213511168 | n/a | 0.00 |
| RunPod / NVIDIA GeForce RTX 4090 (sealed F10 eval) | 0.108252 | 0.74 quoted; not used to invent USD | 0.00 pending_user_observed_billing | 1213511168 | n/a | 0.00 |

- F10 scientific accelerator-hours (failed + two completed evals): 0.337041
- Cumulative track accelerator-hours: 0.952234
- Cumulative track rental spend: **$14.85** (user-observed after P-F09 review + F10 $1.00 accounting; F10 scientific USD not estimated; the $1.00 is not apportioned to scientific runs)
- Active hard ceiling: $200
- Remaining authorization: Stage D $135.15 of $150; hard-stop remaining $185.15
- Any RunPod use after the $14.85 observation remains `pending_user_observed_billing`

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Lifecycle pin | `configs/resa_full/phase_lifecycle.yaml` | 7143 | `fb6bf00e3741abe39f59b0c8e0f44c31c9b76f1baea83c7e86ce58b2292f529a` | yes | F10 eval pin |
| Registration | `artifacts/resa_full/F10/registration.json` | 3917 | `fc3ff5ffa21d2b8db4ae27f1fd180193294c320ef6fd3f9a16f5681bd3587303` | yes | sealed before holdout |
| Lifecycle summary | `artifacts/resa_full/F10/lifecycle_summary.csv` | 8650 | `3b00ad9cbb367cf56bf693a16dcb56e6a6f8c3d66431cf908beb1800651a25ca` | yes | required |
| Failure localization | `artifacts/resa_full/F10/failure_localization.json` | 3123 | `249ba5cf9bcb31c3696673c45b81655a4580dcfbb3c56ddccbd2c2517bef2b10` | yes | required |
| Resource efficiency | `artifacts/resa_full/F10/resource_efficiency.csv` | 467 | `e736a8fe293d6476a5a076052d264f41179dbeafed46ca1885b843e509594264` | yes | required |
| Lifecycle note | `docs/evidence/resa_full/F10_lifecycle_note.md` | 609 | `66d9f2bbf0f611cd3621006e420a09b39d7de6ed5508e3f1b3737ef5ef1be1ea` | yes | required |
| NULL calibration | `artifacts/resa_full/F10/null_calibration.json` | 190 | `632ef626dcaf5ec5189e93cb70ecaa2035211528ee9707cf2bec4ddb226eba39` | yes | always-on collapse |
| Governance status | `artifacts/resa_full/F10/f10_governance_status.json` | 500 | `7e0f147fb1c45253543d1458bdba1f7654652bb23bcdee4d0ae1de0ddafb73be` | yes | F10 status; does not mutate F06-C01 |
| Pressure baselines | `artifacts/resa_full/F10/pressure_baselines.csv` | 3537 | `b8a8a5447c00bb7648fc44bc5b850f761801d8bac924d3757b1d5ff814c015fa` | yes | recency vs fifo/weakest/random/always_write |
| Summary | `artifacts/resa_full/F10/summary.json` | 25806 | `f4d60bf3eb344fd38e47bea960d44ba6bc6165ccf094fde3771ed2be0c69e6f8` | yes | sealed metrics |
| Manifest | `artifacts/resa_full/F10/manifest.json` | 2993 | `2f38f7361a3a8538f82a5f2e9896adbc4b469b889ee576bfb44572ec553f1fff` | yes | hash list |
| Quality gates | `artifacts/resa_full/F10/quality_gates.txt` | 214 | `07979f29337514c8fe0f0ad523635ff5c7c0398107554a17d51266659ac8fda0` | yes | ruff/mypy/pytest |
| Hard-reset snapshot | `artifacts/resa_full/F10/hard_reset_snapshot/state.json` | 1216 | `c3ada98a3c2e1c157fe9f192afe50b3208154ba978418e51cb66b1e3ee61da96` | yes | E+S census |
| Hard-reset worker | `artifacts/resa_full/F10/hard_reset_worker/worker_result.json` | 856 | `b7abc3a2444b0818d83158fc96cd0f695885895280bff2a3cd1284718593cdb4` | yes | fresh-process restore |
| Historical F06-C01 | `artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json` | 1502 | `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb` | yes | unchanged |
| Resource ledger | `artifacts/resa_full/resource_ledger.json` | 26803 | `3cd0e7f2f4bf012a74ee4e83b536d9f3c629ac7c88b8673e1327a669496fd5c7` | yes | F10 hours + $1.00 accounting |

## Deviations / decisions
- Deviation: first GPU eval completed then died at CSV write (`DictWriter` first-row fieldnames). Hours recorded as failed_run scientific; CSV union writer added; sealed eval re-run.
- Why required: mixed-schema lifecycle rows cannot share one fieldname list.
- Scientific impact: failed-run hours preserved; sealed metrics are the second completed eval (`wall_time_s=389.707`).
- Was it authorized before affected held-out outputs were inspected?: yes; registration and best/simple configs were sealed before holdout; no thresholds invented after inspection.
- Decision-record ID: F08-C01 / F09 selected fallback plus this F10 registration; no new DR.
- F10 did not train a third governance architecture and did not retune R/S/F/admission/retention from holdout.
- `$1.00` accounting_reconciliation is not apportioned to scientific runs.

## Gate decision
- F10 implementation/evaluation: **PASS**
- Stable functional scope: **E/Cpsi/S episodic/context memory**
- Selected stable configuration: **`always_use_e` / `F08_fallback_E_Cpsi_S_v1`** (E ON, Cpsi ON, S ON, recency, F OFF, R not earned)
- Selective governance: **FAIL / UNRESOLVED**
- Complete functional-memory release candidate: **NO**
- Architecture label: **partial functional-memory architecture**
- Governance blocker: **UNRESOLVED** (`selective_memory_use_governance`; `release_candidate_blocker=true`)
- Work-package acceptance: **PASS** (stable functional scope with localized limitations; inherited modules remain earned except failed governance/F)
- Evidence: required artifacts exist; no training; F09/F06/F07 learned weights not loaded; one-shot/revision retained under lifecycle stress; hard-reset and oracle canaries pass; governance NULL/suppression not demonstrated; historical F06-C01 file unchanged
- What this does **not** establish: selective memory-use; mixed NULL/E policy; S-conditioned E retrieval; learned admission/retention; F complementarity; a complete functional-memory release candidate

## Next-step readiness
- Ready for next work package: yes, subject to the P-F11 gate
- Authorized next work package, if yes: P-F11 (history-conditioned acquisition). Scientifically worthwhile even with the unresolved governance blocker. F11 would **not** automatically resolve the release-candidate blocker.
- Blocking items: `selective_memory_use_governance` unresolved (blocks complete RC, not current F10 scope); KeyGeometry-v1 still failed (does not block current scope); F not earned
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F10",
  "status": "PASS",
  "f10_implementation_evaluation": "PASS",
  "stable_functional_scope": "E/Cpsi/S episodic/context memory",
  "selected_stable_configuration": "always_use_e / F08_fallback_E_Cpsi_S_v1",
  "selective_governance_qualification": "FAIL / UNRESOLVED",
  "complete_functional_memory_release_candidate": false,
  "architecture_label": "partial functional-memory architecture",
  "governance_blocker_status": "UNRESOLVED",
  "starting_commit": "d0264675b2199974f295d9aa0d1d35b27cf7825f",
  "implementation_or_evidence_commit": "ee4071c998b81e539212ec004ca0905baa41d82d",
  "working_tree_clean": true,
  "active_features": {
    "E": true,
    "Cpsi": true,
    "S": true,
    "enable_context_gate": false,
    "enable_trust_gate": false,
    "r_earned": false,
    "r_active": false,
    "selected_reader_policy": "always_use_e",
    "selected_capacity_policy": "recency",
    "enable_F": false,
    "f_earned": false,
    "f_active": false,
    "enable_joint_arbitration": false,
    "P_sep": false
  },
  "state_bytes": {"E": 262400, "S": 128, "F": 0, "R_state": 0, "total": 262528},
  "resource_delta": {
    "accelerator_hours": 0.337041,
    "sealed_eval_accelerator_hours": 0.108252,
    "rental_usd": 0.0,
    "accounting_reconciliation_usd": 1.00,
    "charged_usd_status": "pending_user_observed_billing",
    "cumulative_rental_usd": 14.85
  },
  "first_failing_dependency": "selective memory-use governance unresolved",
  "deviations": ["first eval failed at mixed-schema CSV write; hours preserved; sealed eval re-run"],
  "blockers": ["selective_memory_use_governance"],
  "ready_for_next_work_package": true
}
```
