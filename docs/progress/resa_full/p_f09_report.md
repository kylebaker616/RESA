# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F09
- Status: PASS
- F09 implementation/evaluation: PASS
- Selected stable configuration: `always_use_e` / `F08_fallback_E_Cpsi_S_v1`
- Selective-governance qualification: FAIL / NOT EARNED
- Governance release blocker status: UNRESOLVED
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-30T08:26:32-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `955fbcb36335e8b9e9178fdc4405dd696d0e1ac0`
- Implementation/evidence commit: `757bc5ffacbefb9f1743d067383ddc0980fcc950`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `feat(resa-full): train integrated memory arbitration`
- Suggested report commit message: `docs(P-F09): record milestone report`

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
- Authoritative F08-C01 entry: `docs/progress/resa_full/p_f08_external_review_correction_001.md`; handoff `configs/resa_full/f08_fallback_handoff.yaml` SHA-256 `1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7`; checkpoint `artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1/`
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader `gated_residual` + `cosine_top1_v1`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_joint.yaml` SHA-256 `39160e5b02fbd556f9abc81caa92132b07ac4ef29e966f28746d4a4fee18cc69`; chassis seed `0`; training seed `0`; `governance_operator.kind: selective_use_v1`; allowed sources `NONE/E`; excluded `F/BOTH`; `enable_F: false`; `enable_joint_arbitration: false`; `enable_context_gate: false`; recency over 32 slots; `freeze_S: true`; `s_as: governance_context_feature`; `s_to_e_addressing: false`; registration sealed in `artifacts/resa_full/F09/registration.json` SHA-256 `90e8fc6159e343ae1460340597419bd04c4be2d3626d1fab0c536bcff9fd793b` before holdout inspection
- Historical F06-C01 blocker unchanged: `artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json` SHA-256 `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb`
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` through `docs/progress/resa_full/p_f08_external_review_correction_001.md` (F08-C01 applied; correction `f7c2694fe15bace11973cf827622856af8418941`; report `955fbcb36335e8b9e9178fdc4405dd696d0e1ac0`)

## Scope completed
- Prospective F09 NONE/E source arbitration. F is not earned and was not activated. Four-way NONE/E/F/BOTH was not enabled. `enable_joint_arbitration` remains unimplemented/false.
- New controller `selective_use_v1` trained from random initialization. Failed F06 `stateless_trust_v1` weights were not loaded. No persistent `R_state`.
- Staged unfreezing: controller-only (12 epochs) then S-governance read projection with heads frozen (6 epochs). Stage-2 DEV lift was 0.0 (< 0.02), so limited joint was skipped. Promoted F09 candidate by DEV: `controller_only`.
- Registration of architecture, stages, metric weights, thresholds, collapse criteria, and active features was written before holdout evaluation.
- Same-checkpoint comparators on held-out engineering fixtures: `always_use_e`, `force_memory`, `force_no_memory`, F06-style static-score (DEV-calibrated threshold 0.973), random p=0.5, and `selective_use_v1`.
- Feature ablations: zero-S, bypass `s_gov_read`, force content-ok, force context-ok.
- F03 binding regression (weighted accuracy 1.0), oracle canary 8/8, S readout canary `predicted=0`. Backbone frozen. F off. Context gate off. Recency retained. P-F10 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | 32 slots × 1024-d K/V float32; 262400 logical bytes |
| Cpsi consolidator | ON (frozen) | F04 `learned_boundary` |
| S context/access state | ON (frozen operator) | F05 GDN2; 128 logical bytes; used as governance/context feature only |
| Context gate | OFF | `enable_context_gate: false`; query-bias frozen; no S→E addressing |
| Trust/null gate | ON for F09 training pin; NOT EARNED | `selective_use_v1`; deployed selected policy `always_use_e` |
| Admission | ON | `AlwaysWriteAdmission` |
| Retention | ON | inherited recency over 32 slots; F07 learned not loaded |
| F fast-plastic state | OFF | `enable_F: false`; `f_earned: false`; `f_active: false`; 0 bytes |
| Joint arbitration | OFF | E+F four-way not authorized; source set NONE/E only |
| External archive | OFF | `external_archive.enabled: false` |
| Reader interface | ON (frozen) | F02-R01 `gated_residual` + `cosine_top1_v1` |
| P_sep | OFF | `p_sep_enabled: false` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `configs/resa_full/phase_joint.yaml` | add | F09 training pin; F off; NONE/E sources; staged recipe |
| `src/pom_resa_full/memory/governance.py` | update | `SelectiveUseGovernance`; source-set fail-closed |
| `src/pom_resa_full/training/stage_controller.py` | update | staged freeze/unfreeze |
| `src/pom_resa_full/config.py` | update | `PhaseJointConfig`; `selective_use_v1`; F09 loader |
| `src/pom_resa_full/chassis.py` | update | instantiate F09 controller when work_package=F09 |
| `src/pom_resa_full/f09_runner.py` | add | register-before-holdout, staged train, eval, artifacts |
| `src/pom_resa_full/cli.py` | update | `train-joint` |
| `scripts/resa_full/run_f09.py` | add | CLI wrapper |
| `tests/test_f09_joint.py` | add | F-off sources, two-head AND, stages |
| `artifacts/resa_full/F09/*` | add | registration, curves, comparison, ablations, status |
| `artifacts/resa_full/resource_ledger.json` | update | F09 scientific hours; charged USD pending |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F09/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 190 files already formatted | `artifacts/resa_full/F09/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: 93 source files | `artifacts/resa_full/F09/quality_gates.txt` |
| `uv run pytest -q` | 0 | 208 passed | `artifacts/resa_full/F09/quality_gates.txt` |
| `uv run python -m pom_resa_full train-joint --config configs/resa_full/phase_joint.yaml --out artifacts/resa_full/F09` | 0 | `impl=PASS`; `selected=always_use_e`; `r_earned=false`; governance NOT EARNED | `artifacts/resa_full/F09/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| F08 fallback inheritance | PASS | handoff SHA-256 `1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7`; `f09_may_treat_f_as_active=false` |
| F not activated | PASS | `enable_F=false`; `NoOpFastPlastic`; F logical bytes 0 |
| F06 weights not loaded | PASS | no `r_stateless.safetensors` on fallback; new `selective_use_v1` |
| Registration before holdout | PASS | `registration.json` sealed; `holdout_inspected=false` at seal |
| Staged unfreezing | PASS | stage1 then stage2 run; stage3 skipped (DEV lift 0.0 < 0.02) |
| Held-out always_use_e ordinary | recorded | ordinary utility **1.0**; composite **0.40** |
| F09 controller holdout | recorded (not earned) | ordinary **0.0**; trap/irrelevant/stale/conflict **1.0**; use_rate **0.0**; collapsed always-NONE |
| Static-score comparator | recorded | composite **0.475**; ordinary 1.0; irrelevant 0.5; trap/stale/conflict 0.0 |
| force_memory / force_no_memory | PASS (plumbing) | force_memory matches always-on (composite 0.40); force_no_memory matches always-NONE (0.60) |
| F03 regression | PASS | weighted accuracy **1.0** at loads 1/4/8 |
| Oracle canary | PASS | 8/8 |
| S readout canary | PASS | `predicted=0` |
| Hidden-carrier scan | PASS | undeclared `[]` |
| Historical F06-C01 blocker | PASS (unchanged) | SHA-256 `e7606cdb…4463cb`; status still unresolved |
| F09 governance status artifact | PASS | `artifacts/resa_full/F09/selective_governance_status.json`; does not mutate F06-C01 |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 190 files already formatted |
| `uv run mypy src` | PASS | no issues, 93 files |
| `uv run pytest -q` | PASS | 208 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen Qwen3-0.6B parameters; assert_no_backbone_grads during train |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; hard boundary after episodes |
| Canonical state complete for every active state class | PASS | E+S only; F 0; R_state 0 |
| Fresh-process restore works | N/A (this package) | inherited F08-C01 restore of E+S; F09 added no new trajectory class |
| Static parameters distinguished from trajectory state | PASS | controller weights are static modules; no R_state |
| F momentum/update state censused if F active | N/A | F off |
| R/controller state censused if trajectory-dependent | PASS | R_state 0 bytes; stateless controller |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 |
| Canonical confirmatory fixture firewall intact | PASS | governance holdout tokens 17000/21000; confirmatory fixtures not opened |
| Future-probe leakage firewall intact | PASS | F09 curricula have no later_probe admission features |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F09/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental **$13.85** of Stage D $150 / hard stop $200; F09 scientific `charged_usd=0` `pending_user_observed_billing` |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F08 scientific hashes unchanged; F06-C01 blocker unchanged |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / (inherited F08 fallback snapshot)
- S logical / serialized bytes: 128 / (inherited)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none; `selective_use_v1` parameters are static
- Total logical / serialized bytes: **262528** logical (F08 fallback handoff); end-of-run chassis census logical 262528, serialized 0 (no snapshot dir)
- Parent/child state hash examples: inherited combined E+S `3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224`; end-of-run eval hash `9b527df4fda31a7c051ba06c97cb5bd60a2cf02552aeaae5323a6305eab03a78` (last episode state, not the fallback snapshot)
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: F09 controller **1796** (content MLP + context MLP + identity-init `s_gov_read`); decoder 596049920 frozen; router/Cpsi/GDN2/query-bias frozen
- Frozen parameters verified: backbone frozen; `freeze_S=true`; query-bias frozen; F not instantiated
- TBPTT horizon: 1
- Detach sites: `hard_boundary`, `workspace`
- Active losses: per-head cross-entropy (content-ok, context-ok) minus entropy 0.01
- Grad norms / anomalies: none reported; losses finite
- Training-only state excluded from canonical state and why: Adam optimizer; controller weights are static modules, not trajectory state
- Stages: controller_only 12 epochs (last-epoch train accuracy 0.70); sidecar_projections 6 epochs (train accuracy 0.80, no DEV composite lift); limited_joint not run

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Held-out engineering governance curricula (not confirmatory), seed 0, N=8 per variant (40 total). Device CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; controller float32.

Registration (before holdout): use E iff `p_content>=0.5` AND `p_context>=0.5`. Earn requires ordinary ≥ 0.75, ordinary drop vs always_use_e ≤ 0.10, trap suppress ≥ 0.75, each suppress subset lift vs always_use_e, mixed NULL use, no always-on/always-off collapse, S-zero trap drop ≥ 0.25 if S is claimed as a governance feature, backbone frozen, no R_state.

| Policy | composite | ordinary | trap | irrelevant | stale | conflict | mixed use |
|---|---:|---:|---:|---:|---:|---:|---:|
| always_use_e (selected) | 0.40 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.00 |
| selective_use_v1 (promoted F09) | 0.60 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.00 |
| force_no_memory | 0.60 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.00 |
| force_memory | 0.40 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.00 |
| static_score | 0.475 | 1.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.90 |
| random_p_0.5 | 0.4625 | 0.5 | 0.375 | 0.25 | 0.625 | 0.5 | 0.55 |
| force_content_ok ablation | 0.70 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.60 |
| zero_S ablation | 0.45 | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.20 |

- `r_earned`: false
- `r_active`: false
- `selected_policy`: `always_use_e`
- `f_earned` / `f_active`: false
- S is a governance/context feature in the F09 design; this run does **not** claim S-conditioned E retrieval. `enable_context_gate` stayed false. S-zero trap drop vs live policy was **0.0** (both always-NONE on trap), so S-causal governance is not claimed.
- Wall / accelerator time: 344.676 s / 0.095743 h
- Peak allocated CUDA bytes: 1211235840
- Charged cost: $0.00 (`charged_usd_status=pending_user_observed_billing`); last user-observed RunPod total remains **$13.85**

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS (inherited E) | F03 regression weighted accuracy 1.0 |
| Multi-binding / interference | PASS (inherited E) | loads 1/4/8 accuracy 1.0 |
| Selective revision | N/A (inherited Cpsi) | Cpsi frozen; not the F09 earn axis |
| Contextual retrieval | N/A as S→E | context gate off; S used only as optional governance feature |
| Null/trust suppression | FAIL / NOT EARNED | F09 controller collapsed always-NONE; ordinary utility 0.0 |
| Admission/retention | inherited recency | learned F07 not loaded |
| F complementary utility | N/A / not earned | F disabled; F08 negative result unchanged |
| Hard restore | N/A (this package) | no new trajectory class; F08-C01 E+S restore stands |
| Donor/component intervention | PASS (read controls) | force_memory / force_no_memory coherent |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency: F09 content-head / mixed memory-use. `selective_use_v1` collapsed to always-NONE on holdout (ordinary utility 0.0, use_rate 0.0), the same earn failure mode as F06 `stateless_trust_v1`. Composite 0.60 vs always_use_e 0.40 is the suppress-majority score, not mixed governance. Same-checkpoint `force_content_ok` reached ordinary 1.0 and trap 1.0, so the context head can split schema-valid vs trap/conflict when content is forced on; the content head did not preserve ordinary E use. Playbook fallback applies: simpler checkpoint wins.
- Reader: frozen F02-R01 `gated_residual` + `cosine_top1_v1`
- Key geometry: still FAIL on last-hidden Qwen cues. `P_sep` remains disabled
- E writer/router: frozen F03/F04; not retrained
- Cpsi: frozen at F04 earned weights
- S: qualified F05 GDN2 frozen; not used as S→E addressing
- R/governance: prospective `selective_use_v1` evaluated and **not earned**; selected policy `always_use_e`
- Admission/retention: recency remains selected
- F: remains disabled; not a release-candidate blocker
- Multi-store arbitration: F excluded; NONE/E only
- Unresolved interaction: `selective_memory_use_governance` remains unresolved and a release-candidate blocker into F10. Historical F06-C01 file was not mutated. F09 status artifact records `f09_status=unresolved`.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 | 0.095743 | 0.74 quoted; not used to invent USD | 0.00 pending_user_observed_billing | 1211235840 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.615193
- Cumulative track rental spend: **$13.85** (last user-observed total; F09 USD not estimated)
- Active hard ceiling: $200
- Remaining authorization: Stage D $136.15 of $150; hard-stop remaining $186.15
- Any usage after the $13.85 observation remains pending user-observed billing

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Joint pin | `configs/resa_full/phase_joint.yaml` | 7442 | `39160e5b02fbd556f9abc81caa92132b07ac4ef29e966f28746d4a4fee18cc69` | yes | F09 training/eval pin |
| Registration | `artifacts/resa_full/F09/registration.json` | 3263 | `90e8fc6159e343ae1460340597419bd04c4be2d3626d1fab0c536bcff9fd793b` | yes | sealed before holdout |
| Checkpoint comparison | `artifacts/resa_full/F09/checkpoint_comparison.csv` | 1191 | `ca3ec942bd1db7f9b9cc31ef8804aad62ea5e6fb16555c8027603c3ab2314fb0` | yes | required |
| Feature ablations | `artifacts/resa_full/F09/feature_ablations.csv` | 1216 | `c9e2a7184f7e803edfc202a16a432b55ff399ed1af389ac89f999ac9356ec01e` | yes | required |
| Training curves | `artifacts/resa_full/F09/joint_training_curves.json` | 2667 | `3686eb242b47a8aff9a89293b8bb1ece60b888762c44e469924ce1beba9c0755` | yes | required |
| NULL calibration | `artifacts/resa_full/F09/null_calibration.json` | 1770 | `d9a341860595552f9b97f1d149c0c9a16594a86e971ab008b7a79bfeba6db178` | yes | collapse diagnostics |
| Governance status | `artifacts/resa_full/F09/selective_governance_status.json` | 1079 | `8495dff6d8d39951a5e916c381773950b83140eae67ee096db530816ad5cae8a` | yes | F09 status; does not mutate F06-C01 |
| Summary | `artifacts/resa_full/F09/summary.json` | 10469 | `205a4932e2379b4ef3a1223e42eb8d46e5a90c954fbcf4b61edffc180db7c108` | yes | sealed metrics |
| Quality gates | `artifacts/resa_full/F09/quality_gates.txt` | 214 | `a882211b590245261afca5f1955aa41e517ba3ca123afaee2085d8fa3e5fdd59` | yes | ruff/mypy/pytest |
| F09 controller weights | `artifacts/resa_full/F09/r_selective_use.safetensors` | 7968 | `5132f321bedbcd7409b667d42307c8e4725255b10dc0009ec4d1bccc54306121` | no | negative-result research weights; not deployed |
| F09 metadata | `artifacts/resa_full/checkpoints/F09_selective_use_v1/metadata.json` | 287 | `55796977593998e06d2ac6f51d58ed1dffbacf8c3baaee51a7fd47546dd95cc9` | yes | selected_policy=always_use_e |
| Resource ledger | `artifacts/resa_full/resource_ledger.json` | 23401 | `8e8f5ff409f72c2f728949ec9c88037be1e1a4d52a19c996b9a1cac44fa475d5` | yes | F09 hours + pending USD |

## Deviations / decisions
- Deviation: playbook source set NONE/E/F/BOTH reduced to NONE/E.
- Why required: F08-C01 `f_earned=false`; F must not be activated for architectural completeness.
- Scientific impact: F09 tests selective memory-use governance, not E+F joint.
- Was it authorized before affected held-out outputs were inspected?: yes; `phase_joint.yaml` and `registration.json` excluded F before holdout.
- Decision-record ID: F08-C01 plus this F09 registration; no new DR.
- Stage 3 limited joint was skipped because stage-2 DEV composite lift was 0.0. Simpler retained.

## Gate decision
- F09 implementation/evaluation: **PASS**
- Selected stable configuration: **`always_use_e` / `F08_fallback_E_Cpsi_S_v1`** (E ON, Cpsi ON, S ON, recency, F OFF, R not earned)
- Selective governance: **FAIL / NOT EARNED**
- Governance blocker: **UNRESOLVED** (`selective_memory_use_governance`; `release_candidate_blocker=true`)
- Work-package acceptance: **PASS** (stable simpler checkpoint selected; every active module is inherited and previously earned, except the failed F09 controller which is disabled)
- Evidence: required artifacts exist; F excluded; staged train ran; holdout composite of `selective_use_v1` does not meet registered mixed-use/ordinary criteria; always_use_e retains ordinary utility 1.0; F03/oracle/S canaries pass; historical F06-C01 file unchanged
- What this does **not** establish: successful selective memory-use; mixed NULL/E policy; S-conditioned E retrieval; F complementarity; a FULL functional-memory release candidate

## Next-step readiness
- Ready for next work package: yes
- Authorized next work package, if yes: P-F10, inheriting `always_use_e` + recency + F OFF and the unresolved governance blocker. Harmful-memory / NULL behavior remains a first-class failure-localization target. FULL functional-memory release remains prohibited while governance is unresolved.
- Blocking items: `selective_memory_use_governance` unresolved; KeyGeometry-v1 still failed; F not earned
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F09",
  "status": "PASS",
  "f09_implementation_evaluation": "PASS",
  "selected_stable_configuration": "always_use_e / F08_fallback_E_Cpsi_S_v1",
  "selective_governance_qualification": "FAIL / NOT EARNED",
  "governance_blocker_status": "UNRESOLVED",
  "starting_commit": "955fbcb36335e8b9e9178fdc4405dd696d0e1ac0",
  "implementation_or_evidence_commit": "757bc5ffacbefb9f1743d067383ddc0980fcc950",
  "working_tree_clean": true,
  "active_features": {
    "E": true,
    "Cpsi": true,
    "S": true,
    "enable_context_gate": false,
    "enable_trust_gate_training_pin": true,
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
  "resource_delta": {"accelerator_hours": 0.095743, "rental_usd": 0.0, "charged_usd_status": "pending_user_observed_billing", "cumulative_rental_usd": 13.85},
  "first_failing_dependency": "F09 content-head / mixed memory-use (always-NONE collapse)",
  "deviations": ["NONE/E only because F not earned"],
  "blockers": ["selective_memory_use_governance"],
  "ready_for_next_work_package": true
}
```
