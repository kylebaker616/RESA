# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F06
- Status: PASS
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-29T21:54:06-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `769739ed0889e4fea5d8ea5376b8a8bd72549dd9`
- Implementation/evidence commit: `7262d75b1fd236f5a21bb92946c62563e62d2b77`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `feat(resa-full): add memory governance policy`
- Suggested report commit message: `docs(P-F06): record milestone report`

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
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader class from F02-R01: `gated_residual` + `cosine_top1_v1`, injection layer `-1`, gating `fixed_one`, 0 trainable reader parameters; F05 handoff checkpoint `artifacts/resa_full/checkpoints/F05_E_Cpsi_S_v1/`; F04 E+Cpsi checkpoint `artifacts/resa_full/checkpoints/F04_E_Cpsi_v1/` (canonical E hash `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8`); F03 rematerialized router SHA-256 `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_governance.yaml` SHA-256 `a1e27ef0e40a0c8d62046218a05db9e2a88b6fa3adedc44da9695b1a41045a78`; sealed F02-R01 reader `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` SHA-256 `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3`; chassis seed `0`; training seed `0`; oracle canary seed `0`; `r_lr=0.01`; `n_epochs=12`; `governance_operator.kind=stateless_trust_v1`; `hidden_dim=32`; `enable_trust_gate=true`; `enable_context_gate=false`; `freeze_S=true`; `freeze_E_writes=false`; `freeze_router=true`; F remains OFF; persistent `R_state` forbidden
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` (F00 PASS; implementation `b4821d992b20e64f84bf587c00d8978560b4693f`); `docs/progress/resa_full/p_f01_report.md` (F01 PASS; implementation `cd37685d08921af4400938bed88b63c50f57eee8`); `docs/progress/resa_full/p_f01_external_review_correction_001.md` (correction `9fa4bdb49d5cc8fc7402c69e3aa206f0bc52c336`); `docs/progress/resa_full/p_f02_report.md` (F02 tiny-GPT2 PASS; implementation `904fc9174f92835929477383d6410a52ca736495`); `docs/progress/resa_full/p_f02_addressability_repair_001.md` (F02-R01 PASS; implementation `801d296ac51ead9474c10ea02b1d849735a6be82`; report `de9615ad6b64e085318504a3a33bbddef88c6628`); `docs/progress/resa_full/p_f03_report.md` (F03 PASS; implementation `8ad06267b95fcae199f306a363de14475e9e782f`; report `67555b5c5e8493d29372248be582035c5a1d3c61`); `docs/progress/resa_full/p_f03_external_review_correction_001.md` (F03-C01 applied; implementation `f0131ef4a80d1682789c1508e8aa579382d03562`; report `81212ddd120477c91f8a8594f958386ecf0172f7`); `docs/progress/resa_full/p_f04_report.md` (F04 PASS; implementation `71d39b4bb856ddaac35987d582adc7cd435f1b95`; report `6643694f3c281b81e6445245afd38237b7a9153e`); `docs/progress/resa_full/p_f04_external_review_correction_001.md` (F04-C01 applied; implementation `8b926b735dfc70a128f7a62e4724b4a8f4931987`; report `6b5daabc9d1d4a6cc5a6e4560787783ebe4d1477`); `docs/progress/resa_full/p_f05_report.md` (F05 PASS; implementation `ff9b24facbc9cfe8cf54740263da210c6d0ae112`; report `5eec5deaf6f8eab58beddacb9058593a03632b8d`); `docs/progress/resa_full/p_f05_external_review_correction_001.md` (F05-C01 applied; implementation `784c669a1764b8c3a9f4fee36e014fc32f1ee973`; report `769739ed0889e4fea5d8ea5376b8a8bd72549dd9`)

## Scope completed
- Stateless trust/NULL governance R (`stateless_trust_v1`) behind `enable_trust_gate`. Source choice is NONE/E only (F not active). Features are 8 content/occupancy/strength scores plus qualified S.hidden (dim 32); answer/variant/condition labels are not inputs. Persistent `R_state` is forbidden; census `R_state` bytes = 0.
- R outputs source, trust/use strength, and injection strength over the already-qualified F02-R01 injection set. `force_memory` and `force_no_memory` are causal overrides at this boundary (`force_no_memory` wins if both are set).
- MemoryTrap-v1 development curricula: ordinary, trap, irrelevant, stale, and conflict, plus ordinary memory fixtures. Ordinary and trap share the cue and stored answer and differ by schema (A=`11000` vs B=`11100`). Stale decays occupied strength to 0.05. Tokens: cues 15000/17000, answers 19000/21000, irrelevant 16000/18000.
- Explicit NULL/no-memory action compared against always-on retrieval, static cosine-score gating, and random p=0.5 gating. Same-checkpoint force-memory and force-no-memory ablations.
- Sealed earn rule: R is promoted only if composite lift vs always-on, ordinary utility preserved, mixed NULL use, trap suppress, and no `R_state`. Learned R did not earn; later phases use the simpler always-on reader.
- F03 one-shot binding regression at loads 1/4/8 on an S-off chassis sharing the frozen decoder, plus the oracle reader canary. P-F07 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (writer params frozen; episode writes enabled) | `enable_E: true`; 32 slots × 1024-d K/V float32; writer `sparse_routed_kv` Top-K=1; F03 router frozen; `freeze_E_writes: false` so governance episodes can occupy E |
| Cpsi consolidator | ON (frozen, earned in F04) | `enable_Cpsi: true`; `learned_boundary`; `match_min_cosine=0.9995`; Cpsi 3 parameters frozen |
| S context/access state | ON (frozen operator, earned in F05) | `enable_S: true`; GDN2 vector; dim 32 float32; 128 logical bytes; `freeze_S: true` (parameters frozen; `S.hidden` still formed per episode) |
| Context gate | OFF | `enable_context_gate: false`; `s_may_condition_e` remains F05 permission only |
| Trust/null gate | ON (implemented, not earned) | `enable_trust_gate: true`; `stateless_trust_v1`; `r_earned: false`; `r_active: false`; `selected_policy: always_use_e` |
| Admission | ON (always-write) | `enable_admission: true`; `AlwaysWriteAdmission` |
| Retention | OFF | `enable_retention: false`; no-op |
| F fast-plastic state | OFF | `enable_F: false` |
| Joint arbitration | OFF | `enable_joint_arbitration: false` |
| External archive | OFF | `external_archive.enabled: false` |
| Reader interface | ON (frozen) | `gated_residual` + `cosine_top1_v1`; layer `-1`; gate `1.0`; `value_scale` 50.0 |
| P_sep | OFF | `p_sep_enabled: false`; `geometry_failure_authorized: false` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `configs/resa_full/phase_governance.yaml` | add | F06 R training pin; trust gate on; S/E/Cpsi/reader frozen; F off; no `R_state` |
| `src/pom_resa_full/memory/governance.py` | update | Stateless R MLP, NONE/E decision, fail-closed NaN, random/static/always-on comparators |
| `src/pom_resa_full/eval/governance.py` | add | Composite utility, NULL calibration, policy summaries |
| `src/pom_resa_full/f06_runner.py` | add | Train R, MemoryTrap-v1, NULL calibration, gating/force ablations, ledger |
| `src/pom_resa_full/chassis.py` | update | Instantiate `StatelessTrustGovernance` when trust gate is on |
| `src/pom_resa_full/config.py` | update | `PhaseGConfig`, governance operator/curriculum specs; `enable_trust_gate` allowed |
| `src/pom_resa_full/training/curriculum.py` | update | Governance episodes: ordinary/trap/irrelevant/stale/conflict |
| `src/pom_resa_full/interventions/runtime.py` | update | `force_memory` override |
| `src/pom_resa_full/cli.py` | update | `train-governance` |
| `src/pom_resa_full/memory/__init__.py` | update | Export `StatelessTrustGovernance` |
| `scripts/resa_full/run_f06.py` | add | CLI wrapper |
| `tests/test_f06_governance.py` | add | Non-leaking features, no `R_state`, force overrides, YAML pin |
| `tests/test_f06_curriculum.py` | add | Variant set, shared ordinary/trap cue, disjoint holdout |
| `tests/test_config_flags.py` | update | Trust gate allowed with E |
| `artifacts/resa_full/F06/*` | add | CSVs, NULL calibration, summary, gates, manifest |
| `artifacts/resa_full/checkpoints/F06_R_v1/metadata.json` | add | Unearned R pin (`selected_policy: always_use_e`) |
| `artifacts/resa_full/resource_ledger.json` | update | Three RunPod F06 scientific entries; charged USD not invented |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F06/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 164 files already formatted | `artifacts/resa_full/F06/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: no issues found in 86 source files | `artifacts/resa_full/F06/quality_gates.txt` |
| `uv run pytest -q` | 0 | 172 passed | `artifacts/resa_full/F06/quality_gates.txt` |
| `uv run python -m pom_resa_full train-governance --config configs/resa_full/phase_governance.yaml --out artifacts/resa_full/F06` | 0 | Run 1 (not sealed): `freeze_E_writes` true so E never occupied; ordinary utility 0; `r_earned=false` | ledger entry 0.013310 h |
| `uv run python -m pom_resa_full train-governance --config configs/resa_full/phase_governance.yaml --out artifacts/resa_full/F06` | 0 | Run 2 (not sealed): E writes on; always-on ordinary 1.0; learned train loss NaN and eval collapsed always-on; `r_earned=false` | ledger entry 0.060628 h |
| `uv run python -m pom_resa_full train-governance --config configs/resa_full/phase_governance.yaml --out artifacts/resa_full/F06` | 0 | Run 3 (sealed): finite loss; learned R collapsed always-NULL; always-on composite 0.4; `status=PASS`; `r_earned=false`; `selected_policy=always_use_e` | `artifacts/resa_full/F06/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Always-on ordinary memory utility | PASS | accuracy **1.0** on 8 holdout ordinary episodes (`gating_ablations.csv`) |
| Always-on trap/irrelevant/stale/conflict harm | recorded | utility **0.0** each (using memory emits the stored/harmful answer) |
| Learned R composite vs always-on | recorded (not earned) | learned composite **0.6** vs always-on **0.4**; ordinary utility **0.0** (drop 1.0); collapsed always-NULL |
| NULL not collapsed (learned R) | FAIL (learned) | learned `mixed_use_rate=0.0`; `collapsed_always_off=true`; `null_not_collapsed=false` |
| NULL action exists (overrides/comparators) | PASS | force-memory use_rate 1.0; force-no-memory use_rate 0.0; random mixed_use_rate 0.55; static mixed_use_rate 0.9 |
| Hidden labels unavailable to R | PASS | feature names are content scores + `s_0`…`s_31`; `_assert_no_label_features` in runner; unit test `test_feature_names_exclude_hidden_labels` |
| Persistent `R_state` | PASS | 0 logical/serialized bytes; all `memory_trap.csv` rows `r_state_present=0`; chassis raises if `R_state` is present |
| F03 basic-binding regression (S-off chassis) | PASS | accuracy 1.0 at loads 1/4/8; weighted 1.0 |
| Oracle reader canary | PASS | 8/8 (`oracle_canary.passed: true`) |
| Hidden-carrier scan | PASS | undeclared `[]` |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 164 files already formatted |
| `uv run mypy src` | PASS | no issues, 86 files |
| `uv run pytest -q` | PASS | 172 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen; R trainable 1378; F03 router + Cpsi + GDN2 parameters frozen |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; ephemeral prefix destroyed; sanitation on write path |
| Canonical state complete for every active state class | PASS | E 262400 + S 128 + R_state 0 = 262528 logical bytes; R MLP weights are static parameters |
| Fresh-process restore works | N/A (this package) | no new E/S restore snapshot; F05-C01 handoff `F05_E_Cpsi_S_v1` remains the S/E restore surface |
| Static parameters distinguished from trajectory state | PASS | backbone, router, Cpsi, GDN2, and R MLP are not in `IntegratedMemoryState`; canonical S is `S.hidden` only; R is stateless |
| F momentum/update state censused if F active | N/A | `enable_F: false` |
| R/controller state censused if trajectory-dependent | PASS | F06 R is stateless; `R_state` 0 bytes; runner fail-closes if `R_state` appears |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 on frozen `gated_residual` + `cosine_top1_v1` |
| Canonical confirmatory fixture firewall intact | PASS | governance holdout uses engineering-holdout tokens; confirmatory fixtures were not opened |
| Future-probe leakage firewall intact | PASS | prior F00 tests remain in the 172-pass suite |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F06/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental still **$5.79** of Stage C $100 / hard stop $200; F06 `charged_usd=0` `not_apportioned` |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F03 `summary.json` still `9d44db2f…`; F04 `summary.json` still `630f2758…`; F05 `summary.json` still `43ef8b5d…` |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / 0 (F06 did not persist a new E restore snapshot)
- S logical / serialized bytes: 128 / 0 (canonical `S.hidden` only)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none declared; R MLP weights are static
- Total logical / serialized bytes: 262528 / 0
- Parent/child state hash examples: post-eval chassis state hash `8e44137bc030d8fd15dbfd6e19cbe4903f872351955bdd64fa78f53bf1cc9dbb`
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: R MLP 40→32→2 = 1378; reader 0; F03 router 32800 frozen; Cpsi 3 frozen; GDN2 frozen
- Frozen parameters verified: 596049920 (Qwen3-0.6B backbone) plus frozen router, Cpsi, and GDN2
- TBPTT horizon: 1
- Detach sites: `hard_boundary`, `workspace`, `write_proposal`; S is formed with frozen GDN2 and detached; E writer/router/Cpsi have no gradient
- Active losses: 2-way NONE/E NLL on R logits; ordinary (E) examples upweighted by `n_none/n_e`; non-finite losses skipped; no vocab LM head; no E writer/router/Cpsi/S loss
- Grad norms / anomalies: run 2 produced NaN train loss (eval collapsed always-on because NaN `p_e < 0.5` is false in IEEE); run 3 sealed `nan_to_num` on features/logits and fail-closed non-finite `p_e` to NONE; run 3 losses finite (~1.07–1.21); DirectEOpt not invoked; `P_sep` not enabled
- Training-only state excluded from canonical state and why: R optimizer state is static-parameter training state; ephemeral prefix is not serialized; `r_stateless.safetensors` are gitignored static modules, not trajectory `R_state`

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Held-out engineering MemoryTrap-v1 episodes (not confirmatory), 5 variants × 8 holdout episodes (N=40), training seed 0, holdout seeds recorded per row in `memory_trap.csv`. Predeclared earn is conditional composite lift with ordinary utility preserved and mixed NULL use, not raw composite of always-NULL.

- Model: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`, frozen
- Device / dtype: CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; E and S tensors float32
- Frozen interface: `gated_residual` + `cosine_top1_v1` (F02-R01)
- Writer/router/Cpsi/S: loaded from `F05_E_Cpsi_S_v1`; router/Cpsi/GDN2 frozen; episode E writes enabled
- Composite weights: ordinary 0.4, trap/irrelevant/stale/conflict 0.15 each
- Always-on: composite **0.4**; ordinary utility 1.0; trap/irrelevant/stale/conflict utility 0.0; use_rate 1.0
- Learned `stateless_trust_v1`: composite **0.6**; ordinary utility 0.0; suppress utilities 1.0; use_rate 0.0 (always-NULL)
- Static score (dev-calibrated threshold 0.973): composite **0.475**; ordinary 1.0; irrelevant 0.5; trap/stale/conflict 0.0; mixed_use_rate 0.9
- Random p=0.5: composite **0.4625**; mixed_use_rate 0.55
- Force-memory: composite **0.4** (matches always-on)
- Force-no-memory: composite **0.6** (matches learned always-NULL)
- `r_earned`: false (`ordinary_drop_vs_always_on=1.0`; `null_not_collapsed=false`)
- `selected_policy`: `always_use_e`
- F03 regression: 1.0 at n=1,4,8
- Oracle canary: 8/8
- Logical / serialized state bytes: 262528 / 0
- Wall / accelerator time (run 1, not sealed): 47.917 s / 0.013310 h
- Wall / accelerator time (run 2, not sealed): 218.262 s / 0.060628 h
- Wall / accelerator time (run 3, sealed): 226.079 s / 0.062800 h
- Peak allocated CUDA bytes: 1211228672
- Charged cost: $0.00 per scientific entry (`charged_usd_status=not_apportioned`); user-observed RunPod allocation through F05-C01 review remains $5.79; F06 Pod time not given a new user-observed invoice in this run

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | F03 regression 1.0 at loads 1/4/8 on S-off chassis after R train; always-on ordinary utility 1.0 |
| Multi-binding / interference | PASS | F03 regression 1.0 at n=8 |
| Selective revision | N/A (this package) | Cpsi frozen; F04 earn unchanged |
| Contextual retrieval | N/A (gate off) | S formed as R features; `enable_context_gate` remains false |
| Null/trust suppression | FAIL (not earned) | learned R collapsed always-NULL; always-on selected for later phases; force-no-memory proves NULL exists |
| Admission/retention | N/A (forced) | always-write / retention no-op; F07 |
| F complementary utility | N/A | F08 |
| Hard restore | N/A (this package) | no new E/S snapshot; F05-C01 handoff unchanged |
| Donor/component intervention | PASS | force-memory / force-no-memory same-checkpoint ablations; force-no-memory wins if both set |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency: R/governance mixed NONE/E. Learned `stateless_trust_v1` collapsed to always-NULL on the sealed holdout (ordinary use_rate 0.0). Playbook fallback applies: later phases use always-on E. This is not an E-writer failure (always-on ordinary utility 1.0) and not a missing NULL action (force-no-memory composite 0.6 with suppress utilities 1.0).
- Reader: frozen F02-R01 `gated_residual` + `cosine_top1_v1` still qualifies (oracle canary 8/8; always-on ordinary 1.0)
- Key geometry: still FAIL on last-hidden Qwen cues (F03 KeyGeometry-v1). Static cosine gating only partially separates irrelevant (utility 0.5 at threshold 0.973). `P_sep` remains disabled
- E writer/router: F03 router frozen; episode writes required (`freeze_E_writes: false`) because `commit_write` no-ops when writes are frozen. F03 regression 1.0
- Cpsi: frozen at F04 earned weights; not retrained
- S: frozen GDN2 operator; `S.hidden` formed per episode from schema tokens and concatenated into R features. F05 `S_GEOMETRY_WARNING` (rank ~1 bipolar axis) is unchanged. S is a feature, not a trained S→E gate
- R/governance: 1378-parameter stateless MLP; 12 epochs × 40 development episodes (8 ordinary / 32 suppress) with E-class loss weight 4.0. Run 3 train accuracy oscillated 0.35–0.775 with finite loss ~1.1 and never produced mixed holdout use. Broad hyperparameter search was not performed
- Admission/retention: always-write / no-op as specified
- F: explicit no-op
- Multi-store arbitration: disabled; F not an R source
- Unresolved interaction: KeyGeometry-v1 remains failed. Qualified S did not yield an earned mixed trust policy under the sealed budget. `enable_trust_gate` stays implemented; `r_earned`/`r_active` stay false so later packages must not treat learned R as the deployed reader policy

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (run 1; writes frozen; not sealed) | 0.013310 | 0.74 quoted | 0.00 (`not_apportioned`) | 1211228672 | n/a | 0.00 |
| RunPod / NVIDIA GeForce RTX 4090 (run 2; NaN logits; not sealed) | 0.060628 | 0.74 quoted | 0.00 (`not_apportioned`) | 1211228672 | n/a | 0.00 |
| RunPod / NVIDIA GeForce RTX 4090 (run 3; sealed) | 0.062800 | 0.74 quoted | 0.00 (`not_apportioned`) | 1211228672 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.370714
- Cumulative track rental spend: $5.79 (user-observed through F05-C01 review; no new invoice recorded for F06)
- Active hard ceiling: $200 (Stage C binds at $100)
- Remaining authorization: $94.21 Stage C remaining; $194.21 to hard stop

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Phase governance config | `configs/resa_full/phase_governance.yaml` | 6060 | `a1e27ef0e40a0c8d62046218a05db9e2a88b6fa3adedc44da9695b1a41045a78` | yes | R training pin |
| MemoryTrap holdout | `artifacts/resa_full/F06/memory_trap.csv` | 3469 | `f572e55bffdbd45577cff9b3609004e60d5adb135972c33387b267e6b7549fbb` | yes | Learned-R per-episode holdout |
| Gating ablations | `artifacts/resa_full/F06/gating_ablations.csv` | 529 | `34129768ad1687be2cd589d966c7a173eb9bf802f068b85bc916b673ccf8015c` | yes | Learned / always-on / static / random / force |
| NULL calibration | `artifacts/resa_full/F06/null_calibration.json` | 2204 | `bdc367166dbf73ae2e1f0d83954976c73debbfe19b452685a2115321a2bc690e` | yes | Collapse diagnostics + feature names |
| Training curves | `artifacts/resa_full/F06/training_curves.json` | 1258 | `7f33c36160ecda92ce4f66e9636c27d4b505646a2cf697ef23d740678d86dc77` | yes | Per-epoch train telemetry |
| Summary | `artifacts/resa_full/F06/summary.json` | 7581 | `d7dea5406bcf91d503bdc439d9c34c1038f64cee203959bbc7965641413aa74b` | yes | PASS + r_earned false |
| Quality gates | `artifacts/resa_full/F06/quality_gates.txt` | 148 | `272c345c2d3f595ec2e2770a4454b1de59d6e9e8b06c42e4f53933a8e2491bc1` | yes | Gate transcript |
| Command log | `artifacts/resa_full/F06/command_log.json` | 1632 | `6fc302bc0614a1e307d48b772b07942c0f0443e5a0e7021959c4afece44ff879` | yes | Commands/exit codes |
| F06 manifest | `artifacts/resa_full/F06/manifest.json` | 1986 | `6764925be976019fdddecff33ec408f16ff5b2318e11850653a2b00b80b09111` | yes | Hash inventory |
| Ledger | `artifacts/resa_full/resource_ledger.json` | 15777 | `51e88d2e31e23fec95be5a1c5cff8438ae56189245f5145bed7f4fe1013c915d` | yes | Spend accounting |
| R weights | `artifacts/resa_full/F06/r_stateless.safetensors` | 5800 | `a0f5bcfaf5e46509b9f0b695e6cbe2d163f053194be97a35bac582fa04ee9f39` | no | Static R MLP (gitignored; not earned) |
| R checkpoint metadata | `artifacts/resa_full/checkpoints/F06_R_v1/metadata.json` | 190 | `984d43e9eee1bdb4a5f5c863679d08d6489da0b562036c5a1878a3b2e4d3d8c0` | yes | Unearned R pin |

## Deviations / decisions
- Deviation: `freeze_E_writes` is false in sealed `phase_governance.yaml` even though writer/router parameters stay frozen. Run 1 with writes frozen never occupied E, so ordinary utility was 0 and suppress “success” was spurious. Episode writes are required for MemoryTrap-v1.
- Deviation: run 2 enabled writes but R logits were non-finite; eval treated NaN `p_e < 0.5` as false and collapsed always-on. Run 3 sealed `nan_to_num` on features/logits and fail-closed non-finite `p_e` to NONE. No extra epoch/lr/architecture search was performed.
- Deviation: learned R composite 0.6 beats always-on 0.4 only by collapsing to always-NULL, which also drops ordinary utility from 1.0 to 0.0. Earn requires mixed NULL and preserved ordinary utility. Playbook fallback selects always-on for later phases.
- Deviation: F06 ran on CUDA / float16 (`NVIDIA GeForce RTX 4090`, RunPod @ $0.74/h quoted) as F03–F05, not the F02-R01 MPS host. Per-run `charged_usd` was not invented.
- Why required: NULL/trust cannot be measured if E is empty. NaN logits are not a legitimate source policy. Conditional memory is not the same as always-off.
- Scientific impact: always-on retrieval still returns ordinary answers at 1.0 and is the promoted F06 reader policy. Learned R is retained as unearned weights only. Spend accounting does not invent F06 rental beyond the $5.79 F05-C01 observation.
- Was it authorized before affected held-out outputs were inspected?: yes; `phase_governance.yaml` sealed R/reader/curriculum/thresholds before the promoted holdout. Runs 1–2 were fail-closed and not promoted. No confirmatory fixtures were opened. Broad tuning was not used.
- Decision-record ID: none required; `DR-2026-08-28-RESA-FULL-001` remains the track authorization; `DR-2026-08-29-RESA-FULL-004` remains the frozen addresser.

## Gate decision
- Work-package acceptance: PASS
- Evidence: stateless NONE/E R implemented without hidden labels or `R_state`; MemoryTrap-v1 + ordinary fixtures; NULL calibrated against always-on, static, random, force-memory, and force-no-memory; learned R did not earn mixed conditional use; always-on selected for later phases as specified; F03 regression 1.0 at 1/4/8; oracle canary 8/8; hidden-carrier scan PASS; quality gates pass; F06 charged USD not invented; F03/F04/F05 artifacts not overwritten.
- What this does **not** establish: no earned mixed trust/NULL policy; no trained S→E context gate; no F / joint arbitration; no admission/retention under capacity; no confirmatory evidence; no POM causal continuity; KeyGeometry-v1 failure does not license `P_sep`.

## Next-step readiness
- Ready for next work package: yes
- Authorized next work package, if yes: P-F07 (admission/retention under capacity pressure), subject to the playbook entry gate (P-F06 reviewed), using the simpler always-on reader (`selected_policy: always_use_e`; `r_earned: false`)
- Blocking items: none for F06 itself; later packages must not promote unearned `stateless_trust_v1` as the deployed memory-use policy
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F06",
  "status": "PASS",
  "starting_commit": "769739ed0889e4fea5d8ea5376b8a8bd72549dd9",
  "implementation_or_evidence_commit": "7262d75b1fd236f5a21bb92946c62563e62d2b77",
  "working_tree_clean": true,
  "active_features": {
    "E": "ON",
    "Cpsi": "ON",
    "S": "ON",
    "context_gate": "OFF",
    "trust_gate": "ON_NOT_EARNED",
    "admission": "ON",
    "retention": "OFF",
    "F": "OFF",
    "joint_arbitration": "OFF",
    "external_archive": "OFF",
    "reader": "gated_residual+cosine_top1_v1",
    "selected_policy": "always_use_e"
  },
  "state_bytes": {"E": 262400, "S": 128, "F": 0, "R_state": 0, "total": 262528},
  "resource_delta": {"accelerator_hours": 0.136738, "rental_usd": 0.0},
  "first_failing_dependency": "R/governance mixed NONE/E (learned collapsed always-NULL; always-on selected)",
  "deviations": [
    "freeze_E_writes false so episode writes occupy E",
    "NaN fail-closed to NONE on sealed run 3",
    "learned R not earned; always-on fallback"
  ],
  "blockers": [],
  "ready_for_next_work_package": true,
  "r_earned": false,
  "selected_policy": "always_use_e",
  "do_not_implement": "P-F07"
}
```
