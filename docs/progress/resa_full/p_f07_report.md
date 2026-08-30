# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F07
- Status: PASS
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-29T23:04:12-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `d5053f8b122e08621cd087ac4f7de67afaab6a3d`
- Implementation/evidence commit: `d24829faf98186f0bac4209f99a45eb107e7e093`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `feat(resa-full): add admission and retention`
- Suggested report commit message: `docs(P-F07): record milestone report`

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
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader class from F02-R01: `gated_residual` + `cosine_top1_v1`, injection layer `-1`, gating `fixed_one`, 0 trainable reader parameters; F07 starts from F06-C01 fallback checkpoint `artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1/` and handoff `configs/resa_full/f06_fallback_handoff.yaml` SHA-256 `7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f`; F04 E+Cpsi checkpoint `artifacts/resa_full/checkpoints/F04_E_Cpsi_v1/` used only for the S-off no-pressure F03 regression chassis; F03 rematerialized router SHA-256 `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2`; Cpsi `00a2330d2ecebb31126d0009fb96a8864deddaa68a3aacc7fed35ace4fb086ea`; GDN2 `a73b1409dedcef42abb32ba457edd6290f63109ccf30b5b2a8fe5e7235812d07`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_retention.yaml` SHA-256 `b1efdbdecdb68e8dd4ef5c55b4d8b7489cec859cbce7169372b069250da6f0b3`; sealed F02-R01 reader `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` SHA-256 `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3`; F06 training pin `configs/resa_full/phase_governance.yaml` SHA-256 `a1e27ef0e40a0c8d62046218a05db9e2a88b6fa3adedc44da9695b1a41045a78` (not mutated; trust gate remains true there only); chassis seed `0`; training seed `0`; oracle canary seed `0`; `admission_lr=0.01`; `n_epochs=8`; `retention_operator.capacity_slots=4`; `learned_min_lift_vs_best_simple=0.05`; `max_identity_abs_corr=0.95`; `enable_trust_gate=false`; `enable_retention=true`; `enable_context_gate=false`; `freeze_S=true`; `freeze_router=true`; F remains OFF; persistent `R_state` forbidden; `r_stateless.safetensors` must not be present on the fallback checkpoint
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` (F00 PASS; implementation `b4821d992b20e64f84bf587c00d8978560b4693f`); `docs/progress/resa_full/p_f01_report.md` (F01 PASS; implementation `cd37685d08921af4400938bed88b63c50f57eee8`); `docs/progress/resa_full/p_f01_external_review_correction_001.md` (correction `9fa4bdb49d5cc8fc7402c69e3aa206f0bc52c336`); `docs/progress/resa_full/p_f02_report.md` (F02 tiny-GPT2 PASS; implementation `904fc9174f92835929477383d6410a52ca736495`); `docs/progress/resa_full/p_f02_addressability_repair_001.md` (F02-R01 PASS; implementation `801d296ac51ead9474c10ea02b1d849735a6be82`; report `de9615ad6b64e085318504a3a33bbddef88c6628`); `docs/progress/resa_full/p_f03_report.md` (F03 PASS; implementation `8ad06267b95fcae199f306a363de14475e9e782f`; report `67555b5c5e8493d29372248be582035c5a1d3c61`); `docs/progress/resa_full/p_f03_external_review_correction_001.md` (F03-C01 applied; implementation `f0131ef4a80d1682789c1508e8aa579382d03562`; report `81212ddd120477c91f8a8594f958386ecf0172f7`); `docs/progress/resa_full/p_f04_report.md` (F04 PASS; implementation `71d39b4bb856ddaac35987d582adc7cd435f1b95`; report `6643694f3c281b81e6445245afd38237b7a9153e`); `docs/progress/resa_full/p_f04_external_review_correction_001.md` (F04-C01 applied; implementation `8b926b735dfc70a128f7a62e4724b4a8f4931987`; report `6b5daabc9d1d4a6cc5a6e4560787783ebe4d1477`); `docs/progress/resa_full/p_f05_report.md` (F05 PASS; implementation `ff9b24facbc9cfe8cf54740263da210c6d0ae112`; report `5eec5deaf6f8eab58beddacb9058593a03632b8d`); `docs/progress/resa_full/p_f05_external_review_correction_001.md` (F05-C01 applied; implementation `784c669a1764b8c3a9f4fee36e014fc32f1ee973`; report `769739ed0889e4fea5d8ea5376b8a8bd72549dd9`); `docs/progress/resa_full/p_f06_report.md` (F06 PASS; implementation `7262d75b1fd236f5a21bb92946c62563e62d2b77`; report `6348ee88167650656bb2976bb9fa083c0a857aab`; report SHA-256 `b33246d91167361af933e83285a8d5e2c90aa51e23e14931daf87b030a8816a1`); `docs/progress/resa_full/p_f06_external_review_correction_001.md` (F06-C01 applied; implementation `1964d9092a021eb8f72b3b2658d2ad8a213b7dd1`; report `d5053f8b122e08621cd087ac4f7de67afaab6a3d`; report SHA-256 `53cbadb189361068c3866a1b26badd831961bbdd0eef23bcb2d42c6b5199b716`)

## Scope completed
- Admission and retention under an occupancy ceiling of 4 of 32 physical E slots. Physical slot count stays 32 so the F03 router still loads. Capacity saturation is the occupancy ceiling; no external archive is enabled.
- Admission baselines: always-write (write until cap, then refuse; no eviction), random, and learned MLP. Retention baselines: FIFO, recency, weakest (typed strength bands), random, learned, and no-op. Always-write under pressure is refuse-when-full, not silent overwrite.
- Typed retention strength encoding: rule 4000, provenance 3000, schema 2000, episodic 1000, plus sequence residue. Weakest eviction uses those bands. Memory-class one-hots are allowed admission features; later_probe, event_kind, cue/answer tokens, and fixture id are forbidden features.
- Capacity-pressure curricula: valuable_rare, surprising_noise, repeated_evidence, conflicting_episode, delayed_important, rule_constraint, provenance_reference. Tokens: cues 22000/26000, answers 24000/28000, noise 23000/27000. Templates `delayed_first` and `delayed_mid`. `later_probe` is episode structure for delayed labels only; it is not an admission feature.
- Learned admission MLP (12→32→1) trained with BCE on delayed `later_probe` labels after each development episode. Learned retention MLP (4→16→1) is instantiated and saved with the learned policy but is not given a sealed eviction loss. Sealed earn: lift vs best simple ≥ 0.05, identity correlations under 0.95, occupancy bounded, no-pressure F03/oracle intact. Learned did not earn; recency selected.
- F03 one-shot binding regression at loads 1/4/8 on a separate S-off F04 chassis (always-write / retention no-op), plus the oracle reader canary. P-F08 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (writer params frozen; episode writes enabled) | `enable_E: true`; 32 slots × 1024-d K/V float32; occupancy ceiling `capacity_slots: 4`; writer `sparse_routed_kv` Top-K=1; F03 router frozen; `freeze_E_writes: false` |
| Cpsi consolidator | ON (frozen, earned in F04) | `enable_Cpsi: true`; `learned_boundary`; `match_min_cosine=0.9995`; Cpsi 3 parameters frozen |
| S context/access state | ON (frozen operator, earned in F05) | `enable_S: true`; GDN2 vector; dim 32 float32; 128 logical bytes; `freeze_S: true` |
| Context gate | OFF | `enable_context_gate: false`; `s_may_condition_e` remains F05 permission only |
| Trust/null gate | OFF (F06-C01 fallback) | `enable_trust_gate: false`; `AlwaysUseEGovernance`; `r_earned: false`; `r_active: false`; training pin `phase_governance.yaml` still has `enable_trust_gate: true` and was not mutated |
| Admission | ON (under pressure) | `enable_admission: true`; evaluated always-write / random / learned; deployed selected policy is recency (admit-all + evict) |
| Retention | ON (under pressure only) | `enable_retention: true`; FIFO / recency / weakest / random / learned compared; selected `recency`; no-pressure regression uses retention no-op on S-off F04 chassis |
| F fast-plastic state | OFF | `enable_F: false` |
| Joint arbitration | OFF | `enable_joint_arbitration: false` |
| External archive | OFF | `external_archive.enabled: false` |
| Reader interface | ON (frozen) | `gated_residual` + `cosine_top1_v1`; layer `-1`; gate `1.0`; `value_scale` 50.0; `selected_policy: always_use_e` |
| P_sep | OFF | `p_sep_enabled: false`; `geometry_failure_authorized: false` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `configs/resa_full/phase_retention.yaml` | add | F07 capacity-pressure pin; inherits F06 fallback; trust gate off; retention on; sealed 0.05 lift |
| `src/pom_resa_full/memory/admission.py` | update | Always-write / random / learned admission; 12 non-leaking features |
| `src/pom_resa_full/memory/retention.py` | update | FIFO / recency / weakest / random / learned / no-op; typed strength bands |
| `src/pom_resa_full/eval/retention.py` | add | Utility, write rate, typed retention, identity correlations, earn helper |
| `src/pom_resa_full/f07_runner.py` | add | Train learned admit, eval six policies, F03/oracle regression, ledger |
| `src/pom_resa_full/chassis.py` | update | Occupancy ceiling, admit-then-evict-or-refuse, stamp after evict, memory_class on commit |
| `src/pom_resa_full/config.py` | update | `PhaseRetentionConfig`; `enable_retention` allowed; F07 classified before F06 fallback |
| `src/pom_resa_full/training/curriculum.py` | update | Capacity-pressure event kinds, delayed templates, disjoint holdout |
| `src/pom_resa_full/cli.py` | update | `train-retention` |
| `src/pom_resa_full/memory/__init__.py` | update | Export F07 admission/retention types |
| `scripts/resa_full/run_f07.py` | add | CLI wrapper |
| `tests/test_f07_curriculum.py` | add | Event mixture, delayed labels, disjoint holdout |
| `tests/test_f07_retention.py` | add | Occupancy bound, non-leaking features, typed bands, always-write refuse |
| `tests/test_f07_handoff.py` | add | F06 fallback inheritance; trust gate off; R not loaded |
| `tests/test_config_flags.py` | update | `enable_retention` allowed with E |
| `artifacts/resa_full/F07/*` | add | CSVs, summary, gates, manifest (weights gitignored) |
| `artifacts/resa_full/checkpoints/F07_admission_retention_v1/metadata.json` | add | Unearned learned pin (`selected_policy: recency`) |
| `artifacts/resa_full/resource_ledger.json` | update | One RunPod F07 scientific entry; charged USD not invented |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F07/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 175 files already formatted | `artifacts/resa_full/F07/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: no issues found in 89 source files | `artifacts/resa_full/F07/quality_gates.txt` |
| `uv run pytest -q` | 0 | 185 passed | `artifacts/resa_full/F07/quality_gates.txt` |
| `uv run python -m pom_resa_full train-retention --config configs/resa_full/phase_retention.yaml --out artifacts/resa_full/F07` | 0 | Sealed: `status=PASS`; `learned_earned=false`; `selected_policy=recency`; occupancy ≤ 4 | `artifacts/resa_full/F07/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Always-write under pressure | recorded | utility **0.333**; write_rate **0.364**; noise_admit **0.667**; delayed_utility **1.0**; refuses after cap (no eviction) |
| FIFO | recorded | utility **0.417**; write_rate 1.0; delayed_utility 0.0 |
| Recency (best simple) | recorded | utility **0.500**; write_rate 1.0; noise_admit 1.0; delayed_utility 0.0 |
| Weakest | recorded | utility **0.500**; write_rate 1.0; delayed_utility 0.0 |
| Random | recorded | utility **0.396**; write_rate 0.511; delayed_utility 0.375 |
| Learned vs best simple | recorded (not earned) | utility **0.542**; lift **+0.0417** vs recency; sealed min lift **0.05**; `learned_earned=false` |
| Playbook “beats at least one baseline” | recorded | 0.542 > 0.500 (recency/weakest); not used to retrofit earn after inspecting holdout |
| Identity / fixture shortcut | PASS | admit vs answer **0.017**; vs cue **0.537**; vs later_probe **0.375**; vs event_kind_hash **0.176**; under `max_identity_abs_corr=0.95` |
| Occupancy bounded | PASS | `max_occupied=4` on every evaluated policy; `occupancy_ok=true` |
| Hidden labels unavailable to admission | PASS | feature names occupancy/surprise/recency/repeat/class one-hots only; `assert_admission_features_nonleaking` |
| No hidden external store | PASS | `external_archive.enabled: false`; census undeclared `[]` |
| F03 no-pressure regression (S-off chassis) | PASS | accuracy 1.0 at loads 1/4/8; weighted 1.0 |
| Oracle reader canary | PASS | 8/8 (`oracle_canary.passed: true`) |
| Hidden-carrier scan | PASS | undeclared `[]` |
| F06 fallback inheritance | PASS | handoff SHA-256 `7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f`; no `r_stateless.safetensors`; `enable_trust_gate: false` |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 175 files already formatted |
| `uv run mypy src` | PASS | no issues, 89 files |
| `uv run pytest -q` | PASS | 185 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen; admission 449 trainable; retention 97 instantiated; F03 router + Cpsi + GDN2 parameters frozen |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; ephemeral prefix destroyed; sanitation on write path |
| Canonical state complete for every active state class | PASS | E 262400 + S 128 + R_state 0 = 262528 logical bytes; admission/retention MLPs are static parameters |
| Fresh-process restore works | N/A (this package) | no new E/S restore snapshot; F06-C01 fallback `F06_fallback_E_Cpsi_S_v1` remains the S/E restore surface |
| Static parameters distinguished from trajectory state | PASS | backbone, router, Cpsi, GDN2, and F07 MLPs are not in `IntegratedMemoryState`; canonical S is `S.hidden` only; R is absent |
| F momentum/update state censused if F active | N/A | `enable_F: false` |
| R/controller state censused if trajectory-dependent | PASS | F07 does not load R; `R_state` 0 bytes; runner fail-closes if fallback ships `r_stateless.safetensors` |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 on frozen `gated_residual` + `cosine_top1_v1` |
| Canonical confirmatory fixture firewall intact | PASS | retention holdout uses engineering-holdout tokens 26000/28000/27000; confirmatory fixtures were not opened |
| Future-probe leakage firewall intact | PASS | `later_probe` is not an admission feature; prior F00 tests remain in the 185-pass suite |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F07/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental still **$6.85** of Stage C $100 / hard stop $200; F07 `charged_usd=0` `not_apportioned` |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F03 `summary.json` still `9d44db2f…`; F04 `summary.json` still `630f2758…`; F05 `summary.json` still `43ef8b5d…`; F06 `summary.json` still `d7dea540…` |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / 0 (F07 did not persist a new E restore snapshot; occupancy ceiling 4 of 32 slots)
- S logical / serialized bytes: 128 / 0 (canonical `S.hidden` only)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none declared; admission/retention MLP weights are static
- Total logical / serialized bytes: 262528 / 0
- Parent/child state hash examples: post-eval chassis state hash `65b61a190bbfffe51c18023dc3c673d02b28c5c2fd1f5ec881f3fb58c227b8bf`
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: admission MLP 12→32→1 = 449; retention MLP 4→16→1 = 97 (in Adam, no sealed eviction loss); reader 0; F03 router 32800 frozen; Cpsi 3 frozen; GDN2 frozen
- Frozen parameters verified: 596049920 (Qwen3-0.6B backbone) plus frozen router, Cpsi, and GDN2
- TBPTT horizon: 1
- Detach sites: `hard_boundary`, `workspace`, `write_proposal`; S is formed with frozen GDN2 and detached; E writer/router/Cpsi have no gradient
- Active losses: BCE-with-logits on per-event admission logits vs delayed `later_probe` labels from the same training episode; non-finite losses skipped; no vocab LM head; no E writer/router/Cpsi/S/R loss; no eviction-target loss
- Grad norms / anomalies: 8 epochs, mean train loss 0.649 → 0.550 (epoch 7); DirectEOpt not invoked; `P_sep` not enabled
- Training-only state excluded from canonical state and why: Adam optimizer state is static-parameter training state; ephemeral prefix is not serialized; `admission_learned.safetensors` / `retention_learned.safetensors` are gitignored static modules, not trajectory state

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Held-out engineering capacity-pressure episodes (not confirmatory), N=8 holdout episodes, training seed 0. Predeclared earn is lift ≥ 0.05 vs the best simple policy under matched occupancy, not raw “beats one baseline.”

- Model: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`, frozen
- Device / dtype: CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; E and S tensors float32
- Frozen interface: `gated_residual` + `cosine_top1_v1` (F02-R01)
- Writer/router/Cpsi/S: loaded from `F06_fallback_E_Cpsi_S_v1`; router/Cpsi/GDN2 frozen; episode E writes enabled; trust gate off
- Capacity: 4 occupied slots of 32 physical
- Always-write: utility **0.333**; write_rate 0.364; noise_admit 0.667; delayed_utility **1.0**; false_eviction 0.667; false_retention 0.667; typed rule 1.0 / episodic 0.25
- FIFO: utility **0.417**; write_rate 1.0; delayed_utility 0.0
- Recency: utility **0.500**; write_rate 1.0; noise_admit 1.0; delayed_utility 0.0; useful_per_write 0.273; useful_per_occupied_byte 9.15e-05
- Weakest: utility **0.500**; write_rate 1.0; delayed_utility 0.0; typed rule 1.0 / provenance 1.0
- Random: utility **0.396**; write_rate 0.511; delayed_utility 0.375
- Learned: utility **0.542**; write_rate 0.670; noise_admit 0.250; delayed_utility 0.0; false_eviction 0.458; false_retention 0.250; useful_per_write 0.444; useful_per_occupied_byte 9.91e-05; typed episodic 0.656 / provenance 0.625 / rule 0.0 / schema 0.0
- `learned_lift_vs_best_simple`: 0.0417
- `learned_earned`: false
- `selected_policy`: `recency`
- F03 regression: 1.0 at n=1,4,8 on S-off F04 chassis
- Oracle canary: 8/8
- Logical / serialized state bytes: 262528 / 0
- Wall / accelerator time (sealed): 268.614 s / 0.074615 h
- Peak allocated CUDA bytes: 1211223552
- Charged cost: $0.00 (`charged_usd_status=not_apportioned`); user-observed RunPod allocation through F06-C01 review remains $6.85; F07 Pod time not given a new user-observed invoice in this run

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | F03 regression 1.0 at loads 1/4/8 on S-off chassis after F07 train |
| Multi-binding / interference | PASS | F03 regression 1.0 at n=8 |
| Selective revision | N/A (this package) | Cpsi frozen; F04 earn unchanged |
| Contextual retrieval | N/A (gate off) | S formed; `enable_context_gate` remains false |
| Null/trust suppression | N/A (fallback) | trust gate off; always-use-E; F06-C01 selective-governance blocker unresolved |
| Admission/retention | PASS (simple selected) | six-policy pressure eval; occupancy bounded; learned not earned; recency selected |
| F complementary utility | N/A | F08 |
| Hard restore | N/A (this package) | no new E/S snapshot; F06-C01 fallback unchanged |
| Donor/component intervention | N/A (this package) | no new donor-swap; F03/F05 surfaces unchanged |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency: learned admission/retention earn vs sealed 0.05 lift. Learned holdout utility 0.542 beats recency/weakest 0.500 but misses the predeclared margin. Playbook fallback applies: keep the best simple deterministic policy (`recency`); do not keep learned just for architecture. This is not an E-writer failure (F03 regression 1.0) and not an occupancy leak (max occupied 4).
- Reader: frozen F02-R01 `gated_residual` + `cosine_top1_v1` still qualifies (oracle canary 8/8)
- Key geometry: still FAIL on last-hidden Qwen cues (F03 KeyGeometry-v1). `P_sep` remains disabled
- E writer/router: F03 router frozen; episode writes enabled; occupancy ceiling is software, not a resized router
- Cpsi: frozen at F04 earned weights; not retrained
- S: frozen GDN2 operator; F05 `S_GEOMETRY_WARNING` (rank ~1 bipolar axis) is unchanged. Context gate remains off
- R/governance: not loaded; `AlwaysUseEGovernance`; `phase_governance.yaml` trust-gate training pin untouched
- Admission/retention: always-write delayed_utility 1.0 but overall utility 0.333 (refuses after cap, so later noise is dropped and early delayed items can survive). Recency/FIFO delayed_utility 0.0 (admit-all then evict oldest). Learned lowers noise admission to 0.250 and raises composite utility to 0.542, still below sealed lift. Learned eviction MLP had no sealed loss
- F: explicit no-op
- Multi-store arbitration: disabled
- Unresolved interaction: F06-C01 selective-governance blocker remains (revisit no later than P-F09). KeyGeometry-v1 remains failed. Learned retention is not a qualified typed controller

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (sealed) | 0.074615 | 0.74 quoted | 0.00 (`not_apportioned`) | 1211223552 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.449509
- Cumulative track rental spend: $6.85 (user-observed through F06-C01 review; no new invoice recorded for F07)
- Active hard ceiling: $200 (Stage C binds at $100)
- Remaining authorization: $93.15 Stage C remaining; $193.15 to hard stop

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Phase retention config | `configs/resa_full/phase_retention.yaml` | 7024 | `b1efdbdecdb68e8dd4ef5c55b4d8b7489cec859cbce7169372b069250da6f0b3` | yes | F07 capacity-pressure pin |
| F06 fallback handoff | `configs/resa_full/f06_fallback_handoff.yaml` | 6326 | `7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f` | yes | Inherited runtime (unchanged) |
| Retention curves | `artifacts/resa_full/F07/retention_curves.csv` | 3861 | `e9a75535667efcebfbda145741bf3e06022687b2747784d061ca794efe3e422a` | yes | Per-episode utility/occupancy |
| Write rate | `artifacts/resa_full/F07/write_rate.csv` | 57667 | `f40f8153e54225b9bdac9e48e67c37e47ef34084a2597561379c7c29f155387a` | yes | Per-write admit/evict rows |
| Baselines | `artifacts/resa_full/F07/baselines.csv` | 8086 | `90f0f925b110b1ca856560ff1e079e9c51d29bf68e00102966bb9d55d0a36063` | yes | Six-policy holdout summaries |
| Training curves | `artifacts/resa_full/F07/training_curves.json` | 643 | `505dd336643ee8f3b37e9fd968818dcec77b435a44bd2dfe0655afb5c6eda797` | yes | Per-epoch admit BCE |
| Summary | `artifacts/resa_full/F07/summary.json` | 6393 | `bf8a191a423d31b82c68cb3500050318a2a2d35ca17d30a55deef1eb35c75b11` | yes | PASS + learned_earned false |
| Quality gates | `artifacts/resa_full/F07/quality_gates.txt` | 184 | `c9b9ed50771f0a88b3ec935eb70ba915fee7e7fbe6d9db8e16c8cb919a8bab95` | yes | Gate transcript |
| Command log | `artifacts/resa_full/F07/command_log.json` | 591 | `d1a52df3a99d1e2a922ef0f3a3c759ea9950e6dba72a79569ed9e3b56a294536` | yes | Commands/exit codes |
| F07 manifest | `artifacts/resa_full/F07/manifest.json` | 2228 | `5466ac2ef40547e43df8e8e4f3e04c189bcb5101c6abbaf621510de8d0eb8110` | yes | Hash inventory |
| Ledger | `artifacts/resa_full/resource_ledger.json` | 18455 | `6e55b3074bdcfe123abd1da2bd4ee68daf909683d1f9793f3df2da97e7b177aa` | yes | Spend accounting |
| Admission weights | `artifacts/resa_full/F07/admission_learned.safetensors` | 2084 | `a4c56b646e10471dda36f7edd9aaab5229e50fe3f48880d7743216d9d01f4335` | no | Static admit MLP (gitignored; not earned) |
| Retention weights | `artifacts/resa_full/F07/retention_learned.safetensors` | 668 | `9e875d203958883fe2cab74f5a27676f2c3c0a77f8015f144c9a66db05e30199` | no | Static retain MLP (gitignored; not earned) |
| F07 checkpoint metadata | `artifacts/resa_full/checkpoints/F07_admission_retention_v1/metadata.json` | 228 | `2a79b489c4b8318942afe1bf9222f344e15ba53df94d0d900eb42d451055c588` | yes | Unearned pin; selected recency |

## Deviations / decisions
- Deviation: F07 inherits `F06_fallback_E_Cpsi_S_v1` + `always_use_e` with `enable_trust_gate: false`. The F06 training pin `phase_governance.yaml` keeps `enable_trust_gate: true` and was not mutated.
- Deviation: physical E remains 32 slots; capacity pressure is an occupancy ceiling of 4 so the F03 router checkpoint still loads.
- Deviation: learned utility 0.542 beats recency 0.500 (playbook “beats at least one baseline”) but sealed `learned_min_lift_vs_best_simple=0.05` was set before holdout. Earn is not retrofitted. Selected policy is recency.
- Deviation: the sealed learned loss supervises admission logits only. The learned eviction MLP is saved with the learned policy but has no eviction-target loss and is not the deployed policy.
- Deviation: F07 ran on CUDA / float16 (`NVIDIA GeForce RTX 4090`, RunPod @ $0.74/h quoted) as F03–F06, not the F02-R01 MPS host. Per-run `charged_usd` was not invented.
- Why required: F06-C01 forbids promoting unearned R. Occupancy must be bounded without resizing the frozen router. Predeclared lift is the earn rule. Admission labels may use later outcomes in the same training episode; eviction was not given a sealed target.
- Scientific impact: later phases use recency under capacity pressure, not the learned controller. Always-on E remains the reader policy. Spend accounting does not invent F07 rental beyond the $6.85 F06-C01 observation.
- Was it authorized before affected held-out outputs were inspected?: yes; `phase_retention.yaml` sealed capacity, curricula, identity cap, and 0.05 lift before the promoted holdout. No confirmatory fixtures were opened. Broad tuning was not used.
- Decision-record ID: none required; `DR-2026-08-28-RESA-FULL-001` remains the track authorization; `DR-2026-08-29-RESA-FULL-004` remains the frozen addresser.

## Gate decision
- Work-package acceptance: PASS
- Evidence: admission/retention implemented under an explicit occupancy ceiling; always-write, FIFO, recency, weakest, random, and learned compared on matched capacity; write rate, false retention/eviction, delayed utility, useful-per-byte/write, and typed-retention reported; future-probe labels are not admission features; learned did not meet the sealed 0.05 lift so recency is selected; no-pressure F03 regression 1.0 at 1/4/8; oracle canary 8/8; hidden-carrier scan PASS; quality gates pass; F07 charged USD not invented; F03/F04/F05/F06 artifacts not overwritten; F06 fallback handoff hash unchanged.
- What this does **not** establish: no earned learned admission/retention controller; no earned mixed trust/NULL policy; no trained S→E context gate; no F / joint arbitration; no confirmatory evidence; no POM causal continuity; KeyGeometry-v1 failure does not license `P_sep`.

## Next-step readiness
- Ready for next work package: yes, subject to the playbook entry gate (P-F07 reviewed) and F08’s Stage D authorization
- Authorized next work package, if yes: P-F08 (MoNe-like fast-plastic F), using recency under capacity pressure (`selected_policy: recency`; `learned_earned: false`) and the always-on reader (`always_use_e`; `r_earned: false`)
- Blocking items: none for F07 itself; later packages must not promote unearned learned admission/retention or unearned `stateless_trust_v1`; F06-C01 selective-governance blocker remains (revisit no later than P-F09); P-F08 additionally requires Stage D authorization and cumulative spend < $150
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F07",
  "status": "PASS",
  "starting_commit": "d5053f8b122e08621cd087ac4f7de67afaab6a3d",
  "implementation_or_evidence_commit": "d24829faf98186f0bac4209f99a45eb107e7e093",
  "working_tree_clean": true,
  "active_features": {
    "E": "ON",
    "Cpsi": "ON",
    "S": "ON",
    "context_gate": "OFF",
    "trust_gate": "OFF_FALLBACK",
    "admission": "ON",
    "retention": "ON_PRESSURE",
    "F": "OFF",
    "joint_arbitration": "OFF",
    "external_archive": "OFF",
    "reader": "gated_residual+cosine_top1_v1",
    "reader_policy": "always_use_e",
    "selected_policy": "recency"
  },
  "state_bytes": {"E": 262400, "S": 128, "F": 0, "R_state": 0, "total": 262528},
  "resource_delta": {"accelerator_hours": 0.074615, "rental_usd": 0.0},
  "first_failing_dependency": "learned admission/retention earn (lift 0.0417 < sealed 0.05; recency selected)",
  "deviations": [
    "inherit F06 fallback always_use_e; trust gate off at runtime",
    "occupancy ceiling 4 of 32 physical slots",
    "learned not earned; recency selected; sealed 0.05 not retrofitted",
    "learned eviction MLP unspecialized (admission BCE only)"
  ],
  "blockers": ["selective_memory_use_governance (F06-C01; revisit by P-F09)"],
  "ready_for_next_work_package": true,
  "learned_earned": false,
  "selected_policy": "recency",
  "r_earned": false,
  "do_not_implement": "P-F08"
}
```
