# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F08
- Status: PASS
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-30T06:56:34-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `51841c1645a44f3d7431833a959266051ea575a6`
- Implementation/evidence commit: `268ccdc91e58aafa9010b5339f65e07e000caedf`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `feat(resa-full): add fast-plastic memory lane`
- Suggested report commit message: `docs(P-F08): record milestone report`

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
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); F08 F-only qualification uses reader `noop` (no E read); F-vs-E comparison chassis is F04 E+Cpsi (`artifacts/resa_full/checkpoints/F04_E_Cpsi_v1/`) with frozen F02-R01 `gated_residual` + `cosine_top1_v1`. F06-C01 fallback handoff `configs/resa_full/f06_fallback_handoff.yaml` SHA-256 `7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f` is inherited and was not mutated. Learned F06 R weights and learned F07 admission/retention weights were not loaded.
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_f.yaml` SHA-256 `d189ec052703e15222841ad4ca8dbd9a580abb47ea31f2e78440d8c2d4659230`; F07 pin `configs/resa_full/phase_retention.yaml` SHA-256 `b1efdbdecdb68e8dd4ef5c55b4d8b7489cec859cbce7169372b069250da6f0b3` (not mutated; `enable_F: false`); F06 training pin `configs/resa_full/phase_governance.yaml` SHA-256 `a1e27ef0e40a0c8d62046218a05db9e2a88b6fa3adedc44da9695b1a41045a78` (not mutated); sealed F02-R01 reader `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` SHA-256 `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3`; chassis seed `0`; training seed `0`; `f_operator.kind: mone_delta_v1`; `eta=0.5`; `momentum_beta=0.9`; `nesterov=0.5`; `acc_mix=0.1`; `lr_decay=0.05`; `value_scale=50.0`; `projection_seed=0`; `rank=8`; `n_layers=1`; `hidden_dim=16`; `diffuse_len=48`; sealed `f_complementary_min_lift_vs_e=0.05`; `f_min_state_only_lift=0.25`; `enable_trust_gate=false`; selected reader policy `always_use_e`; selected capacity policy `recency`; `enable_joint_arbitration=false`
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` (F00 PASS; implementation `b4821d992b20e64f84bf587c00d8978560b4693f`); `docs/progress/resa_full/p_f01_report.md` (F01 PASS; implementation `cd37685d08921af4400938bed88b63c50f57eee8`); `docs/progress/resa_full/p_f01_external_review_correction_001.md` (correction `9fa4bdb49d5cc8fc7402c69e3aa206f0bc52c336`); `docs/progress/resa_full/p_f02_report.md` (F02 tiny-GPT2 PASS; implementation `904fc9174f92835929477383d6410a52ca736495`); `docs/progress/resa_full/p_f02_addressability_repair_001.md` (F02-R01 PASS; implementation `801d296ac51ead9474c10ea02b1d849735a6be82`; report `de9615ad6b64e085318504a3a33bbddef88c6628`); `docs/progress/resa_full/p_f03_report.md` (F03 PASS; implementation `8ad06267b95fcae199f306a363de14475e9e782f`; report `67555b5c5e8493d29372248be582035c5a1d3c61`); `docs/progress/resa_full/p_f03_external_review_correction_001.md` (F03-C01 applied; implementation `f0131ef4a80d1682789c1508e8aa579382d03562`; report `81212ddd120477c91f8a8594f958386ecf0172f7`); `docs/progress/resa_full/p_f04_report.md` (F04 PASS; implementation `71d39b4bb856ddaac35987d582adc7cd435f1b95`; report `6643694f3c281b81e6445245afd38237b7a9153e`); `docs/progress/resa_full/p_f04_external_review_correction_001.md` (F04-C01 applied; implementation `8b926b735dfc70a128f7a62e4724b4a8f4931987`; report `6b5daabc9d1d4a6cc5a6e4560787783ebe4d1477`); `docs/progress/resa_full/p_f05_report.md` (F05 PASS; implementation `ff9b24facbc9cfe8cf54740263da210c6d0ae112`; report `5eec5deaf6f8eab58beddacb9058593a03632b8d`); `docs/progress/resa_full/p_f05_external_review_correction_001.md` (F05-C01 applied; implementation `784c669a1764b8c3a9f4fee36e014fc32f1ee973`; report `769739ed0889e4fea5d8ea5376b8a8bd72549dd9`); `docs/progress/resa_full/p_f06_report.md` (F06 PASS; implementation `7262d75b1fd236f5a21bb92946c62563e62d2b77`; report `6348ee88167650656bb2976bb9fa083c0a857aab`); `docs/progress/resa_full/p_f06_external_review_correction_001.md` (F06-C01 applied; implementation `1964d9092a021eb8f72b3b2658d2ad8a213b7dd1`; report `d5053f8b122e08621cd087ac4f7de67afaab6a3d`); `docs/progress/resa_full/p_f07_report.md` (F07 PASS; implementation `d24829faf98186f0bac4209f99a45eb107e7e093`; report `51841c1645a44f3d7431833a959266051ea575a6`; report SHA-256 `a1178327a6ccb55f089ae91275154e8143ddea4ef5c10ef2678dcaca2f41c21a`)

## Scope completed
- Stage D authorization recorded on the resource ledger before scientific F08: one `accounting_reconciliation` of `$1.48` / `0` accelerator hours, bringing cumulative rental to **$8.33**. Stage D ceiling **$150** covers P-F08 and P-F09. `review_authorized` remains false. Subsequent scientific `charged_usd` is `pending_user_observed_billing`.
- MoNe-like fast-plastic F (`mone_delta_v1`) behind `enable_F`: one rank-factorized delta-rule layer around the frozen decoder. Canonical F is `fast_weights`, `momentum`, `update_acc`, and `step_counter`. Frozen projections `W_k` / `W_v` are static parameters, not F.
- F qualified alone first (`phase_f.yaml`: E/S/Cpsi/admission/retention/trust/joint all false; reader `noop`). Complete-F census, omission negatives, and fresh-process restore of read plus subsequent update.
- E-only vs F-only on held-out engineering tasks: discrete one-shot bindings, diffuse length-48 streams, and multi-query reuse. State bytes and update/read latency reported.
- Valid complete-F donor swap plus empty and random F controls. Episode-level addressability is **not** claimed.
- F did not earn complementary utility. F remains disabled on the E/S/R release path (`phase_retention.yaml` / F06 fallback unchanged; `f_earned=false`; `f_active=false`). Learned F06 R and learned F07 admission/retention weights were not activated.
- P-F09 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | OFF on F-only pin; ON on E-comparison chassis | Qualification: `enable_E: false`. E-vs-F uses F04 E+Cpsi, 32 slots × 1024-d K/V float32 |
| Cpsi consolidator | OFF on F-only pin; ON (frozen) on E-comparison | F04 `learned_boundary` loaded only for the E lane |
| S context/access state | OFF | `enable_S: false` on F-only pin; release path still has frozen F05 S |
| Context gate | OFF | `enable_context_gate: false` |
| Trust/null gate | OFF | `enable_trust_gate: false`; `selected_reader_policy: always_use_e`; F06 R weights not loaded |
| Admission | OFF on F-only pin | Release path remains F07 recency; learned admission not loaded |
| Retention | OFF on F-only pin | Release path remains F07 recency; learned retention not loaded |
| F fast-plastic state | ON for qualification only; NOT EARNED | `enable_F: true` in `phase_f.yaml`; `mone_delta_v1`; 1544 logical bytes; `f_earned: false`; `f_active: false`; downstream `enable_F: false` |
| Joint arbitration | OFF | `enable_joint_arbitration: false`; E+F together fail closed until F09 |
| External archive | OFF | `external_archive.enabled: false` |
| Reader interface | noop on F-only pin | Qualification `interface: noop`. E-comparison keeps F02-R01 `gated_residual` + `cosine_top1_v1` |
| P_sep | OFF | `p_sep_enabled: false`; `geometry_failure_authorized: false` |

## Files changed
| Path | Action | Purpose |
|---|---|---|
| `configs/resa_full/phase_f.yaml` | add | F08 F-only qualification pin; Qwen3-0.6B CUDA float16; `mone_delta_v1` |
| `src/pom_resa_full/memory/fast_plastic.py` | update | MoNe-like delta-rule F; census-complete momentum/acc/step; key L2-normalize |
| `src/pom_resa_full/eval/fast_plastic.py` | add | Omission census, logical bytes, empty/random F controls |
| `src/pom_resa_full/f08_runner.py` | add | Recon+Stage D, census, restore worker, E vs F, donor swap |
| `src/pom_resa_full/chassis.py` | update | Instantiate F, inject residual, `write_fast_binding` / `observe_fast` / reset |
| `src/pom_resa_full/config.py` | update | `PhaseFConfig`; `enable_F` allowed; E+F without joint rejected |
| `src/pom_resa_full/state/schema.py` | update | `empty_fast_plastic` |
| `src/pom_resa_full/telemetry/resource_ledger.py` | update | Stage D $150 envelope; F08/F09 require Stage D |
| `src/pom_resa_full/training/curriculum.py` | update | F oneshot/diffuse/donor/reuse; actual-token disjointness |
| `src/pom_resa_full/cli.py` | update | `qualify-f`, `f08-restore-worker` |
| `scripts/resa_full/run_f08.py` | add | CLI wrapper |
| `tests/test_f08_f.py` | add | F-only pin, census fields, finite large-hidden, tiny chassis inject |
| `tests/test_f08_handoff.py` | add | Recency/always_use_e inheritance; recon+Stage D |
| `tests/test_config_flags.py` | update | F without E allowed; E+F without joint rejected |
| `artifacts/resa_full/F08/*` | add | Census, restore, E vs F, donor, summary, gates (snapshots gitignored) |
| `artifacts/resa_full/resource_ledger.json` | update | +$1.48 recon; F08 scientific hours; Stage D authorized |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F08/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 182 files already formatted | `artifacts/resa_full/F08/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: no issues found in 91 source files | `artifacts/resa_full/F08/quality_gates.txt` |
| `uv run pytest -q` | 0 | 194 passed | `artifacts/resa_full/F08/quality_gates.txt` |
| `uv run python -m pom_resa_full qualify-f --config configs/resa_full/phase_f.yaml --out artifacts/resa_full/F08` | 0 | Sealed: `status=PASS`; `f_earned=false`; `f_active=false`; census complete; restore matched | `artifacts/resa_full/F08/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Complete F carrier census | PASS | four fields required (`fast_weights`, `momentum`, `update_acc`, `step_counter`); `undeclared: []`; logical **1544** bytes |
| Fresh-process F restore | PASS | read `max_abs=0.0`; `read_ok=true`; parent/worker update hash `412fe29ad7f285e0443864e03c4b58b7b3ae28cd32014a99820dbf547b1a94ed`; pids 120130 / 120461 |
| F state-only utility | recorded (not earned) | oneshot F **0.0** vs F_null **0.0**; lift **0.0**; sealed min **0.25**; `carrier_ok=false` |
| E vs F oneshot | recorded | E **1.0** (n=40, 262400 B); F **0.0** (1544 B); F read 0.0155 s / update 0.1739 s; E read 0.0189 s / update 0.2155 s |
| E vs F diffuse (len 48) | recorded | E **1.0** (n=64); F **0.0** (n=64); complementary lift **−1.0** |
| E vs F reuse | recorded | E **1.0** (n=96); F **0.0** (n=96) |
| Complementary vs E | recorded (not earned) | `complementary_lift=-1.0`; sealed min **0.05**; `f_earned=false` |
| Donor swap | recorded (not claimed) | swap accuracy **0.0**; intact **0.0**; null **0.0**; sham **1.0**; `episode_addressability_claimed=false` |
| Hidden-carrier scan | PASS | undeclared `[]`; restore worker `[]` |
| F06/F07 inheritance | PASS | handoff SHA-256 `7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f`; no `r_stateless.safetensors`; recency / always_use_e; trust gate off |
| Stage D authorization | PASS | recon `$1.48` / 0 h; cumulative rental **$8.33**; remaining Stage D **$141.67**; hard-stop remaining **$191.67** |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 182 files already formatted |
| `uv run mypy src` | PASS | no issues, 91 files |
| `uv run pytest -q` | PASS | 194 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen Qwen3-0.6B parameters; F projections frozen (not in Adam); 0 trainable F parameters |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; workspace destroyed at hard boundary |
| Canonical state complete for every active state class | PASS | F-only: F 1544 logical bytes; all four tensors required by omission tests |
| Fresh-process restore works | PASS | child pid ≠ parent; logits max_abs 0.0; post-update hashes match |
| Static parameters distinguished from trajectory state | PASS | `W_k` / `W_v` are frozen Linear weights; canonical F is weights+momentum+acc+step only |
| F momentum/update state censused if F active | PASS | `momentum` and `update_acc` required; omitting either diverges continuation |
| R/controller state censused if trajectory-dependent | PASS | `R_state` 0 bytes; runner fail-closes if fallback ships `r_stateless.safetensors` |
| Oracle reader canary still qualifies, if F02+ | N/A (this package) | F-only pin uses `noop`; E-comparison uses frozen F02-R01; F07 canary 8/8 not re-opened |
| Canonical confirmatory fixture firewall intact | PASS | F holdout tokens 34000/36000/35000; confirmatory fixtures were not opened |
| Future-probe leakage firewall intact | PASS | F08 curricula have no `later_probe` admission features; prior F00 tests remain in the 194-pass suite |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F08/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental **$8.33** of Stage D $150 / hard stop $200; F08 scientific `charged_usd=0` `pending_user_observed_billing` |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F03 `summary.json` still `9d44db2f…`; F04 `630f2758…`; F05 `43ef8b5d…`; F06 `d7dea540…`; F07 `bf8a191a…` |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 0 / 0 (F-only qualification; E-comparison chassis uses 262400 logical bytes and is not snapshotted here)
- S logical / serialized bytes: 0 / 0
- F logical / serialized bytes: 1544 / 1840 (safetensors) + 1070 (json); total serialized 2910
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none declared; `W_k`/`W_v` are static
- Total logical / serialized bytes: 1544 / 2910 (F-only snapshot)
- Parent/child state hash examples: census hash `b090dcda7f3b0fab49d544465084e4283fbf4a31f2555178102dc060e1ccc6b8`; restore post-update `412fe29ad7f285e0443864e03c4b58b7b3ae28cd32014a99820dbf547b1a94ed`
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: F 0; frozen projections `W_k` 16×1024 + `W_v` 8×1024 = 24576 static parameters; decoder 596049920 frozen
- Frozen parameters verified: Qwen3-0.6B backbone frozen; F projections `requires_grad=False`; E-comparison router/Cpsi frozen from F04
- TBPTT horizon: 1
- Detach sites: `hard_boundary`, `workspace`, `write_proposal`
- Active losses: none; F08 does not train F
- Grad norms / anomalies: none; first CUDA attempt produced NaN F weights before key L2-normalization; sealed run is finite
- Training-only state excluded from canonical state and why: no optimizer; projections are static modules; ephemeral prefix is not serialized

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Held-out engineering F curricula (not confirmatory), seed 0. Predeclared earn is complementary lift vs E ≥ 0.05 on diffuse or reuse **and** state-only lift ≥ 0.25. F08 is MoNe-**like**, not a full Q0–Q7 MoNe source reproduction.

- Model: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`, frozen
- Device / dtype: CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; F tensors float32
- F operator: `mone_delta_v1`; rank 8; 1 layer; mem_dim 16; Nesterov/heavy-ball/acc_mix/decaying η
- Oneshot (n=40 probes): E **1.0**; F **0.0**; F_null **0.0**; F state 1544 B vs E 262400 B
- Diffuse (n=64 probes, len 48): E **1.0**; F **0.0**
- Reuse (n=96 probes): E **1.0**; F **0.0**
- `f_state_only_lift`: 0.0
- `complementary_lift`: −1.0
- `f_earned`: false
- `f_active`: false
- Donor (n=8 pairs): swap **0.0**; intact **0.0**; null **0.0**; sham **1.0**; `episode_addressability_claimed: false`
- Logical / serialized F bytes: 1544 / 2910
- Wall / accelerator time (sealed): 236.647 s / 0.065735 h
- Peak allocated CUDA bytes: 2394082816
- Charged cost: $0.00 (`charged_usd_status=pending_user_observed_billing`); user-observed RunPod allocation through F07 review is **$8.33** after the +$1.48 recon; no new user-observed invoice after that observation

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | FAIL (F lane) | F oneshot accuracy 0.0; E lane 1.0 |
| Multi-binding / interference | FAIL (F lane) | F oneshot/reuse 0.0 at loads 1 and 4 |
| Selective revision | N/A (this package) | Cpsi not on F-only pin |
| Contextual retrieval | N/A | S off |
| Null/trust suppression | N/A (fallback) | trust gate off; always-use-E on release path |
| Admission/retention | N/A (inherited) | recency remains selected; F07 learned not loaded |
| F complementary utility | FAIL | complementary lift −1.0 vs sealed 0.05; F disabled |
| Hard restore | PASS | fresh-process F read+update hashes match |
| Donor/component intervention | recorded, not claimed | complete-F swap does not follow donor answers; sham stable |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency: F token retrieval / complementary utility. Rank-8 `mone_delta_v1` is a complete restorable carrier (census+restore PASS) but does not move argmax onto bound answers (oneshot/diffuse/reuse 0.0; state-only lift 0.0; complementary −1.0). Playbook fallback applies: keep F disabled; preserve the E/S/R release path. This is not an E-writer failure (E lane 1.0 on the same tasks) and not a census/restore failure.
- Reader: F-only pin is `noop`; E-comparison remains frozen F02-R01 `gated_residual` + `cosine_top1_v1`
- Key geometry: still FAIL on last-hidden Qwen cues (F03 KeyGeometry-v1). `P_sep` remains disabled
- E writer/router: F04 chassis used only as the E comparison lane; F07 recency occupancy not used for this comparison
- Cpsi: frozen at F04 earned weights on the E lane only
- S: not formed on the F-only pin
- R/governance: not loaded; `AlwaysUseEGovernance` on release path; `phase_governance.yaml` untouched
- Admission/retention: not active on the F-only pin; recency remains the selected capacity policy
- F: implemented, censused, restorable, **not earned**; `enable_F` stays false on `phase_retention.yaml`
- Multi-store arbitration: disabled; E+F without joint fail closed
- Unresolved interaction: F06-C01 selective-governance blocker remains (revisit no later than P-F09). KeyGeometry-v1 remains failed. F is not a complementary lane at this size/operator

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (accounting recon) | 0.000000 | 0.74 quoted | 1.48 (`final`) | 0 | n/a | 0.00 |
| RunPod / NVIDIA GeForce RTX 4090 (sealed scientific) | 0.065735 | 0.74 quoted | 0.00 (`pending_user_observed_billing`) | 2394082816 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.515244
- Cumulative track rental spend: $8.33 (user-observed through F07 review, including +$1.48 recon; no new invoice after that observation)
- Active hard ceiling: $200 (Stage D binds at $150; `$100` review gate is bypassed only by Stage D authorization)
- Remaining authorization: $141.67 Stage D remaining; $191.67 to hard stop
- Stage D provisional accelerator ceiling: ≤ 200 cumulative hours (0.515244 used)
- Charged USD after the $8.33 observation is not estimated from accelerator-active time

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Phase F config | `configs/resa_full/phase_f.yaml` | 4193 | `d189ec052703e15222841ad4ca8dbd9a580abb47ea31f2e78440d8c2d4659230` | yes | F08 F-only pin |
| F06 fallback handoff | `configs/resa_full/f06_fallback_handoff.yaml` | 6326 | `7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f` | yes | Inherited runtime (unchanged) |
| F state census | `artifacts/resa_full/F08/f_state_census.json` | 1926 | `5f360a63ca038073b45d184bdcce3079904b5e7ac173bc7a0565467280e3f236` | yes | Four-field census + omission |
| F restore report | `artifacts/resa_full/F08/f_restore_report.md` | 163 | `a969c23457e43e1074fadadc76987a11344eb8f9abb2b0488d722b8c9712eb60` | yes | Fresh-process restore |
| F restore JSON | `artifacts/resa_full/F08/f_restore.json` | 470 | `e817ceb963d596bce539e076b38c570d016deda91b3bd80c3d2ccb0085ce4a43` | yes | Restore hashes |
| E vs F | `artifacts/resa_full/F08/e_vs_f.csv` | 352 | `0e9a04f9aba1902df8afb3ca42ba179da77cc9a9ee377f550ac6d66826332422` | yes | Oneshot/diffuse/reuse |
| Donor swap | `artifacts/resa_full/F08/f_donor_swap.csv` | 597 | `28cb696724561a3c57fef4066d5a3bac7a5dbf1955f8521a4cc313af4abf8075` | yes | Complete-F swap + controls |
| Summary | `artifacts/resa_full/F08/summary.json` | 5284 | `414f2d94724435934c02d37c315d5ebd59947d3d7cadebf9b11430883c9341d3` | yes | PASS + f_earned false |
| Quality gates | `artifacts/resa_full/F08/quality_gates.txt` | 184 | `80d6e66c82191675096913b9b96abe136ede7c4ea80f8cf18d154cb2ff36a34b` | yes | Gate transcript |
| F08 manifest | `artifacts/resa_full/F08/manifest.json` | 1462 | `c75c86353109ca395b4526b201b5b700b0501c8d8abf1b2e23a94b29f66df484` | yes | Hash inventory |
| Ledger | `artifacts/resa_full/resource_ledger.json` | 20565 | `88da7565cd1f0ec6a7bdc984524fc4ca0c6aa4a057bf705a4631c125d1789279` | yes | Spend accounting + Stage D |

## Deviations / decisions
- Deviation: F08 is MoNe-**like** (`mone_delta_v1` rank-8 delta rule) rather than a full MoNe Q0–Q7 source reproduction. Keys are L2-normalized so Qwen hidden magnitudes stay finite in float32 F tensors.
- Deviation: F-only qualification uses reader `noop` and disables E/S/Cpsi/admission/retention/trust. E comparison uses the F04 E+Cpsi chassis, not F07 recency occupancy.
- Deviation: sealed complementary earn is lift ≥ 0.05 vs E on diffuse or reuse, plus state-only lift ≥ 0.25. Observed lifts are 0.0 / −1.0. F is not activated. Status is PASS because the carrier is censused and restorable and the playbook requires disabling F when it adds no complementary value.
- Deviation: a first CUDA attempt produced `F.fast_weights` NaN/Inf before key normalization. That attempt recorded no scientific ledger hours. The sealed run is the finite, restored result.
- Deviation: F08 scientific `charged_usd=0` with `pending_user_observed_billing`. Cost is not estimated from accelerator-active time.
- Why required: MoNe protocol is a separate carrier family; smallest practical module around the frozen decoder. F-alone then E-vs-F is the playbook order. Predeclared lift is the earn rule. Stage D recon is administrative and does not change earn rules.
- Scientific impact: later phases keep F off on the E/S/R release path. Joint arbitration (F09) must not treat unearned F as an active complementary lane. Selective-governance blocker remains.
- Was it authorized before affected held-out outputs were inspected?: yes; `phase_f.yaml` sealed operator, curricula, and 0.05 complementary lift before the promoted holdout. No confirmatory fixtures were opened. Broad architecture search was not used after inspecting holdout.
- Decision-record ID: none required; `DR-2026-08-28-RESA-FULL-001` remains the track authorization; Stage D $150 is recorded on the resource ledger.

## Gate decision
- Work-package acceptance: PASS
- Evidence: MoNe-like F implemented behind `enable_F`; complete four-field census with omission negatives; fresh-process restore of read and subsequent update; E vs F reported on oneshot/diffuse/reuse with state bytes and latency; donor swap run without episode-addressability claims; F adds no complementary utility so it stays disabled; E/S/R release path (F06 fallback + F07 recency + always_use_e) unchanged; Stage D authorized; quality gates pass; F08 charged USD not invented; F03–F07 artifacts not overwritten.
- What this does **not** establish: no earned F lane; no token-level F retrieval; no episode-level F addressability; no earned mixed trust/NULL policy; no trained S→E context gate; no joint arbitration; no confirmatory evidence; no POM causal continuity; KeyGeometry-v1 failure does not license `P_sep`.

## Next-step readiness
- Ready for next work package: yes, subject to the playbook entry gate (P-F08 reviewed)
- Authorized next work package, if yes: P-F09 (joint E/F arbitration), with F **not earned** (`f_earned: false`; `enable_F` remains false on the release path), recency under capacity pressure, and always-on reader (`always_use_e`; `r_earned: false`)
- Blocking items: later packages must not promote unearned F, unearned learned admission/retention, or unearned `stateless_trust_v1`; F06-C01 `selective_memory_use_governance` remains (revisit no later than P-F09)
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F08",
  "status": "PASS",
  "starting_commit": "51841c1645a44f3d7431833a959266051ea575a6",
  "implementation_or_evidence_commit": "268ccdc91e58aafa9010b5339f65e07e000caedf",
  "working_tree_clean": true,
  "active_features": {
    "E": "OFF_F_PIN",
    "Cpsi": "OFF_F_PIN",
    "S": "OFF",
    "context_gate": "OFF",
    "trust_gate": "OFF_FALLBACK",
    "admission": "OFF_F_PIN",
    "retention": "OFF_F_PIN",
    "F": "ON_QUALIFICATION_NOT_EARNED",
    "joint_arbitration": "OFF",
    "external_archive": "OFF",
    "reader": "noop",
    "reader_policy": "always_use_e",
    "selected_policy": "recency"
  },
  "state_bytes": {"E": 0, "S": 0, "F": 1544, "R_state": 0, "total": 1544},
  "resource_delta": {"accelerator_hours": 0.065735, "rental_usd": 1.48},
  "first_failing_dependency": "F complementary/state-only retrieval (lift 0.0 / -1.0; F disabled)",
  "deviations": [
    "MoNe-like rank-8 delta rule, not full MoNe Q0-Q7",
    "F-only noop reader; E comparison is F04 chassis",
    "F not earned; disabled on E/S/R release path",
    "scientific charged_usd pending_user_observed_billing"
  ],
  "blockers": ["selective_memory_use_governance (F06-C01; revisit by P-F09)"],
  "ready_for_next_work_package": true,
  "f_earned": false,
  "learned_admission_earned": false,
  "selected_policy": "recency",
  "r_earned": false,
  "do_not_implement": "P-F09"
}
```
