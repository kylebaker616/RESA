# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F05
- Status: PASS
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-29T18:40:10-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `6b5daabc9d1d4a6cc5a6e4560787783ebe4d1477`
- Implementation/evidence commit: `ff9b24facbc9cfe8cf54740263da210c6d0ae112`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `feat(resa-full): add qualified context state`
- Suggested report commit message: `docs(P-F05): record milestone report`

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
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader class from F02-R01: `gated_residual` + `cosine_top1_v1`, injection layer `-1`, gating `fixed_one`, 0 trainable reader parameters; F04 E+Cpsi checkpoint `artifacts/resa_full/checkpoints/F04_E_Cpsi_v1/` (canonical E hash `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8`); F03 rematerialized router SHA-256 `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_s.yaml` SHA-256 `2eb2ce286ba58f7eff9014c5db017e0d589b3a9f77a9effb4e45e99ffe38485d`; sealed F02-R01 reader `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` SHA-256 `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3`; chassis seed `0`; training seed `0`; oracle canary seed `0`; `s_lr=0.003`; `n_epochs=20`; GDN2 `write_init_bias=1.0`; `erase_init_bias=2.0`; `enable_context_gate=false`; `freeze_E_writes=true`; SQualification thresholds readout/donor ≥0.875, sham ≤0.625
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` (F00 PASS; implementation `b4821d992b20e64f84bf587c00d8978560b4693f`); `docs/progress/resa_full/p_f01_report.md` (F01 PASS; implementation `cd37685d08921af4400938bed88b63c50f57eee8`); `docs/progress/resa_full/p_f01_external_review_correction_001.md` (correction `9fa4bdb49d5cc8fc7402c69e3aa206f0bc52c336`); `docs/progress/resa_full/p_f02_report.md` (F02 tiny-GPT2 PASS; implementation `904fc9174f92835929477383d6410a52ca736495`); `docs/progress/resa_full/p_f02_addressability_repair_001.md` (F02-R01 PASS; implementation `801d296ac51ead9474c10ea02b1d849735a6be82`; report `de9615ad6b64e085318504a3a33bbddef88c6628`); `docs/progress/resa_full/p_f03_report.md` (F03 PASS; implementation `8ad06267b95fcae199f306a363de14475e9e782f`; report `67555b5c5e8493d29372248be582035c5a1d3c61`); `docs/progress/resa_full/p_f03_external_review_correction_001.md` (F03-C01 applied; implementation `f0131ef4a80d1682789c1508e8aa579382d03562`; report `81212ddd120477c91f8a8594f958386ecf0172f7`); `docs/progress/resa_full/p_f04_report.md` (F04 PASS; implementation `71d39b4bb856ddaac35987d582adc7cd435f1b95`; report `6643694f3c281b81e6445245afd38237b7a9153e`); `docs/progress/resa_full/p_f04_external_review_correction_001.md` (F04-C01 applied; implementation `8b926b735dfc70a128f7a62e4724b4a8f4931987`; report `6b5daabc9d1d4a6cc5a6e4560787783ebe4d1477`)

## Scope completed
- Compact GDN2-style vector context state S behind `enable_S`. Canonical S is `S.hidden` only (dim 32, float32, 128 logical bytes). Operator: `s' = α ⊙ (s − β (s·k̂) k̂) + β v`. Query-bias `W_q` and `context_gate_scale` remain zero-init and frozen; `enable_context_gate` stays false in sealed `phase_s.yaml`.
- Factual bindings remain assigned to frozen E. S is trained only on a 2-way schema/access classifier ρ(S), not vocab and not E answer tokens. E writer, F03 router, Cpsi, and the F02-R01 reader stay frozen (`freeze_E_writes: true`).
- Context curriculum: shared schema markers (A=`11000`, B=`11100`) with disjoint filler pools; ambiguous probe `13000`; distractor and delayed variants. Holdout tests the same schema IDs with unseen fillers.
- SQualification-v1: geometry/effective-rank diagnostics, deployed S readout on engineering-holdout episodes, and valid S_A/S_B donor substitution with E and current input fixed, plus sham donors. `S_GEOMETRY_WARNING` is recorded and is not a fail.
- After `SQUAL_PASS`, `s_may_condition_e` is set as a permission flag only. No S→E allocation/read gate was trained. Full S-off checkpoint `F05_S_off_v1` is retained as an exact copy of `F04_E_Cpsi_v1`.
- F03 one-shot binding regression at loads 1/4/8 on an S-off chassis sharing the frozen decoder, plus the oracle reader canary. P-F06 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON (frozen writes) | `enable_E: true`; 32 slots × 1024-d K/V float32; writer `sparse_routed_kv` Top-K=1; F03 router frozen; `freeze_E_writes: true` |
| Cpsi consolidator | ON (frozen, earned in F04) | `enable_Cpsi: true`; `learned_boundary`; `match_min_cosine=0.9995`; Cpsi 3 parameters frozen |
| S context/access state | ON (earned) | `enable_S: true`; GDN2 vector; dim 32 float32; 128 logical bytes; `s_active: true` |
| Context gate | OFF | `enable_context_gate: false`; `s_may_condition_e: true` is permission only, not a trained S→E map |
| Trust/null gate | OFF | `enable_trust_gate: false`; always-use-E |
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
| `configs/resa_full/phase_s.yaml` | add | F05 S training pin; E/Cpsi/reader frozen; context gate off |
| `src/pom_resa_full/memory/context_state.py` | update | Vector GDN2 operator, S readout, frozen query-bias |
| `src/pom_resa_full/eval/s_qualification.py` | add | Geometry, deployed readout, donor/sham SQualification-v1 |
| `src/pom_resa_full/f05_runner.py` | add | Train S, qualify, E-only regression, checkpoints, ledger |
| `src/pom_resa_full/chassis.py` | update | Commit S, observe_context, freeze_cpsi, embedding φ |
| `src/pom_resa_full/config.py` | update | `PhaseSConfig`, S operator/curriculum specs; `enable_S` allowed |
| `src/pom_resa_full/training/curriculum.py` | update | Context/schema episodes; shared markers; disjoint fillers |
| `src/pom_resa_full/state/schema.py` | update | `empty_context()` |
| `src/pom_resa_full/cli.py` | update | `train-s` |
| `scripts/resa_full/run_f05.py` | add | CLI wrapper |
| `tests/test_f05_s.py` | add | GDN2, geometry-warning-not-fail, donor E-hash, chassis freeze |
| `tests/test_f05_curriculum.py` | add | Shared markers; disjoint holdout fillers |
| `tests/test_config_flags.py` | update | `enable_S` allowed with E |
| `artifacts/resa_full/F05/*` | add | CSVs, summary, candidate 01 FAIL copy, gates |
| `artifacts/resa_full/checkpoints/F05_S_off_v1/` | add | Full S-off copy of F04_E_Cpsi_v1 |
| `artifacts/resa_full/checkpoints/F05_S_qualified_v1/` | add | Qualified GDN2 metadata (weights gitignored) |
| `artifacts/resa_full/resource_ledger.json` | update | Two RunPod F05 scientific entries; charged USD not invented |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F05/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 154 files already formatted | `artifacts/resa_full/F05/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: no issues found in 83 source files | `artifacts/resa_full/F05/quality_gates.txt` |
| `uv run pytest -q` | 0 | 153 passed | `artifacts/resa_full/F05/quality_gates.txt` |
| `uv run python -m pom_resa_full train-s --config configs/resa_full/phase_s.yaml --out artifacts/resa_full/F05` | 1 | Candidate 01 last-hidden φ; `status=FAIL`; `squal=SQUAL_FAIL_READOUT`; readout 0.5; S collapsed | `artifacts/resa_full/F05/candidate_01_last_hidden_phi/` |
| `uv run python -m pom_resa_full train-s --config configs/resa_full/phase_s.yaml --out artifacts/resa_full/F05` | 0 | Candidate 02 frozen-embedding φ + shared schema markers; `SQUAL_PASS`; `s_active=true` | `artifacts/resa_full/F05/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Deployed S readout (engineering holdout) | PASS | accuracy **1.0** on 16 holdout episodes (`s_readout.csv`); sealed minimum 0.875 |
| Valid S donor substitution | PASS | donor accuracy **1.0**; E hash unchanged on every row (`s_donor_swap.csv`); sealed minimum 0.875 |
| Sham donor | PASS | sham accuracy **0.444** ≤ 0.625 |
| Duplicate-E / not-vocab structural | PASS | 2-class schema readout; empty-E readout still 1.0; `s_readout_is_not_vocab_e_target: true` |
| Flattened linear probe (diagnostic) | recorded | 1.0; not the qualification metric (deployed readout is) |
| F03 basic-binding regression (S-off chassis) | PASS | accuracy 1.0 at loads 1/4/8; weighted 1.0 |
| Oracle reader canary | PASS | 8/8 (`oracle_canary.passed: true`) |
| Hidden-carrier scan | PASS | undeclared `[]` |
| `S_GEOMETRY_WARNING` | recorded (not a fail) | `s_geometry_warning: true`; effective rank 1.02 < 1.5; mean pairwise cosine −0.050 (not a cosine-collapse fail) |
| Candidate 01 (last-hidden φ) | FAIL (not promoted) | readout 0.5; donor 0.5; S ~zeros; `SQUAL_FAIL_READOUT` |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 154 files already formatted |
| `uv run mypy src` | PASS | no issues, 83 files |
| `uv run pytest -q` | PASS | 153 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen; S trainable 100483; query-bias 33793 frozen at zero; F03 router + Cpsi frozen |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; ephemeral prefix destroyed; sanitation on write path |
| Canonical state complete for every active state class | PASS | E 262400 + S 128 = 262528 logical bytes; GDN2 weights are static parameters |
| Fresh-process restore works | N/A (this package) | F05 census `serialized_bytes=0`; S-off restore surface is `F05_S_off_v1` / `F04_E_Cpsi_v1` canonical E |
| Static parameters distinguished from trajectory state | PASS | backbone, router, Cpsi, GDN2 modules are not in `IntegratedMemoryState`; canonical S is `S.hidden` only |
| F momentum/update state censused if F active | N/A | `enable_F: false` |
| R/controller state censused if trajectory-dependent | N/A | trust/joint off; always-use-E |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 on frozen `gated_residual` + `cosine_top1_v1` |
| Canonical confirmatory fixture firewall intact | PASS | context holdout uses engineering-holdout tokens; confirmatory fixtures were not opened |
| Future-probe leakage firewall intact | PASS | prior F00 tests remain in the 153-pass suite |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F05/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental still **$3.48** of Stage C $100 / hard stop $200; F05 `charged_usd=0` `not_apportioned` |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F03 `summary.json` still `9d44db2f…`; F04 `summary.json` still `630f2758…` |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / 0 (F05 did not persist a new E restore snapshot; `F05_S_off_v1` copies F04/F03 canonical E, serialized 263743)
- S logical / serialized bytes: 128 / 0 (canonical `S.hidden` only; no conv buffer)
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none declared; GDN2 weights are static
- Total logical / serialized bytes: 262528 / 0
- Parent/child state hash examples: S-off canonical state hash `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8` (identical to `F04_E_Cpsi_v1`); post-eval chassis state hash `e62d9890cb78ec7a3a1ffa9e2bb7390c960efd312f134dc276933c4cef4f7a79`
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: GDN2 + 2-way S readout 100483; query-bias 33793 frozen at zero; reader 0; F03 router 32800 frozen; Cpsi 3 frozen
- Frozen parameters verified: 596049920 (Qwen3-0.6B backbone) plus frozen router, Cpsi, and query-bias
- TBPTT horizon: 1
- Detach sites: `hard_boundary`, `workspace`, `write_proposal`; S recurrence is the trained path; E writes are frozen
- Active losses: 2-way schema NLL on deployed S readout ρ(S); no vocab LM head; no E writer/router/Cpsi loss
- Grad norms / anomalies: none recorded; backbone, router, Cpsi, and query-bias remain frozen; DirectEOpt not invoked; `P_sep` not enabled
- Training-only state excluded from canonical state and why: S optimizer state is static-parameter training state; ephemeral prefix is not serialized; GDN2 `.safetensors` are gitignored static modules, not trajectory S

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Held-out engineering context/schema episodes (not confirmatory), 2 schemas, 8 holdout episodes per schema across variants `{plain, distractor, delayed}`, training seed 0, holdout seeds recorded per row in `s_readout.csv` / `s_donor_swap.csv`. Predeclared qualification is deployed readout accuracy and valid donor accuracy, not the flattened probe and not `S_GEOMETRY_WARNING`.

- Model: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`, frozen
- Device / dtype: CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; E and S tensors float32
- Frozen interface: `gated_residual` + `cosine_top1_v1` (F02-R01)
- Writer/router/Cpsi: loaded from `F04_E_Cpsi_v1` and frozen; E writes disabled during S train
- S φ (promoted candidate 02): frozen input embeddings (`decoder.embed`), not last-hidden
- Schema construction: shared markers A=`11000` / B=`11100`; disjoint filler pools; ambiguous probe `13000`
- Deployed readout accuracy: **1.0** (16/16 holdout)
- Valid donor accuracy: **1.0**; E hash unchanged on every swap
- Sham donor accuracy: **0.444**
- Flattened probe accuracy: 1.0 (diagnostic)
- Empty-E readout accuracy: 1.0 (S does not require occupied E)
- F03 regression: 1.0 at n=1,4,8
- Oracle canary: 8/8
- Geometry: n=16 states; mean pairwise cosine −0.050; max pairwise cosine 1.0; effective rank 1.02; mean within L2 0.980; mean between L2 5.266; mean distractor cosine 0.130; `s_geometry_warning: true`
- Logical / serialized state bytes: 262528 / 0
- Wall / accelerator time (candidate 01 FAIL): 31.073296 s / 0.008631 h
- Wall / accelerator time (candidate 02 PASS): 17.759022 s / 0.004933 h
- Peak allocated CUDA bytes: 1211619328
- Charged cost: $0.00 per scientific entry (`charged_usd_status=not_apportioned`); user-observed RunPod allocation through F04 review remains $3.48; F05 Pod time not given a new user-observed invoice in this run

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | F03 regression 1.0 at loads 1/4/8 on S-off chassis after S train |
| Multi-binding / interference | PASS | F03 regression 1.0 at n=8 |
| Selective revision | N/A (this package) | Cpsi frozen; F04 earn unchanged |
| Contextual retrieval | PASS | deployed readout 1.0; valid donor 1.0; sham 0.444 |
| Null/trust suppression | N/A | F06 |
| Admission/retention | N/A (forced) | always-write / retention no-op; F07 |
| F complementary utility | N/A | F08 |
| Hard restore | N/A (this package) | S-off checkpoint copies F04 canonical E; no new E snapshot |
| Donor/component intervention | PASS | valid S_A/S_B swap with E/input fixed; E hash unchanged |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency: none for the promoted candidate 02. Candidate 01 failed first on SQualification readout (`SQUAL_FAIL_READOUT`): φ was Qwen last-hidden. KeyGeometry-v1 already showed nonce last-hiddens collapse (cosine ~0.94), so GDN2 saw nearly identical inputs, S stayed ~0, and readout was chance (0.5).
- Reader: frozen F02-R01 `gated_residual` + `cosine_top1_v1` still qualifies (oracle canary 8/8)
- Key geometry: still FAIL on last-hidden Qwen cues (F03 KeyGeometry-v1). `P_sep` remains disabled. Candidate 02 uses frozen embeddings for S φ only; it does not license `P_sep` or claim last-hidden addressability
- E writer/router: F03 router frozen; E writes frozen during S train; F03 regression 1.0
- Cpsi: frozen at F04 earned weights; not retrained
- S: earned on candidate 02 (`s_active: true`). Geometry warning remains because two-schema S is effectively a bipolar axis (rank 1.02 < 1.5); that is recorded, not a fail
- R/governance: always-use-E for F05; context gate off
- Admission/retention: always-write / no-op as specified
- F: explicit no-op
- Multi-store arbitration: disabled
- Unresolved interaction: KeyGeometry-v1 remains failed. `s_may_condition_e` is permission only; S does not yet condition E allocation/read. Geometry warning does not license skipping donor/readout gates.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (candidate 01 last-hidden φ; FAIL) | 0.008631 | 0.74 quoted | 0.00 (`not_apportioned`) | 1211619328 | n/a | 0.00 |
| RunPod / NVIDIA GeForce RTX 4090 (candidate 02 embedding φ; PASS) | 0.004933 | 0.74 quoted | 0.00 (`not_apportioned`) | 1211619328 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.215763
- Cumulative track rental spend: $3.48 (user-observed through F04 review; no new invoice recorded for F05)
- Active hard ceiling: $200 (Stage C binds at $100)
- Remaining authorization: $96.52 Stage C remaining; $196.52 to hard stop

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Phase S config | `configs/resa_full/phase_s.yaml` | 5044 | `2eb2ce286ba58f7eff9014c5db017e0d589b3a9f77a9effb4e45e99ffe38485d` | yes | S training pin |
| S geometry | `artifacts/resa_full/F05/s_geometry.json` | 3668 | `223171bfa02c482ef3ffe0f13cd5a77c1549528c6b9c2995a2841c69ea7e4c69` | yes | Rank / cosine diagnostic |
| S readout | `artifacts/resa_full/F05/s_readout.csv` | 1404 | `636bda9064dda42be29931c1c29c683c462bd27328ac7b3956f08b4fc1322dd0` | yes | Deployed holdout readout |
| S donor swap | `artifacts/resa_full/F05/s_donor_swap.csv` | 1582 | `1cf756d8c11e6c27327b8edc41502ad63e7143a9daff46809e0b05a2904bb10d` | yes | Valid + sham donors |
| Training curves | `artifacts/resa_full/F05/training_curves.json` | 2130 | `0b4bd918c854ee0d153bfb0e155bde3ed2926c8c75861ea228fbb1a039ee19ac` | yes | Per-epoch train telemetry |
| Summary | `artifacts/resa_full/F05/summary.json` | 1923 | `43ef8b5d80fabc2583209631264b052760841bb37515451718606324d03b6743` | yes | PASS + SQUAL_PASS |
| Quality gates | `artifacts/resa_full/F05/quality_gates.txt` | 148 | `6f3ef8ec863d9b672eeeca209293fc29f188fd3344d0502a562295a1145c64e1` | yes | Gate transcript |
| Command log | `artifacts/resa_full/F05/command_log.json` | 1055 | `13c2b27599e9462192e79ec6c01365b9a7b590c069ce2b7846a961a2fe53f82b` | yes | Commands/exit codes |
| F05 manifest | `artifacts/resa_full/F05/manifest.json` | 3235 | `65180fc93030ce52e8f8a78781d5f654f3f2327335846bc6237399ea65f717db` | yes | Hash inventory |
| Ledger | `artifacts/resa_full/resource_ledger.json` | 11627 | `7dae0535f616e7ad7cb985f00f16ed4122b2f60f5d349619cd694fd2e7e576e2` | yes | Spend accounting |
| GDN2 weights | `artifacts/resa_full/F05/s_gdn2.safetensors` | 538168 | `99eaf56bc2bd0b99cbbea3b7362fb864c986b69cfebad3125dfe2e7451792e74` | no | Static S operator (gitignored) |
| Candidate 01 summary | `artifacts/resa_full/F05/candidate_01_last_hidden_phi/summary.json` | 1917 | `801253d83856a318ae9e624d5e8da788043522e4f5f304a7247d4de4d53952fb` | yes | Last-hidden φ FAIL (not promoted) |
| S-off checkpoint metadata | `artifacts/resa_full/checkpoints/F05_S_off_v1/metadata.json` | 2554 | `bad0e52c5656c776cd93bb885ff7dd241d3c85e76f6ec091448b51a275ef3407` | yes | Full S-off copy of F04_E_Cpsi_v1 |
| S-qualified checkpoint metadata | `artifacts/resa_full/checkpoints/F05_S_qualified_v1/metadata.json` | 217 | `908500778ac80a069f2589baa1b5a5f8b077ac1b0c4f8f55404cb38da956116f` | yes | Qualified GDN2 pin |

## Deviations / decisions
- Deviation: candidate 01 used frozen Qwen last-hidden as GDN2 φ. S collapsed and failed readout (0.5). Candidate 02 sealed φ = frozen input embeddings and shared schema markers with disjoint fillers. `write_init_bias` was raised from the GDN2 default to 1.0 and `s_lr=0.003` / `n_epochs=20` were sealed in `phase_s.yaml` before the promoted holdout.
- Deviation: `S_GEOMETRY_WARNING` fired because effective rank 1.02 < 1.5. Mean pairwise cosine was −0.050, not a within-class cosine collapse. Two-schema S is a bipolar axis; the warning is recorded and is not a fail.
- Deviation: `s_may_condition_e: true` after `SQUAL_PASS` is a permission flag. `enable_context_gate` remains false; no S→E allocation/read map was trained.
- Deviation: F05 ran on CUDA / float16 (`NVIDIA GeForce RTX 4090`, RunPod @ $0.74/h quoted) as F03/F04, not the F02-R01 MPS host. Per-run `charged_usd` was not invented.
- Why required: last-hidden Qwen cues of distinct tokens have cosine ~0.94, so a recurrent GDN2 cannot form separable schema state from that φ. Geometry failure does not authorize `P_sep`. Rank-1 bipolar S is the expected geometry for a 2-class marker task.
- Scientific impact: promoted S discriminates held-out schema with E empty/fixed and changes the deployed readout under valid donor swap. E one-shot retrieval remains 1.0. Spend accounting does not invent F05 rental beyond the $3.48 F04-review observation.
- Was it authorized before affected held-out outputs were inspected?: yes; `phase_s.yaml` sealed S/reader/curriculum/thresholds before the promoted holdout was used for earn. Candidate 01 was fail-closed and not promoted. No confirmatory fixtures were opened.
- Decision-record ID: none required; `DR-2026-08-28-RESA-FULL-001` remains the track authorization; `DR-2026-08-29-RESA-FULL-004` remains the frozen addresser.

## Gate decision
- Work-package acceptance: PASS
- Evidence: `SQUAL_PASS`; deployed readout 1.0; valid donor 1.0 with E hash unchanged; sham 0.444; S is not a vocab/E-target duplicate (2-class, empty-E readout 1.0); F03 regression 1.0 at 1/4/8; oracle canary 8/8; `s_active: true`; S-off checkpoint retained; `S_GEOMETRY_WARNING` recorded and not treated as a fail; quality gates pass; F05 charged USD not invented; F03/F04 artifacts not overwritten.
- What this does **not** establish: no trained S→E context gate; no trust/NULL governance; no F / joint arbitration; no confirmatory evidence; no POM causal continuity; KeyGeometry-v1 failure does not license `P_sep`; S is a compact schema/access state, not an episodic store.

## Next-step readiness
- Ready for next work package: yes
- Authorized next work package, if yes: P-F06 (add memory governance, trust, and NULL retrieval), subject to the playbook entry gate (P-F05 reviewed)
- Blocking items: none for F05 itself; `enable_context_gate` remains false until a later package actually trains S-conditioned E access
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F05",
  "status": "PASS",
  "starting_commit": "6b5daabc9d1d4a6cc5a6e4560787783ebe4d1477",
  "implementation_or_evidence_commit": "ff9b24facbc9cfe8cf54740263da210c6d0ae112",
  "working_tree_clean": true,
  "active_features": {
    "E": "ON",
    "Cpsi": "ON",
    "S": "ON",
    "context_gate": "OFF",
    "trust_gate": "OFF",
    "admission": "ON",
    "retention": "OFF",
    "F": "OFF",
    "joint_arbitration": "OFF",
    "external_archive": "OFF",
    "reader": "gated_residual+cosine_top1_v1"
  },
  "state_bytes": {"E": 262400, "S": 128, "F": 0, "R_state": 0, "total": 262528},
  "resource_delta": {"accelerator_hours": 0.013565, "rental_usd": 0.0},
  "first_failing_dependency": "",
  "deviations": [
    "candidate 01 last-hidden φ SQUAL_FAIL_READOUT then candidate 02 frozen-embedding φ",
    "S_GEOMETRY_WARNING (rank 1.02) recorded and not a fail",
    "s_may_condition_e is permission only; enable_context_gate remains false",
    "CUDA RunPod RTX 4090 float16; charged_usd not invented",
    "F05 serialized_bytes=0; F05_S_off_v1 copies F04_E_Cpsi_v1 canonical E"
  ],
  "blockers": [],
  "ready_for_next_work_package": true
}
```
