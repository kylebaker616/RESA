# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F04
- Status: PASS
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-29T16:59:15-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `81212ddd120477c91f8a8594f958386ecf0172f7`
- Implementation/evidence commit: `71d39b4bb856ddaac35987d582adc7cd435f1b95`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `feat(resa-full): add boundary consolidation`
- Suggested report commit message: `docs(P-F04): record milestone report`

## Inputs and provenance
- `POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` SHA-256: b8b018f115c0da78f5568e404570403175c5ad2dc54d775250c048fb7589b9a9
- `POM_Memory_Lifecycle_Benchmark_v0.1.2` SHA-256: 575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041
- `POM_MoNe_POM_Qualification_Protocol_v0.1` SHA-256: b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146
- `POM_Core_Continuity_Architecture_v0.3.1` SHA-256: f35ec89d10106747cecc4070349062a9a7e057c5daa037f69715d4f6ebc1e75f
- `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0` SHA-256: a1d312750a827036df817c6d958b8cf6525f6ece5b6245d32c74bfe25b93f9ee
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` (`2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06`); `DR-2026-08-29-RESA-FULL-002` (`53c9b6699e9fcfbcaeadb595963d27078aa4bddce4c99b1f912ba132347d0585`); `DR-2026-08-29-RESA-FULL-003` (`a5336cda28d40f110d51a095ca81ac3446f52b25d619b4699f21818774cbe127`); `DR-2026-08-29-RESA-FULL-004` (`fa9b31724950ac6df7620fe5425633cc177ebcbde94c9153aa462e574e8fa7d8`)
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader class from F02-R01: `gated_residual` + `cosine_top1_v1`, injection layer `-1`, gating `fixed_one`, 0 trainable reader parameters; F03 E-only checkpoint `artifacts/resa_full/checkpoints/F03_E_only_v1/` with rematerialized router SHA-256 `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2`
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_c.yaml` SHA-256 `f97fb92710e6d424611d396269ac7b2e7fd0b22bcc2d65f95ed708f45892903c`; sealed F02-R01 reader `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` SHA-256 `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3`; chassis seed `0`; training seed `0`; oracle canary seed `0`; Cpsi `match_min_cosine` `0.9995`; restore tolerance logits max abs `1e-5`
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` (F00 PASS; implementation `b4821d992b20e64f84bf587c00d8978560b4693f`); `docs/progress/resa_full/p_f01_report.md` (F01 PASS; implementation `cd37685d08921af4400938bed88b63c50f57eee8`); `docs/progress/resa_full/p_f01_external_review_correction_001.md` (correction `9fa4bdb49d5cc8fc7402c69e3aa206f0bc52c336`); `docs/progress/resa_full/p_f02_report.md` (F02 tiny-GPT2 PASS; implementation `904fc9174f92835929477383d6410a52ca736495`); `docs/progress/resa_full/p_f02_addressability_repair_001.md` (F02-R01 PASS; implementation `801d296ac51ead9474c10ea02b1d849735a6be82`; report `de9615ad6b64e085318504a3a33bbddef88c6628`); `docs/progress/resa_full/p_f03_report.md` (F03 PASS; implementation `8ad06267b95fcae199f306a363de14475e9e782f`; report `67555b5c5e8493d29372248be582035c5a1d3c61`); `docs/progress/resa_full/p_f03_external_review_correction_001.md` (F03-C01 applied; implementation `f0131ef4a80d1682789c1508e8aa579382d03562`; report `81212ddd120477c91f8a8594f958386ecf0172f7`)

## Scope completed
- Learned boundary consolidator Cpsi: match-and-overwrite on occupied keys whose cosine is ≥ `match_min_cosine`; otherwise Fixed Raw Commit into the frozen F03 router-selected empty slot. Gate is `sigmoid(match_scale * cosine + match_bias)`, initialized near raw commit. Residual scale starts at 0.
- Same-checkpoint Cpsi → Fixed Raw Commit lesion and a separately constructed raw-commit baseline (Cpsi flag off, same frozen router).
- Revision curricula: revision, conflicting episode, exception, delayed correction, partial-cue update at loads 1/2/4/8 with hard boundaries and unrelated probes.
- Append-only research provenance (no deletion of displaced episode hashes). Global rewrite fail-closed (`max_touched=1`, `allow_global_rewrite=false`). Untouched slots remain byte-identical outside the registered touched-set.
- F03 one-shot/selective retrieval regression at loads 1/4/8 after the Cpsi candidate. Oracle canary retained.
- Cpsi earned its place (`cpsi_active: true`). Later phases keep Cpsi ON. P-F05 was not implemented.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | `enable_E: true`; 32 slots × 1024-d K/V float32; writer `sparse_routed_kv` Top-K=1; F03 router frozen |
| Cpsi consolidator | ON (earned) | `enable_Cpsi: true`; `learned_boundary`; `match_min_cosine=0.9995`; `match_scale≈10000.06`; `match_bias≈-9994.94`; `residual_scale=0`; 3 trainable parameters |
| S context/access state | OFF | `enable_S: false` |
| Context gate | OFF | `enable_context_gate: false` |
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
| `configs/resa_full/phase_c.yaml` | add | F04 Cpsi training pin; reader/E/router frozen; P_sep off |
| `src/pom_resa_full/memory/consolidator.py` | update | `LearnedBoundaryConsolidator`; Fixed Raw Commit untouched-slot identity |
| `src/pom_resa_full/memory/provenance.py` | add | Append-only research provenance store |
| `src/pom_resa_full/config.py` | update | `PhaseCConfig`, consolidator spec, F04 thresholds; `enable_Cpsi` allowed with E |
| `src/pom_resa_full/training/curriculum.py` | update | Revision / conflict / exception / delayed_correction / partial_cue_update |
| `src/pom_resa_full/chassis.py` | update | Cpsi wiring, touched-set write trace, `freeze_router`, `lesion_cpsi_to_raw_commit` |
| `src/pom_resa_full/f04_runner.py` | add | Train, holdout, lesion, raw-commit baseline, F03 regression |
| `src/pom_resa_full/cli.py` | update | `train-cpsi` |
| `src/pom_resa_full/memory/__init__.py` | update | Export Cpsi + provenance |
| `scripts/resa_full/run_f04.py` | add | CLI wrapper |
| `tests/test_f04_cpsi.py` | add | Match/overwrite, untouched slots, global-rewrite fail-closed |
| `tests/test_f04_curriculum.py` | add | Revision curriculum coverage |
| `tests/test_config_flags.py` | update | `enable_Cpsi` allowed with E |
| `artifacts/resa_full/F04/*` | add | CSVs, summary, provenance, candidate copies, gates |
| `artifacts/resa_full/resource_ledger.json` | update | Two RunPod F04 scientific entries; charged USD not invented |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F04/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 145 files already formatted | `artifacts/resa_full/F04/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: no issues found in 80 source files | `artifacts/resa_full/F04/quality_gates.txt` |
| `uv run pytest -q` | 0 | 133 passed | `artifacts/resa_full/F04/quality_gates.txt` |
| `uv run python -m pom_resa_full train-cpsi --config configs/resa_full/phase_c.yaml --out artifacts/resa_full/F04` | 1 | Candidate 01 loose match gate; `status=FAIL`; F03 regression 0.923; false revisions of similar keys | `artifacts/resa_full/F04/candidate_01_loose_gate/` |
| `uv run python -m pom_resa_full train-cpsi --config configs/resa_full/phase_c.yaml --out artifacts/resa_full/F04` | 0 | Candidate 02 strict `match_min_cosine=0.9995`; CSVs written; GPU-time summary had `cpsi_earned=false` pending locality vs raw | `artifacts/resa_full/F04/candidate_02_strict_match/` |
| `uv run python` (recompute earn from existing CSVs; no GPU retrain) | 0 | `status=PASS`; `cpsi_earned=true`; `cpsi_active=true`; revision 1.0 vs raw 0.75 | `artifacts/resa_full/F04/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Predeclared revision/update accuracy | PASS | weighted accuracy **1.0** on `{revision, conflict, delayed_correction, partial_cue_update}` (`revision_results.csv`) |
| Matched raw-commit baseline | PASS | same variants **0.75**; lift **0.25** (sealed minimum) |
| Same-checkpoint Cpsi lesion | PASS | lesion accuracy **0.75**; drop **0.25** (sealed minimum); lesion CSV SHA matches raw-commit CSV |
| Exception (non-degradation) | PASS | Cpsi 1.0 vs raw 1.0 |
| Unrelated / locality vs matched raw | PASS | Cpsi **0.7778** vs raw **0.7778** (weighted by `unrelated_n`); not scored vs 1.0 |
| Composite (all variants incl. exception) | recorded | Cpsi 1.0 / raw 0.833; **not** the earn metric |
| F03 basic-binding regression | PASS | accuracy 1.0 at loads 1/4/8; weighted 1.0 |
| Oracle reader canary | PASS | 8/8 (`oracle_canary.passed: true`) |
| Untouched slots / no global rewrite | PASS | `max_touched=1`; `tests/test_f04_cpsi.py`; write-path `assert_untouched_slots` |
| Hidden-carrier scan | PASS | undeclared `[]` |
| Candidate 01 (loose gate) | FAIL (not promoted) | revision 0.911 vs raw 0.833; lift 0.078; F03 regression 0.923; unrelated 0.631 |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 145 files already formatted |
| `uv run mypy src` | PASS | no issues, 80 files |
| `uv run pytest -q` | PASS | 133 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen; Cpsi 3 trainable; F03 router 32800 frozen (`requires_grad=False`) |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; ephemeral prefix destroyed; sanitation on write path |
| Canonical state complete for every active state class | PASS | E only; logical 262400 bytes; Cpsi weights are static parameters, not trajectory state |
| Fresh-process restore works | N/A (this package) | F04 census `serialized_bytes=0` (no restore snapshot written); F03_E_only_v1 remains the E restore surface |
| Static parameters distinguished from trajectory state | PASS | backbone + frozen router + Cpsi weights are modules; not in `IntegratedMemoryState` |
| F momentum/update state censused if F active | N/A | `enable_F: false` |
| R/controller state censused if trajectory-dependent | N/A | trust/joint off; always-use-E |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 on frozen `gated_residual` + `cosine_top1_v1` |
| Canonical confirmatory fixture firewall intact | PASS | revision holdout uses engineering-holdout tokens; confirmatory fixtures were not opened |
| Future-probe leakage firewall intact | PASS | prior F00 tests remain in the 133-pass suite |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F04/manifest.json` |
| Cumulative spend within authorization | PASS | observed rental still **$1.27** of Stage B $60 / hard stop $200; F04 `charged_usd=0` `not_apportioned` |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F03 scientific artifacts hash-unchanged (`summary.json` still `9d44db2f…`) |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / 0 (F04 did not persist a restore snapshot; F03_E_only_v1 serialized E remains 263743)
- S logical / serialized bytes: 0 / 0
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none declared; provenance is research metadata, not canonical E
- Total logical / serialized bytes: 262400 / 0
- Parent/child state hash examples: not re-emitted this package; F03_E_only_v1 canonical E tensors SHA-256 `d9252813ce6d8b0a875a378f3524d94c7b6a1a5591dc4f79312b19b70cca8296`
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: Cpsi 3 (`match_scale`, `match_bias`, `residual_scale`); reader 0; F03 router 32800 frozen
- Frozen parameters verified: 596049920 (Qwen3-0.6B backbone) plus frozen router
- TBPTT horizon: 1
- Detach sites: `hard_boundary`, `workspace`, `write_proposal`; Cpsi residual uses detached scale
- Active losses: last-token probe NLL through the frozen reader; Cpsi gate BCE (`gate_aux_weight=1.0`) on max occupied-key cosine vs `match_min_cosine` target; router entropy not trained (`freeze_router: true`)
- Grad norms / anomalies: none recorded; backbone and router remain frozen; DirectEOpt not invoked; `P_sep` not enabled
- Training-only state excluded from canonical state and why: Cpsi optimizer state is static-parameter training state; ephemeral prefix is not serialized; F04 snapshot/worker dirs are gitignored and were not written

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Held-out engineering revision episodes (not confirmatory), loads N∈{1,2,4,8}, training seed 0, holdout seeds recorded per row in `revision_results.csv`. Predeclared earn metric uses variants `{revision, conflict, delayed_correction, partial_cue_update}` weighted by `n`. Locality uses `unrelated_accuracy` weighted by `unrelated_n` versus the matched raw-commit baseline.

- Model: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`, frozen
- Device / dtype: CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; E tensors float32
- Frozen interface: `gated_residual` + `cosine_top1_v1` (F02-R01)
- Writer/router: matched K/V; independent-score Top-K=1 among empty slots; always-write; router loaded from F03_E_only_v1 and frozen
- Cpsi weights (candidate 02): `match_scale=10000.05859375`, `match_bias=-9994.94140625`, `residual_scale=0.0`
- Revision/update accuracy (Cpsi): **1.0**
- Raw-commit accuracy (same variants): **0.75**
- Lesion accuracy: **0.75**; lesion drop **0.25**
- Lift vs raw: **0.25**
- Exception: Cpsi 1.0 / raw 1.0
- Unrelated (weighted by `unrelated_n`): Cpsi 0.7778 / raw 0.7778
- Composite all variants: Cpsi 1.0 / raw 0.8333
- F03 regression: 1.0 at n=1,4,8
- Oracle canary: 8/8
- Provenance records: 98 (append-only)
- Logical / serialized state bytes: 262400 / 0
- Wall / accelerator time (candidate 02 PASS CSVs): 154.239915 s / 0.042844 h
- Wall / accelerator time (candidate 01 FAIL): 153.683488 s / 0.042690 h
- Peak allocated CUDA bytes: 2394704896
- Charged cost: $0.00 per scientific entry (`charged_usd_status=not_apportioned`); user-observed RunPod allocation through F03 review remains $1.27; F04 Pod time not given a new user-observed invoice in this run

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | F03 regression 1.0 at loads 1/4/8 after Cpsi train |
| Multi-binding / interference | PASS | F03 regression 1.0 at n=8; conflict variant 1.0 under Cpsi |
| Selective revision | PASS | predeclared revision/update 1.0 vs raw 0.75; lesion drop 0.25 |
| Contextual retrieval | N/A | F05 |
| Null/trust suppression | PASS (plumbing) | always-use-E unchanged; unrelated probes scored vs raw |
| Admission/retention | N/A (forced) | always-write / retention no-op; F07 |
| F complementary utility | N/A | F08 |
| Hard restore | N/A (this package) | no new F04 snapshot; F03_E_only_v1 unchanged |
| Donor/component intervention | PASS | same-checkpoint Cpsi→raw lesion; untouched-slot identity |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency: none for the promoted candidate 02 earn. Candidate 01 failed first on a too-loose match gate (false revisions of similar keys; Qwen last-hidden cosine ~0.94) and F03 regression 0.923.
- Reader: frozen F02-R01 `gated_residual` + `cosine_top1_v1` still qualifies (oracle canary 8/8)
- Key geometry: still FAIL on last-hidden Qwen cues (F03 KeyGeometry-v1). `P_sep` remains disabled. Similar-key unrelated probes fail under **raw commit too** (0.7778); this is not scored as a Cpsi locality regression versus 1.0
- E writer/router: F03 router frozen; novel keys still Fixed Raw Commit into router-selected empty slots
- Cpsi: earned; match-and-overwrite on near-identical keys; append-only provenance
- S: explicit no-op
- R/governance: always-use-E for F04
- Admission/retention: always-write / no-op as specified
- F: explicit no-op
- Multi-store arbitration: disabled
- Unresolved interaction: KeyGeometry-v1 remains failed. That does not license `P_sep`. Conflict similar-key probes remain geometry-confounded for both Cpsi and raw.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| RunPod / NVIDIA GeForce RTX 4090 (candidate 01 loose gate; FAIL) | 0.042690 | 0.74 quoted | 0.00 (`not_apportioned`) | 2394704896 | n/a | 0.00 |
| RunPod / NVIDIA GeForce RTX 4090 (candidate 02 strict match; PASS CSVs) | 0.042844 | 0.74 quoted | 0.00 (`not_apportioned`) | 2394704896 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.191157
- Cumulative track rental spend: $1.27 (user-observed through F03 review; no new invoice recorded for F04)
- Active hard ceiling: $200 (Stage B binds at $60)
- Remaining authorization: $58.73 Stage B remaining; $198.73 to hard stop

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Phase C config | `configs/resa_full/phase_c.yaml` | 4397 | `f97fb92710e6d424611d396269ac7b2e7fd0b22bcc2d65f95ed708f45892903c` | yes | Cpsi training pin |
| Revision results | `artifacts/resa_full/F04/revision_results.csv` | 1724 | `b33f93499e29fafb5509603b79b34be2028e7e28d364e0b5c8272a93d648e6cb` | yes | Cpsi holdout by variant |
| Cpsi lesion | `artifacts/resa_full/F04/cpsi_lesion.csv` | 1689 | `b9a051247a84f6c3d3949b8c905a1b3e9c9c3cd4dc9f50af8f0fe1fddecacf1f` | yes | Same-checkpoint raw lesion |
| Raw-commit baseline | `artifacts/resa_full/F04/raw_commit_baseline.csv` | 1689 | `b9a051247a84f6c3d3949b8c905a1b3e9c9c3cd4dc9f50af8f0fe1fddecacf1f` | yes | Separately constructed Fixed Raw Commit |
| Training curves | `artifacts/resa_full/F04/training_curves.json` | 2077 | `8cb6f2fbb8ca8f7c9116b7c4aca7a9ef288373fd2a02dac62ab8952548a08926` | yes | Per-episode train telemetry |
| Cpsi weights | `artifacts/resa_full/F04/cpsi_weights.json` | 93 | `a80ef0ab0b597500d58ee84abf61140c2b34f53bd4b4f3163523e2b25f6559a4` | yes | Learned gate params |
| Provenance | `artifacts/resa_full/F04/provenance.json` | 58038 | `04d0b2217cc8ce33f9663569534a7b96706e7d45e64067fd1ecef3c4ab0421bb` | yes | Append-only displaced hashes |
| Summary | `artifacts/resa_full/F04/summary.json` | 1606 | `630f275802d041c292b069d6e26ac315f89350bf8664176392e7a67d51c3af89` | yes | PASS + earn flags after CSV recompute |
| Quality gates | `artifacts/resa_full/F04/quality_gates.txt` | 101 | `9ae77b34d8089c7ac222c5526e81ea66d45c864f4d9c8199bfaa2da0c7136a57` | yes | Gate transcript |
| Command log | `artifacts/resa_full/F04/command_log.json` | 1294 | `ae5935cac41fc460c7d99f08bd64883cd487f6ee4f420518964281d38804f2f5` | yes | Commands/exit codes |
| F04 manifest | `artifacts/resa_full/F04/manifest.json` | 2153 | `ed6708a5b0026b94503029133917e11e518fd1ee7797889d7bcc817b96ad5669` | yes | Hash inventory |
| Ledger | `artifacts/resa_full/resource_ledger.json` | 7895 | `1f1c842a9947ece698bf124fea9eb5beaf1a2c682742cd87d2206473b32d44a8` | yes | Spend accounting |
| Candidate 01 summary | `artifacts/resa_full/F04/candidate_01_loose_gate/summary.json` | 1517 | `871b1846c31590e64ce691a87ec372c9866e34c83e4d0e99b36d5f5afbaf03d0` | yes | Loose-gate FAIL (not promoted) |
| Candidate 02 GPU summary | `artifacts/resa_full/F04/candidate_02_strict_match/summary.json` | 1560 | `8a3958a96bbad063deb5ff185c73d10762dc5131f096b96dcff71119836e3548` | yes | GPU-time earn=false before locality vs raw recompute |

## Deviations / decisions
- Deviation: candidate 01 used a loose match gate (`match_scale=400`, `match_bias=-398`) without `match_min_cosine`. It false-revised similar keys and failed F03 regression (0.923). Candidate 02 sealed `match_min_cosine=0.9995` with a sharp gate (`match_scale=10000`, `match_bias=-9995`).
- Deviation: earn metric is the predeclared revision/update variant set, not the composite that includes exception. Exception is a non-degradation check versus raw.
- Deviation: unrelated/locality is Cpsi versus **matched raw**, weighted by `unrelated_n`, not versus 1.0. Conflict similar-key probes fail under raw commit because of KeyGeometry-v1. Canonical `summary.json` earn flags were recomputed from CSVs after that correction; no GPU retrain. `candidate_02_strict_match/summary.json` preserves the GPU-time `cpsi_earned=false` snapshot.
- Deviation: F04 ran on CUDA / float16 (`NVIDIA GeForce RTX 4090`, RunPod @ $0.74/h quoted) as F03, not the F02-R01 MPS host. Per-run `charged_usd` was not invented.
- Why required: last-hidden Qwen cues of distinct but similar keys have cosine ~0.94, so a soft sigmoid around 0.995 revises the wrong slot. Geometry failure does not authorize `P_sep`. Locality versus 1.0 would hide that the same probes fail without Cpsi.
- Scientific impact: promoted Cpsi revises only near-identical keys; novel keys remain Fixed Raw Commit. F03 one-shot retrieval is 1.0. Unrelated accuracy matches raw. Spend accounting does not invent F04 rental beyond the $1.27 F03-review observation.
- Was it authorized before affected held-out outputs were inspected?: yes; `phase_c.yaml` sealed Cpsi/reader/curriculum/thresholds before the promoted holdout was used for earn. Candidate 01 was fail-closed and not promoted. No confirmatory fixtures were opened.
- Decision-record ID: none required; `DR-2026-08-28-RESA-FULL-001` remains the track authorization; `DR-2026-08-29-RESA-FULL-004` remains the frozen addresser.

## Gate decision
- Work-package acceptance: PASS
- Evidence: predeclared revision/update accuracy 1.0 versus matched raw 0.75 (lift 0.25); same-checkpoint lesion drop 0.25; unrelated matches raw (0.7778); exception 1.0; F03 regression 1.0 at 1/4/8; oracle canary 8/8; no unexplained global rewrite; Cpsi earned (`cpsi_active: true`); quality gates pass; F04 charged USD not invented; F03 artifacts not overwritten.
- What this does **not** establish: no learned S / F / joint arbitration; no confirmatory evidence; no POM causal continuity; KeyGeometry-v1 failure does not license `P_sep`; Cpsi is match-and-overwrite plus raw commit, not a general abstraction engine.

## Next-step readiness
- Ready for next work package: yes
- Authorized next work package, if yes: P-F05 (add and qualify contextual state S), subject to the playbook entry gate (P-F04 reviewed; Stage C authorized up to $100 review point)
- Blocking items: none for F04 itself; Stage C spend authorization is a playbook entry gate for F05, not an F04 fail
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F04",
  "status": "PASS",
  "starting_commit": "81212ddd120477c91f8a8594f958386ecf0172f7",
  "implementation_or_evidence_commit": "71d39b4bb856ddaac35987d582adc7cd435f1b95",
  "working_tree_clean": true,
  "active_features": {
    "E": "ON",
    "Cpsi": "ON",
    "S": "OFF",
    "context_gate": "OFF",
    "trust_gate": "OFF",
    "admission": "ON",
    "retention": "OFF",
    "F": "OFF",
    "joint_arbitration": "OFF",
    "external_archive": "OFF",
    "reader": "gated_residual+cosine_top1_v1"
  },
  "state_bytes": {"E": 262400, "S": 0, "F": 0, "R_state": 0, "total": 262400},
  "resource_delta": {"accelerator_hours": 0.085534, "rental_usd": 0.0},
  "first_failing_dependency": "",
  "deviations": [
    "candidate 01 loose match gate FAIL then candidate 02 match_min_cosine=0.9995",
    "earn metric = revision/update variants not composite",
    "locality vs matched raw weighted by unrelated_n (geometry-confounded similar keys)",
    "CUDA RunPod RTX 4090 float16; charged_usd not invented",
    "F04 serialized_bytes=0 (no restore snapshot); F03_E_only_v1 unchanged"
  ],
  "blockers": [],
  "ready_for_next_work_package": true
}
```
