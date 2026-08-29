# POM RESA-Full Milestone Report

Use for every activated F00-F13 work package in `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0`.

On **PASS**, commit implementation/evidence first, generate this report against that immutable hash, then commit the report separately. On **PARTIAL / BLOCKED / FAIL / INVALID**, preserve release-safe failure evidence and this report; do not silently advance.

## Metadata
- Roadmap version: 0.1.0
- Prompt playbook version: 0.1.0
- RESA specification version: 0.1.6
- Memory Lifecycle Benchmark version: 0.1.2
- Work package: F03
- Status: PASS
- Evidence class: exploratory engineering
- Date/time and timezone: 2026-08-29T14:00:59-05:00 (America/Chicago, CDT)
- Git branch/worktree: `resa-full/integrated-v0.1` at `/workspace/pom/pom-resa-full`
- Starting commit: `de9615ad6b64e085318504a3a33bbddef88c6628`
- Implementation/evidence commit: `8ad06267b95fcae199f306a363de14475e9e782f`
- Working tree clean at handoff: yes
- Suggested evidence commit message: `feat(resa-full): train sparse episodic memory`
- Suggested report commit message: `docs(P-F03): record milestone report`

## Inputs and provenance
- `POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` SHA-256: ac9b49cf6e1d3f72329f42210717def23e1d716c93731d4fc1c48b958c0fdb31
- `POM_Memory_Lifecycle_Benchmark_v0.1.2` SHA-256: 575825711b56bf19956823a5c6917975b88b564294f1d11152ede815003b3041
- `POM_MoNe_POM_Qualification_Protocol_v0.1` SHA-256: b777e50d5ad452024c41d86c85055a60787f8852051a3e7737f961435668b146
- `POM_Core_Continuity_Architecture_v0.3.1` SHA-256: 4cc69d9686608a9abd231ac5cfc32a57c32d3388c6c5a87b5c2fab7aee7525a5
- `POM_RESA_Full_Integrated_Memory_Engineering_Roadmap_v0.1.0` SHA-256: 03716831e9094780bad878967b94d6cf4beffa1f69009ff72f5ad2cd86a6d49e
- Active decision records checked: `DR-2026-08-28-RESA-FULL-001` (`2c4b53458c152e97c3e7fe19831f7512e25ab36a5d258c1aed13c7c1130b4d06`); `DR-2026-08-29-RESA-FULL-002` (`53c9b6699e9fcfbcaeadb595963d27078aa4bddce4c99b1f912ba132347d0585`); `DR-2026-08-29-RESA-FULL-003` (`a5336cda28d40f110d51a095ca81ac3446f52b25d619b4699f21818774cbe127`); `DR-2026-08-29-RESA-FULL-004` (`fa9b31724950ac6df7620fe5425633cc177ebcbde94c9153aa462e574e8fa7d8`)
- Base model/tokenizer revision: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0); frozen reader class from F02-R01: `gated_residual` + `cosine_top1_v1`, injection layer `-1`, gating `fixed_one`, 0 trainable reader parameters
- Environment/lockfile identifier: `uv.lock` SHA-256 `dc922422beafad30026362c8307028f121202588f26ccd04d68e5a771bf1efb4`; doctor SHA-256 `63cdae4f014eb8f5e2da68aef47caef9d2f251c08e29e4bb190732d25fab1f2d`
- Config/seed manifest: `configs/resa_full/phase_e.yaml` SHA-256 `56995ef4647ddc306a9a1986898e0ed5c60b457da19cb80c69987df3d9935a81`; sealed F02-R01 reader `configs/resa_full/frozen_reader_qwen06b_repair01.yaml` SHA-256 `5d267fd6042e4e070f4cc7511acf026b770540dae42608420dca4ad052379fb3`; chassis seed `0`; training seed `0`; oracle canary seed `0`; restore tolerance logits max abs `1e-5`
- Prior milestone reports checked: `docs/progress/resa_full/p_f00_report.md` (F00 PASS; implementation `b4821d992b20e64f84bf587c00d8978560b4693f`); `docs/progress/resa_full/p_f01_report.md` (F01 PASS; implementation `cd37685d08921af4400938bed88b63c50f57eee8`); `docs/progress/resa_full/p_f01_external_review_correction_001.md` (correction `9fa4bdb49d5cc8fc7402c69e3aa206f0bc52c336`); `docs/progress/resa_full/p_f02_report.md` (F02 tiny-GPT2 PASS; implementation `904fc9174f92835929477383d6410a52ca736495`); `docs/progress/resa_full/p_f02_addressability_repair_001.md` (F02-R01 PASS; implementation `801d296ac51ead9474c10ea02b1d849735a6be82`; report `de9615ad6b64e085318504a3a33bbddef88c6628`)

## Scope completed
- E-only chassis: S/F off, R always-use-E, admission always-write, retention no-op, Cpsi off with Fixed Raw Commit. Frozen F02-R01 reader remains 0-parameter.
- Matched K/V writer: EncodeKey = frozen cue last-hidden; EncodeValue = `value_scale=50` × unit unembed of the write-event answer token, amortized at write time (not the experimenter oracle installer).
- Independent-score Top-K sparse router (`Linear(hidden, n_slots)`, occupancy mask, Top-K among empty slots) plus GMem-like matched first-empty comparator using the same K/V rule.
- Curriculum at loads 1/2/4/8/16/32 with distractors, partial cues, delayed probes, and similar-key interference; every persistence episode includes the logical hard boundary.
- Held-out engineering evaluation (not confirmatory): sparse-E vs GMem, no-state, erased, random, wrong-valid donor, and full-context (no hard reset) ceiling.
- DirectEOpt-v1 exists as a diagnostic (`src/pom_resa_full/eval/direct_eopt.py`) and was **not** run or promoted; the amortized writer passed.
- Router-collapse diagnostic is slot coverage of the bank (`unique / n_slots`); the writer occupied all 32 slots.

## Active feature configuration
| Feature | OFF / ON / FORCED | Config/value |
|---|---|---|
| E episodic state | ON | `enable_E: true`; 32 slots × 1024-d K/V float32; writer `sparse_routed_kv` Top-K=1 |
| Cpsi consolidator | OFF | `enable_Cpsi: false`; Fixed Raw Commit identity |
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
| `configs/resa_full/phase_e.yaml` | add | E-only training config on frozen Qwen reader |
| `src/pom_resa_full/memory/kv_writer.py` | add | Matched EncodeKey/EncodeValue writer |
| `src/pom_resa_full/memory/sparse_router.py` | update | Independent-score Top-K + collapse diagnostics |
| `src/pom_resa_full/memory/gmem_comparator.py` | add | First-empty matched K/V comparator |
| `src/pom_resa_full/memory/consolidator.py` | update | Fixed Raw Commit; untouched-slot identity |
| `src/pom_resa_full/memory/admission.py` | update | Always-write admission |
| `src/pom_resa_full/f03_runner.py` | add | Train/eval evidence runner |
| `src/pom_resa_full/eval/direct_eopt.py` | add | Diagnostic-only DirectEOpt (not promoted) |
| `src/pom_resa_full/training/curriculum.py` | update | 1–32 load curriculum + holdout |
| `src/pom_resa_full/chassis.py` | update | E write/read path, sanitation, telemetry |
| `src/pom_resa_full/backbone/frozen_decoder.py` | update | Allow CUDA for pinned Qwen3-0.6B |
| `tests/test_f03_writer.py` | add | Untouched slots, matched K/V, occupancy |
| `tests/test_f03_curriculum.py` | add | Hard-boundary curriculum coverage |
| `artifacts/resa_full/F03/*` | add | Curves, holdout, interference, gates (snapshot/worker gitignored) |
| `artifacts/resa_full/resource_ledger.json` | update | Two local CUDA F03 entries, $0.00 |

## Commands executed
| Command | Exit code | Result | Evidence artifact |
|---|---:|---|---|
| `uv run ruff check .` | 0 | All checks passed | `artifacts/resa_full/F03/quality_gates.txt` |
| `uv run ruff format --check .` | 0 | 136 files already formatted | `artifacts/resa_full/F03/quality_gates.txt` |
| `uv run mypy src` | 0 | Success: no issues found in 77 source files | `artifacts/resa_full/F03/quality_gates.txt` |
| `uv run pytest -q` | 0 | 112 passed | `artifacts/resa_full/F03/quality_gates.txt` |
| `uv run python -m pom_resa_full train-e --config configs/resa_full/phase_e.yaml --out artifacts/resa_full/F03` | 0 | `status=PASS`; held-out sparse-E accuracy 1.0; DirectEOpt not promoted | `artifacts/resa_full/F03/summary.json` |

## Test and quality results
| Gate/test | Status | Exact evidence |
|---|---|---|
| Held-out sparse-E vs nulls | PASS | accuracy 1.0 at loads 1/2/4/8/16/32; no-state/erased/random 0.0 (`heldout_binding.csv`) |
| GMem comparator | PASS | GMem accuracy 1.0 at all listed loads (same matched K/V, first-empty fill) |
| Wrong-valid donor | PASS | 0.0 at n≥2; 1.0 at n=1 (permutation of a single slot is identity) |
| Full-context ceiling | recorded | 0.0–0.25; scientific `use_cache=False` plus hard reset, not a writer failure |
| Oracle reader canary | PASS | 8/8 accuracy on development oracle bindings after writer path (`oracle_canary.passed: true`) |
| Slot-swap locality | PASS | `swap_ok: true` |
| Untouched slots | PASS | Fixed Raw Commit asserts byte-identical unselected slots; `tests/test_f03_writer.py` |
| Router collapse | PASS | 32 unique slots / 32 bank slots; `router_collapsed: false`; `router_unique_frac: 1.0` |
| Fresh-process restore | PASS | parent pid 23888 / worker pid 24692; hash `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8` both sides |
| DirectEOpt | N/A | not run; writer passed; not promoted |
| `uv run ruff check .` | PASS | All checks passed |
| `uv run ruff format --check .` | PASS | 136 files already formatted |
| `uv run mypy src` | PASS | no issues, 77 files |
| `uv run pytest -q` | PASS | 112 passed |

## Research and engineering invariants
| Invariant | PASS / FAIL / N/A | Evidence |
|---|---|---|
| Base decoder frozen | PASS | 596049920 frozen / 32800 trainable (router `Linear(1024, 32)` only); reader 0 parameters |
| No cross-transition ordinary KV/token history/session state | PASS | scientific `use_cache=False`; ephemeral prefix destroyed; sanitation PASS |
| Canonical state complete for every active state class | PASS | E only; 262400 logical / 263743 serialized bytes; undeclared `[]` |
| Fresh-process restore works | PASS | restored hash matches parent; worker pid ≠ parent pid |
| Static parameters distinguished from trajectory state | PASS | backbone + router weights stored beside snapshot; not in `IntegratedMemoryState` |
| F momentum/update state censused if F active | N/A | `enable_F: false` |
| R/controller state censused if trajectory-dependent | N/A | trust/joint off; always-use-E has no trajectory R_state |
| Oracle reader canary still qualifies, if F02+ | PASS | 8/8 on frozen `gated_residual` + `cosine_top1_v1` |
| Canonical confirmatory fixture firewall intact | PASS | oracle/holdout use development / engineering-holdout tokens only; confirmatory fixtures were not opened |
| Future-probe leakage firewall intact | PASS | prior F00 tests remain in the 112-pass suite |
| Raw evidence hash-manifested | PASS | `artifacts/resa_full/F03/manifest.json` |
| Cumulative spend within authorization | PASS | $0.00 of Stage B $60 / hard stop $200 |
| Canonical RESA artifacts not overwritten | PASS | `resa_full` namespaces only; F02 / F02-R01 artifacts untouched |

## Canonical state census
- Schema version: 0.1
- E logical / serialized bytes: 262400 / 263743 (32 slots × key 1024 + value 1024 float32 plus occupancy/strength)
- S logical / serialized bytes: 0 / 0
- F logical / serialized bytes: 0 / 0
- R_state logical / serialized bytes: 0 / 0
- Other trajectory-dependent state: none declared
- Total logical / serialized bytes: 262400 / 263743
- Parent/child state hash examples: live writer E `c0671e9628bc28060f27e0639f26ba297a3658b99583877112dc9a32201598f8` (parent and fresh-process worker)
- Hidden-carrier scan result: PASS; undeclared `[]`

## Training graph and mechanism metadata
- Trainable parameters by module: sparse router 32800 (`Linear(1024, 32)`); reader 0; writer K/V are state, not parameters
- Frozen parameters verified: 596049920 (Qwen3-0.6B backbone)
- TBPTT horizon: 1
- Detach sites: `hard_boundary`, `workspace`, `write_proposal`
- Active losses: last-token probe NLL through the frozen reader; auxiliary router entropy (weight 0.05) over empty slots
- Grad norms / anomalies: none recorded; backbone remains frozen; DirectEOpt not invoked
- Training-only state excluded from canonical state and why: router optimizer state is static-parameter training state, not trajectory E; ephemeral prefix is not serialized; snapshot/worker dumps are gitignored

## Functional results
Report measured facts only. Include task, N, seeds, device, dtype, state bytes, full-context/no-memory baselines where applicable, and whether the result is development or held-out engineering.

Sparse routed E, held-out engineering nonce bindings (not confirmatory), loads N∈{1,2,4,8,16,32}, training seed 0, holdout seeds recorded per row in `heldout_binding.csv`.

- Model: `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`, frozen
- Device / dtype: CUDA (`NVIDIA GeForce RTX 4090`) / float16 activations; E tensors float32
- Frozen interface: `gated_residual` + `cosine_top1_v1` (F02-R01)
- Writer: matched K/V; independent-score Top-K=1 among empty slots; always-write; Fixed Raw Commit
- Held-out sparse-E accuracy: 1.0 at every listed load; weighted sparse-E 1.0000
- Nulls: no-state 0.0; erased 0.0; random 0.0 at every listed load
- GMem comparator: 1.0 at every listed load
- Wrong-valid donor: 1.0 at n=1; 0.0 at n=2,4,8,16,32
- Full-context ceiling: 0.0 / 0.0 / 0.25 / 0.125 / 0.0625 / 0.09375 at n=1,2,4,8,16,32
- Oracle canary: 8/8; slot-swap `swap_ok: true`
- Restore: state hash match; pids 23888 ≠ 24692
- Logical / serialized state bytes: 262400 / 263743
- Wall / accelerator time (PASS run): 112.755951 s / 0.031321 h
- Peak allocated CUDA bytes: 1244000256
- Charged cost: $0.00 (local CUDA; effective $/hour = 0.00)
- DirectEOpt: not run; not promoted

### Capability scorecard
| Dimension | Result | Evidence |
|---|---|---|
| One-shot formation | PASS | held-out sparse-E 1.0 after hard reset vs nulls 0.0 |
| Multi-binding / interference | PASS | cue-selective 1.0 through n=32; interference logged per write |
| Selective revision | N/A | F04 |
| Contextual retrieval | N/A | F05 |
| Null/trust suppression | PASS (plumbing) | no-state / `force_no_memory` yield 0.0 |
| Admission/retention | N/A (forced) | always-write / retention no-op; F07 |
| F complementary utility | N/A | F08 |
| Hard restore | PASS | fresh-process hash match |
| Donor/component intervention | PASS | `swap_ok: true`; wrong-donor 0.0 for n≥2 |
| History-conditioned acquisition | N/A | F11 |
| Naturalistic utility | N/A | F12 |

## Failure localization / autopsy
- First failing dependency: none for the F03 writer gate
- Reader: frozen F02-R01 `gated_residual` + `cosine_top1_v1` still qualifies (oracle canary 8/8)
- Key geometry: criterion still FAIL (mean distinct cosine 0.9428 > 0.85; paraphrase-minus-distinct 0.0572). `P_sep` remains disabled; oracle SELECTIVE_PASS plus matched writer do not authorize a learned address projection
- E writer/router: PASS; unique slot coverage 32/32; DirectEOpt not required
- Cpsi: explicit no-op / Fixed Raw Commit
- S: explicit no-op
- R/governance: always-use-E for F03 only
- Admission/retention: always-write / no-op as specified
- F: explicit no-op
- Multi-store arbitration: disabled
- Unresolved interaction: KeyGeometry-v1 remains failed on last-hidden Qwen cues. That does not block F03 PASS. F04 must not treat geometry-failure as a license for `P_sep`.

## Resource ledger delta
| Provider/GPU | Accel. hours | Effective $/h | Charged $ | Peak VRAM | Throughput | Failed-run spend |
|---|---:|---:|---:|---:|---:|---:|
| local / NVIDIA GeForce RTX 4090 (first F03 train-e; collapse metric later corrected) | 0.037205 | 0.00 | 0.00 | 1244000256 | n/a | 0.00 |
| local / NVIDIA GeForce RTX 4090 (PASS train-e + held-out eval) | 0.031321 | 0.00 | 0.00 | 1244000256 | n/a | 0.00 |

- Cumulative track accelerator-hours: 0.092881
- Cumulative track rental spend: $0.00
- Active hard ceiling: $200 (Stage B binds at $60)
- Remaining authorization: $60 Stage B remaining; $200 to hard stop

## Artifact manifest
| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Phase E config | `configs/resa_full/phase_e.yaml` | 3503 | `56995ef4647ddc306a9a1986898e0ed5c60b457da19cb80c69987df3d9935a81` | yes | E-only writer training pin |
| Training curves | `artifacts/resa_full/F03/training_curves.json` | 2748 | `e8709160370c36bb2b74c5fb547dce99686babafca7bc54cd5f07c0b4af7fa3e` | yes | Per-episode NLL/accuracy |
| Held-out binding | `artifacts/resa_full/F03/heldout_binding.csv` | 415 | `ff3dbcad5a01f06ecd04c45cdd38f8cb28c40d5798a9f8564d7abbbb3df76fdf` | yes | Sparse-E vs controls by load |
| Interference log | `artifacts/resa_full/F03/interference_per_write.csv` | 19672 | `927c353f0151a7a35a0de8891fdb724071d52a74ef283853c2b717a8552a30d2` | yes | Per-write occupancy/churn |
| Comparator summary | `artifacts/resa_full/F03/comparator_summary.md` | 886 | `2ff8faba50a0bbe6bbc1d64c4baa05331c1d18a18c0e5519f9c3090843cba868` | yes | Sparse-E vs GMem table |
| Key geometry | `artifacts/resa_full/F03/key_geometry.json` | 1310 | `a17a0cac63662606302d2b956ecad3c3d6c9c65d64267d147e3a080359a4556b` | yes | KeyGeometry-v1; P_sep off |
| Summary | `artifacts/resa_full/F03/summary.json` | 1171 | `9d44db2f8bc03e3e5a441cf5c42479f32f0f228d293fbb08cff403d3aa8a1804` | yes | PASS + restore + census |
| Quality gates | `artifacts/resa_full/F03/quality_gates.txt` | 101 | `481c9bb2a6edd57e28f733f123d3c2103265293de4010b4b5a275edcc9d0f27a` | yes | Gate transcript |
| Command log | `artifacts/resa_full/F03/command_log.json` | 679 | `522119cb1d6191cf990c73d6a4a80d88586ff5ca52b1a6d3637514f8cc98f5f1` | yes | Commands/exit codes |
| F03 manifest | `artifacts/resa_full/F03/manifest.json` | 1930 | `3bc7847392d866a4a759c44bd5d3d75c509639dab0c71c22ced1a24c8f3e61c3` | yes | Hash inventory |
| Ledger | `artifacts/resa_full/resource_ledger.json` | 3986 | `9ee9e5604914ca22a6119bb910847aaa1fb2f86088106cdb4fb758336f80a856` | yes | Spend accounting |
| Snapshot / worker | `artifacts/resa_full/F03/snapshot/`, `artifacts/resa_full/F03/worker/` | n/a | n/a | no (gitignored) | Restore dumps |

## Deviations / decisions
- Deviation: F03 ran on CUDA / float16 (`NVIDIA GeForce RTX 4090`) rather than the F02-R01 MPS / float16 host. Same pinned `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca` and frozen `gated_residual` + `cosine_top1_v1`.
- Why required: this worktree host is Linux + CUDA; Stage B remaining authorization is local $0. `build_qwen3` was extended to accept CUDA without changing the scientific pin.
- Scientific impact: device move is not a reader-class change. Oracle canary still 8/8. Geometry remains FAIL as on MPS. DirectEOpt was not used.
- Additional process note: the first CUDA train-e completed scientifically but used an incorrect collapse metric (`unique / n_writes`). The metric was corrected to slot coverage of the bank (`unique / n_slots`) and train-e was re-run. Both runs charged $0.00. The PASS artifacts are from the second run.
- Was it authorized before affected held-out outputs were inspected?: yes; `phase_e.yaml` sealed writer/reader/curriculum/thresholds before held-out inspection. No confirmatory fixtures were opened.
- Decision-record ID: none required; `DR-2026-08-28-RESA-FULL-001` remains the track authorization; `DR-2026-08-29-RESA-FULL-004` remains the frozen addresser.

## Gate decision
- Work-package acceptance: PASS
- Evidence: held-out one-shot sparse-E accuracy 1.0 at loads 1–32 after hard reset, materially above no-state/erased/random (all 0.0); GMem comparator also 1.0; wrong-donor is nonselective for n≥2; targeted slot-swap is localized; untouched-slot identity holds; router occupies all 32 slots; oracle canary still 8/8; fresh-process restore hash-matches; DirectEOpt not promoted; quality gates pass; spend $0.00.
- What this does **not** establish: no learned Cpsi / S / F / joint arbitration; no confirmatory evidence; no POM causal continuity; KeyGeometry-v1 failure does not license `P_sep`; full-context ceiling is not a competing memory system under `use_cache=False`.

## Next-step readiness
- Ready for next work package: yes
- Authorized next work package, if yes: P-F04 (add learned boundary consolidation)
- Blocking items: none
- **Do not implement the next work package in this run.**

## Paste-ready verification JSON
```json
{
  "roadmap_version": "0.1.0",
  "prompt_playbook_version": "0.1.0",
  "resa_spec_version": "0.1.6",
  "work_package": "F03",
  "status": "PASS",
  "starting_commit": "de9615ad6b64e085318504a3a33bbddef88c6628",
  "implementation_or_evidence_commit": "8ad06267b95fcae199f306a363de14475e9e782f",
  "working_tree_clean": true,
  "active_features": {
    "E": "ON",
    "Cpsi": "OFF",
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
  "resource_delta": {"accelerator_hours": 0.068526, "rental_usd": 0.0},
  "first_failing_dependency": "",
  "deviations": ["CUDA float16 RTX 4090 rather than F02-R01 MPS; same Qwen pin and frozen reader class"],
  "blockers": [],
  "ready_for_next_work_package": true
}
```
