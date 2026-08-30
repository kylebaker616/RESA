# P-F06 external-review correction 001

Status: applied  
Date/time and timezone: 2026-08-29T22:20:01-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: governance/provenance (F06 scientific datasets unchanged)  
Work package: F06-C01 (post-F06 handoff correction; not P-F07)

This record does **not** overwrite sealed F06 scientific artifacts or conclusions.
It does **not** retrain R, rerun MemoryTrap-v1, change F06 curriculum/thresholds/
hold-out results, activate F, activate S→E context gating, activate `P_sep`,
train admission or retention, or implement P-F07.

## Original F06 commits (unchanged)

These remain the valid historical F06 implementation and report. They were not
rewritten, amended, squashed, or replaced.

- Implementation/evidence: `7262d75b1fd236f5a21bb92946c62563e62d2b77`
  (`feat(resa-full): add memory governance policy`)
- Milestone report: `6348ee88167650656bb2976bb9fa083c0a857aab`
  (`docs(P-F06): record milestone report`)

The committed F06 milestone report at `docs/progress/resa_full/p_f06_report.md`
was not modified (SHA-256
`b33246d91167361af933e83285a8d5e2c90aa51e23e14931daf87b030a8816a1`).

## Correction implementation commit

- `1964d9092a021eb8f72b3b2658d2ad8a213b7dd1`
  (`fix(resa-full): seal F06 fallback and governance blocker`)

Starting commit for this correction: `6348ee88167650656bb2976bb9fa083c0a857aab`.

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

## Discovery

External review of F06 found a gate-interpretation gap, a missing downstream
fallback pin, and a billing update:

1. F06 successfully **implemented and evaluated** a stateless NONE/E governance
   mechanism. The historical milestone's broad `Work-package acceptance: PASS`
   must **not** be read as "learned R qualified." Learned `stateless_trust_v1`
   collapsed always-NULL (use_rate 0.0, ordinary utility 0.0). Always-use-E
   retained ordinary utility 1.0. `r_earned=false` / `r_active=false` is
   correct; the earn condition requires mixed conditional use with ordinary
   utility preserved.
2. `phase_governance.yaml` correctly keeps `enable_trust_gate: true` as the
   **training/evaluation** pin. P-F07 must not inherit that pin as a deployed
   policy. A registered always-use-E fallback handoff was missing.
3. User-observed RunPod spend through the F06 review point is **$6.85**
   cumulative (previously reconciled through F05-C01 at **$5.79**). The delta
   is **+$1.06**. Per-experiment billing was not invented.

Sealed F06 scientific metrics were not recomputed:

- learned composite = 0.60 (always-NULL)
- always-on composite = 0.40
- always-on ordinary utility = 1.0
- learned ordinary utility = 0.0
- `r_earned = false`
- `selected_policy = always_use_e`

## Exact semantic correction

### 1. Historical evidence preserved

Copied the committed pre-correction ledger to
`artifacts/resa_full/F06_external_review_correction_001/resource_ledger_pre_correction.json`
(SHA-256 `51e88d2e31e23fec95be5a1c5cff8438ae56189245f5145bed7f4fe1013c915d`,
15777 bytes). That hash matches the F06-committed ledger.

Unchanged (hashes verified after this correction):

| Artifact | SHA-256 |
|---|---|
| `configs/resa_full/phase_governance.yaml` | `a1e27ef0e40a0c8d62046218a05db9e2a88b6fa3adedc44da9695b1a41045a78` |
| `artifacts/resa_full/F06/memory_trap.csv` | `f572e55bffdbd45577cff9b3609004e60d5adb135972c33387b267e6b7549fbb` |
| `artifacts/resa_full/F06/gating_ablations.csv` | `34129768ad1687be2cd589d966c7a173eb9bf802f068b85bc916b673ccf8015c` |
| `artifacts/resa_full/F06/null_calibration.json` | `bdc367166dbf73ae2e1f0d83954976c73debbfe19b452685a2115321a2bc690e` |
| `artifacts/resa_full/F06/training_curves.json` | `7f33c36160ecda92ce4f66e9636c27d4b505646a2cf697ef23d740678d86dc77` |
| `artifacts/resa_full/F06/summary.json` | `d7dea5406bcf91d503bdc439d9c34c1038f64cee203959bbc7965641413aa74b` |
| `artifacts/resa_full/F06/manifest.json` | `6764925be976019fdddecff33ec408f16ff5b2318e11850653a2b00b80b09111` |
| `artifacts/resa_full/F06/quality_gates.txt` | `272c345c2d3f595ec2e2770a4454b1de59d6e9e8b06c42e4f53933a8e2491bc1` |
| `artifacts/resa_full/F06/command_log.json` | `6fc302bc0614a1e307d48b772b07942c0f0443e5a0e7021959c4afece44ff879` |
| `artifacts/resa_full/F06/r_stateless.safetensors` | `a0f5bcfaf5e46509b9f0b695e6cbe2d163f053194be97a35bac582fa04ee9f39` |
| `artifacts/resa_full/checkpoints/F06_R_v1/metadata.json` | `984d43e9eee1bdb4a5f5c863679d08d6489da0b562036c5a1878a3b2e4d3d8c0` |
| `docs/progress/resa_full/p_f06_report.md` | `b33246d91167361af933e83285a8d5e2c90aa51e23e14931daf87b030a8816a1` |

Failed R weights remain valid **negative-result** evidence. They are not an
active static module of the fallback runtime. MemoryTrap-v1 was not rerun.

### 2. Formal F06 result split

**A. Implementation success.** F06 implemented stateless NONE/E governance, an
explicit NULL/no-memory action, `force_memory` / `force_no_memory` overrides,
a hidden-label firewall, MemoryTrap-v1 plus stale/irrelevant/conflict
conditions, static/random/always-on comparators, and no persistent `R_state`.

**B. Learned-R qualification failure.** `stateless_trust_v1` collapsed
always-NULL (`use_rate=0.0`, ordinary utility `0.0`) and did not preserve
ordinary memory benefits. It did **not** earn deployment.

**C. Selected fallback.** Registered downstream policy is `always_use_e`, not
`stateless_trust_v1`.

**D. Scientific interpretation.** F06 establishes that harmful-memory cases
exist and that selective memory-use governance is necessary. It does **not**
establish a successful learned governance solution.

Corrected classification:

| Axis | Result |
|---|---|
| F06 implementation/evaluation | COMPLETE |
| NULL plumbing/interventions | PASS |
| Learned R qualification | FAIL / NOT EARNED |
| Downstream deployed policy | ALWAYS_USE_E FALLBACK |
| Engineering continuation to F07 | ALLOWED |
| Full release governance requirement | UNRESOLVED |

### 3. Downstream fallback checkpoint

Created `artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1/` by inheriting
qualified F05 `F05_E_Cpsi_S_v1` trajectory state and static modules. No new
learned trajectory state. `r_stateless.safetensors` is **not** in
`static_modules/`.

Canonical trajectory state remains E + `S.hidden`; `R_state` absent; F absent.

- E = 262400 logical bytes
- S = 128 logical bytes
- R_state = 0
- F = 0
- total = **262528** logical bytes / **264402** serialized bytes

Canonical hashes match F05-C01:

- combined E+S_A state: `3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224`
- `S_A.hidden`: `a81ac3dceea874ac2413ddab9a1ae05d241949f11924af7aae51b1fa342e3adc`
- `E.keys` / occupancy / strength / values unchanged from F05/F04 reference

Registered fallback flags:

- `selected_policy = always_use_e`
- `r_earned = false`
- `r_active = false`
- `enable_trust_gate = false`
- `R_state` absent
- `enable_context_gate = false`
- F OFF
- `P_sep` OFF

`configs/resa_full/phase_governance.yaml` remains `enable_trust_gate: true`
(training pin). Downstream packages inherit
`configs/resa_full/f06_fallback_handoff.yaml` (SHA-256
`7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f`) and
`F06_fallback_E_Cpsi_S_v1`.

Recorded hashes:

| Item | SHA-256 |
|---|---|
| F05 checkpoint manifest | `126018b133ed32a86a2f46edb5acc760c197140e297796809a57612582b5d4ef` |
| F06 scientific manifest | `6764925be976019fdddecff33ec408f16ff5b2318e11850653a2b00b80b09111` |
| F06 failed-R weights | `a0f5bcfaf5e46509b9f0b695e6cbe2d163f053194be97a35bac582fa04ee9f39` |
| F06 implementation commit | `7262d75b1fd236f5a21bb92946c62563e62d2b77` |
| historical F06 report commit | `6348ee88167650656bb2976bb9fa083c0a857aab` |
| this correction implementation commit | `1964d9092a021eb8f72b3b2658d2ad8a213b7dd1` |
| fallback handoff config | `7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f` |
| router | `b4b3a7021e08c0be06cf0393315b6d36aa865c8b436d07d704e6a0c1b236f1e2` |
| Cpsi | `00a2330d2ecebb31126d0009fb96a8864deddaa68a3aacc7fed35ace4fb086ea` |
| GDN2 | `a73b1409dedcef42abb32ba457edd6290f63109ccf30b5b2a8fe5e7235812d07` |
| S readout | `38fe3f705cf2cb197bcb0d3cca087964a78b72cd4524844b835377aba9913456` |
| S query-bias | `a8f1031f611de484b8c8fc1f82d7a773e3fa58ca116cd2ee2802aa867f731614` |

Base model `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`.
Reader `gated_residual` + `cosine_top1_v1`. E = qualified F03/F04 lineage.
Cpsi = promoted F04 mechanism. S = qualified F05 GDN2. R = evaluated in F06,
not earned, disabled in fallback.

### 4. Downstream safety test

Instantiated a fresh chassis from **only** `f06_fallback_handoff.yaml` +
`F06_fallback_E_Cpsi_S_v1`. Verified:

- `enable_E/Cpsi/S = true`
- `enable_trust_gate = false`; `r_earned = false`; `r_active = false`;
  `selected_policy = always_use_e`
- `enable_context_gate = false`; `enable_F = false`; `P_sep` OFF
- governance class `AlwaysUseEGovernance`; R weights not loaded; no `R_state`
- canonical E/S hashes match inherited F05 checkpoint
- hidden-carrier scan `[]`; `use_cache=False`
- F03 ordinary-memory canary 1.0 at loads 1/4/8
- F05 S readout canary predicted schema A (`predicted=0`)
- oracle reader canary 8/8
- MemoryTrap-v1 was **not** rerun

Wall 15.047 s / 0.004180 h; peak alloc 1202695680 bytes; verification
`charged_usd_status=pending_user_observed_billing`.

### 5. Unresolved release-candidate blocker

No pre-existing capability-blocker registry existed. Registered:

`artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json`

(SHA-256 `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb`)

| Field | Value |
|---|---|
| capability | `selective_memory_use_governance` |
| status | unresolved |
| current_failed_mechanism | F06 `stateless_trust_v1` |
| fallback | `always_use_e` |
| engineering_continuation | allowed |
| revisit_required_by | P-F09 |
| release_candidate_blocker | true |
| cannot_be_waived_by | success of E, S, Cpsi, admission, retention, or F alone |

F06 failure is **deferred for architectural revisit, not waived**.

P-F09 is the primary planned governance revisit. At F09 the source set may
become NONE/E/F/BOTH rather than only NONE/E. F09 may use qualified S and any
earned admission/retention or F mechanisms then available. This correction does
**not** specify or tune the F09 architecture, does **not** require an MLP, and
does **not** require the capability to live in a module named R. The required
capability is selective memory-use governance. If F09 fails, the requirement
remains open into F10 diagnosis.

### 6. Hard release condition

A FULL RESA-FULL RELEASE CANDIDATE MUST NOT CLAIM COMPLETE FUNCTIONAL MEMORY
IF SELECTIVE MEMORY-USE GOVERNANCE REMAINS UNRESOLVED.

Before full release, a registered test must show:

- ordinary useful memories remain useful;
- irrelevant/stale/trap/conflicting memory harm is materially reduced;
- NULL/no-memory is selected when appropriate;
- policy does not collapse always-on;
- policy does not collapse always-off;
- causal force-memory / force-no-memory controls remain valid.

If this remains unresolved at the release-candidate stage, the system must be
reported as a **PARTIAL** memory architecture rather than a complete one. This
criterion must not be lowered merely because other modules pass.

### 7. Claim scope

Supported from F06:

- explicit NULL/no-memory path exists
- memory-use intervention works
- ordinary E is useful
- harmful/stale/irrelevant/conflicting E can be damaging
- a static score comparator showed some partial conditional signal
- the specific learned stateless R failed qualification
- no persistent `R_state` is required for the attempted mechanism

Not supported:

- learned trust policy
- successful conditional NONE/E arbitration
- successful mixed NULL use
- successful general memory governance
- context-conditioned E retrieval
- final production-ready memory safety

Do not describe F06 as an earned governance PASS.

### 8. RunPod resource accounting

Added one `accounting_reconciliation` entry (`accelerator_hours=0`,
`charged_usd=1.06`, `entry_kind=accounting_reconciliation`) recording
user-observed RunPod spend through F06 review = **$6.85** cumulative
(prior $5.79 + $1.06). That $1.06 may include F06 run 1, F06 run 2, F06 run 3,
tests, model loading, idle allocation, review/setup time, and surrounding Pod
allocation. It is **not** apportioned across individual experiments.

Scientific accelerator-active hours already recorded were preserved through
the reconciliation (0.370714 h). The subsequent fallback-verification
scientific entry added 0.004180 h with `charged_usd=0` and
`charged_usd_status=pending_user_observed_billing`. Cumulative rental is
**$6.85**.

Stage C cumulative rental review ceiling **$100** remains authorized
(`stage_c_authorized=true`, `review_ceiling_usd=100.0`,
`remaining_to_review_usd=93.15`). `$200` hard stop unchanged
(`remaining_to_hard_stop_usd=193.15`). `review_authorized` remains false.

## Tests

Added `tests/test_f06_handoff.py`:

- historical F06 artifacts unchanged; training config `enable_trust_gate=true`
- fallback config `enable_trust_gate=false`; `r_earned=false`; `r_active=false`;
  `selected_policy=always_use_e`
- R weights not present in fallback `static_modules`; `R_state` absent;
  canonical E/S hashes preserved
- unresolved selective-governance blocker readable; revisit no later than
  P-F09; remains a release-candidate blocker
- +$1.06 reconciliation adds zero accelerator hours; cumulative $6.85;
  Stage C $100 readable; `$200` hard stop still enforced
- runner: hidden-carrier scan empty; F03 ordinary E canary; S readout canary

## Commands executed

| Command | Exit code | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 168 files already formatted |
| `uv run mypy src` | 0 | Success: 87 source files |
| `uv run pytest -q` | 0 | 178 passed |
| `python -m json.tool artifacts/resa_full/resource_ledger.json >/dev/null` | 0 | valid JSON |
| `python -m json.tool artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json >/dev/null` | 0 | valid JSON |
| `uv run python -m pom_resa_full correct-f06-handoff` | 0 | `status=APPLIED`; restore_ok true |
| `git status -sb` | 0 | clean after this report commit |

## Gate decision

- F06 implementation/evaluation: **COMPLETE** (historical)
- Learned R qualification: **FAIL / NOT EARNED** (historical; interpretation sealed)
- NULL plumbing: **PASS**
- This correction: **applied**
- Downstream fallback: `F06_fallback_E_Cpsi_S_v1` + `always_use_e`
- Ready for P-F07: yes, using that fallback, Stage C $100 envelope authorized,
  $200 hard stop intact, selective-governance blocker unresolved
- **Do not implement P-F07 in this run.**

## Paste-ready verification JSON
```json
{
  "work_package": "F06-C01",
  "status": "APPLIED",
  "f06_implementation_complete": true,
  "learned_r_qualification": "FAIL / NOT EARNED",
  "null_plumbing": "PASS",
  "downstream_policy": "ALWAYS_USE_E FALLBACK",
  "historical_f06_implementation_commit": "7262d75b1fd236f5a21bb92946c62563e62d2b77",
  "historical_f06_report_commit": "6348ee88167650656bb2976bb9fa083c0a857aab",
  "correction_implementation_commit": "1964d9092a021eb8f72b3b2658d2ad8a213b7dd1",
  "selected_policy": "always_use_e",
  "r_earned": false,
  "r_active": false,
  "enable_trust_gate_training_pin": true,
  "enable_trust_gate_fallback": false,
  "checkpoint": "F06_fallback_E_Cpsi_S_v1",
  "canonical_state_hash": "3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224",
  "restore_ok": true,
  "release_candidate_blocker": "selective_memory_use_governance",
  "revisit_required_by": "P-F09",
  "cumulative_rental_usd": 6.85,
  "reconciliation_delta_usd": 1.06,
  "stage_c_authorized": true,
  "review_authorized": false,
  "review_ceiling_usd": 100.0,
  "remaining_to_review_usd": 93.15,
  "hard_stop_usd": 200.0,
  "remaining_to_hard_stop_usd": 193.15,
  "do_not_implement": "P-F07"
}
```
