# P-F08 external-review correction 001

Status: applied  
Date/time and timezone: 2026-08-30T07:50:31-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: governance/provenance (F08 scientific datasets unchanged)  
Work package: F08-C01 (post-F08 qualification correction; not P-F09)

This record does **not** overwrite sealed F08 scientific artifacts or conclusions.
It does **not** rerun F08, modify the F08 operator, increase F rank/depth/hidden
dimension/state size, tune F hyperparameters, activate F, activate learned F06 R,
activate learned F07 admission/retention, activate S→E context gating, activate
`P_sep`, or implement P-F09.

## Original F08 commits (unchanged)

These remain the valid historical F08 implementation and report. They were not
rewritten, amended, squashed, or replaced.

- Implementation/evidence: `268ccdc91e58aafa9010b5339f65e07e000caedf`
  (`feat(resa-full): add fast-plastic memory lane`)
- Milestone report: `eecd2df6c866a7f25d48ce320fc06ac7b7155b14`
  (`docs(P-F08): record milestone report`)

The committed F08 milestone report at `docs/progress/resa_full/p_f08_report.md`
was not modified (SHA-256
`aeb146acc71ac17e48105efe353df804acc89c25d96a223e4b5ffe782294ebb1`).

## Correction implementation commit

- `f7c2694fe15bace11973cf827622856af8418941`
  (`fix(resa-full): seal F08 fallback after F qualification failure`)

Starting commit for this correction: `eecd2df6c866a7f25d48ce320fc06ac7b7155b14`.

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

External review of F08 found a gate-interpretation gap, a missing downstream
F-off pin, and a billing update:

1. F08 successfully **implemented and evaluated** MoNe-like `mone_delta_v1` as a
   dynamical carrier. The historical milestone's broad `Status: PASS` /
   `Work-package acceptance: PASS` must **not** be read as "F qualified as
   useful memory." Carrier census, serialization, fresh-process restore, and
   continuation-equivalence passed. Functional memory utility failed on every
   registered task (`f_earned=false`, `f_active=false`).
2. `phase_f.yaml` correctly keeps `enable_F: true` as the **qualification**
   pin. Downstream packages must not inherit that pin as a deployed policy.
   A registered F-off fallback handoff was missing.
3. User-observed RunPod spend after F08 and an overnight allocated-Pod interval
   is **$13.85** cumulative (previously reconciled through the F08 scientific
   run at **$8.33**). The delta is **+$5.52**. This interval is **not**
   assigned to the F08 scientific run. Per-experiment billing was not invented.

Sealed F08 scientific metrics were not recomputed:

- F oneshot accuracy = 0.0
- F-null oneshot accuracy = 0.0
- F state-only lift = 0.0
- E diffuse accuracy = 1.0
- F diffuse accuracy = 0.0
- E reuse accuracy = 1.0
- F reuse accuracy = 0.0
- complementary_lift = −1.0
- valid donor swap = 0.0
- intact F = 0.0
- null F = 0.0
- `f_earned = false`
- `f_active = false`

## Exact semantic correction

### 1. Historical evidence preserved

Copied the committed pre-correction ledger to
`artifacts/resa_full/F08_external_review_correction_001/resource_ledger_pre_correction.json`
(SHA-256 `88da7565cd1f0ec6a7bdc984524fc4ca0c6aa4a057bf705a4631c125d1789279`,
20565 bytes). That hash matches the F08-committed ledger.

Unchanged (hashes verified after this correction):

| Artifact | SHA-256 |
|---|---|
| `configs/resa_full/phase_f.yaml` | `d189ec052703e15222841ad4ca8dbd9a580abb47ea31f2e78440d8c2d4659230` |
| `artifacts/resa_full/F08/f_state_census.json` | `5f360a63ca038073b45d184bdcce3079904b5e7ac173bc7a0565467280e3f236` |
| `artifacts/resa_full/F08/f_restore_report.md` | `a969c23457e43e1074fadadc76987a11344eb8f9abb2b0488d722b8c9712eb60` |
| `artifacts/resa_full/F08/f_restore.json` | `e817ceb963d596bce539e076b38c570d016deda91b3bd80c3d2ccb0085ce4a43` |
| `artifacts/resa_full/F08/e_vs_f.csv` | `0e9a04f9aba1902df8afb3ca42ba179da77cc9a9ee377f550ac6d66826332422` |
| `artifacts/resa_full/F08/f_donor_swap.csv` | `28cb696724561a3c57fef4066d5a3bac7a5dbf1955f8521a4cc313af4abf8075` |
| `artifacts/resa_full/F08/summary.json` | `414f2d94724435934c02d37c315d5ebd59947d3d7cadebf9b11430883c9341d3` |
| `artifacts/resa_full/F08/quality_gates.txt` | `80d6e66c82191675096913b9b96abe136ede7c4ea80f8cf18d154cb2ff36a34b` |
| `artifacts/resa_full/F08/manifest.json` | `c75c86353109ca395b4526b201b5b700b0501c8d8abf1b2e23a94b29f66df484` |
| `docs/progress/resa_full/p_f08_report.md` | `aeb146acc71ac17e48105efe353df804acc89c25d96a223e4b5ffe782294ebb1` |
| `artifacts/resa_full/F08/census_snapshot/state.json` | `ba8cba53c1eb6c8d35c4456f9ead837c505eabddf2c1550ef49b4435a5180e5c` |
| `artifacts/resa_full/F08/census_snapshot/tensors.safetensors` | `f776d3614039a1d2ee3fc34110a6770d872ca6aeefc85c1ba522d9af4a84deca` |
| `artifacts/resa_full/F08/restore_snapshot/state.json` | `cfd9419f86746a401a45ffb2356123c93b7895f3a992296e0f8f8ea4966afe41` |
| `artifacts/resa_full/F08/restore_snapshot/tensors.safetensors` | `16ead6087bcf07a13ef6b4fa3cb5dfaaa646de226735d355a42c4aa529230705` |

Failed F snapshots remain valid **negative-result** research evidence. They are
not an active static module of the fallback runtime. F08 functional tasks were
not rerun. Historical metrics were not changed.

### 2. Formal F08 result split

**A. Dynamical carrier result — SUPPORTED.** The `mone_delta_v1` state is a
fully enumerated, deterministically serializable/restorable dynamical carrier.
Canonical trajectory state is `fast_weights`, `momentum`, `update_acc`, and
`step_counter` (logical F = 1544 bytes). Fresh-process restore reproduces
immediate read behavior exactly and the registered subsequent F update/hash
exactly. Omission negatives show momentum/update state matters. Static
projection weights are correctly excluded from trajectory state. This is
valuable POM carrier-accounting evidence.

**B. Functional memory result — NOT SUPPORTED.** The registered F mechanism
does not demonstrate useful memory. It produced no state-only utility and no
donor-sensitive functional effect. Do **not** say "F carries useful memory" or
"F is a qualified fast-plastic memory." The narrow correct statement is:

> F is a complete restorable dynamical carrier, but this instantiated mechanism
> did not demonstrate functional memory utility on the registered F08 tasks.

**C. Complementarity.** F did not complement E. E was 1.0 where F was 0.0 on
oneshot, diffuse, and reuse. Therefore F must remain disabled.

Corrected classification:

| Axis | Result |
|---|---|
| F08 implementation/evaluation | COMPLETE |
| F complete-carrier mechanics | PASS |
| F fresh-process restore | PASS |
| F continuation-equivalence | PASS |
| F state-only memory utility | FAIL |
| F complementary utility | FAIL |
| F donor-sensitive causal utility | FAIL |
| F qualification | FAIL / NOT EARNED |
| Downstream F | DISABLED |
| Engineering continuation | ALLOWED |

Do **not** characterize F08 as a functional F PASS.

### 3. State-carrier interpretation

A carrier may satisfy persistence, complete serialization, fresh-process
restoration, and deterministic continuation while still failing useful memory
recall, causal donor-specific behavioral effect, and complementary task
utility. These concepts must not be collapsed.

**Persistence alone is insufficient to qualify functional memory.**

This remains part of the F08 scientific interpretation.

### 4. F is optional; failed F is not a release blocker

Unlike selective memory-use governance, F itself is optional. Registered:

`artifacts/resa_full/F08_external_review_correction_001/fast_plastic_complementary_lane.json`

(SHA-256 `9b7465ef6ac5c8060dd93923f78cd336c93160f398112cbd681b86708430ec52`)

| Field | Value |
|---|---|
| capability | `fast_plastic_complementary_lane` |
| status | not_earned |
| current_mechanism | F08 `mone_delta_v1` |
| downstream_active | false |
| release_candidate_blocker | **false** |
| reason | F is an optional complementary carrier and is excluded if it provides no nonredundant utility |

Failed F → optional lane remains OFF → **not** a release-candidate blocker.
This correction does not require F to be rescued before release and does not
schedule an F architecture search. F08 is preserved as a negative result.

### 5. Existing governance blocker preserved

The F06-C01 unresolved requirement `selective_memory_use_governance` was
copied, not altered, weakened, resolved, replaced, or deleted:

`artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json`

(SHA-256 `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb`)

| Field | Value |
|---|---|
| capability | `selective_memory_use_governance` |
| status | unresolved |
| release_candidate_blocker | **true** |
| revisit_required_by | P-F09 |

Failed governance → capability still required → remains a release blocker.

Important distinction:

- failed F → optional lane remains OFF → not a release blocker
- failed governance → capability still required → remains a release blocker

### 6. Downstream fallback checkpoint

Created `artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1/` by inheriting
qualified F06 fallback `F06_fallback_E_Cpsi_S_v1` trajectory state and static
modules. No new learned trajectory state. No F tensors. No `r_stateless.safetensors`.
No `admission_learned.safetensors` / `retention_learned.safetensors`.

Active trajectory state remains E + `S.hidden`. No F trajectory state is
allowed in the active downstream handoff.

- E = 262400 logical bytes
- S = 128 logical bytes
- F = 0
- R_state = 0
- total = **262528** logical bytes / **264402** serialized bytes

Canonical hashes match F05-C01 / F06 fallback:

- combined E+S state: `3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224`
- `S.hidden`: `a81ac3dceea874ac2413ddab9a1ae05d241949f11924af7aae51b1fa342e3adc`

Registered fallback flags:

- E = ON; Cpsi = ON; S = ON
- `selected_reader_policy = always_use_e`
- `enable_trust_gate = false`; `r_earned = false`; `r_active = false`
- admission/retention pressure policy = recency (over the qualified 32-slot E bank)
- learned admission/retention = NOT ACTIVE
- `enable_context_gate = false`
- `enable_F = false`; `f_earned = false`; `f_active = false`
- `enable_joint_arbitration = false`
- `P_sep = false`

`configs/resa_full/phase_f.yaml` remains `enable_F: true` (qualification pin).
Downstream packages inherit `configs/resa_full/f08_fallback_handoff.yaml`
(SHA-256 `1844daa5edbfcbfc2779a8a07c15ce03002936ded2c3c8fdea6415cc3aa470b7`)
and `F08_fallback_E_Cpsi_S_v1`. F06 fallback yaml SHA-256
`7878abb97db3a3585622adaa6e3092487005d0070fbea60ad3c32dd3a0dda94f` was not
mutated.

F08 F snapshots remain research evidence only. Static runtime does not
instantiate or load active F machinery when the fallback handoff is used.

### 7. Downstream safety test

Instantiated a fresh chassis from **only** `f08_fallback_handoff.yaml` +
`F08_fallback_E_Cpsi_S_v1`. Verified:

- `enable_E/Cpsi/S = true`
- `enable_trust_gate = false`; `r_earned = false`; `r_active = false`;
  `selected_reader_policy = always_use_e`
- `selected_capacity_policy = recency`; `RecencyRetention` over 32 slots;
  `AlwaysWriteAdmission`
- `enable_context_gate = false`; `enable_F = false`; `f_earned = false`;
  `f_active = false`; `enable_joint_arbitration = false`; `P_sep` OFF
- governance class `AlwaysUseEGovernance`; fast-plastic class `NoOpFastPlastic`
- no F trajectory tensors in canonical state; no F runtime state created
- failed R weights not loaded; unearned F07 learned admission/retention weights
  not loaded
- canonical E/S hashes match the inherited qualified checkpoint
- hidden-carrier scan `[]`; `use_cache=False`
- ordinary E canary remains functional (F03 regression weighted accuracy 1.0;
  oracle canary 8/8)
- qualified S readout canary remains functional (`predicted=0`)
- F08 functional tasks were **not** rerun

APPLIED restore wall 13.339 s / 0.003705 h; peak alloc 1202695680 bytes.
Ledgered verification hours are 0.004205 h from the first GPU verification
attempt (`charged_usd=0`, `charged_usd_status=pending_user_observed_billing`).
The successful restore wall was not double-entered.

### 8. F09 entry semantics

The downstream F09 handoff must **not** activate F merely because P-F09
historically refers to joint E/F arbitration. Because `f_earned = false`, F09
must exclude F from active source selection unless the governing playbook
explicitly permits a separately registered prospective requalification before
use.

For the currently earned architecture, the unresolved governance problem is
**NONE versus E**, with qualified S available as contextual information if
allowed by the registered F09 design.

This correction does **not** implement that controller, does **not** decide
F09 architecture, does **not** automatically reactivate `stateless_trust_v1`,
and does **not** require F09 to use an MLP.

The required F09 capability remains **selective memory-use governance**, not
preservation of a specific R module, and not joint F use when F failed
qualification.

### 9. Claim scope

Supported:

- `mone_delta_v1` has a completely censused 1544-byte trajectory state
- all four registered fields are required for equivalent continuation
- fresh-process restore reproduces immediate read and next state update
- F machinery can therefore be isolated as a clean dynamical carrier
- this carrier did not provide useful memory in the registered F08 tasks

Not supported:

- F one-shot memory
- F diffuse-history utility
- F multi-query reuse utility
- F donor-sensitive behavioral memory
- F complementarity with E
- episode addressability in F
- qualified MoNe memory
- activation of F in later phases

Do not describe F08 as a functional F PASS.

### 10. RunPod resource accounting

Added exactly one `accounting_reconciliation` entry
(`accelerator_hours=0`, `charged_usd=5.52`,
`entry_kind=accounting_reconciliation`) recording user-observed RunPod spend
after F08 and an overnight allocated-Pod interval = **$13.85** cumulative
(prior $8.33 + $5.52). This $5.52 is **not** assigned to the F08 scientific
run. It may include F08 execution, model loading, tests, environment time,
review/setup time, idle Pod allocation, and surrounding verification. The
exact split is unknown. It is **not** apportioned across individual
experiments.

Historical accelerator-active hours including F08 scientific 0.065735 h were
preserved through the reconciliation (0.515244 h before this correction). The
subsequent fallback-verification scientific entry added 0.004205 h with
`charged_usd=0` and `charged_usd_status=pending_user_observed_billing`.
Cumulative rental is **$13.85**.

Stage D cumulative rental ceiling **$150** remains authorized
(`stage_d_authorized=true`, `stage_d_ceiling_usd=150.0`,
`remaining_stage_d_usd=136.15`). `$200` hard stop unchanged
(`remaining_to_hard_stop_usd=186.15`). `review_authorized` remains false.

Any RunPod usage after the $13.85 user observation during this correction
remains `charged_usd_status=pending_user_observed_billing`. Charged USD was
not estimated from scientific accelerator time.

## Tests

Added `tests/test_f08_correction.py`:

- historical F08 artifacts and serialized F snapshots unchanged; historical
  `phase_f.yaml` still has F enabled for the qualification run
- fallback handoff `enable_F=false`; `f_earned=false`; `f_active=false`; no F
  tensors in downstream canonical state; failed F snapshots remain evidence-only;
  ordinary E/S fallback state preserved
- F06 governance blocker remains unresolved and
  `release_candidate_blocker=true`; failed F is **not** a release-candidate
  blocker
- F09 handoff cannot treat F as active
- +$5.52 reconciliation adds zero accelerator hours; cumulative observed spend
  exactly $13.85; Stage D ceiling $150; remaining Stage D $136.15; $200 hard
  stop remains; remaining hard stop $186.15

## Commands executed

| Command | Exit code | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 186 files already formatted |
| `uv run mypy src` | 0 | Success: 92 source files |
| `uv run pytest -q` | 0 | 202 passed |
| `python -m json.tool artifacts/resa_full/resource_ledger.json >/dev/null` | 0 | valid JSON |
| `python -m json.tool artifacts/resa_full/F08_external_review_correction_001/fast_plastic_complementary_lane.json >/dev/null` | 0 | valid JSON |
| `python -m json.tool artifacts/resa_full/F08_external_review_correction_001/unresolved_governance_requirement.json >/dev/null` | 0 | valid JSON |
| `uv run python -m pom_resa_full correct-f08-handoff` | 0 | `status=APPLIED`; restore_ok true |
| `git status -sb` | 0 | clean after this report commit |

## Gate decision

- F08 implementation/evaluation: **COMPLETE** (historical)
- F complete-carrier mechanics / restore / continuation: **PASS** (historical)
- F state-only / complementary / donor utility: **FAIL** (historical; interpretation sealed)
- F qualification: **FAIL / NOT EARNED**
- This correction: **applied**
- Downstream fallback: `F08_fallback_E_Cpsi_S_v1` + F OFF + `always_use_e` + recency
- Ready for P-F09: engineering continuation allowed on the F-off release path;
  Stage D $150 envelope authorized ($136.15 remaining); $200 hard stop intact;
  selective-governance blocker unresolved; F remains disabled
- **Do not implement P-F09 in this run.**

## Paste-ready verification JSON
```json
{
  "work_package": "F08-C01",
  "status": "APPLIED",
  "f08_implementation_complete": true,
  "f_complete_carrier_mechanics": "PASS",
  "f_fresh_process_restore": "PASS",
  "f_continuation_equivalence": "PASS",
  "f_state_only_memory_utility": "FAIL",
  "f_complementary_utility": "FAIL",
  "f_donor_sensitive_causal_utility": "FAIL",
  "f_qualification": "FAIL / NOT EARNED",
  "downstream_f": "DISABLED",
  "engineering_continuation": "ALLOWED",
  "historical_f08_implementation_commit": "268ccdc91e58aafa9010b5339f65e07e000caedf",
  "historical_f08_report_commit": "eecd2df6c866a7f25d48ce320fc06ac7b7155b14",
  "correction_implementation_commit": "f7c2694fe15bace11973cf827622856af8418941",
  "selected_reader_policy": "always_use_e",
  "selected_capacity_policy": "recency",
  "r_earned": false,
  "r_active": false,
  "f_earned": false,
  "f_active": false,
  "enable_F": false,
  "enable_joint_arbitration": false,
  "checkpoint": "F08_fallback_E_Cpsi_S_v1",
  "canonical_state_hash": "3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224",
  "restore_ok": true,
  "fast_plastic_release_candidate_blocker": false,
  "governance_release_candidate_blocker": true,
  "revisit_required_by": "P-F09",
  "cumulative_rental_usd": 13.85,
  "reconciliation_delta_usd": 5.52,
  "stage_d_authorized": true,
  "stage_d_ceiling_usd": 150.0,
  "remaining_stage_d_usd": 136.15,
  "hard_stop_usd": 200.0,
  "remaining_to_hard_stop_usd": 186.15,
  "do_not_implement": "P-F09"
}
```
