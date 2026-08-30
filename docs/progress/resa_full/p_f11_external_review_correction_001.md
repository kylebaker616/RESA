# P-F11 external-review correction 001

Status: applied  
Date/time and timezone: 2026-08-30T10:30:00-05:00 (America/Chicago, CDT)  
Track: `resa-full/integrated-v0.1`  
Evidence class: governance/provenance (F11 scientific datasets unchanged)  
Work package: F11-C01 (post-F11 accounting + G01 authorization; not P-F12; not G01 implementation)

This record does **not** overwrite sealed F11 scientific artifacts or conclusions.
It does **not** rerun F11, retrain governance, implement G01, implement F12,
modify E/Cpsi/S/reader/F/admission/retention behavior, activate F, activate failed
F06/F09 governance weights, activate learned F07 admission/retention, enable
S→E addressing, or enable `P_sep`.

## Original F11 commits (unchanged)

These remain the valid historical F11 implementation and report. They were not
rewritten, amended, squashed, or replaced.

- Implementation/evidence: `ba94aaddebdbd681b7dca2d628ee7b6157ed40b7`
  (`experiment(resa-full): run causal state autopsy`)
- Milestone report: `ff1034bef4acec677d66e8bd83ae9215bfd43362`
  (`docs(P-F11): record milestone report`)

The committed F11 milestone report at `docs/progress/resa_full/p_f11_report.md`
was not modified (SHA-256
`5266971fe0ea7406cb98f3a35455f1e2785ed33cc446cec006df30540c35a186`).

## Correction implementation commit

- `aad0249a0fc6db4bd61e4caae52cf5ac429752be`
  (`fix(resa-full): reconcile F11 and authorize governance repair`)

Starting commit for this correction: `ff1034bef4acec677d66e8bd83ae9215bfd43362`.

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

External review of F11 found a billing update and required two distinct
unresolved-capability records plus an interposed governance-repair authorization
before F12:

1. F11 successfully **implemented and evaluated** the POM causal autopsy and
   Acquisition-v1. Work-package acceptance remains **PARTIAL**. E donor-specific
   present-behavior transfer **PASS**. The F11 S panel is **not sham-safe**.
   History-conditioned acquisition **FAIL**. Ordinary E memory **SUCCESS**.
2. The historical F11 report used stale user-observed billing **$14.85**. Before
   F11 execution the user had already supplied RunPod total **$15.60**. The
   missing delta is **+$0.75** (zero accelerator hours). This interval is **not**
   assigned to F10 or F11 scientific execution. F11 scientific 0.027493 h
   occurred after the $15.60 observation and remains pending.
3. `selective_memory_use_governance` remains unresolved (F06-C01 unchanged).
   `history_conditioned_acquisition` was not previously registered as a separate
   capability record. The user authorized an interposed G01 repair subtrack
   **after F11 / before F12**. This correction does not implement G01 or F12.

Sealed F11 scientific metrics were not recomputed:

- `f11_status` = PARTIAL
- `donor_causal_e` = PASS
- `donor_causal_s_f11_panel` = FAIL
- `history_conditioned_acquisition` = FAIL
- `ordinary_memory` = SUCCESS
- Δ_A = 0.875; Δ_B = 0.875; H×C interaction = 0.0; C-alone sufficient = 0.875
- complete functional-memory release candidate = NO

## Exact semantic correction

### 1. Historical evidence preserved

Copied the committed pre-correction ledger to
`artifacts/resa_full/F11_external_review_correction_001/resource_ledger_pre_correction.json`
(SHA-256 `8c0f180b40f32ebb8a150246335b502ab7d61d5a40e8e96473ba26bc2a50f180`,
27547 bytes). That hash matches the F11-committed ledger.

Unchanged (hashes verified after this correction):

| Artifact | SHA-256 |
|---|---|
| `docs/progress/resa_full/p_f11_report.md` | `5266971fe0ea7406cb98f3a35455f1e2785ed33cc446cec006df30540c35a186` |
| `docs/evidence/resa_full/F11_causal_note.md` | `4f3377f3305e6d48060fa21908e7aa37b09c341ce4cff18a5dcc926cb7415158` |
| `configs/resa_full/phase_causal.yaml` | `7449052a8bd28cdc691f23dc717382f030a8a8ef84b435db727f74bbbe89b276` |
| `artifacts/resa_full/F11/summary.json` | `4f55a5065910af41bf720fce5ff72cb9404516f62246f35488adcb9b8d96a6ee` |
| `artifacts/resa_full/F11/manifest.json` | `13a82042362d06fe48d0aa5c7bc1f1177a58732394b40ce4ce867f67bc67738e` |
| `artifacts/resa_full/F11/quality_gates.txt` | `3dc47e5afce95af953dbfaad7011092f63f0560d31e27d61a326ce520839b124` |
| `artifacts/resa_full/F11/registration.json` | `4be3ace0e321a67869c44b4b584ac2c89fd914ed88d87bfdccb6a8cd985176f5` |
| `artifacts/resa_full/F11/donor_matrix.csv` | `8fa5e36d7ef154ebe862a59783807821215ae9d95a0964759a3dcd9c83e5eb6e` |
| `artifacts/resa_full/F11/acquisition_interaction.csv` | `85b243a44c50029b5274af55c12679272b136324536c246680063b4bf2f35167` |
| `artifacts/resa_full/F11/mediation_controls.csv` | `daf15153fdd92bbc81cb02d8b520f4dc2b9172743aa86ee5418d6c29df2ad7d1` |
| `artifacts/resa_full/F11/hard_reset_snapshot/state.json` | `34a19234432f7a6587c28db06e236f48c4de4425f1ac9f99b0311c81681c5543` |
| `artifacts/resa_full/F11/hard_reset_worker/worker_result.json` | `efbf2dca4af38292a6433b4b1638d1629cc22d02736cb6867e9efd53857a4863` |
| `artifacts/resa_full/F06_external_review_correction_001/unresolved_governance_requirement.json` | `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb` |

F11 was not rerun. Historical metrics were not changed. The historical report’s
`$14.85` figure remains the sealed F11 text; this correction records the later
user-observed **$15.60** without rewriting that report.

### 2. Formal F11 result (unchanged)

| Axis | Result |
|---|---|
| F11 implementation/evaluation | PASS |
| Work-package acceptance | PARTIAL |
| E donor-specific present-behavior effect | PASS |
| S donor-specific effect (this F11 panel) | FAIL |
| History-conditioned acquisition (H×C) | FAIL |
| Ordinary E memory | SUCCESS |
| Selective-memory-use governance | UNRESOLVED |
| Complete functional-memory release candidate | NO |

Correct F11 conclusion:

> inherited E state causally alters present retrieval after hard reset, but the
> current explicit-answer write path does not demonstrate that inherited
> organization changes how the same new event C is persistently encoded.

Do **not** reinterpret C-persistence mediation as history-conditioned
acquisition.

### 3. Two distinct open capabilities

**A. Selective memory-use governance.** Historical F06-C01 blocker copied
unchanged (`e7606cdb…4463cb`). Status **unresolved**;
`release_candidate_blocker=true`. Failed mechanisms: F06 `stateless_trust_v1`,
F09 `selective_use_v1`. Fallback `always_use_e`. Not marked resolved.

**B. History-conditioned acquisition.** New prospective status artifact
`unresolved_history_conditioned_acquisition.json`. Status **unresolved**;
`stronger_path_dependent_memory_blocker=true`. Evidence: H×C interaction 0.0;
C alone sufficient; explicit-answer E write is history-independent. This is
**not** a failure of ordinary E memory. It must not be folded into G01.

### 4. G01 authorization (not implemented)

Allocated next decision-record ID without collision:
`DR-2026-08-30-RESA-FULL-005` (after 001–004).

Subtrack **G01 — Selective Memory-Use Governance Repair** is authorized as an
exploratory repair **after F11 / before F12**. The frozen F00–F13 roadmap was
not modified. G01 does **not** authorize F12 and does **not** resolve the
governance blocker. Architecture must be sealed in the next G01 run before its
promoted holdout is inspected. No new numeric earn thresholds were set here.

Existing evidence only (not a proven architecture): F06 collapsed always-NONE;
F09 `selective_use_v1` collapsed always-NONE; F09 `force_content_ok`
ordinary=1.0, trap=1.0, conflict=1.0, irrelevant=0.0, stale=0.0, mixed use=0.60.
Narrow interpretation: generic memory “trust/usefulness” may be combining
separable factors (relevance / contextual validity / currentness) before USE_E
versus NONE.

Data firewall: F06/F09/F10 promoted holdouts (`derive_holdout_seed` offsets
30000, 50000, 51000, 52000) may be prior developmental evidence only. G01 reserved
offsets 60000 (dev) and 61000 (promoted holdout). No canonical confirmatory
fixtures.

### 5. F12 guard

Registered `F12_complete_release_freeze_allowed = false` while either
`selective_memory_use_governance` or `history_conditioned_acquisition` remains
unresolved. A later partial-architecture packaging run would require separate
authorization and must not be silently substituted for attempting the complete
v1 mechanism.

### 6. RunPod resource accounting

Added exactly one `accounting_reconciliation` entry
(`accelerator_hours=0`, `charged_usd=0.75`,
`entry_kind=accounting_reconciliation`) recording the already-observed pre-F11
allocation interval. User-observed cumulative rental = **$15.60** (prior
stale pin $14.85 + $0.75). This $0.75 is **not** assigned to F10 or F11
scientific execution. Accelerator-active hours including F11 scientific
0.027493 h were preserved (0.979727 h). `$200` hard stop unchanged
(`remaining_to_hard_stop_usd=184.40`).

F11 scientific `charged_usd=0`,
`charged_usd_status=pending_user_observed_billing`. Any work after the $15.60
observation also remains pending until another user-observed RunPod total is
supplied. Charged USD was not estimated from accelerator-active hours.

## Tests

Added `tests/test_f11_correction.py`:

- historical F11 artifacts unchanged; F11 remains PARTIAL; donor E PASS;
  Acquisition FAIL
- +$0.75 reconciliation adds zero accelerator hours; user-observed cumulative
  spend $15.60; hard stop $200; remaining $184.40; F11 scientific charge pending
- historical selective-governance blocker unchanged
- G01 decision exists and is unresolved; G01 may not use F06/F09/F10 promoted
  holdout as its new promoted test
- history-conditioned-acquisition status exists and is unresolved
- F12 complete-release freeze is blocked while these capabilities remain unresolved

## Commands executed

| Command | Exit code | Result |
|---|---:|---|
| `uv run ruff check .` | 0 | All checks passed |
| `uv run ruff format --check .` | 0 | 205 files already formatted |
| `uv run mypy src` | 0 | Success: 97 source files |
| `uv run pytest -q` | 0 | 225 passed |
| `python -m json.tool artifacts/resa_full/resource_ledger.json >/dev/null` | 0 | valid JSON |
| `python -m json.tool artifacts/resa_full/F11_external_review_correction_001/summary.json >/dev/null` | 0 | valid JSON |
| `python -m json.tool artifacts/resa_full/F11_external_review_correction_001/unresolved_history_conditioned_acquisition.json >/dev/null` | 0 | valid JSON |
| `python -m json.tool artifacts/resa_full/project_state/f12_complete_release_freeze_guard.json >/dev/null` | 0 | valid JSON |
| `uv run python -m pom_resa_full correct-f11-review` | 0 | `status=APPLIED` |
| `git status -sb` | 0 | clean after this report commit |

## Gate decision

- F11 implementation/evaluation: **PASS** (historical; unchanged)
- Work-package acceptance: **PARTIAL** (historical; unchanged)
- E donor-specific causal effect: **PASS** (historical)
- History-conditioned acquisition: **FAIL** (historical; not overclaimed)
- Ordinary memory: **SUCCESS**, reported separately
- This correction: **applied**
- G01: authorized, **not implemented**, capability **unresolved**
- F12 complete-release freeze: **blocked**
- Complete functional-memory release candidate: **NO**
- **Do not implement G01 in this run.**
- **Do not implement P-F12 in this run.**

## Artifact manifest

| Artifact | Path / URI | Bytes | SHA-256 | Git tracked? | Meaning |
|---|---|---:|---|---|---|
| Pre-correction ledger | `artifacts/resa_full/F11_external_review_correction_001/resource_ledger_pre_correction.json` | 27547 | `8c0f180b40f32ebb8a150246335b502ab7d61d5a40e8e96473ba26bc2a50f180` | yes | $14.85 pin |
| Billing | `artifacts/resa_full/F11_external_review_correction_001/billing.json` | 670 | `4aa5c54193d883843294c4e1fb11e4e4fcb1ccd396fe1a63678f3cf0a44128fd` | yes | +$0.75 / 0 h |
| F06-C01 copy | `artifacts/resa_full/F11_external_review_correction_001/unresolved_governance_requirement.json` | 1502 | `e7606cdb85cc78a791ce62820a5bbaa3ac7968f07ac4bcfc178cbb257f4463cb` | yes | unchanged blocker |
| Acquisition status | `artifacts/resa_full/F11_external_review_correction_001/unresolved_history_conditioned_acquisition.json` | 1055 | `92e4baa6b2d4bd8a850ab69d476e92a0c559a9ab88ba919ae19881c59d33b0ac` | yes | H×C unresolved |
| Governance status | `artifacts/resa_full/F11_external_review_correction_001/selective_memory_use_governance_status.json` | 968 | `9d8482f71dd62fbb27dafd97a5ea86e5970a035456810eb3e863e8ee49987559` | yes | G01 not resolved |
| G01 authorization JSON | `artifacts/resa_full/F11_external_review_correction_001/g01_authorization.json` | 1014 | `7f25b387ca3d8c664cf8263dba73cdc2ef26cd4f28361ed96827c5bd730a0bdf` | yes | not implemented |
| G01 decision record | `docs/resa_full/DR-2026-08-30-RESA-FULL-005_G01_Selective_Memory_Use_Governance_Repair.md` | 7562 | `020187182c0e3f3e58a5de3e1efa21ddc09dbd6b1cabef87be35a841fe460853` | yes | DR-005 |
| F12 guard | `artifacts/resa_full/project_state/f12_complete_release_freeze_guard.json` | 422 | `77375dfbf55ea71cb267318d615fa4bcb3dd6e126e63e5193982a74606a75b62` | yes | complete freeze blocked |
| Correction summary | `artifacts/resa_full/F11_external_review_correction_001/summary.json` | 6994 | `7c2d185b1055a62c6463ac5a27e68df3307a552e05f9b8899a906d2d6eb824c0` | yes | APPLIED |
| Manifest | `artifacts/resa_full/F11_external_review_correction_001/manifest.json` | 3350 | `2dd8835b7858dd5a6e9d170c25263a4f8afc70783f681ab0f8edf24461f1e6a5` | yes | hash list |
| Resource ledger | `artifacts/resa_full/resource_ledger.json` | 28673 | `79273e89afdd0330a9444cb290067f39b58eb81675176b566c6056a7d8cc6ea4` | yes | $15.60 observed |

## Paste-ready verification JSON
```json
{
  "work_package": "F11-C01",
  "status": "APPLIED",
  "f11_status": "PARTIAL",
  "f11_implementation_evaluation": "PASS",
  "donor_causal_e": "PASS",
  "donor_causal_s_f11_panel": "FAIL",
  "history_conditioned_acquisition": "FAIL",
  "ordinary_memory": "SUCCESS",
  "complete_functional_memory_release_candidate": false,
  "historical_f11_implementation_commit": "ba94aaddebdbd681b7dca2d628ee7b6157ed40b7",
  "historical_f11_report_commit": "ff1034bef4acec677d66e8bd83ae9215bfd43362",
  "correction_implementation_commit": "aad0249a0fc6db4bd61e4caae52cf5ac429752be",
  "user_observed_cumulative_rental_usd": 15.60,
  "reconciliation_delta_usd": 0.75,
  "accelerator_hours_delta": 0.0,
  "hard_stop_usd": 200.0,
  "remaining_to_hard_stop_usd": 184.40,
  "f11_scientific_charged_usd_status": "pending_user_observed_billing",
  "g01_decision_id": "DR-2026-08-30-RESA-FULL-005",
  "g01_implemented": false,
  "F12_complete_release_freeze_allowed": false,
  "do_not_implement": ["G01", "P-F12"]
}
```
