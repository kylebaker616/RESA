"""F11 external-review correction: accounting, G01 authorization, F12 guard.

Does not rerun F11, retrain governance, implement G01, or implement F12.
Does not mutate historical F11 scientific artifacts or the F06-C01 blocker.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f06_correction import verify_paths
from pom_resa_full.f08_correction import (
    F06_GOVERNANCE_BLOCKER_SHA256,
    f06_governance_blocker_path,
    verify_f06_governance_blocker_unchanged,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    ENTRY_KIND_ACCOUNTING,
    ENTRY_KIND_SCIENTIFIC,
    HARD_STOP_USD,
    ResourceLedger,
    accounting_spend_entry,
    load_provider_quote,
)

F11_IMPL_COMMIT = "ba94aaddebdbd681b7dca2d628ee7b6157ed40b7"
F11_REPORT_COMMIT = "ff1034bef4acec677d66e8bd83ae9215bfd43362"
F11_PRIOR_CUMULATIVE_USD = 14.85
F11_C01_DELTA_USD = 0.75
F11_C01_CUMULATIVE_USD = 15.60
F11_SCIENTIFIC_ACCEL_HOURS = 0.027493026200681926
F11_REPORT_SHA256 = "5266971fe0ea7406cb98f3a35455f1e2785ed33cc446cec006df30540c35a186"
PRE_CORRECTION_LEDGER_SHA256 = "8c0f180b40f32ebb8a150246335b502ab7d61d5a40e8e96473ba26bc2a50f180"
G01_DECISION_ID = "DR-2026-08-30-RESA-FULL-005"
G01_DECISION_RELPATH = (
    "docs/resa_full/DR-2026-08-30-RESA-FULL-005_G01_Selective_Memory_Use_Governance_Repair.md"
)
G01_DEV_SEED_NAMESPACE_OFFSET = 60_000
G01_HOLDOUT_SEED_NAMESPACE_OFFSET = 61_000
G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS = frozenset({30_000, 50_000, 51_000, 52_000})
G01_FORBIDDEN_PROMOTED_SOURCES = ("F06", "F09", "F10")

HISTORICAL_F11_SHA256 = {
    "docs/progress/resa_full/p_f11_report.md": F11_REPORT_SHA256,
    "docs/evidence/resa_full/F11_causal_note.md": (
        "4f3377f3305e6d48060fa21908e7aa37b09c341ce4cff18a5dcc926cb7415158"
    ),
    "configs/resa_full/phase_causal.yaml": (
        "7449052a8bd28cdc691f23dc717382f030a8a8ef84b435db727f74bbbe89b276"
    ),
    "artifacts/resa_full/F11/summary.json": (
        "4f55a5065910af41bf720fce5ff72cb9404516f62246f35488adcb9b8d96a6ee"
    ),
    "artifacts/resa_full/F11/manifest.json": (
        "13a82042362d06fe48d0aa5c7bc1f1177a58732394b40ce4ce867f67bc67738e"
    ),
    "artifacts/resa_full/F11/quality_gates.txt": (
        "3dc47e5afce95af953dbfaad7011092f63f0560d31e27d61a326ce520839b124"
    ),
    "artifacts/resa_full/F11/registration.json": (
        "4be3ace0e321a67869c44b4b584ac2c89fd914ed88d87bfdccb6a8cd985176f5"
    ),
    "artifacts/resa_full/F11/donor_matrix.csv": (
        "8fa5e36d7ef154ebe862a59783807821215ae9d95a0964759a3dcd9c83e5eb6e"
    ),
    "artifacts/resa_full/F11/acquisition_interaction.csv": (
        "85b243a44c50029b5274af55c12679272b136324536c246680063b4bf2f35167"
    ),
    "artifacts/resa_full/F11/mediation_controls.csv": (
        "daf15153fdd92bbc81cb02d8b520f4dc2b9172743aa86ee5418d6c29df2ad7d1"
    ),
    "artifacts/resa_full/F11/hard_reset_snapshot/state.json": (
        "34a19234432f7a6587c28db06e236f48c4de4425f1ac9f99b0311c81681c5543"
    ),
    "artifacts/resa_full/F11/hard_reset_worker/worker_result.json": (
        "efbf2dca4af38292a6433b4b1638d1629cc22d02736cb6867e9efd53857a4863"
    ),
}

F11_SCIENTIFIC_STATUS = {
    "f11_status": "PARTIAL",
    "f11_implementation_evaluation": "PASS",
    "donor_causal_e": "PASS",
    "donor_causal_s_f11_panel": "FAIL",
    "history_conditioned_acquisition": "FAIL",
    "ordinary_memory": "SUCCESS",
    "selective_memory_use_governance": "UNRESOLVED",
    "complete_functional_memory_release_candidate": False,
    "mean_delta_a": 0.875,
    "mean_delta_b": 0.875,
    "hx_c_interaction": 0.0,
    "c_alone_sufficient": 0.875,
}


def correction_dir() -> Path:
    return artifacts_dir() / "F11_external_review_correction_001"


def project_state_dir() -> Path:
    return artifacts_dir() / "project_state"


def g01_decision_path(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / G01_DECISION_RELPATH


def f11_summary_path(*, root: Path | None = None) -> Path:
    return (root or repo_root()) / "artifacts" / "resa_full" / "F11" / "summary.json"


def verify_historical_f11_hashes(*, root: Path | None = None) -> dict[str, str]:
    return verify_paths(HISTORICAL_F11_SHA256, root=root)


def verify_f11_report_unchanged(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    path = repo / "docs" / "progress" / "resa_full" / "p_f11_report.md"
    digest = sha256_file(path)
    if digest != F11_REPORT_SHA256:
        raise InvalidConfigError(f"historical F11 report mutated: {digest} != {F11_REPORT_SHA256}")
    return digest


def load_f11_summary(*, root: Path | None = None) -> dict[str, Any]:
    path = f11_summary_path(root=root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise InvalidConfigError("F11 summary.json is not a mapping")
    return payload


def verify_historical_f11_scientific_status(*, root: Path | None = None) -> dict[str, Any]:
    summary = load_f11_summary(root=root)
    acq = summary.get("acquisition", {})
    if not isinstance(acq, dict):
        raise InvalidConfigError("F11 summary missing acquisition mapping")
    checks = {
        "status": ("PARTIAL", summary.get("status")),
        "impl": ("PASS", summary.get("f11_implementation_evaluation")),
        "donor_e": ("PASS", summary.get("donor_causal_e")),
        "donor_s": ("FAIL", summary.get("donor_causal_s")),
        "acquisition": ("FAIL", summary.get("history_conditioned_acquisition")),
        "ordinary": (True, summary.get("ordinary_memory_success")),
        "rc": (False, summary.get("complete_functional_memory_release_candidate")),
        "delta_a": (0.875, acq.get("mean_delta_a")),
        "delta_b": (0.875, acq.get("mean_delta_b")),
        "interaction": (0.0, acq.get("mean_interaction")),
        "c_alone": (0.875, acq.get("c_alone_sufficient_rate")),
        "hx_earned": (False, acq.get("hx_c_claim_earned")),
    }
    for name, (expected, observed) in checks.items():
        if observed != expected:
            raise InvalidConfigError(
                f"historical F11 scientific field {name} mutated: {observed!r} != {expected!r}"
            )
    return summary


def g01_may_use_as_promoted_holdout(seed_namespace_offset: int) -> bool:
    """G01 promoted holdout must not reuse inspected F06/F09/F10 namespaces."""
    if seed_namespace_offset in G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS:
        return False
    return seed_namespace_offset >= G01_HOLDOUT_SEED_NAMESPACE_OFFSET


def f12_complete_release_freeze_allowed(
    *,
    governance_unresolved: bool = True,
    acquisition_unresolved: bool = True,
) -> bool:
    if governance_unresolved or acquisition_unresolved:
        return False
    return True


def unresolved_history_conditioned_acquisition() -> dict[str, Any]:
    return {
        "capability": "history_conditioned_acquisition",
        "status": "unresolved",
        "stronger_path_dependent_memory_blocker": True,
        "release_candidate_blocker": False,
        "not_a_failure_of_ordinary_e_memory": True,
        "ordinary_memory": "SUCCESS",
        "evidence": {
            "originating_f11_implementation_commit": F11_IMPL_COMMIT,
            "originating_f11_report_commit": F11_REPORT_COMMIT,
            "hx_c_interaction": 0.0,
            "mean_delta_a": 0.875,
            "mean_delta_b": 0.875,
            "c_alone_sufficient": 0.875,
            "explicit_answer_e_write_history_independent": True,
            "c_persistence_mediation_is_not_hx_c": True,
        },
        "correct_interpretation": (
            "inherited E state causally alters present retrieval after hard reset, "
            "but the current explicit-answer write path does not demonstrate that "
            "inherited organization changes how the same new event C is persistently encoded."
        ),
        "do_not_fold_into_g01": True,
        "requires_separately_registered_architecture": True,
        "deferred_until_after_governance_requalification": True,
    }


def selective_governance_status() -> dict[str, Any]:
    return {
        "capability": "selective_memory_use_governance",
        "status": "unresolved",
        "release_candidate_blocker": True,
        "historical_f06_c01_unchanged": True,
        "historical_f06_c01_sha256": F06_GOVERNANCE_BLOCKER_SHA256,
        "failed_mechanisms": [
            "F06 stateless_trust_v1",
            "F09 selective_use_v1",
        ],
        "fallback": "always_use_e",
        "repair_subtrack": "G01",
        "repair_authorized_not_implemented": True,
        "do_not_activate_failed_f06_or_f09_weights": True,
        "prior_evidence": {
            "f06_learned_policy": "collapsed always-NONE",
            "f09_selective_use_v1": "collapsed always-NONE",
            "f09_force_content_ok": {
                "ordinary": 1.0,
                "trap": 1.0,
                "conflict": 1.0,
                "irrelevant": 0.0,
                "stale": 0.0,
                "mixed_use": 0.60,
            },
            "narrow_interpretation": (
                "prior failures suggest generic memory trust/usefulness may combine "
                "separable decision factors; this does not prove a final architecture."
            ),
        },
    }


def g01_authorization() -> dict[str, Any]:
    return {
        "decision_id": G01_DECISION_ID,
        "subtrack": "G01",
        "title": "Selective Memory-Use Governance Repair",
        "status": "unresolved",
        "authorized": True,
        "implemented": False,
        "after": "F11",
        "before": "F12",
        "does_not_authorize_f12": True,
        "does_not_resolve_governance_blocker": True,
        "does_not_fold_in_acquisition": True,
        "roadmap_f00_f13_unmodified": True,
        "architecture_must_be_sealed_before_promoted_holdout": True,
        "numeric_thresholds_not_set_in_this_correction": True,
        "forbidden_promoted_holdout_sources": list(G01_FORBIDDEN_PROMOTED_SOURCES),
        "forbidden_promoted_holdout_seed_namespace_offsets": sorted(
            G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS
        ),
        "reserved_dev_seed_namespace_offset": G01_DEV_SEED_NAMESPACE_OFFSET,
        "reserved_holdout_seed_namespace_offset": G01_HOLDOUT_SEED_NAMESPACE_OFFSET,
        "canonical_confirmatory_fixtures_forbidden": True,
        "keep": {
            "backbone_frozen": True,
            "enable_F": False,
            "learned_f07_admission_retention": False,
            "P_sep": False,
            "s_to_e_addressing": False,
        },
    }


def f12_complete_release_freeze_guard() -> dict[str, Any]:
    allowed = f12_complete_release_freeze_allowed(
        governance_unresolved=True,
        acquisition_unresolved=True,
    )
    return {
        "F12_complete_release_freeze_allowed": allowed,
        "blocked_while_unresolved": [
            "selective_memory_use_governance",
            "history_conditioned_acquisition",
        ],
        "partial_architecture_packaging_requires_separate_authorization": True,
        "do_not_silently_substitute_partial_packaging_for_complete_v1": True,
        "g01_does_not_authorize_f12": True,
        "this_correction_does_not_implement_f12": True,
        "status": "blocked",
    }


def apply_f11_c01_billing(ledger: ResourceLedger) -> dict[str, Any]:
    """Add the already-observed pre-F11 $0.75 allocation interval. Zero hours."""
    hours_before = ledger.state.cumulative_accelerator_hours
    rental_before = ledger.state.cumulative_rental_usd
    quote = load_provider_quote()
    already = any(
        e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and e.get("work_package") == "F11"
        and abs(float(e.get("charged_usd", 0.0)) - F11_C01_DELTA_USD) < 1e-9
        for e in ledger.state.entries
    )
    if not already:
        ledger.record(
            accounting_spend_entry(
                work_package="F11",
                description=(
                    "RunPod Pod allocation spend already observed by the user before F11 "
                    f"execution = ${F11_C01_CUMULATIVE_USD:.2f} cumulative "
                    f"(ledger/report still used ${F11_PRIOR_CUMULATIVE_USD:.2f}; "
                    f"delta +${F11_C01_DELTA_USD:.2f}). "
                    "entry_kind=accounting_reconciliation; accelerator_hours=0. "
                    "This $0.75 is the already-observed pre-F11 allocation interval. "
                    "It is not assigned to F10 or F11 scientific execution and is not "
                    "apportioned across individual experiments. F11 scientific 0.027493 h "
                    "occurred after the $15.60 observation and remains "
                    "pending_user_observed_billing. $200 hard stop unchanged."
                ),
                provider=quote.name,
                gpu_name=quote.gpu_name,
                quoted_usd_per_hour=quote.quoted_usd_per_hour,
                charged_usd=F11_C01_DELTA_USD,
                stage_d_authorization=True,
                review_authorization=False,
            )
        )
    hours_after = ledger.state.cumulative_accelerator_hours
    rental_after = ledger.state.cumulative_rental_usd
    if abs(hours_after - hours_before) > 1e-12:
        raise InvalidConfigError(
            "F11-C01 accounting correction must not change accelerator-active hours"
        )
    expected = rental_before + (0.0 if already else F11_C01_DELTA_USD)
    if abs(rental_after - expected) > 1e-9:
        raise InvalidConfigError(f"cumulative_rental_usd {rental_after} != expected {expected}")
    if abs(rental_after - F11_C01_CUMULATIVE_USD) > 1e-9 and not already:
        raise InvalidConfigError(
            f"cumulative_rental_usd {rental_after} != {F11_C01_CUMULATIVE_USD} "
            f"(prior was {rental_before}; expected prior {F11_PRIOR_CUMULATIVE_USD})"
        )
    remaining = HARD_STOP_USD - rental_after
    if abs(remaining - 184.40) > 1e-9 and not already:
        raise InvalidConfigError(f"remaining_to_hard_stop_usd {remaining} != 184.40")
    f11_scientific = [
        e
        for e in ledger.state.entries
        if e.get("work_package") == "F11"
        and e.get("entry_kind") == ENTRY_KIND_SCIENTIFIC
        and abs(float(e.get("accelerator_hours", 0.0)) - F11_SCIENTIFIC_ACCEL_HOURS) < 1e-9
    ]
    if f11_scientific:
        status = str(f11_scientific[-1].get("charged_usd_status", ""))
        if status != CHARGED_STATUS_PENDING:
            raise InvalidConfigError("F11 scientific charge must remain pending")
        if float(f11_scientific[-1].get("charged_usd", 1.0)) != 0.0:
            raise InvalidConfigError("F11 scientific charged_usd must remain 0")
    payload = ledger.as_dict()
    return {
        "already_applied": already,
        "entry_kind": ENTRY_KIND_ACCOUNTING,
        "accelerator_hours": 0.0,
        "charged_usd": F11_C01_DELTA_USD,
        "not_assigned_to_f10_or_f11_scientific": True,
        "user_observed_cumulative_rental_usd": F11_C01_CUMULATIVE_USD,
        "cumulative_rental_usd_before": rental_before,
        "cumulative_rental_usd_after": rental_after,
        "cumulative_accelerator_hours": hours_after,
        "accelerator_hours_delta": 0.0,
        "active_hard_ceiling_usd": HARD_STOP_USD,
        "remaining_to_hard_stop_usd": payload["remaining_to_hard_stop_usd"],
        "f11_scientific_charged_usd_status": CHARGED_STATUS_PENDING,
        "provider": quote.name,
        "gpu_name": quote.gpu_name,
        "quoted_usd_per_hour": quote.quoted_usd_per_hour,
        "reconciliation_delta_usd": F11_C01_DELTA_USD,
    }


def copy_unresolved_governance_requirement() -> dict[str, Any]:
    src = f06_governance_blocker_path()
    digest = verify_f06_governance_blocker_unchanged()
    dest = correction_dir() / "unresolved_governance_requirement.json"
    shutil.copy2(src, dest)
    if sha256_file(dest) != digest:
        raise InvalidConfigError("copied F06-C01 governance blocker hash drifted")
    payload = json.loads(dest.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise InvalidConfigError("copied F06-C01 blocker is not a mapping")
    return payload


def verify_g01_decision_record(*, root: Path | None = None) -> str:
    path = g01_decision_path(root=root)
    if not path.is_file():
        raise InvalidConfigError(f"missing G01 decision record {G01_DECISION_RELPATH}")
    text = path.read_text(encoding="utf-8")
    required = (
        G01_DECISION_ID,
        "G01",
        "unresolved",
        "after F11",
        "before F12",
        "does not authorize F12",
        "does not resolve",
        "F06",
        "F09",
        "F10",
        "promoted",
        "history_conditioned_acquisition",
        "F12_complete_release_freeze_allowed",
        "DO NOT IMPLEMENT G01",
        "DO NOT IMPLEMENT F12",
    )
    missing = [item for item in required if item not in text]
    if missing:
        raise InvalidConfigError(f"G01 decision record missing required text: {missing}")
    if "implemented: true" in text.lower():
        raise InvalidConfigError("G01 decision record must not claim implementation")
    return sha256_file(path)


def run_f11_external_review_correction(*, persist_ledger: bool = True) -> dict[str, Any]:
    out = correction_dir()
    out.mkdir(parents=True, exist_ok=True)
    project_state_dir().mkdir(parents=True, exist_ok=True)
    historical = verify_historical_f11_hashes()
    report_sha = verify_f11_report_unchanged()
    summary_live = verify_historical_f11_scientific_status()
    blocker_sha = verify_f06_governance_blocker_unchanged()
    g01_sha = verify_g01_decision_record()
    write_json(out / "historical_f11_hashes.json", historical)

    ledger_path = artifacts_dir() / "resource_ledger.json"
    pre_path = out / "resource_ledger_pre_correction.json"
    if not pre_path.is_file():
        shutil.copy2(ledger_path, pre_path)
    pre_sha = sha256_file(pre_path)
    if pre_sha != PRE_CORRECTION_LEDGER_SHA256:
        raise InvalidConfigError(
            f"pre-correction ledger hash {pre_sha} != {PRE_CORRECTION_LEDGER_SHA256}"
        )

    blocker = copy_unresolved_governance_requirement()
    acquisition = unresolved_history_conditioned_acquisition()
    governance = selective_governance_status()
    g01 = g01_authorization()
    guard = f12_complete_release_freeze_guard()
    write_json(out / "unresolved_history_conditioned_acquisition.json", acquisition)
    write_json(out / "selective_memory_use_governance_status.json", governance)
    write_json(out / "g01_authorization.json", g01)
    write_json(out / "f12_complete_release_freeze_guard.json", guard)
    write_json(project_state_dir() / "f12_complete_release_freeze_guard.json", guard)
    write_json(
        out / "f11_status_snapshot.json",
        {
            **F11_SCIENTIFIC_STATUS,
            "historical_implementation_commit": F11_IMPL_COMMIT,
            "historical_report_commit": F11_REPORT_COMMIT,
            "scientific_metrics_unchanged": True,
            "stale_report_billing_usd": F11_PRIOR_CUMULATIVE_USD,
            "summary_cumulative_rental_usd_historical": summary_live.get("cumulative_rental_usd"),
        },
    )

    ledger = ResourceLedger(ledger_path)
    if persist_ledger:
        billing = apply_f11_c01_billing(ledger)
    else:
        billing = {
            "already_applied": False,
            "entry_kind": ENTRY_KIND_ACCOUNTING,
            "accelerator_hours": 0.0,
            "charged_usd": F11_C01_DELTA_USD,
            "not_assigned_to_f10_or_f11_scientific": True,
            "user_observed_cumulative_rental_usd": F11_C01_CUMULATIVE_USD,
            "accelerator_hours_delta": 0.0,
            "active_hard_ceiling_usd": HARD_STOP_USD,
            "remaining_to_hard_stop_usd": HARD_STOP_USD - F11_C01_CUMULATIVE_USD,
            "f11_scientific_charged_usd_status": CHARGED_STATUS_PENDING,
            "reconciliation_delta_usd": F11_C01_DELTA_USD,
        }
    write_json(out / "billing.json", billing)

    verify_historical_f11_hashes()
    verify_f11_report_unchanged()
    verify_f06_governance_blocker_unchanged()
    applied = (
        billing["user_observed_cumulative_rental_usd"] == F11_C01_CUMULATIVE_USD
        and billing["accelerator_hours"] == 0.0
        and blocker["status"] == "unresolved"
        and blocker["release_candidate_blocker"] is True
        and acquisition["status"] == "unresolved"
        and acquisition["stronger_path_dependent_memory_blocker"] is True
        and governance["status"] == "unresolved"
        and g01["implemented"] is False
        and guard["F12_complete_release_freeze_allowed"] is False
        and not g01_may_use_as_promoted_holdout(30_000)
        and not g01_may_use_as_promoted_holdout(50_000)
    )
    payload = {
        "status": "APPLIED" if applied else "FAIL",
        "work_package": "F11-C01",
        "evidence_class": "governance/provenance",
        "do_not_implement": ["G01", "P-F12"],
        "f11_status": "PARTIAL",
        "donor_causal_e": "PASS",
        "donor_causal_s_f11_panel": "FAIL",
        "history_conditioned_acquisition": "FAIL",
        "ordinary_memory": "SUCCESS",
        "complete_functional_memory_release_candidate": False,
        "historical_f11_implementation_commit": F11_IMPL_COMMIT,
        "historical_f11_report_commit": F11_REPORT_COMMIT,
        "historical_f11_report_sha256": report_sha,
        "historical_f11_hashes": historical,
        "f06_governance_blocker_sha256": blocker_sha,
        "g01_decision_sha256": g01_sha,
        "g01_decision_id": G01_DECISION_ID,
        "billing": billing,
        "unresolved_history_conditioned_acquisition": acquisition,
        "selective_memory_use_governance": governance,
        "g01_authorization": g01,
        "f12_complete_release_freeze_guard": guard,
        "scientific_metrics_unchanged": True,
        "f11_rerun": False,
        "g01_trained": False,
        "f12_implemented": False,
    }
    write_json(out / "summary.json", payload)
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "resource_ledger_pre_correction.json",
            "historical_f11_hashes.json",
            "billing.json",
            "unresolved_governance_requirement.json",
            "unresolved_history_conditioned_acquisition.json",
            "selective_memory_use_governance_status.json",
            "g01_authorization.json",
            "f12_complete_release_freeze_guard.json",
            "f11_status_snapshot.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    records.append(
        file_record(
            project_state_dir() / "f12_complete_release_freeze_guard.json",
            git_tracked=True,
        )
    )
    write_manifest(out / "manifest.json", records, work_package="F11-C01", status=payload["status"])
    return payload


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full correct-f11-review")
    parser.add_argument("--no-ledger", action="store_true")
    args = parser.parse_args(argv or [])
    summary = run_f11_external_review_correction(persist_ledger=not args.no_ledger)
    print(json.dumps({"ok": summary["status"] == "APPLIED", "status": summary["status"]}))
    return 0 if summary["status"] == "APPLIED" else 1
