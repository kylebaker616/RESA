from __future__ import annotations

import json
from pathlib import Path

import pytest

from pom_resa_full.f08_correction import (
    F06_GOVERNANCE_BLOCKER_SHA256,
    f06_governance_blocker_path,
    verify_f06_governance_blocker_unchanged,
)
from pom_resa_full.f11_correction import (
    F11_C01_CUMULATIVE_USD,
    F11_C01_DELTA_USD,
    F11_IMPL_COMMIT,
    F11_PRIOR_CUMULATIVE_USD,
    F11_REPORT_COMMIT,
    F11_REPORT_SHA256,
    F11_SCIENTIFIC_ACCEL_HOURS,
    G01_DECISION_ID,
    G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS,
    G01_HOLDOUT_SEED_NAMESPACE_OFFSET,
    HISTORICAL_F11_SHA256,
    PRE_CORRECTION_LEDGER_SHA256,
    apply_f11_c01_billing,
    correction_dir,
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
    g01_decision_path,
    g01_may_use_as_promoted_holdout,
    load_f11_summary,
    project_state_dir,
    unresolved_history_conditioned_acquisition,
    verify_f11_report_unchanged,
    verify_g01_decision_record,
    verify_historical_f11_hashes,
    verify_historical_f11_scientific_status,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    ENTRY_KIND_ACCOUNTING,
    ENTRY_KIND_SCIENTIFIC,
    HARD_STOP_USD,
    STAGE_BY_WORK_PACKAGE,
    ResourceLedger,
    accounting_spend_entry,
)


def test_historical_f11_artifacts_and_status_unchanged() -> None:
    observed = verify_historical_f11_hashes()
    for rel, expected in HISTORICAL_F11_SHA256.items():
        assert observed[rel] == expected
    assert verify_f11_report_unchanged() == F11_REPORT_SHA256
    assert F11_IMPL_COMMIT == "ba94aaddebdbd681b7dca2d628ee7b6157ed40b7"
    assert F11_REPORT_COMMIT == "ff1034bef4acec677d66e8bd83ae9215bfd43362"
    summary = verify_historical_f11_scientific_status()
    assert summary["status"] == "PARTIAL"
    assert summary["f11_implementation_evaluation"] == "PASS"
    assert summary["donor_causal_e"] == "PASS"
    assert summary["donor_causal_s"] == "FAIL"
    assert summary["history_conditioned_acquisition"] == "FAIL"
    assert summary["ordinary_memory_success"] is True
    acq = summary["acquisition"]
    assert acq["mean_delta_a"] == 0.875
    assert acq["mean_delta_b"] == 0.875
    assert acq["mean_interaction"] == 0.0
    assert acq["c_alone_sufficient_rate"] == 0.875
    assert acq["hx_c_claim_earned"] is False
    assert summary["cumulative_rental_usd"] == pytest.approx(14.85)


def test_f11_c01_reconciliation_adds_zero_hours_and_usd_15_60(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        accounting_spend_entry(
            work_package="F10",
            description="prior user-observed cumulative through stale $14.85 pin",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            quoted_usd_per_hour=0.74,
            charged_usd=F11_PRIOR_CUMULATIVE_USD,
            stage_d_authorization=True,
        ),
        persist=False,
    )
    hours_before = ledger.state.cumulative_accelerator_hours
    result = apply_f11_c01_billing(ledger)
    assert ledger.state.cumulative_rental_usd == pytest.approx(F11_C01_CUMULATIVE_USD)
    assert ledger.state.cumulative_accelerator_hours == hours_before
    assert result["reconciliation_delta_usd"] == pytest.approx(F11_C01_DELTA_USD)
    assert result["accelerator_hours"] == 0.0
    assert result["accelerator_hours_delta"] == 0.0
    assert result["user_observed_cumulative_rental_usd"] == pytest.approx(15.60)
    assert result["not_assigned_to_f10_or_f11_scientific"] is True
    payload = ledger.as_dict()
    assert payload["active_hard_ceiling_usd"] == HARD_STOP_USD == 200.0
    assert payload["remaining_to_hard_stop_usd"] == pytest.approx(184.40)
    recon = [
        e
        for e in ledger.state.entries
        if e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and e.get("work_package") == "F11"
        and abs(float(e.get("charged_usd", 0.0)) - F11_C01_DELTA_USD) < 1e-9
    ]
    assert len(recon) == 1
    assert recon[0]["accelerator_hours"] == 0.0
    assert "not assigned to F10 or F11 scientific" in recon[0]["description"]


def test_live_ledger_observed_spend_and_f11_scientific_pending() -> None:
    ledger = json.loads((artifacts_dir() / "resource_ledger.json").read_text(encoding="utf-8"))
    assert ledger["cumulative_rental_usd"] == pytest.approx(42.34)
    assert ledger["active_hard_ceiling_usd"] == 200.0
    assert ledger["remaining_to_hard_stop_usd"] == pytest.approx(157.66)
    recon = [
        e
        for e in ledger["entries"]
        if e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and e.get("work_package") == "F11"
        and abs(float(e.get("charged_usd", 0.0)) - 0.75) < 1e-9
    ]
    assert len(recon) == 1
    assert recon[0]["accelerator_hours"] == 0.0
    scientific = [
        e
        for e in ledger["entries"]
        if e.get("work_package") == "F11"
        and e.get("entry_kind") == ENTRY_KIND_SCIENTIFIC
        and abs(float(e.get("accelerator_hours", 0.0)) - F11_SCIENTIFIC_ACCEL_HOURS) < 1e-9
    ]
    assert len(scientific) == 1
    assert scientific[0]["charged_usd"] == 0.0
    assert scientific[0]["charged_usd_status"] == CHARGED_STATUS_PENDING
    pre = correction_dir() / "resource_ledger_pre_correction.json"
    assert sha256_file(pre) == PRE_CORRECTION_LEDGER_SHA256
    pre_payload = json.loads(pre.read_text(encoding="utf-8"))
    assert pre_payload["cumulative_rental_usd"] == pytest.approx(14.85)


def test_historical_selective_governance_blocker_unchanged() -> None:
    digest = verify_f06_governance_blocker_unchanged()
    assert digest == F06_GOVERNANCE_BLOCKER_SHA256
    on_disk = json.loads(f06_governance_blocker_path().read_text(encoding="utf-8"))
    assert on_disk["capability"] == "selective_memory_use_governance"
    assert on_disk["status"] == "unresolved"
    assert on_disk["release_candidate_blocker"] is True
    copied = correction_dir() / "unresolved_governance_requirement.json"
    assert sha256_file(copied) == digest
    status = json.loads(
        (correction_dir() / "selective_memory_use_governance_status.json").read_text(
            encoding="utf-8"
        )
    )
    assert status["status"] == "unresolved"
    assert status["release_candidate_blocker"] is True
    assert "F06 stateless_trust_v1" in status["failed_mechanisms"]
    assert "F09 selective_use_v1" in status["failed_mechanisms"]
    assert status["fallback"] == "always_use_e"


def test_history_conditioned_acquisition_status_unresolved() -> None:
    payload = unresolved_history_conditioned_acquisition()
    assert payload["capability"] == "history_conditioned_acquisition"
    assert payload["status"] == "unresolved"
    assert payload["stronger_path_dependent_memory_blocker"] is True
    assert payload["not_a_failure_of_ordinary_e_memory"] is True
    assert payload["do_not_fold_into_g01"] is True
    on_disk = json.loads(
        (correction_dir() / "unresolved_history_conditioned_acquisition.json").read_text(
            encoding="utf-8"
        )
    )
    assert on_disk == payload
    f11 = load_f11_summary()
    assert f11["history_conditioned_acquisition"] == "FAIL"
    assert f11["ordinary_memory_success"] is True


def test_g01_decision_exists_unresolved_and_forbids_inspected_holdouts() -> None:
    digest = verify_g01_decision_record()
    assert g01_decision_path().is_file()
    assert digest == sha256_file(g01_decision_path())
    auth = g01_authorization()
    assert auth["decision_id"] == G01_DECISION_ID
    assert auth["status"] == "unresolved"
    assert auth["implemented"] is False
    assert auth["does_not_authorize_f12"] is True
    on_disk = json.loads((correction_dir() / "g01_authorization.json").read_text(encoding="utf-8"))
    assert on_disk["implemented"] is False
    assert on_disk["status"] == "unresolved"
    for offset in (30_000, 50_000, 51_000, 52_000):
        assert offset in G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS
        assert g01_may_use_as_promoted_holdout(offset) is False
    assert g01_may_use_as_promoted_holdout(G01_HOLDOUT_SEED_NAMESPACE_OFFSET) is True
    assert STAGE_BY_WORK_PACKAGE["G01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F2"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F2-D01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F2-R01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F2-E01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F2-C01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F2-S01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F3-M01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F3-M01-D01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F3-M01-R01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-G00"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-G00-D01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-G00-D02"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-G00-D01-R01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI02"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI03"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI04"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI04-D01"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI04-D02"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI04-D03"] == "E"
    assert STAGE_BY_WORK_PACKAGE["G01-D01F4-RI04-D04"] == "E"


def test_f12_complete_release_freeze_blocked() -> None:
    assert f12_complete_release_freeze_allowed() is False
    guard = f12_complete_release_freeze_guard()
    assert guard["F12_complete_release_freeze_allowed"] is False
    assert "selective_memory_use_governance" in guard["blocked_while_unresolved"]
    assert "history_conditioned_acquisition" in guard["blocked_while_unresolved"]
    out = json.loads(
        (correction_dir() / "f12_complete_release_freeze_guard.json").read_text(encoding="utf-8")
    )
    project = json.loads(
        (project_state_dir() / "f12_complete_release_freeze_guard.json").read_text(encoding="utf-8")
    )
    assert out == guard == project
    root = repo_root()
    assert not (root / "docs" / "progress" / "resa_full" / "p_f12_report.md").is_file()
