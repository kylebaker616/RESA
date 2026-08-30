from __future__ import annotations

import json
from pathlib import Path

import pytest

from pom_resa_full.config import load_f06_fallback_config, load_phase_g_config
from pom_resa_full.errors import BudgetExceededError
from pom_resa_full.f06_correction import (
    CHECKPOINT_NAME,
    F06_FAILED_R_WEIGHTS_SHA256,
    F06_IMPL_COMMIT,
    F06_R_V1_SHA256,
    F06_REPORT_COMMIT,
    F06_REPORT_SHA256,
    F06_REVIEW_CUMULATIVE_USD,
    F06_REVIEW_DELTA_USD,
    HISTORICAL_F06_SHA256,
    R_WEIGHTS_NAME,
    apply_f06_billing,
    fallback_checkpoint_dir,
    fallback_config_path,
    unresolved_governance_requirement,
    verify_f06_report_unchanged,
    verify_failed_r_weights,
    verify_historical_f06_hashes,
    verify_paths,
)
from pom_resa_full.memory.governance import AlwaysUseEGovernance, StatelessTrustGovernance
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.hashing import hash_state, hash_tensor
from pom_resa_full.state.serializer import load_state
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import (
    HARD_STOP_USD,
    REVIEW_USD,
    ResourceLedger,
    SpendEntry,
    accounting_spend_entry,
)


def test_historical_f06_artifacts_unchanged() -> None:
    observed = verify_historical_f06_hashes()
    for rel, expected in HISTORICAL_F06_SHA256.items():
        assert observed[rel] == expected
    assert verify_f06_report_unchanged() == F06_REPORT_SHA256
    assert verify_failed_r_weights() == F06_FAILED_R_WEIGHTS_SHA256
    verify_paths(F06_R_V1_SHA256)
    report = repo_root() / "docs" / "progress" / "resa_full" / "p_f06_report.md"
    text = report.read_text(encoding="utf-8")
    assert "Work package: F06" in text
    assert F06_IMPL_COMMIT
    assert F06_REPORT_COMMIT
    summary = json.loads((artifacts_dir() / "F06" / "summary.json").read_text(encoding="utf-8"))
    assert summary["r_earned"] is False
    assert summary["selected_policy"] == "always_use_e"
    assert summary["learned"]["null_calibration"]["collapsed_always_off"] is True
    assert summary["learned"]["by_variant"]["ordinary"]["utility"] == 0.0
    assert summary["always_on"]["by_variant"]["ordinary"]["utility"] == 1.0


def test_f06_training_config_keeps_trust_gate_on() -> None:
    cfg = load_phase_g_config(repo_root() / "configs" / "resa_full" / "phase_governance.yaml")
    assert cfg.chassis.flags.enable_trust_gate is True
    assert (
        sha256_file(repo_root() / "configs" / "resa_full" / "phase_governance.yaml")
        == (HISTORICAL_F06_SHA256["configs/resa_full/phase_governance.yaml"])
    )


def test_f06_fallback_config_disables_unearned_trust_gate() -> None:
    cfg = load_f06_fallback_config(fallback_config_path())
    assert cfg.phase.chassis.flags.enable_trust_gate is False
    assert cfg.phase.chassis.flags.enable_E is True
    assert cfg.phase.chassis.flags.enable_Cpsi is True
    assert cfg.phase.chassis.flags.enable_S is True
    assert cfg.phase.chassis.flags.enable_context_gate is False
    assert cfg.phase.chassis.flags.enable_F is False
    assert cfg.phase.chassis.reader.p_sep_enabled is False
    assert cfg.handoff.r_earned is False
    assert cfg.handoff.r_active is False
    assert cfg.handoff.selected_policy == "always_use_e"
    assert cfg.fallback_checkpoint.endswith(CHECKPOINT_NAME)


def test_fallback_checkpoint_does_not_load_r_weights() -> None:
    ckpt = fallback_checkpoint_dir()
    modules = ckpt / "static_modules"
    assert not (modules / R_WEIGHTS_NAME).is_file()
    meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
    assert meta["selected_policy"] == "always_use_e"
    assert meta["r_earned"] is False
    assert meta["r_active"] is False
    assert meta["enable_trust_gate"] is False
    assert meta["R_state"] == "absent"
    assert meta["r_stateless_not_an_active_module"] is True
    state = load_state(ckpt / "canonical_state")
    assert state.R_state is None
    assert state.E is not None
    assert state.S is not None
    assert meta["canonical_E_logical_bytes"] == 262400
    assert meta["canonical_S_logical_bytes"] == 128
    assert meta["canonical_R_state_logical_bytes"] == 0
    assert meta["total_logical_bytes"] == 262528
    assert hash_state(state) == meta["canonical_state_hash"]
    assert hash_tensor("S.hidden", state.S.hidden) == meta["canonical_s_hash"]
    assert AlwaysUseEGovernance is not StatelessTrustGovernance


def test_unresolved_governance_blocker_is_readable() -> None:
    payload = unresolved_governance_requirement()
    assert payload["capability"] == "selective_memory_use_governance"
    assert payload["status"] == "unresolved"
    assert payload["current_failed_mechanism"] == "F06 stateless_trust_v1"
    assert payload["fallback"] == "always_use_e"
    assert payload["engineering_continuation"] == "allowed"
    assert payload["revisit_required_by"] == "P-F09"
    assert payload["release_candidate_blocker"] is True
    assert payload["deferred_not_waived"] is True
    cannot = payload["cannot_be_waived_by"]
    assert "success of E" in cannot
    assert "success of F" in cannot
    path = (
        artifacts_dir()
        / "F06_external_review_correction_001"
        / "unresolved_governance_requirement.json"
    )
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["release_candidate_blocker"] is True
    assert on_disk["revisit_required_by"] == "P-F09"


def test_f06_reconciliation_adds_zero_hours_and_usd_6_85(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        accounting_spend_entry(
            work_package="F05",
            description="prior F05 review",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            quoted_usd_per_hour=0.74,
            charged_usd=5.79,
            stage_c_authorization=True,
        ),
        persist=False,
    )
    hours_before = ledger.state.cumulative_accelerator_hours
    result = apply_f06_billing(ledger)
    assert ledger.state.cumulative_rental_usd == pytest.approx(F06_REVIEW_CUMULATIVE_USD)
    assert ledger.state.cumulative_accelerator_hours == hours_before
    assert result["reconciliation_delta_usd"] == pytest.approx(F06_REVIEW_DELTA_USD)
    assert result["accelerator_hours_delta"] == 0.0
    payload = ledger.as_dict()
    assert payload["stage_c_authorized"] is True
    assert payload["review_authorized"] is False
    assert payload["review_ceiling_usd"] == REVIEW_USD
    assert payload["stage_c_ceiling_usd"] == REVIEW_USD
    assert payload["remaining_to_review_usd"] == pytest.approx(93.15)
    assert payload["remaining_to_hard_stop_usd"] == pytest.approx(193.15)
    assert payload["active_hard_ceiling_usd"] == HARD_STOP_USD
    with pytest.raises(BudgetExceededError, match=r"\$100 review"):
        ledger.record(
            SpendEntry(
                work_package="F07",
                description="over review",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=94.0,
            ),
            persist=False,
        )
    ledger.record(
        SpendEntry(
            work_package="F07",
            description="to review ceiling",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            accelerator_hours=0.0,
            quoted_usd_per_hour=0.74,
            charged_usd=93.15,
            review_authorization=True,
        ),
        persist=False,
    )
    with pytest.raises(BudgetExceededError, match=r"\$200 hard stop"):
        ledger.record(
            SpendEntry(
                work_package="F10",
                description="over hard stop",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=101.0,
                review_authorization=True,
            ),
            persist=False,
        )
