from __future__ import annotations

import json
from pathlib import Path

import pytest

from pom_resa_full.config import load_f08_fallback_config, load_phase_f_config, load_work_config
from pom_resa_full.f06_correction import unresolved_governance_requirement
from pom_resa_full.f07_runner import ADMISSION_WEIGHTS_NAME, RETENTION_WEIGHTS_NAME
from pom_resa_full.f08_correction import (
    CHECKPOINT_NAME,
    F08_C01_CUMULATIVE_USD,
    F08_C01_DELTA_USD,
    F08_IMPL_COMMIT,
    F08_PRIOR_CUMULATIVE_USD,
    F08_REPORT_COMMIT,
    F08_REPORT_SHA256,
    F_TRAJECTORY_FIELDS,
    FORBIDDEN_STATIC,
    HISTORICAL_F08_SHA256,
    HISTORICAL_F08_SNAPSHOT_SHA256,
    R_WEIGHTS_NAME,
    apply_f08_c01_billing,
    f06_governance_blocker_path,
    f09_may_treat_f_as_active,
    fallback_checkpoint_dir,
    fallback_config_path,
    fast_plastic_complementary_lane,
    verify_f06_governance_blocker_unchanged,
    verify_f08_report_unchanged,
    verify_historical_f08_hashes,
    verify_historical_f08_snapshots,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.hashing import hash_state, hash_tensor
from pom_resa_full.state.serializer import load_state
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import (
    HARD_STOP_USD,
    STAGE_D_USD,
    ResourceLedger,
    accounting_spend_entry,
)


def test_historical_f08_artifacts_unchanged() -> None:
    observed = verify_historical_f08_hashes()
    for rel, expected in HISTORICAL_F08_SHA256.items():
        assert observed[rel] == expected
    snapshots = verify_historical_f08_snapshots()
    for rel, expected in HISTORICAL_F08_SNAPSHOT_SHA256.items():
        assert snapshots[rel] == expected
    assert verify_f08_report_unchanged() == F08_REPORT_SHA256
    assert F08_IMPL_COMMIT == "268ccdc91e58aafa9010b5339f65e07e000caedf"
    assert F08_REPORT_COMMIT == "eecd2df6c866a7f25d48ce320fc06ac7b7155b14"
    summary = json.loads((artifacts_dir() / "F08" / "summary.json").read_text(encoding="utf-8"))
    assert summary["f_earned"] is False
    assert summary["f_active"] is False
    assert summary["f_state_only_lift"] == 0.0
    assert summary["complementary_lift"] == -1.0
    assert summary["donor_swap_accuracy"] == 0.0
    assert summary["intact_accuracy"] == 0.0
    assert summary["null_accuracy"] == 0.0
    by_lane = {(row["task"], row["lane"]): row["accuracy"] for row in summary["e_vs_f"]}
    assert by_lane[("oneshot", "F")] == 0.0
    assert by_lane[("oneshot", "F_null")] == 0.0
    assert by_lane[("diffuse", "E")] == 1.0
    assert by_lane[("diffuse", "F")] == 0.0
    assert by_lane[("reuse", "E")] == 1.0
    assert by_lane[("reuse", "F")] == 0.0


def test_historical_phase_f_yaml_still_enables_f() -> None:
    cfg = load_phase_f_config(repo_root() / "configs" / "resa_full" / "phase_f.yaml")
    assert cfg.chassis.flags.enable_F is True
    assert (
        sha256_file(repo_root() / "configs" / "resa_full" / "phase_f.yaml")
        == HISTORICAL_F08_SHA256["configs/resa_full/phase_f.yaml"]
    )


def test_f08_fallback_handoff_disables_unearned_f() -> None:
    path = fallback_config_path()
    cfg = load_f08_fallback_config(path)
    chassis = load_work_config(path)
    assert cfg.chassis.flags.enable_F is False
    assert chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.enable_S is True
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.enable_joint_arbitration is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert cfg.handoff.kind == "f08_fallback"
    assert cfg.handoff.selected_policy == "always_use_e"
    assert cfg.handoff.selected_capacity_policy == "recency"
    assert cfg.handoff.r_earned is False
    assert cfg.handoff.r_active is False
    assert cfg.handoff.f_earned is False
    assert cfg.handoff.f_active is False
    assert cfg.handoff.learned_admission_earned is False
    assert cfg.f08_fallback_checkpoint.endswith(CHECKPOINT_NAME)


def test_failed_f_snapshots_remain_evidence_only() -> None:
    ckpt = fallback_checkpoint_dir()
    modules = ckpt / "static_modules"
    for name in FORBIDDEN_STATIC:
        assert not (modules / name).is_file()
    assert not (modules / R_WEIGHTS_NAME).is_file()
    assert not (modules / ADMISSION_WEIGHTS_NAME).is_file()
    assert not (modules / RETENTION_WEIGHTS_NAME).is_file()
    meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
    assert meta["f_earned"] is False
    assert meta["f_active"] is False
    assert meta["enable_F"] is False
    assert meta["F"] == "OFF"
    assert meta["f_snapshots_research_evidence_only"] is True
    assert meta["failed_f_not_an_active_module"] is True
    state = load_state(ckpt / "canonical_state")
    assert state.F is None
    assert state.E is not None
    assert state.S is not None
    assert state.R_state is None
    for field in F_TRAJECTORY_FIELDS:
        assert not any(key.endswith(field) for key in state.tensor_map())
    assert meta["canonical_E_logical_bytes"] == 262400
    assert meta["canonical_S_logical_bytes"] == 128
    assert meta["canonical_F_logical_bytes"] == 0
    assert meta["canonical_R_state_logical_bytes"] == 0
    assert meta["total_logical_bytes"] == 262528
    assert meta["selected_capacity_policy"] == "recency"
    assert meta["recency_capacity_slots"] == 32
    assert hash_state(state) == meta["canonical_state_hash"]
    assert hash_tensor("S.hidden", state.S.hidden) == meta["canonical_s_hash"]
    f08_snap = artifacts_dir() / "F08" / "restore_snapshot" / "tensors.safetensors"
    assert f08_snap.is_file()
    assert f08_snap.resolve() != (ckpt / "canonical_state" / "tensors.safetensors").resolve()


def test_f06_governance_blocker_remains_unresolved() -> None:
    payload = unresolved_governance_requirement()
    assert payload["capability"] == "selective_memory_use_governance"
    assert payload["status"] == "unresolved"
    assert payload["release_candidate_blocker"] is True
    assert payload["revisit_required_by"] == "P-F09"
    digest = verify_f06_governance_blocker_unchanged()
    on_disk = json.loads(f06_governance_blocker_path().read_text(encoding="utf-8"))
    assert on_disk["release_candidate_blocker"] is True
    assert on_disk["status"] == "unresolved"
    copied = artifacts_dir() / "F08_external_review_correction_001"
    copied_path = copied / "unresolved_governance_requirement.json"
    assert sha256_file(copied_path) == digest
    assert json.loads(copied_path.read_text(encoding="utf-8")) == on_disk


def test_failed_f_is_not_a_release_candidate_blocker() -> None:
    payload = fast_plastic_complementary_lane()
    assert payload["capability"] == "fast_plastic_complementary_lane"
    assert payload["status"] == "not_earned"
    assert payload["current_mechanism"] == "F08 mone_delta_v1"
    assert payload["downstream_active"] is False
    assert payload["release_candidate_blocker"] is False
    assert payload["f_earned"] is False
    assert payload["f_active"] is False
    path = (
        artifacts_dir()
        / "F08_external_review_correction_001"
        / "fast_plastic_complementary_lane.json"
    )
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["release_candidate_blocker"] is False


def test_f09_handoff_cannot_treat_f_as_active() -> None:
    assert f09_may_treat_f_as_active() is False
    cfg = load_f08_fallback_config(fallback_config_path())
    assert cfg.handoff.f_active is False
    assert cfg.handoff.f_earned is False
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_joint_arbitration is False


def test_f08_c01_reconciliation_adds_zero_hours_and_usd_13_85(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        accounting_spend_entry(
            work_package="F08",
            description="prior F08 scientific-run observation",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            quoted_usd_per_hour=0.74,
            charged_usd=F08_PRIOR_CUMULATIVE_USD,
            stage_d_authorization=True,
        ),
        persist=False,
    )
    hours_before = ledger.state.cumulative_accelerator_hours
    result = apply_f08_c01_billing(ledger)
    assert ledger.state.cumulative_rental_usd == pytest.approx(F08_C01_CUMULATIVE_USD)
    assert ledger.state.cumulative_accelerator_hours == hours_before
    assert result["reconciliation_delta_usd"] == pytest.approx(F08_C01_DELTA_USD)
    assert result["accelerator_hours_delta"] == 0.0
    payload = ledger.as_dict()
    assert payload["stage_d_authorized"] is True
    assert payload["stage_d_ceiling_usd"] == STAGE_D_USD == 150.0
    assert payload["remaining_stage_d_usd"] == pytest.approx(136.15)
    assert payload["remaining_to_hard_stop_usd"] == pytest.approx(186.15)
    assert payload["active_hard_ceiling_usd"] == HARD_STOP_USD == 200.0
    assert result["hard_stop_usd"] == HARD_STOP_USD
    recon = [
        e
        for e in ledger.state.entries
        if e.get("entry_kind") == "accounting_reconciliation"
        and abs(float(e.get("charged_usd", 0.0)) - F08_C01_DELTA_USD) < 1e-9
    ]
    assert len(recon) == 1
    assert recon[0]["accelerator_hours"] == 0.0
