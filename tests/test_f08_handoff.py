from __future__ import annotations

import json
from pathlib import Path

import pytest

from pom_resa_full.config import load_phase_f_config, load_phase_retention_config
from pom_resa_full.errors import BudgetExceededError
from pom_resa_full.f08_runner import (
    F07_REVIEW_USD,
    F08_REVIEW_CUMULATIVE_USD,
    F08_REVIEW_DELTA_USD,
    apply_f08_billing_and_stage_d,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.resource_ledger import (
    HARD_STOP_USD,
    REVIEW_USD,
    STAGE_D_USD,
    ResourceLedger,
    SpendEntry,
    accounting_spend_entry,
)
from pom_resa_full.training.curriculum import assert_f_dev_holdout_disjoint


def test_f08_inherits_recency_and_always_use_e() -> None:
    cfg = load_phase_f_config(repo_root() / "configs" / "resa_full" / "phase_f.yaml")
    ret = load_phase_retention_config(
        repo_root() / "configs" / "resa_full" / "phase_retention.yaml"
    )
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_F is True
    assert ret.chassis.flags.enable_F is False
    f07 = json.loads((artifacts_dir() / "F07" / "summary.json").read_text(encoding="utf-8"))
    assert f07["learned_earned"] is False
    assert f07["selected_policy"] == "recency"
    assert f07["r_earned"] is False
    assert cfg.f06_fallback_checkpoint.endswith("F06_fallback_E_Cpsi_S_v1")


def test_f_curriculum_dev_holdout_disjoint() -> None:
    cfg = load_phase_f_config(repo_root() / "configs" / "resa_full" / "phase_f.yaml")
    assert_f_dev_holdout_disjoint(cfg.f_curriculum, vocab_size=cfg.chassis.backbone.vocab_size)


def test_f08_reconciliation_and_stage_d_authorization(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        accounting_spend_entry(
            work_package="F07",
            description="prior F07 review",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            quoted_usd_per_hour=0.74,
            charged_usd=F07_REVIEW_USD,
        ),
        persist=False,
    )
    hours_before = ledger.state.cumulative_accelerator_hours
    result = apply_f08_billing_and_stage_d(ledger)
    assert ledger.state.cumulative_rental_usd == pytest.approx(F08_REVIEW_CUMULATIVE_USD)
    assert ledger.state.cumulative_accelerator_hours == hours_before
    assert result["reconciliation_delta_usd"] == pytest.approx(F08_REVIEW_DELTA_USD)
    payload = ledger.as_dict()
    assert payload["stage_d_authorized"] is True
    assert payload["review_authorized"] is False
    assert payload["stage_d_ceiling_usd"] == STAGE_D_USD
    remaining_d = STAGE_D_USD - F08_REVIEW_CUMULATIVE_USD
    assert payload["remaining_stage_d_usd"] == pytest.approx(remaining_d)
    assert payload["remaining_to_hard_stop_usd"] == pytest.approx(
        HARD_STOP_USD - F08_REVIEW_CUMULATIVE_USD
    )
    with pytest.raises(BudgetExceededError, match="Stage D is not authorized"):
        other = ResourceLedger(tmp_path / "no_auth.json")
        other.record(
            SpendEntry(
                work_package="F08",
                description="no stage d",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=0.0,
            ),
            persist=False,
        )
    ledger.record(
        SpendEntry(
            work_package="F08",
            description="to stage d ceiling",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            accelerator_hours=0.0,
            quoted_usd_per_hour=0.74,
            charged_usd=STAGE_D_USD - F08_REVIEW_CUMULATIVE_USD,
            stage_d_authorization=True,
        ),
        persist=False,
    )
    with pytest.raises(BudgetExceededError, match=r"Stage D ceiling"):
        ledger.record(
            SpendEntry(
                work_package="F08",
                description="over stage d",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=0.01,
                stage_d_authorization=True,
            ),
            persist=False,
        )
    _ = REVIEW_USD
