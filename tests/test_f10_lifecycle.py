from __future__ import annotations

from pathlib import Path

import pytest

from pom_resa_full.config import load_f08_fallback_config, load_phase_lifecycle_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.lifecycle import (
    PROSPECTIVE_BEST_CONFIG,
    PROSPECTIVE_BEST_SIMPLE_CONFIG,
    localize_from_results,
    localize_row,
)
from pom_resa_full.f08_correction import f09_may_treat_f_as_active, fallback_config_path
from pom_resa_full.f10_runner import (
    F10_ENTRY_CUMULATIVE_USD,
    F10_RECONCILIATION_USD,
    FORBIDDEN_WEIGHTS,
    apply_f10_entry_reconciliation,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.resource_ledger import ENTRY_KIND_ACCOUNTING, ResourceLedger


def test_phase_lifecycle_yaml_loads_f08_fallback_architecture() -> None:
    cfg = load_phase_lifecycle_config(
        repo_root() / "configs" / "resa_full" / "phase_lifecycle.yaml"
    )
    assert cfg.chassis.work_package == "F10"
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.enable_S is True
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_joint_arbitration is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.freeze_S is True
    assert cfg.chassis.reader.p_sep_enabled is False
    assert cfg.handoff.selected_policy == "always_use_e"
    assert cfg.handoff.selected_capacity_policy == "recency"
    assert cfg.handoff.f_earned is False
    assert cfg.handoff.r_earned is False
    assert cfg.retention_operator.kind == "recency"
    assert cfg.retention_operator.capacity_slots == 32
    assert cfg.f08_fallback_checkpoint.endswith("F08_fallback_E_Cpsi_S_v1")


def test_f10_does_not_treat_f_or_learned_r_as_active() -> None:
    assert f09_may_treat_f_as_active() is False
    inherited = load_f08_fallback_config(fallback_config_path())
    assert inherited.handoff.f_earned is False
    assert inherited.handoff.f_active is False
    assert inherited.chassis.flags.enable_F is False
    assert "r_selective_use.safetensors" in FORBIDDEN_WEIGHTS
    assert "r_stateless.safetensors" in FORBIDDEN_WEIGHTS or any(
        "stateless" in name or name.startswith("r_") for name in FORBIDDEN_WEIGHTS
    )


def test_best_vs_simple_registered_before_holdout() -> None:
    assert PROSPECTIVE_BEST_CONFIG["name"] == "F08_fallback_E_Cpsi_S_v1"
    assert PROSPECTIVE_BEST_SIMPLE_CONFIG["same_checkpoint_ablation"] is True
    assert PROSPECTIVE_BEST_SIMPLE_CONFIG["components_that_differ"] == [
        "Cpsi: learned_boundary vs FixedRawCommit"
    ]
    assert "R" in PROSPECTIVE_BEST_CONFIG["inactive_not_counted_as_complexity"]
    assert "F" in PROSPECTIVE_BEST_CONFIG["inactive_not_counted_as_complexity"]


def test_governance_failure_localizes_to_unresolved_blocker() -> None:
    payload = {
        "oracle_canary": {"passed": True},
        "one_shot": {"passed": True},
        "key_geometry": {"geometry_failure": True},
        "revision": {
            "cpsi_retains_benefit": True,
            "unrelated_accuracy": 1.0,
        },
        "context_state": {"squal": "SQUAL_PASS"},
        "governance": {
            "always_use_e": {"ordinary": 1.0, "trap": 0.0},
            "force_no_memory": {"trap": 1.0},
            "force_memory": {"ordinary": 1.0},
        },
        "admission_retention": {"recency": {"utility": 0.5}},
        "governance_unresolved": True,
    }
    loc = localize_from_results(payload)
    deps = [r["first_failing_dependency"] for r in loc["localizations"]]
    assert "selective memory-use governance unresolved" in deps
    assert loc["release_candidate_blocker"] is True
    assert loc["historical_f06_c01_unchanged"] is True
    assert loc["critical_unlocalized"] is False
    with pytest.raises(InvalidConfigError, match="unknown"):
        localize_row(
            observed_failure="mystery",
            first_failing_dependency="unknown",
            supporting_control="none",
            blocks_current_scope=False,
            blocks_release_candidate=False,
            blocks_stronger_pom=False,
        )


def test_f10_does_not_claim_acquisition() -> None:
    cfg = load_phase_lifecycle_config(
        repo_root() / "configs" / "resa_full" / "phase_lifecycle.yaml"
    )
    assert cfg.chassis.work_package == "F10"
    from pom_resa_full.eval.acquisition import REGISTERED_ACQUISITION_CLAIMS

    assert REGISTERED_ACQUISITION_CLAIMS["exploratory"] is True


def test_f10_reconciliation_does_not_add_accelerator_hours(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    hours_before = ledger.state.cumulative_accelerator_hours
    apply_f10_entry_reconciliation(ledger)
    assert ledger.state.cumulative_rental_usd == pytest.approx(F10_RECONCILIATION_USD)
    assert ledger.state.cumulative_accelerator_hours == hours_before
    kinds = [e["entry_kind"] for e in ledger.state.entries if e["work_package"] == "F10"]
    assert ENTRY_KIND_ACCOUNTING in kinds
    apply_f10_entry_reconciliation(ledger)
    f10_account = [
        e
        for e in ledger.state.entries
        if e["work_package"] == "F10" and e["entry_kind"] == ENTRY_KIND_ACCOUNTING
    ]
    assert len(f10_account) == 1
    _ = F10_ENTRY_CUMULATIVE_USD
