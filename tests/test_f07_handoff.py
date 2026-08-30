from __future__ import annotations

from pom_resa_full.config import load_f06_fallback_config, load_phase_retention_config
from pom_resa_full.f06_correction import fallback_checkpoint_dir, fallback_config_path
from pom_resa_full.f07_runner import F06_FALLBACK_HANDOFF_SHA256
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file


def test_f07_inherits_f06_fallback_handoff_and_checkpoint() -> None:
    cfg = load_phase_retention_config(
        repo_root() / "configs" / "resa_full" / "phase_retention.yaml"
    )
    fallback = load_f06_fallback_config(fallback_config_path())
    assert sha256_file(fallback_config_path()) == F06_FALLBACK_HANDOFF_SHA256
    assert cfg.f06_fallback_checkpoint == "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1"
    assert fallback_checkpoint_dir().is_dir()
    assert cfg.handoff.kind == "f06_fallback"
    assert cfg.handoff.selected_policy == "always_use_e"
    assert cfg.handoff.r_earned is False
    assert cfg.handoff.r_active is False
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_retention is True
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert fallback.handoff.selected_policy == "always_use_e"
    assert fallback.phase.chassis.flags.enable_trust_gate is False
    assert fallback.phase.chassis.flags.enable_retention is False
    assert cfg.chassis.backbone.model_id == fallback.phase.chassis.backbone.model_id
    assert cfg.chassis.episodic.n_slots == fallback.phase.chassis.episodic.n_slots
    assert cfg.retention_operator.capacity_slots < cfg.chassis.episodic.n_slots
    assert cfg.chassis.work_package == "F07"
