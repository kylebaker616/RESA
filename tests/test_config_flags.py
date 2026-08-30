from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pom_resa_full.config import (
    FeatureFlags,
    load_chassis_config,
    parse_flags,
    validate_flag_consistency,
    validate_flags,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.paths import repo_root


def _flags(**overrides: bool) -> dict[str, bool]:
    base = {
        "enable_E": False,
        "enable_Cpsi": False,
        "enable_S": False,
        "enable_context_gate": False,
        "enable_trust_gate": False,
        "enable_admission": False,
        "enable_retention": False,
        "enable_F": False,
        "enable_joint_arbitration": False,
        "force_no_memory": False,
        "freeze_E_writes": False,
        "freeze_S": False,
        "freeze_F": False,
        "restore_pre_event_state": False,
    }
    base.update(overrides)
    return base


def test_default_chassis_yaml_loads_with_all_capabilities_off() -> None:
    cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    assert cfg.flags.enable_E is False
    assert cfg.flags.enable_F is False
    assert cfg.backbone.frozen is True
    assert cfg.backbone.scientific_use_cache is False
    assert cfg.restore_tolerance.logits_max_abs == 1.0e-5
    assert cfg.external_archive_enabled is False


def test_unknown_flag_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="unknown flags"):
        parse_flags({"enable_telepathy": True})


def test_cpsi_without_e_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="enable_Cpsi requires enable_E"):
        parse_flags(_flags(enable_Cpsi=True))


def test_context_gate_without_s_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="enable_context_gate requires enable_S"):
        parse_flags(_flags(enable_context_gate=True))


def test_s_without_e_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="enable_S requires enable_E"):
        parse_flags(_flags(enable_S=True))


def test_trust_gate_without_memory_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="enable_trust_gate requires"):
        parse_flags(_flags(enable_trust_gate=True))


def test_admission_without_e_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="enable_admission requires enable_E"):
        parse_flags(_flags(enable_admission=True))


def test_joint_arbitration_requires_e_and_f() -> None:
    with pytest.raises(InvalidConfigError, match="enable_joint_arbitration"):
        parse_flags(_flags(enable_joint_arbitration=True, enable_E=True, enable_admission=True))


def test_freeze_flags_require_parent_module() -> None:
    with pytest.raises(InvalidConfigError, match="freeze_E_writes"):
        parse_flags(_flags(freeze_E_writes=True))
    with pytest.raises(InvalidConfigError, match="freeze_S"):
        parse_flags(_flags(freeze_S=True))
    with pytest.raises(InvalidConfigError, match="freeze_F"):
        parse_flags(_flags(freeze_F=True))


def test_enable_e_requires_admission() -> None:
    with pytest.raises(InvalidConfigError, match="enable_E requires enable_admission"):
        parse_flags(_flags(enable_E=True))


def test_enable_e_and_admission_allowed() -> None:
    flags = parse_flags(_flags(enable_E=True, enable_admission=True))
    assert flags.enable_E is True
    assert flags.enable_admission is True


def test_enable_cpsi_allowed_with_e() -> None:
    flags = parse_flags(_flags(enable_E=True, enable_admission=True, enable_Cpsi=True))
    assert flags.enable_Cpsi is True
    assert flags.enable_E is True


def test_enable_s_allowed_with_e() -> None:
    flags = parse_flags(_flags(enable_E=True, enable_admission=True, enable_S=True))
    assert flags.enable_S is True
    assert flags.enable_E is True


def test_enable_retention_allowed_with_e() -> None:
    flags = parse_flags(_flags(enable_E=True, enable_admission=True, enable_retention=True))
    assert flags.enable_retention is True


def test_enable_trust_gate_allowed_with_e() -> None:
    flags = parse_flags(_flags(enable_E=True, enable_admission=True, enable_trust_gate=True))
    assert flags.enable_trust_gate is True


def test_enable_context_gate_allowed_with_s() -> None:
    flags = parse_flags(
        _flags(enable_E=True, enable_admission=True, enable_S=True, enable_context_gate=True)
    )
    assert flags.enable_context_gate is True


def test_enable_f_allowed_without_e() -> None:
    flags = parse_flags(_flags(enable_F=True))
    assert flags.enable_F is True
    assert flags.enable_E is False


def test_enable_e_and_f_without_joint_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="enable_joint_arbitration"):
        parse_flags(_flags(enable_E=True, enable_admission=True, enable_F=True))


def test_force_no_memory_is_legal_on_noop_chassis() -> None:
    flags = parse_flags(_flags(force_no_memory=True))
    validate_flags(flags)
    assert flags.force_no_memory is True


def test_force_no_memory_plus_joint_arbitration_accepted_when_e_and_f_valid() -> None:
    flags = FeatureFlags(
        enable_E=True,
        enable_F=True,
        enable_admission=True,
        enable_joint_arbitration=True,
        force_no_memory=True,
    )
    validate_flag_consistency(flags)


def test_joint_without_e_and_f_still_rejected_with_force_no_memory() -> None:
    with pytest.raises(
        InvalidConfigError, match="enable_joint_arbitration requires enable_E and enable_F"
    ):
        parse_flags(_flags(force_no_memory=True, enable_joint_arbitration=True))


def test_unknown_top_level_key_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    raw = yaml.safe_load(
        (repo_root() / "configs" / "resa_full" / "chassis.yaml").read_text(encoding="utf-8")
    )
    raw["telepathy"] = True
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="unknown chassis"):
        load_chassis_config(path)


def test_external_archive_cannot_be_enabled(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    raw = yaml.safe_load(
        (repo_root() / "configs" / "resa_full" / "chassis.yaml").read_text(encoding="utf-8")
    )
    raw["external_archive"] = {"enabled": True}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="external archive"):
        load_chassis_config(path)
