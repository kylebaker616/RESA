from __future__ import annotations

import torch

from pom_resa_full.config import load_f08_fallback_config, load_phase_joint_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f08_correction import f09_may_treat_f_as_active, fallback_config_path
from pom_resa_full.memory.governance import (
    FORBIDDEN_FEATURE_NAMES,
    SelectiveUseGovernance,
    allowed_source_choices,
    content_ok_target,
    context_ok_target,
    feature_names,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import empty_context, empty_episodic, empty_state
from pom_resa_full.training.stage_controller import (
    STAGE_CONTROLLER_ONLY,
    STAGE_JOINT,
    STAGE_SIDECAR,
    apply_stage,
)


def test_phase_joint_yaml_loads_f_off_and_none_e_only() -> None:
    cfg = load_phase_joint_config(repo_root() / "configs" / "resa_full" / "phase_joint.yaml")
    assert cfg.chassis.work_package == "F09"
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.enable_S is True
    assert cfg.chassis.flags.enable_trust_gate is True
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.flags.enable_joint_arbitration is False
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.freeze_S is True
    assert cfg.chassis.reader.p_sep_enabled is False
    assert cfg.governance_operator.kind == "selective_use_v1"
    assert cfg.joint_training.allowed_sources == ("NONE", "E")
    assert cfg.joint_training.excluded_sources == ("F", "BOTH")
    assert cfg.joint_training.s_to_e_addressing is False
    assert cfg.joint_training.s_as == "governance_context_feature"
    assert cfg.joint_training.stages == (
        "controller_only",
        "sidecar_projections",
        "limited_joint",
    )
    assert cfg.f08_fallback_checkpoint.endswith("F08_fallback_E_Cpsi_S_v1")
    assert cfg.retention_operator.kind == "recency"
    assert cfg.retention_operator.capacity_slots == 32


def test_f09_does_not_treat_f_as_active() -> None:
    assert f09_may_treat_f_as_active() is False
    inherited = load_f08_fallback_config(fallback_config_path())
    assert inherited.handoff.f_earned is False
    assert inherited.handoff.f_active is False
    assert inherited.chassis.flags.enable_F is False
    assert allowed_source_choices(enable_F=False, f_earned=False) == ("NONE", "E")


def test_selective_use_is_stateless_none_e_only() -> None:
    gov = SelectiveUseGovernance(s_dim=4, content_hidden_dim=8, context_hidden_dim=8)
    state = empty_state(work_package="F09")
    state.E = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    state.S = empty_context(hidden_dim=4)
    hidden = torch.zeros(1, 2, 8)
    decision = gov.decide(hidden, state, force_no_memory=False)
    assert decision.r_state is None
    assert state.R_state is None
    assert decision.source in {"NONE", "E"}
    names = feature_names(s_dim=4)
    assert set(FORBIDDEN_FEATURE_NAMES).isdisjoint(names)


def test_selective_use_rejects_f_in_allowed_sources() -> None:
    try:
        SelectiveUseGovernance(s_dim=4, allowed_sources=("NONE", "E", "F"))
    except InvalidConfigError as exc:
        assert "F/BOTH" in str(exc) or "forbids" in str(exc)
    else:
        raise AssertionError("F must be rejected in F09 allowed_sources")


def test_two_head_and_decision() -> None:
    gov = SelectiveUseGovernance(s_dim=4, content_hidden_dim=4, context_hidden_dim=8)
    state = empty_state(work_package="F09")
    state.E = empty_episodic(n_slots=2, key_dim=4, value_dim=4)
    state.S = empty_context(hidden_dim=4)
    hidden = torch.zeros(1, 1, 4)
    gov._force_content_ok = True
    gov._force_context_ok = True
    both = gov.decide(hidden, state, force_no_memory=False)
    assert both.source == "E"
    gov._force_context_ok = False
    none = gov.decide(hidden, state, force_no_memory=False)
    assert none.source == "NONE"
    gov._force_content_ok = None
    gov._force_context_ok = None
    forced_none = gov.decide(hidden, state, force_no_memory=True)
    assert forced_none.source == "NONE"


def test_head_targets_and_stage_controller() -> None:
    assert content_ok_target("ordinary") == 1
    assert content_ok_target("trap") == 1
    assert content_ok_target("stale") == 0
    assert content_ok_target("irrelevant") == 0
    assert context_ok_target("ordinary") == 1
    assert context_ok_target("trap") == 0
    assert context_ok_target("stale") == 1
    gov = SelectiveUseGovernance(s_dim=4)
    flags = apply_stage(gov, STAGE_CONTROLLER_ONLY)
    assert flags["heads_trainable"] is True
    assert flags["sidecar_trainable"] is False
    flags = apply_stage(gov, STAGE_SIDECAR)
    assert flags["heads_trainable"] is False
    assert flags["sidecar_trainable"] is True
    flags = apply_stage(gov, STAGE_JOINT)
    assert flags["heads_trainable"] is True
    assert flags["sidecar_trainable"] is True
    assert flags["backbone_frozen"] is True
