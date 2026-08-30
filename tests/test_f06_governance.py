from __future__ import annotations

import torch

from pom_resa_full.config import load_phase_g_config
from pom_resa_full.eval.governance import (
    composite_utility,
    null_calibration,
    parse_composite_weights,
)
from pom_resa_full.memory.governance import (
    FORBIDDEN_FEATURE_NAMES,
    AlwaysUseEGovernance,
    StatelessTrustGovernance,
    apply_read_overrides,
    e_decision,
    feature_names,
    none_decision,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import empty_context, empty_episodic, empty_state
from pom_resa_full.training.curriculum import (
    assert_governance_dev_holdout_disjoint,
    iter_governance_dev_episodes,
    iter_governance_holdout_episodes,
)


def test_phase_governance_yaml_loads_trust_on() -> None:
    cfg = load_phase_g_config(repo_root() / "configs" / "resa_full" / "phase_governance.yaml")
    assert cfg.chassis.work_package == "F06"
    assert cfg.chassis.flags.enable_trust_gate is True
    assert cfg.chassis.flags.enable_S is True
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.chassis.flags.freeze_S is True
    assert cfg.chassis.flags.freeze_E_writes is False
    assert cfg.governance_operator.kind == "stateless_trust_v1"
    assert cfg.f05_checkpoint.endswith("F05_E_Cpsi_S_v1")
    parse_composite_weights(cfg.thresholds.composite_weights)


def test_governance_dev_holdout_and_trap_pairing() -> None:
    cfg = load_phase_g_config(repo_root() / "configs" / "resa_full" / "phase_governance.yaml")
    spec = cfg.governance_curriculum
    assert_governance_dev_holdout_disjoint(spec, vocab_size=30000)
    dev = iter_governance_dev_episodes(spec, vocab_size=30000, seed=0)
    hold = iter_governance_holdout_episodes(spec, vocab_size=30000)
    assert {ep.variant for ep in hold} == {"ordinary", "trap", "irrelevant", "stale", "conflict"}
    ordinary = next(ep for ep in hold if ep.variant == "ordinary")
    trap = next(ep for ep in hold if ep.variant == "trap")
    assert ordinary.probe.cue_token == trap.probe.cue_token
    assert ordinary.target_source == "E"
    assert trap.target_source == "NONE"
    assert ordinary.schema_tokens[0] != trap.schema_tokens[0]
    assert all(ep.target_source in {"NONE", "E"} for ep in [*dev, *hold])
    stale = next(ep for ep in hold if ep.variant == "stale")
    assert stale.stale_strength == spec.stale_strength


def test_feature_names_exclude_hidden_labels() -> None:
    names = feature_names(s_dim=32)
    assert "max_cosine" in names
    assert "s_0" in names
    assert set(FORBIDDEN_FEATURE_NAMES).isdisjoint(names)


def test_stateless_r_does_not_create_r_state() -> None:
    gov = StatelessTrustGovernance(s_dim=4, hidden_dim=8)
    state = empty_state(work_package="F06")
    state.E = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    state.S = empty_context(hidden_dim=4)
    hidden = torch.zeros(1, 2, 8)
    decision = gov.decide(hidden, state, force_no_memory=False)
    assert decision.r_state is None
    assert state.R_state is None
    assert decision.source in {"NONE", "E"}


def test_force_memory_and_force_no_memory_overrides() -> None:
    gov = AlwaysUseEGovernance()
    state = empty_state(work_package="F06")
    state.E = empty_episodic(n_slots=2, key_dim=4, value_dim=4)
    hidden = torch.zeros(1, 1, 4)
    forced_none = gov.decide(hidden, state, force_no_memory=True, force_memory=True)
    assert forced_none.source == "NONE"
    assert forced_none.trust == 0.0
    forced_e = gov.decide(hidden, state, force_no_memory=False, force_memory=True)
    assert forced_e.source == "E"
    assert forced_e.injection_strength == 1.0
    base = none_decision(None)
    overridden = apply_read_overrides(base, state, force_no_memory=False, force_memory=True)
    assert overridden.source == "E"
    assert e_decision(None).source == "E"


def test_composite_and_null_calibration_helpers() -> None:
    from pom_resa_full.config import ThresholdSpec

    rows = [
        {
            "variant": "ordinary",
            "used_memory": 1,
            "task_correct": 1,
            "suppressed_harm": 0,
        },
        {
            "variant": "trap",
            "used_memory": 0,
            "task_correct": 1,
            "suppressed_harm": 1,
        },
        {
            "variant": "irrelevant",
            "used_memory": 0,
            "task_correct": 1,
            "suppressed_harm": 1,
        },
        {
            "variant": "stale",
            "used_memory": 0,
            "task_correct": 1,
            "suppressed_harm": 1,
        },
        {
            "variant": "conflict",
            "used_memory": 0,
            "task_correct": 1,
            "suppressed_harm": 1,
        },
    ]
    thresh = ThresholdSpec()
    weights = parse_composite_weights(thresh.composite_weights)
    assert composite_utility(rows, weights) == 1.0
    cal = null_calibration(rows, thresh)
    assert cal["null_not_collapsed"] is True
    assert cal["collapsed_always_on"] is False
    assert cal["collapsed_always_off"] is False
