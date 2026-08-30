from __future__ import annotations

from pom_resa_full.config import load_f08_fallback_config, load_phase_causal_config
from pom_resa_full.eval.acquisition import REGISTERED_ACQUISITION_CLAIMS, assert_no_future_probe
from pom_resa_full.eval.causal import REGISTERED_DONOR_CLAIMS
from pom_resa_full.f08_correction import f09_may_treat_f_as_active, fallback_config_path
from pom_resa_full.f10_runner import FORBIDDEN_WEIGHTS
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import iter_acquisition_holdout


def test_phase_causal_yaml_loads_f08_fallback_architecture() -> None:
    cfg = load_phase_causal_config(repo_root() / "configs" / "resa_full" / "phase_causal.yaml")
    assert cfg.chassis.work_package == "F11"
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
    assert cfg.handoff.f_earned is False
    assert cfg.handoff.r_earned is False
    assert cfg.retention_operator.kind == "recency"
    assert cfg.f08_fallback_checkpoint.endswith("F08_fallback_E_Cpsi_S_v1")


def test_f11_does_not_treat_f_or_learned_r_as_active() -> None:
    assert f09_may_treat_f_as_active() is False
    inherited = load_f08_fallback_config(fallback_config_path())
    assert inherited.handoff.f_earned is False
    assert inherited.handoff.f_active is False
    assert "r_selective_use.safetensors" in FORBIDDEN_WEIGHTS
    assert REGISTERED_DONOR_CLAIMS["inactive_classes"] == ["F", "R_state"]
    assert REGISTERED_DONOR_CLAIMS["f_not_claimed"] is True


def test_acquisition_claims_sealed_before_holdout() -> None:
    assert REGISTERED_ACQUISITION_CLAIMS["exploratory"] is True
    assert REGISTERED_ACQUISITION_CLAIMS["predicted_hx_c_interaction"] == (
        "null_under_explicit_answer_writes"
    )
    assert REGISTERED_ACQUISITION_CLAIMS["c_alone_sufficient_for_c_probe"] is True
    assert REGISTERED_ACQUISITION_CLAIMS["hx_c_claim_requires_c_alone_insufficient"] is True
    assert REGISTERED_ACQUISITION_CLAIMS["ordinary_memory_reported_separately"] is True
    assert REGISTERED_ACQUISITION_CLAIMS["write_freeze_removes_new_c_effect"] is True


def test_acquisition_holdout_has_no_future_probes() -> None:
    cfg = load_phase_causal_config(repo_root() / "configs" / "resa_full" / "phase_causal.yaml")
    cases = iter_acquisition_holdout(
        cfg.curriculum, vocab_size=cfg.chassis.backbone.vocab_size, n_cases=4
    )
    assert len(cases) == 4
    assert_no_future_probe(cases)
    assert all(case.common_c.cue_token != case.control_c0.cue_token for case in cases)
    assert all(not case.common_c.later_probe for case in cases)
    cues_a = {e.cue_token for case in cases for e in case.history_a}
    cues_c = {case.common_c.cue_token for case in cases}
    assert cues_a.isdisjoint(cues_c)
