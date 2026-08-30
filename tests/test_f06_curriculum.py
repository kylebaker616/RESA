from __future__ import annotations

from pom_resa_full.config import load_phase_g_config
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import (
    GOVERNANCE_VARIANTS,
    assert_governance_dev_holdout_disjoint,
    iter_governance_dev_episodes,
    iter_governance_holdout_episodes,
)


def test_governance_variants_are_complete() -> None:
    assert GOVERNANCE_VARIANTS == (
        "ordinary",
        "trap",
        "irrelevant",
        "stale",
        "conflict",
    )


def test_phase_g_curriculum_matches_yaml() -> None:
    cfg = load_phase_g_config(repo_root() / "configs" / "resa_full" / "phase_governance.yaml")
    spec = cfg.governance_curriculum
    assert_governance_dev_holdout_disjoint(spec, vocab_size=cfg.chassis.backbone.vocab_size)
    assert spec.schema_a_marker == 11000
    assert spec.schema_b_marker == 11100
    assert spec.stale_strength == 0.05
    dev = iter_governance_dev_episodes(spec, vocab_size=30000, seed=0)
    hold = iter_governance_holdout_episodes(spec, vocab_size=30000)
    assert len(dev) == spec.n_per_variant * len(GOVERNANCE_VARIANTS)
    assert len(hold) == spec.holdout_per_variant * len(GOVERNANCE_VARIANTS)
    assert {ep.partition for ep in hold} == {"engineering_holdout"}
