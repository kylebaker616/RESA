from __future__ import annotations

from pom_resa_full.config import ContextCurriculumSpec, load_phase_s_config
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import (
    assert_context_dev_holdout_disjoint,
    iter_context_dev_episodes,
    iter_context_holdout_episodes,
)


def test_context_dev_holdout_pools_disjoint() -> None:
    spec = ContextCurriculumSpec()
    assert_context_dev_holdout_disjoint(spec)
    dev = iter_context_dev_episodes(spec, vocab_size=20000, seed=0)
    hold = iter_context_holdout_episodes(spec, vocab_size=20000)
    assert {ep.partition for ep in dev} == {"dev"}
    assert {ep.partition for ep in hold} == {"engineering_holdout"}
    assert {ep.schema_id for ep in dev} == {0, 1}
    assert {ep.schema_id for ep in hold} == {0, 1}
    assert all(ep.probe_token == spec.ambiguous_probe_token for ep in [*dev, *hold])
    assert all(ep.context_tokens[0] == spec.schema_a_marker for ep in dev if ep.schema_id == 0)
    assert all(ep.context_tokens[0] == spec.schema_b_marker for ep in hold if ep.schema_id == 1)
    dev_ctx = {t for ep in dev for t in ep.context_tokens[1:]}
    hold_ctx = {t for ep in hold for t in ep.context_tokens[1:]}
    assert not dev_ctx.intersection(hold_ctx)


def test_phase_s_context_curriculum_matches_yaml() -> None:
    cfg = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    assert_context_dev_holdout_disjoint(cfg.context_curriculum)
    assert cfg.context_curriculum.ambiguous_probe_token == 13000
    assert cfg.context_curriculum.history_len == 2
