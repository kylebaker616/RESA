from __future__ import annotations

import pytest

from pom_resa_full.config import CurriculumSpec
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.training.curriculum import (
    assert_dev_holdout_disjoint,
    iter_dev_episodes,
    iter_holdout_episodes,
)


def test_dev_holdout_cues_are_disjoint() -> None:
    spec = CurriculumSpec(
        n_bindings=(1, 2, 4),
        cue_token_start=8,
        answer_token_start=24,
        holdout_cue_token_start=40,
        holdout_answer_token_start=48,
        include_distractors=False,
        include_partial_cues=False,
        include_delayed_probes=False,
        include_similar_key=False,
    )
    dev = iter_dev_episodes(spec, vocab_size=64, seed=0, episodes_per_load=1)
    hold = iter_holdout_episodes(spec, vocab_size=64, n_per_load=1)
    assert_dev_holdout_disjoint(dev, hold)
    assert all(ep.partition == "dev" for ep in dev)
    assert all(ep.partition == "engineering_holdout" for ep in hold)
    assert {ep.n_bindings for ep in dev} == {1, 2, 4}


def test_hard_boundary_is_on_every_episode() -> None:
    spec = CurriculumSpec(
        n_bindings=(2,),
        include_delayed_probes=True,
        include_distractors=False,
        include_partial_cues=False,
        include_similar_key=False,
        delay_steps=3,
        cue_token_start=8,
        answer_token_start=24,
        holdout_cue_token_start=40,
        holdout_answer_token_start=48,
    )
    dev = iter_dev_episodes(spec, vocab_size=64, seed=1, episodes_per_load=2)
    delayed = [ep for ep in dev if ep.variant == "delayed_probe"]
    assert delayed
    assert delayed[0].delay_steps == 3


def test_tokens_fail_closed_when_exceeding_vocab() -> None:
    spec = CurriculumSpec(n_bindings=(8,), cue_token_start=60, answer_token_start=61)
    with pytest.raises(InvalidConfigError, match="exceeds vocab_size"):
        iter_dev_episodes(spec, vocab_size=64, seed=0, episodes_per_load=1)
