from __future__ import annotations

from pom_resa_full.config import load_phase_retention_config
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import (
    RETENTION_EVENT_KINDS,
    assert_retention_dev_holdout_disjoint,
    iter_retention_dev_episodes,
    iter_retention_holdout_episodes,
)


def test_retention_mixture_is_complete() -> None:
    cfg = load_phase_retention_config(
        repo_root() / "configs" / "resa_full" / "phase_retention.yaml"
    )
    spec = cfg.retention_curriculum
    assert_retention_dev_holdout_disjoint(spec, vocab_size=cfg.chassis.backbone.vocab_size)
    dev = iter_retention_dev_episodes(spec, vocab_size=30000, seed=0)
    hold = iter_retention_holdout_episodes(spec, vocab_size=30000)
    assert len(dev) == spec.n_dev
    assert len(hold) == spec.n_holdout
    assert {ep.partition for ep in hold} == {"engineering_holdout"}
    kinds = {event.event_kind for ep in dev for event in ep.events}
    assert set(RETENTION_EVENT_KINDS) <= kinds
    for episode in [*dev, *hold]:
        assert any(event.event_kind == "delayed_important" for event in episode.events)
        assert any(event.later_probe for event in episode.events)
        probes = {event.cue_token for event in episode.probes}
        delayed = next(event for event in episode.events if event.event_kind == "delayed_important")
        assert delayed.cue_token in probes
        noise = [event for event in episode.events if event.event_kind == "surprising_noise"]
        assert noise
        assert all(not event.later_probe for event in noise)


def test_later_probe_is_not_an_admission_field() -> None:
    from pom_resa_full.memory.admission import ADMISSION_FEATURE_NAMES, FORBIDDEN_ADMISSION_FEATURES

    assert "later_probe" in FORBIDDEN_ADMISSION_FEATURES
    assert "later_probe" not in ADMISSION_FEATURE_NAMES
    assert "event_kind" not in ADMISSION_FEATURE_NAMES
    assert "answer_token" not in ADMISSION_FEATURE_NAMES
    assert "cue_token" not in ADMISSION_FEATURE_NAMES
