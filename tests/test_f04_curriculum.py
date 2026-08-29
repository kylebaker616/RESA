from __future__ import annotations

from pom_resa_full.config import CurriculumSpec, load_phase_c_config
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import (
    assert_dev_holdout_disjoint,
    iter_revision_dev_episodes,
    iter_revision_holdout_episodes,
    revision_variants,
)


def test_revision_variants_match_phase_c() -> None:
    cfg = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    variants = revision_variants(cfg.curriculum)
    assert variants == [
        "revision",
        "conflict",
        "exception",
        "delayed_correction",
        "partial_cue_update",
    ]


def test_revision_episodes_have_updates_and_hard_delay() -> None:
    spec = CurriculumSpec(
        n_bindings=(2,),
        revision_n_bindings=(2,),
        include_revision=True,
        include_conflict=False,
        include_exception=False,
        include_delayed_correction=True,
        include_partial_cue_update=False,
        n_unrelated=1,
        delay_steps=3,
        cue_token_start=8,
        answer_token_start=24,
        holdout_cue_token_start=40,
        holdout_answer_token_start=48,
        include_distractors=False,
        include_partial_cues=False,
        include_delayed_probes=False,
        include_similar_key=False,
    )
    dev = iter_revision_dev_episodes(spec, vocab_size=64, seed=0, episodes_per_load=2)
    delayed = [ep for ep in dev if ep.variant == "delayed_correction"]
    revised = [ep for ep in dev if ep.variant == "revision"]
    assert delayed
    assert delayed[0].delay_steps == 3
    assert delayed[0].updates
    assert revised
    assert revised[0].updates
    assert {b.role for b in revised[0].updates} == {"revision"}
    orig = {b.cue_token: b.answer_token for b in revised[0].bindings if b.role == "target"}
    for upd, probe in zip(revised[0].updates, revised[0].probes, strict=True):
        assert upd.answer_token == probe.answer_token
        assert orig[upd.cue_token] != upd.answer_token


def test_revision_dev_holdout_disjoint() -> None:
    spec = CurriculumSpec(
        n_bindings=(1, 2),
        revision_n_bindings=(1, 2),
        include_revision=True,
        include_conflict=True,
        include_exception=True,
        include_delayed_correction=True,
        include_partial_cue_update=True,
        n_unrelated=1,
        cue_token_start=8,
        answer_token_start=24,
        holdout_cue_token_start=40,
        holdout_answer_token_start=48,
        include_distractors=False,
        include_partial_cues=False,
        include_delayed_probes=False,
        include_similar_key=False,
    )
    dev = iter_revision_dev_episodes(spec, vocab_size=64, seed=0, episodes_per_load=1)
    hold = iter_revision_holdout_episodes(spec, vocab_size=64, n_per_variant=1)
    assert_dev_holdout_disjoint(dev, hold)
    assert all(ep.partition == "dev" for ep in dev)
    assert all(ep.partition == "engineering_holdout" for ep in hold)
