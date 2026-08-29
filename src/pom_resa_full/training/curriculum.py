"""F03 nonce-binding curriculum. Every persistence episode includes a hard boundary."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pom_resa_full.config import CurriculumSpec
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.holdout import derive_holdout_seed


@dataclass(frozen=True)
class BindingEvent:
    cue_token: int
    answer_token: int
    cue_repeat: int = 1
    role: str = "target"


@dataclass(frozen=True)
class PersistenceEpisode:
    bindings: tuple[BindingEvent, ...]
    probes: tuple[BindingEvent, ...]
    delay_steps: int
    variant: str
    n_bindings: int
    seed: int
    partition: str
    updates: tuple[BindingEvent, ...] = ()
    delay_after_update: int = 0
    unrelated_probes: tuple[BindingEvent, ...] = ()


def _token_pair(
    index: int, *, cue_start: int, answer_start: int, vocab_size: int
) -> tuple[int, int]:
    cue = cue_start + index
    answer = answer_start + index
    if cue >= vocab_size or answer >= vocab_size:
        raise InvalidConfigError(
            f"nonce token {cue}/{answer} exceeds vocab_size {vocab_size}; shrink curriculum"
        )
    if cue == answer:
        raise InvalidConfigError("cue and answer tokens must differ")
    return cue, answer


def make_bindings(
    n: int,
    *,
    cue_start: int,
    answer_start: int,
    vocab_size: int,
    offset: int = 0,
    cue_repeat: int = 1,
    role: str = "target",
) -> tuple[BindingEvent, ...]:
    items: list[BindingEvent] = []
    for i in range(n):
        cue, answer = _token_pair(
            offset + i, cue_start=cue_start, answer_start=answer_start, vocab_size=vocab_size
        )
        items.append(
            BindingEvent(cue_token=cue, answer_token=answer, cue_repeat=cue_repeat, role=role)
        )
    return tuple(items)


def cue_ids(event: BindingEvent) -> torch.Tensor:
    tokens = [event.cue_token] * max(1, event.cue_repeat)
    return torch.tensor([tokens], dtype=torch.long)


def similar_key_bindings(
    base: tuple[BindingEvent, ...], *, vocab_size: int
) -> tuple[BindingEvent, ...]:
    """Adjacent cue ids as similar-key interferers; answers stay disjoint."""
    extra: list[BindingEvent] = []
    used_cues = {b.cue_token for b in base}
    used_answers = {b.answer_token for b in base}
    for binding in base:
        neighbor = binding.cue_token + 1
        if neighbor in used_cues or neighbor >= vocab_size:
            neighbor = binding.cue_token - 1
        if neighbor < 0 or neighbor in used_cues:
            continue
        answer = binding.answer_token + 64
        if answer >= vocab_size or answer in used_answers:
            answer = binding.answer_token - 64
        if answer < 0 or answer in used_answers or answer == neighbor:
            continue
        extra.append(
            BindingEvent(cue_token=neighbor, answer_token=answer, cue_repeat=1, role="similar_key")
        )
        used_cues.add(neighbor)
        used_answers.add(answer)
    return tuple(extra)


def build_episode(
    n_bindings: int,
    spec: CurriculumSpec,
    *,
    vocab_size: int,
    seed: int,
    variant: str,
    partition: str,
    offset: int = 0,
) -> PersistenceEpisode:
    cue_start = spec.cue_token_start if partition == "dev" else spec.holdout_cue_token_start
    answer_start = (
        spec.answer_token_start if partition == "dev" else spec.holdout_answer_token_start
    )
    targets = make_bindings(
        n_bindings,
        cue_start=cue_start,
        answer_start=answer_start,
        vocab_size=vocab_size,
        offset=offset,
        cue_repeat=2 if variant == "partial_cue" else 1,
    )
    writes: list[BindingEvent] = list(targets)
    probes: list[BindingEvent] = [
        BindingEvent(
            cue_token=b.cue_token,
            answer_token=b.answer_token,
            cue_repeat=1 if variant == "partial_cue" else b.cue_repeat,
            role="target",
        )
        for b in targets
    ]
    delay = spec.delay_steps if variant == "delayed_probe" else 0
    if variant == "distractor":
        distractors = make_bindings(
            spec.n_distractors,
            cue_start=cue_start,
            answer_start=answer_start,
            vocab_size=vocab_size,
            offset=offset + n_bindings + 8,
            role="distractor",
        )
        writes.extend(distractors)
    if variant == "similar_key":
        writes.extend(similar_key_bindings(targets, vocab_size=vocab_size))
    return PersistenceEpisode(
        bindings=tuple(writes),
        probes=tuple(probes),
        delay_steps=delay,
        variant=variant,
        n_bindings=n_bindings,
        seed=seed,
        partition=partition,
        updates=(),
        delay_after_update=0,
        unrelated_probes=(),
    )


def iter_dev_episodes(
    spec: CurriculumSpec, *, vocab_size: int, seed: int, episodes_per_load: int
) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    variants = ["plain"]
    if spec.include_distractors:
        variants.append("distractor")
    if spec.include_partial_cues:
        variants.append("partial_cue")
    if spec.include_delayed_probes:
        variants.append("delayed_probe")
    if spec.include_similar_key:
        variants.append("similar_key")
    ep_i = 0
    for n in spec.n_bindings:
        for k in range(episodes_per_load):
            variant = variants[k % len(variants)]
            episodes.append(
                build_episode(
                    n,
                    spec,
                    vocab_size=vocab_size,
                    seed=seed + ep_i,
                    variant=variant,
                    partition="dev",
                    offset=k * max(spec.n_bindings),
                )
            )
            ep_i += 1
    return episodes


def iter_holdout_episodes(
    spec: CurriculumSpec, *, vocab_size: int, n_per_load: int = 2
) -> list[PersistenceEpisode]:
    """Engineering-holdout episodes from committed namespace seeds. Not for tuning."""
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    for n in spec.n_bindings:
        for _k in range(n_per_load):
            digest = derive_holdout_seed(ep_i)
            max_n = max(spec.n_bindings)
            cue_room = max(1, vocab_size - spec.holdout_cue_token_start - max_n)
            ans_room = max(1, vocab_size - spec.holdout_answer_token_start - max_n)
            offset = int(digest[:8], 16) % max(1, min(cue_room, ans_room))
            episodes.append(
                build_episode(
                    n,
                    spec,
                    vocab_size=vocab_size,
                    seed=int(digest[8:16], 16),
                    variant="plain",
                    partition="engineering_holdout",
                    offset=offset,
                )
            )
            ep_i += 1
    return episodes


def _corrected_answer(token: int, *, offset: int, vocab_size: int) -> int:
    answer = token + offset
    if answer >= vocab_size:
        answer = token - offset
    if answer < 0 or answer == token:
        raise InvalidConfigError("correction answer collided with original or left vocab")
    return answer


def build_revision_episode(
    n_bindings: int,
    spec: CurriculumSpec,
    *,
    vocab_size: int,
    seed: int,
    variant: str,
    partition: str,
    offset: int = 0,
) -> PersistenceEpisode:
    """Revision/conflict/exception/delayed-correction/partial-cue-update episode.

    Every persistence write is followed by a logical hard boundary in the runner.
    """
    cue_start = spec.cue_token_start if partition == "dev" else spec.holdout_cue_token_start
    answer_start = (
        spec.answer_token_start if partition == "dev" else spec.holdout_answer_token_start
    )
    n_revise = max(1, n_bindings)
    cue_repeat = 2 if variant == "partial_cue_update" else 1
    targets = make_bindings(
        n_revise,
        cue_start=cue_start,
        answer_start=answer_start,
        vocab_size=vocab_size,
        offset=offset,
        cue_repeat=cue_repeat,
        role="target",
    )
    unrelated = make_bindings(
        spec.n_unrelated,
        cue_start=cue_start,
        answer_start=answer_start,
        vocab_size=vocab_size,
        offset=offset + n_revise,
        role="unrelated",
    )
    unrelated_probes = tuple(
        BindingEvent(
            cue_token=b.cue_token, answer_token=b.answer_token, cue_repeat=1, role="unrelated"
        )
        for b in unrelated
    )
    if variant == "exception":
        exceptions = make_bindings(
            n_revise,
            cue_start=cue_start,
            answer_start=answer_start,
            vocab_size=vocab_size,
            offset=offset + n_revise + spec.n_unrelated,
            role="exception",
        )
        writes = list(targets) + list(unrelated) + list(exceptions)
        exception_probes = [
            BindingEvent(
                cue_token=b.cue_token, answer_token=b.answer_token, cue_repeat=1, role=b.role
            )
            for b in (*targets, *exceptions)
        ]
        return PersistenceEpisode(
            bindings=tuple(writes),
            probes=tuple(exception_probes),
            delay_steps=0,
            variant=variant,
            n_bindings=n_revise,
            seed=seed,
            partition=partition,
            updates=(),
            delay_after_update=0,
            unrelated_probes=unrelated_probes,
        )
    if variant not in {"revision", "conflict", "delayed_correction", "partial_cue_update"}:
        raise InvalidConfigError(f"unknown revision variant {variant!r}")
    extra_writes: list[BindingEvent] = []
    extra_unrelated: list[BindingEvent] = []
    if variant == "conflict":
        extras = similar_key_bindings(targets, vocab_size=vocab_size)
        extra_writes = list(extras)
        extra_unrelated = [
            BindingEvent(
                cue_token=b.cue_token, answer_token=b.answer_token, cue_repeat=1, role="unrelated"
            )
            for b in extras
        ]
    updates: list[BindingEvent] = []
    probes: list[BindingEvent] = []
    delay = spec.delay_steps if variant == "delayed_correction" else 0
    for binding in targets:
        new_answer = _corrected_answer(
            binding.answer_token, offset=spec.correction_answer_offset, vocab_size=vocab_size
        )
        updates.append(
            BindingEvent(
                cue_token=binding.cue_token,
                answer_token=new_answer,
                cue_repeat=1 if variant == "partial_cue_update" else binding.cue_repeat,
                role="revision",
            )
        )
        probes.append(
            BindingEvent(
                cue_token=binding.cue_token,
                answer_token=new_answer,
                cue_repeat=1,
                role="revision",
            )
        )
    return PersistenceEpisode(
        bindings=tuple(list(targets) + list(unrelated) + extra_writes),
        probes=tuple(probes),
        delay_steps=delay,
        variant=variant,
        n_bindings=n_revise,
        seed=seed,
        partition=partition,
        updates=tuple(updates),
        delay_after_update=delay,
        unrelated_probes=tuple(list(unrelated_probes) + extra_unrelated),
    )


def revision_variants(spec: CurriculumSpec) -> list[str]:
    variants: list[str] = []
    if spec.include_revision:
        variants.append("revision")
    if spec.include_conflict:
        variants.append("conflict")
    if spec.include_exception:
        variants.append("exception")
    if spec.include_delayed_correction:
        variants.append("delayed_correction")
    if spec.include_partial_cue_update:
        variants.append("partial_cue_update")
    if not variants:
        raise InvalidConfigError("F04 curriculum requires at least one revision variant")
    return variants


def iter_revision_dev_episodes(
    spec: CurriculumSpec, *, vocab_size: int, seed: int, episodes_per_load: int
) -> list[PersistenceEpisode]:
    variants = revision_variants(spec)
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    loads = spec.revision_n_bindings or spec.n_bindings
    max_n = max(loads)
    for n in loads:
        for k in range(episodes_per_load):
            variant = variants[k % len(variants)]
            episodes.append(
                build_revision_episode(
                    n,
                    spec,
                    vocab_size=vocab_size,
                    seed=seed + ep_i,
                    variant=variant,
                    partition="dev",
                    offset=k * (max_n + spec.n_unrelated + max_n + 4),
                )
            )
            ep_i += 1
    return episodes


def iter_revision_holdout_episodes(
    spec: CurriculumSpec, *, vocab_size: int, n_per_variant: int = 1
) -> list[PersistenceEpisode]:
    variants = revision_variants(spec)
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    loads = spec.revision_n_bindings or spec.n_bindings
    max_n = max(loads)
    for n in loads:
        for variant in variants:
            for _k in range(n_per_variant):
                digest = derive_holdout_seed(10_000 + ep_i)
                span = max_n + spec.n_unrelated + max_n + 4
                cue_room = max(1, vocab_size - spec.holdout_cue_token_start - span)
                ans_room = max(1, vocab_size - spec.holdout_answer_token_start - span)
                offset = int(digest[:8], 16) % max(1, min(cue_room, ans_room))
                episodes.append(
                    build_revision_episode(
                        n,
                        spec,
                        vocab_size=vocab_size,
                        seed=int(digest[8:16], 16),
                        variant=variant,
                        partition="engineering_holdout",
                        offset=offset,
                    )
                )
                ep_i += 1
    return episodes


def assert_dev_holdout_disjoint(
    dev: list[PersistenceEpisode], holdout: list[PersistenceEpisode]
) -> None:
    def _cues(episodes: list[PersistenceEpisode]) -> set[int]:
        tokens: set[int] = set()
        for ep in episodes:
            for group in (ep.bindings, ep.updates, ep.probes, ep.unrelated_probes):
                tokens.update(b.cue_token for b in group)
        return tokens

    overlap = _cues(dev).intersection(_cues(holdout))
    if overlap:
        raise InvalidConfigError(f"dev/holdout cue overlap: {sorted(overlap)[:8]}")
