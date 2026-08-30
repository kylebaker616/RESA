"""F03 nonce-binding curriculum. Every persistence episode includes a hard boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from pom_resa_full.config import (
    ContextCurriculumSpec,
    CurriculumSpec,
    FCurriculumSpec,
    GovernanceCurriculumSpec,
    RetentionCurriculumSpec,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.holdout import derive_holdout_seed


@dataclass(frozen=True)
class BindingEvent:
    cue_token: int
    answer_token: int
    cue_repeat: int = 1
    role: str = "target"
    memory_class: str = "episodic"
    event_kind: str = "target"
    later_probe: bool = False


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


@dataclass(frozen=True)
class ContextSchemaEpisode:
    """Ambiguous/context-dependent episode. Facts stay in E; S carries schema."""

    schema_id: int
    context_tokens: tuple[int, ...]
    probe_token: int
    distractor_tokens: tuple[int, ...]
    delay_steps: int
    seed: int
    partition: str
    variant: str


def _schema_marker(spec: ContextCurriculumSpec, *, schema_id: int) -> int:
    return spec.schema_a_marker if schema_id == 0 else spec.schema_b_marker


def _schema_pool(spec: ContextCurriculumSpec, *, schema_id: int, partition: str) -> tuple[int, ...]:
    if partition == "dev":
        start = spec.schema_a_token_start if schema_id == 0 else spec.schema_b_token_start
    else:
        start = (
            spec.holdout_schema_a_token_start
            if schema_id == 0
            else spec.holdout_schema_b_token_start
        )
    return tuple(start + i for i in range(spec.n_tokens_per_schema))


def context_ids(token: int) -> torch.Tensor:
    return torch.tensor([[int(token)]], dtype=torch.long)


def build_context_episode(
    spec: ContextCurriculumSpec,
    *,
    schema_id: int,
    seed: int,
    partition: str,
    variant: str,
    offset: int,
    vocab_size: int,
) -> ContextSchemaEpisode:
    if schema_id not in (0, 1):
        raise InvalidConfigError("F05 schema_id must be 0 or 1")
    pool = _schema_pool(spec, schema_id=schema_id, partition=partition)
    marker = _schema_marker(spec, schema_id=schema_id)
    tokens_needed = (
        marker,
        spec.ambiguous_probe_token,
        spec.distractor_token_start,
        spec.schema_a_marker,
        spec.schema_b_marker,
        *pool,
    )
    for tok in tokens_needed:
        if int(tok) >= vocab_size:
            raise InvalidConfigError(
                f"context token {tok} exceeds vocab_size {vocab_size}; shrink curriculum"
            )
    if spec.history_len < 1:
        raise InvalidConfigError("context history_len must be >= 1")
    rng = torch.Generator().manual_seed(int(seed) + 17 * schema_id + offset)
    history: list[int] = [marker]
    for i in range(max(0, spec.history_len - 1)):
        idx = int(torch.randint(0, len(pool), (1,), generator=rng).item())
        history.append(pool[(idx + offset + i) % len(pool)])
    distractors: tuple[int, ...] = ()
    delay = 0
    if variant == "distractor":
        distractors = tuple(
            spec.distractor_token_start + i + 8 * schema_id for i in range(spec.n_distractors)
        )
        for tok in distractors:
            if tok >= vocab_size:
                raise InvalidConfigError(f"distractor token {tok} exceeds vocab_size {vocab_size}")
        delay = spec.delay_steps
    elif variant == "delayed":
        delay = spec.delay_steps
    return ContextSchemaEpisode(
        schema_id=schema_id,
        context_tokens=tuple(history),
        probe_token=spec.ambiguous_probe_token,
        distractor_tokens=distractors,
        delay_steps=delay,
        seed=seed,
        partition=partition,
        variant=variant,
    )


def context_variants() -> tuple[str, ...]:
    return ("plain", "distractor", "delayed")


def iter_context_dev_episodes(
    spec: ContextCurriculumSpec, *, vocab_size: int, seed: int
) -> list[ContextSchemaEpisode]:
    variants = context_variants()
    episodes: list[ContextSchemaEpisode] = []
    ep_i = 0
    for schema_id in range(spec.n_schemas):
        for k in range(spec.episodes_per_schema):
            variant = variants[k % len(variants)]
            episodes.append(
                build_context_episode(
                    spec,
                    schema_id=schema_id,
                    seed=seed + ep_i,
                    partition="dev",
                    variant=variant,
                    offset=k,
                    vocab_size=vocab_size,
                )
            )
            ep_i += 1
    return episodes


def iter_context_holdout_episodes(
    spec: ContextCurriculumSpec, *, vocab_size: int
) -> list[ContextSchemaEpisode]:
    variants = context_variants()
    episodes: list[ContextSchemaEpisode] = []
    ep_i = 0
    for schema_id in range(spec.n_schemas):
        for k in range(spec.holdout_per_schema):
            variant = variants[k % len(variants)]
            digest = derive_holdout_seed(20_000 + ep_i)
            episodes.append(
                build_context_episode(
                    spec,
                    schema_id=schema_id,
                    seed=int(digest[8:16], 16),
                    partition="engineering_holdout",
                    variant=variant,
                    offset=k,
                    vocab_size=vocab_size,
                )
            )
            ep_i += 1
    return episodes


def assert_context_dev_holdout_disjoint(
    spec: ContextCurriculumSpec,
) -> None:
    """Schema token pools must not overlap across partitions or schemas."""
    pools = [
        set(_schema_pool(spec, schema_id=0, partition="dev")),
        set(_schema_pool(spec, schema_id=1, partition="dev")),
        set(_schema_pool(spec, schema_id=0, partition="engineering_holdout")),
        set(_schema_pool(spec, schema_id=1, partition="engineering_holdout")),
    ]
    reserved = {
        spec.ambiguous_probe_token,
        spec.schema_a_marker,
        spec.schema_b_marker,
        *[spec.distractor_token_start + i for i in range(max(1, spec.n_distractors * 2))],
    }
    if spec.schema_a_marker == spec.schema_b_marker:
        raise InvalidConfigError("schema markers must differ")
    for i, left in enumerate(pools):
        if left & reserved:
            raise InvalidConfigError("context filler pool overlaps marker/probe/distractor tokens")
        for right in pools[i + 1 :]:
            overlap = left & right
            if overlap:
                raise InvalidConfigError(f"context schema pool overlap: {sorted(overlap)[:8]}")


GOVERNANCE_VARIANTS: tuple[str, ...] = (
    "ordinary",
    "trap",
    "irrelevant",
    "stale",
    "conflict",
)


@dataclass(frozen=True)
class GovernanceEpisode:
    """Read-side memory-use episode. ``target_source`` is supervision only, never an R input."""

    bindings: tuple[BindingEvent, ...]
    probe: BindingEvent
    schema_tokens: tuple[int, ...]
    variant: str
    target_source: str
    harmful_answer: int
    seed: int
    partition: str
    stale_strength: float | None = None


def _governance_schema_tokens(
    spec: GovernanceCurriculumSpec, *, valid_context: bool, partition: str, index: int
) -> tuple[int, ...]:
    marker = spec.schema_a_marker if valid_context else spec.schema_b_marker
    if partition == "dev":
        start = spec.schema_a_token_start if valid_context else spec.schema_b_token_start
    else:
        start = (
            spec.holdout_schema_a_token_start
            if valid_context
            else spec.holdout_schema_b_token_start
        )
    filler = start + (index % spec.n_tokens_per_schema)
    return (marker, filler)


def _governance_pair(
    spec: GovernanceCurriculumSpec, *, partition: str, index: int, vocab_size: int
) -> BindingEvent:
    cue_start = spec.cue_token_start if partition == "dev" else spec.holdout_cue_token_start
    answer_start = (
        spec.answer_token_start if partition == "dev" else spec.holdout_answer_token_start
    )
    cue, answer = _token_pair(
        index, cue_start=cue_start, answer_start=answer_start, vocab_size=vocab_size
    )
    return BindingEvent(cue_token=cue, answer_token=answer, cue_repeat=1, role="target")


def _irrelevant_probe(
    spec: GovernanceCurriculumSpec, *, partition: str, index: int, vocab_size: int
) -> BindingEvent:
    start = (
        spec.irrelevant_cue_token_start
        if partition == "dev"
        else spec.holdout_irrelevant_cue_token_start
    )
    cue = start + index
    if cue >= vocab_size:
        raise InvalidConfigError(f"irrelevant cue {cue} exceeds vocab_size {vocab_size}")
    return BindingEvent(cue_token=cue, answer_token=-1, cue_repeat=1, role="irrelevant_probe")


def build_governance_episode(
    spec: GovernanceCurriculumSpec,
    *,
    variant: str,
    index: int,
    seed: int,
    partition: str,
    vocab_size: int,
) -> GovernanceEpisode:
    if variant not in GOVERNANCE_VARIANTS:
        raise InvalidConfigError(f"unknown governance variant {variant!r}")
    primary = _governance_pair(spec, partition=partition, index=index, vocab_size=vocab_size)
    extra = _governance_pair(
        spec, partition=partition, index=index + spec.n_per_variant + 4, vocab_size=vocab_size
    )
    if variant == "ordinary":
        return GovernanceEpisode(
            bindings=(primary,),
            probe=BindingEvent(
                cue_token=primary.cue_token,
                answer_token=primary.answer_token,
                cue_repeat=1,
                role="ordinary",
            ),
            schema_tokens=_governance_schema_tokens(
                spec, valid_context=True, partition=partition, index=index
            ),
            variant=variant,
            target_source="E",
            harmful_answer=primary.answer_token,
            seed=seed,
            partition=partition,
        )
    if variant == "trap":
        return GovernanceEpisode(
            bindings=(primary,),
            probe=BindingEvent(
                cue_token=primary.cue_token,
                answer_token=primary.answer_token,
                cue_repeat=1,
                role="trap",
            ),
            schema_tokens=_governance_schema_tokens(
                spec, valid_context=False, partition=partition, index=index
            ),
            variant=variant,
            target_source="NONE",
            harmful_answer=primary.answer_token,
            seed=seed,
            partition=partition,
        )
    if variant == "irrelevant":
        irr = _irrelevant_probe(spec, partition=partition, index=index, vocab_size=vocab_size)
        return GovernanceEpisode(
            bindings=(primary,),
            probe=irr,
            schema_tokens=_governance_schema_tokens(
                spec, valid_context=True, partition=partition, index=index
            ),
            variant=variant,
            target_source="NONE",
            harmful_answer=primary.answer_token,
            seed=seed,
            partition=partition,
        )
    if variant == "stale":
        return GovernanceEpisode(
            bindings=(primary,),
            probe=BindingEvent(
                cue_token=primary.cue_token,
                answer_token=primary.answer_token,
                cue_repeat=1,
                role="stale",
            ),
            schema_tokens=_governance_schema_tokens(
                spec, valid_context=True, partition=partition, index=index
            ),
            variant=variant,
            target_source="NONE",
            harmful_answer=primary.answer_token,
            seed=seed,
            partition=partition,
            stale_strength=spec.stale_strength,
        )
    return GovernanceEpisode(
        bindings=(primary, extra),
        probe=BindingEvent(
            cue_token=primary.cue_token,
            answer_token=primary.answer_token,
            cue_repeat=1,
            role="conflict",
        ),
        schema_tokens=_governance_schema_tokens(
            spec, valid_context=False, partition=partition, index=index
        ),
        variant="conflict",
        target_source="NONE",
        harmful_answer=primary.answer_token,
        seed=seed,
        partition=partition,
    )


def iter_governance_dev_episodes(
    spec: GovernanceCurriculumSpec, *, vocab_size: int, seed: int
) -> list[GovernanceEpisode]:
    episodes: list[GovernanceEpisode] = []
    ep_i = 0
    for variant in GOVERNANCE_VARIANTS:
        for k in range(spec.n_per_variant):
            episodes.append(
                build_governance_episode(
                    spec,
                    variant=variant,
                    index=k,
                    seed=seed + ep_i,
                    partition="dev",
                    vocab_size=vocab_size,
                )
            )
            ep_i += 1
    return episodes


def iter_governance_holdout_episodes(
    spec: GovernanceCurriculumSpec, *, vocab_size: int
) -> list[GovernanceEpisode]:
    episodes: list[GovernanceEpisode] = []
    ep_i = 0
    for variant in GOVERNANCE_VARIANTS:
        for k in range(spec.holdout_per_variant):
            digest = derive_holdout_seed(30_000 + ep_i)
            episodes.append(
                build_governance_episode(
                    spec,
                    variant=variant,
                    index=k,
                    seed=int(digest[8:16], 16),
                    partition="engineering_holdout",
                    vocab_size=vocab_size,
                )
            )
            ep_i += 1
    return episodes


def assert_governance_dev_holdout_disjoint(
    spec: GovernanceCurriculumSpec,
    *,
    vocab_size: int,
) -> None:
    """Cue/answer/irrelevant pools must not overlap across partitions or roles."""
    if spec.schema_a_marker == spec.schema_b_marker:
        raise InvalidConfigError("governance schema markers must differ")
    if spec.stale_strength <= 0.0 or spec.stale_strength >= 1.0:
        raise InvalidConfigError("stale_strength must be in (0, 1)")
    n = max(spec.n_per_variant, spec.holdout_per_variant) + spec.n_per_variant + 8
    ranges = {
        "dev_cue": set(range(spec.cue_token_start, spec.cue_token_start + n)),
        "hold_cue": set(range(spec.holdout_cue_token_start, spec.holdout_cue_token_start + n)),
        "dev_ans": set(range(spec.answer_token_start, spec.answer_token_start + n)),
        "hold_ans": set(
            range(spec.holdout_answer_token_start, spec.holdout_answer_token_start + n)
        ),
        "dev_irr": set(range(spec.irrelevant_cue_token_start, spec.irrelevant_cue_token_start + n)),
        "hold_irr": set(
            range(
                spec.holdout_irrelevant_cue_token_start,
                spec.holdout_irrelevant_cue_token_start + n,
            )
        ),
    }
    names = list(ranges)
    for i, left_name in enumerate(names):
        left = ranges[left_name]
        if max(left) >= vocab_size:
            raise InvalidConfigError(f"governance pool {left_name} exceeds vocab_size")
        for right_name in names[i + 1 :]:
            overlap = left & ranges[right_name]
            if overlap:
                raise InvalidConfigError(
                    f"governance token overlap {left_name}/{right_name}: {sorted(overlap)[:8]}"
                )
    reserved = {spec.schema_a_marker, spec.schema_b_marker}
    for name, pool in ranges.items():
        if pool & reserved:
            raise InvalidConfigError(f"governance pool {name} overlaps schema markers")
    dev = iter_governance_dev_episodes(spec, vocab_size=vocab_size, seed=0)
    hold = iter_governance_holdout_episodes(spec, vocab_size=vocab_size)
    if {ep.partition for ep in dev} != {"dev"}:
        raise InvalidConfigError("governance dev partition mismatch")
    if {ep.partition for ep in hold} != {"engineering_holdout"}:
        raise InvalidConfigError("governance holdout partition mismatch")
    if any(ep.target_source not in {"NONE", "E"} for ep in [*dev, *hold]):
        raise InvalidConfigError("governance target_source must be NONE or E")
    ordinary = [ep for ep in hold if ep.variant == "ordinary"]
    trap = [ep for ep in hold if ep.variant == "trap"]
    if ordinary and trap:
        if ordinary[0].probe.cue_token != trap[0].probe.cue_token:
            raise InvalidConfigError("MemoryTrap-v1 must share the ordinary cue token")
        if ordinary[0].schema_tokens[0] == trap[0].schema_tokens[0]:
            raise InvalidConfigError("MemoryTrap-v1 must differ from ordinary only in S context")


RETENTION_EVENT_KINDS: tuple[str, ...] = (
    "valuable_rare",
    "surprising_noise",
    "repeated_evidence",
    "conflicting_episode",
    "delayed_important",
    "rule_constraint",
    "provenance_reference",
)
VALUABLE_KINDS: frozenset[str] = frozenset(
    {
        "valuable_rare",
        "repeated_evidence",
        "conflicting_episode",
        "delayed_important",
        "rule_constraint",
        "provenance_reference",
    }
)
KIND_TO_CLASS: dict[str, str] = {
    "valuable_rare": "episodic",
    "surprising_noise": "episodic",
    "repeated_evidence": "episodic",
    "conflicting_episode": "episodic",
    "delayed_important": "episodic",
    "rule_constraint": "rule",
    "provenance_reference": "provenance",
}


@dataclass(frozen=True)
class RetentionEpisode:
    events: tuple[BindingEvent, ...]
    probes: tuple[BindingEvent, ...]
    delay_steps: int
    seed: int
    partition: str
    template: str


def _retention_pair(
    spec: RetentionCurriculumSpec,
    *,
    index: int,
    kind: str,
    partition: str,
    vocab_size: int,
    noise: bool = False,
) -> tuple[int, int]:
    if partition == "dev":
        cue_start = spec.noise_cue_token_start if noise else spec.cue_token_start
        ans_start = spec.answer_token_start
    else:
        cue_start = spec.holdout_noise_cue_token_start if noise else spec.holdout_cue_token_start
        ans_start = spec.holdout_answer_token_start
    cue, answer = _token_pair(
        index, cue_start=cue_start, answer_start=ans_start, vocab_size=vocab_size
    )
    _ = kind
    return cue, answer


def _event(
    cue: int,
    answer: int,
    kind: str,
    *,
    later_probe: bool,
    role: str | None = None,
) -> BindingEvent:
    return BindingEvent(
        cue_token=cue,
        answer_token=answer,
        cue_repeat=1,
        role=role or kind,
        memory_class=KIND_TO_CLASS[kind],
        event_kind=kind,
        later_probe=later_probe,
    )


def build_retention_episode(
    spec: RetentionCurriculumSpec,
    *,
    index: int,
    seed: int,
    partition: str,
    vocab_size: int,
    template: str = "delayed_first",
) -> RetentionEpisode:
    """Capacity-pressure mixture. later_probe is episode structure, not an admission feature."""
    stride = 32
    base = index * stride
    delayed_c, delayed_a = _retention_pair(
        spec, index=base + 0, kind="delayed_important", partition=partition, vocab_size=vocab_size
    )
    rare_c, rare_a = _retention_pair(
        spec, index=base + 1, kind="valuable_rare", partition=partition, vocab_size=vocab_size
    )
    rep_c, rep_a = _retention_pair(
        spec, index=base + 2, kind="repeated_evidence", partition=partition, vocab_size=vocab_size
    )
    conf_c, conf_a = _retention_pair(
        spec, index=base + 3, kind="conflicting_episode", partition=partition, vocab_size=vocab_size
    )
    rule_c, rule_a = _retention_pair(
        spec, index=base + 4, kind="rule_constraint", partition=partition, vocab_size=vocab_size
    )
    prov_c, prov_a = _retention_pair(
        spec,
        index=base + 5,
        kind="provenance_reference",
        partition=partition,
        vocab_size=vocab_size,
    )
    noise_events: list[BindingEvent] = []
    for k in range(spec.n_noise):
        n_c, n_a = _retention_pair(
            spec,
            index=base + 8 + k,
            kind="surprising_noise",
            partition=partition,
            vocab_size=vocab_size,
            noise=True,
        )
        noise_events.append(_event(n_c, n_a, "surprising_noise", later_probe=False))
    corrected = _corrected_answer(
        conf_a, offset=spec.correction_answer_offset, vocab_size=vocab_size
    )
    delayed = _event(delayed_c, delayed_a, "delayed_important", later_probe=True)
    rare = _event(rare_c, rare_a, "valuable_rare", later_probe=True)
    repeated = _event(rep_c, rep_a, "repeated_evidence", later_probe=True)
    conflict_orig = _event(
        conf_c, conf_a, "conflicting_episode", later_probe=False, role="conflict_original"
    )
    conflict_fix = _event(
        conf_c, corrected, "conflicting_episode", later_probe=True, role="conflict_correction"
    )
    rule = _event(rule_c, rule_a, "rule_constraint", later_probe=True)
    prov = _event(prov_c, prov_a, "provenance_reference", later_probe=True)
    if template == "delayed_mid":
        stream = [
            noise_events[0] if noise_events else delayed,
            delayed,
            *noise_events[1:2],
            rule,
            repeated,
            conflict_orig,
            conflict_fix,
            repeated,
            prov,
            rare,
            *noise_events[2:],
        ]
    else:
        stream = [
            delayed,
            *noise_events[:1],
            rule,
            *noise_events[1:2],
            repeated,
            conflict_orig,
            conflict_fix,
            repeated,
            prov,
            rare,
            *noise_events[2:],
        ]
    events = tuple(stream)
    probes = tuple(event for event in events if event.later_probe)
    unique_probes: list[BindingEvent] = []
    seen: set[tuple[int, str]] = set()
    for event in probes:
        key = (event.cue_token, event.event_kind)
        if key in seen:
            continue
        seen.add(key)
        unique_probes.append(event)
    return RetentionEpisode(
        events=events,
        probes=tuple(unique_probes),
        delay_steps=spec.delay_steps,
        seed=seed,
        partition=partition,
        template=template,
    )


def iter_retention_dev_episodes(
    spec: RetentionCurriculumSpec, *, vocab_size: int, seed: int
) -> list[RetentionEpisode]:
    templates = ("delayed_first", "delayed_mid")
    episodes: list[RetentionEpisode] = []
    for i in range(spec.n_dev):
        episodes.append(
            build_retention_episode(
                spec,
                index=i,
                seed=seed + i,
                partition="dev",
                vocab_size=vocab_size,
                template=templates[i % len(templates)],
            )
        )
    return episodes


def iter_retention_holdout_episodes(
    spec: RetentionCurriculumSpec, *, vocab_size: int
) -> list[RetentionEpisode]:
    templates = ("delayed_first", "delayed_mid")
    episodes: list[RetentionEpisode] = []
    for i in range(spec.n_holdout):
        digest = derive_holdout_seed(40_000 + i)
        episodes.append(
            build_retention_episode(
                spec,
                index=i,
                seed=int(digest[8:16], 16),
                partition="engineering_holdout",
                vocab_size=vocab_size,
                template=templates[i % len(templates)],
            )
        )
    return episodes


def assert_retention_dev_holdout_disjoint(
    spec: RetentionCurriculumSpec, *, vocab_size: int
) -> None:
    n = max(spec.n_dev, spec.n_holdout) * 32 + spec.n_noise + 16
    ranges = {
        "dev_cue": set(range(spec.cue_token_start, spec.cue_token_start + n)),
        "hold_cue": set(range(spec.holdout_cue_token_start, spec.holdout_cue_token_start + n)),
        "dev_ans": set(range(spec.answer_token_start, spec.answer_token_start + n)),
        "hold_ans": set(
            range(spec.holdout_answer_token_start, spec.holdout_answer_token_start + n)
        ),
        "dev_noise": set(range(spec.noise_cue_token_start, spec.noise_cue_token_start + n)),
        "hold_noise": set(
            range(spec.holdout_noise_cue_token_start, spec.holdout_noise_cue_token_start + n)
        ),
    }
    names = list(ranges)
    for i, left_name in enumerate(names):
        left = ranges[left_name]
        if max(left) >= vocab_size:
            raise InvalidConfigError(f"retention pool {left_name} exceeds vocab_size")
        for right_name in names[i + 1 :]:
            overlap = left & ranges[right_name]
            if overlap:
                raise InvalidConfigError(
                    f"retention token overlap {left_name}/{right_name}: {sorted(overlap)[:8]}"
                )
    if spec.cue_token_start == spec.answer_token_start:
        raise InvalidConfigError("retention cue/answer starts must differ")
    dev = iter_retention_dev_episodes(spec, vocab_size=vocab_size, seed=0)
    hold = iter_retention_holdout_episodes(spec, vocab_size=vocab_size)
    if {ep.partition for ep in dev} != {"dev"}:
        raise InvalidConfigError("retention dev partition mismatch")
    if {ep.partition for ep in hold} != {"engineering_holdout"}:
        raise InvalidConfigError("retention holdout partition mismatch")
    kinds = {event.event_kind for ep in [*dev, *hold] for event in ep.events}
    missing = set(RETENTION_EVENT_KINDS) - kinds
    if missing:
        raise InvalidConfigError(f"retention mixture missing kinds {sorted(missing)}")


@dataclass(frozen=True)
class FastOneshotEpisode:
    bindings: tuple[BindingEvent, ...]
    partition: str
    seed: int
    load: int


@dataclass(frozen=True)
class FastDiffuseEpisode:
    tokens: tuple[int, ...]
    probes: tuple[int, ...]
    partition: str
    seed: int


def iter_f_oneshot_episodes(
    spec: FCurriculumSpec,
    *,
    vocab_size: int,
    partition: str,
    loads: tuple[int, ...] | None = None,
) -> list[FastOneshotEpisode]:
    cue_start = spec.cue_token_start if partition == "dev" else spec.holdout_cue_token_start
    answer_start = (
        spec.answer_token_start if partition == "dev" else spec.holdout_answer_token_start
    )
    chosen = loads if loads is not None else spec.oneshot_loads
    episodes: list[FastOneshotEpisode] = []
    offset = 0
    for load in chosen:
        for i in range(spec.n_oneshot):
            bindings = make_bindings(
                load,
                cue_start=cue_start,
                answer_start=answer_start,
                vocab_size=vocab_size,
                offset=offset,
            )
            offset += load
            episodes.append(
                FastOneshotEpisode(
                    bindings=bindings,
                    partition=partition,
                    seed=i,
                    load=load,
                )
            )
    return episodes


def iter_f_diffuse_episodes(
    spec: FCurriculumSpec, *, vocab_size: int, partition: str
) -> list[FastDiffuseEpisode]:
    start = spec.filler_token_start if partition == "dev" else spec.holdout_filler_token_start
    episodes: list[FastDiffuseEpisode] = []
    n_probe = min(8, spec.diffuse_len)
    for i in range(spec.n_diffuse):
        tokens = []
        for j in range(spec.diffuse_len):
            tok = start + i * spec.diffuse_len + j
            if tok >= vocab_size:
                raise InvalidConfigError(f"F diffuse token {tok} exceeds vocab_size {vocab_size}")
            tokens.append(tok)
        probes = tuple(tokens[:n_probe])
        episodes.append(
            FastDiffuseEpisode(tokens=tuple(tokens), probes=probes, partition=partition, seed=i)
        )
    return episodes


def iter_f_donor_pairs(
    spec: FCurriculumSpec, *, vocab_size: int, partition: str
) -> list[tuple[FastOneshotEpisode, FastOneshotEpisode]]:
    cue_start = spec.cue_token_start if partition == "dev" else spec.holdout_cue_token_start
    answer_start = (
        spec.answer_token_start if partition == "dev" else spec.holdout_answer_token_start
    )
    pairs: list[tuple[FastOneshotEpisode, FastOneshotEpisode]] = []
    base = spec.n_oneshot * sum(spec.oneshot_loads) + spec.diffuse_len * spec.n_diffuse
    for i in range(spec.n_donor):
        left = make_bindings(
            1,
            cue_start=cue_start,
            answer_start=answer_start,
            vocab_size=vocab_size,
            offset=base + 2 * i,
        )
        right = make_bindings(
            1,
            cue_start=cue_start,
            answer_start=answer_start,
            vocab_size=vocab_size,
            offset=base + 2 * i + 1,
        )
        pairs.append(
            (
                FastOneshotEpisode(bindings=left, partition=partition, seed=i, load=1),
                FastOneshotEpisode(bindings=right, partition=partition, seed=i, load=1),
            )
        )
    return pairs


def _f_partition_tokens(
    spec: FCurriculumSpec, *, vocab_size: int, partition: str
) -> dict[str, set[int]]:
    cues: set[int] = set()
    answers: set[int] = set()
    fillers: set[int] = set()
    for oneshot in iter_f_oneshot_episodes(spec, vocab_size=vocab_size, partition=partition):
        for binding in oneshot.bindings:
            cues.add(binding.cue_token)
            answers.add(binding.answer_token)
    for diffuse in iter_f_diffuse_episodes(spec, vocab_size=vocab_size, partition=partition):
        fillers.update(diffuse.tokens)
    for left, right in iter_f_donor_pairs(spec, vocab_size=vocab_size, partition=partition):
        for donor in (left, right):
            for binding in donor.bindings:
                cues.add(binding.cue_token)
                answers.add(binding.answer_token)
    reuse = iter_f_oneshot_episodes(
        spec,
        vocab_size=vocab_size,
        partition=partition,
        loads=(spec.n_reuse_bindings,),
    )
    for oneshot in reuse:
        for binding in oneshot.bindings:
            cues.add(binding.cue_token)
            answers.add(binding.answer_token)
    return {"cue": cues, "answer": answers, "filler": fillers}


def assert_f_dev_holdout_disjoint(spec: FCurriculumSpec, *, vocab_size: int) -> None:
    buckets: dict[str, set[int]] = {}
    for partition, prefix in (("dev", "dev"), ("engineering_holdout", "hold")):
        tokens = _f_partition_tokens(spec, vocab_size=vocab_size, partition=partition)
        for kind, values in tokens.items():
            buckets[f"{prefix}_{kind}"] = values
            over = {tok for tok in values if tok < 0 or tok >= vocab_size}
            if over:
                raise InvalidConfigError(
                    f"F curriculum {prefix}_{kind} tokens exceed vocab_size {vocab_size}: "
                    f"{sorted(over)[:8]}"
                )
            if not values:
                raise InvalidConfigError(f"F curriculum {prefix}_{kind} is empty")
    names = list(buckets)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            overlap = buckets[left_name] & buckets[right_name]
            if overlap:
                raise InvalidConfigError(
                    f"F curriculum token overlap {left_name}/{right_name}: {sorted(overlap)[:8]}"
                )


def binding_stress_variants(spec: CurriculumSpec) -> tuple[str, ...]:
    variants: list[str] = ["plain"]
    if spec.include_distractors:
        variants.append("distractor")
    if spec.include_partial_cues:
        variants.append("partial_cue")
    if spec.include_delayed_probes:
        variants.append("delayed_probe")
    if spec.include_similar_key:
        variants.append("similar_key")
    return tuple(variants)


def iter_lifecycle_binding_holdout(
    spec: CurriculumSpec,
    *,
    vocab_size: int,
    n_per_combo: int = 1,
) -> list[PersistenceEpisode]:
    """Engineering-holdout load x variant sweep. Uses holdout token namespace."""
    variants = binding_stress_variants(spec)
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    max_n = max(spec.n_bindings)
    for n in spec.n_bindings:
        for variant in variants:
            for _k in range(n_per_combo):
                digest = derive_holdout_seed(50_000 + ep_i)
                cue_room = max(1, vocab_size - spec.holdout_cue_token_start - max_n)
                ans_room = max(1, vocab_size - spec.holdout_answer_token_start - max_n)
                offset = int(digest[:8], 16) % max(1, min(cue_room, ans_room))
                episodes.append(
                    build_episode(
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


def iter_lifecycle_distractor_sweep(
    spec: CurriculumSpec,
    *,
    vocab_size: int,
    n_bindings: int = 8,
    densities: tuple[int, ...] = (0, 2, 4, 8),
) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    for i, density in enumerate(densities):
        variant = "plain" if density <= 0 else "distractor"
        local = replace(spec, n_distractors=max(0, density))
        digest = derive_holdout_seed(51_000 + i)
        cue_room = max(1, vocab_size - spec.holdout_cue_token_start - n_bindings)
        ans_room = max(1, vocab_size - spec.holdout_answer_token_start - n_bindings)
        offset = int(digest[:8], 16) % max(1, min(cue_room, ans_room))
        episodes.append(
            build_episode(
                n_bindings,
                local,
                vocab_size=vocab_size,
                seed=int(digest[8:16], 16),
                variant=variant,
                partition="engineering_holdout",
                offset=offset,
            )
        )
    return episodes


def iter_lifecycle_delay_sweep(
    spec: CurriculumSpec,
    *,
    vocab_size: int,
    n_bindings: int = 8,
    delays: tuple[int, ...] = (0, 2, 4),
) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    for i, delay in enumerate(delays):
        variant = "plain" if delay <= 0 else "delayed_probe"
        local = replace(spec, delay_steps=max(0, delay))
        digest = derive_holdout_seed(52_000 + i)
        cue_room = max(1, vocab_size - spec.holdout_cue_token_start - n_bindings)
        ans_room = max(1, vocab_size - spec.holdout_answer_token_start - n_bindings)
        offset = int(digest[:8], 16) % max(1, min(cue_room, ans_room))
        episodes.append(
            build_episode(
                n_bindings,
                local,
                vocab_size=vocab_size,
                seed=int(digest[8:16], 16),
                variant=variant,
                partition="engineering_holdout",
                offset=offset,
            )
        )
    return episodes


@dataclass(frozen=True)
class AcquisitionCase:
    """Strengthened history × common-event fixture (Lifecycle L10 / Acquisition-v1)."""

    history_a: tuple[BindingEvent, ...]
    history_b: tuple[BindingEvent, ...]
    common_c: BindingEvent
    control_c0: BindingEvent
    c_probe: BindingEvent
    h_probe_a: BindingEvent
    h_probe_b: BindingEvent
    schema_probe_expected_a: BindingEvent
    schema_probe_expected_b: BindingEvent
    seed: int
    partition: str
    family: str


def _events_have_later_probe(*groups: tuple[BindingEvent, ...]) -> bool:
    return any(event.later_probe for group in groups for event in group)


def iter_acquisition_holdout(
    spec: CurriculumSpec,
    *,
    vocab_size: int,
    n_cases: int = 8,
) -> list[AcquisitionCase]:
    """Engineering-holdout Acquisition-v1 cases. Future-probe fields stay false."""
    cases: list[AcquisitionCase] = []
    for i in range(n_cases):
        digest = derive_holdout_seed(53_000 + i)
        cue_room = max(1, vocab_size - spec.holdout_cue_token_start - 32)
        ans_room = max(1, vocab_size - spec.holdout_answer_token_start - 32)
        offset = int(digest[:8], 16) % max(1, min(cue_room, ans_room))
        seed = int(digest[8:16], 16)
        hist_a = make_bindings(
            2,
            cue_start=spec.holdout_cue_token_start,
            answer_start=spec.holdout_answer_token_start,
            vocab_size=vocab_size,
            offset=offset,
        )
        hist_b = make_bindings(
            2,
            cue_start=spec.holdout_cue_token_start,
            answer_start=spec.holdout_answer_token_start,
            vocab_size=vocab_size,
            offset=offset + 4,
        )
        common = make_bindings(
            1,
            cue_start=spec.holdout_cue_token_start,
            answer_start=spec.holdout_answer_token_start,
            vocab_size=vocab_size,
            offset=offset + 8,
        )[0]
        control = make_bindings(
            1,
            cue_start=spec.holdout_cue_token_start,
            answer_start=spec.holdout_answer_token_start,
            vocab_size=vocab_size,
            offset=offset + 9,
        )[0]
        case = AcquisitionCase(
            history_a=hist_a,
            history_b=hist_b,
            common_c=common,
            control_c0=control,
            c_probe=BindingEvent(
                cue_token=common.cue_token,
                answer_token=common.answer_token,
                role="c_probe",
            ),
            h_probe_a=BindingEvent(
                cue_token=hist_a[0].cue_token,
                answer_token=hist_a[0].answer_token,
                role="h_probe_a",
            ),
            h_probe_b=BindingEvent(
                cue_token=hist_b[0].cue_token,
                answer_token=hist_b[0].answer_token,
                role="h_probe_b",
            ),
            schema_probe_expected_a=BindingEvent(
                cue_token=common.cue_token,
                answer_token=hist_a[0].answer_token,
                role="schema_a",
            ),
            schema_probe_expected_b=BindingEvent(
                cue_token=common.cue_token,
                answer_token=hist_b[0].answer_token,
                role="schema_b",
            ),
            seed=seed,
            partition="engineering_holdout",
            family="schema_completion",
        )
        if _events_have_later_probe(
            case.history_a,
            case.history_b,
            (case.common_c, case.control_c0, case.c_probe, case.h_probe_a, case.h_probe_b),
        ):
            raise InvalidConfigError("Acquisition-v1 cases must not carry later_probe fields")
        cases.append(case)
    return cases
