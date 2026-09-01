"""G01-D01F2-C01 engineering-holdout and development token namespaces.

Collision-free with confirmatory seeds, 61000, 62000-63999, G01 60000,
R01 64000/64100/64256, E01 65000/65100/65200/65300/65400, and historical
F04 held-out examples. Token eligibility is frozen before Cpsi training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pom_resa_full.config import load_phase_c_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    E01_DEV_NAMESPACE,
    E01_HOLDOUT_NAMESPACE,
    e01_seed,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    GEOMETRY_DEV_OFFSET as E01_GEOM,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    GOVERNING_SEED_OFFSET as E01_GOV,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    INTERVENTION_SEED_OFFSET as E01_INTERVENTION,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    N_POOL as E01_N_POOL,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    TRAINING_DEV_OFFSET as E01_TRAIN,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    VARIANT_SEED_OFFSET as E01_VARIANT,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    assert_offset_collision_free as e01_assert_offset,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    blocked_tokens as e01_blocked_tokens,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    sample_pool as e01_sample_pool,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    GOVERNING_SEED_OFFSET as R01_GOVERNING_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    HISTORICAL_F02_ANSWER_TOKENS,
    HISTORICAL_F02_CUE_TOKENS,
    eligible_token_ids,
    historical_f02_dev_tokens,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    REPLICATE_SEED_OFFSET as R01_REPLICATE_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    SANITY_SEED_OFFSET as R01_SANITY_OFFSET,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import (
    BindingEvent,
    PersistenceEpisode,
    iter_revision_holdout_episodes,
    similar_key_bindings,
)

C01_HOLDOUT_NAMESPACE = "resa-full-g01-d01f2-c01-engineering-holdout-v0.1"
C01_DEV_NAMESPACE = "resa-full-g01-d01f2-c01-development-v0.1"
GOVERNING_SEED_OFFSET = 66_000
VARIANT_SEED_OFFSET = 66_100
GEOMETRY_DEV_OFFSET = 66_200
TRAINING_DEV_OFFSET = 66_300
INTERVENTION_SEED_OFFSET = 66_400
N_POOL = 1024
N_GEOMETRY = 8
REVISION_LOADS: tuple[int, ...] = (1, 2, 4, 8)
BASIC_E_LOADS: tuple[int, ...] = (1, 4, 8)
REVISION_VARIANTS: tuple[str, ...] = (
    "revision",
    "conflict",
    "exception",
    "delayed_correction",
    "partial_cue_update",
)
N_UNRELATED = 1
DELAY_STEPS = 2
CORRECTION_ANSWER_STRIDE = 3


def assert_offset_collision_free(offset: int) -> None:
    e01_assert_offset(offset)
    reserved = {
        R01_GOVERNING_OFFSET,
        R01_REPLICATE_OFFSET,
        R01_SANITY_OFFSET,
        E01_GOV,
        E01_VARIANT,
        E01_GEOM,
        E01_TRAIN,
        E01_INTERVENTION,
    }
    if int(offset) in reserved:
        raise InvalidConfigError(f"seed offset {offset} collides with R01/E01 holdout")
    if 65_000 <= int(offset) <= 65_999:
        raise InvalidConfigError(f"seed offset {offset} collides with E01 namespace band")
    if C01_HOLDOUT_NAMESPACE in {HOLDOUT_NAMESPACE, C01_DEV_NAMESPACE, E01_HOLDOUT_NAMESPACE}:
        raise InvalidConfigError("C01 holdout namespace must be unique")


def c01_seed(offset: int, *, namespace: str) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=namespace)


def historical_f04_holdout_tokens() -> set[int]:
    cfg = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    tokens: set[int] = set()
    for episode in iter_revision_holdout_episodes(
        cfg.curriculum, vocab_size=cfg.chassis.backbone.vocab_size, n_per_variant=1
    ):
        for group in (episode.bindings, episode.updates, episode.probes, episode.unrelated_probes):
            for event in group:
                tokens.add(int(event.cue_token))
                tokens.add(int(event.answer_token))
    return tokens


def blocked_tokens(*, r01_path: Path | None = None, tokenizer: Any | None = None) -> set[int]:
    blocked = e01_blocked_tokens(r01_path=r01_path)
    blocked |= historical_f04_holdout_tokens()
    blocked |= set(HISTORICAL_F02_CUE_TOKENS)
    blocked |= set(HISTORICAL_F02_ANSWER_TOKENS)
    hist_cues, hist_answers, _pairs = historical_f02_dev_tokens()
    blocked |= set(hist_cues) | set(hist_answers)
    if tokenizer is not None:
        e01_eligible = eligible_token_ids(tokenizer, blocked=e01_blocked_tokens(r01_path=r01_path))
        e01_geom = e01_sample_pool(
            eligible=e01_eligible,
            seed_hex=e01_seed(E01_GEOM, namespace=E01_DEV_NAMESPACE),
            n=E01_N_POOL,
            exclude=set(),
        )
        used = set(e01_geom)
        e01_train = e01_sample_pool(
            eligible=e01_eligible,
            seed_hex=e01_seed(E01_TRAIN, namespace=E01_DEV_NAMESPACE),
            n=E01_N_POOL,
            exclude=used,
        )
        used |= set(e01_train)
        e01_hold = e01_sample_pool(
            eligible=e01_eligible,
            seed_hex=e01_seed(E01_GOV, namespace=E01_HOLDOUT_NAMESPACE),
            n=E01_N_POOL,
            exclude=used,
        )
        blocked |= used | set(e01_hold)
    return blocked


def sample_pool(
    *,
    eligible: list[int],
    seed_hex: str,
    n: int,
    exclude: set[int],
) -> list[int]:
    return e01_sample_pool(eligible=eligible, seed_hex=seed_hex, n=n, exclude=exclude)


def _pair_from_pool(pool: list[int], index: int) -> tuple[int, int]:
    cue = pool[index % len(pool)]
    answer = pool[(index + (len(pool) // 2)) % len(pool)]
    if cue == answer:
        answer = pool[(index + 1 + (len(pool) // 2)) % len(pool)]
    if cue == answer:
        raise InvalidConfigError("cue/answer collision in C01 token pool")
    return int(cue), int(answer)


def make_pool_bindings(
    n: int,
    pool: list[int],
    *,
    offset: int = 0,
    cue_repeat: int = 1,
    role: str = "target",
) -> tuple[BindingEvent, ...]:
    items: list[BindingEvent] = []
    used: set[int] = set()
    i = 0
    while len(items) < n:
        cue, answer = _pair_from_pool(pool, offset + i)
        i += 1
        if cue in used or answer in used:
            continue
        used.add(cue)
        used.add(answer)
        items.append(
            BindingEvent(cue_token=cue, answer_token=answer, cue_repeat=cue_repeat, role=role)
        )
    return tuple(items)


def _corrected_answer(token: int, pool: list[int], *, used: set[int]) -> int:
    start = pool.index(token) if token in pool else 0
    for step in range(1, len(pool)):
        candidate = pool[(start + step * CORRECTION_ANSWER_STRIDE) % len(pool)]
        if int(candidate) not in used and int(candidate) != int(token):
            return int(candidate)
    raise InvalidConfigError("could not allocate a corrected answer from the C01 pool")


def build_revision_episode(
    n_bindings: int,
    pool: list[int],
    *,
    seed: int,
    variant: str,
    partition: str,
    offset: int,
) -> PersistenceEpisode:
    if variant not in REVISION_VARIANTS:
        raise InvalidConfigError(f"unknown C01 revision variant {variant!r}")
    cue_repeat = 2 if variant == "partial_cue_update" else 1
    targets = make_pool_bindings(
        n_bindings, pool, offset=offset, cue_repeat=cue_repeat, role="target"
    )
    unrelated = make_pool_bindings(
        N_UNRELATED,
        pool,
        offset=offset + n_bindings + 8,
        role="unrelated",
    )
    unrelated_probes = tuple(
        BindingEvent(
            cue_token=b.cue_token, answer_token=b.answer_token, cue_repeat=1, role="unrelated"
        )
        for b in unrelated
    )
    used = {b.cue_token for b in (*targets, *unrelated)} | {
        b.answer_token for b in (*targets, *unrelated)
    }
    if variant == "exception":
        exceptions = make_pool_bindings(
            n_bindings,
            pool,
            offset=offset + n_bindings + N_UNRELATED + 16,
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
            n_bindings=n_bindings,
            seed=seed,
            partition=partition,
            updates=(),
            delay_after_update=0,
            unrelated_probes=unrelated_probes,
        )
    extra_writes: list[BindingEvent] = []
    extra_unrelated: list[BindingEvent] = []
    if variant == "conflict":
        extras = similar_key_bindings(targets, vocab_size=max(pool) + 64)
        extra_writes = list(extras)
        extra_unrelated = [
            BindingEvent(
                cue_token=b.cue_token, answer_token=b.answer_token, cue_repeat=1, role="unrelated"
            )
            for b in extras
        ]
    updates: list[BindingEvent] = []
    probes: list[BindingEvent] = []
    delay = DELAY_STEPS if variant == "delayed_correction" else 0
    for binding in targets:
        new_answer = _corrected_answer(binding.answer_token, pool, used=used)
        used.add(new_answer)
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
        n_bindings=n_bindings,
        seed=seed,
        partition=partition,
        updates=tuple(updates),
        delay_after_update=delay,
        unrelated_probes=tuple(list(unrelated_probes) + extra_unrelated),
    )


def iter_dev_revision_episodes(
    pool: list[int], *, episodes_per_load: int, seed: int
) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    max_n = max(REVISION_LOADS)
    for n in REVISION_LOADS:
        for k in range(episodes_per_load):
            variant = REVISION_VARIANTS[k % len(REVISION_VARIANTS)]
            episodes.append(
                build_revision_episode(
                    n,
                    pool,
                    seed=seed + ep_i,
                    variant=variant,
                    partition="dev",
                    offset=k * (max_n + N_UNRELATED + max_n + 8),
                )
            )
            ep_i += 1
    return episodes


def iter_holdout_revision_episodes(pool: list[int]) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    max_n = max(REVISION_LOADS)
    for n in REVISION_LOADS:
        for variant in REVISION_VARIANTS:
            digest = c01_seed(GOVERNING_SEED_OFFSET + ep_i, namespace=C01_HOLDOUT_NAMESPACE)
            offset = int(digest[:8], 16) % max(1, len(pool) - 2 * max_n - 32)
            episodes.append(
                build_revision_episode(
                    n,
                    pool,
                    seed=int(digest[8:16], 16),
                    variant=variant,
                    partition="engineering_holdout",
                    offset=offset,
                )
            )
            ep_i += 1
    return episodes


def geometry_bindings(pool: list[int]) -> list[OracleBinding]:
    chosen = make_pool_bindings(N_GEOMETRY, pool, offset=0)
    return [
        OracleBinding(
            id=f"c01-geom-{i}",
            slot=i,
            cue_token=event.cue_token,
            answer_token=event.answer_token,
        )
        for i, event in enumerate(chosen)
    ]


def freeze_generator_registration() -> dict[str, Any]:
    for offset in (
        GOVERNING_SEED_OFFSET,
        VARIANT_SEED_OFFSET,
        GEOMETRY_DEV_OFFSET,
        TRAINING_DEV_OFFSET,
        INTERVENTION_SEED_OFFSET,
    ):
        assert_offset_collision_free(offset)
    return {
        "holdout_namespace": C01_HOLDOUT_NAMESPACE,
        "development_namespace": C01_DEV_NAMESPACE,
        "governing_seed_offset": GOVERNING_SEED_OFFSET,
        "governing_seed": c01_seed(GOVERNING_SEED_OFFSET, namespace=C01_HOLDOUT_NAMESPACE),
        "variant_seed_offset": VARIANT_SEED_OFFSET,
        "variant_seed": c01_seed(VARIANT_SEED_OFFSET, namespace=C01_HOLDOUT_NAMESPACE),
        "geometry_dev_offset": GEOMETRY_DEV_OFFSET,
        "geometry_dev_seed": c01_seed(GEOMETRY_DEV_OFFSET, namespace=C01_DEV_NAMESPACE),
        "training_dev_offset": TRAINING_DEV_OFFSET,
        "training_dev_seed": c01_seed(TRAINING_DEV_OFFSET, namespace=C01_DEV_NAMESPACE),
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "intervention_seed": c01_seed(INTERVENTION_SEED_OFFSET, namespace=C01_HOLDOUT_NAMESPACE),
        "n_pool": N_POOL,
        "n_geometry": N_GEOMETRY,
        "revision_loads": list(REVISION_LOADS),
        "basic_e_loads": list(BASIC_E_LOADS),
        "revision_variants": list(REVISION_VARIANTS),
        "n_unrelated": N_UNRELATED,
        "delay_steps": DELAY_STEPS,
        "correction_answer_stride": CORRECTION_ANSWER_STRIDE,
        "update_semantics": "same_cue_new_pool_answer_then_cpsi_match_overwrite_or_raw_commit",
        "selection_after_eligibility": "python_random.Random(int(seed_hex[:16], 16)).sample",
        "does_not_search_alt_b_reconstruction_quality": True,
        "does_not_use_as_governing_cpsi_holdout": {
            "61000": True,
            "62000_63999": True,
            "r01_64000": True,
            "r01_64100": True,
            "r01_64256": True,
            "e01_65000": True,
            "e01_65100": True,
            "e01_65200": True,
            "e01_65300": True,
            "historical_f04_heldout": True,
            "canonical_confirmatory": True,
            "generic_holdout_namespace": HOLDOUT_NAMESPACE,
        },
    }
