"""G01-D01F2-S01 engineering-holdout and development token namespaces.

Collision-free with confirmatory seeds, 61000, 62000-63999, G01 60000,
R01 64000/64100/64256, E01 65000-65400, C01 66000-66400, and historical
F05 held-out context tokens. Token eligibility is frozen before S train.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pom_resa_full.config import load_phase_s_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    C01_DEV_NAMESPACE,
    C01_HOLDOUT_NAMESPACE,
    c01_seed,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    GEOMETRY_DEV_OFFSET as C01_GEOM,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    GOVERNING_SEED_OFFSET as C01_GOV,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    INTERVENTION_SEED_OFFSET as C01_INTERVENTION,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    TRAINING_DEV_OFFSET as C01_TRAIN,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    VARIANT_SEED_OFFSET as C01_VARIANT,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    assert_offset_collision_free as c01_assert_offset,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    blocked_tokens as c01_blocked_tokens,
)
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    sample_pool as c01_sample_pool,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    E01_DEV_NAMESPACE,
    E01_HOLDOUT_NAMESPACE,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    GOVERNING_SEED_OFFSET as R01_GOVERNING_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    REPLICATE_SEED_OFFSET as R01_REPLICATE_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    SANITY_SEED_OFFSET as R01_SANITY_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    eligible_token_ids,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import (
    ContextSchemaEpisode,
    context_variants,
    iter_context_dev_episodes,
    iter_context_holdout_episodes,
)

S01_HOLDOUT_NAMESPACE = "resa-full-g01-d01f2-s01-engineering-holdout-v0.1"
S01_DEV_NAMESPACE = "resa-full-g01-d01f2-s01-development-v0.1"
GOVERNING_SEED_OFFSET = 67_000
VARIANT_SEED_OFFSET = 67_100
TRAINING_DEV_OFFSET = 67_200
GEOMETRY_DEV_OFFSET = 67_300
INTERVENTION_SEED_OFFSET = 67_400
N_POOL = 256
N_FILLERS = 8
N_DISTRACTORS = 2
HISTORY_LEN = 2
EPISODES_PER_SCHEMA = 8
HOLDOUT_PER_SCHEMA = 8
DELAY_STEPS = 1
N_SCHEMAS = 2


def assert_offset_collision_free(offset: int) -> None:
    c01_assert_offset(offset)
    reserved = {
        R01_GOVERNING_OFFSET,
        R01_REPLICATE_OFFSET,
        R01_SANITY_OFFSET,
        C01_GOV,
        C01_VARIANT,
        C01_GEOM,
        C01_TRAIN,
        C01_INTERVENTION,
    }
    if int(offset) in reserved:
        raise InvalidConfigError(f"seed offset {offset} collides with R01/C01 holdout")
    if 65_000 <= int(offset) <= 65_999:
        raise InvalidConfigError(f"seed offset {offset} collides with E01 namespace band")
    if 66_000 <= int(offset) <= 66_999:
        raise InvalidConfigError(f"seed offset {offset} collides with C01 namespace band")
    if S01_HOLDOUT_NAMESPACE in {
        HOLDOUT_NAMESPACE,
        S01_DEV_NAMESPACE,
        C01_HOLDOUT_NAMESPACE,
        C01_DEV_NAMESPACE,
        E01_HOLDOUT_NAMESPACE,
        E01_DEV_NAMESPACE,
    }:
        raise InvalidConfigError("S01 holdout namespace must be unique")


def s01_seed(offset: int, *, namespace: str) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=namespace)


def historical_f05_holdout_tokens() -> set[int]:
    cfg = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    tokens: set[int] = set()
    spec = cfg.context_curriculum
    tokens.add(int(spec.schema_a_marker))
    tokens.add(int(spec.schema_b_marker))
    tokens.add(int(spec.ambiguous_probe_token))
    tokens.update(int(spec.schema_a_token_start) + i for i in range(spec.n_tokens_per_schema))
    tokens.update(int(spec.schema_b_token_start) + i for i in range(spec.n_tokens_per_schema))
    tokens.update(
        int(spec.holdout_schema_a_token_start) + i for i in range(spec.n_tokens_per_schema)
    )
    tokens.update(
        int(spec.holdout_schema_b_token_start) + i for i in range(spec.n_tokens_per_schema)
    )
    n_dist = max(8, spec.n_distractors * 8)
    tokens.update(int(spec.distractor_token_start) + i for i in range(n_dist))
    for episode in iter_context_holdout_episodes(spec, vocab_size=cfg.chassis.backbone.vocab_size):
        tokens.update(int(t) for t in episode.context_tokens)
        tokens.add(int(episode.probe_token))
        tokens.update(int(t) for t in episode.distractor_tokens)
    for episode in iter_context_dev_episodes(
        spec, vocab_size=cfg.chassis.backbone.vocab_size, seed=cfg.training.seed
    ):
        tokens.update(int(t) for t in episode.context_tokens)
        tokens.add(int(episode.probe_token))
        tokens.update(int(t) for t in episode.distractor_tokens)
    return tokens


def blocked_tokens(*, r01_path: Path | None = None, tokenizer: Any | None = None) -> set[int]:
    blocked = c01_blocked_tokens(r01_path=r01_path, tokenizer=tokenizer)
    blocked |= historical_f05_holdout_tokens()
    if tokenizer is not None:
        c01_eligible = eligible_token_ids(tokenizer, blocked=c01_blocked_tokens(r01_path=r01_path))
        used: set[int] = set()
        for offset, namespace in (
            (C01_GEOM, C01_DEV_NAMESPACE),
            (C01_TRAIN, C01_DEV_NAMESPACE),
            (C01_GOV, C01_HOLDOUT_NAMESPACE),
        ):
            pool = c01_sample_pool(
                eligible=c01_eligible,
                seed_hex=c01_seed(offset, namespace=namespace),
                n=1024,
                exclude=used,
            )
            used |= set(pool)
            blocked |= set(pool)
    return blocked


def sample_pool(
    *,
    eligible: list[int],
    seed_hex: str,
    n: int,
    exclude: set[int],
) -> list[int]:
    return c01_sample_pool(eligible=eligible, seed_hex=seed_hex, n=n, exclude=exclude)


def take_unique(pool: list[int], n: int, *, used: set[int]) -> list[int]:
    chosen: list[int] = []
    for token in pool:
        value = int(token)
        if value in used:
            continue
        chosen.append(value)
        used.add(value)
        if len(chosen) >= n:
            break
    if len(chosen) < n:
        raise InvalidConfigError("S01 token pool exhausted while assigning context tokens")
    return chosen


def assign_context_tokens(*, train_pool: list[int], hold_pool: list[int]) -> dict[str, Any]:
    used: set[int] = set()
    marker_a = take_unique(train_pool, 1, used=used)[0]
    marker_b = take_unique(train_pool, 1, used=used)[0]
    probe = take_unique(train_pool, 1, used=used)[0]
    train_a = take_unique(train_pool, N_FILLERS, used=used)
    train_b = take_unique(train_pool, N_FILLERS, used=used)
    distractors_a = take_unique(train_pool, N_DISTRACTORS, used=used)
    distractors_b = take_unique(train_pool, N_DISTRACTORS, used=used)
    hold_a = take_unique(hold_pool, N_FILLERS, used=used)
    hold_b = take_unique(hold_pool, N_FILLERS, used=used)
    if marker_a == marker_b:
        raise InvalidConfigError("schema markers must differ")
    assignment = {
        "schema_a_marker": marker_a,
        "schema_b_marker": marker_b,
        "ambiguous_probe_token": probe,
        "train_fillers": {0: train_a, 1: train_b},
        "holdout_fillers": {0: hold_a, 1: hold_b},
        "distractors": {0: distractors_a, 1: distractors_b},
        "history_len": HISTORY_LEN,
        "n_distractors": N_DISTRACTORS,
        "delay_steps": DELAY_STEPS,
        "n_schemas": N_SCHEMAS,
        "copied_historical_f05_token_ids": False,
        "yaml_placeholder_tokens_not_governing": True,
    }
    all_tokens = {
        marker_a,
        marker_b,
        probe,
        *train_a,
        *train_b,
        *hold_a,
        *hold_b,
        *distractors_a,
        *distractors_b,
    }
    if len(all_tokens) != (3 + 2 * N_FILLERS + 2 * N_FILLERS + 2 * N_DISTRACTORS):
        raise InvalidConfigError("S01 context tokens are not disjoint")
    assignment["all_tokens"] = sorted(all_tokens)
    return assignment


def _schema_marker(assignment: dict[str, Any], *, schema_id: int) -> int:
    key = "schema_a_marker" if schema_id == 0 else "schema_b_marker"
    return int(assignment[key])


def _fillers(assignment: dict[str, Any], *, schema_id: int, partition: str) -> list[int]:
    bucket = "train_fillers" if partition == "dev" else "holdout_fillers"
    return [int(t) for t in assignment[bucket][schema_id]]


def build_s01_episode(
    assignment: dict[str, Any],
    *,
    schema_id: int,
    seed: int,
    partition: str,
    variant: str,
    offset: int,
) -> ContextSchemaEpisode:
    if schema_id not in (0, 1):
        raise InvalidConfigError("S01 schema_id must be 0 or 1")
    if variant not in context_variants():
        raise InvalidConfigError(f"unknown S01 variant {variant}")
    marker = _schema_marker(assignment, schema_id=schema_id)
    pool = _fillers(assignment, schema_id=schema_id, partition=partition)
    rng = __import__("torch").Generator().manual_seed(int(seed) + 17 * schema_id + offset)
    history: list[int] = [marker]
    for i in range(max(0, int(assignment["history_len"]) - 1)):
        idx = int(__import__("torch").randint(0, len(pool), (1,), generator=rng).item())
        history.append(pool[(idx + offset + i) % len(pool)])
    distractors: tuple[int, ...] = ()
    delay = 0
    if variant == "distractor":
        distractors = tuple(int(t) for t in assignment["distractors"][schema_id])
        delay = int(assignment["delay_steps"])
    elif variant == "delayed":
        delay = int(assignment["delay_steps"])
    return ContextSchemaEpisode(
        schema_id=schema_id,
        context_tokens=tuple(history),
        probe_token=int(assignment["ambiguous_probe_token"]),
        distractor_tokens=distractors,
        delay_steps=delay,
        seed=seed,
        partition=partition,
        variant=variant,
    )


def iter_s01_dev_episodes(assignment: dict[str, Any], *, seed: int) -> list[ContextSchemaEpisode]:
    variants = context_variants()
    episodes: list[ContextSchemaEpisode] = []
    ep_i = 0
    for schema_id in range(N_SCHEMAS):
        for k in range(EPISODES_PER_SCHEMA):
            digest = s01_seed(TRAINING_DEV_OFFSET + ep_i, namespace=S01_DEV_NAMESPACE)
            episodes.append(
                build_s01_episode(
                    assignment,
                    schema_id=schema_id,
                    seed=seed + int(digest[8:16], 16) % 1_000_000,
                    partition="dev",
                    variant=variants[k % len(variants)],
                    offset=k,
                )
            )
            ep_i += 1
    return episodes


def iter_s01_holdout_episodes(assignment: dict[str, Any]) -> list[ContextSchemaEpisode]:
    variants = context_variants()
    episodes: list[ContextSchemaEpisode] = []
    ep_i = 0
    for schema_id in range(N_SCHEMAS):
        for k in range(HOLDOUT_PER_SCHEMA):
            digest = s01_seed(GOVERNING_SEED_OFFSET + ep_i, namespace=S01_HOLDOUT_NAMESPACE)
            episodes.append(
                build_s01_episode(
                    assignment,
                    schema_id=schema_id,
                    seed=int(digest[8:16], 16),
                    partition="engineering_holdout",
                    variant=variants[k % len(variants)],
                    offset=k,
                )
            )
            ep_i += 1
    return episodes


def freeze_generator_registration(assignment: dict[str, Any] | None = None) -> dict[str, Any]:
    for offset in (
        GOVERNING_SEED_OFFSET,
        VARIANT_SEED_OFFSET,
        TRAINING_DEV_OFFSET,
        GEOMETRY_DEV_OFFSET,
        INTERVENTION_SEED_OFFSET,
    ):
        assert_offset_collision_free(offset)
    payload: dict[str, Any] = {
        "holdout_namespace": S01_HOLDOUT_NAMESPACE,
        "development_namespace": S01_DEV_NAMESPACE,
        "governing_seed_offset": GOVERNING_SEED_OFFSET,
        "governing_seed": s01_seed(GOVERNING_SEED_OFFSET, namespace=S01_HOLDOUT_NAMESPACE),
        "variant_seed_offset": VARIANT_SEED_OFFSET,
        "variant_seed": s01_seed(VARIANT_SEED_OFFSET, namespace=S01_HOLDOUT_NAMESPACE),
        "training_dev_offset": TRAINING_DEV_OFFSET,
        "training_dev_seed": s01_seed(TRAINING_DEV_OFFSET, namespace=S01_DEV_NAMESPACE),
        "geometry_dev_offset": GEOMETRY_DEV_OFFSET,
        "geometry_dev_seed": s01_seed(GEOMETRY_DEV_OFFSET, namespace=S01_DEV_NAMESPACE),
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "intervention_seed": s01_seed(INTERVENTION_SEED_OFFSET, namespace=S01_HOLDOUT_NAMESPACE),
        "n_pool": N_POOL,
        "n_fillers": N_FILLERS,
        "n_distractors": N_DISTRACTORS,
        "history_len": HISTORY_LEN,
        "episodes_per_schema": EPISODES_PER_SCHEMA,
        "holdout_per_schema": HOLDOUT_PER_SCHEMA,
        "delay_steps": DELAY_STEPS,
        "variants": list(context_variants()),
        "n_schemas": N_SCHEMAS,
        "frozen_before_held_out_inspection": True,
        "phi": "frozen_qwen3_8b_input_embeddings",
        "copied_historical_f05_token_ids": False,
        "does_not_use_as_governing_s_evidence": {
            "61000": True,
            "62000_63999": True,
            "r01_64000": True,
            "r01_64100": True,
            "r01_64256": True,
            "e01_65000": True,
            "c01_66000": True,
            "c01_66100": True,
            "c01_66200": True,
            "c01_66300": True,
            "c01_66400": True,
            "historical_f05_heldout": True,
            "canonical_confirmatory": True,
            "generic_holdout_namespace": HOLDOUT_NAMESPACE,
        },
    }
    if assignment is not None:
        payload["assignment"] = {
            "schema_a_marker": assignment["schema_a_marker"],
            "schema_b_marker": assignment["schema_b_marker"],
            "ambiguous_probe_token": assignment["ambiguous_probe_token"],
            "train_fillers_a": assignment["train_fillers"][0],
            "train_fillers_b": assignment["train_fillers"][1],
            "holdout_fillers_a": assignment["holdout_fillers"][0],
            "holdout_fillers_b": assignment["holdout_fillers"][1],
            "distractors_a": assignment["distractors"][0],
            "distractors_b": assignment["distractors"][1],
            "all_tokens": assignment["all_tokens"],
        }
    return payload
