"""G01-D01F2-E01 engineering-holdout and development token namespaces.

Collision-free with confirmatory seeds, 61000, 62000-63999, G01 60000,
R01 64000/64100/64256, and historical F02 development binding IDs.
Token eligibility is frozen before writer training. Selection after
eligibility is deterministic from the frozen seed and does not search
for tokens ALT-B reconstructs well.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    FORBIDDEN_SEED_OFFSETS,
    FORBIDDEN_SEED_RANGES,
    HISTORICAL_F02_ANSWER_TOKENS,
    HISTORICAL_F02_CUE_TOKENS,
    historical_f02_dev_tokens,
    rng_from_seed_hex,
    sample_unique,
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
    assert_offset_collision_free as r01_assert_offset,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root
from pom_resa_full.training.curriculum import (
    BindingEvent,
    PersistenceEpisode,
    similar_key_bindings,
)

E01_HOLDOUT_NAMESPACE = "resa-full-g01-d01f2-e01-engineering-holdout-v0.1"
E01_DEV_NAMESPACE = "resa-full-g01-d01f2-e01-development-v0.1"
GOVERNING_SEED_OFFSET = 65_000
VARIANT_SEED_OFFSET = 65_100
GEOMETRY_DEV_OFFSET = 65_200
TRAINING_DEV_OFFSET = 65_300
INTERVENTION_SEED_OFFSET = 65_400
N_POOL = 1024
N_GEOMETRY = 8
LOADS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
VARIANTS: tuple[str, ...] = (
    "plain",
    "distractor",
    "partial_cue",
    "delayed_probe",
    "similar_key",
)
N_DISTRACTORS = 2
DELAY_STEPS = 2


def assert_offset_collision_free(offset: int) -> None:
    r01_assert_offset(offset)
    if int(offset) in {R01_GOVERNING_OFFSET, R01_REPLICATE_OFFSET, R01_SANITY_OFFSET}:
        raise InvalidConfigError(f"seed offset {offset} collides with R01 holdout")
    if int(offset) in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {offset} collides with inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= int(offset) <= end:
            raise InvalidConfigError(f"seed offset {offset} collides with reserved [{start},{end}]")
    if E01_HOLDOUT_NAMESPACE in {HOLDOUT_NAMESPACE, E01_DEV_NAMESPACE}:
        raise InvalidConfigError("E01 holdout namespace must be unique")


def e01_seed(offset: int, *, namespace: str) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=namespace)


def blocked_tokens(*, r01_path: Path | None = None) -> set[int]:
    hist_cues, hist_answers, _pairs = historical_f02_dev_tokens()
    blocked = set(hist_cues) | set(hist_answers)
    blocked |= set(HISTORICAL_F02_CUE_TOKENS)
    blocked |= set(HISTORICAL_F02_ANSWER_TOKENS)
    if r01_path is not None and r01_path.is_file():
        payload = json.loads(r01_path.read_text(encoding="utf-8"))
        for item in payload.get("items", []):
            blocked.add(int(item["cue_token"]))
            blocked.add(int(item["answer_token"]))
    return blocked


def sample_pool(
    *,
    eligible: list[int],
    seed_hex: str,
    n: int,
    exclude: set[int],
) -> list[int]:
    remaining = [tok for tok in eligible if int(tok) not in exclude]
    rng = rng_from_seed_hex(seed_hex)
    return sample_unique(rng, remaining, n)


def _pair_from_pool(pool: list[int], index: int) -> tuple[int, int]:
    cue = pool[index % len(pool)]
    answer = pool[(index + (len(pool) // 2)) % len(pool)]
    if cue == answer:
        answer = pool[(index + 1 + (len(pool) // 2)) % len(pool)]
    if cue == answer:
        raise InvalidConfigError("cue/answer collision in E01 token pool")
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


def build_pool_episode(
    n_bindings: int,
    pool: list[int],
    *,
    seed: int,
    variant: str,
    partition: str,
    offset: int,
) -> PersistenceEpisode:
    if variant not in VARIANTS:
        raise InvalidConfigError(f"unknown E01 variant {variant!r}")
    targets = make_pool_bindings(
        n_bindings,
        pool,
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
    delay = DELAY_STEPS if variant == "delayed_probe" else 0
    if variant == "distractor":
        writes.extend(
            make_pool_bindings(
                N_DISTRACTORS,
                pool,
                offset=offset + n_bindings + 8,
                role="distractor",
            )
        )
    if variant == "similar_key":
        writes.extend(similar_key_bindings(targets, vocab_size=max(pool) + 64))
    return PersistenceEpisode(
        bindings=tuple(writes),
        probes=tuple(probes),
        delay_steps=delay,
        variant=variant,
        n_bindings=n_bindings,
        seed=seed,
        partition=partition,
    )


def iter_dev_episodes(
    pool: list[int], *, episodes_per_load: int, seed: int
) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    max_n = max(LOADS)
    for n in LOADS:
        for k in range(episodes_per_load):
            variant = VARIANTS[k % len(VARIANTS)]
            episodes.append(
                build_pool_episode(
                    n,
                    pool,
                    seed=seed + ep_i,
                    variant=variant,
                    partition="dev",
                    offset=k * max_n,
                )
            )
            ep_i += 1
    return episodes


def iter_holdout_episodes(pool: list[int]) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    max_n = max(LOADS)
    for n in LOADS:
        for variant in VARIANTS:
            digest = e01_seed(GOVERNING_SEED_OFFSET + ep_i, namespace=E01_HOLDOUT_NAMESPACE)
            offset = int(digest[:8], 16) % max(1, len(pool) - 2 * max_n - 16)
            episodes.append(
                build_pool_episode(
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
            id=f"e01-geom-{i}",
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
        "holdout_namespace": E01_HOLDOUT_NAMESPACE,
        "development_namespace": E01_DEV_NAMESPACE,
        "governing_seed_offset": GOVERNING_SEED_OFFSET,
        "governing_seed": e01_seed(GOVERNING_SEED_OFFSET, namespace=E01_HOLDOUT_NAMESPACE),
        "variant_seed_offset": VARIANT_SEED_OFFSET,
        "variant_seed": e01_seed(VARIANT_SEED_OFFSET, namespace=E01_HOLDOUT_NAMESPACE),
        "geometry_dev_offset": GEOMETRY_DEV_OFFSET,
        "geometry_dev_seed": e01_seed(GEOMETRY_DEV_OFFSET, namespace=E01_DEV_NAMESPACE),
        "training_dev_offset": TRAINING_DEV_OFFSET,
        "training_dev_seed": e01_seed(TRAINING_DEV_OFFSET, namespace=E01_DEV_NAMESPACE),
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "intervention_seed": e01_seed(INTERVENTION_SEED_OFFSET, namespace=E01_HOLDOUT_NAMESPACE),
        "n_pool": N_POOL,
        "n_geometry": N_GEOMETRY,
        "loads": list(LOADS),
        "variants": list(VARIANTS),
        "n_distractors": N_DISTRACTORS,
        "delay_steps": DELAY_STEPS,
        "selection_after_eligibility": "python_random.Random(int(seed_hex[:16], 16)).sample",
        "does_not_search_alt_b_reconstruction_quality": True,
        "does_not_train_or_select_on_r01_64000": True,
        "forbidden_namespaces": {
            "canonical_confirmatory": True,
            "61000": True,
            "62000_63999": True,
            "r01_64000": True,
            "r01_64100": True,
            "r01_64256": True,
            "generic_holdout_namespace": HOLDOUT_NAMESPACE,
        },
    }


def write_holdout_manifest(payload: dict[str, Any], *, root: Path | None = None) -> Path:
    out_dir = partition_root(FixturePartition.ENGINEERING_HOLDOUT, root or repo_root())
    path = out_dir / "g01_d01f2_e01_token_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role="eval_holdout", root=root)
    if opened.get("partition") != FixturePartition.ENGINEERING_HOLDOUT.value:
        raise InvalidConfigError("E01 holdout fixture partition drifted")
    return path
