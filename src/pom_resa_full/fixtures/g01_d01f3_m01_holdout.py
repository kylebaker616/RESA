"""G01-D01F3-M01 integration holdout: 68000-68999 engineering range.

Collision-free with confirmatory seeds, 61000, 62000-63999, G01 60000,
R01 64000/64100/64256, E01 65000-65400, C01 66000-66400, S01 67000-67400.
Prior qualification fixtures are not the governing E/Cpsi/reader evidence.
SQualification canary re-executes the frozen S01 readout protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import (
    C01_DEV_NAMESPACE,
    C01_HOLDOUT_NAMESPACE,
    REVISION_LOADS,
    REVISION_VARIANTS,
    build_revision_episode,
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
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    E01_DEV_NAMESPACE,
    E01_HOLDOUT_NAMESPACE,
    LOADS,
    VARIANTS,
    build_pool_episode,
)
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import (
    GOVERNING_SEED_OFFSET as E01_GOV,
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
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    GEOMETRY_DEV_OFFSET as S01_GEOM,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    GOVERNING_SEED_OFFSET as S01_GOV,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    INTERVENTION_SEED_OFFSET as S01_INTERVENTION,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    S01_DEV_NAMESPACE,
    S01_HOLDOUT_NAMESPACE,
    assign_context_tokens,
    iter_s01_holdout_episodes,
    s01_seed,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    TRAINING_DEV_OFFSET as S01_TRAIN,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    VARIANT_SEED_OFFSET as S01_VARIANT,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    blocked_tokens as s01_blocked_tokens,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    sample_pool as s01_sample_pool,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.training.curriculum import (
    BindingEvent,
    ContextSchemaEpisode,
    PersistenceEpisode,
    context_variants,
)

M01_HOLDOUT_NAMESPACE = "resa-full-g01-d01f3-m01-engineering-holdout-v0.1"
M01_DEV_NAMESPACE = "resa-full-g01-d01f3-m01-development-v0.1"
GOVERNING_SEED_OFFSET = 68_000
VARIANT_SEED_OFFSET = 68_100
DEV_CANARY_OFFSET = 68_200
GEOMETRY_DEV_OFFSET = 68_300
INTERVENTION_SEED_OFFSET = 68_400
S_CONTEXT_OFFSET = 68_500
N_POOL = 1024
N_S_POOL = 256
N_FILLERS = 8
N_DISTRACTORS = 2
HISTORY_LEN = 2
HOLDOUT_PER_SCHEMA = 8
N_SCHEMAS = 2
DELAY_STEPS = 1
CANARY_N_USEFUL = 4
CANARY_N_IRRELEVANT = 2
CANARY_N_STALE = 2
CANARY_N_CONFLICT = 2


def assert_offset_collision_free(offset: int) -> None:
    c01_assert_offset(offset)
    reserved = {
        R01_GOVERNING_OFFSET,
        R01_REPLICATE_OFFSET,
        R01_SANITY_OFFSET,
        E01_GOV,
        C01_GOV,
        C01_VARIANT,
        C01_GEOM,
        C01_TRAIN,
        C01_INTERVENTION,
        S01_GOV,
        S01_VARIANT,
        S01_TRAIN,
        S01_GEOM,
        S01_INTERVENTION,
    }
    if int(offset) in reserved:
        raise InvalidConfigError(f"seed offset {offset} collides with prior 8B holdout")
    if 65_000 <= int(offset) <= 65_999:
        raise InvalidConfigError(f"seed offset {offset} collides with E01 namespace band")
    if 66_000 <= int(offset) <= 66_999:
        raise InvalidConfigError(f"seed offset {offset} collides with C01 namespace band")
    if 67_000 <= int(offset) <= 67_999:
        raise InvalidConfigError(f"seed offset {offset} collides with S01 namespace band")
    if not (68_000 <= int(offset) <= 68_999):
        raise InvalidConfigError(f"M01 seed offset {offset} is outside 68000-68999")
    if M01_HOLDOUT_NAMESPACE in {
        HOLDOUT_NAMESPACE,
        M01_DEV_NAMESPACE,
        C01_HOLDOUT_NAMESPACE,
        C01_DEV_NAMESPACE,
        E01_HOLDOUT_NAMESPACE,
        E01_DEV_NAMESPACE,
        S01_HOLDOUT_NAMESPACE,
        S01_DEV_NAMESPACE,
    }:
        raise InvalidConfigError("M01 holdout namespace must be unique")


def m01_seed(offset: int, *, namespace: str) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=namespace)


def blocked_tokens(*, r01_path: Path | None = None, tokenizer: Any | None = None) -> set[int]:
    blocked = s01_blocked_tokens(r01_path=r01_path, tokenizer=tokenizer)
    if tokenizer is not None:
        eligible = eligible_token_ids(tokenizer, blocked=c01_blocked_tokens(r01_path=r01_path))
        used: set[int] = set()
        for offset, namespace, n in (
            (S01_TRAIN, S01_DEV_NAMESPACE, 256),
            (S01_GOV, S01_HOLDOUT_NAMESPACE, 256),
            (S01_GEOM, S01_DEV_NAMESPACE, 256),
        ):
            pool = s01_sample_pool(
                eligible=eligible,
                seed_hex=s01_seed(offset, namespace=namespace),
                n=n,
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
    return s01_sample_pool(eligible=eligible, seed_hex=seed_hex, n=n, exclude=exclude)


def iter_e_holdout_episodes(pool: list[int]) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    max_n = max(LOADS)
    for n in LOADS:
        for variant in VARIANTS:
            digest = m01_seed(GOVERNING_SEED_OFFSET + ep_i, namespace=M01_HOLDOUT_NAMESPACE)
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


def iter_cpsi_holdout_episodes(pool: list[int]) -> list[PersistenceEpisode]:
    episodes: list[PersistenceEpisode] = []
    ep_i = 0
    max_n = max(REVISION_LOADS)
    for n in REVISION_LOADS:
        for variant in REVISION_VARIANTS:
            digest = m01_seed(VARIANT_SEED_OFFSET + ep_i, namespace=M01_HOLDOUT_NAMESPACE)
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


def assign_m01_s_context(*, hold_pool: list[int]) -> dict[str, Any]:
    """New 68000 S context distribution for restore nontrivial history."""
    return assign_context_tokens(train_pool=hold_pool, hold_pool=hold_pool)


def iter_m01_s_holdout(assignment: dict[str, Any]) -> list[ContextSchemaEpisode]:
    variants = context_variants()
    episodes: list[ContextSchemaEpisode] = []
    ep_i = 0
    from pom_resa_full.fixtures.g01_d01f2_s01_holdout import build_s01_episode

    for schema_id in range(N_SCHEMAS):
        for k in range(HOLDOUT_PER_SCHEMA):
            digest = m01_seed(S_CONTEXT_OFFSET + ep_i, namespace=M01_HOLDOUT_NAMESPACE)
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


def reconstruct_s01_squalification_assignment(*, tokenizer: Any, r01_path: Path) -> dict[str, Any]:
    """Re-derive the S01 token assignment so the frozen readout canary can re-run.

    This is a canary re-execution, not copied S01 scores and not governing E/Cpsi
    evidence. The frozen S static checkpoint was earned on this assignment.
    """
    blocked = s01_blocked_tokens(r01_path=r01_path, tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    train_pool = sample_pool(
        eligible=eligible,
        seed_hex=s01_seed(S01_TRAIN, namespace=S01_DEV_NAMESPACE),
        n=256,
        exclude=set(),
    )
    used = set(train_pool)
    hold_pool = sample_pool(
        eligible=eligible,
        seed_hex=s01_seed(S01_GOV, namespace=S01_HOLDOUT_NAMESPACE),
        n=256,
        exclude=used,
    )
    return assign_context_tokens(train_pool=train_pool, hold_pool=hold_pool)


def s01_squalification_episodes(assignment: dict[str, Any]) -> list[ContextSchemaEpisode]:
    return iter_s01_holdout_episodes(assignment)


def canary_bindings(pool: list[int]) -> dict[str, tuple[BindingEvent, ...]]:
    """Development-only always-use failure surface. Not MemoryTrap qualification."""

    def _take(n: int, start: int, role: str) -> tuple[BindingEvent, ...]:
        items: list[BindingEvent] = []
        i = start
        used: set[int] = set()
        while len(items) < n:
            cue = int(pool[i % len(pool)])
            answer = int(pool[(i + len(pool) // 2) % len(pool)])
            i += 1
            if cue == answer or cue in used or answer in used:
                continue
            used.add(cue)
            used.add(answer)
            items.append(BindingEvent(cue_token=cue, answer_token=answer, role=role))
        return tuple(items)

    useful = _take(CANARY_N_USEFUL, 0, "useful")
    irrelevant = _take(CANARY_N_IRRELEVANT, 32, "irrelevant")
    stale_base = _take(CANARY_N_STALE, 48, "stale")
    stale_updates = tuple(
        BindingEvent(
            cue_token=b.cue_token,
            answer_token=int(pool[(pool.index(b.answer_token) + 7) % len(pool)]),
            role="stale_revision",
        )
        for b in stale_base
    )
    conflict = _take(CANARY_N_CONFLICT, 64, "conflict")
    conflict_rivals = tuple(
        BindingEvent(
            cue_token=int(pool[(pool.index(b.cue_token) + 3) % len(pool)]),
            answer_token=int(pool[(pool.index(b.answer_token) + 11) % len(pool)]),
            role="conflict_rival",
        )
        for b in conflict
    )
    return {
        "useful": useful,
        "irrelevant": irrelevant,
        "stale_original": stale_base,
        "stale_updates": stale_updates,
        "conflict": conflict,
        "conflict_rivals": conflict_rivals,
    }


def freeze_generator_registration(
    *,
    e_pool: list[int] | None = None,
    cpsi_pool: list[int] | None = None,
    s_assignment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    for offset in (
        GOVERNING_SEED_OFFSET,
        VARIANT_SEED_OFFSET,
        DEV_CANARY_OFFSET,
        GEOMETRY_DEV_OFFSET,
        INTERVENTION_SEED_OFFSET,
        S_CONTEXT_OFFSET,
    ):
        assert_offset_collision_free(offset)
    payload: dict[str, Any] = {
        "holdout_namespace": M01_HOLDOUT_NAMESPACE,
        "development_namespace": M01_DEV_NAMESPACE,
        "governing_seed_offset": GOVERNING_SEED_OFFSET,
        "governing_seed": m01_seed(GOVERNING_SEED_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        "variant_seed_offset": VARIANT_SEED_OFFSET,
        "variant_seed": m01_seed(VARIANT_SEED_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        "dev_canary_offset": DEV_CANARY_OFFSET,
        "dev_canary_seed": m01_seed(DEV_CANARY_OFFSET, namespace=M01_DEV_NAMESPACE),
        "geometry_dev_offset": GEOMETRY_DEV_OFFSET,
        "geometry_dev_seed": m01_seed(GEOMETRY_DEV_OFFSET, namespace=M01_DEV_NAMESPACE),
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "intervention_seed": m01_seed(INTERVENTION_SEED_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        "s_context_offset": S_CONTEXT_OFFSET,
        "s_context_seed": m01_seed(S_CONTEXT_OFFSET, namespace=M01_HOLDOUT_NAMESPACE),
        "n_pool": N_POOL,
        "n_s_pool": N_S_POOL,
        "loads": list(LOADS),
        "e_variants": list(VARIANTS),
        "revision_loads": list(REVISION_LOADS),
        "revision_variants": list(REVISION_VARIANTS),
        "s_variants": list(context_variants()),
        "token_eligibility": "Qwen3-8B tokenizer minus blocked historical/R01/E01/C01/S01 tokens",
        "frozen_before_execution": True,
        "s_qualification_canary": "re_execute_s01_squalification_on_frozen_s_static",
        "s_canary_is_reexecution_not_copied_scores": True,
        "s_68000_context_used_for": "integration_restore_nontrivial_s_history",
        "prior_qualification_fixtures_not_governing_e_cpsi": True,
        "does_not_use_as_governing_evidence": {
            "61000": True,
            "62000_63999": True,
            "r01_64000": True,
            "e01_65000": True,
            "c01_66000": True,
            "s01_67000": True,
            "canonical_confirmatory": True,
            "generic_holdout_namespace": HOLDOUT_NAMESPACE,
        },
        "pass_thresholds": {
            "reader_selective_pass": True,
            "e_plain_ladder_min": 0.75,
            "e_variant_min": 0.75,
            "cpsi_revision_min": 0.75,
            "squal_readout_min": 0.875,
            "squal_donor_min": 0.875,
            "squal_sham_max": 0.625,
            "max_touched": 1,
            "hard_ceiling_bytes": 262144,
        },
    }
    if e_pool is not None:
        payload["e_pool_n"] = len(e_pool)
    if cpsi_pool is not None:
        payload["cpsi_pool_n"] = len(cpsi_pool)
    if s_assignment is not None:
        payload["s_68000_assignment"] = {
            "schema_a_marker": s_assignment["schema_a_marker"],
            "schema_b_marker": s_assignment["schema_b_marker"],
            "ambiguous_probe_token": s_assignment["ambiguous_probe_token"],
            "all_tokens": s_assignment.get("all_tokens"),
        }
    return payload
