"""G01-D01F3-M01-R01 integration holdout: 69000-69999 engineering range.

Collision-free with confirmatory seeds, 61000, 62000-63999, G01 60000,
R01 64000/64100/64256, E01 65000-65999, C01 66000-66999, S01 67000-67999,
and sealed M01 68000-68999. 68000 is not used as governing evidence again.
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
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    TRAINING_DEV_OFFSET as S01_TRAIN,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    VARIANT_SEED_OFFSET as S01_VARIANT,
)
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import (
    sample_pool as s01_sample_pool,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    DEV_CANARY_OFFSET as M01_DEV,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    GEOMETRY_DEV_OFFSET as M01_GEOM,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    GOVERNING_SEED_OFFSET as M01_GOV,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    INTERVENTION_SEED_OFFSET as M01_INTERVENTION,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    M01_DEV_NAMESPACE,
    M01_HOLDOUT_NAMESPACE,
    m01_seed,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    S_CONTEXT_OFFSET as M01_S_CONTEXT,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    VARIANT_SEED_OFFSET as M01_VARIANT,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    blocked_tokens as m01_blocked_tokens,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    canary_bindings as m01_canary_bindings,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    reconstruct_s01_squalification_assignment as m01_reconstruct_s01,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    s01_squalification_episodes as m01_s01_squalification_episodes,
)
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import (
    sample_pool as m01_sample_pool,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.training.curriculum import (
    BindingEvent,
    ContextSchemaEpisode,
    PersistenceEpisode,
    context_variants,
)

R01_HOLDOUT_NAMESPACE = "resa-full-g01-d01f3-m01-r01-engineering-holdout-v0.1"
R01_DEV_NAMESPACE = "resa-full-g01-d01f3-m01-r01-development-v0.1"
GOVERNING_SEED_OFFSET = 69_000
VARIANT_SEED_OFFSET = 69_100
DEV_CANARY_OFFSET = 69_200
GEOMETRY_DEV_OFFSET = 69_300
INTERVENTION_SEED_OFFSET = 69_400
S_CONTEXT_OFFSET = 69_500
N_POOL = 1024
N_S_POOL = 256
N_SCHEMAS = 2
HOLDOUT_PER_SCHEMA = 8
INTERVENTION_PLAIN_LOADS: tuple[int, ...] = (4, 8, 16, 32)
PERMUTATION_CANARY_LOAD = 32
PERMUTATION_MASTER_SEED = 69_001
N_PERMUTATIONS = 3
MIN_BASELINE_CORRECT = 3
DONOR_CONSTRUCTION = "target_key_unchanged_target_value_replaced_by_donor_value"


def freeze_intervention_selection() -> dict[str, Any]:
    """Frozen before any 69000 holdout model output is inspected."""
    return {
        "frozen_before_execution": True,
        "does_not_use_margins_logits_cosine_or_desired_outcome": True,
        "eligible": ("bindings whose untouched baseline prediction equals the registered answer"),
        "min_baseline_correct_distinct_bindings": MIN_BASELINE_CORRECT,
        "target": "lowest eligible write index",
        "donor": "next eligible write index != target",
        "unrelated": "next eligible write index distinct from both",
        "ordering": "registered write identity (write_index ascending)",
        "if_fewer_than_three": "NOT_EVALUABLE_BASELINE_CAPACITY",
        "not_evaluable_is_not_nonlocal_surgery_evidence": True,
        "unconditional_baseline_reported_separately": True,
        "donor_construction": DONOR_CONSTRUCTION,
        "physical_adjacency_not_used": True,
        "physical_slot_number_not_used_for_donor_identity": True,
        "does_not_rotate_values_by_physical_occupancy_order": True,
        "registered_intervention_episodes": {
            "variant": "plain",
            "loads": list(INTERVENTION_PLAIN_LOADS),
        },
        "permutation_canary": {
            "n_slots": PERMUTATION_CANARY_LOAD,
            "n_permutations": N_PERMUTATIONS,
            "master_seed": PERMUTATION_MASTER_SEED,
            "identity_excluded": True,
            "regression_canary_only": True,
            "not_architecture_search": True,
        },
        "sibling_interventions": [
            "sham_substitution",
            "slot_erase_others",
            "wrong_valid_whole_e_donor",
            "untouched_slot_identity",
        ],
        "wrong_valid_whole_e_donor_keeps_historical_permute_values": True,
        "stability_tolerance": (
            "unrelated prediction after equals prediction before equals registered answer"
        ),
    }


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
        M01_GOV,
        M01_VARIANT,
        M01_DEV,
        M01_GEOM,
        M01_INTERVENTION,
        M01_S_CONTEXT,
    }
    if int(offset) in reserved:
        raise InvalidConfigError(f"seed offset {offset} collides with prior 8B holdout")
    if 65_000 <= int(offset) <= 65_999:
        raise InvalidConfigError(f"seed offset {offset} collides with E01 namespace band")
    if 66_000 <= int(offset) <= 66_999:
        raise InvalidConfigError(f"seed offset {offset} collides with C01 namespace band")
    if 67_000 <= int(offset) <= 67_999:
        raise InvalidConfigError(f"seed offset {offset} collides with S01 namespace band")
    if 68_000 <= int(offset) <= 68_999:
        raise InvalidConfigError(
            f"seed offset {offset} collides with sealed M01 68000; not governing evidence again"
        )
    if not (69_000 <= int(offset) <= 69_999):
        raise InvalidConfigError(f"M01-R01 seed offset {offset} is outside 69000-69999")
    if R01_HOLDOUT_NAMESPACE in {
        HOLDOUT_NAMESPACE,
        R01_DEV_NAMESPACE,
        M01_HOLDOUT_NAMESPACE,
        M01_DEV_NAMESPACE,
        C01_HOLDOUT_NAMESPACE,
        C01_DEV_NAMESPACE,
        E01_HOLDOUT_NAMESPACE,
        E01_DEV_NAMESPACE,
        S01_HOLDOUT_NAMESPACE,
        S01_DEV_NAMESPACE,
    }:
        raise InvalidConfigError("M01-R01 holdout namespace must be unique")


def r01_seed(offset: int, *, namespace: str) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=namespace)


def blocked_tokens(*, r01_path: Path | None = None, tokenizer: Any | None = None) -> set[int]:
    blocked = m01_blocked_tokens(r01_path=r01_path, tokenizer=tokenizer)
    if tokenizer is not None:
        eligible = eligible_token_ids(tokenizer, blocked=blocked)
        used: set[int] = set()
        for offset, namespace, n in (
            (M01_GOV, M01_HOLDOUT_NAMESPACE, N_POOL),
            (M01_VARIANT, M01_HOLDOUT_NAMESPACE, N_POOL),
            (M01_DEV, M01_DEV_NAMESPACE, N_POOL),
            (M01_S_CONTEXT, M01_HOLDOUT_NAMESPACE, N_S_POOL),
        ):
            pool = m01_sample_pool(
                eligible=eligible,
                seed_hex=m01_seed(offset, namespace=namespace),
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
            digest = r01_seed(GOVERNING_SEED_OFFSET + ep_i, namespace=R01_HOLDOUT_NAMESPACE)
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
            digest = r01_seed(VARIANT_SEED_OFFSET + ep_i, namespace=R01_HOLDOUT_NAMESPACE)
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


def assign_r01_s_context(*, hold_pool: list[int]) -> dict[str, Any]:
    """New 69000 S context distribution for restore nontrivial history."""
    return assign_context_tokens(train_pool=hold_pool, hold_pool=hold_pool)


def iter_r01_s_holdout(assignment: dict[str, Any]) -> list[ContextSchemaEpisode]:
    variants = context_variants()
    episodes: list[ContextSchemaEpisode] = []
    ep_i = 0
    from pom_resa_full.fixtures.g01_d01f2_s01_holdout import build_s01_episode

    for schema_id in range(N_SCHEMAS):
        for k in range(HOLDOUT_PER_SCHEMA):
            digest = r01_seed(S_CONTEXT_OFFSET + ep_i, namespace=R01_HOLDOUT_NAMESPACE)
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
    return m01_reconstruct_s01(tokenizer=tokenizer, r01_path=r01_path)


def s01_squalification_episodes(assignment: dict[str, Any]) -> list[ContextSchemaEpisode]:
    return m01_s01_squalification_episodes(assignment)


def canary_bindings(pool: list[int]) -> dict[str, tuple[BindingEvent, ...]]:
    return m01_canary_bindings(pool)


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
        "holdout_namespace": R01_HOLDOUT_NAMESPACE,
        "development_namespace": R01_DEV_NAMESPACE,
        "governing_seed_offset": GOVERNING_SEED_OFFSET,
        "governing_seed": r01_seed(GOVERNING_SEED_OFFSET, namespace=R01_HOLDOUT_NAMESPACE),
        "variant_seed_offset": VARIANT_SEED_OFFSET,
        "variant_seed": r01_seed(VARIANT_SEED_OFFSET, namespace=R01_HOLDOUT_NAMESPACE),
        "dev_canary_offset": DEV_CANARY_OFFSET,
        "dev_canary_seed": r01_seed(DEV_CANARY_OFFSET, namespace=R01_DEV_NAMESPACE),
        "geometry_dev_offset": GEOMETRY_DEV_OFFSET,
        "geometry_dev_seed": r01_seed(GEOMETRY_DEV_OFFSET, namespace=R01_DEV_NAMESPACE),
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "intervention_seed": r01_seed(INTERVENTION_SEED_OFFSET, namespace=R01_HOLDOUT_NAMESPACE),
        "s_context_offset": S_CONTEXT_OFFSET,
        "s_context_seed": r01_seed(S_CONTEXT_OFFSET, namespace=R01_HOLDOUT_NAMESPACE),
        "n_pool": N_POOL,
        "n_s_pool": N_S_POOL,
        "loads": list(LOADS),
        "e_variants": list(VARIANTS),
        "revision_loads": list(REVISION_LOADS),
        "revision_variants": list(REVISION_VARIANTS),
        "s_variants": list(context_variants()),
        "token_eligibility": (
            "Qwen3-8B tokenizer minus blocked historical/R01/E01/C01/S01/M01-68000 tokens"
        ),
        "frozen_before_execution": True,
        "no_answer_token_selection_based_on_observed_model_success": True,
        "s_qualification_canary": "re_execute_s01_squalification_on_frozen_s_static",
        "s_canary_is_reexecution_not_copied_scores": True,
        "s_69000_context_used_for": "integration_restore_nontrivial_s_history",
        "prior_qualification_fixtures_not_governing_e_cpsi": True,
        "does_not_use_68000_as_governing_evidence": True,
        "intervention_selection": freeze_intervention_selection(),
        "does_not_use_as_governing_evidence": {
            "61000": True,
            "62000_63999": True,
            "r01_64000": True,
            "e01_65000": True,
            "c01_66000": True,
            "s01_67000": True,
            "m01_68000": True,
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
            "no_perfect_32_requirement_added_after_d01": True,
        },
    }
    if e_pool is not None:
        payload["e_pool_n"] = len(e_pool)
    if cpsi_pool is not None:
        payload["cpsi_pool_n"] = len(cpsi_pool)
    if s_assignment is not None:
        payload["s_69000_assignment"] = {
            "schema_a_marker": s_assignment["schema_a_marker"],
            "schema_b_marker": s_assignment["schema_b_marker"],
            "ambiguous_probe_token": s_assignment["ambiguous_probe_token"],
            "all_tokens": s_assignment.get("all_tokens"),
        }
    return payload
