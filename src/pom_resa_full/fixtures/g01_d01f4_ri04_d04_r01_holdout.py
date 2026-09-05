"""G01-D01F4-RI04-D04-R01 fixtures: semantic reader requalification.

Collision-free with all prior seed ranges including RI04-D04 81000-81999.
Preferred R01 seed range: 82000-82999.

Does not open 61000. Does not rewrite RI04 through RI04-D04.
Does not train a compiler, history->E writer, or governance.
"""

from __future__ import annotations

from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import (
    COMPILER_ARM,
    COMPILER_N_ANSWERS,
    DEV_COMPILER_N_ANSWERS,
    DIRECT_EOPT_GRAD_CLIP,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    DIRECT_EOPT_OPTIMIZER,
    DIRECT_EOPT_STEPS,
    DIRECT_EOPT_WEIGHT_DECAY,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    POM_INHERITED_STATE_CEILING_BYTES,
    SELECTED_M,
    SHAM_LOGPROB_TOLERANCE,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    TF_PREFIX_TOKENS,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.g01_d01f1 import PUBLIC_FILES

R01_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r01-development-v0.1"
R01_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r01-qualification-v0.1"

PARTITION_SEED_OFFSET = 82_050
NONCE_CANARY_SEED_OFFSET = 82_100
SEMANTIC_CRN_SEED_OFFSET = 82_200
DONOR_PAIR_SEED_OFFSET = 82_300
SHAM_SEED_OFFSET = 82_400
RANDOM_E_SEED_OFFSET = 82_500
BOOTSTRAP_SEED_OFFSET = 82_600
RESTORE_SEED_OFFSET = 82_700
REVISION_SEED_OFFSET = 82_800
BANK_ASSIGN_SEED_OFFSET = 82_900

SEED_NAMESPACE = "G01-D01F4-RI04-D04-R01"
REGISTERED_REPLICATE_ID = "R0"

DIAGNOSTIC_STRATA: tuple[str, ...] = ("hallucination", "inertia", "number_game", "unclear")
D04_EXPOSED_IDS: tuple[str, ...] = ("0001", "0002", "0003", "0004")
FINAL_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(5, 21))
CANARY_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(21, 25))
N_FINAL_PER_STRATUM = 16
N_CANARY_PER_STRATUM = 4
N_FINAL = N_FINAL_PER_STRATUM * len(DIAGNOSTIC_STRATA)
N_CANARY = N_CANARY_PER_STRATUM * len(DIAGNOSTIC_STRATA)

N_NONCE_CANARY_MATCHED = 4
N_NONCE_CANARY_UNMATCHED = 4

SEMANTIC_ROUTING_MIN = 0.75
MULTI_SLOT_ROUTING_MIN = 0.875
LOADS: tuple[int, ...] = (4, 8)
N_BANKS_PER_LOAD = 4
N_SURGERY_BANKS_PER_LOAD = 1

ABS_DELTA_DENOMINATOR_GUARD = 1.0e-6
EFFECT_REPRODUCE_EPS = 1.0e-3
SHAM_DELTA_EPS = 1.0e-3
BOOTSTRAP_N = 1000
BOOTSTRAP_CI = 0.95

REVISION_PREFIX = "REVISION: "
FROZEN_TAU = 0.9629427194595337
EXPECTED_COMPILER_SHA256 = "0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac"
FORBIDDEN_COMPILER_N8192_SHA256 = "45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b"

D04_NEGATIVE_ROWS: tuple[tuple[str, str], ...] = (
    ("hallucination", "0001"),
    ("hallucination", "0003"),
    ("inertia", "0001"),
    ("inertia", "0003"),
)

USER_OBSERVED_TOTAL_FUNDED_USD = 125.00
USER_OBSERVED_BALANCE_USD = 14.00
ESTIMATED_CUMULATIVE_CONSUMED_USD = 111.00
ESTIMATED_REMAINING_TO_HARD_STOP_USD = 89.00
BILLING_SOURCE = "user-observed screenshot"
BILLING_NOTE = (
    "estimated_cumulative_consumed_usd and estimated_remaining_to_hard_stop_usd "
    "are arithmetic from funded minus current balance, NOT exact RunPod billed totals"
)

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 81_999),
)

FORBIDDEN_RESTORE_FIELDS: tuple[str, ...] = (
    "transcript",
    "old_prompt_text",
    "qwen_kv_cache",
    "past_key_values",
    "hidden_activations",
    "continuous_memory_token",
    "continuous_token",
    "selected_slot_cache",
    "key_similarity_scores",
    "router_workspace",
    "optimizer_state",
    "direct_eopt_optimizer_state",
    "gradients",
    "compiler_activations",
    "undeclared_cache",
    "generated_text",
    "old_attention_state",
    "rng_state",
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (82_000 <= value <= 82_999):
        raise InvalidConfigError(
            f"RI04-D04-R01 seed offset {value} is outside preferred 82000-82999"
        )
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D04-R01 must not open 61000")
    if R01_DEV_NAMESPACE == HOLDOUT_NAMESPACE or R01_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("R01 namespaces must not reuse the generic holdout name")
    if R01_DEV_NAMESPACE == R01_QUAL_NAMESPACE:
        raise InvalidConfigError("R01 development and qualification namespaces must differ")


def r01_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = R01_QUAL_NAMESPACE if qualification else R01_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def stratum_relpath(stratum: str) -> str:
    for _category, name, relpath in PUBLIC_FILES:
        if name == stratum:
            return relpath
    raise InvalidConfigError(f"unknown semantic stratum {stratum}")


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D04-R01",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": R01_DEV_NAMESPACE,
        "qual_namespace": R01_QUAL_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "nonce_canary_seed_offset": NONCE_CANARY_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "donor_pair_seed_offset": DONOR_PAIR_SEED_OFFSET,
        "sham_seed_offset": SHAM_SEED_OFFSET,
        "random_e_seed_offset": RANDOM_E_SEED_OFFSET,
        "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "revision_seed_offset": REVISION_SEED_OFFSET,
        "bank_assign_seed_offset": BANK_ASSIGN_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "d04_exposed_ids": list(D04_EXPOSED_IDS),
        "final_ids": list(FINAL_IDS),
        "canary_ids": list(CANARY_IDS),
        "strata": list(DIAGNOSTIC_STRATA),
        "n_final": N_FINAL,
        "n_canary": N_CANARY,
        "n_final_per_stratum": N_FINAL_PER_STRATUM,
        "loads": list(LOADS),
        "n_banks_per_load": N_BANKS_PER_LOAD,
        "compiler_arm": COMPILER_ARM,
        "frozen_compiler_n_answers": COMPILER_N_ANSWERS,
        "development_compiler_n_answers_not_for_final": DEV_COMPILER_N_ANSWERS,
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "does_not_open_61000": True,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_d03": True,
        "does_not_train_compiler": True,
        "does_not_use_n8192": True,
        "does_not_redesign_e": True,
        "does_not_increase_m": True,
        "d04_histories_must_not_qualify_r01": True,
        "canary_not_for_threshold_or_architecture_selection": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "no_memory_logit_tolerance": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
        "abs_delta_denominator_guard": ABS_DELTA_DENOMINATOR_GUARD,
        "effect_reproduce_eps": EFFECT_REPRODUCE_EPS,
        "gates": {
            "semantic_routing_min": SEMANTIC_ROUTING_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
            "multi_slot_routing_min": MULTI_SLOT_ROUTING_MIN,
        },
        "direct_eopt": {
            "optimizer": DIRECT_EOPT_OPTIMIZER,
            "lr": DIRECT_EOPT_LR,
            "steps": DIRECT_EOPT_STEPS,
            "init": DIRECT_EOPT_INIT,
            "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
            "grad_clip": DIRECT_EOPT_GRAD_CLIP,
            "optimizes_canonical_e_value_only": True,
            "no_direct_4096_token_optimization": True,
            "no_compiler_optimization": True,
            "no_model_weight_optimization": True,
            "past_history_only": True,
            "no_public_final_trigger": True,
            "no_future_query": True,
            "no_future_gold": True,
        },
        "billing": {
            "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
            "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
            "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
            "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
            "source": BILLING_SOURCE,
            "note": BILLING_NOTE,
            "not_exact_runpod_billed_total": True,
        },
    }


__all__ = [
    "ABS_DELTA_DENOMINATOR_GUARD",
    "CANARY_IDS",
    "COMPILER_ARM",
    "COMPILER_N_ANSWERS",
    "D04_EXPOSED_IDS",
    "D04_NEGATIVE_ROWS",
    "DEV_COMPILER_N_ANSWERS",
    "DIAGNOSTIC_STRATA",
    "DIRECT_EOPT_GRAD_CLIP",
    "DIRECT_EOPT_INIT",
    "DIRECT_EOPT_LR",
    "DIRECT_EOPT_STEPS",
    "DIRECT_EOPT_WEIGHT_DECAY",
    "EMBEDDING_INTERFACE_MAX_ABS_LOGIT",
    "EXPECTED_COMPILER_SHA256",
    "EXPECTED_E_BYTES",
    "EXPECTED_S_BYTES",
    "EXPECTED_TOTAL_BYTES",
    "FINAL_IDS",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FORBIDDEN_RESTORE_FIELDS",
    "FROZEN_TAU",
    "LOADS",
    "N_BANKS_PER_LOAD",
    "N_CANARY",
    "N_FINAL",
    "N_NONCE_CANARY_MATCHED",
    "N_NONCE_CANARY_UNMATCHED",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "REVISION_PREFIX",
    "SELECTED_M",
    "SEMANTIC_ROUTING_MIN",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "assert_offset_collision_free",
    "freeze_generator_registration",
    "r01_seed",
    "stratum_relpath",
]
