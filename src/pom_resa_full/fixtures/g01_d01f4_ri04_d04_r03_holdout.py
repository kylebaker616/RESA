"""G01-D01F4-RI04-D04-R03 fixtures: sham semantics and compiler generality.

Collision-free with all prior seed ranges including RI04-D04-R02 83000-83999.
Preferred R03 seed range: 84000-84999.

Does not open 61000. Does not rewrite RI04 through RI04-D04-R02.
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
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    CANARY_IDS as R01_CANARY_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    D04_EXPOSED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    FINAL_IDS as R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    CALIBRATION_IDS as R02_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FINAL_IDS as R02_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    MULTI_SLOT_IDS as R02_MULTI_SLOT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    UNMATCHED_IDS as R02_UNMATCHED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    donor_direction_pairs as r02_donor_direction_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    DIRECT_TOKEN_GRAD_CLIP,
    DIRECT_TOKEN_LR,
    DIRECT_TOKEN_STEPS,
    DIRECT_TOKEN_WEIGHT_DECAY,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed

R03_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r03-development-v0.1"
R03_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-r03-qualification-v0.1"

PARTITION_SEED_OFFSET = 84_050
CALIBRATION_SEED_OFFSET = 84_100
NONCE_CANARY_SEED_OFFSET = 84_150
SEMANTIC_CRN_SEED_OFFSET = 84_200
DONOR_PAIR_SEED_OFFSET = 84_250
SHAM_SEED_OFFSET = 84_300
RANDOM_E_SEED_OFFSET = 84_350
BOOTSTRAP_SEED_OFFSET = 84_400
RESTORE_SEED_OFFSET = 84_450
REVISION_SEED_OFFSET = 84_500
BANK_ASSIGN_SEED_OFFSET = 84_550
DONOR_DIRECTION_SEED_OFFSET = 84_600
N_REPEAT_SEED_OFFSET = 84_650
CAL_RANDOM_REPLICATE_SEED_OFFSET = 84_700

SEED_NAMESPACE = "G01-D01F4-RI04-D04-R03"
REGISTERED_REPLICATE_ID = "R0"

DIAGNOSTIC_STRATA: tuple[str, ...] = ("hallucination", "inertia", "number_game", "unclear")
CALIBRATION_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(73, 81))
DEVELOPMENT_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(81, 89))
FINAL_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(89, 105))
MULTI_SLOT_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(105, 125))
UNMATCHED_IDS: tuple[str, ...] = tuple(f"{i:04d}" for i in range(125, 129))
N_CALIBRATION_PER_STRATUM = 8
N_DEV_PER_STRATUM = 8
N_FINAL_PER_STRATUM = 16
N_CALIBRATION = N_CALIBRATION_PER_STRATUM * len(DIAGNOSTIC_STRATA)
N_DEVELOPMENT = N_DEV_PER_STRATUM * len(DIAGNOSTIC_STRATA)
N_FINAL = N_FINAL_PER_STRATUM * len(DIAGNOSTIC_STRATA)

N_SHAM_CALIBRATION = 4
N_N_REPEAT = 4
N_RANDOM_CALIBRATION = 4
N_DONOR_DIRECTION_PAIRS = 32
DONOR_DIRECTION_PASS_FRAC = 0.875
STRATUM_POSITIVE_FRAC_MIN = 0.50
EPS_FLOOR = 1.0e-3
PERCENTILE_Q = 0.95
SHAM_HANDLING_UNSTABLE_MAX_P95 = 0.05
COMPACT_ROUTING_MIN = 0.95
FINAL_ROUTING_MIN = 0.95
MULTI_SLOT_ROUTING_MIN = 0.95
OPEN_SET_NULL_MIN = 0.95
CATASTROPHIC_DROP_FRAC = 0.50
LOADS: tuple[int, ...] = (4, 8, 16)
N_BANKS_LOAD4 = 4
N_BANKS_LOAD8 = 4
N_BANKS_LOAD16 = 2

ABS_DELTA_DENOMINATOR_GUARD = 1.0e-6
BOOTSTRAP_N = 1000
BOOTSTRAP_CI = 0.95

R02_EPSILON_SEMANTIC = 1.4837092161178578
R02_PRIMARY_PRESERVED = "SEMANTIC_EFFECT_COVERAGE_FAILURE"

REVISION_PREFIX = "REVISION: "
FROZEN_TAU = 0.9629427194595337
EXPECTED_COMPILER_SHA256 = "0ad8a804ce72e35eda769eb48d595847705440aada6769d170c5fef10e514fac"
FORBIDDEN_COMPILER_N8192_SHA256 = "45fb56d6aa215b314db52927a40e33bf704b48dfa61470a9f1c1e5daa5033d4b"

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
    (64_000, 83_999),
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

DIAGNOSIS_A = "SHAM_STATE_PRESERVED_METRIC_REFERENCE_ERROR"
DIAGNOSIS_B = "SHAM_CONTROL_IMPLEMENTATION_MISMATCH"
DIAGNOSIS_C = "R02_SHAM_CALIBRATION_DIAGNOSIS_NOT_REPRODUCED"


def donor_direction_pairs() -> tuple[dict[str, Any], ...]:
    """Reuse R02 templates: hashed, never scored, never outcome-selected."""
    return r02_donor_direction_pairs()


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (84_000 <= value <= 84_999):
        raise InvalidConfigError(
            f"RI04-D04-R03 seed offset {value} is outside preferred 84000-84999"
        )
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D04-R03 must not open 61000")
    if R03_DEV_NAMESPACE == HOLDOUT_NAMESPACE or R03_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("R03 namespaces must not reuse the generic holdout name")
    if R03_DEV_NAMESPACE == R03_QUAL_NAMESPACE:
        raise InvalidConfigError("R03 development and qualification namespaces must differ")


def r03_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = R03_QUAL_NAMESPACE if qualification else R03_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D04-R03",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": R03_DEV_NAMESPACE,
        "qual_namespace": R03_QUAL_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "calibration_seed_offset": CALIBRATION_SEED_OFFSET,
        "nonce_canary_seed_offset": NONCE_CANARY_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "donor_pair_seed_offset": DONOR_PAIR_SEED_OFFSET,
        "sham_seed_offset": SHAM_SEED_OFFSET,
        "random_e_seed_offset": RANDOM_E_SEED_OFFSET,
        "bootstrap_seed_offset": BOOTSTRAP_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "revision_seed_offset": REVISION_SEED_OFFSET,
        "bank_assign_seed_offset": BANK_ASSIGN_SEED_OFFSET,
        "donor_direction_seed_offset": DONOR_DIRECTION_SEED_OFFSET,
        "n_repeat_seed_offset": N_REPEAT_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "d04_exposed_ids": list(D04_EXPOSED_IDS),
        "r01_final_ids": list(R01_FINAL_IDS),
        "r01_canary_ids": list(R01_CANARY_IDS),
        "r02_calibration_ids": list(R02_CALIBRATION_IDS),
        "r02_final_ids": list(R02_FINAL_IDS),
        "r02_multi_slot_ids": list(R02_MULTI_SLOT_IDS),
        "r02_unmatched_ids": list(R02_UNMATCHED_IDS),
        "calibration_ids": list(CALIBRATION_IDS),
        "development_ids": list(DEVELOPMENT_IDS),
        "final_ids": list(FINAL_IDS),
        "multi_slot_ids": list(MULTI_SLOT_IDS),
        "unmatched_ids": list(UNMATCHED_IDS),
        "strata": list(DIAGNOSTIC_STRATA),
        "n_calibration": N_CALIBRATION,
        "n_development": N_DEVELOPMENT,
        "n_final": N_FINAL,
        "n_donor_direction_pairs": N_DONOR_DIRECTION_PAIRS,
        "n_sham_calibration": N_SHAM_CALIBRATION,
        "n_n_repeat": N_N_REPEAT,
        "n_random_calibration": N_RANDOM_CALIBRATION,
        "loads": list(LOADS),
        "n_banks_load4": N_BANKS_LOAD4,
        "n_banks_load8": N_BANKS_LOAD8,
        "n_banks_load16": N_BANKS_LOAD16,
        "compiler_arm": COMPILER_ARM,
        "frozen_compiler_n_answers": COMPILER_N_ANSWERS,
        "development_compiler_n_answers_not_for_final": DEV_COMPILER_N_ANSWERS,
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "does_not_open_61000": True,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_d04_r01": True,
        "does_not_rewrite_d04_r02": True,
        "does_not_train_compiler": True,
        "does_not_use_n8192": True,
        "does_not_redesign_e": True,
        "does_not_increase_m": True,
        "does_not_train_context_distillation": True,
        "calibration_never_in_final": True,
        "development_never_in_final": True,
        "epsilon_uses_sham_minus_e_never_sham_minus_n": True,
        "random_cannot_define_nuisance": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "no_memory_logit_tolerance": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
        "abs_delta_denominator_guard": ABS_DELTA_DENOMINATOR_GUARD,
        "eps_floor": EPS_FLOOR,
        "sham_handling_unstable_max_p95": SHAM_HANDLING_UNSTABLE_MAX_P95,
        "gates": {
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
            "compact_routing_min": COMPACT_ROUTING_MIN,
            "final_routing_min": FINAL_ROUTING_MIN,
            "multi_slot_routing_min": MULTI_SLOT_ROUTING_MIN,
            "open_set_null_min": OPEN_SET_NULL_MIN,
            "stratum_positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
            "donor_direction_pass_frac": DONOR_DIRECTION_PASS_FRAC,
            "catastrophic_drop_frac": CATASTROPHIC_DROP_FRAC,
        },
        "direct_eopt": {
            "optimizer": DIRECT_EOPT_OPTIMIZER,
            "lr": DIRECT_EOPT_LR,
            "steps": DIRECT_EOPT_STEPS,
            "init": DIRECT_EOPT_INIT,
            "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
            "grad_clip": DIRECT_EOPT_GRAD_CLIP,
            "optimizes_canonical_e_value_only": True,
            "no_compiler_optimization": True,
            "no_model_weight_optimization": True,
            "past_history_only": True,
            "no_public_final_trigger": True,
            "no_future_query": True,
            "no_future_gold": True,
        },
        "direct_m1_oracle": {
            "lr": DIRECT_TOKEN_LR,
            "steps": DIRECT_TOKEN_STEPS,
            "weight_decay": DIRECT_TOKEN_WEIGHT_DECAY,
            "grad_clip": DIRECT_TOKEN_GRAD_CLIP,
            "m": 1,
            "no_e_compiler": True,
            "budget_not_enlarged": True,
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
    "BILLING_NOTE",
    "BILLING_SOURCE",
    "BOOTSTRAP_N",
    "BOOTSTRAP_SEED_OFFSET",
    "CALIBRATION_IDS",
    "CATASTROPHIC_DROP_FRAC",
    "COMPACT_ROUTING_MIN",
    "COMPILER_ARM",
    "COMPILER_N_ANSWERS",
    "DEV_COMPILER_N_ANSWERS",
    "DEVELOPMENT_IDS",
    "DIAGNOSIS_A",
    "DIAGNOSIS_B",
    "DIAGNOSIS_C",
    "DIAGNOSTIC_STRATA",
    "DONOR_DIRECTION_PASS_FRAC",
    "EMBEDDING_INTERFACE_MAX_ABS_LOGIT",
    "EPS_FLOOR",
    "ESTIMATED_CUMULATIVE_CONSUMED_USD",
    "ESTIMATED_REMAINING_TO_HARD_STOP_USD",
    "EXPECTED_COMPILER_SHA256",
    "EXPECTED_E_BYTES",
    "EXPECTED_S_BYTES",
    "EXPECTED_TOTAL_BYTES",
    "FINAL_IDS",
    "FINAL_ROUTING_MIN",
    "FORBIDDEN_COMPILER_N8192_SHA256",
    "FORBIDDEN_RESTORE_FIELDS",
    "FROZEN_TAU",
    "LOADS",
    "MULTI_SLOT_IDS",
    "MULTI_SLOT_ROUTING_MIN",
    "N_BANKS_LOAD16",
    "N_BANKS_LOAD4",
    "N_BANKS_LOAD8",
    "N_CALIBRATION",
    "N_DEVELOPMENT",
    "N_FINAL",
    "N_N_REPEAT",
    "N_RANDOM_CALIBRATION",
    "N_SHAM_CALIBRATION",
    "OPEN_SET_NULL_MIN",
    "PERCENTILE_Q",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "R02_EPSILON_SEMANTIC",
    "R02_PRIMARY_PRESERVED",
    "RANDOM_E_SEED_OFFSET",
    "REVISION_PREFIX",
    "SELECTED_M",
    "SEMANTIC_CRN_SEED_OFFSET",
    "SHAM_HANDLING_UNSTABLE_MAX_P95",
    "STRATUM_POSITIVE_FRAC_MIN",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "UNMATCHED_IDS",
    "USER_OBSERVED_BALANCE_USD",
    "USER_OBSERVED_TOTAL_FUNDED_USD",
    "assert_offset_collision_free",
    "donor_direction_pairs",
    "freeze_generator_registration",
    "r03_seed",
]
