"""G01-D01F4-RI04-D04 fixtures: binding-conditional composed reader.

Collision-free with all prior seed ranges including RI04-D03 80000-80999.
Preferred D04 seed range: 81000-81999.

Does not open 61000. Does not rewrite RI04 through RI04-D03.
Does not train a compiler, history->E writer, or governance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    DECODE_EVAL_FIXTURE_NAME as D03_DECODE_EVAL_FIXTURE_NAME,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    DEV_EVAL_FIXTURE_NAME as D03_DEV_EVAL_FIXTURE_NAME,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    EXCLUSION_RULE_V1,
    HELD_OUT_QUERY_TEMPLATE_SPECS,
    QUERY_TEMPLATE_SPECS,
    reserved_tokenizer_ids,
    token_exclusion_reason,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    QUAL_FIXTURE_NAME as D03_QUAL_FIXTURE_NAME,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    TRAIN_UNIVERSE_FIXTURE_NAME as D03_TRAIN_UNIVERSE_FIXTURE_NAME,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    CANDIDATE_ACC_MIN,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    POM_INHERITED_STATE_CEILING_BYTES,
    SHAM_LOGPROB_TOLERANCE,
    SLOT_SELECTION_MIN,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    TF_PREFIX_TOKENS,
    UNRELATED_PROMPT_MARGIN_MAX,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

D04_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-development-v0.1"
D04_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d04-qualification-v0.1"

PARTITION_SEED_OFFSET = 81_050
ROUTING_DEV_SEED_OFFSET = 81_100
DEV_BANK_SEED_OFFSET = 81_200
FINAL_BANK_SEED_OFFSET = 81_300
DISTRACTOR_SEED_OFFSET = 81_400
SEMANTIC_CRN_SEED_OFFSET = 81_700
WRONG_PERM_SEED_OFFSET = 81_800
RESTORE_SEED_OFFSET = 81_900

SEED_NAMESPACE = "G01-D01F4-RI04-D04"
REGISTERED_REPLICATE_ID = "R0"
SELECTED_M = 1

OCCUPANCIES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
N_BANKS_PER_OCCUPANCY = 4
CANDIDATE_SET_WIDTH = 8
N_UNMATCHED_DEV = 128
N_UNMATCHED_FINAL = 128
N_TRANSFER_CUES_PER_BINDING = 1

MATCHED_RECALL_MIN = 0.95
UNMATCHED_REJECTION_MIN = 0.95
OPEN_SET_NULL_MIN = 0.95
FALSE_MEMORY_ACTIVATION_MAX = 0.05
PERM_INVARIANT_MIN = 0.95
CAUSAL_MIN = CANDIDATE_ACC_MIN
PAYLOAD_ACC_MIN = CANDIDATE_ACC_MIN
ROUTING_SLOT_MIN = 0.95

COMPILER_ARM = "V"
COMPILER_N_ANSWERS = 2048
DEV_COMPILER_N_ANSWERS = 8192

DIRECT_EOPT_OPTIMIZER = "adam"
DIRECT_EOPT_LR = 0.05
DIRECT_EOPT_STEPS = 40
DIRECT_EOPT_INIT = "zeros"
DIRECT_EOPT_WEIGHT_DECAY = 0.0
DIRECT_EOPT_GRAD_CLIP = 1.0

MULTI_SLOT_MIN = 4
MULTI_SLOT_RETRIEVAL_MIN = 0.875

USER_OBSERVED_TOTAL_FUNDED_USD = 125.00
USER_OBSERVED_BALANCE_USD = 14.00
ESTIMATED_CUMULATIVE_CONSUMED_USD = 111.00
ESTIMATED_REMAINING_TO_HARD_STOP_USD = 89.00
BILLING_SOURCE = "user-observed screenshot"
BILLING_NOTE = (
    "estimated_cumulative_consumed_usd and estimated_remaining_to_hard_stop_usd "
    "are arithmetic from funded minus current balance, NOT exact RunPod billed totals"
)

PARTITION_FIXTURE_NAME = "g01_d01f4_ri04_d04_partitions.json"
ROUTING_DEV_BANKS_FIXTURE_NAME = "g01_d01f4_ri04_d04_routing_dev_banks.json"
FINAL_BANKS_FIXTURE_NAME = "g01_d01f4_ri04_d04_final_banks.json"

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 80_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (81_000 <= value <= 81_999):
        raise InvalidConfigError(f"RI04-D04 seed offset {value} is outside preferred 81000-81999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D04 must not open 61000")
    if D04_DEV_NAMESPACE == HOLDOUT_NAMESPACE or D04_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI04-D04 namespaces must not reuse the generic holdout name")
    if D04_DEV_NAMESPACE == D04_QUAL_NAMESPACE:
        raise InvalidConfigError("RI04-D04 development and qualification namespaces must differ")


def d04_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = D04_QUAL_NAMESPACE if qualification else D04_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def matched_binding_count(*, occupancies: tuple[int, ...] = OCCUPANCIES) -> int:
    return int(N_BANKS_PER_OCCUPANCY) * int(sum(occupancies))


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D04",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": D04_DEV_NAMESPACE,
        "qual_namespace": D04_QUAL_NAMESPACE,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "routing_dev_seed_offset": ROUTING_DEV_SEED_OFFSET,
        "dev_bank_seed_offset": DEV_BANK_SEED_OFFSET,
        "final_bank_seed_offset": FINAL_BANK_SEED_OFFSET,
        "distractor_seed_offset": DISTRACTOR_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "wrong_perm_seed_offset": WRONG_PERM_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "occupancies": list(OCCUPANCIES),
        "n_banks_per_occupancy": N_BANKS_PER_OCCUPANCY,
        "candidate_set_width": CANDIDATE_SET_WIDTH,
        "n_unmatched_dev": N_UNMATCHED_DEV,
        "n_unmatched_final": N_UNMATCHED_FINAL,
        "matched_binding_count": matched_binding_count(),
        "compiler_arm": COMPILER_ARM,
        "frozen_compiler_n_answers": COMPILER_N_ANSWERS,
        "development_compiler_n_answers_not_for_final": DEV_COMPILER_N_ANSWERS,
        "query_template_specs": [list(x) for x in QUERY_TEMPLATE_SPECS],
        "held_out_query_template_specs": [list(x) for x in HELD_OUT_QUERY_TEMPLATE_SPECS],
        "does_not_open_61000": True,
        "does_not_rewrite_ri04": True,
        "does_not_rewrite_ri04_d01": True,
        "does_not_rewrite_ri04_d02": True,
        "does_not_rewrite_ri04_d03": True,
        "does_not_train_compiler": True,
        "does_not_use_n8192_for_final": True,
        "answers_are_token_ids": True,
        "no_decode_reencode_roundtrip": True,
        "no_token_text_answer_correctness": True,
        "exclusion_rule_v1": EXCLUSION_RULE_V1,
        "same_eligibility_rule_as_d03": True,
        "null_rule": (
            "if max_occupied_key_cosine >= tau: retrieve cosine-top1 slot; else NULL. "
            "Exactly one scalar tau. No learned gate. No E.value. No answer logits."
        ),
        "tau_selection_rule": (
            "Search scalar tau over observed development max-cosine scores. "
            "Select the LOWEST tau that achieves unmatched NULL/rejection >= 0.95; "
            "among thresholds satisfying that condition, require matched retrieval "
            "recall >= 0.95. If multiple thresholds satisfy both: choose the one "
            "with highest matched recall; tie-break with lowest tau."
        ),
        "final_unopened_until_tau_metrics_gates_frozen": True,
        "forced_mismatch_is_intervention": True,
        "null_is_routing_eligibility_only": True,
        "does_not_solve_governance": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "unrelated_prompt_margin_max": UNRELATED_PROMPT_MARGIN_MAX,
        "no_memory_logit_tolerance": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
        "gates": {
            "candidate_acc_min": PAYLOAD_ACC_MIN,
            "mean_margin_min_nats": MEAN_MARGIN_MIN_NATS,
            "matched_routing_min": ROUTING_SLOT_MIN,
            "open_set_null_min": OPEN_SET_NULL_MIN,
            "false_memory_activation_max": FALSE_MEMORY_ACTIVATION_MAX,
            "matched_recall_min": MATCHED_RECALL_MIN,
            "unmatched_rejection_min": UNMATCHED_REJECTION_MIN,
            "causal_min": CAUSAL_MIN,
            "perm_invariant_min": PERM_INVARIANT_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
            "slot_selection_min": SLOT_SELECTION_MIN,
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


def fixture_path(name: str, *, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / name


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI04-D04 fixture partition drifted")
    return path


def load_d03_blocked_identities(*, root: Path | None = None) -> dict[str, set[int]]:
    """Collect D03 answer and cue identities that D04 FINAL must not overlap."""
    base = partition_root(FixturePartition.DEV, root or repo_root())
    answers: set[int] = set()
    cues: set[int] = set()
    train = json.loads((base / D03_TRAIN_UNIVERSE_FIXTURE_NAME).read_text(encoding="utf-8"))
    for rec in train["records"]:
        answers.add(int(rec["answer_token_id"]))
        for cue in rec["cue_token_ids"]:
            cues.add(int(cue))
    decode = json.loads((base / D03_DECODE_EVAL_FIXTURE_NAME).read_text(encoding="utf-8"))
    for tid in decode["token_ids"]:
        answers.add(int(tid))
    for name in (D03_DEV_EVAL_FIXTURE_NAME, D03_QUAL_FIXTURE_NAME):
        payload = json.loads((base / name).read_text(encoding="utf-8"))
        for bank in payload["banks"]:
            for item in bank["items"]:
                answers.add(int(item["answer_token_id"]))
                cues.add(int(item["cue_token_id"]))
                cues.add(int(item["transfer_cue_token_id"]))
    return {"answers": answers, "cues": cues}


__all__ = [
    "CANDIDATE_ACC_MIN",
    "CANDIDATE_SET_WIDTH",
    "COMPILER_ARM",
    "COMPILER_N_ANSWERS",
    "D04_DEV_NAMESPACE",
    "D04_QUAL_NAMESPACE",
    "DEV_COMPILER_N_ANSWERS",
    "EMBEDDING_INTERFACE_MAX_ABS_LOGIT",
    "EXCLUSION_RULE_V1",
    "EXPECTED_E_BYTES",
    "EXPECTED_S_BYTES",
    "EXPECTED_TOTAL_BYTES",
    "HELD_OUT_QUERY_TEMPLATE_SPECS",
    "MEAN_MARGIN_MIN_NATS",
    "N_BANKS_PER_OCCUPANCY",
    "N_UNMATCHED_DEV",
    "N_UNMATCHED_FINAL",
    "OCCUPANCIES",
    "OPEN_SET_NULL_MIN",
    "PARTITION_SEED_OFFSET",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "QUERY_TEMPLATE_SPECS",
    "ROUTING_SLOT_MIN",
    "SELECTED_M",
    "SHAM_LOGPROB_TOLERANCE",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "UNRELATED_PROMPT_MARGIN_MAX",
    "assert_offset_collision_free",
    "d04_seed",
    "freeze_generator_registration",
    "load_d03_blocked_identities",
    "matched_binding_count",
    "reserved_tokenizer_ids",
    "token_exclusion_reason",
]
