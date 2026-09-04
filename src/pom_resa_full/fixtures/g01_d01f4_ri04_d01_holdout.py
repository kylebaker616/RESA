"""G01-D01F4-RI04-D01 fixtures: continuous memory token compiler autopsy.

Collision-free with all prior seed ranges including RI04 77000-77999.
Preferred D01 seed range: 78000-78999.

Does not open 61000. Does not rewrite RI04 banks. Qualification cue IDs and
answer IDs are disjoint from training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import (
    N_BINDINGS,
    build_banks,
    encode_plain,
    render_query_text,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_holdout import (
    CANDIDATE_ACC_MIN,
    CANONICAL_QUERY_TEMPLATE,
    DIRECT_TOKEN_GRAD_CLIP,
    DIRECT_TOKEN_INIT,
    DIRECT_TOKEN_LR,
    DIRECT_TOKEN_OPTIMIZER,
    DIRECT_TOKEN_STEPS,
    DIRECT_TOKEN_WEIGHT_DECAY,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    PARAPHRASE_TEMPLATES,
    POM_INHERITED_STATE_CEILING_BYTES,
    SHAM_LOGPROB_TOLERANCE,
    SLOT_SELECTION_MIN,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    TF_PREFIX_TOKENS,
    UNRELATED_PROMPT_MARGIN_MAX,
    render_canonical_query,
    render_paraphrase,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

D01_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d01-development-v0.1"
D01_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d01-qualification-v0.1"

FACTORIAL_SEED_OFFSET = 78_050
TRAIN_POOL_SEED_OFFSET = 78_100
QUAL_SEED_OFFSET = 78_200
ORACLE_OPT_SEED_OFFSET = 78_300
COMPILER_TRAIN_SEED_OFFSET = 78_400
TASK6_INIT_SEED_OFFSET = 78_500
SEMANTIC_CRN_SEED_OFFSET = 78_600
WRONG_PERM_SEED_OFFSET = 78_700
INTERVENTION_SEED_OFFSET = 78_800
RESTORE_SEED_OFFSET = 78_900

N_FACTOR_CUES = 4
N_FACTOR_ANSWERS = 4
N_UNRELATED_BINDINGS = 4
N_TRAIN_BANKS = 16
N_QUAL_BANKS = 4
N_TASK6_BINDINGS = 8
N_INDEPENDENT_INITS = 4
MIN_QUAL_EVALUATIONS = N_BINDINGS * N_QUAL_BANKS
SEED_NAMESPACE = "G01-D01F4-RI04-D01"
REGISTERED_REPLICATE_ID = "R0"
SELECTED_M = 1

FACTORIAL_FIXTURE_NAME = "g01_d01f4_ri04_d01_factorial_panel.json"
TRAIN_POOL_FIXTURE_NAME = "g01_d01f4_ri04_d01_compiler_train_pool.json"
QUAL_FIXTURE_NAME = "g01_d01f4_ri04_d01_compiler_qual_association_banks.json"

COMPILER_ARMS: tuple[str, ...] = ("V", "K", "KV")
COMPILER_ACTIVATION = "silu"
COMPILER_BIAS = False
COMPILER_USE_RMSNORM = True
COMPILER_OPTIMIZER = "adam"
COMPILER_LR = 1.0e-3
COMPILER_STEPS = 400
COMPILER_WEIGHT_DECAY = 0.0
COMPILER_GRAD_CLIP = 1.0
ORACLE_REPRESENTATION_LOSS_WEIGHT = 0.0

COMPILER_TRAIN_QUERY_TEMPLATES: tuple[str, ...] = (
    CANONICAL_QUERY_TEMPLATE,
    PARAPHRASE_TEMPLATES[0],
    PARAPHRASE_TEMPLATES[1],
)
COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES: tuple[str, ...] = (
    "ask {cue} -> ",
    "find {cue} -> ",
)

OCCUPANCY_CHOICES: tuple[int, ...] = (1, 2, 4, 8)

DIRECT_EOPT_OPTIMIZER = "adam"
DIRECT_EOPT_LR = 0.05
DIRECT_EOPT_STEPS = 40
DIRECT_EOPT_INIT = "zeros"
DIRECT_EOPT_WEIGHT_DECAY = 0.0
DIRECT_EOPT_GRAD_CLIP = 1.0

MULTI_SLOT_MAX = 4
MULTI_SLOT_RETRIEVAL_MIN = 0.875
NO_MEMORY_ACC_MAX = 0.25

TASK6_BEHAVIORAL_COSINE_MAX = 0.50
TASK6_EQUIV_ACC_MIN = 0.875

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 77_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (78_000 <= value <= 78_999):
        raise InvalidConfigError(f"RI04-D01 seed offset {value} is outside preferred 78000-78999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D01 must not open 61000")
    if D01_DEV_NAMESPACE == HOLDOUT_NAMESPACE or D01_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI04-D01 namespaces must not reuse the generic holdout name")
    if D01_DEV_NAMESPACE == D01_QUAL_NAMESPACE:
        raise InvalidConfigError("RI04-D01 development and qualification namespaces must differ")


def d01_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = D01_QUAL_NAMESPACE if qualification else D01_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D01",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": D01_DEV_NAMESPACE,
        "qual_namespace": D01_QUAL_NAMESPACE,
        "factorial_seed_offset": FACTORIAL_SEED_OFFSET,
        "train_pool_seed_offset": TRAIN_POOL_SEED_OFFSET,
        "qual_seed_offset": QUAL_SEED_OFFSET,
        "oracle_opt_seed_offset": ORACLE_OPT_SEED_OFFSET,
        "compiler_train_seed_offset": COMPILER_TRAIN_SEED_OFFSET,
        "task6_init_seed_offset": TASK6_INIT_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "wrong_perm_seed_offset": WRONG_PERM_SEED_OFFSET,
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "n_factor_cues": N_FACTOR_CUES,
        "n_factor_answers": N_FACTOR_ANSWERS,
        "n_unrelated_bindings": N_UNRELATED_BINDINGS,
        "n_train_banks": N_TRAIN_BANKS,
        "n_qual_banks": N_QUAL_BANKS,
        "n_bindings": N_BINDINGS,
        "min_qual_evaluations": MIN_QUAL_EVALUATIONS,
        "n_task6_bindings": N_TASK6_BINDINGS,
        "n_independent_inits": N_INDEPENDENT_INITS,
        "occupancy_choices": list(OCCUPANCY_CHOICES),
        "task1_paraphrase_templates": list(PARAPHRASE_TEMPLATES),
        "compiler_train_query_templates": list(COMPILER_TRAIN_QUERY_TEMPLATES),
        "compiler_held_out_paraphrase_templates": list(COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES),
        "canonical_query_template": CANONICAL_QUERY_TEMPLATE,
        "does_not_open_61000": True,
        "does_not_rewrite_ri04": True,
        "winner_rule": "V preferred over KV if both pass; KV allowed if V fails and KV passes",
        "oracle_representation_loss_weight": ORACLE_REPRESENTATION_LOSS_WEIGHT,
        "oracle_representation_loss_used": False,
        "no_checkpoint_selection_after_qualification": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "unrelated_prompt_margin_max": UNRELATED_PROMPT_MARGIN_MAX,
        "gates": {
            "candidate_acc_min": CANDIDATE_ACC_MIN,
            "mean_margin_min_nats": MEAN_MARGIN_MIN_NATS,
            "slot_selection_min": SLOT_SELECTION_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
        },
        "direct_token_opt": {
            "optimizer": DIRECT_TOKEN_OPTIMIZER,
            "lr": DIRECT_TOKEN_LR,
            "steps": DIRECT_TOKEN_STEPS,
            "init": DIRECT_TOKEN_INIT,
            "grad_clip": DIRECT_TOKEN_GRAD_CLIP,
            "weight_decay": DIRECT_TOKEN_WEIGHT_DECAY,
            "procedure": "exact sealed RI04 direct-token procedure",
        },
        "compiler": {
            "arms": list(COMPILER_ARMS),
            "activation": COMPILER_ACTIVATION,
            "bias": COMPILER_BIAS,
            "use_rmsnorm": COMPILER_USE_RMSNORM,
            "optimizer": COMPILER_OPTIMIZER,
            "lr": COMPILER_LR,
            "steps": COMPILER_STEPS,
            "weight_decay": COMPILER_WEIGHT_DECAY,
            "grad_clip": COMPILER_GRAD_CLIP,
            "matched_training_budget": True,
            "no_query_conditioning": True,
        },
        "direct_eopt": {
            "optimizer": DIRECT_EOPT_OPTIMIZER,
            "lr": DIRECT_EOPT_LR,
            "steps": DIRECT_EOPT_STEPS,
            "init": DIRECT_EOPT_INIT,
            "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
            "grad_clip": DIRECT_EOPT_GRAD_CLIP,
        },
    }


def fixture_path(name: str, *, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / name


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI04-D01 fixture partition drifted")
    return path


def load_banks(path: Path, *, role: str, root: Path | None = None) -> list[dict[str, Any]]:
    payload = open_fixture(path, command_role=role, root=root)
    banks = payload.get("banks")
    if not isinstance(banks, list) or len(banks) < 1:
        raise InvalidConfigError("RI04-D01 fixture must contain at least 1 bank")
    return [dict(bank) for bank in banks]


def banks_payload(
    banks: list[dict[str, Any]],
    *,
    partition: FixturePartition,
    namespace: str,
    seed_offset: int,
    seed: str,
    role: str,
    kind: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "partition": partition.value,
        "track": "resa-full",
        "work_package": "G01-D01F4-RI04-D01",
        "kind": kind,
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_banks": len(banks),
        "n_bindings_per_bank": N_BINDINGS,
        "note": (
            "Fresh G01-D01F4-RI04-D01 development/qualification banks. "
            "Not confirmatory. Not promoted. Not a MemoryTrap trigger. "
            "Disjoint from RI04 qualification."
        ),
        "banks": banks,
    }
    if extra:
        payload.update(extra)
    return payload


__all__ = [
    "N_BINDINGS",
    "build_banks",
    "encode_plain",
    "render_query_text",
    "render_canonical_query",
    "render_paraphrase",
    "assert_offset_collision_free",
    "d01_seed",
    "freeze_generator_registration",
    "CANDIDATE_ACC_MIN",
    "DIRECT_TOKEN_GRAD_CLIP",
    "DIRECT_TOKEN_LR",
    "DIRECT_TOKEN_STEPS",
    "EXPECTED_E_BYTES",
    "EXPECTED_S_BYTES",
    "EXPECTED_TOTAL_BYTES",
    "MEAN_MARGIN_MIN_NATS",
    "POM_INHERITED_STATE_CEILING_BYTES",
    "SHAM_LOGPROB_TOLERANCE",
    "SLOT_SELECTION_MIN",
    "TF_MEAN_DELTA_MIN",
    "TF_POSITIVE_FRAC_MIN",
    "TF_PREFIX_TOKENS",
    "UNRELATED_PROMPT_MARGIN_MAX",
]
