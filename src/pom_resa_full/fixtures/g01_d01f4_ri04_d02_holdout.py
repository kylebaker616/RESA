"""G01-D01F4-RI04-D02 fixtures: compact-E decodability and compiler scaling.

Collision-free with all prior seed ranges including RI04-D01 78000-78999.
Preferred D02 seed range: 79000-79999.

Does not open 61000. Does not rewrite RI04 or RI04-D01 banks. Qualification
cue IDs and answer IDs are disjoint from every development set. The FINAL
qualification bank is not evaluated until a training scale is frozen.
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

D02_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-d02-development-v0.1"
D02_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-d02-qualification-v0.1"

TASK1_SEED_OFFSET = 79_050
DECODE_TRAIN_SEED_OFFSET = 79_100
DECODE_EVAL_SEED_OFFSET = 79_150
TRAIN_UNIVERSE_SEED_OFFSET = 79_200
DEV_EVAL_SEED_OFFSET = 79_300
QUAL_SEED_OFFSET = 79_400
COMPILER_TRAIN_SEED_OFFSET = 79_500
PROBE_TRAIN_SEED_OFFSET = 79_600
SEMANTIC_CRN_SEED_OFFSET = 79_700
WRONG_PERM_SEED_OFFSET = 79_800
RESTORE_SEED_OFFSET = 79_900

N_TASK1_BANKS = 4
N_DEV_EVAL_BANKS = 4
N_QUAL_BANKS = 8
MIN_QUAL_EVALUATIONS = N_BINDINGS * N_QUAL_BANKS
SEED_NAMESPACE = "G01-D01F4-RI04-D02"
REGISTERED_REPLICATE_ID = "R0"
SELECTED_M = 1

TASK1_FIXTURE_NAME = "g01_d01f4_ri04_d02_answer_embedding_nonce_banks.json"
DECODE_TRAIN_FIXTURE_NAME = "g01_d01f4_ri04_d02_decode_train_answers.json"
DECODE_EVAL_FIXTURE_NAME = "g01_d01f4_ri04_d02_decode_eval_answers.json"
TRAIN_UNIVERSE_FIXTURE_NAME = "g01_d01f4_ri04_d02_compiler_train_universe.json"
DEV_EVAL_FIXTURE_NAME = "g01_d01f4_ri04_d02_compiler_dev_eval_banks.json"
QUAL_FIXTURE_NAME = "g01_d01f4_ri04_d02_compiler_qual_association_banks.json"

COMPILER_ARMS: tuple[str, ...] = ("V", "KV")
COMPILER_ACTIVATION = "silu"
COMPILER_BIAS = False
COMPILER_USE_RMSNORM = True
COMPILER_OPTIMIZER = "adam"
COMPILER_LR = 1.0e-3
COMPILER_WEIGHT_DECAY = 0.0
COMPILER_GRAD_CLIP = 1.0

REGISTERED_ANSWER_SCALES: tuple[int, ...] = (128, 512, 2048, 8192)
MAX_TRAIN_ANSWERS = 8192
CUES_PER_ANSWER = 4
UNIQUE_CUES_PER_ANSWER = 3
COMPILER_STEPS_BY_SCALE: dict[int, int] = {
    128: 512,
    512: 1024,
    2048: 2048,
    8192: 4096,
}
DECODE_TRAIN_ANSWERS_MIN = 4096
DECODE_EVAL_ANSWERS_MIN = 512

AUX_EMBEDDING_LOSS = "cosine"
AUX_WEIGHT_IF_TASK1_PASSES = 0.05
AUX_WEIGHT_UNUSED = 0.0

RIDGE_LAMBDA = 1.0
PROBE_OPTIMIZER = "adam"
PROBE_LR = 1.0e-3
PROBE_STEPS = 2000
PROBE_WEIGHT_DECAY = 0.0
PROBE_HIDDEN = 1024

DECODE_SUBSTANTIAL_TOP1_MIN = 0.25
DECODE_SUBSTANTIAL_TOP8_MIN = 0.50
DECODE_SUBSTANTIAL_NN_MIN = 0.50
DECODE_SUBSTANTIAL_COSINE_MIN = 0.50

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

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 78_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (79_000 <= value <= 79_999):
        raise InvalidConfigError(f"RI04-D02 seed offset {value} is outside preferred 79000-79999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04-D02 must not open 61000")
    if D02_DEV_NAMESPACE == HOLDOUT_NAMESPACE or D02_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI04-D02 namespaces must not reuse the generic holdout name")
    if D02_DEV_NAMESPACE == D02_QUAL_NAMESPACE:
        raise InvalidConfigError("RI04-D02 development and qualification namespaces must differ")


def d02_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = D02_QUAL_NAMESPACE if qualification else D02_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04-D02",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": D02_DEV_NAMESPACE,
        "qual_namespace": D02_QUAL_NAMESPACE,
        "task1_seed_offset": TASK1_SEED_OFFSET,
        "decode_train_seed_offset": DECODE_TRAIN_SEED_OFFSET,
        "decode_eval_seed_offset": DECODE_EVAL_SEED_OFFSET,
        "train_universe_seed_offset": TRAIN_UNIVERSE_SEED_OFFSET,
        "dev_eval_seed_offset": DEV_EVAL_SEED_OFFSET,
        "qual_seed_offset": QUAL_SEED_OFFSET,
        "compiler_train_seed_offset": COMPILER_TRAIN_SEED_OFFSET,
        "probe_train_seed_offset": PROBE_TRAIN_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "wrong_perm_seed_offset": WRONG_PERM_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "selected_m": SELECTED_M,
        "n_task1_banks": N_TASK1_BANKS,
        "n_dev_eval_banks": N_DEV_EVAL_BANKS,
        "n_qual_banks": N_QUAL_BANKS,
        "n_bindings": N_BINDINGS,
        "min_qual_evaluations": MIN_QUAL_EVALUATIONS,
        "registered_answer_scales": list(REGISTERED_ANSWER_SCALES),
        "cues_per_answer": CUES_PER_ANSWER,
        "unique_cues_per_answer": UNIQUE_CUES_PER_ANSWER,
        "compiler_steps_by_scale": {str(k): int(v) for k, v in COMPILER_STEPS_BY_SCALE.items()},
        "decode_train_answers_min": DECODE_TRAIN_ANSWERS_MIN,
        "decode_eval_answers_min": DECODE_EVAL_ANSWERS_MIN,
        "occupancy_choices": list(OCCUPANCY_CHOICES),
        "compiler_train_query_templates": list(COMPILER_TRAIN_QUERY_TEMPLATES),
        "compiler_held_out_paraphrase_templates": list(COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES),
        "canonical_query_template": CANONICAL_QUERY_TEMPLATE,
        "task1_paraphrase_templates": list(PARAPHRASE_TEMPLATES),
        "does_not_open_61000": True,
        "does_not_rewrite_ri04": True,
        "does_not_rewrite_ri04_d01": True,
        "winner_rule": "V preferred if it passes; KV allowed only if V fails and KV passes",
        "aux_embedding_loss": AUX_EMBEDDING_LOSS,
        "aux_weight_if_task1_passes": AUX_WEIGHT_IF_TASK1_PASSES,
        "aux_weight_unused": AUX_WEIGHT_UNUSED,
        "ridge_lambda": RIDGE_LAMBDA,
        "probe_steps": PROBE_STEPS,
        "probe_hidden": PROBE_HIDDEN,
        "decode_substantial": {
            "top1_min": DECODE_SUBSTANTIAL_TOP1_MIN,
            "top8_min": DECODE_SUBSTANTIAL_TOP8_MIN,
            "nn_min": DECODE_SUBSTANTIAL_NN_MIN,
            "cosine_min": DECODE_SUBSTANTIAL_COSINE_MIN,
        },
        "no_checkpoint_selection_after_qualification": True,
        "final_qual_unopened_until_scale_frozen": True,
        "no_final_qualification_reuse_across_scales": True,
        "nested_train_scales": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        "unrelated_prompt_margin_max": UNRELATED_PROMPT_MARGIN_MAX,
        "entry_compact_e_information_sufficiency": "UNRESOLVED",
        "gates": {
            "candidate_acc_min": CANDIDATE_ACC_MIN,
            "mean_margin_min_nats": MEAN_MARGIN_MIN_NATS,
            "slot_selection_min": SLOT_SELECTION_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
        },
        "compiler": {
            "arms": list(COMPILER_ARMS),
            "activation": COMPILER_ACTIVATION,
            "bias": COMPILER_BIAS,
            "use_rmsnorm": COMPILER_USE_RMSNORM,
            "optimizer": COMPILER_OPTIMIZER,
            "lr": COMPILER_LR,
            "weight_decay": COMPILER_WEIGHT_DECAY,
            "grad_clip": COMPILER_GRAD_CLIP,
            "exact_d01_family": True,
            "not_enlarged": True,
            "no_query_conditioning": True,
            "k_only_not_repeated": True,
        },
        "direct_eopt": {
            "optimizer": DIRECT_EOPT_OPTIMIZER,
            "lr": DIRECT_EOPT_LR,
            "steps": DIRECT_EOPT_STEPS,
            "init": DIRECT_EOPT_INIT,
            "weight_decay": DIRECT_EOPT_WEIGHT_DECAY,
            "grad_clip": DIRECT_EOPT_GRAD_CLIP,
        },
        "scale_selection_rule": (
            "smallest V development scale meeting compact nonce gate; else "
            "highest V development candidate accuracy, ties larger; KV trained "
            "at frozen scale only if V missed the development gate; final "
            "qualification opened exactly once"
        ),
        "objective_selection_rule": (
            "if TASK 1 passes, train with-aux at the selected scale on "
            "development; freeze the higher development candidate accuracy, "
            "ties to no-aux"
        ),
    }


def fixture_path(name: str, *, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / name


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI04-D02 fixture partition drifted")
    return path


def load_banks(path: Path, *, role: str, root: Path | None = None) -> list[dict[str, Any]]:
    payload = open_fixture(path, command_role=role, root=root)
    banks = payload.get("banks")
    if not isinstance(banks, list) or len(banks) < 1:
        raise InvalidConfigError("RI04-D02 fixture must contain at least 1 bank")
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
        "work_package": "G01-D01F4-RI04-D02",
        "kind": kind,
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_banks": len(banks),
        "n_bindings_per_bank": N_BINDINGS,
        "note": (
            "Fresh G01-D01F4-RI04-D02 development/qualification banks. "
            "Not confirmatory. Not promoted. Not a MemoryTrap trigger. "
            "Disjoint from RI04 and RI04-D01 qualification."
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
    "d02_seed",
    "freeze_generator_registration",
    "CANDIDATE_ACC_MIN",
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
