"""G01-D01F4-RI04 fixtures: early continuous memory tokens.

Collision-free with all prior seed ranges including RI03-D02-R02 76000-76999.
Preferred RI04 seed range: 77000-77999.

Does not open 61000. Does not reuse R02 banks as qualification items except
as the sealed TASK-1 embedding-interface positive control.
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
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

RI04_DEV_NAMESPACE = "resa-full-g01-d01f4-ri04-development-v0.1"
RI04_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri04-qualification-v0.1"

EMBEDDING_INTERFACE_SEED_OFFSET = 77_050
DIRECT_DEV_SEED_OFFSET = 77_100
DIRECT_QUAL_SEED_OFFSET = 77_200
DIRECT_OPT_SEED_OFFSET = 77_300
PARAPHRASE_SEED_OFFSET = 77_400
DECOMP_TRAIN_SEED_OFFSET = 77_500
DECOMP_POOL_SEED_OFFSET = 77_550
COMPACT_QUAL_SEED_OFFSET = 77_600
SEMANTIC_CRN_SEED_OFFSET = 77_700
INTERVENTION_SEED_OFFSET = 77_800
WRONG_PERM_SEED_OFFSET = 77_850
RESTORE_SEED_OFFSET = 77_900

REGISTERED_TOKEN_COUNTS: tuple[int, ...] = (1, 4, 8, 16)
N_DIRECT_DEV_BANKS = 1
N_DIRECT_QUAL_BANKS = 4
N_COMPACT_QUAL_BANKS = 4
MIN_QUAL_EVALUATIONS = N_BINDINGS * N_DIRECT_QUAL_BANKS
SEED_NAMESPACE = "G01-D01F4-RI04"
REGISTERED_REPLICATE_ID = "R0"

DIRECT_DEV_FIXTURE_NAME = "g01_d01f4_ri04_direct_dev_association_banks.json"
DIRECT_QUAL_FIXTURE_NAME = "g01_d01f4_ri04_direct_qual_association_banks.json"
DECOMP_POOL_FIXTURE_NAME = "g01_d01f4_ri04_decompressor_train_pool.json"
COMPACT_QUAL_FIXTURE_NAME = "g01_d01f4_ri04_compact_qual_association_banks.json"

# Frozen held-out query paraphrases. Not used during payload optimization.
# Same one-token associative completion slot as the canonical `{cue} -> `
# query; wording differs so the state cannot be a single prompt completion.
PARAPHRASE_TEMPLATES: tuple[str, ...] = (
    "query {cue} -> ",
    "lookup {cue} -> ",
)
CANONICAL_QUERY_TEMPLATE = "{cue} -> "

DIRECT_TOKEN_OPTIMIZER = "adam"
DIRECT_TOKEN_LR = 1.0e-2
DIRECT_TOKEN_STEPS = 150
DIRECT_TOKEN_INIT = "random_embedding_table_rows"
DIRECT_TOKEN_GRAD_CLIP = 1.0
DIRECT_TOKEN_WEIGHT_DECAY = 0.0

DECOMP_OPTIMIZER = "adam"
DECOMP_LR = 1.0e-3
DECOMP_STEPS = 400
DECOMP_BATCH_SIZE = 1
DECOMP_WEIGHT_DECAY = 0.0
DECOMP_GRAD_CLIP = 1.0
DECOMP_USE_RMSNORM = True
DECOMP_BIAS = False

DIRECT_EOPT_OPTIMIZER = "adam"
DIRECT_EOPT_LR = 0.05
DIRECT_EOPT_STEPS = 40
DIRECT_EOPT_INIT = "zeros"
DIRECT_EOPT_WEIGHT_DECAY = 0.0
DIRECT_EOPT_GRAD_CLIP = 1.0

POM_INHERITED_STATE_CEILING_BYTES = 262_144
EXPECTED_E_BYTES = 131_456
EXPECTED_S_BYTES = 128
EXPECTED_TOTAL_BYTES = 131_584

CANDIDATE_ACC_MIN = 0.875
MEAN_MARGIN_MIN_NATS = 1.0
NO_MEMORY_ACC_MAX = 0.25
SHAM_LOGPROB_TOLERANCE = 0.5
UNRELATED_PROMPT_MARGIN_MAX = 1.0
SLOT_SELECTION_MIN = 0.875
TF_MEAN_DELTA_MIN = 0.10
TF_POSITIVE_FRAC_MIN = 0.75
TF_PREFIX_TOKENS = 128
MULTI_SLOT_MAX = 4
MULTI_SLOT_RETRIEVAL_MIN = 0.875

EMBEDDING_INTERFACE_MAX_ABS_LOGIT = 0.05
EMBEDDING_INTERFACE_MEAN_ABS_MARGIN_DELTA = 0.05

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 76_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (77_000 <= value <= 77_999):
        raise InvalidConfigError(f"RI04 seed offset {value} is outside preferred 77000-77999")
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI04 must not open 61000")
    if RI04_DEV_NAMESPACE == HOLDOUT_NAMESPACE or RI04_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI04 namespaces must not reuse the generic holdout name")
    if RI04_DEV_NAMESPACE == RI04_QUAL_NAMESPACE:
        raise InvalidConfigError("RI04 development and qualification namespaces must differ")


def ri04_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = RI04_QUAL_NAMESPACE if qualification else RI04_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI04",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": RI04_DEV_NAMESPACE,
        "qual_namespace": RI04_QUAL_NAMESPACE,
        "embedding_interface_seed_offset": EMBEDDING_INTERFACE_SEED_OFFSET,
        "direct_dev_seed_offset": DIRECT_DEV_SEED_OFFSET,
        "direct_qual_seed_offset": DIRECT_QUAL_SEED_OFFSET,
        "direct_opt_seed_offset": DIRECT_OPT_SEED_OFFSET,
        "paraphrase_seed_offset": PARAPHRASE_SEED_OFFSET,
        "decomp_train_seed_offset": DECOMP_TRAIN_SEED_OFFSET,
        "decomp_pool_seed_offset": DECOMP_POOL_SEED_OFFSET,
        "compact_qual_seed_offset": COMPACT_QUAL_SEED_OFFSET,
        "semantic_crn_seed_offset": SEMANTIC_CRN_SEED_OFFSET,
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "wrong_perm_seed_offset": WRONG_PERM_SEED_OFFSET,
        "restore_seed_offset": RESTORE_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "registered_token_counts": list(REGISTERED_TOKEN_COUNTS),
        "n_bindings": N_BINDINGS,
        "n_direct_dev_banks": N_DIRECT_DEV_BANKS,
        "n_direct_qual_banks": N_DIRECT_QUAL_BANKS,
        "n_compact_qual_banks": N_COMPACT_QUAL_BANKS,
        "min_qual_evaluations": MIN_QUAL_EVALUATIONS,
        "paraphrase_templates": list(PARAPHRASE_TEMPLATES),
        "canonical_query_template": CANONICAL_QUERY_TEMPLATE,
        "smallest_passing_rule": True,
        "does_not_open_61000": True,
        "does_not_reuse_r02_qualification_as_ri04_qualification": True,
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "gates": {
            "candidate_acc_min": CANDIDATE_ACC_MIN,
            "mean_margin_min_nats": MEAN_MARGIN_MIN_NATS,
            "no_memory_acc_max": NO_MEMORY_ACC_MAX,
            "slot_selection_min": SLOT_SELECTION_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
            "embedding_interface_max_abs_logit": EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
            "embedding_interface_mean_abs_margin_delta": (
                EMBEDDING_INTERFACE_MEAN_ABS_MARGIN_DELTA
            ),
        },
        "direct_token_opt": {
            "optimizer": DIRECT_TOKEN_OPTIMIZER,
            "lr": DIRECT_TOKEN_LR,
            "steps": DIRECT_TOKEN_STEPS,
            "init": DIRECT_TOKEN_INIT,
            "grad_clip": DIRECT_TOKEN_GRAD_CLIP,
            "weight_decay": DIRECT_TOKEN_WEIGHT_DECAY,
        },
        "decompressor": {
            "optimizer": DECOMP_OPTIMIZER,
            "lr": DECOMP_LR,
            "steps": DECOMP_STEPS,
            "batch_size": DECOMP_BATCH_SIZE,
            "weight_decay": DECOMP_WEIGHT_DECAY,
            "grad_clip": DECOMP_GRAD_CLIP,
            "use_rmsnorm": DECOMP_USE_RMSNORM,
            "bias": DECOMP_BIAS,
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


def freeze_direct_token_registration(
    *, ceiling: float, embed_stats: dict[str, float]
) -> dict[str, Any]:
    return {
        "optimizer": DIRECT_TOKEN_OPTIMIZER,
        "lr": DIRECT_TOKEN_LR,
        "steps": DIRECT_TOKEN_STEPS,
        "init": DIRECT_TOKEN_INIT,
        "grad_clip": DIRECT_TOKEN_GRAD_CLIP,
        "weight_decay": DIRECT_TOKEN_WEIGHT_DECAY,
        "registered_token_counts": list(REGISTERED_TOKEN_COUNTS),
        "norm_ceiling_rule": "p99 of frozen Qwen embedding-table row L2 norms",
        "norm_ceiling": float(ceiling),
        "embed_stats": embed_stats,
        "records_per_forward": [
            "raw_parameter_norm",
            "effective_injected_embedding_norm",
            "registered_ceiling",
        ],
        "effective_norm_mechanically_capped": True,
        "backbone_frozen": True,
        "no_compact_e_in_direct_opt": True,
        "frozen_before_outputs": True,
    }


def render_canonical_query(cue: str) -> str:
    return CANONICAL_QUERY_TEMPLATE.format(cue=cue)


def render_paraphrase(template: str, cue: str) -> str:
    return template.format(cue=cue)


def fixture_path(name: str, *, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / name


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI04 fixture partition drifted")
    return path


def load_banks(path: Path, *, role: str, root: Path | None = None) -> list[dict[str, Any]]:
    payload = open_fixture(path, command_role=role, root=root)
    banks = payload.get("banks")
    if not isinstance(banks, list) or len(banks) < 1:
        raise InvalidConfigError("RI04 fixture must contain at least 1 bank")
    return [dict(bank) for bank in banks]


def banks_payload(
    banks: list[dict[str, Any]],
    *,
    partition: FixturePartition,
    namespace: str,
    seed_offset: int,
    seed: str,
    role: str,
    answer_token_len: int,
    kind: str,
) -> dict[str, Any]:
    return {
        "partition": partition.value,
        "track": "resa-full",
        "work_package": "G01-D01F4-RI04",
        "kind": kind,
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_banks": len(banks),
        "n_bindings_per_bank": N_BINDINGS,
        "n_evaluations": len(banks) * N_BINDINGS,
        "answer_token_len": int(answer_token_len),
        "note": (
            "Fresh G01-D01F4-RI04 associative banks. Not confirmatory. "
            "Not promoted. Not a MemoryTrap trigger. Disjoint from R02 qualification."
        ),
        "banks": banks,
    }


__all__ = [
    "N_BINDINGS",
    "build_banks",
    "encode_plain",
    "render_query_text",
    "assert_offset_collision_free",
    "ri04_seed",
    "freeze_generator_registration",
]
