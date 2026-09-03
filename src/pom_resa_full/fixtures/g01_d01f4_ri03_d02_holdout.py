"""G01-D01F4-RI03-D02 fixtures: Real-Prefill K/V Transplant Positive Control.

Collision-free with all prior seed ranges including RI03-D01 73000-73999.
Preferred RI03-D02 seed range: 74000-74999.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import (
    eligible_token_ids,
    rng_from_seed_hex,
    sample_unique,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_d01_holdout import (
    ri03_d01_blocked_token_ids as d01_blocked_token_ids,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

RI03_D02_DEV_NAMESPACE = "resa-full-g01-d01f4-ri03-d02-development-v0.1"
RI03_D02_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri03-d02-qualification-v0.1"

DEV_CANARY_SEED_OFFSET = 74_050
QUAL_NONCE_SEED_OFFSET = 74_000
INTERVENTION_SEED_OFFSET = 74_100
LOCALIZATION_SEED_OFFSET = 74_200
LAYER_ABLATION_SEED_OFFSET = 74_300
GENERATION_CRN_SEED_OFFSET = 74_400

N_BINDINGS = 8
SEED_NAMESPACE = "G01-D01F4-RI03-D02"
REGISTERED_REPLICATE_ID = "R0"

DEV_CANARY_FIXTURE_NAME = "g01_d01f4_ri03_d02_dev_canary_oracle_bindings.json"
QUAL_NONCE_FIXTURE_NAME = "g01_d01f4_ri03_d02_qualification_oracle_bindings.json"

MEMORY_DELIMITER = "\n\n---\n\n"
MEMORY_TEMPLATE = "Remember that nonce {cue} corresponds to {answer}." + MEMORY_DELIMITER
QUERY_TEMPLATE = "What does {cue} correspond to?"

# Registered before outputs — plain text chosen for prefix-stable tokenization.
TOKENIZATION_POLICY = "plain_text_add_special_tokens_false"

# Position / seam policies (TASK 3)
POSITION_POLICY_PRIMARY = "prefix_append_token_by_token"
POSITION_POLICY_SECONDARY = "chat_cross_context_prefix"
POSITION_POLICY_SEAM = "none"

# Gates registered before outputs
RECOVERY_FRAC_MIN = 0.50
ARGMAX_MAJORITY_MIN = 0.75
TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF = 1.0
REDUCTION_RUNGS: tuple[int | str, ...] = ("full", "top_causal", 8, 4, 1)
LAYER_ABLATION_GROUPS: tuple[str, ...] = (
    "all_layers",
    "late_half",
    "middle_late",
    "top_causal_layers",
)

POM_INHERITED_STATE_CEILING_BYTES = 262_144

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 71_999),
    (72_000, 72_999),
    (73_000, 73_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (74_000 <= value <= 74_999):
        raise InvalidConfigError(f"RI03-D02 seed offset {value} is outside preferred 74000-74999")
    if RI03_D02_DEV_NAMESPACE == HOLDOUT_NAMESPACE or RI03_D02_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI03-D02 namespaces must not reuse the generic holdout namespace")
    if RI03_D02_DEV_NAMESPACE == RI03_D02_QUAL_NAMESPACE:
        raise InvalidConfigError("RI03-D02 development and qualification namespaces must differ")


def ri03_d02_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = RI03_D02_QUAL_NAMESPACE if qualification else RI03_D02_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def generation_seed(frozen_fixture_id: str) -> int:
    material = (
        f"{SEED_NAMESPACE}|{GENERATION_CRN_SEED_OFFSET}|"
        f"{frozen_fixture_id}|{REGISTERED_REPLICATE_ID}"
    ).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI03-D02",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": RI03_D02_DEV_NAMESPACE,
        "qual_namespace": RI03_D02_QUAL_NAMESPACE,
        "dev_canary_seed_offset": DEV_CANARY_SEED_OFFSET,
        "qual_nonce_seed_offset": QUAL_NONCE_SEED_OFFSET,
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "localization_seed_offset": LOCALIZATION_SEED_OFFSET,
        "layer_ablation_seed_offset": LAYER_ABLATION_SEED_OFFSET,
        "generation_crn_seed_offset": GENERATION_CRN_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "memory_delimiter": MEMORY_DELIMITER,
        "memory_template": MEMORY_TEMPLATE,
        "query_template": QUERY_TEMPLATE,
        "tokenization_policy": TOKENIZATION_POLICY,
        "position_policies": {
            "primary": POSITION_POLICY_PRIMARY,
            "secondary": POSITION_POLICY_SECONDARY,
            "seam_repair": POSITION_POLICY_SEAM,
        },
        "gates": {
            "recovery_frac_min": RECOVERY_FRAC_MIN,
            "argmax_majority_min": ARGMAX_MAJORITY_MIN,
            "transplant_a_match_max_abs_logit_diff": TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF,
        },
        "reduction_rungs": list(REDUCTION_RUNGS),
        "layer_ablation_groups": list(LAYER_ABLATION_GROUPS),
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
    }


def build_bindings(
    *, prefix: str, seed_hex: str, eligible: list[int], n: int = N_BINDINGS
) -> list[OracleBinding]:
    rng = rng_from_seed_hex(seed_hex)
    chosen = sample_unique(rng, eligible, 2 * n)
    cues = chosen[:n]
    answers = chosen[n:]
    return [
        OracleBinding(
            id=f"{prefix}-{slot}",
            slot=slot,
            cue_token=int(cues[slot]),
            answer_token=int(answers[slot]),
        )
        for slot in range(n)
    ]


def build_all_bindings(*, qualification: bool, tokenizer: Any | None = None) -> list[OracleBinding]:
    blocked = ri03_d02_blocked_token_ids(tokenizer=tokenizer)
    if tokenizer is None:
        eligible: list[int] = []
    else:
        eligible = eligible_token_ids(tokenizer, blocked=blocked)
    offset = QUAL_NONCE_SEED_OFFSET if qualification else DEV_CANARY_SEED_OFFSET
    seed = ri03_d02_seed(offset, qualification=qualification)
    prefix = "q" if qualification else "d"
    return build_bindings(prefix=prefix, seed_hex=seed, eligible=eligible)


def bindings_payload(
    bindings: list[OracleBinding],
    *,
    partition: FixturePartition,
    namespace: str,
    seed_offset: int,
    seed: str,
    role: str,
) -> dict[str, Any]:
    return {
        "partition": partition.value,
        "track": "resa-full",
        "work_package": "G01-D01F4-RI03-D02",
        "kind": "oracle_nonce_bindings",
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_bindings": len(bindings),
        "note": (
            "Fresh G01-D01F4-RI03-D02 nonce token ids for real-prefill K/V transplant. "
            "Not confirmatory. Not promoted. Not a MemoryTrap trigger."
        ),
        "items": [
            {
                "id": b.id,
                "slot": b.slot,
                "cue_token": b.cue_token,
                "answer_token": b.answer_token,
            }
            for b in bindings
        ],
    }


def dev_canary_fixture_path(*, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / DEV_CANARY_FIXTURE_NAME


def qual_fixture_path(*, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / QUAL_NONCE_FIXTURE_NAME


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI03-D02 fixture partition drifted")
    return path


def load_bindings(path: Path, *, role: str, root: Path | None = None) -> list[OracleBinding]:
    payload = open_fixture(path, command_role=role, root=root)
    items = payload.get("items")
    if not isinstance(items, list) or len(items) < 1:
        raise InvalidConfigError("RI03-D02 bank must contain at least 1 item")
    return [
        OracleBinding(
            id=str(raw["id"]),
            slot=int(raw["slot"]),
            cue_token=int(raw["cue_token"]),
            answer_token=int(raw["answer_token"]),
        )
        for raw in items
    ]


def ri03_d02_blocked_token_ids(*, tokenizer: Any | None = None) -> set[int]:
    blocked = d01_blocked_token_ids(tokenizer=tokenizer)
    for name in (DEV_CANARY_FIXTURE_NAME, QUAL_NONCE_FIXTURE_NAME):
        path = partition_root(FixturePartition.DEV, repo_root()) / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for item in payload.get("items", []):
                blocked.add(int(item.get("cue_token", -1)))
                blocked.add(int(item.get("answer_token", -1)))
        except Exception:
            pass
    blocked.discard(-1)
    return blocked
