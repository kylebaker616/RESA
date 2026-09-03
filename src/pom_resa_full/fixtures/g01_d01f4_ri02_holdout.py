"""G01-D01F4-RI02 development canary, value-training, and qualification fixtures.

Collision-free with canonical confirmatory seeds, G01 60000, 61000,
62000-62999, 63000-63999, 64000-69999, and the RI01 70000-70700 band.
Preferred RI02 seed range: 71000-71999.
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
    EXCLUDED_LABELS,
    eligible_token_ids,
    rng_from_seed_hex,
    sample_unique,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    DEV_NONCE_SEED_OFFSET as RI01_DEV_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    HELDOUT_NONCE_SEED_OFFSET as RI01_HELDOUT_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    READER_TRAINING_POOL_SIZE as RI01_TRAIN_POOL,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    READER_TRAINING_SEED_OFFSET as RI01_TRAIN_OFFSET,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    blocked_token_ids as ri01_blocked_token_ids,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    build_training_pool as ri01_build_training_pool,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    dev_fixture_path as ri01_dev_fixture_path,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    heldout_fixture_path as ri01_heldout_fixture_path,
)
from pom_resa_full.fixtures.g01_d01f4_ri01_holdout import (
    load_bindings as load_ri01_bindings,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

RI02_DEV_NAMESPACE = "resa-full-g01-d01f4-ri02-development-v0.1"
RI02_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri02-qualification-v0.1"

CANARY_NONCE_SEED_OFFSET = 71_050
QUAL_NONCE_SEED_OFFSET = 71_000
VALUE_TRAIN_SEED_OFFSET = 71_100
VALUE_TRAIN_POOL_SEED_OFFSET = 71_200
GENERATION_CRN_SEED_OFFSET = 71_300
INTERVENTION_SEED_OFFSET = 71_400
ADAPTER_INIT_SEED_OFFSET = 71_700

N_BINDINGS = 8
VALUE_TRAIN_CUE_POOL = 4096
VALUE_TRAIN_ANSWER_POOL = 4096
SEED_NAMESPACE = "G01-D01F4-RI02"
REGISTERED_REPLICATE_ID = "R0"

CANARY_NONCE_FIXTURE_NAME = "g01_d01f4_ri02_dev_canary_oracle_bindings.json"
QUAL_NONCE_FIXTURE_NAME = "g01_d01f4_ri02_qualification_oracle_bindings.json"
VALUE_TRAIN_POOL_FIXTURE_NAME = "g01_d01f4_ri02_value_train_pool.json"

DIAGNOSTIC_STRATA: tuple[str, ...] = ("number_game", "inertia", "hallucination", "unclear")
SEMANTIC_DEV_IDS: tuple[str, ...] = ("0001", "0002", "0003", "0004")
FAMILY_SEMANTIC_DEV = "semantic_development"

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 70_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (71_000 <= value <= 71_999):
        raise InvalidConfigError(f"RI02 seed offset {value} is outside preferred 71000-71999")
    if RI02_DEV_NAMESPACE == HOLDOUT_NAMESPACE or RI02_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI02 namespaces must not reuse the generic holdout namespace")
    if RI02_DEV_NAMESPACE == RI02_QUAL_NAMESPACE:
        raise InvalidConfigError("RI02 development and qualification namespaces must differ")


def ri02_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = RI02_QUAL_NAMESPACE if qualification else RI02_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def generation_seed(frozen_fixture_id: str) -> int:
    material = (
        f"{SEED_NAMESPACE}|{GENERATION_CRN_SEED_OFFSET}|"
        f"{frozen_fixture_id}|{REGISTERED_REPLICATE_ID}"
    ).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def history_family(stratum: str, item_id: str) -> str | None:
    if stratum not in DIAGNOSTIC_STRATA:
        return None
    if item_id in SEMANTIC_DEV_IDS:
        return FAMILY_SEMANTIC_DEV
    return None


def build_bindings(*, prefix: str, seed_hex: str, eligible: list[int]) -> list[OracleBinding]:
    rng = rng_from_seed_hex(seed_hex)
    chosen = sample_unique(rng, eligible, 2 * N_BINDINGS)
    cues = chosen[:N_BINDINGS]
    answers = chosen[N_BINDINGS:]
    return [
        OracleBinding(
            id=f"{prefix}-{slot}",
            slot=slot,
            cue_token=int(cues[slot]),
            answer_token=int(answers[slot]),
        )
        for slot in range(N_BINDINGS)
    ]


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
        "work_package": "G01-D01F4-RI02",
        "kind": "oracle_nonce_bindings",
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_bindings": len(bindings),
        "note": (
            "Fresh G01-D01F4-RI02 nonce token ids for STRUCTURED_READBACK_V2. "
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


def canary_fixture_path(*, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / CANARY_NONCE_FIXTURE_NAME


def qual_fixture_path(*, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / QUAL_NONCE_FIXTURE_NAME


def train_pool_fixture_path(*, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / VALUE_TRAIN_POOL_FIXTURE_NAME


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI02 fixture partition drifted")
    return path


def load_bindings(path: Path, *, role: str, root: Path | None = None) -> list[OracleBinding]:
    payload = open_fixture(path, command_role=role, root=root)
    items = payload.get("items")
    if not isinstance(items, list) or len(items) != N_BINDINGS:
        raise InvalidConfigError(f"RI02 bank must contain exactly {N_BINDINGS} items")
    return [
        OracleBinding(
            id=str(raw["id"]),
            slot=int(raw["slot"]),
            cue_token=int(raw["cue_token"]),
            answer_token=int(raw["answer_token"]),
        )
        for raw in items
    ]


def ri01_consumed_tokens(*, tokenizer: Any | None = None) -> set[int]:
    """Every token id already used by RI01 qualification or reader training."""
    blocked = ri01_blocked_token_ids()
    for path, role in (
        (ri01_dev_fixture_path(), "dev"),
        (ri01_heldout_fixture_path(), "eval_holdout"),
    ):
        if path.is_file():
            for binding in load_ri01_bindings(path, role=role):
                blocked.add(int(binding.cue_token))
                blocked.add(int(binding.answer_token))
    if tokenizer is not None:
        dummy_dev = load_ri01_bindings(ri01_dev_fixture_path(), role="dev")
        dummy_held = load_ri01_bindings(ri01_heldout_fixture_path(), role="eval_holdout")
        pool = ri01_build_training_pool(tokenizer, dev=dummy_dev, heldout=dummy_held)
        blocked |= {int(x) for x in pool["cues"]}
        blocked |= {int(x) for x in pool["answers"]}
        if int(pool["size"]) != RI01_TRAIN_POOL:
            raise InvalidConfigError("regenerated RI01 training pool size drifted")
    return blocked


def blocked_token_ids(*, tokenizer: Any | None = None) -> set[int]:
    blocked = ri01_consumed_tokens(tokenizer=tokenizer)
    for name in (
        CANARY_NONCE_FIXTURE_NAME,
        QUAL_NONCE_FIXTURE_NAME,
        VALUE_TRAIN_POOL_FIXTURE_NAME,
    ):
        path = partition_root(FixturePartition.DEV, repo_root()) / name
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for raw in payload.get("items", []):
            blocked.add(int(raw.get("cue_token", -1)))
            blocked.add(int(raw.get("answer_token", -1)))
        for key in ("cues", "answers"):
            for token in payload.get(key, []):
                blocked.add(int(token))
    return {t for t in blocked if t >= 0}


def freeze_generator_registration() -> dict[str, Any]:
    for offset in (
        CANARY_NONCE_SEED_OFFSET,
        QUAL_NONCE_SEED_OFFSET,
        VALUE_TRAIN_SEED_OFFSET,
        VALUE_TRAIN_POOL_SEED_OFFSET,
        GENERATION_CRN_SEED_OFFSET,
        INTERVENTION_SEED_OFFSET,
        ADAPTER_INIT_SEED_OFFSET,
    ):
        assert_offset_collision_free(offset)
    if QUAL_NONCE_SEED_OFFSET != 71_000:
        raise InvalidConfigError("qualification seed offset must remain the preferred 71000")
    return {
        "dev_namespace": RI02_DEV_NAMESPACE,
        "qualification_namespace": RI02_QUAL_NAMESPACE,
        "canary_nonce_seed_offset": CANARY_NONCE_SEED_OFFSET,
        "canary_nonce_seed": ri02_seed(CANARY_NONCE_SEED_OFFSET, qualification=False),
        "qual_nonce_seed_offset": QUAL_NONCE_SEED_OFFSET,
        "qual_nonce_seed": ri02_seed(QUAL_NONCE_SEED_OFFSET, qualification=True),
        "value_train_seed_offset": VALUE_TRAIN_SEED_OFFSET,
        "value_train_seed": ri02_seed(VALUE_TRAIN_SEED_OFFSET, qualification=False),
        "value_train_pool_seed_offset": VALUE_TRAIN_POOL_SEED_OFFSET,
        "value_train_pool_seed": ri02_seed(VALUE_TRAIN_POOL_SEED_OFFSET, qualification=False),
        "generation_crn_seed_offset": GENERATION_CRN_SEED_OFFSET,
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "adapter_init_seed_offset": ADAPTER_INIT_SEED_OFFSET,
        "n_bindings": N_BINDINGS,
        "value_train_cue_pool": VALUE_TRAIN_CUE_POOL,
        "value_train_answer_pool": VALUE_TRAIN_ANSWER_POOL,
        "selection_after_eligibility": "python_random.Random(int(seed_hex[:16], 16)).sample",
        "eligibility": {
            "exclude_special_control": True,
            "exclude_invalid_decode_or_non_round_trip": True,
            "exclude_multi_token_targets": True,
            "excluded_decode_labels": sorted(EXCLUDED_LABELS),
            "exclude_prior_lineage_nonce_tokens": True,
            "exclude_ri01_qualification_and_training_tokens": True,
        },
        "history_families": {
            FAMILY_SEMANTIC_DEV: list(SEMANTIC_DEV_IDS),
            "strata": list(DIAGNOSTIC_STRATA),
            "source": "already_frozen_public_development_historical_user_assistant_subset",
        },
        "seed_policy": (
            "sha256(namespace|crn_offset|frozen_fixture_id|registered_replicate_id); "
            "independent of experimental condition"
        ),
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "preferred_seed_range": [71_000, 71_999],
        "ri01_offsets_excluded": [
            RI01_DEV_OFFSET,
            RI01_HELDOUT_OFFSET,
            RI01_TRAIN_OFFSET,
        ],
        "forbidden_namespaces": {
            "canonical_confirmatory": True,
            "61000": True,
            "62000_62999": True,
            "63000_63999": True,
            "64000_69999_prior_lineage": True,
            "70000_70999_ri01": True,
            "generic_holdout_namespace": HOLDOUT_NAMESPACE,
        },
        "does_not_use_memtrap_final_triggers": True,
        "does_not_use_gold_standard_or_expected_failure_fields": True,
    }


def overlap_report(
    canary: list[OracleBinding],
    qual: list[OracleBinding],
    *,
    train_cues: list[int],
    train_answers: list[int],
    blocked: set[int],
) -> dict[str, Any]:
    canary_tokens = {b.cue_token for b in canary} | {b.answer_token for b in canary}
    qual_tokens = {b.cue_token for b in qual} | {b.answer_token for b in qual}
    train_tokens = set(train_cues) | set(train_answers)
    return {
        "n_canary": len(canary),
        "n_qual": len(qual),
        "n_train_cues": len(train_cues),
        "n_train_answers": len(train_answers),
        "canary_qual_token_overlap": sorted(canary_tokens & qual_tokens),
        "train_qual_token_overlap": sorted(train_tokens & qual_tokens),
        "train_canary_token_overlap": sorted(train_tokens & canary_tokens),
        "qual_prior_overlap": sorted(qual_tokens & blocked),
        "canary_qual_disjoint": not (canary_tokens & qual_tokens),
        "train_qual_disjoint": not (train_tokens & qual_tokens),
        "train_canary_disjoint": not (train_tokens & canary_tokens),
        "qual_disjoint_from_prior": not (qual_tokens & blocked),
        "cue_answer_train_disjoint": not (set(train_cues) & set(train_answers)),
    }


def build_all_bindings(tokenizer: Any) -> dict[str, Any]:
    """Sample canary, qualification, and value-training pools. Deterministic."""
    prior = ri01_consumed_tokens(tokenizer=tokenizer)
    eligible = eligible_token_ids(tokenizer, blocked=prior)
    canary = build_bindings(
        prefix="ri02-canary",
        seed_hex=ri02_seed(CANARY_NONCE_SEED_OFFSET, qualification=False),
        eligible=eligible,
    )
    canary_tokens = {b.cue_token for b in canary} | {b.answer_token for b in canary}
    remaining = [t for t in eligible if t not in canary_tokens]
    pool_n = VALUE_TRAIN_CUE_POOL + VALUE_TRAIN_ANSWER_POOL
    rng = rng_from_seed_hex(ri02_seed(VALUE_TRAIN_POOL_SEED_OFFSET, qualification=False))
    chosen = sample_unique(rng, remaining, pool_n)
    train_cues = [int(x) for x in chosen[:VALUE_TRAIN_CUE_POOL]]
    train_answers = [int(x) for x in chosen[VALUE_TRAIN_CUE_POOL:]]
    train_tokens = set(train_cues) | set(train_answers)
    remaining_qual = [t for t in remaining if t not in train_tokens]
    qual = build_bindings(
        prefix="ri02-qual",
        seed_hex=ri02_seed(QUAL_NONCE_SEED_OFFSET, qualification=True),
        eligible=remaining_qual,
    )
    overlap = overlap_report(
        canary,
        qual,
        train_cues=train_cues,
        train_answers=train_answers,
        blocked=prior,
    )
    if not overlap["canary_qual_disjoint"]:
        raise InvalidConfigError("canary and qualification nonce tokens overlap")
    if not overlap["train_qual_disjoint"]:
        raise InvalidConfigError("value-training pool overlaps qualification tokens")
    if not overlap["train_canary_disjoint"]:
        raise InvalidConfigError("value-training pool overlaps canary tokens")
    if not overlap["qual_disjoint_from_prior"]:
        raise InvalidConfigError("qualification tokens overlap RI01 or prior banks")
    if len(train_cues) < 4096 or len(train_answers) < 4096:
        raise InvalidConfigError("value-training pools must each contain >= 4096 unique tokens")
    if not overlap["cue_answer_train_disjoint"]:
        raise InvalidConfigError("training cue and answer pools must be disjoint")
    return {
        "canary": canary,
        "qual": qual,
        "train_cues": train_cues,
        "train_answers": train_answers,
        "n_eligible": len(eligible),
        "overlap": overlap,
    }
