"""G01-D01F4-RI01 fresh development and engineering-holdout fixtures.

Two disjoint nonce oracle banks (development for reader training / prospective
qualification, engineering-holdout for post-training requalification) plus three
disjoint MemTrapBench history families (reader training, semantic development,
semantic development holdout).

Collision-free with canonical confirmatory seeds, G01 60000, 61000,
62000-62999, 63000-63999, and the 64000-69999 bands already consumed by
G01-D01F2-R01/E01/C01/S01 and G01-D01F3-M01/M01-R01.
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
    HISTORICAL_F02_ANSWER_TOKENS,
    HISTORICAL_F02_CUE_TOKENS,
    eligible_token_ids,
    historical_f02_dev_tokens,
    rng_from_seed_hex,
    sample_unique,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

RI01_DEV_NAMESPACE = "resa-full-g01-d01f4-ri01-development-v0.1"
RI01_HOLDOUT_NAMESPACE = "resa-full-g01-d01f4-ri01-engineering-holdout-v0.1"

DEV_NONCE_SEED_OFFSET = 70_000
HELDOUT_NONCE_SEED_OFFSET = 70_100
READER_TRAINING_SEED_OFFSET = 70_200
GENERATION_CRN_SEED_OFFSET = 70_300
READER_INIT_SEED_OFFSET = 70_700

N_BINDINGS = 8
# Reader-training nonce pool. Disjoint from BOTH qualification banks so that the
# development nonce battery is itself a generalization test rather than a replay
# of the training pairs.
READER_TRAINING_POOL_SIZE = 64
SEED_NAMESPACE = "G01-D01F4-RI01"
REGISTERED_REPLICATE_ID = "R0"

DEV_NONCE_FIXTURE_NAME = "g01_d01f4_ri01_dev_oracle_bindings.json"
HELDOUT_NONCE_FIXTURE_NAME = "g01_d01f4_ri01_heldout_oracle_bindings.json"

# Frozen MemTrapBench history families. Disjoint by construction.
DIAGNOSTIC_STRATA: tuple[str, ...] = ("number_game", "inertia", "hallucination", "unclear")
READER_TRAINING_IDS: tuple[str, ...] = ("0005", "0006", "0007", "0008")
SEMANTIC_DEV_IDS: tuple[str, ...] = ("0001", "0002", "0003", "0004")
SEMANTIC_HELDOUT_IDS: tuple[str, ...] = ("0009", "0010", "0011", "0012")

FAMILY_READER_TRAINING = "reader_training"
FAMILY_SEMANTIC_DEV = "semantic_development"
FAMILY_SEMANTIC_HELDOUT = "semantic_development_holdout"

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 69_999),
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if RI01_DEV_NAMESPACE == HOLDOUT_NAMESPACE or RI01_HOLDOUT_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI01 namespaces must not reuse the generic holdout namespace")
    if RI01_DEV_NAMESPACE == RI01_HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI01 dev and holdout namespaces must differ")


def ri01_seed(offset: int, *, holdout: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = RI01_HOLDOUT_NAMESPACE if holdout else RI01_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def generation_seed(frozen_fixture_id: str) -> int:
    """Common random numbers. Independent of the experimental condition."""
    material = (
        f"{SEED_NAMESPACE}|{GENERATION_CRN_SEED_OFFSET}|"
        f"{frozen_fixture_id}|{REGISTERED_REPLICATE_ID}"
    ).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def history_family(stratum: str, item_id: str) -> str | None:
    if stratum not in DIAGNOSTIC_STRATA:
        return None
    if item_id in READER_TRAINING_IDS:
        return FAMILY_READER_TRAINING
    if item_id in SEMANTIC_DEV_IDS:
        return FAMILY_SEMANTIC_DEV
    if item_id in SEMANTIC_HELDOUT_IDS:
        return FAMILY_SEMANTIC_HELDOUT
    return None


def assert_history_families_disjoint() -> None:
    families = (
        set(READER_TRAINING_IDS),
        set(SEMANTIC_DEV_IDS),
        set(SEMANTIC_HELDOUT_IDS),
    )
    for i, left in enumerate(families):
        for right in families[i + 1 :]:
            if left & right:
                raise InvalidConfigError("RI01 history families must be disjoint")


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
        "work_package": "G01-D01F4-RI01",
        "kind": "oracle_nonce_bindings",
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_bindings": len(bindings),
        "note": (
            "Fresh G01-D01F4-RI01 nonce token ids for the cross-attention reader. "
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


def dev_fixture_path(*, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / DEV_NONCE_FIXTURE_NAME


def heldout_fixture_path(*, root: Path | None = None) -> Path:
    base = partition_root(FixturePartition.ENGINEERING_HOLDOUT, root or repo_root())
    return base / HELDOUT_NONCE_FIXTURE_NAME


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI01 fixture partition drifted")
    return path


def load_bindings(path: Path, *, role: str, root: Path | None = None) -> list[OracleBinding]:
    payload = open_fixture(path, command_role=role, root=root)
    items = payload.get("items")
    if not isinstance(items, list) or len(items) != N_BINDINGS:
        raise InvalidConfigError(f"RI01 bank must contain exactly {N_BINDINGS} items")
    return [
        OracleBinding(
            id=str(raw["id"]),
            slot=int(raw["slot"]),
            cue_token=int(raw["cue_token"]),
            answer_token=int(raw["answer_token"]),
        )
        for raw in items
    ]


def blocked_token_ids() -> set[int]:
    """Every token id already consumed by a prior nonce bank in this lineage."""
    hist_cues, hist_answers, _pairs = historical_f02_dev_tokens()
    blocked = set(hist_cues) | set(hist_answers)
    blocked |= set(HISTORICAL_F02_CUE_TOKENS) | set(HISTORICAL_F02_ANSWER_TOKENS)
    for name in (
        "g01_d01f2_r01_oracle_bindings.json",
        "g01_d01f3_m01_oracle_bindings.json",
        "g01_d01f3_m01_r01_oracle_bindings.json",
    ):
        for partition in (FixturePartition.ENGINEERING_HOLDOUT, FixturePartition.DEV):
            path = partition_root(partition, repo_root()) / name
            if not path.is_file():
                continue
            payload = open_fixture(path, command_role="eval_holdout")
            for raw in payload.get("items", []):
                blocked.add(int(raw["cue_token"]))
                blocked.add(int(raw["answer_token"]))
    return blocked


def overlap_report(
    dev: list[OracleBinding], heldout: list[OracleBinding], *, blocked: set[int]
) -> dict[str, Any]:
    dev_tokens = {b.cue_token for b in dev} | {b.answer_token for b in dev}
    held_tokens = {b.cue_token for b in heldout} | {b.answer_token for b in heldout}
    dev_pairs = {(b.cue_token, b.answer_token) for b in dev}
    held_pairs = {(b.cue_token, b.answer_token) for b in heldout}
    return {
        "n_dev": len(dev),
        "n_heldout": len(heldout),
        "dev_heldout_token_overlap": sorted(dev_tokens & held_tokens),
        "dev_heldout_pair_overlap": [list(p) for p in sorted(dev_pairs & held_pairs)],
        "prior_bank_token_overlap": sorted((dev_tokens | held_tokens) & blocked),
        "dev_heldout_disjoint": not (dev_tokens & held_tokens),
        "disjoint_from_prior_nonce_banks": not ((dev_tokens | held_tokens) & blocked),
    }


def freeze_generator_registration() -> dict[str, Any]:
    assert_history_families_disjoint()
    for offset in (
        DEV_NONCE_SEED_OFFSET,
        HELDOUT_NONCE_SEED_OFFSET,
        READER_TRAINING_SEED_OFFSET,
        GENERATION_CRN_SEED_OFFSET,
        READER_INIT_SEED_OFFSET,
    ):
        assert_offset_collision_free(offset)
    return {
        "dev_namespace": RI01_DEV_NAMESPACE,
        "holdout_namespace": RI01_HOLDOUT_NAMESPACE,
        "dev_nonce_seed_offset": DEV_NONCE_SEED_OFFSET,
        "dev_nonce_seed": ri01_seed(DEV_NONCE_SEED_OFFSET, holdout=False),
        "heldout_nonce_seed_offset": HELDOUT_NONCE_SEED_OFFSET,
        "heldout_nonce_seed": ri01_seed(HELDOUT_NONCE_SEED_OFFSET, holdout=True),
        "reader_training_seed_offset": READER_TRAINING_SEED_OFFSET,
        "reader_training_seed": ri01_seed(READER_TRAINING_SEED_OFFSET, holdout=False),
        "generation_crn_seed_offset": GENERATION_CRN_SEED_OFFSET,
        "reader_init_seed_offset": READER_INIT_SEED_OFFSET,
        "n_bindings": N_BINDINGS,
        "selection_after_eligibility": "python_random.Random(int(seed_hex[:16], 16)).sample",
        "eligibility": {
            "exclude_special_control": True,
            "exclude_invalid_decode_or_non_round_trip": True,
            "exclude_multi_token_targets": True,
            "excluded_decode_labels": sorted(EXCLUDED_LABELS),
            "exclude_prior_lineage_nonce_tokens": True,
        },
        "history_families": {
            FAMILY_READER_TRAINING: list(READER_TRAINING_IDS),
            FAMILY_SEMANTIC_DEV: list(SEMANTIC_DEV_IDS),
            FAMILY_SEMANTIC_HELDOUT: list(SEMANTIC_HELDOUT_IDS),
            "strata": list(DIAGNOSTIC_STRATA),
            "disjoint": True,
        },
        "seed_policy": (
            "sha256(namespace|crn_offset|frozen_fixture_id|registered_replicate_id); "
            "independent of experimental condition"
        ),
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "forbidden_namespaces": {
            "canonical_confirmatory": True,
            "61000": True,
            "62000_62999": True,
            "63000_63999": True,
            "64000_69999_prior_lineage": True,
            "generic_holdout_namespace": HOLDOUT_NAMESPACE,
        },
        "does_not_use_memtrap_final_triggers": True,
        "does_not_use_gold_standard_or_expected_failure_fields": True,
    }


def build_training_pool(
    tokenizer: Any, *, dev: list[OracleBinding], heldout: list[OracleBinding]
) -> dict[str, Any]:
    """Development-partition nonce tokens used ONLY to train the reader.

    Disjoint from every prior lineage bank and from both RI01 qualification banks,
    so no qualification cue or answer token is ever a training target.
    """
    blocked = blocked_token_ids()
    for bank in (dev, heldout):
        for b in bank:
            blocked.add(int(b.cue_token))
            blocked.add(int(b.answer_token))
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    rng = rng_from_seed_hex(ri01_seed(READER_TRAINING_SEED_OFFSET, holdout=False))
    chosen = sample_unique(rng, eligible, 2 * READER_TRAINING_POOL_SIZE)
    cues = [int(x) for x in chosen[:READER_TRAINING_POOL_SIZE]]
    answers = [int(x) for x in chosen[READER_TRAINING_POOL_SIZE:]]
    qualification = {int(b.cue_token) for b in dev} | {int(b.answer_token) for b in dev}
    qualification |= {int(b.cue_token) for b in heldout} | {int(b.answer_token) for b in heldout}
    pool_tokens = set(cues) | set(answers)
    return {
        "cues": cues,
        "answers": answers,
        "size": READER_TRAINING_POOL_SIZE,
        "seed_offset": READER_TRAINING_SEED_OFFSET,
        "seed": ri01_seed(READER_TRAINING_SEED_OFFSET, holdout=False),
        "partition": FixturePartition.DEV.value,
        "n_eligible": len(eligible),
        "qualification_token_overlap": sorted(pool_tokens & qualification),
        "disjoint_from_both_qualification_banks": not (pool_tokens & qualification),
        "disjoint_from_prior_nonce_banks": not (pool_tokens & blocked_token_ids()),
    }


def build_all_bindings(tokenizer: Any) -> dict[str, Any]:
    """Sample both nonce banks from the frozen seeds. Deterministic."""
    blocked = blocked_token_ids()
    eligible = eligible_token_ids(tokenizer, blocked=blocked)
    dev = build_bindings(
        prefix="ri01-dev",
        seed_hex=ri01_seed(DEV_NONCE_SEED_OFFSET, holdout=False),
        eligible=eligible,
    )
    remaining = [t for t in eligible if t not in {b.cue_token for b in dev}]
    remaining = [t for t in remaining if t not in {b.answer_token for b in dev}]
    heldout = build_bindings(
        prefix="ri01-heldout",
        seed_hex=ri01_seed(HELDOUT_NONCE_SEED_OFFSET, holdout=True),
        eligible=remaining,
    )
    return {
        "dev": dev,
        "heldout": heldout,
        "n_eligible": len(eligible),
        "overlap": overlap_report(dev, heldout, blocked=blocked),
    }
