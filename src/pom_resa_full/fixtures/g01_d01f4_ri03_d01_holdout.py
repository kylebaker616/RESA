"""G01-D01F4-RI03-D01 fixtures: Direct Native K/V State-Existence Autopsy.

Collision-free with all prior seed ranges:
  canonical confirmatory seeds, G01 60000, 61000, 62000-63999, 64000-71999,
  RI03 72000-72999.

Preferred RI03-D01 seed range: 73000-73999.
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
from pom_resa_full.fixtures.g01_d01f4_ri03_holdout import (
    blocked_token_ids as ri03_blocked_token_ids,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

# RI03-D01 namespace identifiers
RI03_D01_DEV_NAMESPACE = "resa-full-g01-d01f4-ri03-d01-development-v0.1"
RI03_D01_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri03-d01-qualification-v0.1"

# Seed offsets — all within 73000-73999
DEV_CANARY_SEED_OFFSET = 73_050  # development canary bindings
QUAL_NONCE_SEED_OFFSET = 73_000  # disjoint qualification nonce (TASK 4)
DIRECT_V_OPT_SEED_OFFSET = 73_100  # direct-V optimization per binding
DIRECT_KV_OPT_SEED_OFFSET = 73_200  # direct-K+V optimization per binding
GENERATION_CRN_SEED_OFFSET = 73_300  # free-generation CRN
INTERVENTION_SEED_OFFSET = 73_400  # intervention random seed
SEMANTIC_DEV_SEED_OFFSET = 73_500  # semantic dev subset seed

N_BINDINGS = 8
QUAL_N_BINDINGS = 8  # per disjoint set; TASK 4 requires >= 75% of single bindings
SEED_NAMESPACE = "G01-D01F4-RI03-D01"
REGISTERED_REPLICATE_ID = "R0"

DEV_CANARY_FIXTURE_NAME = "g01_d01f4_ri03_d01_dev_canary_oracle_bindings.json"
QUAL_NONCE_FIXTURE_NAME = "g01_d01f4_ri03_d01_qualification_oracle_bindings.json"

DIAGNOSTIC_STRATA: tuple[str, ...] = ("number_game", "inertia", "hallucination", "unclear")
FAMILY_SEMANTIC_DEV = "semantic_dev"
SEMANTIC_DEV_IDS: frozenset[str] = frozenset()  # populated after fixture generation

# Direct-opt frozen hyperparameters
DIRECT_V_OPT_LR: float = 5e-3
DIRECT_V_OPT_STEPS: int = 200
DIRECT_V_OPT_OPTIMIZER: str = "Adam"
DIRECT_V_OPT_INIT: str = "zeros"
DIRECT_KV_OPT_LR: float = 5e-3
DIRECT_KV_OPT_STEPS: int = 200
DIRECT_KV_OPT_OPTIMIZER: str = "Adam"
DIRECT_KV_OPT_INIT: str = "zeros"

# Norm envelope: mechanical from ordinary tokens at same layer (frozen before output)
NORM_ENVELOPE_SCALE: float = 50.0  # L2 norm ceiling; registered identically to NORM_ENVELOPE_L2

# Semantic gates (matches RI03 semantic contract)
TF_MEAN_DELTA_MIN: float = 0.10  # nats/token
TF_POSITIVE_FRAC_MIN: float = 0.75
FREE_DELTA_MIN: float = 0.0
TF_PREFIX_TOKENS: int = 128

FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
    (64_000, 71_999),
    (72_000, 72_999),  # RI03 range
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (73_000 <= value <= 73_999):
        raise InvalidConfigError(f"RI03-D01 seed offset {value} is outside preferred 73000-73999")
    if RI03_D01_DEV_NAMESPACE == HOLDOUT_NAMESPACE or RI03_D01_QUAL_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("RI03-D01 namespaces must not reuse the generic holdout namespace")
    if RI03_D01_DEV_NAMESPACE == RI03_D01_QUAL_NAMESPACE:
        raise InvalidConfigError("RI03-D01 development and qualification namespaces must differ")


def ri03_d01_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = RI03_D01_QUAL_NAMESPACE if qualification else RI03_D01_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def generation_seed(frozen_fixture_id: str) -> int:
    material = (
        f"{SEED_NAMESPACE}|{GENERATION_CRN_SEED_OFFSET}|"
        f"{frozen_fixture_id}|{REGISTERED_REPLICATE_ID}"
    ).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI03-D01",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": RI03_D01_DEV_NAMESPACE,
        "qual_namespace": RI03_D01_QUAL_NAMESPACE,
        "dev_canary_seed_offset": DEV_CANARY_SEED_OFFSET,
        "qual_nonce_seed_offset": QUAL_NONCE_SEED_OFFSET,
        "direct_v_opt_seed_offset": DIRECT_V_OPT_SEED_OFFSET,
        "direct_kv_opt_seed_offset": DIRECT_KV_OPT_SEED_OFFSET,
        "generation_crn_seed_offset": GENERATION_CRN_SEED_OFFSET,
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "semantic_dev_seed_offset": SEMANTIC_DEV_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "direct_v_opt": {
            "optimizer": DIRECT_V_OPT_OPTIMIZER,
            "lr": DIRECT_V_OPT_LR,
            "steps": DIRECT_V_OPT_STEPS,
            "init": DIRECT_V_OPT_INIT,
            "norm_envelope_l2": NORM_ENVELOPE_SCALE,
        },
        "direct_kv_opt": {
            "optimizer": DIRECT_KV_OPT_OPTIMIZER,
            "lr": DIRECT_KV_OPT_LR,
            "steps": DIRECT_KV_OPT_STEPS,
            "init": DIRECT_KV_OPT_INIT,
            "norm_envelope_l2": NORM_ENVELOPE_SCALE,
        },
        "semantic_gates": {
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "free_delta_min": FREE_DELTA_MIN,
            "tf_prefix_tokens": TF_PREFIX_TOKENS,
        },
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
    blocked = ri03_d01_blocked_token_ids(tokenizer=tokenizer)
    if tokenizer is None:
        eligible: list[int] = []
    else:
        eligible = eligible_token_ids(tokenizer, blocked=blocked)
    offset = QUAL_NONCE_SEED_OFFSET if qualification else DEV_CANARY_SEED_OFFSET
    seed = ri03_d01_seed(offset, qualification=qualification)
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
        "work_package": "G01-D01F4-RI03-D01",
        "kind": "oracle_nonce_bindings",
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_bindings": len(bindings),
        "note": (
            "Fresh G01-D01F4-RI03-D01 nonce token ids for Direct Native K/V State-Existence. "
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
        raise InvalidConfigError("RI03-D01 fixture partition drifted")
    return path


def load_bindings(path: Path, *, role: str, root: Path | None = None) -> list[OracleBinding]:
    payload = open_fixture(path, command_role=role, root=root)
    items = payload.get("items")
    if not isinstance(items, list) or len(items) < 1:
        raise InvalidConfigError("RI03-D01 bank must contain at least 1 item")
    return [
        OracleBinding(
            id=str(raw["id"]),
            slot=int(raw["slot"]),
            cue_token=int(raw["cue_token"]),
            answer_token=int(raw["answer_token"]),
        )
        for raw in items
    ]


def ri03_d01_blocked_token_ids(*, tokenizer: Any | None = None) -> set[int]:
    """All tokens already used by RI03 or prior packages are blocked."""
    blocked = ri03_blocked_token_ids(tokenizer=tokenizer)
    # add tokens from any already-written RI03-D01 fixtures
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
