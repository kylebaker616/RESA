"""G01-D01F2-R01 engineering-holdout oracle bindings.

Collision-free with canonical confirmatory seeds, 61000, 62000-62999,
63000-63999, G01 60000, and historical F02 development binding IDs.
Token eligibility is frozen before reader execution. Selection after
eligibility is deterministic from the frozen seed and does not search
for tokens ALT-B reconstructs well.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.injection_diagnosis import classify_decoded_token
from pom_resa_full.eval.oracle_payload import OracleBinding, default_oracle_fixture_path
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

R01_HOLDOUT_NAMESPACE = "resa-full-g01-d01f2-r01-engineering-holdout-v0.1"
GOVERNING_SEED_OFFSET = 64_000
REPLICATE_SEED_OFFSET = 64_100
SANITY_SEED_OFFSET = 64_256
N_BINDINGS = 8
N_SANITY_TOKENS = 256
REPLICATE_ROLE = "secondary_robustness_evidence"
REPLICATE_REQUIRED_CORROBORATION = False

HISTORICAL_F02_CUE_TOKENS = frozenset(range(8, 16))
HISTORICAL_F02_ANSWER_TOKENS = frozenset(range(24, 32))
FORBIDDEN_SEED_OFFSETS: frozenset[int] = frozenset(
    {0, 10_000, 20_000, 30_000, 40_000, 50_000, 51_000, 52_000, 53_000}
)
FORBIDDEN_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (G01_DEV_OFFSET, G01_DEV_OFFSET + 999),
    (G01_PROMOTED_OFFSET, G01_PROMOTED_OFFSET + 999),
    (MT3_DEV_NAMESPACE_START, MT3_DEV_NAMESPACE_START + 999),
    (MT3_PROMOTED_NAMESPACE_START, MT3_PROMOTED_NAMESPACE_START + 999),
)

EXCLUDED_LABELS = frozenset(
    {"special", "empty", "whitespace", "byte-like", "control", "nonprintable"}
)


def assert_offset_collision_free(offset: int) -> None:
    if int(offset) in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {offset} collides with inspected namespace")
    if int(offset) == G01_PROMOTED_OFFSET:
        raise InvalidConfigError("seed offset collides with 61000")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= int(offset) <= end:
            raise InvalidConfigError(f"seed offset {offset} collides with reserved [{start},{end}]")
    if R01_HOLDOUT_NAMESPACE == HOLDOUT_NAMESPACE:
        raise InvalidConfigError("R01 holdout namespace must not reuse the generic holdout name")


def r01_seed(offset: int) -> str:
    assert_offset_collision_free(offset)
    return derive_holdout_seed(int(offset), namespace=R01_HOLDOUT_NAMESPACE)


def rng_from_seed_hex(seed_hex: str) -> random.Random:
    return random.Random(int(seed_hex[:16], 16))


def historical_f02_dev_tokens() -> tuple[set[int], set[int], set[tuple[int, int]]]:
    payload = json.loads(default_oracle_fixture_path().read_text(encoding="utf-8"))
    cues: set[int] = set()
    answers: set[int] = set()
    pairs: set[tuple[int, int]] = set()
    for item in payload["items"]:
        cue = int(item["cue_token"])
        answer = int(item["answer_token"])
        cues.add(cue)
        answers.add(answer)
        pairs.add((cue, answer))
    cues |= HISTORICAL_F02_CUE_TOKENS
    answers |= HISTORICAL_F02_ANSWER_TOKENS
    return cues, answers, pairs


def token_is_eligible(
    tokenizer: Any,
    token_id: int,
    *,
    special_ids: set[int],
    blocked: set[int],
) -> bool:
    if int(token_id) in blocked:
        return False
    if int(token_id) in special_ids:
        return False
    decoded = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    encoded = tokenizer.encode(decoded, add_special_tokens=False)
    if list(encoded) != [int(token_id)]:
        return False
    labels = classify_decoded_token(int(token_id), decoded, special_ids)
    if any(label in EXCLUDED_LABELS for label in labels):
        return False
    return True


def eligible_token_ids(tokenizer: Any, *, blocked: set[int]) -> list[int]:
    vocab = int(getattr(tokenizer, "vocab_size", 0) or 0)
    if vocab < 1:
        raise InvalidConfigError("tokenizer vocab_size is required")
    special = {int(i) for i in tokenizer.all_special_ids}
    eligible: list[int] = []
    for token_id in range(vocab):
        if token_is_eligible(tokenizer, token_id, special_ids=special, blocked=blocked):
            eligible.append(int(token_id))
    if len(eligible) < (2 * N_BINDINGS + N_SANITY_TOKENS):
        raise InvalidConfigError("eligible token pool is too small for R01 holdout + sanity")
    return eligible


def sample_unique(rng: random.Random, pool: list[int], n: int) -> list[int]:
    if n > len(pool):
        raise InvalidConfigError("cannot sample more tokens than the eligible pool")
    return rng.sample(list(pool), n)


def build_bindings(
    *,
    prefix: str,
    seed_hex: str,
    eligible: list[int],
) -> list[OracleBinding]:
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
    bindings: list[OracleBinding], *, seed_offset: int, seed: str
) -> dict[str, Any]:
    return {
        "partition": FixturePartition.ENGINEERING_HOLDOUT.value,
        "track": "resa-full",
        "work_package": "G01-D01F2-R01",
        "kind": "oracle_nonce_bindings",
        "namespace": R01_HOLDOUT_NAMESPACE,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "n_bindings": len(bindings),
        "note": (
            "Engineering-holdout nonce token ids for G01-D01F2-R01. "
            "Not confirmatory. Not promoted. Not the D01F2 development oracle."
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


def overlap_with_historical(
    bindings: list[OracleBinding],
    *,
    hist_cues: set[int],
    hist_answers: set[int],
    hist_pairs: set[tuple[int, int]],
) -> dict[str, Any]:
    cues = {b.cue_token for b in bindings}
    answers = {b.answer_token for b in bindings}
    pairs = {(b.cue_token, b.answer_token) for b in bindings}
    ids = {b.id for b in bindings}
    return {
        "n_bindings": len(bindings),
        "cue_overlap_with_historical_f02": sorted(cues & hist_cues),
        "answer_overlap_with_historical_f02": sorted(answers & hist_answers),
        "pair_overlap_with_historical_f02": [list(p) for p in sorted(pairs & hist_pairs)],
        "id_overlap_with_dev_oracle": sorted(ids & {f"dev-oracle-{i}" for i in range(N_BINDINGS)}),
        "disjoint_from_d01_d01f2_development_oracle": (
            not (cues & hist_cues)
            and not (answers & hist_answers)
            and not (pairs & hist_pairs)
            and not (ids & {f"dev-oracle-{i}" for i in range(N_BINDINGS)})
        ),
    }


def write_holdout_fixture(payload: dict[str, Any], *, root: Path | None = None) -> Path:
    out_dir = partition_root(FixturePartition.ENGINEERING_HOLDOUT, root or repo_root())
    path = out_dir / "g01_d01f2_r01_oracle_bindings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role="eval_holdout", root=root)
    if opened.get("partition") != FixturePartition.ENGINEERING_HOLDOUT.value:
        raise InvalidConfigError("holdout fixture partition drifted")
    return path


def load_r01_holdout_bindings(*, path: Path, root: Path | None = None) -> list[OracleBinding]:
    payload = open_fixture(path, command_role="eval_holdout", root=root)
    if payload.get("partition") != FixturePartition.ENGINEERING_HOLDOUT.value:
        raise InvalidConfigError("R01 bindings must live in the engineering-holdout partition")
    items = payload.get("items")
    if not isinstance(items, list) or len(items) != N_BINDINGS:
        raise InvalidConfigError(f"R01 holdout must contain exactly {N_BINDINGS} items")
    return [
        OracleBinding(
            id=str(raw["id"]),
            slot=int(raw["slot"]),
            cue_token=int(raw["cue_token"]),
            answer_token=int(raw["answer_token"]),
        )
        for raw in items
    ]


def freeze_generator_registration() -> dict[str, Any]:
    assert_offset_collision_free(GOVERNING_SEED_OFFSET)
    assert_offset_collision_free(REPLICATE_SEED_OFFSET)
    assert_offset_collision_free(SANITY_SEED_OFFSET)
    return {
        "namespace": R01_HOLDOUT_NAMESPACE,
        "governing_seed_offset": GOVERNING_SEED_OFFSET,
        "governing_seed": r01_seed(GOVERNING_SEED_OFFSET),
        "replicate_seed_offset": REPLICATE_SEED_OFFSET,
        "replicate_seed": r01_seed(REPLICATE_SEED_OFFSET),
        "replicate_role": REPLICATE_ROLE,
        "replicate_is_required_corroboration": REPLICATE_REQUIRED_CORROBORATION,
        "sanity_seed_offset": SANITY_SEED_OFFSET,
        "sanity_seed": r01_seed(SANITY_SEED_OFFSET),
        "n_bindings": N_BINDINGS,
        "n_sanity_tokens": N_SANITY_TOKENS,
        "selection_after_eligibility": "python_random.Random(int(seed_hex[:16], 16)).sample",
        "does_not_search_alt_b_reconstruction_quality": True,
        "does_not_use_oracle_answer_labels_to_construct_projection": True,
        "eligibility": {
            "exclude_special_control": True,
            "exclude_invalid_decode_or_non_round_trip": True,
            "exclude_multi_token_targets": True,
            "exclude_historical_f02_cue_tokens": sorted(HISTORICAL_F02_CUE_TOKENS),
            "exclude_historical_f02_answer_tokens": sorted(HISTORICAL_F02_ANSWER_TOKENS),
            "excluded_decode_labels": sorted(EXCLUDED_LABELS),
        },
        "forbidden_namespaces": {
            "canonical_confirmatory": True,
            "61000": True,
            "62000_62999": True,
            "63000_63999": True,
            "prior_f02_development_binding_ids": ["dev-oracle-0", "dev-oracle-7"],
            "generic_holdout_namespace": HOLDOUT_NAMESPACE,
        },
    }
