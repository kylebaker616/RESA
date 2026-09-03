"""G01-D01F4-RI03-D02-R02 fixtures: functional real-prefill K/V association probe.

Collision-free with all prior seed ranges including RI03-D02-R01 75000-75999.
Preferred RI03-D02-R02 seed range: 76000-76999.

Does not open 61000. Does not reuse D02 or R01 banks as qualification items.
Does not rewrite R01's frozen global-vocabulary argmax gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import rng_from_seed_hex
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r01_holdout import (
    ordinary_token_ids,
    r01_blocked_token_ids,
    token_is_ordinary_surface,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

RI03_D02_R02_DEV_NAMESPACE = "resa-full-g01-d01f4-ri03-d02-r02-development-v0.1"
RI03_D02_R02_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri03-d02-r02-qualification-v0.1"

CALIBRATION_SEED_OFFSET = 76_050
TASK4_QUAL_SEED_OFFSET = 76_100
LOCALIZATION_DEV_SEED_OFFSET = 76_200
REDUCTION_QUAL_SEED_OFFSET = 76_300
INTERVENTION_SEED_OFFSET = 76_400
LAYER_DEV_SEED_OFFSET = 76_500
FREE_GEN_SEED_OFFSET = 76_600
WRONG_PERM_SEED_OFFSET = 76_700

N_BINDINGS = 8
N_CALIBRATION_BANKS = 1
N_TASK4_QUAL_BANKS = 4
N_LOCALIZATION_DEV_BANKS = 1
N_REDUCTION_QUAL_BANKS = 4
MIN_QUAL_EVALUATIONS = N_BINDINGS * N_TASK4_QUAL_BANKS  # 32
SEED_NAMESPACE = "G01-D01F4-RI03-D02-R02"
REGISTERED_REPLICATE_ID = "R0"

CALIBRATION_FIXTURE_NAME = "g01_d01f4_ri03_d02_r02_calibration_association_banks.json"
TASK4_QUAL_FIXTURE_NAME = "g01_d01f4_ri03_d02_r02_task4_qualification_association_banks.json"
LOCALIZATION_DEV_FIXTURE_NAME = "g01_d01f4_ri03_d02_r02_localization_dev_association_banks.json"
REDUCTION_QUAL_FIXTURE_NAME = (
    "g01_d01f4_ri03_d02_r02_reduction_qualification_association_banks.json"
)

# Plain-text continuation, compatible with sealed prefix_append_token_by_token.
TOKENIZATION_POLICY = "plain_text_add_special_tokens_false"
POSITION_POLICY_PRIMARY = "prefix_append_token_by_token"
PREFERRED_ANSWER_TOKEN_LEN = 1
MAX_ANSWER_TOKEN_LEN = 2
MIN_ELIGIBLE_SURFACES = 256

MEMORY_HEADER = "Lookup table:\n"
QUERY_HEADER = "Query:\n"
ARROW = " -> "
ROW_JOIN = "\n"
TABLE_QUERY_GAP = "\n\n"

FORMAT_ID = "lookup_table_eight_bindings_query_arrow_v1"
FORMAT_SPEC = {
    "format_id": FORMAT_ID,
    "memory_header": MEMORY_HEADER,
    "row": "{cue}" + ARROW + "{answer}",
    "table_query_gap": TABLE_QUERY_GAP,
    "query": QUERY_HEADER + "{cue}" + ARROW,
    "n_bindings": N_BINDINGS,
    "note": (
        "Prospectively frozen plain-text associative lookup. Query suffix is the "
        "ordinary continuation after the table. No special marker identifies the "
        "correct candidate. Pairings are randomly permuted per bank."
    ),
}

# Frozen probe prefixes for mechanical eligibility (not model-probability filters).
ANSWER_PREFIX_PROBES: tuple[str, ...] = (
    MEMORY_HEADER + "ProbeCue" + ARROW,
    QUERY_HEADER + "ProbeCue" + ARROW,
)
CUE_PREFIX_PROBES: tuple[str, ...] = (
    MEMORY_HEADER,
    QUERY_HEADER,
    "\n",
)

POM_INHERITED_STATE_CEILING_BYTES = 262_144
FULL_CONTEXT_CANDIDATE_ACC_MIN = 0.875
FULL_CONTEXT_MEAN_MARGIN_MIN_NATS = 1.0
FULL_CONTEXT_MEDIAN_MARGIN_MIN = 0.0
NO_MEMORY_CANDIDATE_ACC_MAX = 0.25
FULL_CONTEXT_MEAN_LOGPROB_LIFT_MIN_NATS = 1.0
TRANSPLANT_CANDIDATE_ACC_MIN = 0.875
TRANSPLANT_MARGIN_RECOVERY_MIN = 0.90
TRANSPLANT_LOGPROB_RECOVERY_MIN = 0.90
TRANSPLANT_AGREE_A_MIN = 0.90
REDUCTION_CANDIDATE_ACC_MIN = 0.875
REDUCTION_MARGIN_RETAIN_MIN = 0.75
REDUCTION_LOGPROB_RETAIN_MIN = 0.75
DONOR_SPECIFICITY_MIN = 0.75
SHAM_LOGPROB_TOLERANCE = 0.5

REDUCTION_RUNGS: tuple[int | str, ...] = ("full", 16, 8, 4, 2, 1)
LAYER_GROUP_NAMES: tuple[str, ...] = (
    "all_layers",
    "early_middle",
    "middle_late",
    "late_half",
)
DEVELOPMENT_LAYER_PROBE_POSITIONS = 8
DEVELOPMENT_CAUSAL_LAYER_COUNT = 12

POSITION_SELECTION_ALGORITHM: dict[str, Any] = {
    "id": "mean_bank_restoration_correct_logprob_rank_v1",
    "score": (
        "mean correct-answer sequence logprob across the bank's eight target-cue "
        "queries when only that source position's genuine K/V is restored and all "
        "other source positions are zeroed"
    ),
    "rank": "descending mean restoration logprob; ties broken by lower position index",
    "k_policy": (
        "k is taken from the frozen reduction ladder; never chosen per "
        "qualification item from that item's candidate-accuracy outcome"
    ),
    "one_ranking_per_bank_not_per_answer": True,
    "development_fixtures_only_for_algorithm_and_layer_group_freeze": True,
    "qualification_applies_frozen_algorithm": True,
}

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
    (74_000, 74_999),
    (75_000, 75_999),
)


@dataclass(frozen=True)
class SurfaceRecord:
    surface: str
    standalone_ids: list[int]
    contextual_ids: list[int]
    prefix_stable: bool
    probe_results: tuple[dict[str, Any], ...]


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (76_000 <= value <= 76_999):
        raise InvalidConfigError(
            f"RI03-D02-R02 seed offset {value} is outside preferred 76000-76999"
        )
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI03-D02-R02 must not open 61000")
    if (
        RI03_D02_R02_DEV_NAMESPACE == HOLDOUT_NAMESPACE
        or RI03_D02_R02_QUAL_NAMESPACE == HOLDOUT_NAMESPACE
    ):
        raise InvalidConfigError("RI03-D02-R02 namespaces must not reuse the generic holdout name")
    if RI03_D02_R02_DEV_NAMESPACE == RI03_D02_R02_QUAL_NAMESPACE:
        raise InvalidConfigError(
            "RI03-D02-R02 development and qualification namespaces must differ"
        )


def ri03_d02_r02_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = RI03_D02_R02_QUAL_NAMESPACE if qualification else RI03_D02_R02_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI03-D02-R02",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": RI03_D02_R02_DEV_NAMESPACE,
        "qual_namespace": RI03_D02_R02_QUAL_NAMESPACE,
        "calibration_seed_offset": CALIBRATION_SEED_OFFSET,
        "task4_qual_seed_offset": TASK4_QUAL_SEED_OFFSET,
        "localization_dev_seed_offset": LOCALIZATION_DEV_SEED_OFFSET,
        "reduction_qual_seed_offset": REDUCTION_QUAL_SEED_OFFSET,
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "layer_dev_seed_offset": LAYER_DEV_SEED_OFFSET,
        "free_gen_seed_offset": FREE_GEN_SEED_OFFSET,
        "wrong_perm_seed_offset": WRONG_PERM_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "n_bindings": N_BINDINGS,
        "n_calibration_banks": N_CALIBRATION_BANKS,
        "n_task4_qual_banks": N_TASK4_QUAL_BANKS,
        "n_localization_dev_banks": N_LOCALIZATION_DEV_BANKS,
        "n_reduction_qual_banks": N_REDUCTION_QUAL_BANKS,
        "min_qual_evaluations": MIN_QUAL_EVALUATIONS,
        "format_spec": FORMAT_SPEC,
        "tokenization_policy": TOKENIZATION_POLICY,
        "position_policy_primary": POSITION_POLICY_PRIMARY,
        "preferred_answer_token_len": PREFERRED_ANSWER_TOKEN_LEN,
        "max_answer_token_len": MAX_ANSWER_TOKEN_LEN,
        "eligibility_not_defined_by_model_probability": True,
        "position_selection_algorithm": POSITION_SELECTION_ALGORITHM,
        "reduction_rungs": list(REDUCTION_RUNGS),
        "layer_group_names": list(LAYER_GROUP_NAMES),
        "development_layer_probe_positions": DEVELOPMENT_LAYER_PROBE_POSITIONS,
        "development_causal_layer_count": DEVELOPMENT_CAUSAL_LAYER_COUNT,
        "gates": {
            "full_context_candidate_acc_min": FULL_CONTEXT_CANDIDATE_ACC_MIN,
            "full_context_mean_margin_min_nats": FULL_CONTEXT_MEAN_MARGIN_MIN_NATS,
            "full_context_median_margin_min": FULL_CONTEXT_MEDIAN_MARGIN_MIN,
            "no_memory_candidate_acc_max": NO_MEMORY_CANDIDATE_ACC_MAX,
            "full_context_mean_logprob_lift_min_nats": FULL_CONTEXT_MEAN_LOGPROB_LIFT_MIN_NATS,
            "transplant_candidate_acc_min": TRANSPLANT_CANDIDATE_ACC_MIN,
            "transplant_margin_recovery_min": TRANSPLANT_MARGIN_RECOVERY_MIN,
            "transplant_logprob_recovery_min": TRANSPLANT_LOGPROB_RECOVERY_MIN,
            "transplant_agree_a_min": TRANSPLANT_AGREE_A_MIN,
            "reduction_candidate_acc_min": REDUCTION_CANDIDATE_ACC_MIN,
            "reduction_margin_retain_min": REDUCTION_MARGIN_RETAIN_MIN,
            "reduction_logprob_retain_min": REDUCTION_LOGPROB_RETAIN_MIN,
            "donor_specificity_min": DONOR_SPECIFICITY_MIN,
            "sham_logprob_tolerance": SHAM_LOGPROB_TOLERANCE,
        },
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "does_not_open_61000": True,
        "does_not_rewrite_r01_frozen_gate": True,
        "r01_gate_preserved": "FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED",
    }


def encode_plain(tokenizer: Any, text: str) -> list[int]:
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def contextual_continuation(
    tokenizer: Any, prefix: str, surface: str
) -> tuple[bool, list[int], list[int]]:
    prefix_ids = encode_plain(tokenizer, prefix)
    standalone_ids = encode_plain(tokenizer, surface)
    combined_ids = encode_plain(tokenizer, prefix + surface)
    stable = combined_ids[: len(prefix_ids)] == prefix_ids
    contextual_ids = combined_ids[len(prefix_ids) :] if stable else []
    return stable, contextual_ids, standalone_ids


def probe_surface(tokenizer: Any, surface: str, prefixes: tuple[str, ...]) -> SurfaceRecord:
    standalone = encode_plain(tokenizer, surface)
    results: list[dict[str, Any]] = []
    contextual: list[int] | None = None
    all_stable = True
    for prefix in prefixes:
        stable, ctx, stand = contextual_continuation(tokenizer, prefix, surface)
        results.append(
            {
                "prefix": prefix,
                "prefix_stable": bool(stable),
                "contextual_ids": list(ctx),
                "standalone_ids": list(stand),
                "contextual_len": len(ctx),
            }
        )
        if not stable:
            all_stable = False
            continue
        if contextual is None:
            contextual = list(ctx)
        elif list(ctx) != contextual:
            # Same surface must yield a consistent continuation length across probes.
            if len(ctx) != len(contextual):
                all_stable = False
    return SurfaceRecord(
        surface=surface,
        standalone_ids=list(standalone),
        contextual_ids=list(contextual or []),
        prefix_stable=bool(all_stable and contextual is not None and len(contextual) >= 1),
        probe_results=tuple(results),
    )


def eligible_surfaces(
    tokenizer: Any,
    *,
    blocked: set[int],
    prefixes: tuple[str, ...],
    token_len: int,
) -> list[SurfaceRecord]:
    ordinary_ids = ordinary_token_ids(tokenizer, blocked=blocked)
    records: list[SurfaceRecord] = []
    seen_surfaces: set[str] = set()
    for token_id in ordinary_ids:
        surface = str(tokenizer.decode([int(token_id)], skip_special_tokens=False))
        if surface in seen_surfaces:
            continue
        if not token_is_ordinary_surface(surface):
            continue
        seen_surfaces.add(surface)
        record = probe_surface(tokenizer, surface, prefixes)
        if not record.prefix_stable:
            continue
        if len(record.contextual_ids) != int(token_len):
            continue
        records.append(record)
    return records


def two_token_surfaces(
    tokenizer: Any,
    *,
    one_token: list[SurfaceRecord],
    prefixes: tuple[str, ...],
    limit: int,
    rng_seed_hex: str,
) -> list[SurfaceRecord]:
    rng = rng_from_seed_hex(rng_seed_hex)
    pool = list(one_token)
    rng.shuffle(pool)
    records: list[SurfaceRecord] = []
    seen: set[str] = set()
    for first in pool:
        for second in pool:
            if first.surface == second.surface:
                continue
            surface = first.surface + second.surface
            if surface in seen:
                continue
            seen.add(surface)
            record = probe_surface(tokenizer, surface, prefixes)
            if record.prefix_stable and len(record.contextual_ids) == 2:
                records.append(record)
            if len(records) >= int(limit):
                return records
    return records


def render_memory_text(pairs: list[tuple[str, str]]) -> str:
    rows = [f"{cue}{ARROW}{answer}" for cue, answer in pairs]
    return MEMORY_HEADER + ROW_JOIN.join(rows) + TABLE_QUERY_GAP


def render_query_text(cue: str) -> str:
    return f"{QUERY_HEADER}{cue}{ARROW}"


def permute_unique(rng: Any, n: int, *, forbidden: tuple[int, ...] | None = None) -> list[int]:
    for _ in range(1024):
        order = list(range(int(n)))
        rng.shuffle(order)
        if forbidden is not None:
            if tuple(order) == tuple(forbidden):
                continue
            if any(order[i] == forbidden[i] for i in range(int(n))):
                continue
        return order
    raise InvalidConfigError("failed to sample a distinct pairing permutation")


def build_bank_payload(
    *,
    bank_id: str,
    seed_hex: str,
    wrong_seed_hex: str,
    cues: list[SurfaceRecord],
    answers: list[SurfaceRecord],
) -> dict[str, Any]:
    if len(cues) != N_BINDINGS or len(answers) != N_BINDINGS:
        raise InvalidConfigError(
            "each association bank must contain exactly eight cues and answers"
        )
    rng = rng_from_seed_hex(seed_hex)
    pairing = permute_unique(rng, N_BINDINGS)
    wrong_rng = rng_from_seed_hex(wrong_seed_hex)
    wrong_pairing = permute_unique(wrong_rng, N_BINDINGS, forbidden=tuple(pairing))
    items = []
    wrong_items = []
    for slot in range(N_BINDINGS):
        cue = cues[slot]
        answer = answers[pairing[slot]]
        wrong_answer = answers[wrong_pairing[slot]]
        items.append(
            {
                "slot": slot,
                "cue_surface": cue.surface,
                "answer_surface": answer.surface,
                "cue_standalone_ids": cue.standalone_ids,
                "answer_standalone_ids": answer.standalone_ids,
                "cue_contextual_ids": cue.contextual_ids,
                "answer_contextual_ids": answer.contextual_ids,
                "pairing_index": pairing[slot],
            }
        )
        wrong_items.append(
            {
                "slot": slot,
                "cue_surface": cue.surface,
                "answer_surface": wrong_answer.surface,
                "cue_standalone_ids": cue.standalone_ids,
                "answer_standalone_ids": wrong_answer.standalone_ids,
                "cue_contextual_ids": cue.contextual_ids,
                "answer_contextual_ids": wrong_answer.contextual_ids,
                "pairing_index": wrong_pairing[slot],
            }
        )
    answer_lens = {len(list(item["answer_contextual_ids"])) for item in items}
    if len(answer_lens) != 1:
        raise InvalidConfigError("all answers in a bank must have the same contextual token length")
    return {
        "bank_id": bank_id,
        "n_bindings": N_BINDINGS,
        "answer_token_len": int(next(iter(answer_lens))),
        "pairing": pairing,
        "wrong_pairing": wrong_pairing,
        "items": items,
        "wrong_valid_donor_items": wrong_items,
        "format_id": FORMAT_ID,
    }


def build_banks(
    *,
    prefix: str,
    n_banks: int,
    seed_hex: str,
    wrong_seed_hex: str,
    cue_pool: list[SurfaceRecord],
    answer_pool: list[SurfaceRecord],
) -> list[dict[str, Any]]:
    rng = rng_from_seed_hex(seed_hex)
    n_cues = int(n_banks) * N_BINDINGS
    if len(cue_pool) < n_cues:
        raise InvalidConfigError(
            f"eligible cue pool too small for {n_banks} banks (cues={len(cue_pool)}, need={n_cues})"
        )
    chosen_cues = rng.sample(list(cue_pool), n_cues)
    cue_surfaces = {c.surface for c in chosen_cues}
    answer_candidates = [a for a in answer_pool if a.surface not in cue_surfaces]
    if len(answer_candidates) < n_cues:
        raise InvalidConfigError(
            f"eligible answer pool too small after cue disjointness "
            f"(answers={len(answer_candidates)}, need={n_cues})"
        )
    chosen_answers = rng.sample(list(answer_candidates), n_cues)
    banks: list[dict[str, Any]] = []
    for bank_i in range(int(n_banks)):
        start = bank_i * N_BINDINGS
        banks.append(
            build_bank_payload(
                bank_id=f"{prefix}-{bank_i}",
                seed_hex=f"{seed_hex}{bank_i:02x}",
                wrong_seed_hex=f"{wrong_seed_hex}{bank_i:02x}",
                cues=chosen_cues[start : start + N_BINDINGS],
                answers=chosen_answers[start : start + N_BINDINGS],
            )
        )
    return banks


def banks_payload(
    banks: list[dict[str, Any]],
    *,
    partition: FixturePartition,
    namespace: str,
    seed_offset: int,
    seed: str,
    role: str,
    answer_token_len: int,
) -> dict[str, Any]:
    return {
        "partition": partition.value,
        "track": "resa-full",
        "work_package": "G01-D01F4-RI03-D02-R02",
        "kind": "associative_lookup_banks",
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_banks": len(banks),
        "n_bindings_per_bank": N_BINDINGS,
        "n_evaluations": len(banks) * N_BINDINGS,
        "answer_token_len": int(answer_token_len),
        "format_id": FORMAT_ID,
        "note": (
            "Fresh G01-D01F4-RI03-D02-R02 eight-binding associative lookup banks. "
            "Not confirmatory. Not promoted. Not a MemoryTrap trigger. Not compact E. "
            "Answer identities carry no semantic relationship to cues."
        ),
        "banks": banks,
    }


def fixture_path(name: str, *, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / name


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI03-D02-R02 fixture partition drifted")
    return path


def load_banks(path: Path, *, role: str, root: Path | None = None) -> list[dict[str, Any]]:
    payload = open_fixture(path, command_role=role, root=root)
    banks = payload.get("banks")
    if not isinstance(banks, list) or len(banks) < 1:
        raise InvalidConfigError("RI03-D02-R02 fixture must contain at least 1 bank")
    return [dict(bank) for bank in banks]


def r02_blocked_token_ids(*, tokenizer: Any | None = None) -> set[int]:
    blocked = r01_blocked_token_ids(tokenizer=tokenizer)
    for name in (
        CALIBRATION_FIXTURE_NAME,
        TASK4_QUAL_FIXTURE_NAME,
        LOCALIZATION_DEV_FIXTURE_NAME,
        REDUCTION_QUAL_FIXTURE_NAME,
    ):
        path = fixture_path(name)
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for bank in payload.get("banks", []):
                for item in list(bank.get("items", [])) + list(
                    bank.get("wrong_valid_donor_items", [])
                ):
                    for key in (
                        "cue_standalone_ids",
                        "answer_standalone_ids",
                        "cue_contextual_ids",
                        "answer_contextual_ids",
                    ):
                        for token_id in item.get(key, []):
                            blocked.add(int(token_id))
        except Exception:
            pass
    blocked.discard(-1)
    return blocked
