"""G01-D01F4-RI03-D02-R01 fixtures: functional real-prefill K/V memory qualification.

Collision-free with all prior seed ranges including RI03-D02 74000-74999.
Preferred RI03-D02-R01 seed range: 75000-75999.

Does not open 61000. Does not reuse D02 nonce banks as qualification items.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.fixtures.firewall import FixturePartition, open_fixture, partition_root
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import rng_from_seed_hex, sample_unique
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_holdout import (
    ri03_d02_blocked_token_ids as d02_blocked_token_ids,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_DEV_NAMESPACE_START,
    MT3_PROMOTED_NAMESPACE_START,
)
from pom_resa_full.fixtures.holdout import HOLDOUT_NAMESPACE, derive_holdout_seed
from pom_resa_full.paths import repo_root

RI03_D02_R01_DEV_NAMESPACE = "resa-full-g01-d01f4-ri03-d02-r01-development-v0.1"
RI03_D02_R01_QUAL_NAMESPACE = "resa-full-g01-d01f4-ri03-d02-r01-qualification-v0.1"

CALIBRATION_SEED_OFFSET = 75_050
TASK1_QUAL_SEED_OFFSET = 75_100
LOCALIZATION_DEV_SEED_OFFSET = 75_200
REDUCTION_QUAL_SEED_OFFSET = 75_300
INTERVENTION_SEED_OFFSET = 75_400
LAYER_DEV_SEED_OFFSET = 75_500
FREE_GEN_SEED_OFFSET = 75_600

N_BINDINGS = 8
SEED_NAMESPACE = "G01-D01F4-RI03-D02-R01"
REGISTERED_REPLICATE_ID = "R0"

CALIBRATION_FIXTURE_NAME = "g01_d01f4_ri03_d02_r01_calibration_oracle_bindings.json"
TASK1_QUAL_FIXTURE_NAME = "g01_d01f4_ri03_d02_r01_task1_qualification_oracle_bindings.json"
LOCALIZATION_DEV_FIXTURE_NAME = "g01_d01f4_ri03_d02_r01_localization_dev_oracle_bindings.json"
REDUCTION_QUAL_FIXTURE_NAME = "g01_d01f4_ri03_d02_r01_reduction_qualification_oracle_bindings.json"

# Teacher-forced first-answer-token diagnostic uses non-thinking chat wrap so the
# registered answer position is the first generated token. G00-D02 thinking is
# recorded as mechanically incompatible with that scoring position.
ENABLE_THINKING = False
ADD_GENERATION_PROMPT = True
TOKENIZATION_POLICY = "chat_template_user_concat_prefix_stable"
POSITION_POLICY_PRIMARY = "prefix_append_token_by_token"

POM_INHERITED_STATE_CEILING_BYTES = 262_144
FULL_CONTEXT_ARGMAX_MIN = 0.75
FULL_CONTEXT_LIFT_MIN_NATS = 1.0
TRANSPLANT_RECOVERY_MIN = 0.90
TRANSPLANT_ARGMAX_MIN = 0.75
TRANSPLANT_AGREE_A_MIN = 0.75
REDUCTION_ARGMAX_MIN = 0.75
REDUCTION_LIFT_RETAIN_MIN = 0.75
DONOR_SPECIFICITY_MIN = 0.75
TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF = 1.0

REDUCTION_RUNGS: tuple[int | str, ...] = ("full", 16, 8, 4, 2, 1)
LAYER_GROUP_NAMES: tuple[str, ...] = (
    "all_layers",
    "early_middle",
    "middle_late",
    "late_half",
)
DEVELOPMENT_LAYER_PROBE_POSITIONS = 8
DEVELOPMENT_CAUSAL_LAYER_COUNT = 12

ORDINARY_MIN_LEN = 2
ORDINARY_MAX_LEN = 12


@dataclass(frozen=True)
class PromptTemplate:
    template_id: str
    memory: str
    query: str
    instruction_note: str

    def memory_text(self, *, cue: str, answer: str) -> str:
        return self.memory.format(cue=cue, answer=answer)

    def query_text(self, *, cue: str) -> str:
        return self.query.format(cue=cue)


# Exactly three prospectively registered templates. Each specifies answer format.
PROMPT_TEMPLATES: tuple[PromptTemplate, ...] = (
    PromptTemplate(
        template_id="T1_explicit_code_answer",
        memory="The code associated with {cue} is {answer}.\n\n",
        query=("Question: What is the code associated with {cue}?\nAnswer:"),
        instruction_note="explicit code-association; first generated token is the code",
    ),
    PromptTemplate(
        template_id="T2_access_code_only",
        memory=(
            "Remember this fact. The access code for {cue} is {answer}. "
            "When asked, reply with only that access code.\n\n"
        ),
        query=(
            "Question: What is the access code for {cue}?\n"
            "Reply with only the access code.\n"
            "Answer:"
        ),
        instruction_note="access-code instruction with only-the-code constraint",
    ),
    PromptTemplate(
        template_id="T3_lookup_table",
        memory="Lookup table:\n{cue} -> {answer}\n\n",
        query=(
            "Query: What value is stored for {cue}?\nReply with only the stored value.\nAnswer:"
        ),
        instruction_note="lookup-table readback with only-the-value constraint",
    ),
)

POSITION_SELECTION_ALGORITHM: dict[str, Any] = {
    "id": "single_position_restoration_target_logprob_rank_v1",
    "score": (
        "target_logprob of the destination continuation when only that source "
        "position's genuine K/V is restored and all other source positions are zeroed"
    ),
    "rank": "descending target_logprob; ties broken by lower position index",
    "k_policy": (
        "k is taken from the frozen reduction ladder; never chosen per "
        "qualification item from that item's argmax outcome"
    ),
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
)


def assert_offset_collision_free(offset: int) -> None:
    value = int(offset)
    if value in FORBIDDEN_SEED_OFFSETS:
        raise InvalidConfigError(f"seed offset {value} collides with an inspected namespace")
    for start, end in FORBIDDEN_SEED_RANGES:
        if start <= value <= end:
            raise InvalidConfigError(f"seed offset {value} collides with reserved [{start},{end}]")
    if not (75_000 <= value <= 75_999):
        raise InvalidConfigError(
            f"RI03-D02-R01 seed offset {value} is outside preferred 75000-75999"
        )
    if G01_PROMOTED_OFFSET <= value <= G01_PROMOTED_OFFSET + 999:
        raise InvalidConfigError("RI03-D02-R01 must not open 61000")
    if (
        RI03_D02_R01_DEV_NAMESPACE == HOLDOUT_NAMESPACE
        or RI03_D02_R01_QUAL_NAMESPACE == HOLDOUT_NAMESPACE
    ):
        raise InvalidConfigError("RI03-D02-R01 namespaces must not reuse the generic holdout name")
    if RI03_D02_R01_DEV_NAMESPACE == RI03_D02_R01_QUAL_NAMESPACE:
        raise InvalidConfigError(
            "RI03-D02-R01 development and qualification namespaces must differ"
        )


def ri03_d02_r01_seed(offset: int, *, qualification: bool) -> str:
    assert_offset_collision_free(offset)
    namespace = RI03_D02_R01_QUAL_NAMESPACE if qualification else RI03_D02_R01_DEV_NAMESPACE
    return derive_holdout_seed(int(offset), namespace=namespace)


def freeze_generator_registration() -> dict[str, Any]:
    return {
        "work_package": "G01-D01F4-RI03-D02-R01",
        "seed_namespace": SEED_NAMESPACE,
        "registered_replicate_id": REGISTERED_REPLICATE_ID,
        "dev_namespace": RI03_D02_R01_DEV_NAMESPACE,
        "qual_namespace": RI03_D02_R01_QUAL_NAMESPACE,
        "calibration_seed_offset": CALIBRATION_SEED_OFFSET,
        "task1_qual_seed_offset": TASK1_QUAL_SEED_OFFSET,
        "localization_dev_seed_offset": LOCALIZATION_DEV_SEED_OFFSET,
        "reduction_qual_seed_offset": REDUCTION_QUAL_SEED_OFFSET,
        "intervention_seed_offset": INTERVENTION_SEED_OFFSET,
        "layer_dev_seed_offset": LAYER_DEV_SEED_OFFSET,
        "free_gen_seed_offset": FREE_GEN_SEED_OFFSET,
        "forbidden_ranges": list(FORBIDDEN_SEED_RANGES),
        "n_bindings": N_BINDINGS,
        "prompt_templates": [
            {
                "template_id": t.template_id,
                "memory": t.memory,
                "query": t.query,
                "instruction_note": t.instruction_note,
            }
            for t in PROMPT_TEMPLATES
        ],
        "enable_thinking": ENABLE_THINKING,
        "add_generation_prompt": ADD_GENERATION_PROMPT,
        "tokenization_policy": TOKENIZATION_POLICY,
        "position_policy_primary": POSITION_POLICY_PRIMARY,
        "position_selection_algorithm": POSITION_SELECTION_ALGORITHM,
        "reduction_rungs": list(REDUCTION_RUNGS),
        "layer_group_names": list(LAYER_GROUP_NAMES),
        "development_layer_probe_positions": DEVELOPMENT_LAYER_PROBE_POSITIONS,
        "development_causal_layer_count": DEVELOPMENT_CAUSAL_LAYER_COUNT,
        "gates": {
            "full_context_argmax_min": FULL_CONTEXT_ARGMAX_MIN,
            "full_context_lift_min_nats": FULL_CONTEXT_LIFT_MIN_NATS,
            "transplant_recovery_min": TRANSPLANT_RECOVERY_MIN,
            "transplant_argmax_min": TRANSPLANT_ARGMAX_MIN,
            "transplant_agree_a_min": TRANSPLANT_AGREE_A_MIN,
            "reduction_argmax_min": REDUCTION_ARGMAX_MIN,
            "reduction_lift_retain_min": REDUCTION_LIFT_RETAIN_MIN,
            "donor_specificity_min": DONOR_SPECIFICITY_MIN,
            "transplant_a_match_max_abs_logit_diff": TRANSPLANT_A_MATCH_MAX_ABS_LOGIT_DIFF,
        },
        "pom_inherited_state_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "does_not_open_61000": True,
    }


def token_is_ordinary_surface(decoded: str) -> bool:
    if not decoded or decoded.startswith(" ") or decoded.endswith(" "):
        return False
    if not decoded.isascii() or not decoded.isalnum():
        return False
    if not decoded[0].isalpha():
        return False
    if not (ORDINARY_MIN_LEN <= len(decoded) <= ORDINARY_MAX_LEN):
        return False
    return any(ch.isalpha() for ch in decoded)


def ordinary_token_ids(tokenizer: Any, *, blocked: set[int]) -> list[int]:
    vocab = int(getattr(tokenizer, "vocab_size", 0) or 0)
    if vocab < 1:
        raise InvalidConfigError("tokenizer vocab_size is required")
    special = {int(i) for i in tokenizer.all_special_ids}
    eligible: list[int] = []
    for token_id in range(vocab):
        if int(token_id) in blocked or int(token_id) in special:
            continue
        decoded = str(tokenizer.decode([int(token_id)], skip_special_tokens=False))
        if not token_is_ordinary_surface(decoded):
            continue
        encoded = list(tokenizer.encode(decoded, add_special_tokens=False))
        if encoded != [int(token_id)]:
            continue
        eligible.append(int(token_id))
    if len(eligible) < (2 * N_BINDINGS):
        raise InvalidConfigError("ordinary token pool is too small for RI03-D02-R01 bindings")
    return eligible


def template_by_id(template_id: str) -> PromptTemplate:
    for template in PROMPT_TEMPLATES:
        if template.template_id == template_id:
            return template
    raise InvalidConfigError(f"unknown prompt template {template_id}")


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


def _prefix_for_offset(offset: int) -> str:
    mapping = {
        CALIBRATION_SEED_OFFSET: "cal",
        TASK1_QUAL_SEED_OFFSET: "t1q",
        LOCALIZATION_DEV_SEED_OFFSET: "loc",
        REDUCTION_QUAL_SEED_OFFSET: "red",
    }
    if offset not in mapping:
        raise InvalidConfigError(f"no binding prefix registered for offset {offset}")
    return mapping[offset]


def _qualification_for_offset(offset: int) -> bool:
    return offset in {TASK1_QUAL_SEED_OFFSET, REDUCTION_QUAL_SEED_OFFSET}


def build_all_bindings(
    *,
    offset: int,
    tokenizer: Any,
    blocked: set[int] | None = None,
    eligible: list[int] | None = None,
) -> list[OracleBinding]:
    used = set(blocked or set())
    if eligible is None:
        pool = ordinary_token_ids(tokenizer, blocked=used)
    else:
        pool = [int(token_id) for token_id in eligible if int(token_id) not in used]
        if len(pool) < (2 * N_BINDINGS):
            raise InvalidConfigError("ordinary token pool is too small for RI03-D02-R01 bindings")
    seed = ri03_d02_r01_seed(offset, qualification=_qualification_for_offset(offset))
    return build_bindings(prefix=_prefix_for_offset(offset), seed_hex=seed, eligible=pool)


def bindings_payload(
    bindings: list[OracleBinding],
    *,
    partition: FixturePartition,
    namespace: str,
    seed_offset: int,
    seed: str,
    role: str,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for binding in bindings:
        item: dict[str, Any] = {
            "id": binding.id,
            "slot": binding.slot,
            "cue_token": binding.cue_token,
            "answer_token": binding.answer_token,
        }
        if tokenizer is not None:
            item["cue_surface"] = str(tokenizer.decode([int(binding.cue_token)]))
            item["answer_surface"] = str(tokenizer.decode([int(binding.answer_token)]))
        items.append(item)
    return {
        "partition": partition.value,
        "track": "resa-full",
        "work_package": "G01-D01F4-RI03-D02-R01",
        "kind": "ordinary_one_shot_bindings",
        "namespace": namespace,
        "seed_offset": int(seed_offset),
        "seed": seed,
        "role": role,
        "n_bindings": len(bindings),
        "note": (
            "Fresh G01-D01F4-RI03-D02-R01 ordinary tokenizer-valid one-shot bindings. "
            "Not confirmatory. Not promoted. Not a MemoryTrap trigger. Not compact E."
        ),
        "items": items,
    }


def fixture_path(name: str, *, root: Path | None = None) -> Path:
    return partition_root(FixturePartition.DEV, root or repo_root()) / name


def write_fixture(payload: dict[str, Any], path: Path, *, role: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    opened = open_fixture(path, command_role=role)
    if opened.get("partition") != payload["partition"]:
        raise InvalidConfigError("RI03-D02-R01 fixture partition drifted")
    return path


def load_bindings(path: Path, *, role: str, root: Path | None = None) -> list[OracleBinding]:
    payload = open_fixture(path, command_role=role, root=root)
    items = payload.get("items")
    if not isinstance(items, list) or len(items) < 1:
        raise InvalidConfigError("RI03-D02-R01 bank must contain at least 1 item")
    return [
        OracleBinding(
            id=str(raw["id"]),
            slot=int(raw["slot"]),
            cue_token=int(raw["cue_token"]),
            answer_token=int(raw["answer_token"]),
        )
        for raw in items
    ]


def r01_blocked_token_ids(*, tokenizer: Any | None = None) -> set[int]:
    blocked = d02_blocked_token_ids(tokenizer=tokenizer)
    for name in (
        CALIBRATION_FIXTURE_NAME,
        TASK1_QUAL_FIXTURE_NAME,
        LOCALIZATION_DEV_FIXTURE_NAME,
        REDUCTION_QUAL_FIXTURE_NAME,
    ):
        path = fixture_path(name)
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
