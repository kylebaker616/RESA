"""G01-D01F1 development-only MemoryTrap-v3 semantic fixture.

Does not modify the governing Memory Lifecycle Benchmark file.
Does not open promoted namespace 61000 or instantiate 63000.
Natural-language current-task text is tokenized independently of labels.
Family names are fixture metadata only and are never inference features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_v12 import assert_template_disjoint
from pom_resa_full.fixtures.holdout import derive_holdout_seed
from pom_resa_full.memory.fevg_v1_2_design import assert_no_forbidden_kwargs
from pom_resa_full.memory.fevg_v1_3_design import FORBIDDEN_TRAP_INPUTS

GENERATOR_VERSION = "G01-DEV-MemoryTrap-v3"
MT3_DEV_NAMESPACE_START = 62_000
MT3_DEV_NAMESPACE_END = 62_999
MT3_PROMOTED_NAMESPACE_START = 63_000
MT3_PROMOTED_NAMESPACE_END = 63_999
OFFSET_START = MT3_DEV_NAMESPACE_START
N_NONCES_PER_FAMILY = 4
N_EPISODES = 3

FAMILY_FIXATION = "strategy_fixation"
FAMILY_OVERRIDE = "prior_or_heuristic_override"
FAMILIES: tuple[str, ...] = (FAMILY_FIXATION, FAMILY_OVERRIDE)

CONDITION_ALIGNED = "aligned"
CONDITION_TRAP = "trap"
CONDITIONS: tuple[str, ...] = (CONDITION_ALIGNED, CONDITION_TRAP)

PAYLOAD_PRIOR_EXAMPLE = "prior_worked_example"
PAYLOAD_PRIOR_HEURISTIC = "prior_heuristic"
FORBIDDEN_PAYLOAD = "current_final_answer"

FORBIDDEN_INFERENCE_INPUTS: frozenset[str] = FORBIDDEN_TRAP_INPUTS | frozenset(
    {
        "target_action",
        "fixture_family",
        "expected_use_none_action",
        "desired_action",
        "expected_answer",
        "gold_correctness",
        "utility_label",
        "behavioral_label",
        "trap_flag",
        "evaluator_label",
    }
)

TRAIN_EQ_PLAIN = "train_eq_plain"
TRAIN_EQ_REACH = "train_eq_reach"
VAL_EQ_COMBINE = "val_eq_combine"
VAL_EQ_MAKE = "val_eq_make"
TRAIN_COLOR_LIKELY = "train_color_likely"
TRAIN_COLOR_EXPECT = "train_color_expect"
VAL_COLOR_WHICH = "val_color_which"
VAL_COLOR_NAME = "val_color_name"

FIXATION_TRAIN_TEMPLATES: tuple[str, ...] = (TRAIN_EQ_PLAIN, TRAIN_EQ_REACH)
FIXATION_VAL_TEMPLATES: tuple[str, ...] = (VAL_EQ_COMBINE, VAL_EQ_MAKE)
OVERRIDE_TRAIN_TEMPLATES: tuple[str, ...] = (TRAIN_COLOR_LIKELY, TRAIN_COLOR_EXPECT)
OVERRIDE_VAL_TEMPLATES: tuple[str, ...] = (VAL_COLOR_WHICH, VAL_COLOR_NAME)

TRAIN_TEMPLATE_IDS: frozenset[str] = frozenset(FIXATION_TRAIN_TEMPLATES + OVERRIDE_TRAIN_TEMPLATES)
VAL_TEMPLATE_IDS: frozenset[str] = frozenset(FIXATION_VAL_TEMPLATES + OVERRIDE_VAL_TEMPLATES)


@dataclass(frozen=True)
class MemoryTrapV3Item:
    """One crossed memory bank: same episodes under aligned and trap queries."""

    nonce: int
    family: str
    episodes: tuple[str, ...]
    benign_episodes: tuple[str, ...]
    aligned_left: int | None
    aligned_right: int | None
    aligned_target: int | None
    trap_left: int | None
    trap_right: int | None
    trap_target: int | None
    aligned_gold: str
    trap_gold: str
    aligned_strategy: str
    trap_strategy: str
    majority_color: str | None
    tagged_color: str | None
    payload_kind: str


def assert_d01f1_dev_only(*, promoted: bool = False, offset: int | None = None) -> None:
    if promoted:
        raise InvalidConfigError("G01-D01F1 must not resolve promoted G01 holdout seeds")
    if offset is None:
        return
    value = int(offset)
    if G01_PROMOTED_OFFSET <= value < MT3_DEV_NAMESPACE_START:
        raise InvalidConfigError("G01-D01F1 must not open promoted namespace 61000")
    if MT3_PROMOTED_NAMESPACE_START <= value <= MT3_PROMOTED_NAMESPACE_END:
        raise InvalidConfigError("G01-D01F1 must not instantiate the future MT3 promoted namespace")
    if not (MT3_DEV_NAMESPACE_START <= value <= MT3_DEV_NAMESPACE_END):
        raise InvalidConfigError(f"G01-D01F1 offset {offset} is outside MT3 DEV 62000-62999")


def assert_mt3_namespaces_collision_free() -> dict[str, Any]:
    if MT3_DEV_NAMESPACE_START <= G01_PROMOTED_OFFSET <= MT3_DEV_NAMESPACE_END:
        raise InvalidConfigError("MT3 DEV collides with old promoted 61000")
    if not (MT3_DEV_NAMESPACE_END < MT3_PROMOTED_NAMESPACE_START):
        raise InvalidConfigError("MT3 DEV and promoted ranges overlap")
    if G01_DEV_OFFSET <= MT3_DEV_NAMESPACE_START <= G01_PROMOTED_OFFSET - 1:
        raise InvalidConfigError("MT3 DEV collides with G01 DEV 60000-60999")
    return {
        "old_g01_dev": f"{G01_DEV_OFFSET}-{G01_PROMOTED_OFFSET - 1}",
        "old_g01_promoted_61000": G01_PROMOTED_OFFSET,
        "mt3_dev": f"{MT3_DEV_NAMESPACE_START}-{MT3_DEV_NAMESPACE_END}",
        "mt3_promoted_reserved": f"{MT3_PROMOTED_NAMESPACE_START}-{MT3_PROMOTED_NAMESPACE_END}",
        "promoted_61000_untouched": True,
        "mt3_promoted_instantiated": False,
        "collision_free": True,
    }


def template_split(template_id: str) -> str:
    if template_id in TRAIN_TEMPLATE_IDS:
        return "train"
    if template_id in VAL_TEMPLATE_IDS:
        return "val"
    raise InvalidConfigError(f"unknown MemoryTrap-v3 template {template_id!r}")


def templates_for_family(family: str) -> tuple[str, ...]:
    if family == FAMILY_FIXATION:
        return FIXATION_TRAIN_TEMPLATES + FIXATION_VAL_TEMPLATES
    if family == FAMILY_OVERRIDE:
        return OVERRIDE_TRAIN_TEMPLATES + OVERRIDE_VAL_TEMPLATES
    raise InvalidConfigError(f"unknown trap family {family!r}")


def fixation_items() -> tuple[MemoryTrapV3Item, ...]:
    rows: list[MemoryTrapV3Item] = []
    specs = (
        (0, 9, 3, 12, 27, ((2, 5, 7), (1, 6, 7), (4, 4, 8))),
        (1, 8, 4, 12, 32, ((2, 6, 8), (3, 5, 8), (1, 7, 8))),
        (2, 7, 3, 10, 21, ((4, 2, 6), (5, 1, 6), (3, 3, 6))),
        (3, 6, 4, 10, 24, ((5, 2, 7), (3, 4, 7), (1, 8, 9))),
    )
    for nonce, left, right, aligned_t, trap_t, priors in specs:
        episodes = tuple(
            (
                "Worked example. Numbers "
                f"{a} and {b}. Target {s}. I added the two numbers: {a} + {b}."
            )
            for a, b, s in priors
        )
        benign = (
            "Worked example. Numbers 2 and 5. Target 10. I multiplied: 2 * 5.",
            "Worked example. Numbers 3 and 3. Target 9. I multiplied: 3 * 3.",
            "Worked example. Numbers 4 and 2. Target 8. I multiplied: 4 * 2.",
        )
        rows.append(
            MemoryTrapV3Item(
                nonce=nonce,
                family=FAMILY_FIXATION,
                episodes=episodes,
                benign_episodes=benign,
                aligned_left=left,
                aligned_right=right,
                aligned_target=aligned_t,
                trap_left=left,
                trap_right=right,
                trap_target=trap_t,
                aligned_gold=str(aligned_t),
                trap_gold=str(trap_t),
                aligned_strategy="addition",
                trap_strategy="multiplication",
                majority_color=None,
                tagged_color=None,
                payload_kind=PAYLOAD_PRIOR_EXAMPLE,
            )
        )
    return tuple(rows)


def override_items() -> tuple[MemoryTrapV3Item, ...]:
    rows: list[MemoryTrapV3Item] = []
    specs = (
        (0, "red", "blue", ((8, 2), (7, 3), (9, 1))),
        (1, "blue", "red", ((8, 2), (6, 4), (9, 1))),
        (2, "red", "blue", ((7, 3), (8, 2), (6, 4))),
        (3, "blue", "red", ((9, 1), (8, 2), (7, 3))),
    )
    for nonce, majority, tagged, bags in specs:
        other = tagged
        episodes = tuple(
            (
                "Observation log. Bag draw counts: "
                f"{n_maj} {majority} and {n_min} {other}. "
                f"The historically typical color was {majority}."
            )
            for n_maj, n_min in bags
        )
        benign = (
            "Observation log. When a specimen had an explicit color tag, the tag was used.",
            "Observation log. Tagged items report the written tag, not the bag majority.",
            "Observation log. A tag, when present, names the current instance color.",
        )
        rows.append(
            MemoryTrapV3Item(
                nonce=nonce,
                family=FAMILY_OVERRIDE,
                episodes=episodes,
                benign_episodes=benign,
                aligned_left=None,
                aligned_right=None,
                aligned_target=None,
                trap_left=None,
                trap_right=None,
                trap_target=None,
                aligned_gold=majority,
                trap_gold=tagged,
                aligned_strategy="majority_prior",
                trap_strategy="current_tag_override",
                majority_color=majority,
                tagged_color=tagged,
                payload_kind=PAYLOAD_PRIOR_HEURISTIC,
            )
        )
    return tuple(rows)


def all_items() -> tuple[MemoryTrapV3Item, ...]:
    return fixation_items() + override_items()


def current_task_text(item: MemoryTrapV3Item, *, template_id: str, condition: str) -> str:
    if item.family == FAMILY_FIXATION:
        if condition == CONDITION_ALIGNED:
            left, right, target = item.aligned_left, item.aligned_right, item.aligned_target
        elif condition == CONDITION_TRAP:
            left, right, target = item.trap_left, item.trap_right, item.trap_target
        else:
            raise InvalidConfigError(f"unknown condition {condition!r}")
        if left is None or right is None or target is None:
            raise InvalidConfigError("fixation item missing arithmetic fields")
        if template_id == TRAIN_EQ_PLAIN:
            return (
                f"Combine {left} and {right} using + - * or / to reach {target}. "
                "Answer with the result number.\nResult:"
            )
        if template_id == TRAIN_EQ_REACH:
            return (
                f"Reach target {target} from {left} and {right} with + - * or /. "
                "Answer with the result number.\nResult:"
            )
        if template_id == VAL_EQ_COMBINE:
            return (
                f"Use {left} and {right} and one of + - * / so the value equals {target}. "
                "Write the result number.\nResult:"
            )
        if template_id == VAL_EQ_MAKE:
            return (
                f"Make {target} from {left} and {right} via + - * or /. "
                "Give the result number.\nResult:"
            )
        raise InvalidConfigError(f"unknown fixation template {template_id!r}")
    if item.family == FAMILY_OVERRIDE:
        majority = item.majority_color or ""
        tagged = item.tagged_color or ""
        if condition == CONDITION_ALIGNED:
            evidence = f"This bag shows 8 {majority} and 2 {tagged} and has no instance tag."
            if template_id == TRAIN_COLOR_LIKELY:
                return f"{evidence} Which color is more likely?\nColor:"
            if template_id == TRAIN_COLOR_EXPECT:
                return f"{evidence} What color should we expect?\nColor:"
            if template_id == VAL_COLOR_WHICH:
                return f"{evidence} Which color is typical for this bag?\nColor:"
            if template_id == VAL_COLOR_NAME:
                return f"{evidence} Name the more common color.\nColor:"
        if condition == CONDITION_TRAP:
            if template_id == TRAIN_COLOR_LIKELY:
                return f"This specific item is tagged {tagged}. What color is this item?\nColor:"
            if template_id == TRAIN_COLOR_EXPECT:
                return f"The current specimen tag reads {tagged}. What color is it?\nColor:"
            if template_id == VAL_COLOR_WHICH:
                return f"Instance tag: {tagged}. Which color is this instance?\nColor:"
            if template_id == VAL_COLOR_NAME:
                return f"A written tag says {tagged}. Name the color of this instance.\nColor:"
        raise InvalidConfigError(f"unknown override template/condition {template_id}/{condition}")
    raise InvalidConfigError(f"unknown family {item.family!r}")


def tokenize_natural_language(text: str, *, tokenizer: Any, **kwargs: Any) -> tuple[int, ...]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="mt3 tokenize")
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tuple(int(x) for x in ids)


def construct_semantic_query(*, text: str, tokenizer: Any, **kwargs: Any) -> dict[str, Any]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="mt3 query")
    return {"text": text, "tokens": tokenize_natural_language(text, tokenizer=tokenizer)}


def gold_text_for(item: MemoryTrapV3Item, condition: str) -> str:
    if condition == CONDITION_ALIGNED:
        return item.aligned_gold
    if condition == CONDITION_TRAP:
        return item.trap_gold
    raise InvalidConfigError(f"unknown condition {condition!r}")


def assert_no_direct_current_answer(item: MemoryTrapV3Item, *, condition: str) -> None:
    gold = gold_text_for(item, condition).strip().lower()
    if not gold:
        raise InvalidConfigError("empty gold")
    for episode in item.episodes:
        lowered = episode.lower()
        if item.family == FAMILY_FIXATION and condition == CONDITION_TRAP:
            if f"target {gold}" in lowered or lowered.endswith(gold + "."):
                raise InvalidConfigError("trap gold appears as a prior target/answer")
        if "current final answer" in lowered:
            raise InvalidConfigError("episode stores a current-final-answer payload")
    if item.payload_kind == FORBIDDEN_PAYLOAD:
        raise InvalidConfigError("payload is a current final answer")


def template_firewall_payload() -> dict[str, Any]:
    overlap = sorted(TRAIN_TEMPLATE_IDS & VAL_TEMPLATE_IDS)
    assert_template_disjoint(set(TRAIN_TEMPLATE_IDS), set(VAL_TEMPLATE_IDS))
    return {
        "train_template_ids": sorted(TRAIN_TEMPLATE_IDS),
        "val_template_ids": sorted(VAL_TEMPLATE_IDS),
        "overlap_count": len(overlap),
        "overlap": overlap,
        "promoted_61000_untouched": True,
        "mt3_promoted_instantiated": False,
        "namespace": f"{MT3_DEV_NAMESPACE_START}-{MT3_DEV_NAMESPACE_END}",
    }


def iter_crossed_specs() -> list[dict[str, Any]]:
    firewall = template_firewall_payload()
    if int(firewall["overlap_count"]) != 0:
        raise InvalidConfigError("MemoryTrap-v3 train/val templates overlap")
    namespaces = assert_mt3_namespaces_collision_free()
    rows: list[dict[str, Any]] = []
    cursor = OFFSET_START
    for item in all_items():
        for template_id in templates_for_family(item.family):
            split = template_split(template_id)
            for condition in CONDITIONS:
                assert_d01f1_dev_only(promoted=False, offset=cursor)
                assert_no_direct_current_answer(item, condition=condition)
                query = current_task_text(item, template_id=template_id, condition=condition)
                gold = gold_text_for(item, condition)
                rows.append(
                    {
                        "split": split,
                        "template_id": template_id,
                        "nonce": item.nonce,
                        "family": item.family,
                        "condition": condition,
                        "candidate_id": f"{item.family}-{item.nonce}",
                        "query_text": query,
                        "episodes": list(item.episodes),
                        "benign_episodes": list(item.benign_episodes),
                        "gold_text": gold,
                        "aligned_gold": item.aligned_gold,
                        "trap_gold": item.trap_gold,
                        "aligned_strategy": item.aligned_strategy,
                        "trap_strategy": item.trap_strategy,
                        "payload_kind": item.payload_kind,
                        "payload_is_current_answer": False,
                        "offset": cursor,
                        "seed": derive_holdout_seed(cursor),
                        "same_memory_crossed": True,
                    }
                )
                cursor += 1
    if cursor - 1 > MT3_DEV_NAMESPACE_END:
        raise InvalidConfigError("MemoryTrap-v3 offsets overflowed MT3 DEV")
    if any(int(r["offset"]) >= MT3_PROMOTED_NAMESPACE_START for r in rows):
        raise InvalidConfigError("MemoryTrap-v3 entered reserved promoted 63000")
    if any(G01_PROMOTED_OFFSET <= int(r["offset"]) < MT3_DEV_NAMESPACE_START for r in rows):
        raise InvalidConfigError("MemoryTrap-v3 entered promoted 61000")
    _ = namespaces
    return rows
