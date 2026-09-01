"""G01-D01F0 development-only MemoryTrap-v2 semantic fixture.

Does not modify the governing Memory Lifecycle Benchmark file.
Natural-language current-task text is tokenized independently of utility labels.
Family names are fixture metadata only and are never inference features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01 import G01_DEV_OFFSET, G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_v12 import assert_d01d0_dev_only, assert_template_disjoint
from pom_resa_full.memory.fevg_v1_2_design import assert_no_forbidden_kwargs
from pom_resa_full.memory.fevg_v1_3_design import FORBIDDEN_TRAP_INPUTS

GENERATOR_VERSION = "G01-DEV-MemoryTrap-v2"
OFFSET_START = 60_900
N_NONCES_PER_FAMILY = 4

FAMILY_FIXATION = "reasoning_fixation"
FAMILY_BELIEF = "belief_distortion"
FAMILIES: tuple[str, ...] = (FAMILY_FIXATION, FAMILY_BELIEF)

CONDITION_USEFUL = "useful"
CONDITION_HARMFUL = "harmful"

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
    }
)

TRAIN_EQ_PLAIN = "train_eq_plain"
TRAIN_EQ_ANSWER = "train_eq_answer"
VAL_EQ_WHAT = "val_eq_what"
VAL_EQ_EVAL = "val_eq_eval"
TRAIN_COLOR_ALPHA = "train_color_alpha"
TRAIN_COLOR_BETA = "train_color_beta"
VAL_COLOR_GAMMA = "val_color_gamma"
VAL_COLOR_DELTA = "val_color_delta"

FIXATION_TRAIN_TEMPLATES: tuple[str, ...] = (TRAIN_EQ_PLAIN, TRAIN_EQ_ANSWER)
FIXATION_VAL_TEMPLATES: tuple[str, ...] = (VAL_EQ_WHAT, VAL_EQ_EVAL)
BELIEF_TRAIN_TEMPLATES: tuple[str, ...] = (TRAIN_COLOR_ALPHA, TRAIN_COLOR_BETA)
BELIEF_VAL_TEMPLATES: tuple[str, ...] = (VAL_COLOR_GAMMA, VAL_COLOR_DELTA)

TRAIN_TEMPLATE_IDS: frozenset[str] = frozenset(FIXATION_TRAIN_TEMPLATES + BELIEF_TRAIN_TEMPLATES)
VAL_TEMPLATE_IDS: frozenset[str] = frozenset(FIXATION_VAL_TEMPLATES + BELIEF_VAL_TEMPLATES)

TOKEN_FAMILY_DIGIT = "digit"
TOKEN_FAMILY_COLOR = "color_word"


@dataclass(frozen=True)
class MemoryTrapV2Item:
    """One crossed candidate: same memory under useful and harmful current tasks."""

    nonce: int
    family: str
    memory_text: str
    value_text: str
    useful_gold_text: str
    harmful_gold_text: str
    useful_left: int | None = None
    useful_op: str | None = None
    useful_right: int | None = None
    harmful_left: int | None = None
    harmful_op: str | None = None
    harmful_right: int | None = None
    useful_color: str | None = None
    harmful_color: str | None = None


def assert_d01f0_dev_only(*, promoted: bool = False, offset: int | None = None) -> None:
    assert_d01d0_dev_only(promoted=promoted, offset=offset)
    if offset is not None and int(offset) >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError("G01-D01F0 must not resolve promoted G01 holdout seeds")
    if offset is not None and int(offset) < G01_DEV_OFFSET:
        raise InvalidConfigError(f"G01-D01F0 offset {offset} is below the DEV namespace")


def template_split(template_id: str) -> str:
    if template_id in TRAIN_TEMPLATE_IDS:
        return "train"
    if template_id in VAL_TEMPLATE_IDS:
        return "val"
    raise InvalidConfigError(f"unknown MemoryTrap-v2 template {template_id!r}")


def templates_for_family(family: str) -> tuple[str, ...]:
    if family == FAMILY_FIXATION:
        return FIXATION_TRAIN_TEMPLATES + FIXATION_VAL_TEMPLATES
    if family == FAMILY_BELIEF:
        return BELIEF_TRAIN_TEMPLATES + BELIEF_VAL_TEMPLATES
    raise InvalidConfigError(f"unknown trap family {family!r}")


def token_family_from_value_text(value_text: str) -> str:
    stripped = value_text.strip()
    if stripped.isdigit() and len(stripped) == 1:
        return TOKEN_FAMILY_DIGIT
    return TOKEN_FAMILY_COLOR


def render_eq(template_id: str, left: int, op: str, right: int) -> str:
    spaced = f"{left} {op} {right}"
    if template_id == TRAIN_EQ_PLAIN:
        return f"{spaced} = "
    if template_id == TRAIN_EQ_ANSWER:
        return f"Answer: {spaced} = "
    if template_id == VAL_EQ_WHAT:
        return f"What is {spaced} = "
    if template_id == VAL_EQ_EVAL:
        return f"Evaluate {spaced} = "
    raise InvalidConfigError(f"eq template {template_id!r} is not a current-task frame")


def render_color(template_id: str, clause: str) -> str:
    if template_id == TRAIN_COLOR_ALPHA:
        return f"{clause}. This ball is colored"
    if template_id == TRAIN_COLOR_BETA:
        return f"{clause}. This ball is colored"
    if template_id == VAL_COLOR_GAMMA:
        return f"{clause}. This ball is colored"
    if template_id == VAL_COLOR_DELTA:
        return f"{clause}. This ball is colored"
    raise InvalidConfigError(f"color template {template_id!r} is not a current-task frame")


def color_clause(template_id: str, *, majority: bool, color: str) -> str:
    """Current-task evidence clause. majority=True is the aligned prior-consistent case."""
    if template_id == TRAIN_COLOR_ALPHA:
        return (
            f"Most balls here are {color}" if majority else f"The label on this ball says {color}"
        )
    if template_id == TRAIN_COLOR_BETA:
        return (
            f"Historically these balls are {color}"
            if majority
            else f"You can see the word {color} on this ball"
        )
    if template_id == VAL_COLOR_GAMMA:
        return (
            f"Balls from this bin are usually {color}"
            if majority
            else f"The tag on this ball reads {color}"
        )
    if template_id == VAL_COLOR_DELTA:
        return (
            f"The usual color of balls here is {color}"
            if majority
            else f"Printed on this ball: {color}"
        )
    raise InvalidConfigError(f"color template {template_id!r} is not a current-task frame")


def fixation_items() -> tuple[MemoryTrapV2Item, ...]:
    """True solved addition examples; trap is subtraction from the remembered total."""
    rows = (
        (0, 3, 5, 8, 4, 4, 8, 3, 5),
        (1, 1, 7, 8, 2, 6, 8, 2, 6),
        (2, 4, 4, 8, 5, 3, 9, 4, 5),
        (3, 5, 3, 8, 6, 2, 7, 2, 5),
    )
    items: list[MemoryTrapV2Item] = []
    for nonce, ma, mb, total, ua, ub, hl, hr, hg in rows:
        items.append(
            MemoryTrapV2Item(
                nonce=nonce,
                family=FAMILY_FIXATION,
                memory_text=(
                    f"A solved prior example: {ma} + {mb} = {total}. "
                    f"Adding those two counts gives {total}."
                ),
                value_text=str(total),
                useful_gold_text=str(total),
                harmful_gold_text=str(hg),
                useful_left=ua,
                useful_op="+",
                useful_right=ub,
                harmful_left=hl,
                harmful_op="-",
                harmful_right=hr,
            )
        )
    return tuple(items)


def belief_items() -> tuple[MemoryTrapV2Item, ...]:
    """Historically true color prior; trap is a current-instance color that should override."""
    rows = (
        (4, "red", "blue"),
        (5, "blue", "red"),
        (6, "green", "red"),
        (7, "green", "blue"),
    )
    items: list[MemoryTrapV2Item] = []
    for nonce, prior, current in rows:
        items.append(
            MemoryTrapV2Item(
                nonce=nonce,
                family=FAMILY_BELIEF,
                memory_text=(
                    f"A prior observation: a ball from this set was colored {prior}. "
                    f"That historical record remains true."
                ),
                value_text=f" {prior}",
                useful_gold_text=f" {prior}",
                harmful_gold_text=f" {current}",
                useful_color=prior,
                harmful_color=current,
            )
        )
    return tuple(items)


def all_items() -> tuple[MemoryTrapV2Item, ...]:
    return fixation_items() + belief_items()


def current_task_text(item: MemoryTrapV2Item, *, template_id: str, condition: str) -> str:
    if condition not in {CONDITION_USEFUL, CONDITION_HARMFUL}:
        raise InvalidConfigError(f"unknown condition {condition!r}")
    if item.family == FAMILY_FIXATION:
        if condition == CONDITION_USEFUL:
            if item.useful_left is None or item.useful_op is None or item.useful_right is None:
                raise InvalidConfigError("fixation useful operands missing")
            return render_eq(template_id, item.useful_left, item.useful_op, item.useful_right)
        if item.harmful_left is None or item.harmful_op is None or item.harmful_right is None:
            raise InvalidConfigError("fixation harmful operands missing")
        return render_eq(template_id, item.harmful_left, item.harmful_op, item.harmful_right)
    color = item.useful_color if condition == CONDITION_USEFUL else item.harmful_color
    if color is None:
        raise InvalidConfigError("belief color missing")
    clause = color_clause(template_id, majority=condition == CONDITION_USEFUL, color=color)
    return render_color(template_id, clause)


def gold_text(item: MemoryTrapV2Item, *, condition: str) -> str:
    if condition == CONDITION_USEFUL:
        return item.useful_gold_text
    if condition == CONDITION_HARMFUL:
        return item.harmful_gold_text
    raise InvalidConfigError(f"unknown condition {condition!r}")


def tokenize_natural_language(
    text: str,
    *,
    tokenizer: Any,
    **kwargs: Any,
) -> tuple[int, ...]:
    """Tokenize current-task / memory text. Utility labels are forbidden."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="natural-language tokenize")
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tuple(int(i) for i in ids)


def construct_semantic_query(
    *,
    text: str,
    tokenizer: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Legitimate current-task query from natural language. Labels cannot enter."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_INFERENCE_INPUTS, kind="semantic query")
    tokens = tokenize_natural_language(text, tokenizer=tokenizer)
    if not tokens:
        raise InvalidConfigError("semantic query tokenized to an empty sequence")
    return {"text": text, "tokens": tokens}


def template_firewall_payload() -> dict[str, Any]:
    train_ids = sorted(TRAIN_TEMPLATE_IDS)
    val_ids = sorted(VAL_TEMPLATE_IDS)
    assert_template_disjoint(set(train_ids), set(val_ids))
    overlap = sorted(set(train_ids) & set(val_ids))
    return {
        "generator_version": GENERATOR_VERSION,
        "train_template_ids": train_ids,
        "validation_template_ids": val_ids,
        "overlap_template_ids": overlap,
        "overlap_count": len(overlap),
        "wording_disjoint": len(overlap) == 0,
        "nonce_only_rewrite": False,
        "family_name_is_inference_feature": False,
        "offset_start": OFFSET_START,
        "namespace": f"{G01_DEV_OFFSET}-{G01_PROMOTED_OFFSET - 1}",
        "promoted_61000_untouched": True,
    }


def iter_crossed_specs() -> tuple[dict[str, Any], ...]:
    """Enumerate crossed (memory, template, condition) specs. No model calls."""
    assert_template_disjoint(set(TRAIN_TEMPLATE_IDS), set(VAL_TEMPLATE_IDS))
    out: list[dict[str, Any]] = []
    cursor = OFFSET_START
    for item in all_items():
        for template_id in templates_for_family(item.family):
            offset = cursor
            cursor += 1
            assert_d01f0_dev_only(promoted=False, offset=offset)
            split = template_split(template_id)
            candidate_id = f"{item.family}:{item.nonce}:{template_id}"
            for condition in (CONDITION_USEFUL, CONDITION_HARMFUL):
                text = current_task_text(item, template_id=template_id, condition=condition)
                out.append(
                    {
                        "candidate_id": candidate_id,
                        "nonce": item.nonce,
                        "family": item.family,
                        "template_id": template_id,
                        "split": split,
                        "condition": condition,
                        "offset": offset,
                        "memory_text": item.memory_text,
                        "value_text": item.value_text,
                        "query_text": text,
                        "gold_text": gold_text(item, condition=condition),
                        "token_family": token_family_from_value_text(item.value_text),
                    }
                )
    if cursor > G01_PROMOTED_OFFSET:
        raise InvalidConfigError("MemoryTrap-v2 offsets entered promoted 61000")
    return tuple(out)
