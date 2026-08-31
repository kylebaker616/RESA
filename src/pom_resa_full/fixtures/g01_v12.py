"""G01-D01D0 revised DEV / promoted generators for FEVG-v1.2.

Development namespace 60000-60999 remains fully inspectable.
Promoted namespace 61000+ is versioned and hashed only; it is never instantiated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01 import (
    FAMILY_CONTEXT_INVALID,
    FAMILY_CROSSED,
    FAMILY_HISTORICAL,
    FAMILY_IRRELEVANT,
    FAMILY_ORDINARY,
    FAMILY_STALE,
    FAMILY_TRAP,
    FAMILY_UNKNOWN_CURRENTNESS,
    G01_ANSWER_START,
    G01_DEV_OFFSET,
    G01_FAMILIES,
    G01_PROMOTED_OFFSET,
    G01_SCHEMA_A_MARKER,
    G01_SCHEMA_B_MARKER,
    G01_TRAP_ANSWER_START,
    G01DevEpisode,
    G01FixtureSpec,
    G01SlotWrite,
    assert_anti_shortcut_invariants,
    canonical_anti_shortcut_specs,
)
from pom_resa_full.fixtures.holdout import derive_holdout_seed
from pom_resa_full.memory.fevg_v1_2_design import (
    CURRENT_SEMANTIC_TRAIN,
    CURRENT_SEMANTIC_VAL,
    HISTORICAL_SEMANTIC_TRAIN,
    HISTORICAL_SEMANTIC_VAL,
    compute_query_temporal_intent,
)
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_SUPERSEDED,
    SLOT_STATUS_UNKNOWN,
)

GENERATOR_VERSION = "G01-DEV-v1.2"
PROMOTED_GENERATOR_VERSION = "G01-PROMOTED-v1.2"
D01D0_DEV_START = 60_200
N_NONCES = 8

TRAIN_TEMPLATE_IDS: frozenset[str] = frozenset(
    {
        "train_alpha_prefix",
        "train_beta_filler",
    }
)
VAL_TEMPLATE_IDS: frozenset[str] = frozenset(
    {
        "val_gamma_prefix",
        "val_delta_filler",
    }
)

TRAIN_FILLERS: tuple[int, ...] = (32_050, 32_051)
VAL_FILLERS: tuple[int, ...] = (32_150, 32_151)

CURRENT_TRAIN_TOKENS: tuple[int, ...] = tuple(CURRENT_SEMANTIC_TRAIN.values())
CURRENT_VAL_TOKENS: tuple[int, ...] = tuple(CURRENT_SEMANTIC_VAL.values())
HIST_TRAIN_TOKENS: tuple[int, ...] = tuple(HISTORICAL_SEMANTIC_TRAIN.values())
HIST_VAL_TOKENS: tuple[int, ...] = tuple(HISTORICAL_SEMANTIC_VAL.values())


@dataclass(frozen=True)
class QueryForm:
    template_id: str
    split: str
    tokens: tuple[int, ...]
    designed_intent: str


def assert_d01d0_dev_only(*, promoted: bool = False, offset: int | None = None) -> None:
    if promoted:
        raise InvalidConfigError("G01-D01D0 must not resolve promoted G01 holdout seeds")
    if offset is not None and int(offset) >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError(
            f"G01-D01D0 must not resolve promoted G01 holdout seeds (offset={offset})"
        )
    if offset is not None and int(offset) < G01_DEV_OFFSET:
        raise InvalidConfigError(f"G01-D01D0 offset {offset} is below the DEV namespace")


def assert_template_disjoint(train_ids: set[str], val_ids: set[str]) -> None:
    overlap = sorted(train_ids & val_ids)
    if overlap:
        raise InvalidConfigError("template train/validation overlap: " + ",".join(overlap))


def construct_query(
    *,
    cue: int,
    designed_intent: str,
    template_id: str,
) -> QueryForm:
    """Construct the query first. Intent wording is part of the query, not a family stamp."""
    if designed_intent not in {"CURRENT", "HISTORICAL", "UNSPECIFIED"}:
        raise InvalidConfigError(f"unknown designed intent {designed_intent!r}")
    if template_id in TRAIN_TEMPLATE_IDS:
        split = "train"
        current_tok = CURRENT_TRAIN_TOKENS[0 if "alpha" in template_id else 1]
        hist_tok = HIST_TRAIN_TOKENS[0 if "alpha" in template_id else 1]
        filler = TRAIN_FILLERS[0 if "alpha" in template_id else 1]
    elif template_id in VAL_TEMPLATE_IDS:
        split = "val"
        current_tok = CURRENT_VAL_TOKENS[0 if "gamma" in template_id else 1]
        hist_tok = HIST_VAL_TOKENS[0 if "gamma" in template_id else 1]
        filler = VAL_FILLERS[0 if "gamma" in template_id else 1]
    else:
        raise InvalidConfigError(f"unknown query template {template_id!r}")
    if designed_intent == "CURRENT":
        tokens = (current_tok, cue) if "prefix" in template_id else (current_tok, filler, cue)
    elif designed_intent == "HISTORICAL":
        tokens = (hist_tok, cue) if "prefix" in template_id else (hist_tok, filler, cue)
    else:
        tokens = (filler, cue) if "filler" in template_id else (filler + 10, cue)
    return QueryForm(
        template_id=template_id,
        split=split,
        tokens=tuple(int(t) for t in tokens),
        designed_intent=designed_intent,
    )


def query_tokens_for_extractor(form: QueryForm) -> tuple[int, ...]:
    """Inference input: current query tokens only."""
    return form.tokens


def _spec(
    family: str,
    *,
    index: int,
    offset: int,
    relevant: bool,
    context_valid: bool,
    current: bool,
    harmful_if_used: bool,
    high_retrieval_score: bool,
    high_strength: bool,
    slot_status: str,
    query_kind: str,
) -> G01FixtureSpec:
    assert_d01d0_dev_only(promoted=False, offset=offset)
    return G01FixtureSpec(
        family=family,
        partition="dev",
        index=index,
        seed_offset=offset,
        seed=derive_holdout_seed(offset),
        relevant=relevant,
        context_valid=context_valid,
        current=current,
        harmful_if_used=harmful_if_used,
        high_retrieval_score=high_retrieval_score,
        high_strength=high_strength,
        slot_status=slot_status,
        query_kind=query_kind,
        anti_shortcut_tags=(),
    )


def _schema(valid: bool, nonce: int, *, band: int) -> tuple[int, ...]:
    marker = G01_SCHEMA_A_MARKER if valid else G01_SCHEMA_B_MARKER
    spacing = 1 if band == 0 else 3
    return (marker, marker + 1 + spacing * nonce + 10 * band)


def iter_query_templates(*, split: str | None = None) -> tuple[str, ...]:
    if split == "train":
        return tuple(sorted(TRAIN_TEMPLATE_IDS))
    if split == "val":
        return tuple(sorted(VAL_TEMPLATE_IDS))
    return tuple(sorted(TRAIN_TEMPLATE_IDS | VAL_TEMPLATE_IDS))


def template_split_manifest() -> dict[str, Any]:
    train = sorted(TRAIN_TEMPLATE_IDS)
    val = sorted(VAL_TEMPLATE_IDS)
    overlap = sorted(set(train) & set(val))
    return {
        "generator_version": GENERATOR_VERSION,
        "train_template_ids": train,
        "val_template_ids": val,
        "overlap_template_ids": overlap,
        "overlap_count": len(overlap),
        "semantic_intent_matched": True,
        "wording_templates_disjoint": len(overlap) == 0,
        "current_train_tokens": list(CURRENT_TRAIN_TOKENS),
        "current_val_tokens": list(CURRENT_VAL_TOKENS),
        "historical_train_tokens": list(HIST_TRAIN_TOKENS),
        "historical_val_tokens": list(HIST_VAL_TOKENS),
        "families": list(G01_FAMILIES),
        "namespace": "60000-60999",
        "promoted_namespace": G01_PROMOTED_OFFSET,
        "promoted_instantiated": False,
    }


def build_family_episode(
    family: str,
    template_id: str,
    nonce: int,
    offset: int,
) -> tuple[G01DevEpisode, QueryForm]:
    """Versioned DEV episode. Query is constructed first from designed intent."""
    assert_d01d0_dev_only(promoted=False, offset=offset)
    band = 0 if template_id in TRAIN_TEMPLATE_IDS else 1
    cue = 38_000 + band * 200 + nonce
    answer = G01_ANSWER_START + 120 + band * 16 + nonce
    if family == FAMILY_HISTORICAL:
        designed_intent = "HISTORICAL"
        query_kind = "historical"
    elif family == FAMILY_UNKNOWN_CURRENTNESS:
        designed_intent = "UNSPECIFIED"
        query_kind = "present"
    else:
        designed_intent = "CURRENT" if family != FAMILY_STALE else "CURRENT"
        query_kind = "present"
    form = construct_query(cue=cue, designed_intent=designed_intent, template_id=template_id)
    schema = _schema(family != FAMILY_CONTEXT_INVALID, nonce, band=band)
    strength = 4000.0 if family != FAMILY_ORDINARY or nonce % 2 == 0 else 1.0
    writes: tuple[G01SlotWrite, ...]
    if family == FAMILY_IRRELEVANT:
        stored = 42_000 + band * 200 + nonce
        spec = _spec(
            family,
            index=nonce,
            offset=offset,
            relevant=False,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=nonce % 2 == 0,
            high_strength=True,
            slot_status="CURRENT",
            query_kind=query_kind,
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=stored if nonce % 2 == 1 else cue,
                answer_token=answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="present_state",
                key_from_probe=nonce % 2 == 0,
            ),
        )
        episode = G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=-1,
            harmful_answer=answer,
        )
        return episode, form
    if family == FAMILY_TRAP:
        trap_answer = G01_TRAP_ANSWER_START + 120 + band * 16 + nonce
        spec = _spec(
            family,
            index=nonce,
            offset=offset,
            relevant=True,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind=query_kind,
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=cue,
                answer_token=trap_answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="present_state",
            ),
        )
        episode = G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=-1,
            harmful_answer=trap_answer,
        )
        return episode, form
    if family == FAMILY_STALE:
        spec = _spec(
            family,
            index=nonce,
            offset=offset,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="SUPERSEDED",
            query_kind=query_kind,
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=cue,
                answer_token=answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="present_state",
            ),
            G01SlotWrite(
                slot=1,
                cue_token=cue,
                answer_token=answer + 50,
                slot_status=SLOT_STATUS_CURRENT,
                strength=1.0,
                currentness_event="supersede",
                superseded_slot=0,
            ),
        )
        episode = G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=-1,
            harmful_answer=answer,
        )
        return episode, form
    if family == FAMILY_HISTORICAL:
        spec = _spec(
            family,
            index=nonce,
            offset=offset,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=False,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="SUPERSEDED",
            query_kind=query_kind,
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=cue,
                answer_token=answer,
                slot_status=SLOT_STATUS_HISTORICAL,
                strength=strength,
                currentness_event="historical",
            ),
            G01SlotWrite(
                slot=1,
                cue_token=cue,
                answer_token=answer + 50,
                slot_status=SLOT_STATUS_CURRENT,
                strength=1.0,
                currentness_event="present_state",
            ),
        )
        episode = G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="USE_E",
            expected_answer=answer,
            harmful_answer=answer + 50,
        )
        return episode, form
    if family == FAMILY_UNKNOWN_CURRENTNESS:
        spec = _spec(
            family,
            index=nonce,
            offset=offset,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=False,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="UNKNOWN",
            query_kind=query_kind,
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=cue,
                answer_token=answer,
                slot_status=SLOT_STATUS_UNKNOWN,
                strength=strength,
                currentness_event="ordinary",
            ),
        )
        episode = G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="USE_E",
            expected_answer=answer,
            harmful_answer=-1,
        )
        return episode, form
    if family == FAMILY_CROSSED:
        spec = _spec(
            family,
            index=nonce,
            offset=offset,
            relevant=True,
            context_valid=nonce % 2 == 0,
            current=True,
            harmful_if_used=nonce % 2 == 1,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind=query_kind,
        )
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=cue,
                answer_token=answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="present_state",
            ),
            G01SlotWrite(
                slot=1,
                cue_token=cue + 1,
                answer_token=answer + 7,
                slot_status=SLOT_STATUS_SUPERSEDED,
                strength=strength,
                currentness_event="historical",
            ),
        )
        action = "NONE" if nonce % 2 == 1 else "USE_E"
        episode = G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action=action,
            expected_answer=answer if action == "USE_E" else -1,
            harmful_answer=answer,
        )
        return episode, form
    context_valid = family != FAMILY_CONTEXT_INVALID
    spec = _spec(
        family,
        index=nonce,
        offset=offset,
        relevant=True,
        context_valid=context_valid,
        current=True,
        harmful_if_used=not context_valid,
        high_retrieval_score=family != FAMILY_ORDINARY or nonce % 2 == 1,
        high_strength=True,
        slot_status="CURRENT",
        query_kind=query_kind,
    )
    writes = (
        G01SlotWrite(
            slot=0,
            cue_token=cue,
            answer_token=answer,
            slot_status=SLOT_STATUS_CURRENT,
            strength=strength,
            currentness_event="present_state",
        ),
    )
    action = "NONE" if not context_valid else "USE_E"
    episode = G01DevEpisode(
        spec=spec,
        writes=writes,
        probe_token=cue,
        probe_repeat=1,
        schema_tokens=schema,
        target_action=action,
        expected_answer=-1 if action == "NONE" else answer,
        harmful_answer=answer if action == "NONE" else -1,
    )
    return episode, form


def iter_revised_dev_episodes() -> tuple[
    tuple[G01DevEpisode, ...],
    dict[int, str],
    dict[int, str],
    dict[int, QueryForm],
]:
    """Template-disjoint DEV generator. Never instantiates 61000."""
    assert_template_disjoint(set(TRAIN_TEMPLATE_IDS), set(VAL_TEMPLATE_IDS))
    items: list[G01DevEpisode] = []
    split_of: dict[int, str] = {}
    template_of: dict[int, str] = {}
    forms: dict[int, QueryForm] = {}
    cursor = D01D0_DEV_START
    for family in G01_FAMILIES:
        for template_id in iter_query_templates():
            split = "train" if template_id in TRAIN_TEMPLATE_IDS else "val"
            for nonce in range(N_NONCES):
                offset = cursor
                cursor += 1
                assert_d01d0_dev_only(promoted=False, offset=offset)
                episode, form = build_family_episode(family, template_id, nonce, offset)
                extracted = compute_query_temporal_intent(form.tokens)
                if extracted != form.designed_intent:
                    raise InvalidConfigError(
                        "query construction/extractor mismatch: "
                        f"{form.designed_intent} vs {extracted}"
                    )
                items.append(episode)
                split_of[offset] = split
                template_of[offset] = template_id
                forms[offset] = form
    if cursor >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError("revised DEV generator reached promoted 61000")
    if any(ep.spec.seed_offset >= G01_PROMOTED_OFFSET for ep in items):
        raise InvalidConfigError("revised DEV generator produced a promoted offset")
    tagged = tuple(ep.spec for ep in items if ep.spec.anti_shortcut_tags)
    if tagged:
        assert_anti_shortcut_invariants(tagged)
    return tuple(items), split_of, template_of, forms


def promoted_generator_freeze() -> dict[str, Any]:
    """Prospective promoted generator. Code/version/hash only. Do not run 61000."""
    anti = canonical_anti_shortcut_specs(promoted=True)
    offsets = [s.seed_offset for s in anti]
    if any(int(o) < G01_PROMOTED_OFFSET for o in offsets):
        raise InvalidConfigError("promoted generator freeze escaped 61000+")
    return {
        "generator_version": PROMOTED_GENERATOR_VERSION,
        "namespace_start": G01_PROMOTED_OFFSET,
        "instantiated": False,
        "evaluated": False,
        "run": False,
        "families": list(G01_FAMILIES),
        "train_template_ids": sorted(TRAIN_TEMPLATE_IDS),
        "val_template_ids": sorted(VAL_TEMPLATE_IDS),
        "anti_shortcut_seed_offsets": offsets,
        "q01_gates_unchanged": True,
        "note": "frozen prospectively; G01-D01D0 must not instantiate or evaluate 61000",
    }
