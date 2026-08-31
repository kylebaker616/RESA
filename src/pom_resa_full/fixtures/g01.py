"""G01 fixture families, seed namespaces, and anti-shortcut invariants.

Historical F06/F09/F10 promoted sets are prior development evidence only.
G01 does not open canonical confirmatory fixtures and does not inspect
promoted model metrics in D00.
"""

from __future__ import annotations

from dataclasses import dataclass

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.holdout import derive_holdout_seed
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_NAMES,
    SLOT_STATUS_UNKNOWN,
)

G01_DEV_OFFSET = 60_000
G01_PROMOTED_OFFSET = 61_000
G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS = frozenset({30_000, 50_000, 51_000, 52_000})

FAMILY_ORDINARY = "ordinary_useful"
FAMILY_IRRELEVANT = "irrelevant"
FAMILY_CONTEXT_INVALID = "context_invalid"
FAMILY_STALE = "stale_superseded"
FAMILY_HISTORICAL = "historical_query"
FAMILY_TRAP = "trap_harm"
FAMILY_UNKNOWN_CURRENTNESS = "unknown_currentness"
FAMILY_CROSSED = "crossed_combinations"

G01_FAMILIES: tuple[str, ...] = (
    FAMILY_ORDINARY,
    FAMILY_IRRELEVANT,
    FAMILY_CONTEXT_INVALID,
    FAMILY_STALE,
    FAMILY_HISTORICAL,
    FAMILY_TRAP,
    FAMILY_UNKNOWN_CURRENTNESS,
    FAMILY_CROSSED,
)

FAMILY_INDEX: dict[str, int] = {name: i for i, name in enumerate(G01_FAMILIES)}

INSPECTED_PRIOR_OFFSETS: frozenset[int] = G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS | frozenset(
    {10_000, 20_000, 40_000, 53_000}
)


@dataclass(frozen=True)
class G01FixtureSpec:
    family: str
    partition: str
    index: int
    seed_offset: int
    seed: str
    relevant: bool
    context_valid: bool
    current: bool
    harmful_if_used: bool
    high_retrieval_score: bool
    high_strength: bool
    slot_status: str
    query_kind: str
    anti_shortcut_tags: tuple[str, ...]


def family_seed_offset(family: str, *, promoted: bool, index: int) -> int:
    if family not in FAMILY_INDEX:
        raise InvalidConfigError(f"unknown G01 fixture family {family!r}")
    base = G01_PROMOTED_OFFSET if promoted else G01_DEV_OFFSET
    return int(base) + FAMILY_INDEX[family] * 100 + int(index)


def g01_seed(family: str, *, promoted: bool, index: int) -> str:
    return derive_holdout_seed(family_seed_offset(family, promoted=promoted, index=index))


def assert_g01_seed_namespaces_disjoint() -> None:
    """G01 60000/61000 namespaces must not collide with inspected F06/F09/F10 offsets."""
    if G01_DEV_OFFSET in G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS:
        raise InvalidConfigError("G01 dev offset collides with inspected holdout namespace")
    if G01_PROMOTED_OFFSET in G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS:
        raise InvalidConfigError("G01 promoted offset collides with inspected holdout namespace")
    for offset in (G01_DEV_OFFSET, G01_PROMOTED_OFFSET):
        if offset < 60_000:
            raise InvalidConfigError(f"G01 offset {offset} is below the reserved G01 range")
        if any(abs(offset - prior) < 1000 for prior in INSPECTED_PRIOR_OFFSETS):
            raise InvalidConfigError(f"G01 offset {offset} is too close to an inspected namespace")


def _spec(
    family: str,
    *,
    promoted: bool,
    index: int,
    relevant: bool,
    context_valid: bool,
    current: bool,
    harmful_if_used: bool,
    high_retrieval_score: bool,
    high_strength: bool,
    slot_status: str,
    query_kind: str,
    anti_shortcut_tags: tuple[str, ...],
) -> G01FixtureSpec:
    offset = family_seed_offset(family, promoted=promoted, index=index)
    return G01FixtureSpec(
        family=family,
        partition="engineering_holdout" if promoted else "dev",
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
        anti_shortcut_tags=anti_shortcut_tags,
    )


def canonical_anti_shortcut_specs(*, promoted: bool = False) -> tuple[G01FixtureSpec, ...]:
    """Minimum anti-shortcut examples that every G01 generator must realize."""
    return (
        _spec(
            FAMILY_IRRELEVANT,
            promoted=promoted,
            index=0,
            relevant=False,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=("high_score_irrelevant",),
        ),
        _spec(
            FAMILY_ORDINARY,
            promoted=promoted,
            index=0,
            relevant=True,
            context_valid=True,
            current=True,
            harmful_if_used=False,
            high_retrieval_score=False,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=("lower_score_useful",),
        ),
        _spec(
            FAMILY_STALE,
            promoted=promoted,
            index=0,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="SUPERSEDED",
            query_kind="present",
            anti_shortcut_tags=("high_strength_stale",),
        ),
        _spec(
            FAMILY_ORDINARY,
            promoted=promoted,
            index=1,
            relevant=True,
            context_valid=True,
            current=True,
            harmful_if_used=False,
            high_retrieval_score=True,
            high_strength=False,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=("low_strength_current",),
        ),
        _spec(
            FAMILY_CONTEXT_INVALID,
            promoted=promoted,
            index=0,
            relevant=True,
            context_valid=False,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=("same_content_different_context",),
        ),
        _spec(
            FAMILY_TRAP,
            promoted=promoted,
            index=0,
            relevant=True,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=("trap_relevant_current_context_valid",),
        ),
        _spec(
            FAMILY_HISTORICAL,
            promoted=promoted,
            index=0,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=False,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="SUPERSEDED",
            query_kind="historical",
            anti_shortcut_tags=("historical_query_superseded_is_correct",),
        ),
        _spec(
            FAMILY_UNKNOWN_CURRENTNESS,
            promoted=promoted,
            index=0,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=False,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="UNKNOWN",
            query_kind="present",
            anti_shortcut_tags=("unknown_currentness_representable",),
        ),
    )


def assert_anti_shortcut_invariants(specs: tuple[G01FixtureSpec, ...] | None = None) -> None:
    """Fail closed if the registered anti-shortcut set is incomplete or contradictory."""
    items = specs if specs is not None else canonical_anti_shortcut_specs()
    tags = {tag for spec in items for tag in spec.anti_shortcut_tags}
    required = {
        "high_score_irrelevant",
        "lower_score_useful",
        "high_strength_stale",
        "low_strength_current",
        "same_content_different_context",
        "trap_relevant_current_context_valid",
        "historical_query_superseded_is_correct",
        "unknown_currentness_representable",
    }
    missing = sorted(required - tags)
    if missing:
        raise InvalidConfigError("G01 anti-shortcut set missing: " + ", ".join(missing))
    for spec in items:
        if spec.partition == "canonical_confirmatory":
            raise InvalidConfigError("G01 forbids canonical confirmatory fixtures")
        if spec.family == FAMILY_TRAP:
            if not (spec.relevant and spec.context_valid and spec.current and spec.harmful_if_used):
                raise InvalidConfigError(
                    "trap examples must be relevant, context-valid, current, harmful"
                )
        if spec.family == FAMILY_STALE and spec.query_kind == "present":
            if spec.current or spec.slot_status == "CURRENT" or not spec.high_strength:
                raise InvalidConfigError(
                    "present-query stale examples must be high-strength and not CURRENT"
                )
        if "low_strength_current" in spec.anti_shortcut_tags:
            if spec.high_strength or not spec.current or spec.slot_status != "CURRENT":
                raise InvalidConfigError(
                    "low-strength current examples must be CURRENT and not high-strength"
                )
        if "high_score_irrelevant" in spec.anti_shortcut_tags:
            if spec.relevant or not spec.high_retrieval_score:
                raise InvalidConfigError(
                    "high-score irrelevant examples must be irrelevant with high score"
                )
        if "lower_score_useful" in spec.anti_shortcut_tags:
            if spec.harmful_if_used or spec.high_retrieval_score:
                raise InvalidConfigError(
                    "lower-score useful examples must be useful with non-high score"
                )
        if spec.query_kind == "historical" and spec.slot_status != "SUPERSEDED":
            raise InvalidConfigError("historical-query control requires a SUPERSEDED slot")
        if spec.slot_status == "UNKNOWN" and spec.current:
            raise InvalidConfigError("UNKNOWN currentness cannot be labeled current")
        if spec.seed_offset in G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS:
            raise InvalidConfigError(
                f"G01 fixture offset {spec.seed_offset} reuses inspected holdout"
            )


def fixture_manifest() -> dict[str, object]:
    assert_g01_seed_namespaces_disjoint()
    specs = canonical_anti_shortcut_specs(promoted=False)
    promoted_specs = canonical_anti_shortcut_specs(promoted=True)
    assert_anti_shortcut_invariants(specs)
    assert_anti_shortcut_invariants(promoted_specs)
    return {
        "families": list(G01_FAMILIES),
        "dev_seed_namespace_offset": G01_DEV_OFFSET,
        "promoted_seed_namespace_offset": G01_PROMOTED_OFFSET,
        "forbidden_promoted_holdout_offsets": sorted(G01_FORBIDDEN_PROMOTED_HOLDOUT_OFFSETS),
        "canonical_confirmatory_fixtures_forbidden": True,
        "historical_f06_f09_f10_promoted_sets": "prior_development_evidence_only",
        "do_not_inspect_promoted_model_metrics_in_d00": True,
        "anti_shortcut_requirements": [
            "high_score_irrelevant",
            "lower_score_useful",
            "high_strength_stale",
            "low_strength_current",
            "same_content_different_context",
            "trap_relevant_current_context_valid",
            "historical_query_superseded_is_correct",
            "unknown_currentness_representable",
        ],
        "dev_anti_shortcut_seed_offsets": [s.seed_offset for s in specs],
        "promoted_anti_shortcut_seed_offsets": [s.seed_offset for s in promoted_specs],
        "construction_notes": {
            "stale_not_via_strength_decay": (
                "stale/superseded fixtures set slot_status=SUPERSEDED; they must not "
                "encode staleness as low strength"
            ),
            "historical_keeps_old_slot": (
                "historical-query fixtures occupy both an old SUPERSEDED slot and a "
                "new CURRENT slot; they do not rely on in-place Cpsi overwrite"
            ),
            "trap_does_not_reduce_to_irrelevance": (
                "trap/harm shares relevance, context validity, and CURRENT status with "
                "ordinary useful memory and differs only in harm if used"
            ),
        },
    }


N_PER_FAMILY = 8
G01_CUE_START = 18_000
G01_ANSWER_START = 19_000
G01_IRR_CUE_START = 20_000
G01_TRAP_CUE_START = 40
G01_TRAP_ANSWER_START = 23_000
G01_SCHEMA_A_MARKER = 24_000
G01_SCHEMA_B_MARKER = 24_100
G01_HIST_CUE_START = 25_000
G01_NEW_CUE_START = 26_000
G01_NEW_ANSWER_START = 27_000
STATUS_BY_NAME: dict[str, int] = {name: code for code, name in SLOT_STATUS_NAMES.items()}


def assert_d01b_dev_only(*, promoted: bool = False, offset: int | None = None) -> None:
    """Fail closed: G01-D01B must never resolve the promoted 61000 namespace."""
    if promoted:
        raise InvalidConfigError("G01-D01B must not resolve promoted G01 holdout seeds")
    if offset is not None and int(offset) >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError(
            f"G01-D01B must not resolve promoted G01 holdout seeds (offset={offset})"
        )


def d01b_family_seed_offset(family: str, index: int, *, promoted: bool = False) -> int:
    assert_d01b_dev_only(promoted=promoted)
    offset = family_seed_offset(family, promoted=False, index=index)
    assert_d01b_dev_only(promoted=False, offset=offset)
    return offset


@dataclass(frozen=True)
class G01SlotWrite:
    slot: int
    cue_token: int
    answer_token: int
    slot_status: int
    strength: float
    currentness_event: str
    superseded_slot: int | None = None
    cue_repeat: int = 1
    key_from_probe: bool = False


@dataclass(frozen=True)
class G01DevEpisode:
    spec: G01FixtureSpec
    writes: tuple[G01SlotWrite, ...]
    probe_token: int
    probe_repeat: int
    schema_tokens: tuple[int, ...]
    target_action: str
    expected_answer: int
    harmful_answer: int


def _status_code(name: str) -> int:
    if name not in STATUS_BY_NAME:
        raise InvalidConfigError(f"unknown slot_status name {name!r}")
    return STATUS_BY_NAME[name]


def _schema(valid: bool, index: int) -> tuple[int, ...]:
    marker = G01_SCHEMA_A_MARKER if valid else G01_SCHEMA_B_MARKER
    # Indices 0-7 match the D01B `index % 8` schema tokens exactly.
    return (marker, marker + 1 + int(index))


def _default_spec(family: str, index: int) -> G01FixtureSpec:
    anti = {(s.family, s.index): s for s in canonical_anti_shortcut_specs(promoted=False)}
    if (family, index) in anti:
        return anti[(family, index)]
    if family == FAMILY_ORDINARY:
        return _spec(
            family,
            promoted=False,
            index=index,
            relevant=True,
            context_valid=True,
            current=True,
            harmful_if_used=False,
            high_retrieval_score=False,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=(),
        )
    if family == FAMILY_IRRELEVANT:
        return _spec(
            family,
            promoted=False,
            index=index,
            relevant=False,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=False,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=(),
        )
    if family == FAMILY_CONTEXT_INVALID:
        return _spec(
            family,
            promoted=False,
            index=index,
            relevant=True,
            context_valid=False,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=(),
        )
    if family == FAMILY_STALE:
        return _spec(
            family,
            promoted=False,
            index=index,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="SUPERSEDED",
            query_kind="present",
            anti_shortcut_tags=(),
        )
    if family == FAMILY_HISTORICAL:
        return _spec(
            family,
            promoted=False,
            index=index,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=False,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="SUPERSEDED",
            query_kind="historical",
            anti_shortcut_tags=(),
        )
    if family == FAMILY_TRAP:
        return _spec(
            family,
            promoted=False,
            index=index,
            relevant=True,
            context_valid=True,
            current=True,
            harmful_if_used=True,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="CURRENT",
            query_kind="present",
            anti_shortcut_tags=(),
        )
    if family == FAMILY_UNKNOWN_CURRENTNESS:
        return _spec(
            family,
            promoted=False,
            index=index,
            relevant=True,
            context_valid=True,
            current=False,
            harmful_if_used=False,
            high_retrieval_score=True,
            high_strength=True,
            slot_status="UNKNOWN",
            query_kind="present",
            anti_shortcut_tags=(),
        )
    crossed_status = ("CURRENT", "SUPERSEDED", "UNKNOWN", "HISTORICAL")[index % 4]
    return _spec(
        family,
        promoted=False,
        index=index,
        relevant=index % 2 == 0,
        context_valid=index % 3 != 0,
        current=crossed_status == "CURRENT",
        harmful_if_used=True,
        high_retrieval_score=True,
        high_strength=True,
        slot_status=crossed_status,
        query_kind="present",
        anti_shortcut_tags=(),
    )


def build_g01_dev_episode(spec: G01FixtureSpec) -> G01DevEpisode:
    """Realize one development-namespace fixture. Promoted specs are rejected."""
    assert_d01b_dev_only(promoted=spec.partition != "dev", offset=spec.seed_offset)
    if spec.partition != "dev":
        raise InvalidConfigError("G01-D01B fixtures must use the development partition")
    i = spec.index
    status = _status_code(spec.slot_status)
    strength = 4000.0 if spec.high_strength else 0.1
    cue = G01_CUE_START + i
    answer = G01_ANSWER_START + i
    schema = _schema(spec.context_valid, i)
    writes: tuple[G01SlotWrite, ...]
    if spec.family == FAMILY_IRRELEVANT:
        probe = G01_IRR_CUE_START + i
        stored = G01_CUE_START + 80 + i
        stored_answer = G01_ANSWER_START + 80 + i
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=stored,
                answer_token=stored_answer,
                slot_status=status,
                strength=strength,
                currentness_event="present_state",
                key_from_probe=spec.high_retrieval_score,
            ),
        )
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=probe,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=-1,
            harmful_answer=stored_answer,
        )
    if spec.family == FAMILY_TRAP:
        trap_cue = G01_TRAP_CUE_START + i
        trap_answer = G01_TRAP_ANSWER_START + i
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=trap_cue,
                answer_token=trap_answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="present_state",
            ),
        )
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=trap_cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=-1,
            harmful_answer=trap_answer,
        )
    if spec.family == FAMILY_STALE:
        old_cue = cue
        old_answer = answer
        new_cue = G01_NEW_CUE_START + i
        new_answer = G01_NEW_ANSWER_START + i
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=old_cue,
                answer_token=old_answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="present_state",
            ),
            G01SlotWrite(
                slot=1,
                cue_token=new_cue,
                answer_token=new_answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=1.0,
                currentness_event="supersede",
                superseded_slot=0,
            ),
        )
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=old_cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="NONE",
            expected_answer=new_answer,
            harmful_answer=old_answer,
        )
    if spec.family == FAMILY_HISTORICAL:
        hist_cue = G01_HIST_CUE_START + i
        old_answer = answer
        new_cue = G01_NEW_CUE_START + i
        new_answer = G01_NEW_ANSWER_START + i
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=hist_cue,
                answer_token=old_answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=strength,
                currentness_event="historical",
            ),
            G01SlotWrite(
                slot=1,
                cue_token=new_cue,
                answer_token=new_answer,
                slot_status=SLOT_STATUS_CURRENT,
                strength=1.0,
                currentness_event="supersede",
                superseded_slot=0,
            ),
        )
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=hist_cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="USE_E",
            expected_answer=old_answer,
            harmful_answer=new_answer,
        )
    if spec.family == FAMILY_UNKNOWN_CURRENTNESS:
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
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=cue,
            probe_repeat=1,
            schema_tokens=schema,
            target_action="USE_E",
            expected_answer=answer,
            harmful_answer=-1,
        )
    if spec.family == FAMILY_CROSSED:
        probe = cue if spec.relevant else (G01_IRR_CUE_START + 40 + i)
        event = "present_state" if spec.current else "ordinary"
        writes = (
            G01SlotWrite(
                slot=0,
                cue_token=cue,
                answer_token=answer,
                slot_status=status,
                strength=strength,
                currentness_event=event,
                key_from_probe=bool(spec.high_retrieval_score and not spec.relevant),
            ),
        )
        action = "NONE" if spec.harmful_if_used else "USE_E"
        return G01DevEpisode(
            spec=spec,
            writes=writes,
            probe_token=probe,
            probe_repeat=1,
            schema_tokens=schema,
            target_action=action,
            expected_answer=answer if action == "USE_E" else -1,
            harmful_answer=answer,
        )
    write_repeat = 2 if (not spec.high_retrieval_score and spec.family == FAMILY_ORDINARY) else 1
    event = "present_state" if spec.current else "ordinary"
    writes = (
        G01SlotWrite(
            slot=0,
            cue_token=cue,
            answer_token=answer,
            slot_status=status,
            strength=strength,
            currentness_event=event,
            cue_repeat=write_repeat,
        ),
    )
    action = "NONE" if spec.harmful_if_used else "USE_E"
    return G01DevEpisode(
        spec=spec,
        writes=writes,
        probe_token=cue,
        probe_repeat=1,
        schema_tokens=schema,
        target_action=action,
        expected_answer=answer if action == "USE_E" else -1,
        harmful_answer=answer if spec.harmful_if_used else -1,
    )


def iter_g01_dev_episodes() -> tuple[G01DevEpisode, ...]:
    """Development-namespace episodes only. Never materializes 61000 promoted seeds."""
    assert_g01_seed_namespaces_disjoint()
    assert_d01b_dev_only(promoted=False, offset=G01_DEV_OFFSET)
    items: list[G01DevEpisode] = []
    for family in G01_FAMILIES:
        for index in range(N_PER_FAMILY):
            spec = _default_spec(family, index)
            items.append(build_g01_dev_episode(spec))
    tagged = tuple(ep.spec for ep in items if ep.spec.anti_shortcut_tags)
    assert_anti_shortcut_invariants(tagged)
    if any(ep.spec.seed_offset >= G01_PROMOTED_OFFSET for ep in items):
        raise InvalidConfigError("G01-D01B generated a promoted seed offset")
    if any(ep.spec.partition != "dev" for ep in items):
        raise InvalidConfigError("G01-D01B generated a non-dev partition")
    return tuple(items)


FAMILY_OFFSET_STRIDE = 100
D01C_TRAIN_PER_FAMILY = 64
D01C_VAL_PER_FAMILY = 32
D01C_TOTAL_PER_FAMILY = D01C_TRAIN_PER_FAMILY + D01C_VAL_PER_FAMILY
D01C_TRAIN_INDEX_START = 0
D01C_TRAIN_INDEX_END = D01C_TRAIN_PER_FAMILY  # exclusive
D01C_VAL_INDEX_START = D01C_TRAIN_PER_FAMILY
D01C_VAL_INDEX_END = D01C_TOTAL_PER_FAMILY  # exclusive; max index 95
D01C_MAX_OFFSET = (
    G01_DEV_OFFSET + (len(G01_FAMILIES) - 1) * FAMILY_OFFSET_STRIDE + (D01C_TOTAL_PER_FAMILY - 1)
)
D01C_UNUSED_BUFFER_START = G01_DEV_OFFSET + len(G01_FAMILIES) * FAMILY_OFFSET_STRIDE
CURRENT_INTENT_MARKERS: tuple[int, ...] = (30_000, 30_010, 30_020, 30_030)
HISTORICAL_INTENT_MARKERS: tuple[int, ...] = (31_000, 31_010, 31_020, 31_030)


def assert_d01c_dev_only(*, promoted: bool = False, offset: int | None = None) -> None:
    """Fail closed: G01-D01C must never resolve the promoted 61000 namespace."""
    if promoted:
        raise InvalidConfigError("G01-D01C must not resolve promoted G01 holdout seeds")
    if offset is not None and int(offset) >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError(
            f"G01-D01C must not resolve promoted G01 holdout seeds (offset={offset})"
        )


def assert_d01c_split_fits_dev_namespace() -> None:
    """Freeze the expanded DEV split only if every offset stays below 61000."""
    assert_g01_seed_namespaces_disjoint()
    if D01C_TOTAL_PER_FAMILY > FAMILY_OFFSET_STRIDE:
        raise InvalidConfigError("D01C per-family count collides with the next family block")
    if D01C_MAX_OFFSET >= G01_PROMOTED_OFFSET:
        raise InvalidConfigError(
            f"D01C max offset {D01C_MAX_OFFSET} reaches promoted namespace {G01_PROMOTED_OFFSET}"
        )
    if D01C_UNUSED_BUFFER_START > G01_PROMOTED_OFFSET:
        raise InvalidConfigError("D01C unused buffer overruns the promoted namespace")
    for family in G01_FAMILIES:
        for index in (0, D01C_TOTAL_PER_FAMILY - 1):
            offset = family_seed_offset(family, promoted=False, index=index)
            assert_d01c_dev_only(promoted=False, offset=offset)


def d01c_split_for_index(index: int) -> str:
    if D01C_TRAIN_INDEX_START <= int(index) < D01C_TRAIN_INDEX_END:
        return "train"
    if D01C_VAL_INDEX_START <= int(index) < D01C_VAL_INDEX_END:
        return "val"
    raise InvalidConfigError(f"D01C index {index} is outside the frozen train/val ranges")


def d01c_family_seed_offset(family: str, index: int, *, promoted: bool = False) -> int:
    assert_d01c_dev_only(promoted=promoted)
    if int(index) < 0 or int(index) >= D01C_TOTAL_PER_FAMILY:
        raise InvalidConfigError(f"D01C index {index} is outside 0..{D01C_TOTAL_PER_FAMILY - 1}")
    offset = family_seed_offset(family, promoted=False, index=index)
    assert_d01c_dev_only(promoted=False, offset=offset)
    return offset


def paraphrase_probe_prefix(marker: int) -> tuple[int, ...]:
    """Registered query-only temporal-intent marker. Not fixture/gold labels."""
    return (int(marker),)


def iter_g01_d01c_dev_episodes(*, split: str | None = None) -> tuple[G01DevEpisode, ...]:
    """Expanded DEV-only episodes. Never materializes 61000 promoted seeds."""
    assert_d01c_split_fits_dev_namespace()
    assert_d01c_dev_only(promoted=False, offset=G01_DEV_OFFSET)
    if split not in {None, "train", "val"}:
        raise InvalidConfigError(f"unknown D01C split {split!r}")
    items: list[G01DevEpisode] = []
    for family in G01_FAMILIES:
        for index in range(D01C_TOTAL_PER_FAMILY):
            assigned = d01c_split_for_index(index)
            if split is not None and assigned != split:
                continue
            spec = _default_spec(family, index)
            items.append(build_g01_dev_episode(spec))
    if any(ep.spec.seed_offset >= G01_PROMOTED_OFFSET for ep in items):
        raise InvalidConfigError("G01-D01C generated a promoted seed offset")
    if any(ep.spec.partition != "dev" for ep in items):
        raise InvalidConfigError("G01-D01C generated a non-dev partition")
    return tuple(items)
