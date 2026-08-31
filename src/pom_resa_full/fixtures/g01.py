"""G01 fixture families, seed namespaces, and anti-shortcut invariants.

Historical F06/F09/F10 promoted sets are prior development evidence only.
G01 does not open canonical confirmatory fixtures and does not inspect
promoted model metrics in D00.
"""

from __future__ import annotations

from dataclasses import dataclass

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.holdout import derive_holdout_seed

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
