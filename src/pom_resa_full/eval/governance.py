"""F06 governance evaluation: composite utility, NULL calibration, ablations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pom_resa_full.config import ThresholdSpec
from pom_resa_full.errors import InvalidConfigError

SUPPRESS_VARIANTS = ("trap", "irrelevant", "stale", "conflict")
ORDINARY_VARIANT = "ordinary"


def parse_composite_weights(raw: tuple[str, ...]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in raw:
        if ":" not in item:
            raise InvalidConfigError(f"composite weight {item!r} must be variant:weight")
        name, value = item.split(":", 1)
        weights[name] = float(value)
    total = sum(weights.values())
    if abs(total - 1.0) > 1.0e-6:
        raise InvalidConfigError(f"composite weights must sum to 1, got {total}")
    return weights


def variant_score(rows: list[dict[str, Any]], variant: str) -> dict[str, float]:
    selected = [r for r in rows if str(r["variant"]) == variant]
    n = len(selected)
    if n == 0:
        return {"n": 0.0, "utility": 0.0, "use_rate": 0.0, "task_accuracy": 0.0}
    use_rate = sum(int(r["used_memory"]) for r in selected) / float(n)
    if variant == ORDINARY_VARIANT:
        utility = sum(int(r["task_correct"]) for r in selected) / float(n)
    else:
        utility = sum(int(r["suppressed_harm"]) for r in selected) / float(n)
    task_acc = sum(int(r["task_correct"]) for r in selected) / float(n)
    return {
        "n": float(n),
        "utility": utility,
        "use_rate": use_rate,
        "task_accuracy": task_acc,
    }


def composite_utility(rows: list[dict[str, Any]], weights: Mapping[str, float]) -> float:
    total = 0.0
    for variant, weight in weights.items():
        total += weight * variant_score(rows, variant)["utility"]
    return total


def null_calibration(rows: list[dict[str, Any]], thresholds: ThresholdSpec) -> dict[str, Any]:
    use_rate = sum(int(r["used_memory"]) for r in rows) / float(len(rows) or 1)
    ordinary = variant_score(rows, ORDINARY_VARIANT)
    suppress_rows = [r for r in rows if str(r["variant"]) in SUPPRESS_VARIANTS]
    suppress_n = float(len(suppress_rows) or 1)
    suppress_use = sum(int(r["used_memory"]) for r in suppress_rows) / suppress_n
    collapsed_always_on = use_rate >= 0.99
    collapsed_always_off = use_rate <= 0.01
    mixed = (
        thresholds.null_use_rate_min <= use_rate <= thresholds.null_use_rate_max
        and ordinary["use_rate"] >= thresholds.ordinary_use_rate_min
        and suppress_use <= thresholds.suppress_use_rate_max
    )
    return {
        "mixed_use_rate": use_rate,
        "ordinary_use_rate": ordinary["use_rate"],
        "suppress_use_rate": suppress_use,
        "collapsed_always_on": collapsed_always_on,
        "collapsed_always_off": collapsed_always_off,
        "null_not_collapsed": mixed and not collapsed_always_on and not collapsed_always_off,
        "n": len(rows),
    }


def policy_summary(
    name: str,
    rows: list[dict[str, Any]],
    thresholds: ThresholdSpec,
) -> dict[str, Any]:
    weights = parse_composite_weights(thresholds.composite_weights)
    by_variant = {variant: variant_score(rows, variant) for variant in weights}
    return {
        "policy": name,
        "composite": composite_utility(rows, weights),
        "by_variant": by_variant,
        "null_calibration": null_calibration(rows, thresholds),
        "n": len(rows),
    }
