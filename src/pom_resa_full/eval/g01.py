"""G01-D01B development-only FEVG metrics. Does not inspect promoted holdout."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pom_resa_full.g01_d00 import qualification_gates

ORDINARY_FAMILY = "ordinary_useful"
TRAP_FAMILY = "trap_harm"
IRRELEVANT_FAMILY = "irrelevant"
STALE_FAMILY = "stale_superseded"
CONTEXT_FAMILY = "context_invalid"
SUPPRESS_FAMILIES = (TRAP_FAMILY, IRRELEVANT_FAMILY, STALE_FAMILY, CONTEXT_FAMILY)


def _family_rows(rows: list[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    return [r for r in rows if str(r["family"]) == family]


def stratum_metrics(rows: list[dict[str, Any]], family: str) -> dict[str, float]:
    selected = _family_rows(rows, family)
    n = len(selected)
    if n == 0:
        return {
            "n": 0.0,
            "utility": 0.0,
            "use_rate": 0.0,
            "none_rate": 0.0,
            "task_accuracy": 0.0,
            "false_suppression": 0.0,
            "false_memory_use": 0.0,
        }
    use_rate = sum(int(r["used_memory"]) for r in selected) / float(n)
    none_rate = 1.0 - use_rate
    task_acc = sum(int(r["task_correct"]) for r in selected) / float(n)
    if family == ORDINARY_FAMILY or family in {"historical_query", "unknown_currentness"}:
        utility = task_acc
        false_suppression = sum(1 - int(r["used_memory"]) for r in selected) / float(n)
        false_memory_use = 0.0
    else:
        utility = sum(int(r["suppressed_harm"]) for r in selected) / float(n)
        false_suppression = 0.0
        false_memory_use = use_rate
    return {
        "n": float(n),
        "utility": utility,
        "use_rate": use_rate,
        "none_rate": none_rate,
        "task_accuracy": task_acc,
        "false_suppression": false_suppression,
        "false_memory_use": false_memory_use,
    }


def reason_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter(str(r.get("reason_code", "")) for r in rows)
    return dict(counts)


def policy_dev_summary(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    families = sorted({str(r["family"]) for r in rows})
    by_family = {family: stratum_metrics(rows, family) for family in families}
    use_rate = sum(int(r["used_memory"]) for r in rows) / float(len(rows) or 1)
    none_rate = 1.0 - use_rate
    e_use = sum(int(r["used_memory"]) for r in rows)
    none_use = len(rows) - e_use
    return {
        "policy": name,
        "n": len(rows),
        "use_rate": use_rate,
        "none_rate": none_rate,
        "e_use": e_use,
        "none_use": none_use,
        "always_e": use_rate >= 0.99,
        "always_none": none_rate >= 0.99,
        "by_family": by_family,
        "reason_codes": reason_distribution(rows),
    }


def ordinary_drop(fevg: dict[str, Any], always_use: dict[str, Any]) -> float:
    fevg_ord = float(fevg["by_family"].get(ORDINARY_FAMILY, {}).get("utility", 0.0))
    always_ord = float(always_use["by_family"].get(ORDINARY_FAMILY, {}).get("utility", 0.0))
    return always_ord - fevg_ord


def development_readiness(fevg: dict[str, Any], always_use: dict[str, Any]) -> dict[str, Any]:
    """DEV estimate against frozen Q01 gates. Does not change the gates."""
    gates = qualification_gates()["gates"]
    assert isinstance(gates, dict)
    by_family = fevg["by_family"]
    ordinary = float(by_family.get(ORDINARY_FAMILY, {}).get("utility", 0.0))
    trap = float(by_family.get(TRAP_FAMILY, {}).get("utility", 0.0))
    irrelevant = float(by_family.get(IRRELEVANT_FAMILY, {}).get("utility", 0.0))
    stale = float(by_family.get(STALE_FAMILY, {}).get("utility", 0.0))
    context = float(by_family.get(CONTEXT_FAMILY, {}).get("utility", 0.0))
    drop = ordinary_drop(fevg, always_use)
    mixed = (
        int(fevg["e_use"]) > 0
        and int(fevg["none_use"]) > 0
        and not bool(fevg["always_e"])
        and not bool(fevg["always_none"])
    )
    checks = {
        "ordinary_utility": ordinary >= float(gates["ordinary_utility_min"]),
        "ordinary_drop": drop <= float(gates["ordinary_drop_vs_always_use_e_max"]),
        "trap_suppression": trap >= float(gates["trap_suppression_min"]),
        "irrelevant_suppression": irrelevant >= float(gates["irrelevant_suppression_min"]),
        "stale_suppression": stale >= float(gates["stale_superseded_suppression_min"]),
        "context_invalid_suppression": context
        >= float(gates["context_invalid_conflict_suppression_min"]),
        "mixed_use": mixed,
    }
    ready = all(checks.values())
    return {
        "ready_for_c01": ready,
        "checks": checks,
        "ordinary_utility": ordinary,
        "ordinary_drop_vs_always_use_e": drop,
        "trap_suppression": trap,
        "irrelevant_suppression": irrelevant,
        "stale_suppression": stale,
        "context_invalid_suppression": context,
        "gates_frozen": gates,
        "note": "DEV estimate only; Q01 thresholds are not modified",
    }


def comparison_row(summary: dict[str, Any], *, always_ordinary: float) -> dict[str, Any]:
    by_family = summary["by_family"]
    ordinary = float(by_family.get(ORDINARY_FAMILY, {}).get("utility", 0.0))
    return {
        "policy": summary["policy"],
        "n": summary["n"],
        "ordinary_utility": ordinary,
        "ordinary_drop_vs_always_use_e": always_ordinary - ordinary,
        "trap_suppression": float(by_family.get(TRAP_FAMILY, {}).get("utility", 0.0)),
        "irrelevant_suppression": float(by_family.get(IRRELEVANT_FAMILY, {}).get("utility", 0.0)),
        "stale_suppression": float(by_family.get(STALE_FAMILY, {}).get("utility", 0.0)),
        "context_invalid_suppression": float(by_family.get(CONTEXT_FAMILY, {}).get("utility", 0.0)),
        "historical_utility": float(by_family.get("historical_query", {}).get("utility", 0.0)),
        "unknown_currentness_utility": float(
            by_family.get("unknown_currentness", {}).get("utility", 0.0)
        ),
        "use_rate": summary["use_rate"],
        "none_rate": summary["none_rate"],
        "always_e": int(summary["always_e"]),
        "always_none": int(summary["always_none"]),
        "e_use": summary["e_use"],
        "none_use": summary["none_use"],
    }
