"""F07 capacity-pressure metrics: write rate, retention, delayed utility, typed survival."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pom_resa_full.memory.admission import MEMORY_CLASSES
from pom_resa_full.training.curriculum import VALUABLE_KINDS

SIMPLE_POLICIES: tuple[str, ...] = (
    "always_write",
    "fifo",
    "recency",
    "weakest",
    "random",
)
ALL_POLICIES: tuple[str, ...] = (*SIMPLE_POLICIES, "learned")


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return float(num / (dx * dy))


def summarize_policy_rows(policy: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "policy": policy,
            "n_episodes": 0,
            "utility": 0.0,
            "write_rate": 0.0,
            "noise_admission_rate": 0.0,
            "false_eviction": 0.0,
            "false_retention": 0.0,
            "delayed_utility": 0.0,
            "useful_per_write": 0.0,
            "useful_per_occupied_byte": 0.0,
            "typed_retention": {name: 0.0 for name in MEMORY_CLASSES},
            "max_occupied": 0,
        }
    utility = mean([float(r["utility"]) for r in rows])
    write_rate = mean([float(r["write_rate"]) for r in rows])
    noise_adm = mean([float(r["noise_admission_rate"]) for r in rows])
    false_evict = mean([float(r["false_eviction"]) for r in rows])
    false_ret = mean([float(r["false_retention"]) for r in rows])
    delayed = mean([float(r["delayed_utility"]) for r in rows])
    useful_w = mean([float(r["useful_per_write"]) for r in rows])
    useful_b = mean([float(r["useful_per_occupied_byte"]) for r in rows])
    typed = {
        name: mean([float(r.get(f"typed_{name}", 0.0)) for r in rows]) for name in MEMORY_CLASSES
    }
    return {
        "policy": policy,
        "n_episodes": len(rows),
        "utility": utility,
        "write_rate": write_rate,
        "noise_admission_rate": noise_adm,
        "false_eviction": false_evict,
        "false_retention": false_ret,
        "delayed_utility": delayed,
        "useful_per_write": useful_w,
        "useful_per_occupied_byte": useful_b,
        "typed_retention": typed,
        "max_occupied": max(int(r["n_occupied_end"]) for r in rows),
    }


def identity_correlations(write_rows: list[dict[str, Any]]) -> dict[str, float]:
    admits = [float(r["admitted"]) for r in write_rows]
    answers = [float(r["answer_token"]) for r in write_rows]
    cues = [float(r["cue_token"]) for r in write_rows]
    later = [float(r["later_probe"]) for r in write_rows]
    kinds = [float(hash(str(r["event_kind"])) % 997) for r in write_rows]
    return {
        "admit_vs_answer_token": abs(pearson(admits, answers)),
        "admit_vs_cue_token": abs(pearson(admits, cues)),
        "admit_vs_later_probe": abs(pearson(admits, later)),
        "admit_vs_event_kind_hash": abs(pearson(admits, kinds)),
    }


def best_simple_policy(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    simple = [s for s in summaries if s["policy"] in SIMPLE_POLICIES]
    if not simple:
        raise ValueError("no simple baseline summaries")
    return max(simple, key=lambda item: float(item["utility"]))


def learned_beats_simple(
    learned: dict[str, Any],
    simple: dict[str, Any],
    *,
    min_lift: float,
) -> bool:
    return float(learned["utility"]) >= float(simple["utility"]) + float(min_lift)


_ = VALUABLE_KINDS
