"""Development-only 8B Cpsi match geometry on the deployed 1024-d key space.

Threshold 0.9995 is frozen. This diagnostic does not retune the threshold
and does not activate P_sep.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.eval.oracle_payload import OracleBinding
from pom_resa_full.training.curriculum import BindingEvent, cue_ids

MATCH_MIN_COSINE = 0.9995
PARAPHRASE_MODE = "repeat_token"


def freeze_cpsi_match_thresholds() -> dict[str, Any]:
    return {
        "frozen_before_inspection": True,
        "match_min_cosine": MATCH_MIN_COSINE,
        "do_not_move_threshold": True,
        "p_sep_enabled": False,
        "governing_path": "deployed_pca_1024",
        "classes": [
            "exact_repeat",
            "paraphrase_equivalent_cue",
            "legitimate_revision_same_item",
            "similar_but_distinct",
            "unrelated",
        ],
        "block_if_same_item_below_threshold": True,
        "block_if_distinct_item_at_or_above_threshold": True,
        "paraphrase_mode": PARAPHRASE_MODE,
        "interpretation": ("near-identical-key match-and-overwrite; not semantic abstraction"),
    }


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.unsqueeze(0).float(), b.unsqueeze(0).float()).item())


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    return {
        "mean": float(sum(values) / len(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _nearest(query: torch.Tensor, keys: list[torch.Tensor]) -> dict[str, float | int]:
    cosines = [_cosine(query, key) for key in keys]
    order = sorted(range(len(cosines)), key=lambda i: cosines[i], reverse=True)
    nearest = order[0]
    next_nearest = order[1] if len(order) > 1 else nearest
    nearest_cos = float(cosines[nearest])
    next_cos = float(cosines[next_nearest]) if len(order) > 1 else -1.0
    return {
        "nearest_slot": int(nearest),
        "nearest_cosine": nearest_cos,
        "next_nearest_slot": int(next_nearest),
        "next_nearest_cosine": next_cos,
        "margin_to_next_nearest": float(nearest_cos - next_cos) if len(order) > 1 else 1.0,
    }


def run_cpsi_match_geometry(
    chassis: IntegratedChassis,
    bindings: list[OracleBinding],
    *,
    unrelated_cue: int,
) -> dict[str, Any]:
    """Evaluate frozen 0.9995 match geometry on development-only occupied keys."""
    chassis.reset_episodic()
    occupied_keys: list[torch.Tensor] = []
    rows: list[dict[str, Any]] = []
    for binding in bindings:
        cue = cue_ids(BindingEvent(cue_token=binding.cue_token, answer_token=binding.answer_token))
        chassis.write_binding(cue, binding.answer_token)
        chassis.hard_boundary()
        key = chassis.writer.encode_key(chassis.decoder, cue).detach().cpu().float().reshape(-1)
        occupied_keys.append(key)

    by_class: dict[str, list[dict[str, float | int]]] = {
        "exact_repeat": [],
        "paraphrase_equivalent_cue": [],
        "legitimate_revision_same_item": [],
        "similar_but_distinct": [],
        "unrelated": [],
    }
    for i, binding in enumerate(bindings):
        exact = chassis.writer.encode_key(
            chassis.decoder,
            cue_ids(BindingEvent(cue_token=binding.cue_token, answer_token=binding.answer_token)),
        )
        paraphrase = chassis.writer.encode_key(
            chassis.decoder,
            cue_ids(
                BindingEvent(
                    cue_token=binding.cue_token,
                    answer_token=binding.answer_token,
                    cue_repeat=2,
                )
            ),
        )
        similar = chassis.writer.encode_key(
            chassis.decoder,
            cue_ids(
                BindingEvent(cue_token=binding.cue_token + 1, answer_token=binding.answer_token)
            ),
        )
        unrelated = chassis.writer.encode_key(
            chassis.decoder,
            cue_ids(BindingEvent(cue_token=unrelated_cue, answer_token=binding.answer_token)),
        )
        queries = {
            "exact_repeat": exact,
            "paraphrase_equivalent_cue": paraphrase,
            "legitimate_revision_same_item": exact,
            "similar_but_distinct": similar,
            "unrelated": unrelated,
        }
        for name, query in queries.items():
            geo = _nearest(query.detach().cpu().float().reshape(-1), occupied_keys)
            geo["source_slot"] = int(i)
            geo["threshold"] = MATCH_MIN_COSINE
            geo["at_or_above_threshold"] = int(float(geo["nearest_cosine"]) >= MATCH_MIN_COSINE)
            by_class[name].append(geo)
            rows.append({"class": name, **geo})

    same_item_cos = [
        float(r["nearest_cosine"])
        for r in (*by_class["exact_repeat"], *by_class["legitimate_revision_same_item"])
    ]
    distinct_cos = [
        float(r["nearest_cosine"])
        for r in (*by_class["similar_but_distinct"], *by_class["unrelated"])
    ]
    same_min = min(same_item_cos) if same_item_cos else 0.0
    distinct_max = max(distinct_cos) if distinct_cos else 1.0
    same_ok = same_min >= MATCH_MIN_COSINE
    distinct_ok = distinct_max < MATCH_MIN_COSINE
    geometry_blocked = not (same_ok and distinct_ok)
    return {
        "frozen_threshold": MATCH_MIN_COSINE,
        "threshold_moved": False,
        "p_sep_enabled": False,
        "n_occupied": len(occupied_keys),
        "paraphrase_mode": PARAPHRASE_MODE,
        "class_stats": {
            name: _stats([float(r["nearest_cosine"]) for r in rows_])
            for name, rows_ in by_class.items()
        },
        "class_margin_stats": {
            name: _stats([float(r["margin_to_next_nearest"]) for r in rows_])
            for name, rows_ in by_class.items()
        },
        "same_item_min_cosine": same_min,
        "distinct_item_max_cosine": distinct_max,
        "same_item_separable": same_ok,
        "distinct_item_separable": distinct_ok,
        "interpretable_cpsi_test": same_ok and distinct_ok,
        "geometry_blocked": geometry_blocked,
        "rows": rows,
        "does_not_claim_semantic_abstraction": True,
    }
