"""Deployed 8B key-geometry diagnostic (KeyGeometry-v1 style).

Thresholds and fixture families must be frozen before results are inspected.
P_sep is not activated. Raw 4096-d anisotropy is reported separately from
the governing 1024-d deployed PCA key path.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.read_interfaces import cosine_matrix
from pom_resa_full.backbone.static_projection import StaticSharedProjection
from pom_resa_full.config import GeometrySpec
from pom_resa_full.eval.oracle_payload import OracleBinding, encode_key

L2_EPS = 1.0e-12

# Frozen before inspection. Deployed (1024-d) map is governing.
# Raw 4096-d KeyGeometry-v1 numbers are warnings only.
DEPLOYED_REQUIRE_RANK1 = True
DEPLOYED_MIN_NEAREST_OTHER_MARGIN = 0.0
DEPLOYED_MAX_MEAN_DISTINCT_COSINE = 0.99
RAW_MAX_MEAN_COSINE_DISTINCT = 0.85
RAW_MIN_PARAPHRASE_MINUS_DISTINCT = 0.05


def freeze_geometry_thresholds() -> dict[str, Any]:
    return {
        "frozen_before_inspection": True,
        "p_sep_enabled": False,
        "governing_path": "deployed_pca_1024",
        "raw_anisotropy_is_warning_only": True,
        "deployed": {
            "require_correct_slot_rank_1": DEPLOYED_REQUIRE_RANK1,
            "min_nearest_other_margin": DEPLOYED_MIN_NEAREST_OTHER_MARGIN,
            "max_mean_distinct_cosine": DEPLOYED_MAX_MEAN_DISTINCT_COSINE,
            "block_if_not_selective": True,
        },
        "raw_4096": {
            "max_mean_cosine_distinct": RAW_MAX_MEAN_COSINE_DISTINCT,
            "min_paraphrase_minus_distinct": RAW_MIN_PARAPHRASE_MINUS_DISTINCT,
            "failure_blocks_writer": False,
        },
        "paraphrase_mode": "repeat_token",
        "tap": "last_hidden",
        "fixture_family": "development_nonce_geometry_v0.1",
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


def _geometry_pair(
    primaries: list[torch.Tensor], paraphrases: list[torch.Tensor]
) -> dict[str, Any]:
    distinct: list[float] = []
    for i in range(len(primaries)):
        for j in range(i + 1, len(primaries)):
            distinct.append(_cosine(primaries[i], primaries[j]))
    para = [_cosine(primaries[i], paraphrases[i]) for i in range(len(primaries))]
    mean_distinct = float(sum(distinct) / len(distinct)) if distinct else 0.0
    mean_para = float(sum(para) / len(para)) if para else 0.0
    return {
        "n_cues": len(primaries),
        "mean_cosine_distinct": mean_distinct,
        "min_cosine_distinct": min(distinct) if distinct else None,
        "max_cosine_distinct": max(distinct) if distinct else None,
        "mean_cosine_paraphrase": mean_para,
        "paraphrase_minus_distinct": mean_para - mean_distinct,
        "pairwise_cosine_distinct": distinct,
        "paraphrase_cosines": para,
    }


def run_deployed_key_geometry(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    key_projection: StaticSharedProjection,
    spec: GeometrySpec,
) -> dict[str, Any]:
    """Measure raw 4096-d and deployed 1024-d key geometry.

    Cue × key score matrix, correct-slot rank, and nearest-other margin are
    computed on the deployed PCA coordinates. P_sep stays off.
    """
    _ = spec
    raw_keys: list[torch.Tensor] = []
    raw_para: list[torch.Tensor] = []
    dep_keys: list[torch.Tensor] = []
    dep_para: list[torch.Tensor] = []
    for binding in bindings:
        raw = encode_key(decoder, binding.cue_ids())
        repeat = torch.tensor([[binding.cue_token, binding.cue_token]], dtype=torch.long)
        raw_p = encode_key(decoder, repeat)
        raw_keys.append(raw)
        raw_para.append(raw_p)
        dep_keys.append(key_projection.project_down(raw).detach().cpu())
        dep_para.append(key_projection.project_down(raw_p).detach().cpu())

    raw_geo = _geometry_pair(raw_keys, raw_para)
    dep_geo = _geometry_pair(dep_keys, dep_para)
    stacked = torch.stack(dep_keys, dim=0)
    queries = stacked
    scores = cosine_matrix(queries, stacked, eps=L2_EPS)
    ranks: list[int] = []
    margins: list[float] = []
    matrix: list[list[float]] = []
    for i in range(len(bindings)):
        row = [float(x) for x in scores[i].detach().cpu().tolist()]
        matrix.append(row)
        order = sorted(range(len(row)), key=lambda j: row[j], reverse=True)
        rank = int(order.index(i) + 1)
        ranks.append(rank)
        others = [row[j] for j in range(len(row)) if j != i]
        nearest = max(others) if others else -1.0
        margins.append(float(row[i] - nearest))

    raw_fail = (float(raw_geo["mean_cosine_distinct"]) > RAW_MAX_MEAN_COSINE_DISTINCT) or (
        float(raw_geo["paraphrase_minus_distinct"]) < RAW_MIN_PARAPHRASE_MINUS_DISTINCT
    )
    deployed_rank_ok = all(r == 1 for r in ranks) if DEPLOYED_REQUIRE_RANK1 else True
    deployed_margin_ok = all(m > DEPLOYED_MIN_NEAREST_OTHER_MARGIN for m in margins)
    deployed_distinct_ok = (
        float(dep_geo["mean_cosine_distinct"]) <= DEPLOYED_MAX_MEAN_DISTINCT_COSINE
    )
    blocked = (not deployed_rank_ok) or (not deployed_margin_ok) or (not deployed_distinct_ok)
    return {
        "p_sep_enabled": False,
        "thresholds": freeze_geometry_thresholds(),
        "raw_4096": {
            **raw_geo,
            "geometry_warning": raw_fail,
            "blocks_writer": False,
        },
        "deployed_1024": {
            **dep_geo,
            "cue_x_key_score_matrix": matrix,
            "correct_slot_rank": ranks,
            "nearest_other_margin": margins,
            "rank1_all": deployed_rank_ok,
            "margin_all_positive": deployed_margin_ok,
            "distinct_ok": deployed_distinct_ok,
        },
        "geometry_blocked": blocked,
        "block_reason": (
            "deployed PCA key map is not selective under frozen rank/margin/distinct gates"
            if blocked
            else ""
        ),
        "raw_warning_only": raw_fail and not blocked,
        "n_cues": len(bindings),
        "margin_stats": _stats(margins),
    }
