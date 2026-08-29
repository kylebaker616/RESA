"""KeyGeometry-v1 at the sealed last-hidden tap (development cues only)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.config import GeometrySpec
from pom_resa_full.eval.oracle_payload import OracleBinding, encode_key


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


def run_key_geometry(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    spec: GeometrySpec,
) -> dict[str, Any]:
    """Measure distinct-nonce separation vs paraphrase cohesion at last hidden.

    Paraphrase family (sealed): the cue token vs the same token repeated.
    P_sep is not enabled here; the caller records the criterion outcome.
    """
    primaries: list[torch.Tensor] = []
    paraphrases: list[torch.Tensor] = []
    for binding in bindings:
        primaries.append(encode_key(decoder, binding.cue_ids()))
        repeat = torch.tensor([[binding.cue_token, binding.cue_token]], dtype=torch.long)
        paraphrases.append(encode_key(decoder, repeat))

    distinct: list[float] = []
    for i in range(len(primaries)):
        for j in range(i + 1, len(primaries)):
            distinct.append(_cosine(primaries[i], primaries[j]))
    para: list[float] = [_cosine(primaries[i], paraphrases[i]) for i in range(len(primaries))]
    mean_distinct = float(sum(distinct) / len(distinct)) if distinct else 0.0
    mean_para = float(sum(para) / len(para)) if para else 0.0
    gap = mean_para - mean_distinct
    failed = (mean_distinct > spec.max_mean_cosine_distinct) or (
        gap < spec.min_paraphrase_minus_distinct
    )
    return {
        "tap": spec.tap,
        "paraphrase_mode": spec.paraphrase_mode,
        "n_cues": len(bindings),
        "mean_cosine_distinct": mean_distinct,
        "min_cosine_distinct": min(distinct) if distinct else None,
        "max_cosine_distinct": max(distinct) if distinct else None,
        "mean_cosine_paraphrase": mean_para,
        "paraphrase_minus_distinct": gap,
        "max_mean_cosine_distinct": spec.max_mean_cosine_distinct,
        "min_paraphrase_minus_distinct": spec.min_paraphrase_minus_distinct,
        "projection_search_budget": spec.projection_search_budget,
        "geometry_failure": failed,
        "p_sep_enabled": False,
        "p_sep_reason": (
            "geometry-failure criterion met but P_sep left disabled because oracle "
            "SELECTIVE_PASS does not require a learned address projection"
            if failed
            else "geometry criterion passed; P_sep remains disabled"
        ),
        "pairwise_cosine_distinct": distinct,
        "paraphrase_cosines": para,
    }
