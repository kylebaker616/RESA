"""F02-R01 deterministic address telemetry (versioned; does not alter historical mix)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.read_interfaces import (
    ADDRESS_MODE_COSINE_SOFTMAX_V1,
    ADDRESS_MODE_COSINE_TOP1_V1,
    ADDRESS_MODE_RAW_DOT_SOFTMAX,
    L2_EPS_DEFAULT,
    TIE_RULE_LOWEST_INDEX,
    cosine_matrix,
    retrieve_memory,
)
from pom_resa_full.config import GeometrySpec
from pom_resa_full.eval.addressability_diagnosis import mix_identity_record, vector_l2
from pom_resa_full.eval.oracle_payload import OracleBinding, encode_key
from pom_resa_full.state.schema import EpisodicState


def address_read_dump(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    address_mode: str,
    temperature: float,
    correct_slot: int,
    eps: float = L2_EPS_DEFAULT,
    predicted_id: int | None = None,
    target_id: int | None = None,
    logprob_target: float | None = None,
    logprob_pred: float | None = None,
) -> dict[str, Any]:
    """Record candidate address scores for one O2 (or O1) query."""
    q = query.reshape(1, -1)
    keys = episodic.keys.to(device=q.device)
    values = episodic.values.to(device=q.device)
    occ = episodic.occupancy.to(device=q.device)
    n = int(keys.shape[0])
    retrieved, alpha, occupied = retrieve_memory(
        q, episodic, temperature=temperature, address_mode=address_mode, eps=eps
    )
    q_norm = vector_l2(q)
    key_norms = [vector_l2(keys[i]) for i in range(n)]
    cosines_t = cosine_matrix(q, keys, eps=eps).reshape(-1)
    cosines = [float(cosines_t[i].item()) for i in range(n)]
    raw_dots = (q.float() @ keys.float().transpose(0, 1)).reshape(-1)
    raw_dot_list = [float(raw_dots[i].item()) for i in range(n)]
    mask = occ <= 0
    raw_masked = raw_dots.masked_fill(mask, torch.finfo(raw_dots.dtype).min)
    raw_top1 = int(raw_masked.argmax().item()) if occupied else -1
    max_norm_slot = int(torch.tensor(key_norms).argmax().item()) if n else -1
    cosine_masked = cosines_t.masked_fill(mask, torch.finfo(cosines_t.dtype).min)
    cosine_order = torch.argsort(cosine_masked, descending=True)
    cosine_top1 = int(cosine_order[0].item()) if occupied else -1
    cosine_top2 = int(cosine_order[1].item()) if len(occupied) > 1 else cosine_top1
    cosine_margin = (
        float((cosine_masked[cosine_top1] - cosine_masked[cosine_top2]).item())
        if len(occupied) > 1
        else 0.0
    )
    alpha_f = alpha.reshape(-1).float()
    entropy = float((-(alpha_f * torch.log(alpha_f.clamp_min(1.0e-12))).sum()).item())
    if occupied:
        score_order = torch.argsort(alpha_f, descending=True)
        selected = int(score_order[0].item())
        selected_rank_source = alpha_f
        if address_mode == ADDRESS_MODE_COSINE_TOP1_V1:
            selected = cosine_top1
            selected_rank_source = cosine_masked
        correct_score_cosine = float(cosines_t[correct_slot].item())
        correct_score_used = correct_score_cosine
        if address_mode == ADDRESS_MODE_COSINE_SOFTMAX_V1:
            correct_score_used = correct_score_cosine / temperature
        rank_vec = selected_rank_source
        order = torch.argsort(rank_vec, descending=True)
        correct_rank = int((order == correct_slot).nonzero(as_tuple=False)[0].item()) + 1
        top2_for_mode = int(order[1].item()) if n > 1 else selected
        if address_mode == ADDRESS_MODE_COSINE_SOFTMAX_V1:
            used_scores = (cosines_t / temperature).masked_fill(
                mask, torch.finfo(cosines_t.dtype).min
            )
            mode_margin = (
                float((used_scores[selected] - used_scores[top2_for_mode]).item()) if n > 1 else 0.0
            )
        else:
            mode_margin = cosine_margin
            used_scores = cosine_masked
    else:
        selected = -1
        correct_score_cosine = None
        correct_score_used = None
        correct_rank = -1
        mode_margin = 0.0
        used_scores = cosine_masked
        top2_for_mode = -1
    mixed = retrieved.reshape(-1)
    stored = values[correct_slot]
    cosine_mix = float(
        F.cosine_similarity(mixed.float().unsqueeze(0), stored.float().unsqueeze(0)).item()
    )
    ident = mix_identity_record(mixed, stored)
    dominance_raw = occupied and raw_top1 == max_norm_slot
    dominance_candidate = occupied and selected == max_norm_slot and selected != correct_slot
    payload: dict[str, Any] = {
        "address_mode": address_mode,
        "tie_rule": TIE_RULE_LOWEST_INDEX,
        "l2_eps": eps,
        "softmax_temperature": temperature,
        "score_divisor_sqrt_hidden_dim": None,
        "query_norm": q_norm,
        "key_norms": key_norms,
        "occupancy": [float(occ[i].item()) for i in range(n)],
        "occupied_slots": occupied,
        "cosines": cosines,
        "raw_query_key_dots": raw_dot_list,
        "raw_dot_top1_slot": raw_top1,
        "max_key_norm_slot": max_norm_slot,
        "cosine_top1_slot": cosine_top1,
        "cosine_top2_slot": cosine_top2,
        "cosine_top1_top2_margin": cosine_margin,
        "selected_slot": selected,
        "top1_slot": selected,
        "top2_slot": top2_for_mode,
        "correct_slot": correct_slot,
        "correct_slot_rank": correct_rank,
        "correct_slot_cosine": correct_score_cosine,
        "correct_slot_score": correct_score_used,
        "top1_top2_margin": mode_margin,
        "alpha": [float(alpha_f[i].item()) for i in range(n)],
        "alpha_entropy": entropy,
        "mixed_v_norm": vector_l2(mixed),
        "correct_v_norm": vector_l2(stored),
        "cosine_mixed_v_correct_v": cosine_mix,
        "mix_identity": ident,
        "key_norm_dominance_on_raw_dot": bool(dominance_raw),
        "key_norm_dominance_on_candidate": bool(dominance_candidate),
        "predicted_id": predicted_id,
        "target_id": target_id,
        "logprob_target": logprob_target,
        "logprob_pred": logprob_pred,
    }
    if address_mode == ADDRESS_MODE_COSINE_SOFTMAX_V1:
        payload["used_scores"] = [float(used_scores[i].item()) for i in range(n)]
        payload["score_formula"] = "cosine(q, k_i) / 0.1; occupancy mask; softmax; no sqrt(d)"
    elif address_mode == ADDRESS_MODE_COSINE_TOP1_V1:
        payload["used_scores"] = [float(used_scores[i].item()) for i in range(n)]
        payload["score_formula"] = "cosine(q, k_i); occupancy mask; argmax; lowest-index ties"
        payload["selected_v_slot"] = selected
        payload["selected_v_norm"] = vector_l2(values[selected]) if selected >= 0 else 0.0
        payload["cosine_selected_v_correct_v"] = cosine_mix
        payload["selected_v_equals_correct_v"] = bool(ident["ok"] and selected == correct_slot)
    else:
        payload["score_formula"] = ADDRESS_MODE_RAW_DOT_SOFTMAX
    return payload


def key_norm_dominance_summary(dumps: list[dict[str, Any]]) -> dict[str, Any]:
    if not dumps:
        return {
            "n": 0,
            "raw_dot_selects_max_norm": None,
            "candidate_systematically_selects_max_norm": None,
            "key_norm_dominance_disappears": None,
        }
    raw_dom = all(bool(d["key_norm_dominance_on_raw_dot"]) for d in dumps)
    cand_sys = all(int(d["selected_slot"]) == int(d["max_key_norm_slot"]) for d in dumps)
    correct_always = all(int(d["selected_slot"]) == int(d["correct_slot"]) for d in dumps)
    disappears = (not cand_sys) or correct_always
    return {
        "n": len(dumps),
        "raw_dot_selects_max_norm": raw_dom,
        "candidate_systematically_selects_max_norm": cand_sys,
        "candidate_always_selects_correct": correct_always,
        "key_norm_dominance_disappears": bool(disappears),
        "max_key_norm_slot": dumps[0]["max_key_norm_slot"],
        "raw_dot_top1_slots": [d["raw_dot_top1_slot"] for d in dumps],
        "candidate_top1_slots": [d["selected_slot"] for d in dumps],
    }


def normalized_address_geometry(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    episodic: EpisodicState,
    spec: GeometrySpec,
    *,
    eps: float = L2_EPS_DEFAULT,
) -> dict[str, Any]:
    """L2-normalized cosine geometry for the candidate addresser.

    Does not replace or erase the historical raw KeyGeometry-v1 FAIL.
    """
    keys = episodic.keys.float()
    n = int(keys.shape[0])
    k_hat = keys / torch.linalg.vector_norm(keys, dim=-1, keepdim=True).clamp_min(eps)
    distinct: list[float] = []
    nearest_other: list[float] = []
    self_margins: list[float] = []
    pairwise: list[dict[str, Any]] = []
    for i in range(n):
        others: list[float] = []
        for j in range(n):
            if i == j:
                continue
            cos = float(torch.dot(k_hat[i], k_hat[j]).item())
            others.append(cos)
            if j > i:
                distinct.append(cos)
                pairwise.append({"i": i, "j": j, "cosine": cos})
        nearest = max(others) if others else float("nan")
        nearest_other.append(nearest)
        self_cos = float(torch.dot(k_hat[i], k_hat[i]).item())
        self_margins.append(self_cos - nearest)
    paraphrases: list[float] = []
    for binding in bindings:
        primary = encode_key(decoder, binding.cue_ids()).float()
        repeat = torch.tensor([[binding.cue_token, binding.cue_token]], dtype=torch.long)
        para = encode_key(decoder, repeat).float()
        p_hat = primary / torch.linalg.vector_norm(primary).clamp_min(eps)
        r_hat = para / torch.linalg.vector_norm(para).clamp_min(eps)
        paraphrases.append(float(torch.dot(p_hat, r_hat).item()))
    mean_distinct = float(sum(distinct) / len(distinct)) if distinct else 0.0
    mean_para = float(sum(paraphrases) / len(paraphrases)) if paraphrases else 0.0
    return {
        "kind": "normalized_address_geometry",
        "does_not_erase_historical_raw_keygeometry_fail": True,
        "p_sep_enabled": False,
        "tap": spec.tap,
        "paraphrase_mode": spec.paraphrase_mode,
        "n_keys": n,
        "mean_cosine_distinct": mean_distinct,
        "min_cosine_distinct": min(distinct) if distinct else None,
        "max_cosine_distinct": max(distinct) if distinct else None,
        "self_versus_nearest_other_margins": self_margins,
        "min_self_nearest_margin": min(self_margins) if self_margins else None,
        "mean_self_nearest_margin": (
            float(sum(self_margins) / len(self_margins)) if self_margins else None
        ),
        "nearest_other_cosines": nearest_other,
        "mean_cosine_paraphrase": mean_para,
        "paraphrase_cosines": paraphrases,
        "paraphrase_minus_distinct": mean_para - mean_distinct,
        "pairwise_cosine_distinct": distinct,
        "pairwise": pairwise,
        "historical_raw_keygeometry_fail_preserved": True,
    }
