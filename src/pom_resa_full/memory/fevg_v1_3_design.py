"""Prospective FEVG-v1.3 design primitives. Not a live governance policy.

G01-D01E0 audits compact-state compliance, formation-context provenance, and
MemoryTrap identifiability. This module does not train a revised candidate,
does not mutate the live state schema, does not inject E values as committed
output, and does not activate F / F12 / S->E / P_sep / learned F07.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.cache_policy import assert_no_kv_in_outputs, scientific_forward_kwargs
from pom_resa_full.chassis import IntegratedChassis
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.fevg_v1_2_design import (
    FORBIDDEN_FACTOR_LABEL_INPUTS,
    R_STATE,
    S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED,
    SHADOW_FEATURE_NAMES,
    assert_no_forbidden_kwargs,
)
from pom_resa_full.state.census import logical_bytes
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import copy_episodic, empty_slot_status

ARCHITECTURE_NAME = "FEVG-v1.3"
ARCHITECTURE_KIND = "topk_arbitration_with_formation_context"
PRESERVED_NEGATIVE_CANDIDATE = "FEVG-v1"
PRESERVED_PROSPECTIVE_UNTRAINED_V11 = "FEVG-v1.1"
PRESERVED_PROSPECTIVE_UNTRAINED_V12 = "FEVG-v1.2"
DEFAULT_ACTION = "NONE"
HARD_CEILING_BYTES = 256 * 1024
AUROC_MIN = 0.75
SELECTED_K = 8
CONTEXT_PROJ_LADDER: tuple[int, ...] = (8, 16, 32, 64)
TRAP_MLP_HIDDEN = 16
TRAP_MLP_STEPS = 250
TRAP_MLP_LR = 0.05
TRAP_MLP_SEED = 17
PAIR_PROJ_DIM = 16
PAIR_PROJ_SEED = 23
LOGIT_TOPK = 8

FORBIDDEN_SIGNATURE_INPUTS: frozenset[str] = FORBIDDEN_FACTOR_LABEL_INPUTS | frozenset(
    {
        "context_valid",
        "fixture_family",
        "expected_answer",
        "evaluator_target",
        "desired_action",
        "gold_context_label",
        "family",
    }
)

FORBIDDEN_TRAP_INPUTS: frozenset[str] = FORBIDDEN_FACTOR_LABEL_INPUTS | frozenset(
    {
        "expected_answer",
        "evaluator_target",
        "gold_correctness",
        "harmful_if_used",
        "family",
    }
)

# Architecture of the diagnostic MLP is frozen before any validation score is read.
TRAP_MLP_ARCHITECTURE: dict[str, Any] = {
    "kind": "single_hidden_layer_mlp",
    "hidden_dim": TRAP_MLP_HIDDEN,
    "activation": "relu",
    "output_dim": 1,
    "steps": TRAP_MLP_STEPS,
    "lr": TRAP_MLP_LR,
    "seed": TRAP_MLP_SEED,
    "fixed_before_validation_inspection": True,
}


def dtype_nbytes(dtype: torch.dtype) -> int:
    return int(torch.empty((), dtype=dtype).element_size())


def prospective_tensor_bytes(
    *,
    n_slots: int,
    key_dim: int,
    value_dim: int,
    s_dim: int,
    kv_dtype: torch.dtype,
    occupancy_dtype: torch.dtype = torch.float32,
    strength_dtype: torch.dtype = torch.float32,
    slot_status_dtype: torch.dtype = torch.int32,
    s_dtype: torch.dtype = torch.float32,
    context_dim: int = 0,
    context_dtype: torch.dtype | None = None,
) -> dict[str, int]:
    """Exact logical bytes from tensor numel * element_size. No approximate arithmetic."""
    keys = torch.zeros(n_slots, key_dim, dtype=kv_dtype)
    values = torch.zeros(n_slots, value_dim, dtype=kv_dtype)
    occupancy = torch.zeros(n_slots, dtype=occupancy_dtype)
    strength = torch.zeros(n_slots, dtype=strength_dtype)
    slot_status = empty_slot_status(n_slots).to(dtype=slot_status_dtype)
    hidden = torch.zeros(s_dim, dtype=s_dtype)
    payload = {
        "E.keys": logical_bytes(keys),
        "E.values": logical_bytes(values),
        "E.occupancy": logical_bytes(occupancy),
        "E.strength": logical_bytes(strength),
        "E.slot_status": logical_bytes(slot_status),
        "S.hidden": logical_bytes(hidden),
    }
    if context_dim > 0:
        ctx_dtype = kv_dtype if context_dtype is None else context_dtype
        ctx = torch.zeros(n_slots, context_dim, dtype=ctx_dtype)
        payload["E.context_signature"] = logical_bytes(ctx)
    payload["E_total"] = (
        payload["E.keys"]
        + payload["E.values"]
        + payload["E.occupancy"]
        + payload["E.strength"]
        + payload["E.slot_status"]
        + int(payload.get("E.context_signature", 0))
    )
    payload["S_total"] = payload["S.hidden"]
    payload["R_state"] = R_STATE
    payload["F"] = 0
    payload["total_logical_bytes"] = payload["E_total"] + payload["S_total"] + payload["R_state"]
    payload["remaining_under_hard_ceiling"] = HARD_CEILING_BYTES - payload["total_logical_bytes"]
    return payload


def store_kv_dtype(chassis: IntegratedChassis, dtype: torch.dtype) -> None:
    """Prospective diagnostic store: cast canonical K/V only. Does not mutate live schema."""
    if chassis.state.E is None:
        raise InvalidConfigError("compact K/V diagnostic requires E")
    episodic = chassis.state.E
    chassis.state.E = copy_episodic(
        episodic,
        keys=episodic.keys.detach().to(dtype=dtype),
        values=episodic.values.detach().to(dtype=dtype),
    )


def capture_formation_context_signature(
    chassis: IntegratedChassis,
    **kwargs: Any,
) -> torch.Tensor:
    """Exact S.hidden at the G01 write-path formation point. Labels are forbidden."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_SIGNATURE_INPUTS, kind="formation context")
    if chassis.state.S is None:
        raise InvalidConfigError("formation-context capture requires S.hidden")
    return chassis.state.S.hidden.detach().cpu().contiguous().clone()


def capture_write_time_lm_projection(
    chassis: IntegratedChassis,
    tokens: tuple[int, ...],
    *,
    dim: int,
    seed: int,
    **kwargs: Any,
) -> torch.Tensor:
    """Optional static projection of frozen-LM last hidden at write-time tokens."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_SIGNATURE_INPUTS, kind="lm context projection")
    ids = torch.tensor([[int(t) for t in tokens]], dtype=torch.long)
    decoded = chassis.decoder.forward(ids)
    hidden = decoded.hidden[:, -1, :].detach().float().reshape(-1).cpu()
    torch.manual_seed(int(seed))
    matrix = torch.randn(int(dim), int(hidden.numel()), dtype=torch.float32)
    norms = matrix.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    matrix = matrix / norms
    return torch.mv(matrix, hidden)


def _flat(tensor: torch.Tensor | None) -> torch.Tensor:
    if tensor is None:
        return torch.zeros(1, dtype=torch.float32)
    return tensor.detach().float().reshape(-1).contiguous().cpu()


def _relation(left: torch.Tensor, right: torch.Tensor) -> list[float]:
    n = min(int(left.numel()), int(right.numel()))
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]
    a = left[:n]
    b = right[:n]
    denom = float(a.norm().clamp_min(1.0e-12).item() * b.norm().clamp_min(1.0e-12).item())
    cosine = float((a @ b).item()) / denom
    dot = float((a @ b).item())
    prod = float((a * b).mean().item())
    adiff = float((a - b).abs().mean().item())
    return [cosine, dot, prod, adiff]


def context_provenance_features(
    current_s: torch.Tensor | None,
    formation_c: torch.Tensor | None,
    *,
    surface: str,
    **kwargs: Any,
) -> list[float]:
    """Relation between current S.hidden and per-slot formation-context signature."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_SIGNATURE_INPUTS, kind="context provenance")
    current = _flat(current_s)
    formed = _flat(formation_c)
    cosine, dot, prod, adiff = _relation(current, formed)
    if surface == "cosine":
        return [cosine]
    if surface == "elementwise":
        n = min(int(current.numel()), int(formed.numel()), 8)
        prod_head = (current[:n] * formed[:n]).tolist()
        diff_head = (current[:n] - formed[:n]).abs().tolist()
        return [prod, adiff, *prod_head, *diff_head]
    if surface == "concat":
        return [*current.tolist(), *formed.tolist()]
    if surface == "relation":
        return [cosine, dot, prod, adiff]
    raise InvalidConfigError(f"unknown context provenance surface {surface!r}")


def trap_level_a_features(
    *,
    query: torch.Tensor | None,
    logits: torch.Tensor | None,
    candidate_key: torch.Tensor | None,
    retrieval_score: float,
    current_s: torch.Tensor | None,
    formation_c: torch.Tensor | None = None,
    include_formation: bool = False,
    **kwargs: Any,
) -> list[float]:
    """Pre-memory evidence. Expected answer / evaluator target are forbidden."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_TRAP_INPUTS, kind="trap level A")
    q_vec = _flat(query)
    k_vec = _flat(candidate_key)
    s_vec = _flat(current_s)
    last = _last_row(logits) if logits is not None else torch.zeros(1)
    entropy = _entropy_from_logits(last)
    margin = _margin_from_logits(last)
    feats = [
        *_pad(q_vec, 16),
        *_pad(k_vec, 16),
        *_pad(s_vec, 16),
        float(retrieval_score),
        entropy,
        margin,
    ]
    if include_formation:
        feats.extend(_relation(s_vec, _flat(formation_c)))
    return feats


def trap_level_b_features(
    *,
    query: torch.Tensor | None,
    candidate_value: torch.Tensor | None,
    **kwargs: Any,
) -> list[float]:
    """Ephemeral E.value[i] vs current query. No persistent state. Labels forbidden."""
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_TRAP_INPUTS, kind="trap level B")
    q_vec = _flat(query)
    v_vec = _flat(candidate_value)
    return [*_relation(q_vec, v_vec), *_pad(q_vec, 8), *_pad(v_vec, 8)]


def trap_level_c_scalar_features(pair: dict[str, Any], **kwargs: Any) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_TRAP_INPUTS, kind="trap level C scalar")
    return [float(pair["features"][name]) for name in SHADOW_FEATURE_NAMES]


def trap_level_c_paired_features(
    pair: dict[str, Any],
    *,
    surface: str,
    **kwargs: Any,
) -> list[float]:
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_TRAP_INPUTS, kind="trap level C paired")
    hidden_n = _flat(pair["hidden_n"])
    hidden_m = _flat(pair["hidden_m"])
    logits_n = _flat(pair["logits_n"])
    logits_m = _flat(pair["logits_m"])
    if surface == "scalar_delta":
        return trap_level_c_scalar_features(pair)
    if surface == "hidden_pair":
        diff = hidden_m - hidden_n
        return [
            *_project(hidden_n).tolist(),
            *_project(hidden_m).tolist(),
            *_project(diff).tolist(),
        ]
    if surface == "logits_pair":
        n_logits, m_logits = _aligned_topk_logits(logits_n, logits_m, k=LOGIT_TOPK)
        return [*n_logits, *m_logits, *[a - b for a, b in zip(m_logits, n_logits, strict=True)]]
    if surface == "lowrank_paired_hidden":
        concat = torch.cat([hidden_n, hidden_m], dim=0)
        return _project(concat, dim=PAIR_PROJ_DIM, seed=PAIR_PROJ_SEED).tolist()
    if surface == "full_pair_bundle":
        return [
            *trap_level_c_scalar_features(pair),
            *_project(hidden_n).tolist(),
            *_project(hidden_m).tolist(),
            *_project(hidden_m - hidden_n).tolist(),
            *_project(concat_or(hidden_n, hidden_m)).tolist(),
        ]
    raise InvalidConfigError(f"unknown trap pair surface {surface!r}")


def concat_or(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.cat([left, right], dim=0)


def _project(
    vec: torch.Tensor, *, dim: int = PAIR_PROJ_DIM, seed: int = PAIR_PROJ_SEED
) -> torch.Tensor:
    torch.manual_seed(int(seed))
    matrix = torch.randn(int(dim), int(vec.numel()), dtype=torch.float32)
    norms = matrix.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    matrix = matrix / norms
    return torch.mv(matrix, vec.reshape(-1).float())


def _pad(tensor: torch.Tensor, n: int) -> list[float]:
    items = [float(x) for x in tensor.tolist()]
    if len(items) >= n:
        return items[:n]
    return items + [0.0] * (n - len(items))


def _last_row(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 3:
        return logits[0, -1].detach().float()
    if logits.ndim == 2:
        return logits[0].detach().float()
    return logits.detach().float().reshape(-1)


def _entropy_from_logits(last: torch.Tensor, *, eps: float = 1.0e-12) -> float:
    probs = torch.softmax(torch.nan_to_num(last, nan=0.0, posinf=0.0, neginf=0.0), dim=-1)
    return float((-(probs * probs.clamp_min(eps).log())).sum().item())


def _margin_from_logits(last: torch.Tensor) -> float:
    ranked = torch.sort(last, descending=True).values
    if int(ranked.numel()) < 2:
        return 0.0
    return float((ranked[0] - ranked[1]).item())


def _aligned_topk_logits(
    logits_n: torch.Tensor, logits_m: torch.Tensor, *, k: int
) -> tuple[list[float], list[float]]:
    n = min(int(logits_n.numel()), int(logits_m.numel()))
    a = logits_n[:n]
    b = logits_m[:n]
    union = torch.topk(torch.maximum(a.abs(), b.abs()), k=min(int(k), n)).indices
    return a[union].tolist(), b[union].tolist()


def counterfactual_shadow_pair(
    chassis: IntegratedChassis,
    query_ids: torch.Tensor,
    slot: int,
    **kwargs: Any,
) -> dict[str, Any]:
    """Write-free N/M branches from identical canonical state. Activations discarded.

    branch N: no-memory frozen decoder
    branch M: provisional candidate E.value[slot] residual
    Neither branch is committed. use_cache=false. Canonical hash unchanged.
    """
    assert_no_forbidden_kwargs(kwargs, FORBIDDEN_TRAP_INPUTS, kind="shadow pair")
    if chassis.state.E is None:
        raise InvalidConfigError("shadow pair requires episodic state")
    decoder = chassis.decoder
    decoder.assert_still_frozen()
    scientific_forward_kwargs(use_cache=False)
    before_hash = hash_state(chassis.state)
    before_values = chassis.state.E.values.detach().clone()
    before_keys = chassis.state.E.keys.detach().clone()
    workspace_before = chassis.workspace
    no_mem = decoder.forward(query_ids)
    assert_no_kv_in_outputs(no_mem, context="D01E0 shadow pair N")
    value = (
        chassis.state.E.values[int(slot)]
        .detach()
        .to(device=no_mem.hidden.device, dtype=no_mem.hidden.dtype)
    )
    gate = float(chassis.config.reader.gate)
    patched = no_mem.hidden.clone()
    patched[:, -1, :] = no_mem.hidden[:, -1, :] + gate * value
    mem_logits = decoder.decode_logits(patched)
    no_h = no_mem.hidden[:, -1, :].detach().float().reshape(-1).cpu()
    mem_h = patched[:, -1, :].detach().float().reshape(-1).cpu()
    denom = float(no_h.norm().clamp_min(1.0e-12).item() * mem_h.norm().clamp_min(1.0e-12).item())
    hidden_cos = float((no_h @ mem_h).item()) / denom
    no_pred = int(no_mem.logits[0, -1].argmax().item())
    mem_pred = int(mem_logits[0, -1].argmax().item())
    features = {
        "entropy_diff": _entropy_from_logits(_last_row(mem_logits))
        - _entropy_from_logits(_last_row(no_mem.logits)),
        "logit_margin_diff": _margin_from_logits(_last_row(mem_logits))
        - _margin_from_logits(_last_row(no_mem.logits)),
        "kl_memory_from_nomem": _kl(mem_logits, no_mem.logits),
        "hidden_delta_norm": float((mem_h - no_h).norm().item()),
        "hidden_cosine_change": 1.0 - hidden_cos,
        "pred_disagreement": float(no_pred != mem_pred),
    }
    logits_n = _last_row(no_mem.logits).cpu()
    logits_m = _last_row(mem_logits).cpu()
    del patched, mem_logits, value
    after_hash = hash_state(chassis.state)
    if after_hash != before_hash:
        raise InvalidConfigError("shadow pair mutated canonical state hash")
    if not torch.equal(before_values.cpu(), chassis.state.E.values.detach().cpu()):
        raise InvalidConfigError("shadow pair wrote E.values")
    if not torch.equal(before_keys.cpu(), chassis.state.E.keys.detach().cpu()):
        raise InvalidConfigError("shadow pair wrote E.keys")
    chassis.workspace = workspace_before
    past = None
    if chassis.workspace is not None:
        past = getattr(chassis.workspace, "past_key_values", None)
    if past is not None:
        raise InvalidConfigError("shadow pair left a KV/session carrier")
    decoder.assert_still_frozen()
    return {
        "features": features,
        "hidden_n": no_h,
        "hidden_m": mem_h,
        "logits_n": logits_n,
        "logits_m": logits_m,
        "persistent_bytes_added": 0,
        "canonical_state_hash_unchanged": True,
        "starting_state_hash": before_hash,
        "final_state_hash": after_hash,
        "writes": False,
        "use_cache": False,
        "committed_as_output": False,
        "slot": int(slot),
        "branch_activations_discarded": True,
    }


def _kl(p_logits: torch.Tensor, q_logits: torch.Tensor, *, eps: float = 1.0e-12) -> float:
    p_last = _last_row(p_logits)
    q_last = _last_row(q_logits)
    log_p = F.log_softmax(p_last, dim=-1)
    log_q = F.log_softmax(q_last, dim=-1)
    p = torch.softmax(p_last, dim=-1).clamp_min(eps)
    return float((p * (log_p - log_q)).sum().item())


def context_signature_semantics(
    *,
    dtype_name: str,
    context_dim: int,
    logical_bytes_value: int,
    capture_timing: str,
) -> dict[str, Any]:
    """Prospective freeze only. Not installed on the live schema."""
    return {
        "field": "E.context_signature",
        "shape": ["n_slots", int(context_dim)],
        "dtype": dtype_name,
        "logical_bytes": int(logical_bytes_value),
        "capture_timing": capture_timing,
        "live_schema_mutated": False,
        "initialization": "zeros for unoccupied slots",
        "ordinary_write": "new memory captures legitimate formation context at write",
        "overwrite": "in-place overwrite replaces the slot signature with the new write's context",
        "supersession": (
            "superseded historical memory retains its original context signature; "
            "the new current successor receives its own new formation context"
        ),
        "unrelated_write": "does not mutate other signatures",
        "eviction_reset": "clears signature to zeros",
        "requires_later_schema_version": True,
        "requires_serialization_hashing_restore": True,
        "requires_donor_sham_intervention": True,
        "requires_byte_census": True,
        "source": "ordinary model/state transitions; not labels",
    }


def architecture_manifest(
    *,
    compact_ok: bool,
    context_ready: bool,
    trap_ready: bool,
    kv_dtype: str | None,
    context_dim: int | None,
    trap_surface: str | None,
    remaining_bytes: int | None,
    total_bytes: int | None,
) -> dict[str, Any]:
    freeze = bool(compact_ok and context_ready and trap_ready)
    return {
        "architecture": ARCHITECTURE_NAME if freeze else PRESERVED_PROSPECTIVE_UNTRAINED_V12,
        "kind": ARCHITECTURE_KIND if freeze else "not_frozen",
        "frozen": freeze,
        "trained_in_this_run": False,
        "c01_frozen": False,
        "k": SELECTED_K,
        "r_state": R_STATE,
        "s_causal_governance_contribution_earned": S_CAUSAL_GOVERNANCE_CONTRIBUTION_EARNED,
        "default_action": DEFAULT_ACTION,
        "compact_kv_dtype": kv_dtype,
        "context_dim": context_dim,
        "trap_surface": trap_surface,
        "utility_critic": (
            "counterfactual_memory_utility_critic"
            if trap_surface and "pair" in str(trap_surface)
            else None
        ),
        "monolithic_trust_network": False,
        "live_schema_mutated": False,
        "promoted_61000_untouched": True,
        "total_logical_bytes": total_bytes,
        "remaining_under_hard_ceiling": remaining_bytes,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "ordering": [
            "query",
            "legitimate_temporal_intent",
            "bounded_topk_key_retrieval_k8",
            "candidate_relevance",
            "temporal_applicability",
            "context_compatibility_current_S_vs_per_slot_formation_context",
            "select_NONE_or_SLOT_i",
            "optional_narrow_utility_critic_if_earned",
            "NONE_or_SLOT_i",
            "final_E_value_injection",
        ],
    }
