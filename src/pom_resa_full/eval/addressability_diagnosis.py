"""F02-D02 development-only O1 semantics and addressability autopsy."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.memory_interface import MemoryInterface, MemoryReadResult
from pom_resa_full.backbone.read_interfaces import content_addressed_mix, occupied_indices
from pom_resa_full.config import ReaderSpec
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.governance import GovernanceDecision
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState
from pom_resa_full.telemetry.traces import ReadTrace

# Sealed in DR-2026-08-29-RESA-FULL-003 before this module executed any Qwen sweep.
MIX_EQ_V_MAX_ABS = 1.0e-3
MIX_EQ_V_REL_L2 = 1.0e-5
SIMILARITY_FORMULA = (
    "score_i = (query · key_i) / (sqrt(hidden_dim) * softmax_temperature); "
    "unoccupied slots filled with dtype.min; alpha = softmax(score); "
    "retrieved = alpha @ V"
)
PROTECTED_ARTIFACT_DIRS = frozenset({"F02", "F02_qwen06b", "F02_diag_qwen_injection_001"})
BYPASS_VARIANT = "correct_slot_bypass_diagnostic"


def _f32(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().reshape(-1)


def vector_l2(tensor: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(_f32(tensor)).item())


def mix_identity_record(
    retrieved: torch.Tensor,
    stored: torch.Tensor,
    *,
    max_abs_tol: float = MIX_EQ_V_MAX_ABS,
    rel_l2_tol: float = MIX_EQ_V_REL_L2,
) -> dict[str, Any]:
    diff = _f32(retrieved) - _f32(stored)
    max_abs = float(diff.abs().max().item())
    l2 = float(torch.linalg.vector_norm(diff).item())
    stored_l2 = vector_l2(stored)
    rel = l2 / (stored_l2 + 1.0e-12)
    return {
        "max_abs_diff": max_abs,
        "l2_diff": l2,
        "rel_l2": rel,
        "stored_l2": stored_l2,
        "mixed_l2": vector_l2(retrieved),
        "max_abs_tol": max_abs_tol,
        "rel_l2_tol": rel_l2_tol,
        "ok": bool(max_abs <= max_abs_tol and rel <= rel_l2_tol),
    }


def gated_residual_read_dump(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    temperature: float,
    correct_slot: int,
) -> dict[str, Any]:
    """Record the exact gated_residual mix scores; do not infer alpha."""
    q = query.reshape(1, -1)
    keys = episodic.keys.to(device=q.device, dtype=q.dtype)
    values = episodic.values.to(device=q.device, dtype=q.dtype)
    occ = episodic.occupancy.to(device=q.device)
    dim = int(q.shape[-1])
    divisor = math.sqrt(dim) * temperature
    raw_dots = (q @ keys.transpose(0, 1)).reshape(-1)
    used_scores = raw_dots / divisor
    mask = occ <= 0
    masked = used_scores.masked_fill(mask, torch.finfo(used_scores.dtype).min)
    alpha = torch.softmax(masked.unsqueeze(0), dim=-1).reshape(-1)
    retrieved, alpha_mix, occupied = content_addressed_mix(q, episodic, temperature=temperature)
    alpha_match = bool(torch.allclose(alpha, alpha_mix.reshape(-1), atol=1.0e-5, rtol=1.0e-5))
    n = int(alpha.numel())
    alpha_f = alpha.float()
    entropy = float((-(alpha_f * torch.log(alpha_f.clamp_min(1.0e-12))).sum()).item())
    correct_alpha = float(alpha_f[correct_slot].item())
    order = torch.argsort(alpha_f, descending=True)
    rank = int((order == correct_slot).nonzero(as_tuple=False)[0].item()) + 1
    top1 = int(order[0].item())
    top2 = int(order[1].item()) if n > 1 else top1
    score_f = used_scores.float()
    margin = float((score_f[top1] - score_f[top2]).item()) if n > 1 else 0.0
    stored = values[correct_slot]
    mixed = retrieved.reshape(-1)
    cosine = float(
        F.cosine_similarity(mixed.float().unsqueeze(0), stored.float().unsqueeze(0)).item()
    )
    return {
        "similarity_formula": SIMILARITY_FORMULA,
        "hidden_dim": dim,
        "softmax_temperature": temperature,
        "score_divisor": divisor,
        "query_norm": vector_l2(q),
        "key_norms": [vector_l2(keys[i]) for i in range(n)],
        "occupancy": [float(occ[i].item()) for i in range(n)],
        "occupied_slots": occupied,
        "raw_query_key_dots": [float(raw_dots[i].float().item()) for i in range(n)],
        "used_scores": [float(used_scores[i].float().item()) for i in range(n)],
        "masked_scores": [float(masked[i].float().item()) for i in range(n)],
        "alpha": [float(alpha_f[i].item()) for i in range(n)],
        "alpha_matches_content_addressed_mix": alpha_match,
        "alpha_entropy": entropy,
        "correct_slot": correct_slot,
        "correct_slot_alpha": correct_alpha,
        "correct_slot_rank": rank,
        "top1_slot": top1,
        "top2_slot": top2,
        "top1_minus_top2_score_margin": margin,
        "mixed_v_norm": vector_l2(mixed),
        "correct_v_norm": vector_l2(stored),
        "cosine_mixed_v_correct_v": cosine,
        "mix_identity": mix_identity_record(mixed, stored),
    }


class CorrectSlotBypassInterface(MemoryInterface):
    """Diagnostic-only: inject the control-plane slot V via gated-residual add.

    Not a candidate reader. Must not be registered in build_memory_interface.
    """

    variant = BYPASS_VARIANT
    name = BYPASS_VARIANT

    def __init__(self, spec: ReaderSpec, slot_by_cue: dict[int, int]) -> None:
        self.spec = spec
        self.slot_by_cue = dict(slot_by_cue)

    def is_noop(self) -> bool:
        return False

    def read(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        decision: GovernanceDecision,
        *,
        decoder: object | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> MemoryReadResult:
        _ = decoder
        if (
            decision.source == "NONE"
            or decision.injection_strength == 0.0
            or state.E is None
            or input_ids is None
        ):
            return MemoryReadResult(hidden=hidden, injected=False, source="NONE")
        cue = int(input_ids[0, -1].item())
        if cue not in self.slot_by_cue:
            raise InvalidConfigError(f"bypass has no slot for cue token {cue}")
        slot = self.slot_by_cue[cue]
        occ = occupied_indices(state.E)
        if slot not in occ:
            raise InvalidConfigError(f"bypass slot {slot} is not occupied")
        query = hidden[:, -1, :]
        stored = state.E.values[slot].to(device=query.device, dtype=query.dtype)
        retrieved = stored.unsqueeze(0)
        injected_hidden = hidden.clone()
        injected_hidden[:, -1, :] = query + self.spec.gate * decision.injection_strength * retrieved
        n_slots = int(state.E.occupancy.numel())
        alpha = torch.zeros(1, n_slots, device=query.device, dtype=query.dtype)
        alpha[0, slot] = 1.0
        return MemoryReadResult(
            hidden=injected_hidden,
            injected=True,
            source="E",
            trace=ReadTrace(
                candidate_slots=occ,
                candidate_sources=["E"],
                content_similarity=1.0,
                context_score=None,
                trust_score=decision.trust,
                null_score=0.0,
                selected_source="E",
                selected_slots=[slot],
                injection_strength=decision.injection_strength,
                injection_layer=self.spec.injection_layer,
                interface=self.variant,
            ),
        )
