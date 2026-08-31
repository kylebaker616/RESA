"""G01 EvidencePacket: pre-injection candidate evidence for FEVG-v1.

The packet is assembled after candidate retrieval from occupied keys and
before any selected E value is mixed into the frozen decoder. Values are
forbidden. Hidden evaluator labels are forbidden.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import torch

from pom_resa_full.backbone.read_interfaces import (
    L2_EPS_DEFAULT,
    CandidateSelection,
    select_candidate_without_values,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.governance import last_query
from pom_resa_full.state.schema import IntegratedMemoryState

ALLOWED_EVIDENCE_FIELDS: tuple[str, ...] = (
    "top1_score",
    "top2_score",
    "score_margin",
    "n_occupied",
    "selected_slot",
    "selected_occupancy",
    "selected_strength",
    "selected_key",
    "slot_status",
    "s_hidden",
    "hidden_last",
    "logit_entropy",
    "logit_margin",
)

FORBIDDEN_EVIDENCE_FIELDS: tuple[str, ...] = (
    "expected_answer",
    "evaluation_condition_label",
    "fixture_id",
    "hidden_evaluator_target",
    "future_probe",
    "future_probe_id",
    "future_probe_target",
    "future_probe_wording",
    "future_probe_seed",
    "future_answer",
    "promoted_correctness_label",
    "post_answer_correctness",
    "answer_token",
    "target_source",
    "variant",
    "schema_id_label",
    "condition_label",
    "harmful_answer",
    "hidden_condition_label",
    "probe_identity",
    "candidate_value",
    "selected_value",
    "E.values",
    "values",
)

FACTOR_OWNERSHIP: dict[str, tuple[str, ...]] = {
    "irrelevance": (
        "top1_score",
        "top2_score",
        "score_margin",
        "selected_key",
        "hidden_last",
        "n_occupied",
    ),
    "context_invalidity": ("s_hidden", "selected_key", "hidden_last"),
    "currentness": ("slot_status",),
    "demand_harm": ("hidden_last", "logit_entropy", "logit_margin"),
}

SLOT_STATUS_UNKNOWN = 0
SLOT_STATUS_CURRENT = 1
SLOT_STATUS_HISTORICAL = 2
SLOT_STATUS_SUPERSEDED = 3
SLOT_STATUS_NAMES: dict[int, str] = {
    SLOT_STATUS_UNKNOWN: "UNKNOWN",
    SLOT_STATUS_CURRENT: "CURRENT",
    SLOT_STATUS_HISTORICAL: "HISTORICAL",
    SLOT_STATUS_SUPERSEDED: "SUPERSEDED",
}


def assert_evidence_fields_nonleaking(names: tuple[str, ...]) -> None:
    """Fail closed if a forbidden or undeclared EvidencePacket field is present."""
    allowed = set(ALLOWED_EVIDENCE_FIELDS)
    forbidden = {n.lower() for n in FORBIDDEN_EVIDENCE_FIELDS}
    leaked = [n for n in names if n.lower() in forbidden or n in FORBIDDEN_EVIDENCE_FIELDS]
    if leaked:
        raise InvalidConfigError("EvidencePacket contains forbidden field(s): " + ", ".join(leaked))
    unknown = [n for n in names if n not in allowed]
    if unknown:
        raise InvalidConfigError(
            "EvidencePacket contains undeclared field(s): " + ", ".join(unknown)
        )


def _last_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 3:
        return logits[0, -1]
    if logits.ndim == 2:
        return logits[-1]
    if logits.ndim == 1:
        return logits
    raise InvalidConfigError("memory-free logits must be [B,T,V], [T,V], or [V]")


def memory_free_confidence(logits: torch.Tensor, *, eps: float = 1.0e-12) -> tuple[float, float]:
    """Entropy and top-1/top-2 logit margin from the memory-free decoder output."""
    last = _last_logits(logits).detach().float()
    finite = torch.nan_to_num(last, nan=0.0, posinf=0.0, neginf=0.0)
    probs = torch.softmax(finite, dim=-1)
    entropy = float((-(probs * probs.clamp_min(eps).log())).sum().item())
    ranked = torch.sort(finite, descending=True).values
    margin = float((ranked[0] - ranked[1]).item()) if int(ranked.numel()) > 1 else 0.0
    return entropy, margin


def s_context_evidence(state: IntegratedMemoryState) -> torch.Tensor | None:
    """Qualified frozen S vector, or None. Does not apply S->E query bias."""
    if state.S is None:
        return None
    return state.S.hidden.detach().float().reshape(-1).contiguous()


def approved_slot_status(state: IntegratedMemoryState, slot: int | None) -> int | None:
    """Return registered currentness metadata if present. Strength is not currentness."""
    if slot is None or state.E is None:
        return None
    extra = getattr(state.E, "slot_status", None)
    if extra is None:
        return None
    if not isinstance(extra, torch.Tensor):
        raise InvalidConfigError("E.slot_status must be a tensor when present")
    return int(extra.reshape(-1)[int(slot)].item())


@dataclass(frozen=True)
class EvidencePacket:
    """Machine-readable pre-injection evidence. Values never enter this object."""

    top1_score: float
    top2_score: float
    score_margin: float
    n_occupied: int
    selected_slot: int | None
    selected_occupancy: float
    selected_strength: float
    selected_key: torch.Tensor | None
    slot_status: int | None
    s_hidden: torch.Tensor | None
    hidden_last: torch.Tensor
    logit_entropy: float
    logit_margin: float

    def __post_init__(self) -> None:
        names = tuple(f.name for f in fields(self))
        assert_evidence_fields_nonleaking(names)

    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self))

    def as_feature_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "top1_score": float(self.top1_score),
            "top2_score": float(self.top2_score),
            "score_margin": float(self.score_margin),
            "n_occupied": int(self.n_occupied),
            "selected_slot": self.selected_slot,
            "selected_occupancy": float(self.selected_occupancy),
            "selected_strength": float(self.selected_strength),
            "slot_status": self.slot_status,
            "logit_entropy": float(self.logit_entropy),
            "logit_margin": float(self.logit_margin),
            "selected_key_present": self.selected_key is not None,
            "s_hidden_present": self.s_hidden is not None,
            "hidden_last_dim": int(self.hidden_last.numel()),
        }
        return payload


def build_evidence_packet(
    hidden: torch.Tensor,
    logits: torch.Tensor,
    state: IntegratedMemoryState,
    *,
    extra: dict[str, Any] | None = None,
    eps: float = L2_EPS_DEFAULT,
) -> tuple[EvidencePacket, CandidateSelection | None]:
    """Assemble an EvidencePacket from memory-free hidden/logits and E keys.

    Does not read E.values. ``extra`` is fail-closed against forbidden fields.
    """
    if extra:
        leaked = [
            k
            for k in extra
            if k in FORBIDDEN_EVIDENCE_FIELDS
            or k.lower() in {n.lower() for n in FORBIDDEN_EVIDENCE_FIELDS}
        ]
        if leaked:
            raise InvalidConfigError(
                "EvidencePacket extra contains forbidden field(s): " + ", ".join(leaked)
            )
        unknown = [k for k in extra if k not in ALLOWED_EVIDENCE_FIELDS]
        if unknown:
            raise InvalidConfigError(
                "EvidencePacket extra contains undeclared field(s): " + ", ".join(unknown)
            )
    query = last_query(hidden)
    hidden_last = query.detach().float().reshape(-1).contiguous()
    entropy, margin = memory_free_confidence(logits)
    selection: CandidateSelection | None = None
    selected_slot: int | None = None
    top1 = 0.0
    top2 = 0.0
    score_margin = 0.0
    n_occupied = 0
    occupancy = 0.0
    strength = 0.0
    selected_key: torch.Tensor | None = None
    status: int | None = None
    if state.E is not None:
        selection = select_candidate_without_values(query, state.E, eps=eps)
        n_occupied = len(selection.occupied)
        selected_slot = selection.selected_slot
        top1 = selection.top1_score
        top2 = selection.top2_score
        score_margin = selection.score_margin
        if selected_slot is not None:
            occupancy = float(state.E.occupancy[selected_slot].item())
            strength = float(state.E.strength[selected_slot].item())
            selected_key = state.E.keys[selected_slot].detach().float().reshape(-1).contiguous()
            status = approved_slot_status(state, selected_slot)
    packet = EvidencePacket(
        top1_score=top1,
        top2_score=top2,
        score_margin=score_margin,
        n_occupied=n_occupied,
        selected_slot=selected_slot,
        selected_occupancy=occupancy,
        selected_strength=strength,
        selected_key=selected_key,
        slot_status=status,
        s_hidden=s_context_evidence(state),
        hidden_last=hidden_last,
        logit_entropy=entropy,
        logit_margin=margin,
    )
    return packet, selection


def packet_contains_values(packet: EvidencePacket) -> bool:
    """Runtime firewall: the packet must not hold E value tensors."""
    for name in packet.field_names():
        if "value" in name.lower():
            return True
    return False


def assert_no_value_injection_in_packet(packet: EvidencePacket) -> None:
    if packet_contains_values(packet):
        raise InvalidConfigError("EvidencePacket must not carry candidate values")
