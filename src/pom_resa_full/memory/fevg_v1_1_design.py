"""Prospective FEVG-v1.1 design primitives. Not a live governance policy.

D01C freezes query-conditioned currentness, an ephemeral query temporal-intent
signal, and an optional detached value summary for GOVERNANCE inspection only.

This module does not train FEVG-v1.1, does not inject E values into the frozen
decoder, does not activate F / F12 / S->E addressing / P_sep, and does not
replace the D01B FEVG-v1 negative DEV candidate.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.evidence import EvidencePacket, assert_no_value_injection_in_packet
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_NAMES,
    SLOT_STATUS_SUPERSEDED,
    IntegratedMemoryState,
)

ARCHITECTURE_NAME = "FEVG-v1.1"
ARCHITECTURE_KIND = "factorized_evidence_veto"
PRESERVED_NEGATIVE_CANDIDATE = "FEVG-v1"
DEFAULT_ACTION = "USE_E"
R_STATE = 0

TemporalIntent = Literal["CURRENT", "HISTORICAL", "UNSPECIFIED"]
CurrentnessRelation = Literal[
    "eligible",
    "veto",
    "no_automatic_stale_veto",
    "potentially_eligible",
    "do_not_assume_historical_correctness",
    "conservative_null",
]

INTENT_CURRENT: TemporalIntent = "CURRENT"
INTENT_HISTORICAL: TemporalIntent = "HISTORICAL"
INTENT_UNSPECIFIED: TemporalIntent = "UNSPECIFIED"
INTENT_CODES: tuple[TemporalIntent, ...] = (
    INTENT_CURRENT,
    INTENT_HISTORICAL,
    INTENT_UNSPECIFIED,
)

SLOT_NAME_BY_CODE: dict[int, str] = dict(SLOT_STATUS_NAMES)

VALUE_SUMMARY_PROJ_DIM = 8
VALUE_SUMMARY_SEED = 20260831
VALUE_SUMMARY_IS_TRAJECTORY_STATE = False
VALUE_SUMMARY_INJECTS_INTO_DECODER = False


def slot_status_name(code: int | None) -> str:
    if code is None:
        return "ABSENT"
    return SLOT_NAME_BY_CODE.get(int(code), f"UNKNOWN_CODE_{code}")


def currentness_relation(
    slot_status: int | str | None,
    query_temporal_intent: TemporalIntent,
) -> CurrentnessRelation:
    """Query-conditioned currentness. HISTORICAL is not globally NONE.

    Frozen D01C semantics. Gold fixture labels are not inputs.
    """
    if query_temporal_intent not in INTENT_CODES:
        raise InvalidConfigError(f"unknown query temporal intent {query_temporal_intent!r}")
    if isinstance(slot_status, str):
        name = slot_status
    else:
        name = slot_status_name(slot_status)
    if query_temporal_intent == INTENT_CURRENT:
        if name == "CURRENT":
            return "eligible"
        if name in {"HISTORICAL", "SUPERSEDED"}:
            return "veto"
        return "no_automatic_stale_veto"
    if query_temporal_intent == INTENT_HISTORICAL:
        if name == "HISTORICAL":
            return "eligible"
        if name == "SUPERSEDED":
            return "potentially_eligible"
        if name == "CURRENT":
            return "do_not_assume_historical_correctness"
        return "conservative_null"
    if name == "CURRENT":
        return "eligible"
    if name == "UNKNOWN" or name == "ABSENT":
        return "no_automatic_stale_veto"
    return "conservative_null"


def currentness_veto_v1_1(
    slot_status: int | str | None,
    query_temporal_intent: TemporalIntent,
) -> bool:
    """Hard currentness veto only when the frozen relation is ``veto``.

    ``potentially_eligible``, ``conservative_null``, and
    ``do_not_assume_historical_correctness`` do not themselves emit NONE.
    They are not equivalent to a global HISTORICAL->NONE rule.
    """
    return currentness_relation(slot_status, query_temporal_intent) == "veto"


def historical_is_globally_none() -> bool:
    return False


def assert_structural_currentness_marks(
    *,
    high_strength_superseded: tuple[float, int],
    low_strength_current: tuple[float, int],
) -> None:
    """Strength is not currentness. Structural slot_status marks remain."""
    strength_s, status_s = high_strength_superseded
    strength_c, status_c = low_strength_current
    if float(strength_s) <= float(strength_c):
        raise InvalidConfigError("high-strength SUPERSEDED control is not stronger than CURRENT")
    if int(status_s) != SLOT_STATUS_SUPERSEDED:
        raise InvalidConfigError("high-strength SUPERSEDED must remain structurally SUPERSEDED")
    if int(status_c) != SLOT_STATUS_CURRENT:
        raise InvalidConfigError("low-strength CURRENT must remain structurally CURRENT")


def temporal_intent_from_query_hidden(
    hidden_last: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    min_confidence: float = 0.6,
) -> TemporalIntent:
    """Ephemeral query-only intent. Not trajectory state. Not gold labels.

    If no calibrated weights are supplied, or confidence is below the
    registered threshold, return UNSPECIFIED rather than fabricating certainty.
    """
    if weights is None or bias is None:
        return INTENT_UNSPECIFIED
    vec = hidden_last.detach().float().reshape(-1)
    w = weights.detach().float()
    if int(vec.numel()) != int(w.shape[1]):
        n = min(int(vec.numel()), int(w.shape[1]))
        padded = torch.zeros(int(w.shape[1]), dtype=torch.float32, device=w.device)
        padded[:n] = vec[:n].to(device=w.device)
        vec = padded
    logits = w @ vec.to(device=w.device) + bias.detach().float().reshape(-1)
    probs = torch.softmax(logits, dim=0)
    conf, idx = float(probs.max().item()), int(probs.argmax().item())
    if conf < float(min_confidence):
        return INTENT_UNSPECIFIED
    return INTENT_CODES[idx]


def static_value_projection(value_dim: int, *, proj_dim: int = VALUE_SUMMARY_PROJ_DIM) -> nn.Linear:
    """Bounded static W_v. Not trained in D01C. Not a decoder injection map."""
    layer = nn.Linear(int(value_dim), int(proj_dim), bias=False)
    torch.manual_seed(VALUE_SUMMARY_SEED)
    nn.init.orthogonal_(layer.weight)
    with torch.no_grad():
        norms = layer.weight.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
        layer.weight.div_(norms)
    layer.requires_grad_(False)
    return layer


def detached_value_summary(
    value: torch.Tensor,
    projection: nn.Linear,
) -> torch.Tensor:
    """v_summary = W_v * stop_gradient(E.value[i]). Ephemeral. Not decoder input."""
    flat = value.detach().float().reshape(-1)
    weight = projection.weight.detach()
    dim = int(weight.shape[1])
    if int(flat.numel()) != dim:
        padded = torch.zeros(dim, dtype=torch.float32, device=weight.device)
        n = min(int(flat.numel()), dim)
        padded[:n] = flat[:n].to(device=weight.device)
        flat = padded
    summary = torch.mv(weight, flat.to(device=weight.device))
    return torch.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0)


def selected_value_from_state(
    state: IntegratedMemoryState, slot: int | None
) -> torch.Tensor | None:
    """Read the selected candidate value from canonical E. Does not inject."""
    if slot is None or state.E is None:
        return None
    return state.E.values[int(slot)].detach().float().reshape(-1).contiguous()


def assert_value_summary_does_not_enter_packet(packet: EvidencePacket) -> None:
    assert_no_value_injection_in_packet(packet)
    names = " ".join(packet.field_names()).lower()
    if "value" in names or "v_summary" in names:
        raise InvalidConfigError("EvidencePacket must not carry value or v_summary")


def assert_value_not_injected_into_decoder(
    hidden_before: torch.Tensor, hidden_after: torch.Tensor
) -> None:
    if not torch.equal(hidden_before.detach().cpu(), hidden_after.detach().cpu()):
        raise InvalidConfigError("value-summary experiment mutated decoder hidden")
