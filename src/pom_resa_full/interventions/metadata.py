"""Currentness-metadata interventions: K/V and S stay fixed; only slot_status moves."""

from __future__ import annotations

import torch

from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_SUPERSEDED,
    SLOT_STATUS_UNKNOWN,
    IntegratedMemoryState,
    copy_episodic,
    empty_slot_status,
    replace_component,
)


def _require_live_status(state: IntegratedMemoryState, *, role: str) -> torch.Tensor:
    if state.E is None or state.E.slot_status is None:
        raise CanonicalStateError(f"{role} requires live E.slot_status")
    return state.E.slot_status


def _replace_status(
    state: IntegratedMemoryState,
    status: torch.Tensor,
    *,
    intervention_id: str,
    extra_meta: dict[str, str] | None = None,
) -> IntegratedMemoryState:
    if state.E is None:
        raise CanonicalStateError("metadata intervention requires E")
    parent = hash_state(state)
    new_e = copy_episodic(state.E, slot_status=status.to(dtype=torch.int32))
    meta = {**state.metadata, "intervention_id": intervention_id}
    if extra_meta:
        meta.update(extra_meta)
    swapped = replace_component(state, E=new_e, metadata=meta)
    return swapped.with_parent(parent, increment=True)


def neutralize_metadata(
    state: IntegratedMemoryState, *, intervention_id: str = "metadata-neutralize"
) -> IntegratedMemoryState:
    """Zero slot_status to UNKNOWN. Keys, values, occupancy, strength, and S stay."""
    status = _require_live_status(state, role="metadata neutralize")
    return _replace_status(
        state,
        empty_slot_status(int(status.shape[0])),
        intervention_id=intervention_id,
    )


def apply_metadata_donor(
    recipient: IntegratedMemoryState,
    donor: IntegratedMemoryState,
    *,
    intervention_id: str = "metadata-donor:valid",
) -> IntegratedMemoryState:
    """Copy donor slot_status onto recipient. Recipient K/V/S and occupancy/strength stay."""
    _require_live_status(recipient, role="metadata recipient")
    donor_status = _require_live_status(donor, role="metadata donor")
    if recipient.E is None or donor.E is None:
        raise CanonicalStateError("metadata donor requires E on recipient and donor")
    if int(donor_status.shape[0]) != int(recipient.E.keys.shape[0]):
        raise CanonicalStateError("metadata donor/recipient slot counts differ")
    return _replace_status(
        recipient,
        donor_status.detach().clone(),
        intervention_id=intervention_id,
        extra_meta={"donor_hash": hash_state(donor)},
    )


def sham_metadata_donor(
    state: IntegratedMemoryState,
    *,
    sham_pair_id: str,
    intervention_id: str | None = None,
) -> IntegratedMemoryState:
    """Matched sham: byte-identical slot_status, tagged as a sham metadata intervention."""
    status = _require_live_status(state, role="sham metadata")
    return _replace_status(
        state,
        status.detach().clone(),
        intervention_id=intervention_id or f"metadata-sham:{sham_pair_id}",
        extra_meta={"sham_pair_id": sham_pair_id},
    )


def wrong_valid_metadata_donor(
    recipient: IntegratedMemoryState,
    *,
    intervention_id: str = "metadata-donor:wrong-valid",
) -> IntegratedMemoryState:
    """Valid but mismatched metadata: swap CURRENT and SUPERSEDED on occupied slots."""
    status = _require_live_status(recipient, role="wrong-valid metadata")
    if recipient.E is None:
        raise CanonicalStateError("wrong-valid metadata requires E")
    out = status.detach().clone()
    occupied = [i for i in range(int(out.numel())) if float(recipient.E.occupancy[i].item()) > 0.0]
    for slot in occupied:
        code = int(out[slot].item())
        if code == SLOT_STATUS_CURRENT:
            out[slot] = SLOT_STATUS_SUPERSEDED
        elif code == SLOT_STATUS_SUPERSEDED:
            out[slot] = SLOT_STATUS_CURRENT
        elif code == SLOT_STATUS_UNKNOWN:
            out[slot] = SLOT_STATUS_CURRENT
    if torch.equal(out.cpu(), status.cpu()):
        raise CanonicalStateError("wrong-valid metadata donor did not change slot_status")
    return _replace_status(recipient, out, intervention_id=intervention_id)


def kv_and_s_equal(left: IntegratedMemoryState, right: IntegratedMemoryState) -> bool:
    """True iff E K/V/occupancy/strength and S match. slot_status may differ."""
    if left.S is None and right.S is None:
        s_ok = True
    elif left.S is None or right.S is None:
        s_ok = False
    else:
        s_ok = bool(torch.equal(left.S.hidden.cpu(), right.S.hidden.cpu()))
    if left.E is None and right.E is None:
        return s_ok
    if left.E is None or right.E is None:
        return False
    e_ok = (
        bool(torch.equal(left.E.keys.cpu(), right.E.keys.cpu()))
        and bool(torch.equal(left.E.values.cpu(), right.E.values.cpu()))
        and bool(torch.equal(left.E.occupancy.cpu(), right.E.occupancy.cpu()))
        and bool(torch.equal(left.E.strength.cpu(), right.E.strength.cpu()))
    )
    return e_ok and s_ok
