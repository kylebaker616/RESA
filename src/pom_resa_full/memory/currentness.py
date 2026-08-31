"""Canonical E.slot_status transitions registered by DR-2026-08-31-RESA-FULL-006.

Integer encoding (frozen):

    0 UNKNOWN     no observed update/currentness relation
    1 CURRENT     observed as the operative record for its entity
    2 HISTORICAL  observed as a past-state record without a live successor claim
    3 SUPERSEDED  an observed later update replaced this record for present-state queries

Transitions follow write/update events that were actually presented. The module
does not infer unobserved external-world change. In-place overwrite destroys the
prior K/V; slot_status does not reconstruct destroyed content.
"""

from __future__ import annotations

from typing import Any

import torch

from pom_resa_full.errors import CanonicalStateError, InvalidConfigError
from pom_resa_full.state.schema import (
    SLOT_STATUS_CODES,
    SLOT_STATUS_CURRENT,
    SLOT_STATUS_HISTORICAL,
    SLOT_STATUS_NAMES,
    SLOT_STATUS_SUPERSEDED,
    SLOT_STATUS_UNKNOWN,
    EpisodicState,
    IntegratedMemoryState,
    copy_episodic,
    empty_slot_status,
)

CURRENTNESS_DECISION_ID = "DR-2026-08-31-RESA-FULL-006"
CURRENTNESS_EVENT_ORDINARY = "ordinary"
CURRENTNESS_EVENT_PRESENT_STATE = "present_state"
CURRENTNESS_EVENT_HISTORICAL = "historical"
CURRENTNESS_EVENT_SUPERSEDE = "supersede"
CURRENTNESS_EVENT_REVISION_OVERWRITE = "revision_overwrite"

CURRENTNESS_EVENTS = frozenset(
    {
        CURRENTNESS_EVENT_ORDINARY,
        CURRENTNESS_EVENT_PRESENT_STATE,
        CURRENTNESS_EVENT_HISTORICAL,
        CURRENTNESS_EVENT_SUPERSEDE,
        CURRENTNESS_EVENT_REVISION_OVERWRITE,
    }
)


def require_slot_status(episodic: EpisodicState) -> torch.Tensor:
    if episodic.slot_status is None:
        raise CanonicalStateError("E.slot_status is required for currentness transitions")
    return episodic.slot_status


def status_name(code: int) -> str:
    if int(code) not in SLOT_STATUS_NAMES:
        raise InvalidConfigError(f"unregistered slot_status code {code}")
    return SLOT_STATUS_NAMES[int(code)]


def status_code(name: str) -> int:
    key = str(name).upper()
    if key not in SLOT_STATUS_CODES:
        raise InvalidConfigError(f"unregistered slot_status name {name!r}")
    return int(SLOT_STATUS_CODES[key])


def _write_codes(event: str) -> int:
    if event == CURRENTNESS_EVENT_ORDINARY:
        return SLOT_STATUS_UNKNOWN
    if event in {
        CURRENTNESS_EVENT_PRESENT_STATE,
        CURRENTNESS_EVENT_SUPERSEDE,
        CURRENTNESS_EVENT_REVISION_OVERWRITE,
    }:
        return SLOT_STATUS_CURRENT
    if event == CURRENTNESS_EVENT_HISTORICAL:
        return SLOT_STATUS_HISTORICAL
    raise InvalidConfigError(f"unknown currentness event {event!r}")


def apply_status_transition(
    status: torch.Tensor,
    *,
    slots: tuple[int, ...],
    event: str,
    superseded_slot: int | None = None,
) -> torch.Tensor:
    """Return a cloned status tensor after an observed write/update event."""
    if event not in CURRENTNESS_EVENTS:
        raise InvalidConfigError(f"unknown currentness event {event!r}")
    out = status.clone()
    code = _write_codes(event)
    for slot in slots:
        out[int(slot)] = int(code)
    if event == CURRENTNESS_EVENT_SUPERSEDE:
        if superseded_slot is None:
            raise InvalidConfigError("supersede requires a distinct surviving superseded_slot")
        if int(superseded_slot) in {int(s) for s in slots}:
            raise InvalidConfigError("superseded_slot must be distinct from the new current slot")
        out[int(superseded_slot)] = SLOT_STATUS_SUPERSEDED
    elif superseded_slot is not None:
        raise InvalidConfigError(f"{event} must not set superseded_slot")
    return out


def zero_slot_status(status: torch.Tensor, slot: int) -> torch.Tensor:
    out = status.clone()
    out[int(slot)] = SLOT_STATUS_UNKNOWN
    return out


def apply_write_currentness(
    episodic: EpisodicState,
    *,
    slots: tuple[int, ...],
    event: str = CURRENTNESS_EVENT_ORDINARY,
    superseded_slot: int | None = None,
) -> torch.Tensor:
    status = require_slot_status(episodic)
    return apply_status_transition(
        status, slots=slots, event=event, superseded_slot=superseded_slot
    )


def touched_for_event(
    slots: tuple[int, ...], *, event: str, superseded_slot: int | None
) -> set[int]:
    touched = {int(s) for s in slots}
    if event == CURRENTNESS_EVENT_SUPERSEDE and superseded_slot is not None:
        touched.add(int(superseded_slot))
    return touched


def encoding_manifest() -> dict[str, Any]:
    return {
        "decision_id": CURRENTNESS_DECISION_ID,
        "field": "E.slot_status",
        "dtype": "int32",
        "empty_value": SLOT_STATUS_UNKNOWN,
        "codes": {str(k): v for k, v in SLOT_STATUS_NAMES.items()},
        "names": dict(SLOT_STATUS_CODES),
        "events": {
            CURRENTNESS_EVENT_ORDINARY: {
                "written_slot": "UNKNOWN",
                "meaning": "fresh write with no observed update/currentness relation",
            },
            CURRENTNESS_EVENT_PRESENT_STATE: {
                "written_slot": "CURRENT",
                "meaning": "observed present-state write of a new entity",
            },
            CURRENTNESS_EVENT_HISTORICAL: {
                "written_slot": "HISTORICAL",
                "meaning": "observed past-state record without claiming a live successor",
            },
            CURRENTNESS_EVENT_SUPERSEDE: {
                "written_slot": "CURRENT",
                "old_slot": "SUPERSEDED",
                "meaning": "observed revision that keeps the old slot; both slots survive",
            },
            CURRENTNESS_EVENT_REVISION_OVERWRITE: {
                "written_slot": "CURRENT",
                "meaning": (
                    "in-place Cpsi overwrite; old K/V is gone; historical recovery "
                    "is not available from this slot"
                ),
            },
        },
        "empty_slot": "UNKNOWN",
        "unrelated_write": "does not change another slot's status",
        "eviction_replacement_hard_reset": (
            "keys, values, occupancy, strength, and slot_status zero to UNKNOWN"
        ),
        "no_clairvoyant_inference": True,
        "does_not_reconstruct_destroyed_kv": True,
    }


def transition_semantics_payload() -> dict[str, Any]:
    return {
        "decision_id": CURRENTNESS_DECISION_ID,
        "encoding": encoding_manifest(),
        "cases": [
            {
                "id": "empty_slot",
                "event": None,
                "result": "UNKNOWN",
            },
            {
                "id": "fresh_ordinary_write",
                "event": CURRENTNESS_EVENT_ORDINARY,
                "result": "UNKNOWN",
            },
            {
                "id": "unrelated_write",
                "event": CURRENTNESS_EVENT_ORDINARY,
                "result": "other slots unchanged",
            },
            {
                "id": "revision_overwrite",
                "event": CURRENTNESS_EVENT_REVISION_OVERWRITE,
                "result": "surviving slot CURRENT; displaced K/V unavailable",
            },
            {
                "id": "explicit_supersession",
                "event": CURRENTNESS_EVENT_SUPERSEDE,
                "result": "old SUPERSEDED, new CURRENT; both K/V survive",
            },
            {
                "id": "historical_preservation",
                "event": CURRENTNESS_EVENT_HISTORICAL,
                "result": "old HISTORICAL in its own slot; new item occupies a distinct slot",
            },
            {
                "id": "slot_eviction_replacement",
                "event": "evict then write",
                "result": "evicted slot UNKNOWN; replacement status follows the new write event",
            },
            {
                "id": "hard_reset_fresh_process_restore",
                "event": "reset / restore",
                "result": "empty UNKNOWN; restore round-trips slot_status exactly",
            },
        ],
        "rejected_fields": ["superseded_by_slot", "last_update_transition"],
        "strength_is_not_currentness": True,
    }


_ = (empty_slot_status, copy_episodic, IntegratedMemoryState)
