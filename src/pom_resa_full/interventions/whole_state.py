"""Whole-state interventions: neutralize, wrong-donor, sham."""

from __future__ import annotations

from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState, empty_state, replace_component


def neutralize_state(
    state: IntegratedMemoryState, *, intervention_id: str = "neutralize:whole"
) -> IntegratedMemoryState:
    """Drop all optional trajectory classes; preserve lineage bookkeeping."""
    parent = hash_state(state)
    emptied = empty_state(
        work_package=state.work_package,
        metadata={"intervention_id": intervention_id},
    )
    emptied.schema_version = state.schema_version
    return emptied.with_parent(parent, increment=True)


def apply_wrong_donor(
    recipient: IntegratedMemoryState,
    donor: IntegratedMemoryState,
    *,
    intervention_id: str = "wrong-donor:whole",
) -> IntegratedMemoryState:
    """Substitute donor E/S/F/R_state into the recipient lineage."""
    parent = hash_state(recipient)
    swapped = replace_component(
        recipient,
        E=donor.E.clone() if donor.E is not None else None,
        S=donor.S.clone() if donor.S is not None else None,
        F=donor.F.clone() if donor.F is not None else None,
        R_state=donor.R_state.clone() if donor.R_state is not None else None,
        metadata={
            **recipient.metadata,
            "intervention_id": intervention_id,
            "donor_hash": hash_state(donor),
        },
    )
    return swapped.with_parent(parent, increment=True)


def sham_restore(
    state: IntegratedMemoryState,
    *,
    sham_pair_id: str,
    intervention_id: str | None = None,
) -> IntegratedMemoryState:
    """Matched sham: clone the same state, tagged as a sham intervention."""
    parent = hash_state(state)
    cloned = state.clone()
    cloned.metadata = {
        **cloned.metadata,
        "intervention_id": intervention_id or f"sham:{sham_pair_id}",
        "sham_pair_id": sham_pair_id,
    }
    return cloned.with_parent(parent, increment=True)
