"""Component-level donor swaps (E / S / F / R_state)."""

from __future__ import annotations

from typing import Literal

from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState, replace_component

ComponentName = Literal["E", "S", "F", "R_state"]


def swap_component(
    recipient: IntegratedMemoryState,
    donor: IntegratedMemoryState,
    component: ComponentName,
    *,
    intervention_id: str | None = None,
) -> IntegratedMemoryState:
    parent = hash_state(recipient)
    donor_part = getattr(donor, component)
    if donor_part is None:
        raise CanonicalStateError(f"donor has no {component} to swap")
    cloned = donor_part.clone()
    meta = {
        **recipient.metadata,
        "intervention_id": intervention_id or f"component-swap:{component}",
        "donor_hash": hash_state(donor),
    }
    if component == "E":
        swapped = replace_component(recipient, E=cloned, metadata=meta)
    elif component == "S":
        swapped = replace_component(recipient, S=cloned, metadata=meta)
    elif component == "F":
        swapped = replace_component(recipient, F=cloned, metadata=meta)
    else:
        swapped = replace_component(recipient, R_state=cloned, metadata=meta)
    return swapped.with_parent(parent, increment=True)
