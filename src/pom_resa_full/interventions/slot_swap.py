"""Slot-level E surgery. Untouched slots remain byte-identical."""

from __future__ import annotations

import torch

from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState, replace_component


def _swap_index(tensor: torch.Tensor, i: int, j: int) -> torch.Tensor:
    out = tensor.clone()
    tmp = out[i].clone()
    out[i] = out[j]
    out[j] = tmp
    return out


def swap_slots(
    state: IntegratedMemoryState,
    i: int,
    j: int,
    *,
    intervention_id: str | None = None,
) -> IntegratedMemoryState:
    if state.E is None:
        raise CanonicalStateError("slot swap requires E to be present")
    n = int(state.E.keys.shape[0])
    if min(i, j) < 0 or max(i, j) >= n:
        raise CanonicalStateError(f"slot indices {i},{j} out of range for n_slots={n}")
    e = state.E
    new_e = EpisodicState(
        keys=_swap_index(e.keys, i, j),
        values=_swap_index(e.values, i, j),
        occupancy=_swap_index(e.occupancy, i, j),
        strength=_swap_index(e.strength, i, j),
    )
    parent = hash_state(state)
    swapped = replace_component(
        state,
        E=new_e,
        metadata={
            **state.metadata,
            "intervention_id": intervention_id or f"slot-swap:{i}:{j}",
        },
    )
    return swapped.with_parent(parent, increment=True)


def assert_untouched_slots(before: EpisodicState, after: EpisodicState, touched: set[int]) -> None:
    """Fail if any slot outside ``touched`` changed bytes."""
    n = int(before.keys.shape[0])
    if after.keys.shape[0] != n:
        raise CanonicalStateError("slot count changed")
    for idx in range(n):
        if idx in touched:
            continue
        if not torch.equal(before.keys[idx].cpu(), after.keys[idx].cpu()):
            raise CanonicalStateError(f"untouched slot {idx} keys changed")
        if not torch.equal(before.values[idx].cpu(), after.values[idx].cpu()):
            raise CanonicalStateError(f"untouched slot {idx} values changed")
        if not torch.equal(before.occupancy[idx].cpu(), after.occupancy[idx].cpu()):
            raise CanonicalStateError(f"untouched slot {idx} occupancy changed")
        if not torch.equal(before.strength[idx].cpu(), after.strength[idx].cpu()):
            raise CanonicalStateError(f"untouched slot {idx} strength changed")
