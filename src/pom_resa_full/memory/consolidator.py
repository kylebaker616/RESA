"""Boundary consolidator Cpsi. F01/F03 use Fixed Raw Commit; learned Cpsi is F04."""

from __future__ import annotations

from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState


class Consolidator:
    name = "consolidator"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        raise NotImplementedError


class NoOpConsolidator(Consolidator):
    """Explicit identity commit: proposal is ignored; E/S/F/R_state are cloned.

    This is the F01 stand-in for Fixed Raw Commit with an empty proposal.
    Untouched slots remain byte-identical.
    """

    variant = VARIANT_NOOP

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        _ = proposal
        return state.clone()


class FixedRawCommit(Consolidator):
    """Write admitted K/V into selected slots only. No learned transform.

    Untouched slots remain byte-identical. enable_Cpsi stays false; this is
    the raw-commit path, not a trained consolidator.
    """

    variant = "fixed_raw_commit"

    def is_noop(self) -> bool:
        return False

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        out = state.clone()
        if proposal is None or not proposal.selected_slots:
            return out
        if out.E is None:
            raise CanonicalStateError("Fixed Raw Commit requires E")
        before = out.E.clone()
        keys = proposal.candidate_keys
        values = proposal.candidate_values
        if keys is None or values is None:
            raise CanonicalStateError("Fixed Raw Commit requires candidate K/V")
        if keys.ndim == 1:
            keys = keys.unsqueeze(0)
        if values.ndim == 1:
            values = values.unsqueeze(0)
        if keys.shape[0] != len(proposal.selected_slots):
            raise CanonicalStateError("candidate key count must match selected slots")
        if values.shape[0] != len(proposal.selected_slots):
            raise CanonicalStateError("candidate value count must match selected slots")
        new_keys = out.E.keys.clone()
        new_values = out.E.values.clone()
        new_occ = out.E.occupancy.clone()
        new_str = out.E.strength.clone()
        for row, slot in enumerate(proposal.selected_slots):
            new_keys[slot] = keys[row].detach().to(dtype=new_keys.dtype, device=new_keys.device)
            new_values[slot] = (
                values[row].detach().to(dtype=new_values.dtype, device=new_values.device)
            )
            new_occ[slot] = 1.0
            new_str[slot] = 1.0
        out.E = EpisodicState(keys=new_keys, values=new_values, occupancy=new_occ, strength=new_str)
        assert_untouched_slots(before, out.E, touched=set(proposal.selected_slots))
        return out
