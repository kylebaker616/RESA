"""Boundary consolidator Cpsi. F01 ships Fixed-Raw-Commit identity / no-op."""

from __future__ import annotations

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import IntegratedMemoryState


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
