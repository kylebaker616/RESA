"""Admission policy. F01 no-op skip; F03 always-write."""

from __future__ import annotations

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.sanitation import WriteProposal


class AdmissionPolicy:
    name = "admission"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        raise NotImplementedError


class NoOpAdmission(AdmissionPolicy):
    """Explicit no-op: drop the proposal (do not store). Not a silent always-write."""

    variant = VARIANT_NOOP

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        _ = proposal
        return WriteProposal()


class AlwaysWriteAdmission(AdmissionPolicy):
    """F03 no-pressure policy: admit the proposal unchanged."""

    variant = "always_write"

    def is_noop(self) -> bool:
        return False

    def admit(self, proposal: WriteProposal) -> WriteProposal:
        return proposal
