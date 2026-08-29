"""Retention/eviction policy. F01 ships explicit no-op (no occupancy change)."""

from __future__ import annotations

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import EpisodicState


class RetentionPolicy:
    name = "retention"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        raise NotImplementedError


class NoOpRetention(RetentionPolicy):
    """Explicit no-op: clone E unchanged. Not a silent FIFO/random eviction."""

    variant = VARIANT_NOOP

    def retain(self, state: EpisodicState | None) -> EpisodicState | None:
        return state.clone() if state is not None else None
