"""Compact context/access state S. F01 ships only an explicit no-op."""

from __future__ import annotations

import torch

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import ContextState


class ContextStateModule:
    name = "context_state"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def step(self, hidden: torch.Tensor, state: ContextState | None) -> ContextState | None:
        raise NotImplementedError


class NoOpContextState(ContextStateModule):
    """Explicit no-op: S is not updated and remains absent or cloned."""

    variant = VARIANT_NOOP

    def step(self, hidden: torch.Tensor, state: ContextState | None) -> ContextState | None:
        _ = hidden
        return state.clone() if state is not None else None
