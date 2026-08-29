"""MoNe-like fast-plastic lane F. F01 ships only an explicit no-op."""

from __future__ import annotations

import torch

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import FastPlasticState


class FastPlasticMemory:
    name = "fast_plastic"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def read(self, hidden: torch.Tensor, state: FastPlasticState | None) -> torch.Tensor:
        raise NotImplementedError

    def update(
        self, hidden: torch.Tensor, state: FastPlasticState | None
    ) -> FastPlasticState | None:
        raise NotImplementedError


class NoOpFastPlastic(FastPlasticMemory):
    """Explicit no-op: identity hidden, no F update, no silent momentum."""

    variant = VARIANT_NOOP

    def read(self, hidden: torch.Tensor, state: FastPlasticState | None) -> torch.Tensor:
        _ = state
        return hidden

    def update(
        self, hidden: torch.Tensor, state: FastPlasticState | None
    ) -> FastPlasticState | None:
        _ = hidden
        return state.clone() if state is not None else None
