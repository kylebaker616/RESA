"""Sparse router. F01 ships only an explicit no-op (no slot selection)."""

from __future__ import annotations

import torch

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import EpisodicState


class SparseRouter:
    name = "sparse_router"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def route(self, hidden: torch.Tensor, state: EpisodicState | None) -> WriteProposal:
        raise NotImplementedError


class NoOpSparseRouter(SparseRouter):
    """Explicit no-op: empty proposal, no slot scores, no silent routing."""

    variant = VARIANT_NOOP

    def route(self, hidden: torch.Tensor, state: EpisodicState | None) -> WriteProposal:
        _ = hidden
        _ = state
        return WriteProposal()
