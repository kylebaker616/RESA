"""Episodic K/V bank. F01 ships only an explicit no-op."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import EpisodicState


@dataclass(frozen=True)
class EpisodicRead:
    keys: torch.Tensor | None
    values: torch.Tensor | None
    scores: torch.Tensor | None
    selected_slots: tuple[int, ...]


class EpisodicBank:
    """Interface for the dynamic episodic slot bank."""

    name = "episodic_bank"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def read(self, query: torch.Tensor, state: EpisodicState | None) -> EpisodicRead:
        raise NotImplementedError

    def propose_write(self, hidden: torch.Tensor, state: EpisodicState | None) -> WriteProposal:
        raise NotImplementedError

    def untouched_checksum(self, state: EpisodicState) -> dict[int, str]:
        raise NotImplementedError


class NoOpEpisodicBank(EpisodicBank):
    """Explicit identity: no read, no write, never a silent fallback for enable_E."""

    variant = VARIANT_NOOP

    def read(self, query: torch.Tensor, state: EpisodicState | None) -> EpisodicRead:
        _ = query
        _ = state
        return EpisodicRead(keys=None, values=None, scores=None, selected_slots=())

    def propose_write(self, hidden: torch.Tensor, state: EpisodicState | None) -> WriteProposal:
        _ = hidden
        _ = state
        return WriteProposal()

    def untouched_checksum(self, state: EpisodicState) -> dict[int, str]:
        from pom_resa_full.state.hashing import hash_tensor

        checksums: dict[int, str] = {}
        n_slots = int(state.keys.shape[0])
        for i in range(n_slots):
            payload = torch.cat(
                [
                    state.keys[i].reshape(-1),
                    state.values[i].reshape(-1),
                    state.occupancy[i].reshape(-1),
                    state.strength[i].reshape(-1),
                ]
            )
            checksums[i] = hash_tensor(f"E.slot.{i}", payload)
        return checksums
