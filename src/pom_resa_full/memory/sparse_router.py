"""Sparse router. F01 no-op; F03 independent slot scores + Top-K."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import EpisodicState


@dataclass(frozen=True)
class RouterDiagnostics:
    selected_slots: tuple[int, ...]
    occupancy_before: tuple[float, ...]
    entropy: float
    max_prob: float
    n_empty: int
    collapsed: bool


class SparseRouter:
    name = "sparse_router"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def route(
        self,
        hidden: torch.Tensor,
        state: EpisodicState | None,
        *,
        candidate_keys: torch.Tensor | None = None,
        candidate_values: torch.Tensor | None = None,
    ) -> WriteProposal:
        raise NotImplementedError

    def parameters(self) -> list[nn.Parameter]:
        return []


class NoOpSparseRouter(SparseRouter):
    """Explicit no-op: empty proposal, no slot scores, no silent routing."""

    variant = VARIANT_NOOP

    def route(
        self,
        hidden: torch.Tensor,
        state: EpisodicState | None,
        *,
        candidate_keys: torch.Tensor | None = None,
        candidate_values: torch.Tensor | None = None,
    ) -> WriteProposal:
        _ = hidden
        _ = state
        _ = candidate_keys
        _ = candidate_values
        return WriteProposal()


class IndependentScoreTopKRouter(SparseRouter):
    """Independent per-slot scores from write hidden; Top-K among empty slots.

    Occupied slots are masked so untouched occupied entries stay byte-identical.
    Scores are not a softmax competition that forces a write into a occupied slot.
    """

    variant = "independent_topk"

    def __init__(self, *, hidden_dim: int, n_slots: int, top_k: int = 1) -> None:
        if top_k < 1:
            raise InvalidConfigError("router top_k must be >= 1")
        if n_slots < 1:
            raise InvalidConfigError("router n_slots must be >= 1")
        self.n_slots = int(n_slots)
        self.top_k = int(top_k)
        self.scorer = nn.Linear(hidden_dim, n_slots)

    def is_noop(self) -> bool:
        return False

    def parameters(self) -> list[nn.Parameter]:
        return list(self.scorer.parameters())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.scorer.state_dict().items()}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        mapped = {
            key: value.to(device=self.scorer.weight.device) for key, value in state_dict.items()
        }
        self.scorer.load_state_dict(mapped)

    def train(self, mode: bool = True) -> None:
        self.scorer.train(mode)

    def eval(self) -> None:
        self.scorer.eval()

    def score_slots(
        self, hidden: torch.Tensor, state: EpisodicState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (raw_scores [N], masked_scores [N]) in float32."""
        if hidden.ndim == 3:
            query = hidden[0, -1]
        elif hidden.ndim == 2:
            query = hidden[0]
        elif hidden.ndim == 1:
            query = hidden
        else:
            raise InvalidConfigError("router hidden must be [B,T,D], [B,D], or [D]")
        query = query.detach().float()
        scores = self.scorer(query.to(device=self.scorer.weight.device)).float()
        occ = state.occupancy.detach().to(device=scores.device).float()
        masked = scores.masked_fill(occ > 0, torch.finfo(scores.dtype).min)
        return scores, masked

    def route(
        self,
        hidden: torch.Tensor,
        state: EpisodicState | None,
        *,
        candidate_keys: torch.Tensor | None = None,
        candidate_values: torch.Tensor | None = None,
    ) -> WriteProposal:
        if state is None:
            return WriteProposal()
        _, masked = self.score_slots(hidden, state)
        n_empty = int((state.occupancy <= 0).sum().item())
        k = min(self.top_k, n_empty, self.n_slots)
        if k <= 0:
            return WriteProposal(slot_scores=masked.detach().cpu(), selected_slots=())
        _values, indices = torch.topk(masked, k=k, largest=True)
        selected = tuple(int(i) for i in indices.detach().cpu().tolist())
        keys = candidate_keys
        values = candidate_values
        if keys is not None and keys.ndim == 1:
            keys = keys.unsqueeze(0)
        if values is not None and values.ndim == 1:
            values = values.unsqueeze(0)
        return WriteProposal(
            candidate_keys=keys,
            candidate_values=values,
            slot_scores=masked.detach().cpu(),
            selected_slots=selected,
        )


def routing_entropy(masked_scores: torch.Tensor, occupancy: torch.Tensor) -> float:
    """Entropy of softmax over empty slots. 0 if none empty."""
    empty = occupancy.detach().float() <= 0
    if int(empty.sum().item()) == 0:
        return 0.0
    logits = masked_scores.detach().float()[empty]
    probs = torch.softmax(logits, dim=0)
    entropy = float((-(probs * probs.clamp_min(1e-12).log()).sum()).item())
    return entropy


def diagnose_router(
    proposal: WriteProposal,
    state: EpisodicState,
    *,
    collapse_min_unique_frac: float,
    unique_slots_used: set[int],
    n_writes_seen: int,
) -> RouterDiagnostics:
    scores = proposal.slot_scores
    if scores is None:
        entropy = 0.0
        max_prob = 0.0
    else:
        entropy = routing_entropy(scores, state.occupancy)
        empty = state.occupancy.detach().float() <= 0
        if int(empty.sum().item()) == 0:
            max_prob = 1.0
        else:
            probs = torch.softmax(scores.float()[empty], dim=0)
            max_prob = float(probs.max().item())
    n_empty = int((state.occupancy <= 0).sum().item())
    unique_frac = (len(unique_slots_used) / float(n_writes_seen)) if n_writes_seen else 1.0
    collapsed = n_writes_seen >= 8 and unique_frac < collapse_min_unique_frac
    occ = tuple(float(x) for x in state.occupancy.detach().cpu().tolist())
    return RouterDiagnostics(
        selected_slots=proposal.selected_slots,
        occupancy_before=occ,
        entropy=entropy,
        max_prob=max_prob,
        n_empty=n_empty,
        collapsed=collapsed,
    )


class FirstEmptyRouter(SparseRouter):
    """GMem-like sequential fill: lowest-index empty slot. Not the main path."""

    variant = "first_empty"

    def __init__(self, *, n_slots: int, top_k: int = 1) -> None:
        self.n_slots = int(n_slots)
        self.top_k = int(top_k)

    def is_noop(self) -> bool:
        return False

    def route(
        self,
        hidden: torch.Tensor,
        state: EpisodicState | None,
        *,
        candidate_keys: torch.Tensor | None = None,
        candidate_values: torch.Tensor | None = None,
    ) -> WriteProposal:
        _ = hidden
        if state is None:
            return WriteProposal()
        empty = [i for i in range(self.n_slots) if float(state.occupancy[i].item()) <= 0.0]
        selected = tuple(empty[: self.top_k])
        keys = candidate_keys
        values = candidate_values
        if keys is not None and keys.ndim == 1:
            keys = keys.unsqueeze(0)
        if values is not None and values.ndim == 1:
            values = values.unsqueeze(0)
        scores = torch.zeros(self.n_slots)
        for rank, slot in enumerate(selected):
            scores[slot] = float(self.top_k - rank)
        return WriteProposal(
            candidate_keys=keys,
            candidate_values=values,
            slot_scores=scores,
            selected_slots=selected,
        )
