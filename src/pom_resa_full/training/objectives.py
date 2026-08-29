"""F03 training objectives: probe NLL (reader path) plus router entropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pom_resa_full.memory.sparse_router import routing_entropy
from pom_resa_full.state.schema import EpisodicState


def probe_nll(logits: torch.Tensor, answer_token: int) -> torch.Tensor:
    """NLL of the answer at the last position. logits: [B, T, V] or [V]."""
    if logits.ndim == 3:
        last = logits[0, -1]
    elif logits.ndim == 1:
        last = logits
    else:
        raise ValueError("logits must be [B,T,V] or [V]")
    logp = F.log_softmax(last.float(), dim=-1)
    return -logp[answer_token]


def router_entropy_loss(masked_scores: torch.Tensor, occupancy: torch.Tensor) -> torch.Tensor:
    """Negentropy over empty slots (maximize entropy → spread writes)."""
    empty = occupancy.detach().float() <= 0
    if int(empty.sum().item()) <= 1:
        return masked_scores.sum() * 0.0
    logits = masked_scores.float()[empty]
    probs = torch.softmax(logits, dim=0)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
    n = int(empty.sum().item())
    max_ent = float(torch.log(torch.tensor(float(n))))
    return max_ent - entropy


def occupancy_churn(before: EpisodicState, after: EpisodicState) -> dict[str, float]:
    b = before.occupancy.detach().float()
    a = after.occupancy.detach().float()
    newly = int(((b <= 0) & (a > 0)).sum().item())
    cleared = int(((b > 0) & (a <= 0)).sum().item())
    occupied = int((a > 0).sum().item())
    return {
        "newly_occupied": float(newly),
        "cleared": float(cleared),
        "occupied_after": float(occupied),
        "n_slots": float(a.numel()),
        "routing_entropy": routing_entropy(
            torch.zeros_like(a) if after.keys.numel() == 0 else a, a
        ),
    }
