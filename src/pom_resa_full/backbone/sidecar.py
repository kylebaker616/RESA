"""Tiny trainable sidecar used for frozen-forward + sidecar-gradient benches."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn


class LinearSidecar(nn.Module):
    """Minimal memory-interface stand-in: last-hidden-state projection."""

    def __init__(self, hidden_size: int, bottleneck: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, hidden_size),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(hidden_states))
