"""Memory governance R. F01 ships a trivial always-NONE / no-op policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import ControllerState, IntegratedMemoryState

SourceChoice = Literal["NONE", "E", "F", "BOTH"]


@dataclass(frozen=True)
class GovernanceDecision:
    source: SourceChoice
    trust: float
    injection_strength: float
    r_state: ControllerState | None


class MemoryGovernance:
    name = "governance"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
    ) -> GovernanceDecision:
        raise NotImplementedError


class NoOpMemoryGovernance(MemoryGovernance):
    """Explicit no-op: always NONE, trust 0, no R_state transition."""

    variant = VARIANT_NOOP

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
    ) -> GovernanceDecision:
        _ = hidden
        _ = force_no_memory
        return GovernanceDecision(
            source="NONE",
            trust=0.0,
            injection_strength=0.0,
            r_state=state.R_state.clone() if state.R_state is not None else None,
        )
