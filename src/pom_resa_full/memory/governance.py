"""Memory governance R. F01 ships a trivial always-NONE / no-op policy.

``force_no_memory`` is a causal override applied at this boundary. When true,
the memory-use result is NONE with zero trust and zero injection strength,
even if joint arbitration is configured. The override does not disable E/S/F
and does not by itself freeze writes; ``freeze_E_writes`` / ``freeze_S`` /
``freeze_F`` remain the explicit write/update controls. Canonical R_state is
not rewritten merely because the override is active.
"""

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


def none_decision(r_state: ControllerState | None) -> GovernanceDecision:
    """Declared no-memory result: NONE, zero trust, zero injection."""
    return GovernanceDecision(
        source="NONE",
        trust=0.0,
        injection_strength=0.0,
        r_state=r_state,
    )


def apply_force_no_memory_override(
    decision: GovernanceDecision, *, force_no_memory: bool
) -> GovernanceDecision:
    """Force NONE at the governance boundary without mutating R_state content."""
    if not force_no_memory:
        return decision
    return none_decision(decision.r_state)


def assert_force_no_memory_honored(decision: GovernanceDecision, *, force_no_memory: bool) -> None:
    """Fail closed if the causal override did not produce a NONE read result."""
    if not force_no_memory:
        return
    if decision.source != "NONE" or decision.injection_strength != 0.0 or decision.trust != 0.0:
        from pom_resa_full.errors import InvalidConfigError

        raise InvalidConfigError(
            "force_no_memory must yield source=NONE with zero trust and injection"
        )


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
    """Explicit no-op: NONE unless a later policy exists; honor force_no_memory."""

    variant = VARIANT_NOOP

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
    ) -> GovernanceDecision:
        _ = hidden
        r_state = state.R_state.clone() if state.R_state is not None else None
        # F01 has no learned arbitration; the base policy is already NONE.
        base = none_decision(r_state)
        decision = apply_force_no_memory_override(base, force_no_memory=force_no_memory)
        assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
        return decision


class AlwaysUseEGovernance(MemoryGovernance):
    """Trivial always-use-E policy for oracle reader qualification (not a learned R).

    ``force_no_memory`` still forces NONE. Absent E yields NONE. Writes are not
    authorized by this policy.
    """

    variant = "always_use_e"

    def is_noop(self) -> bool:
        return False

    def decide(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        *,
        force_no_memory: bool,
    ) -> GovernanceDecision:
        _ = hidden
        r_state = state.R_state.clone() if state.R_state is not None else None
        if force_no_memory or state.E is None:
            decision = none_decision(r_state)
            assert_force_no_memory_honored(decision, force_no_memory=force_no_memory)
            return decision
        return GovernanceDecision(
            source="E",
            trust=1.0,
            injection_strength=1.0,
            r_state=r_state,
        )
