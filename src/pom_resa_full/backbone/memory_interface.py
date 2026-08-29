"""Memory read/write interface between frozen decoder and sidecar modules.

F01 ships an explicit identity interface: hidden states pass through
unmodified and no memory is injected. F02 adds oracle-qualified readers.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.memory.governance import GovernanceDecision
from pom_resa_full.state.schema import IntegratedMemoryState
from pom_resa_full.telemetry.traces import ReadTrace, empty_read_trace


@dataclass
class MemoryReadResult:
    hidden: torch.Tensor
    injected: bool
    source: str
    logits: torch.Tensor | None = None
    ephemeral_prefix: torch.Tensor | None = None
    trace: ReadTrace | None = None


class MemoryInterface:
    name = "memory_interface"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def read(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        decision: GovernanceDecision,
        *,
        decoder: object | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> MemoryReadResult:
        raise NotImplementedError


class NoOpMemoryInterface(MemoryInterface):
    """Explicit identity: never injects E/S/F into the decoder hidden state.

    When governance selected NONE (including ``force_no_memory``), the returned
    hidden tensor is the decoder's own hidden state with ``injected=False``.
    """

    variant = VARIANT_NOOP

    def read(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        decision: GovernanceDecision,
        *,
        decoder: object | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> MemoryReadResult:
        _ = state
        _ = decoder
        _ = input_ids
        if decision.source == "NONE" or decision.injection_strength == 0.0:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=empty_read_trace(source="NONE"),
            )
        return MemoryReadResult(
            hidden=hidden,
            injected=False,
            source=decision.source,
            trace=empty_read_trace(source="NONE"),
        )
