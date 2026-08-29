"""Integrated no-op memory chassis: frozen decoder + disabled capability modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.frozen_decoder import FrozenDecoder, build_tiny_gpt2
from pom_resa_full.backbone.memory_interface import MemoryReadResult, NoOpMemoryInterface
from pom_resa_full.config import ChassisConfig
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.admission import NoOpAdmission
from pom_resa_full.memory.consolidator import NoOpConsolidator
from pom_resa_full.memory.context_state import NoOpContextState
from pom_resa_full.memory.episodic_bank import NoOpEpisodicBank
from pom_resa_full.memory.fast_plastic import NoOpFastPlastic
from pom_resa_full.memory.governance import (
    GovernanceDecision,
    NoOpMemoryGovernance,
    assert_force_no_memory_honored,
)
from pom_resa_full.memory.metadata import NoOpMetadataStore
from pom_resa_full.memory.retention import NoOpRetention
from pom_resa_full.memory.sparse_router import NoOpSparseRouter
from pom_resa_full.state.census import census_state, scan_undeclared_tensors
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.sanitation import (
    SanitationReport,
    Workspace,
    WriteProposal,
    destroy_workspace,
    destroy_write_proposal,
    sanitize_namespace,
    scan_object_hidden_carriers,
)
from pom_resa_full.state.schema import IntegratedMemoryState, empty_state
from pom_resa_full.telemetry.traces import BoundaryTrace, empty_read_trace, empty_write_trace


@dataclass
class ChassisOutput:
    logits: torch.Tensor
    state: IntegratedMemoryState
    parent_hash: str
    child_hash: str
    sanitation: SanitationReport
    decision: GovernanceDecision
    read: MemoryReadResult
    trace: BoundaryTrace


class IntegratedChassis:
    """Full module topology with every capability module an explicit no-op."""

    def __init__(
        self,
        config: ChassisConfig,
        decoder: FrozenDecoder,
        *,
        state: IntegratedMemoryState | None = None,
    ) -> None:
        self.config = config
        self.decoder = decoder
        self.memory_interface = NoOpMemoryInterface()
        self.episodic = NoOpEpisodicBank()
        self.router = NoOpSparseRouter()
        self.consolidator = NoOpConsolidator()
        self.context = NoOpContextState()
        self.governance = NoOpMemoryGovernance()
        self.metadata = NoOpMetadataStore()
        self.admission = NoOpAdmission()
        self.retention = NoOpRetention()
        self.fast_plastic = NoOpFastPlastic()
        self.state = state if state is not None else empty_state(work_package=config.work_package)
        self.workspace: Workspace | None = None
        self.write_proposal: WriteProposal | None = None
        self._declared_attr_tensors = {
            "state",
            "config",
            "decoder",
            "memory_interface",
            "episodic",
            "router",
            "consolidator",
            "context",
            "governance",
            "metadata",
            "admission",
            "retention",
            "fast_plastic",
        }

    def module_variants(self) -> dict[str, str]:
        return {
            "memory_interface": self.memory_interface.variant,
            "episodic": self.episodic.variant,
            "router": self.router.variant,
            "consolidator": self.consolidator.variant,
            "context": self.context.variant,
            "governance": self.governance.variant,
            "metadata": self.metadata.variant,
            "admission": self.admission.variant,
            "retention": self.retention.variant,
            "fast_plastic": self.fast_plastic.variant,
        }

    def _boundary_sanitize(self, preserved_state: IntegratedMemoryState) -> SanitationReport:
        namespace: dict[str, Any] = {
            "workspace": self.workspace,
            "write_proposal": self.write_proposal,
            "W": self.workspace,
            "P": self.write_proposal,
            "canonical_state": preserved_state,
            "token_history": getattr(self.workspace, "token_history", None),
            "past_key_values": getattr(self.workspace, "past_key_values", None),
        }
        report = sanitize_namespace(namespace, canonical_state=preserved_state, fail_closed=True)
        self.workspace = destroy_workspace(self.workspace)
        self.write_proposal = destroy_write_proposal(self.write_proposal)
        leftover = scan_object_hidden_carriers(self, declared=self._declared_attr_tensors)
        if leftover:
            report.hidden_carriers_found.extend(leftover)
            report.ok = False
            from pom_resa_full.errors import HiddenCarrierError

            raise HiddenCarrierError("chassis retained hidden carrier(s): " + ", ".join(leftover))
        return report

    def hidden_carrier_scan(self) -> list[str]:
        named: dict[str, torch.Tensor] = {}
        for name, tensor in self.decoder.module.named_buffers():
            named[f"decoder.buffer.{name}"] = tensor
        undeclared = scan_undeclared_tensors(
            named,
            declared=set(self.state.tensor_map()),
            allowed_static_prefixes=("decoder.",),
        )
        undeclared.extend(scan_object_hidden_carriers(self, declared=self._declared_attr_tensors))
        return sorted(set(undeclared))

    def _governed_read(self, hidden: torch.Tensor) -> tuple[GovernanceDecision, MemoryReadResult]:
        """Apply governance then the memory interface. Decoder is not re-entered.

        ``force_no_memory`` forces NONE at governance. Write/update path is
        unchanged by this override. Fast-plastic read output is discarded and
        must not be supplied as a decoder input.
        """
        force = self.config.flags.force_no_memory
        decision = self.governance.decide(hidden, self.state, force_no_memory=force)
        assert_force_no_memory_honored(decision, force_no_memory=force)
        read = self.memory_interface.read(hidden, self.state, decision)
        if force and (read.injected or read.source != "NONE"):
            raise InvalidConfigError(
                "force_no_memory forbids a memory-derived tensor reaching the decoder"
            )
        return decision, read

    def probe(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Read-only continuation from current canonical state. Does not commit."""
        decoded = self.decoder.forward(input_ids)
        _decision, _read = self._governed_read(decoded.hidden)
        _ = self.fast_plastic.read(decoded.hidden, self.state.F)
        self.decoder.assert_still_frozen()
        return decoded.logits

    def step(self, input_ids: torch.Tensor) -> ChassisOutput:
        """No-op full-chassis transition. Memory is not trained or written."""
        parent_hash = hash_state(self.state)
        decoded = self.decoder.forward(input_ids)
        self.workspace = Workspace(
            input_ids=input_ids.detach(),
            hidden=decoded.hidden,
            logits=decoded.logits,
            token_history=input_ids.detach().cpu().reshape(-1).tolist(),
            generated_ids=None,
            past_key_values=None,
        )
        decision, read = self._governed_read(decoded.hidden)
        _ = self.fast_plastic.read(decoded.hidden, self.state.F)
        proposal = self.router.route(decoded.hidden, self.state.E)
        bank_proposal = self.episodic.propose_write(decoded.hidden, self.state.E)
        self.write_proposal = proposal if proposal.candidate_keys is not None else bank_proposal
        admitted = self.admission.admit(self.write_proposal)
        _ = self.context.step(decoded.hidden, self.state.S)
        retained_e = self.retention.retain(self.state.E)
        _ = retained_e
        committed = self.consolidator.commit(self.state, admitted)
        updated_f = self.fast_plastic.update(decoded.hidden, committed.F)
        committed.F = updated_f
        committed.R_state = decision.r_state
        child = committed.with_parent(parent_hash, increment=True)
        sanitation = self._boundary_sanitize(child)
        self.state = child
        child_hash = hash_state(child)
        self.decoder.assert_still_frozen()
        assert_no_backbone_grads(self.decoder.module, context="IntegratedChassis")
        census = census_state(child, undeclared=self.hidden_carrier_scan())
        trace = BoundaryTrace(
            parent_hash=parent_hash,
            child_hash=child_hash,
            serialized_bytes_by_class=census.serialized_bytes_by_class,
            logical_bytes_by_class=census.logical_bytes_by_class,
            process_id=_pid(),
            sanitation_result="PASS" if sanitation.ok else "FAIL",
            hidden_carrier_scan=census.hidden_carrier_scan,
            feature_flags=self.config.flags.as_dict(),
            intervention_id=child.metadata.get("intervention_id"),
            read=empty_read_trace(source=decision.source),
            write=empty_write_trace(),
        )
        return ChassisOutput(
            logits=decoded.logits,
            state=child,
            parent_hash=parent_hash,
            child_hash=child_hash,
            sanitation=sanitation,
            decision=decision,
            read=read,
            trace=trace,
        )


def build_noop_chassis(
    config: ChassisConfig,
    *,
    state: IntegratedMemoryState | None = None,
    decoder: FrozenDecoder | None = None,
) -> IntegratedChassis:
    frozen = decoder if decoder is not None else build_tiny_gpt2(config.backbone)
    return IntegratedChassis(config, frozen, state=state)


def _pid() -> int:
    import os

    return int(os.getpid())
