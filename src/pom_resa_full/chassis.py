"""Integrated no-op memory chassis: frozen decoder + disabled capability modules."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import torch

from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.frozen_decoder import FrozenDecoder, build_tiny_gpt2
from pom_resa_full.backbone.memory_interface import (
    MemoryInterface,
    MemoryReadResult,
    NoOpMemoryInterface,
)
from pom_resa_full.backbone.read_interfaces import build_memory_interface
from pom_resa_full.config import ChassisConfig, FeatureFlags
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.interventions.runtime import RuntimeOverrides, apply_runtime_kind
from pom_resa_full.memory.admission import NoOpAdmission
from pom_resa_full.memory.consolidator import NoOpConsolidator
from pom_resa_full.memory.context_state import NoOpContextState
from pom_resa_full.memory.episodic_bank import NoOpEpisodicBank
from pom_resa_full.memory.fast_plastic import NoOpFastPlastic
from pom_resa_full.memory.governance import (
    AlwaysUseEGovernance,
    GovernanceDecision,
    NoOpMemoryGovernance,
    assert_force_no_memory_honored,
)
from pom_resa_full.memory.metadata import NoOpMetadataStore
from pom_resa_full.memory.pattern_sep import PatternSeparator
from pom_resa_full.memory.retention import NoOpRetention
from pom_resa_full.memory.sparse_router import NoOpSparseRouter
from pom_resa_full.state.census import census_state, scan_undeclared_tensors
from pom_resa_full.state.hashing import domain_hash, hash_state, hash_tensor_map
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
from pom_resa_full.telemetry.traces import (
    BoundaryTrace,
    ReadTrace,
    StateTrace,
    empty_read_trace,
    empty_write_trace,
)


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
        memory_interface: MemoryInterface | None = None,
        governance: NoOpMemoryGovernance | AlwaysUseEGovernance | None = None,
        pattern_sep: PatternSeparator | None = None,
    ) -> None:
        self.config = config
        self.decoder = decoder
        if memory_interface is None:
            self.memory_interface: MemoryInterface = NoOpMemoryInterface()
        else:
            self.memory_interface = memory_interface
        self.episodic = NoOpEpisodicBank()
        self.router = NoOpSparseRouter()
        self.consolidator = NoOpConsolidator()
        self.context = NoOpContextState()
        if governance is None:
            self.governance: NoOpMemoryGovernance | AlwaysUseEGovernance = NoOpMemoryGovernance()
        else:
            self.governance = governance
        self.metadata = NoOpMetadataStore()
        self.admission = NoOpAdmission()
        self.retention = NoOpRetention()
        self.fast_plastic = NoOpFastPlastic()
        self.pattern_sep = pattern_sep or PatternSeparator(
            enabled=config.reader.p_sep_enabled,
            geometry_failure_authorized=config.reader.geometry_failure_authorized,
        )
        self.state = state if state is not None else empty_state(work_package=config.work_package)
        self.workspace: Workspace | None = None
        self.write_proposal: WriteProposal | None = None
        self.runtime = RuntimeOverrides()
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
            "pattern_sep",
            "runtime",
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
            "pattern_sep": self.pattern_sep.variant,
        }

    def effective_flags(self) -> FeatureFlags:
        return self.runtime.merge(self.config.flags)

    def apply_intervention(self, kind: str, **payload: str) -> str:
        return apply_runtime_kind(self.runtime, kind, **payload)

    def _logits_from_read(
        self, decoded_logits: torch.Tensor, read: MemoryReadResult
    ) -> torch.Tensor:
        if read.logits is not None:
            return read.logits
        if read.injected:
            return self.decoder.decode_logits(read.hidden)
        return decoded_logits

    def _read_trace(self, decision: GovernanceDecision, read: MemoryReadResult) -> ReadTrace:
        if read.trace is not None:
            return read.trace
        return empty_read_trace(source=decision.source, interface=self.memory_interface.variant)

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

    def _governed_read(
        self, hidden: torch.Tensor, *, input_ids: torch.Tensor | None = None
    ) -> tuple[GovernanceDecision, MemoryReadResult]:
        """Apply governance then the memory interface. Decoder is not re-entered except kv_prefix.

        ``force_no_memory`` forces NONE at governance. Write/update path is
        unchanged by this override. Fast-plastic read output is discarded and
        must not be supplied as a decoder input.
        """
        force = self.effective_flags().force_no_memory
        decision = self.governance.decide(hidden, self.state, force_no_memory=force)
        assert_force_no_memory_honored(decision, force_no_memory=force)
        query = self.pattern_sep.project(hidden)
        read = self.memory_interface.read(
            query, self.state, decision, decoder=self.decoder, input_ids=input_ids
        )
        if force and (read.injected or read.source != "NONE"):
            raise InvalidConfigError(
                "force_no_memory forbids a memory-derived tensor reaching the decoder"
            )
        return decision, read

    def probe(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Read-only continuation from current canonical state. Does not commit."""
        decoded = self.decoder.forward(input_ids)
        decision, read = self._governed_read(decoded.hidden, input_ids=input_ids)
        _ = decision
        _ = self.fast_plastic.read(decoded.hidden, self.state.F)
        if read.ephemeral_prefix is not None:
            self.workspace = Workspace(ephemeral_prefix=read.ephemeral_prefix)
            self.workspace = destroy_workspace(self.workspace)
        self.decoder.assert_still_frozen()
        return self._logits_from_read(decoded.logits, read)

    def step(self, input_ids: torch.Tensor) -> ChassisOutput:
        """Chassis transition. Oracle/reader path does not train a writer."""
        parent = self.state.clone()
        parent_hash = hash_state(parent)
        flags = self.effective_flags()
        before_trace = _state_trace(parent)
        decoded = self.decoder.forward(input_ids)
        self.workspace = Workspace(
            input_ids=input_ids.detach(),
            hidden=decoded.hidden,
            logits=decoded.logits,
            token_history=input_ids.detach().cpu().reshape(-1).tolist(),
            generated_ids=None,
            past_key_values=None,
            ephemeral_prefix=None,
        )
        decision, read = self._governed_read(decoded.hidden, input_ids=input_ids)
        if read.ephemeral_prefix is not None:
            self.workspace.ephemeral_prefix = read.ephemeral_prefix
        logits = self._logits_from_read(decoded.logits, read)
        _ = self.fast_plastic.read(decoded.hidden, self.state.F)
        proposal = self.router.route(decoded.hidden, self.state.E)
        bank_proposal = self.episodic.propose_write(decoded.hidden, self.state.E)
        self.write_proposal = proposal if proposal.candidate_keys is not None else bank_proposal
        admitted = self.admission.admit(self.write_proposal)
        _ = self.context.step(decoded.hidden, self.state.S)
        retained_e = self.retention.retain(self.state.E)
        _ = retained_e
        committed = self.consolidator.commit(self.state, admitted)
        if flags.freeze_E_writes:
            committed.E = parent.E.clone() if parent.E is not None else None
        if flags.freeze_S:
            committed.S = parent.S.clone() if parent.S is not None else None
        if flags.freeze_F:
            committed.F = parent.F.clone() if parent.F is not None else None
        else:
            updated_f = self.fast_plastic.update(decoded.hidden, committed.F)
            committed.F = updated_f
        committed.R_state = decision.r_state
        if flags.restore_pre_event_state:
            committed.E = parent.E.clone() if parent.E is not None else None
            committed.S = parent.S.clone() if parent.S is not None else None
            committed.F = parent.F.clone() if parent.F is not None else None
            committed.R_state = parent.R_state.clone() if parent.R_state is not None else None
        child = committed.with_parent(parent_hash, increment=True)
        if self.runtime.intervention_id is not None:
            child.metadata = {**child.metadata, "intervention_id": self.runtime.intervention_id}
        sanitation = self._boundary_sanitize(child)
        self.state = child
        child_hash = hash_state(child)
        self.decoder.assert_still_frozen()
        assert_no_backbone_grads(self.decoder.module, context="IntegratedChassis")
        census = census_state(child, undeclared=self.hidden_carrier_scan())
        after_trace = _state_trace(child)
        after_trace.e_before_hash = before_trace.e_after_hash
        after_trace.e_before_norm = before_trace.e_after_norm
        after_trace.s_before_hash = before_trace.s_after_hash
        after_trace.s_before_norm = before_trace.s_after_norm
        after_trace.f_before_hash = before_trace.f_after_hash
        after_trace.f_before_norm = before_trace.f_after_norm
        after_trace.r_before_hash = before_trace.r_after_hash
        after_trace.r_before_norm = before_trace.r_after_norm
        counts = self.decoder.parameter_counts()
        trace = BoundaryTrace(
            parent_hash=parent_hash,
            child_hash=child_hash,
            serialized_bytes_by_class=census.serialized_bytes_by_class,
            logical_bytes_by_class=census.logical_bytes_by_class,
            process_id=_pid(),
            sanitation_result="PASS" if sanitation.ok else "FAIL",
            hidden_carrier_scan=census.hidden_carrier_scan,
            feature_flags=flags.as_dict(),
            intervention_id=child.metadata.get("intervention_id") or self.runtime.intervention_id,
            read=self._read_trace(decision, read),
            write=empty_write_trace(),
            state=after_trace,
        )
        trace.training.trainable_parameter_count = counts["trainable"]
        trace.training.frozen_parameter_count = counts["frozen"]
        return ChassisOutput(
            logits=logits,
            state=child,
            parent_hash=parent_hash,
            child_hash=child_hash,
            sanitation=sanitation,
            decision=decision,
            read=read,
            trace=trace,
        )


def _component_hash(name: str, component: object | None) -> str | None:
    if component is None:
        return None
    tensors = getattr(component, "tensor_map", None)
    if tensors is None:
        return None
    mapping = tensors()
    blob = {k: v for k, v in hash_tensor_map(mapping).items()}
    payload = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return domain_hash(f"class.{name}", payload)


def _component_norm(component: object | None) -> float | None:
    if component is None:
        return None
    tensors = getattr(component, "tensor_map", None)
    if tensors is None:
        return None
    total = 0.0
    for tensor in tensors().values():
        piece = float(tensor.detach().float().norm().item())
        total += piece * piece
    return float(total**0.5)


def _state_trace(state: IntegratedMemoryState) -> StateTrace:
    return StateTrace(
        e_after_hash=_component_hash("E", state.E),
        e_after_norm=_component_norm(state.E),
        s_after_hash=_component_hash("S", state.S),
        s_after_norm=_component_norm(state.S),
        f_after_hash=_component_hash("F", state.F),
        f_after_norm=_component_norm(state.F),
        r_after_hash=_component_hash("R_state", state.R_state),
        r_after_norm=_component_norm(state.R_state),
    )


def build_chassis(
    config: ChassisConfig,
    *,
    state: IntegratedMemoryState | None = None,
    decoder: FrozenDecoder | None = None,
    memory_interface: MemoryInterface | None = None,
) -> IntegratedChassis:
    frozen = decoder if decoder is not None else build_tiny_gpt2(config.backbone)
    interface = (
        memory_interface if memory_interface is not None else build_memory_interface(config.reader)
    )
    if config.reader.interface == "noop":
        governance: NoOpMemoryGovernance | AlwaysUseEGovernance = NoOpMemoryGovernance()
    else:
        governance = AlwaysUseEGovernance()
    pattern_sep = PatternSeparator(
        enabled=config.reader.p_sep_enabled,
        geometry_failure_authorized=config.reader.geometry_failure_authorized,
    )
    return IntegratedChassis(
        config,
        frozen,
        state=state,
        memory_interface=interface,
        governance=governance,
        pattern_sep=pattern_sep,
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
