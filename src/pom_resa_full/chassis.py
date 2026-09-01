"""Integrated no-op memory chassis: frozen decoder + disabled capability modules."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import torch

from pom_resa_full.backbone.freeze import assert_no_backbone_grads
from pom_resa_full.backbone.frozen_decoder import FrozenDecoder, build_decoder
from pom_resa_full.backbone.memory_interface import (
    MemoryInterface,
    MemoryReadResult,
    NoOpMemoryInterface,
)
from pom_resa_full.backbone.read_interfaces import build_memory_interface
from pom_resa_full.config import (
    ChassisConfig,
    ConsolidatorSpec,
    FeatureFlags,
    FOperatorSpec,
    SOperatorSpec,
    WriterSpec,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.interventions.runtime import RuntimeOverrides, apply_runtime_kind
from pom_resa_full.memory.admission import (
    AdmissionPolicy,
    AlwaysWriteAdmission,
    NoOpAdmission,
    WriteIntent,
    admission_features,
)
from pom_resa_full.memory.consolidator import (
    Consolidator,
    DeterministicThresholdConsolidator,
    FixedRawCommit,
    LearnedBoundaryConsolidator,
    NoOpConsolidator,
)
from pom_resa_full.memory.context_state import GDN2ContextState, NoOpContextState
from pom_resa_full.memory.episodic_bank import NoOpEpisodicBank, SparseEpisodicBank
from pom_resa_full.memory.evidence import (
    EvidencePacket,
    assert_no_value_injection_in_packet,
    build_evidence_packet,
)
from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic, NoOpFastPlastic
from pom_resa_full.memory.governance import (
    AlwaysUseEGovernance,
    GovernanceDecision,
    MemoryGovernance,
    NoOpMemoryGovernance,
    SelectiveUseGovernance,
    StatelessTrustGovernance,
    assert_force_no_memory_honored,
)
from pom_resa_full.memory.kv_writer import MatchedKVWriter, NoOpKVWriter
from pom_resa_full.memory.metadata import NoOpMetadataStore
from pom_resa_full.memory.pattern_sep import PatternSeparator
from pom_resa_full.memory.retention import (
    NoOpRetention,
    RetentionPolicy,
    assert_capacity_bound,
    at_capacity,
    evict_slot,
    next_write_seq,
    stamp_strength,
)
from pom_resa_full.memory.sparse_router import (
    FirstEmptyRouter,
    IndependentScoreTopKRouter,
    NoOpSparseRouter,
    SparseRouter,
    routing_entropy,
)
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
from pom_resa_full.state.schema import (
    ContextState,
    IntegratedMemoryState,
    copy_episodic,
    empty_context,
    empty_episodic,
    empty_fast_plastic,
    empty_state,
)
from pom_resa_full.telemetry.traces import (
    BoundaryTrace,
    ReadTrace,
    StateTrace,
    WriteTrace,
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
        governance: MemoryGovernance | None = None,
        pattern_sep: PatternSeparator | None = None,
        writer: MatchedKVWriter | NoOpKVWriter | None = None,
        router: SparseRouter | None = None,
        consolidator: Consolidator | None = None,
        writer_spec: WriterSpec | None = None,
        consolidator_spec: ConsolidatorSpec | None = None,
        s_operator: SOperatorSpec | None = None,
        f_operator: FOperatorSpec | None = None,
    ) -> None:
        self.config = config
        self.decoder = decoder
        self.writer_spec = writer_spec or WriterSpec()
        self.consolidator_spec = consolidator_spec or ConsolidatorSpec()
        self.s_operator = s_operator or SOperatorSpec()
        self.f_operator = f_operator or FOperatorSpec()
        if memory_interface is None:
            self.memory_interface: MemoryInterface = NoOpMemoryInterface()
        else:
            self.memory_interface = memory_interface
        if config.flags.enable_E:
            self.episodic: SparseEpisodicBank | NoOpEpisodicBank = SparseEpisodicBank()
            if router is None:
                if self.writer_spec.router == "first_empty":
                    self.router: SparseRouter = FirstEmptyRouter(
                        n_slots=config.episodic.n_slots,
                        top_k=self.writer_spec.top_k,
                    )
                else:
                    self.router = IndependentScoreTopKRouter(
                        hidden_dim=config.episodic.key_dim,
                        n_slots=config.episodic.n_slots,
                        top_k=self.writer_spec.top_k,
                    )
            else:
                self.router = router
            self.consolidator: Consolidator
            if consolidator is not None:
                self.consolidator = consolidator
            elif config.flags.enable_Cpsi:
                if self.consolidator_spec.kind == "deterministic_threshold":
                    self.consolidator = DeterministicThresholdConsolidator(
                        match_min_cosine=self.consolidator_spec.match_min_cosine,
                        allow_global_rewrite=self.consolidator_spec.allow_global_rewrite,
                        research_provenance=self.consolidator_spec.research_provenance,
                        max_touched=self.consolidator_spec.max_touched,
                    )
                else:
                    self.consolidator = LearnedBoundaryConsolidator(
                        match_scale=self.consolidator_spec.match_scale,
                        match_bias=self.consolidator_spec.match_bias,
                        residual_scale=self.consolidator_spec.residual_scale,
                        gate_threshold=self.consolidator_spec.gate_threshold,
                        match_min_cosine=self.consolidator_spec.match_min_cosine,
                        allow_global_rewrite=self.consolidator_spec.allow_global_rewrite,
                        research_provenance=self.consolidator_spec.research_provenance,
                        max_touched=self.consolidator_spec.max_touched,
                    )
            else:
                self.consolidator = FixedRawCommit()
            self.admission: AdmissionPolicy = AlwaysWriteAdmission()
            self.writer: MatchedKVWriter | NoOpKVWriter = writer or MatchedKVWriter(
                value_scale=self.writer_spec.value_scale
            )
        else:
            self.episodic = NoOpEpisodicBank()
            self.router = router if router is not None else NoOpSparseRouter()
            self.consolidator = NoOpConsolidator()
            self.admission = NoOpAdmission()
            self.writer = writer if writer is not None else NoOpKVWriter()
        if config.flags.enable_S:
            self.context: GDN2ContextState | NoOpContextState = GDN2ContextState(
                input_dim=decoder.hidden_dim(),
                state_dim=config.context.hidden_dim,
                n_contexts=self.s_operator.n_contexts,
                erase_init_bias=self.s_operator.erase_init_bias,
                write_init_bias=self.s_operator.write_init_bias,
            )
            self.context.to(decoder.device)
            self.context.freeze_query_bias()
        else:
            self.context = NoOpContextState()
        if governance is None:
            self.governance: MemoryGovernance = NoOpMemoryGovernance()
        else:
            self.governance = governance
        if isinstance(self.governance, (StatelessTrustGovernance, SelectiveUseGovernance)):
            self.governance.to(decoder.device)
        self.metadata = NoOpMetadataStore()
        self.retention: RetentionPolicy = NoOpRetention()
        self.capacity_slots = int(config.episodic.n_slots)
        if config.flags.enable_F:
            spec = config.fast_plastic
            self.fast_plastic: MoNeDeltaFastPlastic | NoOpFastPlastic = MoNeDeltaFastPlastic(
                input_dim=decoder.hidden_dim(),
                n_layers=spec.n_layers,
                rank=spec.rank,
                hidden_dim=spec.hidden_dim,
                eta=self.f_operator.eta,
                momentum_beta=self.f_operator.momentum_beta,
                nesterov=self.f_operator.nesterov,
                acc_mix=self.f_operator.acc_mix,
                lr_decay=self.f_operator.lr_decay,
                value_scale=self.f_operator.value_scale,
                projection_seed=self.f_operator.projection_seed,
                l2_eps=self.f_operator.l2_eps,
            )
            self.fast_plastic.to(decoder.device)
        else:
            self.fast_plastic = NoOpFastPlastic()
        self.pattern_sep = pattern_sep or PatternSeparator(
            enabled=config.reader.p_sep_enabled,
            geometry_failure_authorized=config.reader.geometry_failure_authorized,
        )
        if state is None:
            state = empty_state(work_package=config.work_package)
        if config.flags.enable_E and state.E is None:
            state.E = empty_episodic(
                n_slots=config.episodic.n_slots,
                key_dim=config.episodic.key_dim,
                value_dim=config.episodic.value_dim,
                dtype=torch.float32,
                kv_dtype=_episodic_kv_dtype(config.episodic.dtype),
            )
        if config.flags.enable_S and state.S is None:
            state.S = empty_context(
                hidden_dim=config.context.hidden_dim,
                dtype=torch.float32,
            )
        if config.flags.enable_F and state.F is None:
            spec = config.fast_plastic
            state.F = empty_fast_plastic(
                n_layers=spec.n_layers,
                rank=spec.rank,
                hidden_dim=spec.hidden_dim,
                dtype=torch.float32,
            )
        self.state = state
        self.workspace: Workspace | None = None
        self.write_proposal: WriteProposal | None = None
        self.runtime = RuntimeOverrides()
        self.slots_written: list[int] = []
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
            "capacity_slots",
            "fast_plastic",
            "pattern_sep",
            "runtime",
            "writer",
            "writer_spec",
            "consolidator_spec",
            "s_operator",
            "f_operator",
            "slots_written",
        }

    def module_variants(self) -> dict[str, str]:
        return {
            "memory_interface": self.memory_interface.variant,
            "episodic": self.episodic.variant,
            "router": self.router.variant,
            "writer": self.writer.variant,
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

    def reset_episodic(self) -> None:
        """Fresh empty E. Used at episode start; not a hidden carrier."""
        self.state.E = empty_episodic(
            n_slots=self.config.episodic.n_slots,
            key_dim=self.config.episodic.key_dim,
            value_dim=self.config.episodic.value_dim,
            dtype=torch.float32,
            kv_dtype=_episodic_kv_dtype(self.config.episodic.dtype),
        )
        self.slots_written = []

    def reset_context(self) -> None:
        """Fresh zero S. Used at episode start; not a hidden carrier."""
        if not self.config.flags.enable_S:
            self.state.S = None
            return
        self.state.S = empty_context(
            hidden_dim=self.config.context.hidden_dim,
            dtype=torch.float32,
        )

    def reset_fast_plastic(self) -> None:
        """Fresh zero F. Used at episode start; not a hidden carrier."""
        if not self.config.flags.enable_F:
            self.state.F = None
            return
        spec = self.config.fast_plastic
        self.state.F = empty_fast_plastic(
            n_layers=spec.n_layers,
            rank=spec.rank,
            hidden_dim=spec.hidden_dim,
            dtype=torch.float32,
        )

    def freeze_cpsi(self) -> None:
        """Preserve F04 Cpsi weights: no consolidator gradient/update."""
        for param in self.consolidator.parameters():
            param.requires_grad_(False)

    def observe_context(self, input_ids: torch.Tensor, *, persist: bool = True) -> ContextState:
        """Update S from current input without writing E. Hard boundary optional."""
        flags = self.effective_flags()
        if not flags.enable_S:
            raise InvalidConfigError("observe_context requires enable_S")
        if flags.freeze_S:
            if self.state.S is None:
                raise InvalidConfigError("freeze_S requires an existing S")
            return self.state.S
        phi = (
            self.decoder.embed(input_ids)
            if isinstance(self.context, GDN2ContextState)
            else self.decoder.forward(input_ids).hidden
        )
        decoded = self.decoder.forward(input_ids)
        self.workspace = Workspace(
            input_ids=input_ids.detach(),
            hidden=decoded.hidden,
            logits=decoded.logits,
            token_history=input_ids.detach().cpu().reshape(-1).tolist(),
        )
        new_s = self.context.step(phi, self.state.S)
        if new_s is None:
            raise InvalidConfigError("GDN2 step returned no S")
        self.state.S = new_s
        if persist:
            self.hard_boundary()
        else:
            self.workspace = destroy_workspace(self.workspace)
        return new_s

    def hard_boundary(self) -> None:
        """Logical hard reset: destroy W/P/KV/tokens; keep only canonical state."""
        self._materialize_compact_e()
        parent_hash = hash_state(self.state)
        child = self.state.with_parent(parent_hash, increment=True)
        self._boundary_sanitize(child)
        self.state = child
        self.decoder.assert_still_frozen()

    def _interference(self, new_key: torch.Tensor) -> dict[str, float]:
        if self.state.E is None:
            return {"max_cosine_occupied": 0.0, "n_occupied": 0.0}
        occ = [
            i
            for i in range(int(self.state.E.occupancy.numel()))
            if float(self.state.E.occupancy[i].item()) > 0.0
        ]
        if not occ:
            return {"max_cosine_occupied": 0.0, "n_occupied": 0.0}
        key = new_key.detach().float().cpu().reshape(-1)
        key = key / key.norm().clamp_min(1e-12)
        best = -1.0
        for i in occ:
            other = self.state.E.keys[i].detach().float().cpu().reshape(-1)
            other = other / other.norm().clamp_min(1e-12)
            best = max(best, float((key * other).sum().item()))
        return {"max_cosine_occupied": best, "n_occupied": float(len(occ))}

    def _materialize_compact_e(self) -> None:
        """Cast inherited K/V to the declared persistent dtype; destroy float32 mirrors.

        Occupancy/strength remain float32. Training may use higher-precision
        candidate K/V in WriteProposal P, which sanitation destroys at the
        boundary. Native 4096-d values are refused.
        """
        if self.state.E is None:
            return
        kv = _episodic_kv_dtype(self.config.episodic.dtype)
        e = self.state.E
        if int(e.keys.shape[-1]) != int(self.config.episodic.key_dim):
            raise InvalidConfigError("inherited E.keys are not canonical key_dim")
        if int(e.values.shape[-1]) != int(self.config.episodic.value_dim):
            raise InvalidConfigError("inherited E.values are not canonical value_dim")
        if e.keys.dtype != kv or e.values.dtype != kv:
            self.state.E = copy_episodic(
                e,
                keys=e.keys.detach().to(dtype=kv),
                values=e.values.detach().to(dtype=kv),
            )

    def freeze_router(self) -> None:
        """Preserve F03 router weights: no router gradient/update."""
        for param in self.router.parameters():
            param.requires_grad_(False)
        if isinstance(self.router, IndependentScoreTopKRouter):
            self.router.eval()

    def lesion_cpsi_to_raw_commit(self) -> FixedRawCommit:
        """Same-checkpoint Cpsi -> Fixed Raw Commit lesion. Does not copy weights."""
        raw = FixedRawCommit()
        self.consolidator = raw
        return raw

    def _write_trace(
        self,
        proposal: WriteProposal,
        before_e_checksum: str | None,
        *,
        touched: tuple[int, ...] | None = None,
        cpsi_delta: float = 0.0,
    ) -> WriteTrace:
        scores = proposal.slot_scores
        entropy = 0.0
        if scores is not None and self.state.E is not None:
            entropy = routing_entropy(scores, self.state.E.occupancy)
        slots = list(touched) if touched is not None else list(proposal.selected_slots)
        return WriteTrace(
            admission_score=float(self.admission.last_score),
            selected_slots=slots,
            candidate_k_present=proposal.candidate_keys is not None,
            candidate_v_present=proposal.candidate_values is not None,
            gate_values=[entropy],
            retention_score=float(self.retention.last_score),
            cpsi_delta=float(cpsi_delta),
            untouched_slot_checksum=before_e_checksum,
        )

    def commit_write(
        self,
        cue_ids: torch.Tensor,
        answer_token: int,
        *,
        memory_class: str | None = None,
        write_index: int | None = None,
        n_events: int | None = None,
    ) -> tuple[WriteProposal, dict[str, float], str, tuple[int, ...], float]:
        """Encode K/V from the write event, route Top-K, admit, then Cpsi/raw-commit."""
        if self.state.E is None:
            raise InvalidConfigError("commit_write requires E")
        flags = self.effective_flags()
        if flags.freeze_E_writes:
            return WriteProposal(), {"max_cosine_occupied": 0.0, "n_occupied": 0.0}, "", (), 0.0
        before = self.state.E.clone()
        checksums = self.episodic.untouched_checksum(before)
        key = self.writer.encode_key(self.decoder, cue_ids)
        value = self.writer.encode_value(self.decoder, int(answer_token))
        inter = self._interference(key)
        intent = WriteIntent(
            write_index=int(write_index or 0),
            n_events=int(n_events or 1),
            memory_class=str(memory_class or "episodic"),
            capacity_slots=int(self.capacity_slots),
        )
        features = admission_features(key=key, state=self.state.E, intent=intent)
        if not self.admission.should_admit(features):
            empty = WriteProposal()
            self.write_proposal = empty
            untouched = ",".join(checksums[i] for i in sorted(checksums))
            return empty, inter, untouched, (), 0.0
        if at_capacity(self.state.E, capacity_slots=int(self.capacity_slots)):
            if self.retention.is_noop():
                empty = WriteProposal()
                self.write_proposal = empty
                untouched = ",".join(checksums[i] for i in sorted(checksums))
                return empty, inter, untouched, (), 0.0
            victim = self.retention.select_victim(self.state.E, candidate_key=key)
            self.state = evict_slot(self.state, victim)
        assert self.state.E is not None
        occupancy_for_stamp = self.state.E.occupancy.clone()
        seq_source = self.state.E.clone()
        proposal = self.router.route(key, self.state.E, candidate_keys=key, candidate_values=value)
        admitted = self.admission.admit(proposal)
        committed = self.consolidator.commit(self.state, admitted)
        self.state = committed
        self._materialize_compact_e()
        self.write_proposal = admitted
        touched = self.consolidator.last_touched or tuple(int(s) for s in admitted.selected_slots)
        if flags.enable_retention and touched and self.state.E is not None:
            slot = int(touched[0])
            was_occupied = float(occupancy_for_stamp[slot].item()) > 0.0
            if (not was_occupied) or self.retention.restamp_on_revision():
                seq = next_write_seq(seq_source)
                stamp_strength(self.state.E, slot, memory_class=intent.memory_class, seq=seq)
            assert_capacity_bound(self.state.E, capacity_slots=int(self.capacity_slots))
        for slot in touched:
            self.slots_written.append(int(slot))
        untouched = ",".join(checksums[i] for i in sorted(checksums) if i not in set(touched))
        return admitted, inter, untouched, touched, float(self.consolidator.last_delta)

    def write_binding(
        self,
        cue_ids: torch.Tensor,
        answer_token: int,
        *,
        memory_class: str | None = None,
        write_index: int | None = None,
        n_events: int | None = None,
    ) -> ChassisOutput:
        """One-shot write then hard boundary. Does not probe."""
        parent = self.state.clone()
        parent_hash = hash_state(parent)
        flags = self.effective_flags()
        before_trace = _state_trace(parent)
        decoded = self.decoder.forward(cue_ids)
        self.workspace = Workspace(
            input_ids=cue_ids.detach(),
            hidden=decoded.hidden,
            logits=decoded.logits,
            token_history=cue_ids.detach().cpu().reshape(-1).tolist(),
        )
        decision, read = self._governed_read(
            decoded.hidden, input_ids=cue_ids, logits=decoded.logits
        )
        logits = self._logits_from_read(decoded.logits, read)
        proposal, _inter, untouched, touched, cpsi_delta = self.commit_write(
            cue_ids,
            answer_token,
            memory_class=memory_class,
            write_index=write_index,
            n_events=n_events,
        )
        write_trace = self._write_trace(proposal, untouched, touched=touched, cpsi_delta=cpsi_delta)
        child = self.state.with_parent(parent_hash, increment=True)
        sanitation = self._boundary_sanitize(child)
        self.state = child
        child_hash = hash_state(child)
        self.decoder.assert_still_frozen()
        assert_no_backbone_grads(self.decoder.module, context="IntegratedChassis.write_binding")
        census = census_state(child, undeclared=self.hidden_carrier_scan())
        after_trace = _state_trace(child)
        after_trace.e_before_hash = before_trace.e_after_hash
        after_trace.e_before_norm = before_trace.e_after_norm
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
            write=write_trace,
            state=after_trace,
        )
        n_router = sum(p.numel() for p in self.router.parameters() if p.requires_grad)
        n_cpsi = sum(p.numel() for p in self.consolidator.parameters() if p.requires_grad)
        trace.training.trainable_parameter_count = counts["trainable"] + n_router + n_cpsi
        trace.training.frozen_parameter_count = counts["frozen"]
        trace.training.detach_sites = ["hard_boundary", "workspace", "write_proposal"]
        trace.training.tbptt_horizon = 1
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

    def write_fast_binding(self, cue_ids: torch.Tensor, answer_token: int) -> ChassisOutput:
        """One-shot F association then hard boundary. Does not write E."""
        flags = self.effective_flags()
        if not flags.enable_F:
            raise InvalidConfigError("write_fast_binding requires enable_F")
        if flags.freeze_F:
            raise InvalidConfigError("write_fast_binding requires freeze_F false")
        from pom_resa_full.eval.oracle_payload import encode_value

        parent = self.state.clone()
        parent_hash = hash_state(parent)
        decoded = self.decoder.forward(cue_ids)
        self.workspace = Workspace(
            input_ids=cue_ids.detach(),
            hidden=decoded.hidden,
            logits=decoded.logits,
            token_history=cue_ids.detach().cpu().reshape(-1).tolist(),
        )
        decision, read = self._governed_read(
            decoded.hidden, input_ids=cue_ids, logits=decoded.logits
        )
        force = flags.force_no_memory
        logits = self._logits_with_f(decoded.hidden, decoded.logits, read, force_no_memory=force)
        value = encode_value(
            self.decoder, answer_token, value_scale=self.f_operator.value_scale
        ).to(device=decoded.hidden.device)
        updated = self.fast_plastic.update(decoded.hidden, self.state.F, value=value)
        self.state.F = updated
        child = self.state.with_parent(parent_hash, increment=True)
        sanitation = self._boundary_sanitize(child)
        self.state = child
        child_hash = hash_state(child)
        self.decoder.assert_still_frozen()
        assert_no_backbone_grads(
            self.decoder.module, context="IntegratedChassis.write_fast_binding"
        )
        census = census_state(child, undeclared=self.hidden_carrier_scan())
        after_trace = _state_trace(child)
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
        trace.training.detach_sites = ["hard_boundary", "workspace", "write_proposal"]
        trace.training.tbptt_horizon = 1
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

    def observe_fast(self, input_ids: torch.Tensor, *, value: torch.Tensor | None = None) -> None:
        """Update F from the current prefix without probing. Hard-boundary sanitizes."""
        flags = self.effective_flags()
        if not flags.enable_F:
            raise InvalidConfigError("observe_fast requires enable_F")
        if flags.freeze_F:
            return
        decoded = self.decoder.forward(input_ids)
        self.workspace = Workspace(
            input_ids=input_ids.detach(),
            hidden=decoded.hidden,
            logits=decoded.logits,
            token_history=input_ids.detach().cpu().reshape(-1).tolist(),
        )
        updated = self.fast_plastic.update(decoded.hidden, self.state.F, value=value)
        self.state.F = updated
        self.hard_boundary()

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
        self,
        hidden: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
    ) -> tuple[GovernanceDecision, MemoryReadResult]:
        """Apply governance then the memory interface. Decoder is not re-entered except kv_prefix.

        ``force_no_memory`` forces NONE at governance. Write/update path is
        unchanged by this override. Fast-plastic residual is applied after
        governance when ``enable_F`` is true and ``force_no_memory`` is false.
        """
        force = self.effective_flags().force_no_memory
        force_mem = bool(self.runtime.force_memory)
        from pom_resa_full.memory.fevg import FEVGGovernance

        if isinstance(self.governance, FEVGGovernance):
            if logits is None:
                raise InvalidConfigError(
                    "FEVG requires memory-free logits before candidate value injection"
                )
            packet, _selection = build_evidence_packet(hidden, logits, self.state)
            assert_no_value_injection_in_packet(packet)
            decision = self.governance.decide_from_packet(
                packet, self.state, force_no_memory=force, force_memory=force_mem
            )
        else:
            decision = self.governance.decide(
                hidden, self.state, force_no_memory=force, force_memory=force_mem
            )
        assert_force_no_memory_honored(decision, force_no_memory=force)
        query_hidden = hidden
        flags = self.effective_flags()
        if (
            flags.enable_context_gate
            and flags.enable_S
            and self.state.S is not None
            and isinstance(self.context, GDN2ContextState)
        ):
            bias = self.context.query_bias(self.state.S)
            query_hidden = hidden.clone()
            last = query_hidden[:, -1, :]
            query_hidden[:, -1, :] = last + bias.to(device=last.device, dtype=last.dtype)
        query = self.pattern_sep.project(query_hidden)
        read = self.memory_interface.read(
            query, self.state, decision, decoder=self.decoder, input_ids=input_ids
        )
        if force and (read.injected or read.source != "NONE"):
            raise InvalidConfigError(
                "force_no_memory forbids a memory-derived tensor reaching the decoder"
            )
        return decision, read

    def _logits_with_f(
        self,
        hidden: torch.Tensor,
        decoded_logits: torch.Tensor,
        read: MemoryReadResult,
        *,
        force_no_memory: bool,
    ) -> torch.Tensor:
        """Decode logits, then add the F residual when F is active and not forced off."""
        logits = self._logits_from_read(decoded_logits, read)
        flags = self.effective_flags()
        if not flags.enable_F or force_no_memory:
            return logits
        residual = self.fast_plastic.read(hidden, self.state.F)
        if residual is None:
            return logits
        patched = hidden.clone()
        last = patched[:, -1, :]
        patched[:, -1, :] = last + residual.to(device=last.device, dtype=last.dtype)
        return self.decoder.decode_logits(patched)

    def inspect_evidence_packet(
        self, input_ids: torch.Tensor
    ) -> tuple[EvidencePacket, torch.Tensor, torch.Tensor]:
        """Build a pre-injection EvidencePacket. Does not call the memory interface.

        Decoder forward is memory-free. Candidate selection uses occupied keys
        only. Selected E values are not mixed into hidden or logits.
        """
        decoded = self.decoder.forward(input_ids)
        packet, _selection = build_evidence_packet(decoded.hidden, decoded.logits, self.state)
        assert_no_value_injection_in_packet(packet)
        self.decoder.assert_still_frozen()
        return packet, decoded.hidden, decoded.logits

    def probe(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Read-only continuation from current canonical state. Does not commit."""
        decoded = self.decoder.forward(input_ids)
        decision, read = self._governed_read(
            decoded.hidden, input_ids=input_ids, logits=decoded.logits
        )
        _ = decision
        force = self.effective_flags().force_no_memory
        logits = self._logits_with_f(decoded.hidden, decoded.logits, read, force_no_memory=force)
        if read.ephemeral_prefix is not None:
            self.workspace = Workspace(ephemeral_prefix=read.ephemeral_prefix)
            self.workspace = destroy_workspace(self.workspace)
        self.decoder.assert_still_frozen()
        return logits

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
        decision, read = self._governed_read(
            decoded.hidden, input_ids=input_ids, logits=decoded.logits
        )
        if read.ephemeral_prefix is not None:
            self.workspace.ephemeral_prefix = read.ephemeral_prefix
        force = flags.force_no_memory
        logits = self._logits_with_f(decoded.hidden, decoded.logits, read, force_no_memory=force)
        write_trace = empty_write_trace()
        if flags.enable_E and not flags.freeze_E_writes and int(input_ids.shape[-1]) >= 1:
            cue = input_ids[:, :-1] if int(input_ids.shape[-1]) > 1 else input_ids
            answer = int(input_ids.reshape(-1)[-1].item())
            proposal, _, untouched, touched, cpsi_delta = self.commit_write(cue, answer)
            committed = self.state.clone()
            write_trace = self._write_trace(
                proposal, untouched, touched=touched, cpsi_delta=cpsi_delta
            )
        else:
            proposal = self.router.route(decoded.hidden, self.state.E)
            bank_proposal = self.episodic.propose_write(decoded.hidden, self.state.E)
            self.write_proposal = proposal if proposal.candidate_keys is not None else bank_proposal
            admitted = self.admission.admit(self.write_proposal)
            committed = self.consolidator.commit(self.state, admitted)
        prior_s = committed.S if committed.S is not None else self.state.S
        phi = (
            self.decoder.embed(input_ids)
            if isinstance(self.context, GDN2ContextState)
            else decoded.hidden
        )
        updated_s = self.context.step(phi, prior_s)
        if flags.enable_S:
            committed.S = updated_s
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
            write=write_trace,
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


def _episodic_kv_dtype(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    return torch.float32


def build_chassis(
    config: ChassisConfig,
    *,
    state: IntegratedMemoryState | None = None,
    decoder: FrozenDecoder | None = None,
    memory_interface: MemoryInterface | None = None,
    writer_spec: WriterSpec | None = None,
    router: SparseRouter | None = None,
    consolidator_spec: ConsolidatorSpec | None = None,
    s_operator: SOperatorSpec | None = None,
    f_operator: FOperatorSpec | None = None,
) -> IntegratedChassis:
    frozen = decoder if decoder is not None else build_decoder(config.backbone)
    interface = (
        memory_interface if memory_interface is not None else build_memory_interface(config.reader)
    )
    if config.reader.interface == "noop" and not config.flags.enable_E:
        governance: MemoryGovernance = NoOpMemoryGovernance()
    elif config.flags.enable_trust_gate:
        s_dim = config.context.hidden_dim if config.flags.enable_S else 0
        if config.work_package == "F09":
            governance = SelectiveUseGovernance(
                s_dim=s_dim,
                l2_eps=config.reader.l2_eps,
                allowed_sources=("NONE", "E"),
            )
        else:
            governance = StatelessTrustGovernance(s_dim=s_dim, l2_eps=config.reader.l2_eps)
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
        writer_spec=writer_spec,
        router=router,
        consolidator_spec=consolidator_spec,
        s_operator=s_operator,
        f_operator=f_operator,
    )


def build_noop_chassis(
    config: ChassisConfig,
    *,
    state: IntegratedMemoryState | None = None,
    decoder: FrozenDecoder | None = None,
) -> IntegratedChassis:
    frozen = decoder if decoder is not None else build_decoder(config.backbone)
    return IntegratedChassis(config, frozen, state=state)


def _pid() -> int:
    import os

    return int(os.getpid())
