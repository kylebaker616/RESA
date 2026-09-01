"""Boundary consolidator Cpsi. F01/F03 use Fixed Raw Commit; F04 adds learned Cpsi."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.interventions.slot_swap import assert_untouched_slots
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.memory.currentness import (
    CURRENTNESS_EVENT_ORDINARY,
    CURRENTNESS_EVENT_REVISION_OVERWRITE,
    apply_write_currentness,
    touched_for_event,
)
from pom_resa_full.memory.provenance import ResearchProvenanceStore, tensor_sha
from pom_resa_full.state.sanitation import WriteProposal
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState, copy_episodic


@dataclass
class CommitReport:
    """Registered touched-set and Cpsi telemetry for one boundary commit."""

    touched_slots: tuple[int, ...]
    cpsi_delta: float
    revision: bool
    matched_slot: int | None
    match_cosine: float
    gate: float
    provenance_appended: int


def _as_rows(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    return tensor


def apply_slot_writes(
    state: IntegratedMemoryState,
    *,
    keys: torch.Tensor,
    values: torch.Tensor,
    slots: tuple[int, ...],
    touched: set[int],
    currentness_event: str = CURRENTNESS_EVENT_ORDINARY,
    superseded_slot: int | None = None,
) -> IntegratedMemoryState:
    """Write K/V into ``slots`` only. Fail if any other slot changes."""
    out = state.clone()
    if out.E is None:
        raise CanonicalStateError("slot writes require E")
    before = out.E.clone()
    if keys.ndim == 1:
        keys = keys.unsqueeze(0)
    if values.ndim == 1:
        values = values.unsqueeze(0)
    if keys.shape[0] != len(slots) or values.shape[0] != len(slots):
        raise CanonicalStateError("candidate K/V count must match write slots")
    expected_touched = touched_for_event(
        slots, event=currentness_event, superseded_slot=superseded_slot
    )
    if expected_touched - set(touched):
        raise CanonicalStateError(
            f"currentness touched {expected_touched} is not a subset of {touched}"
        )
    new_keys = out.E.keys.clone()
    new_values = out.E.values.clone()
    new_occ = out.E.occupancy.clone()
    new_str = out.E.strength.clone()
    for row, slot in enumerate(slots):
        new_keys[slot] = keys[row].detach().to(dtype=new_keys.dtype, device=new_keys.device)
        new_values[slot] = values[row].detach().to(dtype=new_values.dtype, device=new_values.device)
        new_occ[slot] = 1.0
        new_str[slot] = 1.0
    new_status = None
    status_kw: dict[str, torch.Tensor] = {}
    if out.E.slot_status is not None:
        new_status = apply_write_currentness(
            out.E,
            slots=slots,
            event=currentness_event,
            superseded_slot=superseded_slot,
        )
        status_kw["slot_status"] = new_status
    out.E = copy_episodic(
        out.E,
        keys=new_keys,
        values=new_values,
        occupancy=new_occ,
        strength=new_str,
        **status_kw,
    )
    assert_untouched_slots(before, out.E, touched=touched)
    return out


def slot_l2_delta(before: EpisodicState, after: EpisodicState, slots: tuple[int, ...]) -> float:
    total = 0.0
    for slot in slots:
        dk = after.keys[slot].float() - before.keys[slot].float()
        dv = after.values[slot].float() - before.values[slot].float()
        total += float(dk.norm().item()) + float(dv.norm().item())
    return total


class Consolidator:
    name = "consolidator"
    variant = VARIANT_NOOP
    last_report: CommitReport = CommitReport(
        touched_slots=(),
        cpsi_delta=0.0,
        revision=False,
        matched_slot=None,
        match_cosine=0.0,
        gate=0.0,
        provenance_appended=0,
    )

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def parameters(self) -> list[nn.Parameter]:
        return []

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        raise NotImplementedError

    @property
    def last_touched(self) -> tuple[int, ...]:
        return self.last_report.touched_slots

    @property
    def last_delta(self) -> float:
        return self.last_report.cpsi_delta


class NoOpConsolidator(Consolidator):
    """Explicit identity commit: proposal is ignored; E/S/F/R_state are cloned.

    This is the F01 stand-in for Fixed Raw Commit with an empty proposal.
    Untouched slots remain byte-identical.
    """

    variant = VARIANT_NOOP

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        _ = proposal
        self.last_report = CommitReport(
            touched_slots=(),
            cpsi_delta=0.0,
            revision=False,
            matched_slot=None,
            match_cosine=0.0,
            gate=0.0,
            provenance_appended=0,
        )
        return state.clone()


class FixedRawCommit(Consolidator):
    """Write admitted K/V into selected slots only. No learned transform.

    Untouched slots remain byte-identical. enable_Cpsi false uses this path.
    """

    variant = "fixed_raw_commit"

    def is_noop(self) -> bool:
        return False

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        out = state.clone()
        if proposal is None or not proposal.selected_slots:
            self.last_report = CommitReport(
                touched_slots=(),
                cpsi_delta=0.0,
                revision=False,
                matched_slot=None,
                match_cosine=0.0,
                gate=0.0,
                provenance_appended=0,
            )
            return out
        if out.E is None:
            raise CanonicalStateError("Fixed Raw Commit requires E")
        keys = _as_rows(proposal.candidate_keys)
        values = _as_rows(proposal.candidate_values)
        if keys is None or values is None:
            raise CanonicalStateError("Fixed Raw Commit requires candidate K/V")
        before = out.E.clone()
        slots = tuple(int(s) for s in proposal.selected_slots)
        event = proposal.currentness_event or CURRENTNESS_EVENT_ORDINARY
        superseded = proposal.superseded_slot
        touched = touched_for_event(slots, event=event, superseded_slot=superseded)
        out = apply_slot_writes(
            out,
            keys=keys,
            values=values,
            slots=slots,
            touched=touched,
            currentness_event=event,
            superseded_slot=superseded,
        )
        assert out.E is not None
        self.last_report = CommitReport(
            touched_slots=tuple(sorted(touched)),
            cpsi_delta=slot_l2_delta(before, out.E, slots),
            revision=False,
            matched_slot=None,
            match_cosine=0.0,
            gate=0.0,
            provenance_appended=0,
        )
        return out


def occupied_key_cosines(candidate_key: torch.Tensor, episodic: EpisodicState) -> torch.Tensor:
    """Cosine of ``candidate_key`` to every slot; unoccupied slots are -1."""
    key = candidate_key.detach().float().reshape(-1)
    key = key / key.norm().clamp_min(1e-12)
    keys = episodic.keys.detach().float()
    norms = keys.norm(dim=-1).clamp_min(1e-12)
    cos = (keys * key.unsqueeze(0)).sum(dim=-1) / norms
    occ = episodic.occupancy.detach().float() > 0
    masked: torch.Tensor = cos.masked_fill(~occ, -1.0)
    return masked


class LearnedBoundaryConsolidator(Consolidator):
    """F04 Cpsi: match-and-overwrite occupied keys, else Fixed Raw Commit.

    Gate is ``sigmoid(match_scale * cosine + match_bias)``, initialized so that
    near-identical keys revise in place and distinct keys take the router-selected
    empty slot (near raw commit). Residual scale starts at 0 (identity value).

    Research provenance records displaced slot bytes; it never deletes them.
    Unselected slots stay byte-identical unless they are in the registered
    touched-set. Global rewrite is fail-closed unless explicitly authorized.
    """

    variant = "learned_boundary"

    def __init__(
        self,
        *,
        match_scale: float = 400.0,
        match_bias: float = -398.0,
        residual_scale: float = 0.0,
        gate_threshold: float = 0.5,
        match_min_cosine: float = 0.9995,
        allow_global_rewrite: bool = False,
        research_provenance: bool = True,
        max_touched: int = 1,
    ) -> None:
        super().__init__()
        self.match_scale = nn.Parameter(torch.tensor(float(match_scale)))
        self.match_bias = nn.Parameter(torch.tensor(float(match_bias)))
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.gate_threshold = float(gate_threshold)
        self.match_min_cosine = float(match_min_cosine)
        self.allow_global_rewrite = bool(allow_global_rewrite)
        self.max_touched = int(max_touched)
        self.provenance = ResearchProvenanceStore() if research_provenance else None

    def is_noop(self) -> bool:
        return False

    def parameters(self) -> list[nn.Parameter]:
        return [self.match_scale, self.match_bias, self.residual_scale]

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "match_scale": self.match_scale.detach().cpu().contiguous(),
            "match_bias": self.match_bias.detach().cpu().contiguous(),
            "residual_scale": self.residual_scale.detach().cpu().contiguous(),
        }

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.match_scale.copy_(
                state_dict["match_scale"].reshape(()).to(self.match_scale.device)
            )
            self.match_bias.copy_(state_dict["match_bias"].reshape(()).to(self.match_bias.device))
            self.residual_scale.copy_(
                state_dict["residual_scale"].reshape(()).to(self.residual_scale.device)
            )

    def gate_loss(self, cosine: torch.Tensor) -> torch.Tensor:
        """Self-supervised gate: high cosine -> revise; low cosine -> raw commit."""
        cos = cosine.float().reshape(())
        logit = self.match_scale * cos + self.match_bias
        gate = torch.sigmoid(logit)
        target = (cos >= float(self.match_min_cosine)).to(dtype=gate.dtype)
        return torch.nn.functional.binary_cross_entropy(gate.clamp(1e-6, 1.0 - 1e-6), target)

    def _gate_value(self, cosine: float) -> float:
        logit = float(self.match_scale.detach().item()) * float(cosine) + float(
            self.match_bias.detach().item()
        )
        return float(torch.sigmoid(torch.tensor(logit)).item())

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        if proposal is None or proposal.candidate_keys is None or proposal.candidate_values is None:
            self.last_report = CommitReport(
                touched_slots=(),
                cpsi_delta=0.0,
                revision=False,
                matched_slot=None,
                match_cosine=0.0,
                gate=0.0,
                provenance_appended=0,
            )
            return state.clone()
        if state.E is None:
            raise CanonicalStateError("learned Cpsi requires E")
        keys = _as_rows(proposal.candidate_keys)
        values = _as_rows(proposal.candidate_values)
        assert keys is not None and values is not None
        candidate_key = keys[0]
        cosines = occupied_key_cosines(candidate_key, state.E)
        match_cosine = float(cosines.max().item()) if int(cosines.numel()) else -1.0
        matched_slot = int(cosines.argmax().item()) if match_cosine > -1.0 else None
        gate = self._gate_value(match_cosine) if matched_slot is not None else 0.0
        revise = (
            matched_slot is not None
            and gate > self.gate_threshold
            and match_cosine >= self.match_min_cosine
        )
        if revise and matched_slot is not None:
            return self._revise(
                state,
                keys=keys,
                values=values,
                matched_slot=matched_slot,
                match_cosine=match_cosine,
                gate=gate,
            )
        slots = tuple(int(s) for s in proposal.selected_slots)
        if not slots:
            self.last_report = CommitReport(
                touched_slots=(),
                cpsi_delta=0.0,
                revision=False,
                matched_slot=matched_slot,
                match_cosine=match_cosine,
                gate=gate,
                provenance_appended=0,
            )
            return state.clone()
        self._reject_global(slots)
        before = state.E.clone()
        event = proposal.currentness_event or CURRENTNESS_EVENT_ORDINARY
        superseded = proposal.superseded_slot
        touched = touched_for_event(slots, event=event, superseded_slot=superseded)
        out = apply_slot_writes(
            state,
            keys=keys,
            values=values,
            slots=slots,
            touched=touched,
            currentness_event=event,
            superseded_slot=superseded,
        )
        assert out.E is not None
        self.last_report = CommitReport(
            touched_slots=tuple(sorted(touched)),
            cpsi_delta=slot_l2_delta(before, out.E, slots),
            revision=False,
            matched_slot=matched_slot,
            match_cosine=match_cosine,
            gate=gate,
            provenance_appended=0,
        )
        return out

    def _revise(
        self,
        state: IntegratedMemoryState,
        *,
        keys: torch.Tensor,
        values: torch.Tensor,
        matched_slot: int,
        match_cosine: float,
        gate: float,
    ) -> IntegratedMemoryState:
        assert state.E is not None
        slots = (matched_slot,)
        self._reject_global(slots)
        before = state.E.clone()
        appended = 0
        if self.provenance is not None:
            self.provenance.append(
                {
                    "event": "revision_overwrite",
                    "slot": matched_slot,
                    "old_key_sha256": tensor_sha("E.keys", before.keys[matched_slot]),
                    "old_value_sha256": tensor_sha("E.values", before.values[matched_slot]),
                    "new_key_sha256": tensor_sha("E.keys", keys[0]),
                    "new_value_sha256": tensor_sha("E.values", values[0]),
                    "transition_index": state.transition_index,
                    "match_cosine": match_cosine,
                    "gate": gate,
                }
            )
            appended = 1
        old_v = before.values[matched_slot].to(dtype=values.dtype, device=values.device)
        residual = self.residual_scale.detach().to(dtype=values.dtype, device=values.device)
        committed_v = values[0] + residual * (values[0] - old_v)
        out = apply_slot_writes(
            state,
            keys=keys[:1],
            values=committed_v.unsqueeze(0),
            slots=slots,
            touched=set(slots),
            currentness_event=CURRENTNESS_EVENT_REVISION_OVERWRITE,
        )
        assert out.E is not None
        self.last_report = CommitReport(
            touched_slots=slots,
            cpsi_delta=slot_l2_delta(before, out.E, slots),
            revision=True,
            matched_slot=matched_slot,
            match_cosine=match_cosine,
            gate=gate,
            provenance_appended=appended,
        )
        return out

    def _reject_global(self, slots: tuple[int, ...]) -> None:
        unique = tuple(dict.fromkeys(slots))
        if self.allow_global_rewrite:
            return
        if len(unique) > self.max_touched:
            raise CanonicalStateError(
                "Cpsi global slot rewrite is not authorized "
                f"(touched={unique}; max_touched={self.max_touched})"
            )


class DeterministicThresholdConsolidator(Consolidator):
    """Adopted 8B Cpsi: cosine >= 0.9995 overwrites one matched slot, else raw commit.

    Learned three-scalar Cpsi parameter utility was NOT EARNED. This function is
    the prospective deployment candidate. The historical LearnedBoundaryConsolidator
    checkpoint remains an untouched artifact.
    """

    variant = "deterministic_threshold"

    def __init__(
        self,
        *,
        match_min_cosine: float = 0.9995,
        allow_global_rewrite: bool = False,
        research_provenance: bool = True,
        max_touched: int = 1,
    ) -> None:
        super().__init__()
        self.match_min_cosine = float(match_min_cosine)
        self.allow_global_rewrite = bool(allow_global_rewrite)
        self.max_touched = int(max_touched)
        self.provenance = ResearchProvenanceStore() if research_provenance else None

    def is_noop(self) -> bool:
        return False

    def parameters(self) -> list[nn.Parameter]:
        return []

    def commit(
        self, state: IntegratedMemoryState, proposal: WriteProposal | None
    ) -> IntegratedMemoryState:
        if proposal is None or proposal.candidate_keys is None or proposal.candidate_values is None:
            self.last_report = CommitReport(
                touched_slots=(),
                cpsi_delta=0.0,
                revision=False,
                matched_slot=None,
                match_cosine=0.0,
                gate=0.0,
                provenance_appended=0,
            )
            return state.clone()
        if state.E is None:
            raise CanonicalStateError("deterministic Cpsi requires E")
        keys = _as_rows(proposal.candidate_keys)
        values = _as_rows(proposal.candidate_values)
        assert keys is not None and values is not None
        candidate_key = keys[0]
        cosines = occupied_key_cosines(candidate_key, state.E)
        match_cosine = float(cosines.max().item()) if int(cosines.numel()) else -1.0
        matched_slot = int(cosines.argmax().item()) if match_cosine > -1.0 else None
        revise = matched_slot is not None and match_cosine >= self.match_min_cosine
        if revise and matched_slot is not None:
            return self._revise(
                state,
                keys=keys,
                values=values,
                matched_slot=matched_slot,
                match_cosine=match_cosine,
            )
        slots = tuple(int(s) for s in proposal.selected_slots)
        if not slots:
            self.last_report = CommitReport(
                touched_slots=(),
                cpsi_delta=0.0,
                revision=False,
                matched_slot=matched_slot,
                match_cosine=match_cosine,
                gate=0.0,
                provenance_appended=0,
            )
            return state.clone()
        self._reject_global(slots)
        before = state.E.clone()
        event = proposal.currentness_event or CURRENTNESS_EVENT_ORDINARY
        superseded = proposal.superseded_slot
        touched = touched_for_event(slots, event=event, superseded_slot=superseded)
        out = apply_slot_writes(
            state,
            keys=keys,
            values=values,
            slots=slots,
            touched=touched,
            currentness_event=event,
            superseded_slot=superseded,
        )
        assert out.E is not None
        self.last_report = CommitReport(
            touched_slots=tuple(sorted(touched)),
            cpsi_delta=slot_l2_delta(before, out.E, slots),
            revision=False,
            matched_slot=matched_slot,
            match_cosine=match_cosine,
            gate=0.0,
            provenance_appended=0,
        )
        return out

    def _revise(
        self,
        state: IntegratedMemoryState,
        *,
        keys: torch.Tensor,
        values: torch.Tensor,
        matched_slot: int,
        match_cosine: float,
    ) -> IntegratedMemoryState:
        assert state.E is not None
        slots = (matched_slot,)
        self._reject_global(slots)
        before = state.E.clone()
        appended = 0
        if self.provenance is not None:
            self.provenance.append(
                {
                    "event": "revision_overwrite",
                    "slot": matched_slot,
                    "old_key_sha256": tensor_sha("E.keys", before.keys[matched_slot]),
                    "old_value_sha256": tensor_sha("E.values", before.values[matched_slot]),
                    "new_key_sha256": tensor_sha("E.keys", keys[0]),
                    "new_value_sha256": tensor_sha("E.values", values[0]),
                    "transition_index": state.transition_index,
                    "match_cosine": match_cosine,
                    "gate": 0.0,
                    "kind": "deterministic_threshold",
                }
            )
            appended = 1
        out = apply_slot_writes(
            state,
            keys=keys[:1],
            values=values[:1],
            slots=slots,
            touched=set(slots),
            currentness_event=CURRENTNESS_EVENT_REVISION_OVERWRITE,
        )
        assert out.E is not None
        self.last_report = CommitReport(
            touched_slots=slots,
            cpsi_delta=slot_l2_delta(before, out.E, slots),
            revision=True,
            matched_slot=matched_slot,
            match_cosine=match_cosine,
            gate=1.0,
            provenance_appended=appended,
        )
        return out

    def _reject_global(self, slots: tuple[int, ...]) -> None:
        unique = tuple(dict.fromkeys(slots))
        if self.allow_global_rewrite:
            return
        if len(unique) > self.max_touched:
            raise CanonicalStateError(
                "Cpsi global slot rewrite is not authorized "
                f"(touched={unique}; max_touched={self.max_touched})"
            )
