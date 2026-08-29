"""Permanent telemetry schema (Roadmap §5).

Categories: state, read, write, boundary, training, resources, causal intervention.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StateTrace:
    e_before_hash: str | None = None
    e_after_hash: str | None = None
    e_before_norm: float | None = None
    e_after_norm: float | None = None
    s_before_hash: str | None = None
    s_after_hash: str | None = None
    s_before_norm: float | None = None
    s_after_norm: float | None = None
    f_before_hash: str | None = None
    f_after_hash: str | None = None
    f_before_norm: float | None = None
    f_after_norm: float | None = None
    r_before_hash: str | None = None
    r_after_hash: str | None = None
    r_before_norm: float | None = None
    r_after_norm: float | None = None


@dataclass
class ReadTrace:
    candidate_slots: list[int] = field(default_factory=list)
    candidate_sources: list[str] = field(default_factory=list)
    content_similarity: float | None = None
    context_score: float | None = None
    trust_score: float = 0.0
    null_score: float = 1.0
    selected_source: str = "NONE"
    selected_slots: list[int] = field(default_factory=list)
    injection_strength: float = 0.0
    injection_layer: int | None = None
    interface: str = "noop"


@dataclass
class WriteTrace:
    admission_score: float | None = None
    selected_slots: list[int] = field(default_factory=list)
    candidate_k_present: bool = False
    candidate_v_present: bool = False
    gate_values: list[float] = field(default_factory=list)
    retention_score: float | None = None
    cpsi_delta: float = 0.0
    untouched_slot_checksum: str | None = None


@dataclass
class TrainingTrace:
    loss_by_module: dict[str, float] = field(default_factory=dict)
    grad_norms: dict[str, float] = field(default_factory=dict)
    trainable_parameter_count: int = 0
    frozen_parameter_count: int = 0
    tbptt_horizon: int | None = None
    detach_sites: list[str] = field(default_factory=list)


@dataclass
class ResourceTrace:
    wall_time_s: float = 0.0
    accelerator_time_s: float = 0.0
    peak_vram_bytes: int = 0
    tokens_per_s: float = 0.0
    examples_per_s: float = 0.0
    charged_usd: float = 0.0
    failed_run_usd: float = 0.0


@dataclass
class InterventionTrace:
    intervention_id: str
    kind: str
    donor_hash: str | None = None
    sham_pair_id: str | None = None
    expected_endpoint: str | None = None
    observed_endpoint: str | None = None
    recipient_hash: str | None = None


@dataclass
class BoundaryTrace:
    parent_hash: str
    child_hash: str
    serialized_bytes_by_class: dict[str, int]
    logical_bytes_by_class: dict[str, int]
    process_id: int
    sanitation_result: str
    hidden_carrier_scan: str
    feature_flags: dict[str, bool]
    intervention_id: str | None = None
    read: ReadTrace = field(default_factory=ReadTrace)
    write: WriteTrace = field(default_factory=WriteTrace)
    state: StateTrace = field(default_factory=StateTrace)
    training: TrainingTrace = field(default_factory=TrainingTrace)
    resources: ResourceTrace = field(default_factory=ResourceTrace)
    intervention: InterventionTrace | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def empty_read_trace(*, source: str = "NONE", interface: str = "noop") -> ReadTrace:
    return ReadTrace(
        selected_source=source,
        null_score=1.0 if source == "NONE" else 0.0,
        interface=interface,
    )


def empty_write_trace() -> WriteTrace:
    return WriteTrace(cpsi_delta=0.0)


def empty_state_trace() -> StateTrace:
    return StateTrace()
