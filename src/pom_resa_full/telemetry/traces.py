"""Permanent telemetry schema (Roadmap §5). F01 records state/boundary fields."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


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

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def empty_read_trace(*, source: str = "NONE") -> ReadTrace:
    return ReadTrace(selected_source=source, null_score=1.0 if source == "NONE" else 0.0)


def empty_write_trace() -> WriteTrace:
    return WriteTrace(cpsi_delta=0.0)
