"""Byte census of declared canonical state and undeclared tensor/buffer scan."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from pom_resa_full.state.hashing import hash_state, tensor_raw_bytes
from pom_resa_full.state.schema import IntegratedMemoryState
from pom_resa_full.state.serializer import STATE_JSON_NAME, TENSORS_NAME

STATIC_PARAM_PREFIXES = ("decoder.", "backbone.")


@dataclass
class TensorCensus:
    name: str
    shape: list[int]
    dtype: str
    logical_bytes: int
    device: str
    declared: bool


@dataclass
class StateCensus:
    schema_version: str
    state_hash: str
    lineage_parent_hash: str
    transition_index: int
    present: dict[str, bool]
    logical_bytes_by_class: dict[str, int]
    serialized_bytes_by_class: dict[str, int]
    total_logical_bytes: int
    total_serialized_bytes: int
    tensors: list[TensorCensus]
    undeclared: list[str]
    hidden_carrier_scan: str
    notes: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


def _class_of(name: str) -> str:
    if name.startswith("E."):
        return "E"
    if name.startswith("S."):
        return "S"
    if name.startswith("F."):
        return "F"
    if name.startswith("R_state."):
        return "R_state"
    return "other"


def logical_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def census_state(
    state: IntegratedMemoryState,
    *,
    snapshot_dir: Path | None = None,
    undeclared: list[str] | None = None,
    hidden_carrier_scan: str = "not_run",
) -> StateCensus:
    tensors = state.tensor_map()
    by_class = {"E": 0, "S": 0, "F": 0, "R_state": 0, "other": 0}
    records: list[TensorCensus] = []
    for name, tensor in sorted(tensors.items()):
        nbytes = logical_bytes(tensor)
        by_class[_class_of(name)] += nbytes
        records.append(
            TensorCensus(
                name=name,
                shape=list(tensor.shape),
                dtype=str(tensor.dtype).replace("torch.", ""),
                logical_bytes=nbytes,
                device=str(tensor.device),
                declared=True,
            )
        )
    serialized = {"E": 0, "S": 0, "F": 0, "R_state": 0, "json": 0, "safetensors": 0}
    total_serialized = 0
    if snapshot_dir is not None:
        json_path = snapshot_dir / STATE_JSON_NAME
        tensor_path = snapshot_dir / TENSORS_NAME
        if json_path.is_file():
            serialized["json"] = json_path.stat().st_size
            total_serialized += serialized["json"]
        if tensor_path.is_file():
            serialized["safetensors"] = tensor_path.stat().st_size
            total_serialized += serialized["safetensors"]
        # Attribute safetensors bytes to classes by logical share when present.
        logical_total = sum(by_class[k] for k in ("E", "S", "F", "R_state"))
        st_bytes = serialized["safetensors"]
        if logical_total > 0 and st_bytes > 0:
            for cls in ("E", "S", "F", "R_state"):
                serialized[cls] = int(st_bytes * (by_class[cls] / logical_total))
    undeclared_list = list(undeclared or [])
    scan = hidden_carrier_scan
    if undeclared_list and scan == "not_run":
        scan = "FAIL"
    elif not undeclared_list and scan == "not_run":
        scan = "PASS_declared_only"
    return StateCensus(
        schema_version=state.schema_version,
        state_hash=hash_state(state),
        lineage_parent_hash=state.lineage_parent_hash,
        transition_index=state.transition_index,
        present=state.present(),
        logical_bytes_by_class={k: by_class[k] for k in ("E", "S", "F", "R_state")},
        serialized_bytes_by_class=serialized,
        total_logical_bytes=sum(by_class[k] for k in ("E", "S", "F", "R_state")),
        total_serialized_bytes=total_serialized,
        tensors=records,
        undeclared=undeclared_list,
        hidden_carrier_scan=scan,
    )


def collect_module_tensors(module: nn.Module, *, prefix: str) -> dict[str, torch.Tensor]:
    found: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters(recurse=True):
        found[f"{prefix}.param.{name}"] = param.detach()
    for name, buf in module.named_buffers(recurse=True):
        found[f"{prefix}.buffer.{name}"] = buf.detach()
    return found


def scan_undeclared_tensors(
    named_tensors: dict[str, torch.Tensor],
    *,
    declared: set[str],
    allowed_static_prefixes: tuple[str, ...] = STATIC_PARAM_PREFIXES,
) -> list[str]:
    """Return names that look like trajectory carriers but are not declared."""
    undeclared: list[str] = []
    for name, tensor in named_tensors.items():
        if name in declared:
            continue
        if any(name.startswith(p) for p in allowed_static_prefixes):
            continue
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.numel() == 0:
            continue
        undeclared.append(name)
    return sorted(undeclared)


def proof_bytes_match(left: torch.Tensor, right: torch.Tensor) -> bool:
    return tensor_raw_bytes(left) == tensor_raw_bytes(right)
