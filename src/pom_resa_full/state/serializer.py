"""Deterministic safetensors + JSON serialization for IntegratedMemoryState."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pom_resa_full.errors import CanonicalStateError, UnknownStateFieldError
from pom_resa_full.state.hashing import hash_state, hash_tensor
from pom_resa_full.state.schema import (
    ALLOWED_JSON_KEYS,
    G01_8B_SCHEMA_VERSION,
    LEGACY_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    ContextState,
    ControllerState,
    EpisodicState,
    FastPlasticState,
    IntegratedMemoryState,
    validate_g01_8b_schema,
    validate_metadata,
)

STATE_JSON_NAME = "state.json"
TENSORS_NAME = "tensors.safetensors"

ALLOWED_TENSOR_NAMES = frozenset(
    {
        "E.keys",
        "E.values",
        "E.occupancy",
        "E.strength",
        "E.slot_status",
        "S.hidden",
        "F.fast_weights",
        "F.momentum",
        "F.update_acc",
        "F.step_counter",
        "R_state.hidden",
        "R_state.step_counter",
    }
)
LEGACY_TENSOR_NAMES = frozenset(name for name in ALLOWED_TENSOR_NAMES if name != "E.slot_status")


def allowed_tensor_names(schema_version: str) -> frozenset[str]:
    if schema_version == LEGACY_SCHEMA_VERSION:
        return LEGACY_TENSOR_NAMES
    return ALLOWED_TENSOR_NAMES


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float64": torch.float64,
        "int64": torch.int64,
        "int32": torch.int32,
        "bool": torch.bool,
    }
    if name not in mapping:
        raise UnknownStateFieldError(f"unsupported tensor dtype {name!r}")
    return mapping[name]


def _cpu_contiguous(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    ordered: dict[str, torch.Tensor] = {}
    for name in sorted(tensors):
        extra = name if name not in ALLOWED_TENSOR_NAMES else None
        if extra is not None:
            raise UnknownStateFieldError(f"undeclared tensor field {name!r}")
        ordered[name] = tensors[name].detach().cpu().contiguous()
    return ordered


def state_to_json_dict(state: IntegratedMemoryState) -> dict[str, Any]:
    tensors = state.tensor_map()
    tensor_meta = {
        name: {
            "dtype": _dtype_name(tensors[name].dtype),
            "shape": list(tensors[name].shape),
            "content_hash": hash_tensor(name, tensors[name]),
        }
        for name in sorted(tensors)
    }
    return {
        "schema_version": state.schema_version,
        "lineage_parent_hash": state.lineage_parent_hash,
        "transition_index": state.transition_index,
        "present": state.present(),
        "tensors": tensor_meta,
        "metadata": dict(sorted(state.metadata.items())),
        "work_package": state.work_package,
    }


def save_state(state: IntegratedMemoryState, directory: Path) -> Path:
    """Write deterministic JSON + optional safetensors into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    payload = state_to_json_dict(state)
    json_bytes = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    (directory / STATE_JSON_NAME).write_text(json_bytes, encoding="utf-8")
    tensors = _cpu_contiguous(state.tensor_map())
    tensor_path = directory / TENSORS_NAME
    if tensors:
        save_file(tensors, str(tensor_path))
    elif tensor_path.exists():
        tensor_path.unlink()
    return directory


def _require_present_tensors(present: dict[str, bool], tensors: dict[str, torch.Tensor]) -> None:
    expected_prefixes = {
        "E": "E.",
        "S": "S.",
        "F": "F.",
        "R_state": "R_state.",
    }
    for cls, prefix in expected_prefixes.items():
        names = [n for n in tensors if n.startswith(prefix)]
        if present.get(cls, False) and not names:
            raise CanonicalStateError(f"present[{cls}]=true but no tensors were serialized")
        if not present.get(cls, False) and names:
            raise CanonicalStateError(f"present[{cls}]=false but tensors {names} were found")


def _build_components(tensors: dict[str, torch.Tensor], *, schema_version: str) -> dict[str, Any]:
    components: dict[str, Any] = {"E": None, "S": None, "F": None, "R_state": None}
    e_names = [n for n in tensors if n.startswith("E.")]
    if e_names:
        required = ["E.keys", "E.values", "E.occupancy", "E.strength"]
        if schema_version in {SCHEMA_VERSION, G01_8B_SCHEMA_VERSION}:
            required.append("E.slot_status")
        missing = [n for n in required if n not in tensors]
        if missing:
            raise CanonicalStateError(f"incomplete E tensors: {missing}")
        omit_status = schema_version == LEGACY_SCHEMA_VERSION
        if omit_status and "E.slot_status" in tensors:
            raise UnknownStateFieldError("schema 0.1 must not include E.slot_status")
        components["E"] = EpisodicState(
            keys=tensors["E.keys"],
            values=tensors["E.values"],
            occupancy=tensors["E.occupancy"],
            strength=tensors["E.strength"],
            slot_status=None if omit_status else tensors["E.slot_status"],
            _omit_slot_status=omit_status,
        )
    if "S.hidden" in tensors:
        unexpected_s = [n for n in tensors if n.startswith("S.") and n != "S.hidden"]
        if unexpected_s:
            raise UnknownStateFieldError(f"undeclared S tensor(s): {unexpected_s}")
        components["S"] = ContextState(hidden=tensors["S.hidden"])
    f_names = [n for n in tensors if n.startswith("F.")]
    if f_names:
        missing = [
            n
            for n in ("F.fast_weights", "F.momentum", "F.update_acc", "F.step_counter")
            if n not in tensors
        ]
        if missing:
            raise CanonicalStateError(f"incomplete F tensors: {missing}")
        components["F"] = FastPlasticState(
            fast_weights=tensors["F.fast_weights"],
            momentum=tensors["F.momentum"],
            update_acc=tensors["F.update_acc"],
            step_counter=tensors["F.step_counter"],
        )
    r_names = [n for n in tensors if n.startswith("R_state.")]
    if r_names:
        missing = [n for n in ("R_state.hidden", "R_state.step_counter") if n not in tensors]
        if missing:
            raise CanonicalStateError(f"incomplete R_state tensors: {missing}")
        components["R_state"] = ControllerState(
            hidden=tensors["R_state.hidden"],
            step_counter=tensors["R_state.step_counter"],
        )
    return components


def load_state(directory: Path) -> IntegratedMemoryState:
    json_path = directory / STATE_JSON_NAME
    if not json_path.is_file():
        raise CanonicalStateError(f"missing {STATE_JSON_NAME} in {directory}")
    raw: Any = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise CanonicalStateError("state.json must be an object")
    extra = sorted(set(raw) - ALLOWED_JSON_KEYS)
    if extra:
        raise UnknownStateFieldError(f"unknown state.json field(s): {', '.join(extra)}")

    schema_version = raw.get("schema_version")
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise CanonicalStateError(f"unsupported schema_version {schema_version!r}")
    allowed_names = allowed_tensor_names(str(schema_version))

    present_raw = raw.get("present")
    if not isinstance(present_raw, dict):
        raise CanonicalStateError("present must be an object")
    allowed_present = frozenset({"E", "S", "F", "R_state"})
    extra_present = sorted(set(present_raw) - allowed_present)
    if extra_present:
        raise UnknownStateFieldError(f"unknown present class(es): {', '.join(extra_present)}")
    present = {k: bool(present_raw.get(k, False)) for k in ("E", "S", "F", "R_state")}

    tensor_meta = raw.get("tensors")
    if not isinstance(tensor_meta, dict):
        raise CanonicalStateError("tensors metadata must be an object")
    extra_meta = sorted(set(tensor_meta) - allowed_names)
    if extra_meta:
        raise UnknownStateFieldError(f"unknown tensor metadata field(s): {', '.join(extra_meta)}")

    tensor_path = directory / TENSORS_NAME
    loaded: dict[str, torch.Tensor] = {}
    if tensor_path.is_file():
        loaded = dict(load_file(str(tensor_path)))
    extra_loaded = sorted(set(loaded) - allowed_names)
    if extra_loaded:
        raise UnknownStateFieldError(f"undeclared safetensors field(s): {', '.join(extra_loaded)}")
    extra_vs_meta = sorted(set(loaded) - set(tensor_meta))
    missing_vs_meta = sorted(set(tensor_meta) - set(loaded))
    if extra_vs_meta or missing_vs_meta:
        raise CanonicalStateError(
            f"safetensors/json tensor set mismatch extra={extra_vs_meta} missing={missing_vs_meta}"
        )

    for name, spec in tensor_meta.items():
        if not isinstance(spec, dict):
            raise CanonicalStateError(f"tensor spec for {name} must be an object")
        extra_spec = sorted(set(spec) - {"dtype", "shape", "content_hash"})
        if extra_spec:
            raise UnknownStateFieldError(f"unknown tensor spec key(s) on {name}: {extra_spec}")
        tensor = loaded[name]
        expected_dtype = _parse_dtype(str(spec["dtype"]))
        expected_shape = tuple(spec["shape"])
        if tensor.dtype != expected_dtype or tuple(tensor.shape) != expected_shape:
            raise CanonicalStateError(
                f"dtype/shape drift on {name}: got {tensor.dtype} {tuple(tensor.shape)}"
            )
        expected_hash = spec.get("content_hash")
        actual_hash = hash_tensor(name, tensor)
        if expected_hash is not None and expected_hash != actual_hash:
            raise CanonicalStateError(f"content hash mismatch on {name}")

    _require_present_tensors(present, loaded)
    components = _build_components(loaded, schema_version=str(schema_version))
    metadata_raw = raw.get("metadata", {})
    if not isinstance(metadata_raw, dict):
        raise CanonicalStateError("metadata must be an object")
    metadata = validate_metadata({str(k): str(v) for k, v in metadata_raw.items()})
    parent = raw.get("lineage_parent_hash")
    if not isinstance(parent, str):
        raise CanonicalStateError("lineage_parent_hash must be a string")
    index = raw.get("transition_index")
    if not isinstance(index, int) or isinstance(index, bool):
        raise CanonicalStateError("transition_index must be an integer")
    work_package = raw.get("work_package", "F01")
    if not isinstance(work_package, str):
        raise CanonicalStateError("work_package must be a string")
    state = IntegratedMemoryState(
        schema_version=str(schema_version),
        lineage_parent_hash=parent,
        transition_index=index,
        E=components["E"],
        S=components["S"],
        F=components["F"],
        R_state=components["R_state"],
        metadata=metadata,
        work_package=work_package,
    )
    if state.schema_version == G01_8B_SCHEMA_VERSION:
        validate_g01_8b_schema(state)
    return state


def round_trip(state: IntegratedMemoryState, directory: Path) -> tuple[IntegratedMemoryState, str]:
    save_state(state, directory)
    restored = load_state(directory)
    return restored, hash_state(restored)
