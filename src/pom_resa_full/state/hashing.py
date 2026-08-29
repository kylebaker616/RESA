"""Domain-separated SHA-256 hashing for canonical state."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import torch

from pom_resa_full.state.schema import IntegratedMemoryState

DOMAIN_PREFIX = b"POM-RESA-FULL-v0.1|"
TENSOR_DOMAIN = "tensor"
STATE_DOMAIN = "IntegratedMemoryState"
JSON_DOMAIN = "state.json"


def domain_hash(domain: str, payload: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(DOMAIN_PREFIX)
    digest.update(domain.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(payload)
    return digest.hexdigest()


def tensor_raw_bytes(tensor: torch.Tensor) -> bytes:
    """Bit-exact CPU bytes of a contiguous tensor (including bfloat16)."""
    cpu = tensor.detach().cpu().contiguous().reshape(-1)
    if cpu.numel() == 0:
        return b""
    return cpu.view(torch.uint8).numpy().tobytes()


def hash_tensor(name: str, tensor: torch.Tensor) -> str:
    payload = b"|".join(
        [
            tensor.dtype.__str__().encode("utf-8"),
            json.dumps(list(tensor.shape), separators=(",", ":")).encode("utf-8"),
            tensor_raw_bytes(tensor),
        ]
    )
    return domain_hash(f"{TENSOR_DOMAIN}.{name}", payload)


def hash_tensor_map(tensors: Mapping[str, torch.Tensor]) -> dict[str, str]:
    return {name: hash_tensor(name, tensors[name]) for name in sorted(tensors)}


def canonical_json_payload(state: IntegratedMemoryState) -> bytes:
    """Deterministic JSON used for hashing (no derived state_hash field)."""
    tensor_meta = {
        name: {
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "shape": list(tensor.shape),
            "content_hash": hash_tensor(name, tensor),
        }
        for name, tensor in sorted(state.tensor_map().items())
    }
    payload = {
        "schema_version": state.schema_version,
        "lineage_parent_hash": state.lineage_parent_hash,
        "transition_index": state.transition_index,
        "present": state.present(),
        "tensors": tensor_meta,
        "metadata": dict(sorted(state.metadata.items())),
        "work_package": state.work_package,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def hash_state(state: IntegratedMemoryState) -> str:
    """Domain-separated hash of the complete canonical state."""
    json_hash = domain_hash(JSON_DOMAIN, canonical_json_payload(state))
    parts = [json_hash]
    for name in ("E", "S", "F", "R_state"):
        component = getattr(state, name)
        if component is None:
            parts.append(domain_hash(f"absent.{name}", b""))
        else:
            field_hashes = hash_tensor_map(component.tensor_map())
            blob = json.dumps(field_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
            parts.append(domain_hash(f"class.{name}", blob))
    return domain_hash(STATE_DOMAIN, b"\n".join(p.encode("utf-8") for p in parts))
