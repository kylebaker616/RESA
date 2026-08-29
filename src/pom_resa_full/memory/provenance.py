"""Research-mode source/provenance log. Append-only; never destroy old evidence."""

from __future__ import annotations

from typing import Any

import torch

from pom_resa_full.errors import CanonicalStateError
from pom_resa_full.state.hashing import hash_tensor


def tensor_sha(name: str, tensor: torch.Tensor) -> str:
    return hash_tensor(name, tensor.detach())


class ResearchProvenanceStore:
    """Sidecar episode evidence. Not a retrieval bank and not a hidden tensor carrier.

    Overwriting a live E slot for revision still appends the displaced K/V hashes
    here so source evidence is not deleted solely because a later commit exists.
    """

    name = "provenance"
    variant = "research_append_only"

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def is_noop(self) -> bool:
        return False

    def append(self, record: dict[str, Any]) -> None:
        payload = dict(record)
        payload["retained"] = True
        payload["record_index"] = len(self.records)
        self.records.append(payload)

    def delete(self, *_args: object, **_kwargs: object) -> None:
        raise CanonicalStateError(
            "research mode forbids destructive deletion of provenance/source evidence"
        )

    def clear(self) -> None:
        raise CanonicalStateError(
            "research mode forbids clearing provenance because a consolidated write exists"
        )

    def as_list(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.records]
