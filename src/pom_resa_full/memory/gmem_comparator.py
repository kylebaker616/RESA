"""GMem-like matched comparator: same K/V encoder, first-empty slot fill."""

from __future__ import annotations

from pom_resa_full.memory.kv_writer import MatchedKVWriter
from pom_resa_full.memory.sparse_router import FirstEmptyRouter


def build_gmem_comparator(
    *, n_slots: int, value_scale: float
) -> tuple[MatchedKVWriter, FirstEmptyRouter]:
    return MatchedKVWriter(value_scale=value_scale), FirstEmptyRouter(n_slots=n_slots, top_k=1)
