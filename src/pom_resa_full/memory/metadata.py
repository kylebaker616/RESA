"""Episode/provenance metadata. Research mode: never destroy source evidence."""

from __future__ import annotations

from pom_resa_full.errors import UnknownStateFieldError
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import ALLOWED_METADATA_KEYS, IntegratedMemoryState


class MetadataStore:
    name = "metadata"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def merge(self, state: IntegratedMemoryState, extra: dict[str, str]) -> IntegratedMemoryState:
        raise NotImplementedError


class NoOpMetadataStore(MetadataStore):
    """Explicit no-op: declared metadata keys only; no destructive deletion."""

    variant = VARIANT_NOOP

    def merge(self, state: IntegratedMemoryState, extra: dict[str, str]) -> IntegratedMemoryState:
        unknown = sorted(set(extra) - ALLOWED_METADATA_KEYS)
        if unknown:
            raise UnknownStateFieldError(f"unknown metadata key(s): {', '.join(unknown)}")
        cloned = state.clone()
        cloned.metadata = {**cloned.metadata, **extra}
        return cloned
