"""Deterministic intervention IDs and runtime override hooks (Roadmap §4.1 / §5)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Literal

from pom_resa_full.config import FeatureFlags
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState

InterventionKind = Literal[
    "force-no-memory",
    "force-memory",
    "freeze-E",
    "freeze-S",
    "freeze-F",
    "pre-event-restore",
    "whole-swap",
    "component-swap",
    "slot-swap",
    "slot-substitute",
    "neutralize",
    "wrong-donor",
    "sham",
]

KIND_VALUES: tuple[str, ...] = (
    "force-no-memory",
    "force-memory",
    "freeze-E",
    "freeze-S",
    "freeze-F",
    "pre-event-restore",
    "whole-swap",
    "component-swap",
    "slot-swap",
    "slot-substitute",
    "neutralize",
    "wrong-donor",
    "sham",
)


def make_intervention_id(kind: str, payload: dict[str, str] | None = None) -> str:
    """Deterministic ID: kind plus a 16-hex digest of canonical payload JSON."""
    if kind not in KIND_VALUES:
        raise InvalidConfigError(f"unknown intervention kind {kind!r}")
    canonical = json.dumps(payload or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(f"{kind}|{canonical}".encode()).hexdigest()[:16]
    return f"{kind}:{digest}"


@dataclass
class RuntimeOverrides:
    force_no_memory: bool | None = None
    force_memory: bool | None = None
    freeze_E_writes: bool | None = None
    freeze_S: bool | None = None
    freeze_F: bool | None = None
    restore_pre_event_state: bool | None = None
    intervention_id: str | None = None

    def merge(self, flags: FeatureFlags) -> FeatureFlags:
        return replace(
            flags,
            force_no_memory=(
                flags.force_no_memory if self.force_no_memory is None else self.force_no_memory
            ),
            freeze_E_writes=(
                flags.freeze_E_writes if self.freeze_E_writes is None else self.freeze_E_writes
            ),
            freeze_S=flags.freeze_S if self.freeze_S is None else self.freeze_S,
            freeze_F=flags.freeze_F if self.freeze_F is None else self.freeze_F,
            restore_pre_event_state=(
                flags.restore_pre_event_state
                if self.restore_pre_event_state is None
                else self.restore_pre_event_state
            ),
        )


def apply_runtime_kind(overrides: RuntimeOverrides, kind: str, **payload: str) -> str:
    """Set the matching override and return a deterministic intervention ID."""
    iid = make_intervention_id(kind, dict(payload))
    overrides.intervention_id = iid
    if kind == "force-no-memory":
        overrides.force_no_memory = True
    elif kind == "force-memory":
        overrides.force_memory = True
    elif kind == "freeze-E":
        overrides.freeze_E_writes = True
    elif kind == "freeze-S":
        overrides.freeze_S = True
    elif kind == "freeze-F":
        overrides.freeze_F = True
    elif kind == "pre-event-restore":
        overrides.restore_pre_event_state = True
    return iid


def tagged_state(
    state: IntegratedMemoryState, *, intervention_id: str, extra: dict[str, str] | None = None
) -> IntegratedMemoryState:
    cloned = state.clone()
    cloned.metadata = {**cloned.metadata, "intervention_id": intervention_id, **(extra or {})}
    return cloned


def donor_payload(donor: IntegratedMemoryState) -> dict[str, str]:
    return {"donor_hash": hash_state(donor)}


def overrides_as_dict(overrides: RuntimeOverrides) -> dict[str, Any]:
    return {
        "force_no_memory": overrides.force_no_memory,
        "force_memory": overrides.force_memory,
        "freeze_E_writes": overrides.freeze_E_writes,
        "freeze_S": overrides.freeze_S,
        "freeze_F": overrides.freeze_F,
        "restore_pre_event_state": overrides.restore_pre_event_state,
        "intervention_id": overrides.intervention_id,
    }
