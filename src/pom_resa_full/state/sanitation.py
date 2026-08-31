"""Boundary sanitation: destroy W/P/token history/ordinary KV/session carriers."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

import torch

from pom_resa_full.backbone.cache_policy import FORBIDDEN_CACHE_KEYS
from pom_resa_full.errors import HiddenCarrierError, ScientificPathCacheError
from pom_resa_full.state.schema import IntegratedMemoryState

FORBIDDEN_NAME_FRAGMENTS = (
    "past_key_values",
    "past_key_value",
    "cache_params",
    "cache_position",
    "key_cache",
    "value_cache",
    "token_history",
    "generated_ids",
    "generated_transcript",
    "write_proposal",
    "workspace",
    "session_history",
    "hidden_label",
    "future_probe",
    "dataloader",
    "optimizer",
)

# Exact names that are transient carriers, never canonical.
TRANSIENT_EXACT = frozenset(
    {
        "W",
        "P",
        "workspace",
        "write_proposal",
        "token_history",
        "generated_ids",
        "past_key_values",
        "kv_cache",
        "session",
        "logits_history",
        "ephemeral_prefix",
    }
)

PRESERVE_EXACT = frozenset(
    {
        "state",
        "canonical_state",
        "config",
        "decoder",
        "input_ids",
        "current_input",
    }
)


@dataclass
class Workspace:
    """Transient W: current tokens/KV/reasoning. Never crosses a boundary."""

    input_ids: torch.Tensor | None = None
    hidden: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    token_history: list[int] = field(default_factory=list)
    generated_ids: torch.Tensor | None = None
    past_key_values: Any = None
    ephemeral_prefix: torch.Tensor | None = None


@dataclass
class WriteProposal:
    """Transient P: candidate write. Never crosses a boundary."""

    candidate_keys: torch.Tensor | None = None
    candidate_values: torch.Tensor | None = None
    slot_scores: torch.Tensor | None = None
    selected_slots: tuple[int, ...] = ()
    currentness_event: str = "ordinary"
    superseded_slot: int | None = None


@dataclass
class SanitationReport:
    destroyed: list[str]
    preserved: list[str]
    hidden_carriers_found: list[str]
    ok: bool
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "destroyed": self.destroyed,
            "preserved": self.preserved,
            "hidden_carriers_found": self.hidden_carriers_found,
            "ok": self.ok,
            "notes": self.notes,
        }


def _name_is_forbidden(name: str) -> bool:
    lowered = name.lower()
    if name in TRANSIENT_EXACT or lowered in TRANSIENT_EXACT:
        return True
    return any(frag in lowered for frag in FORBIDDEN_NAME_FRAGMENTS)


def destroy_workspace(workspace: Workspace | None) -> Workspace | None:
    if workspace is None:
        return None
    workspace.input_ids = None
    workspace.hidden = None
    workspace.logits = None
    workspace.token_history.clear()
    workspace.generated_ids = None
    workspace.past_key_values = None
    workspace.ephemeral_prefix = None
    return None


def destroy_write_proposal(proposal: WriteProposal | None) -> WriteProposal | None:
    if proposal is None:
        return None
    proposal.candidate_keys = None
    proposal.candidate_values = None
    proposal.slot_scores = None
    proposal.selected_slots = ()
    proposal.currentness_event = "ordinary"
    proposal.superseded_slot = None
    return None


def sanitize_namespace(
    namespace: MutableMapping[str, Any],
    *,
    canonical_state: IntegratedMemoryState | None = None,
    fail_closed: bool = True,
) -> SanitationReport:
    """Destroy forbidden carriers in a mapping while preserving canonical state."""
    destroyed: list[str] = []
    preserved: list[str] = []
    hidden: list[str] = []
    for key in list(namespace.keys()):
        if key in PRESERVE_EXACT or key in {"canonical_state", "state"}:
            preserved.append(key)
            continue
        if key in FORBIDDEN_CACHE_KEYS or _name_is_forbidden(str(key)):
            namespace[key] = None
            destroyed.append(str(key))
            continue
        value = namespace[key]
        if isinstance(value, Workspace):
            namespace[key] = destroy_workspace(value)
            destroyed.append(str(key))
            continue
        if isinstance(value, WriteProposal):
            namespace[key] = destroy_write_proposal(value)
            destroyed.append(str(key))
            continue
        if isinstance(value, torch.Tensor) and str(key) not in PRESERVE_EXACT:
            # Undeclared live tensor in the session namespace is a hidden carrier.
            hidden.append(str(key))
            namespace[key] = None
            destroyed.append(str(key))
    if canonical_state is not None:
        namespace["canonical_state"] = canonical_state
        if "canonical_state" not in preserved:
            preserved.append("canonical_state")
    ok = not hidden
    if hidden and fail_closed:
        raise HiddenCarrierError("hidden trajectory carrier(s) at boundary: " + ", ".join(hidden))
    return SanitationReport(
        destroyed=sorted(set(destroyed)),
        preserved=sorted(set(preserved)),
        hidden_carriers_found=sorted(set(hidden)),
        ok=ok,
        notes="W/P/token history/ordinary KV/session carriers destroyed"
        if destroyed
        else "no transient carriers present",
    )


def assert_workspace_clean(workspace: Workspace | None) -> None:
    if workspace is None:
        return
    if workspace.past_key_values is not None:
        raise ScientificPathCacheError("workspace still holds past_key_values")
    if workspace.token_history:
        raise HiddenCarrierError("workspace still holds token_history")
    if workspace.generated_ids is not None:
        raise HiddenCarrierError("workspace still holds generated_ids")
    if workspace.ephemeral_prefix is not None:
        raise HiddenCarrierError("workspace still holds ephemeral_prefix")


def scan_object_hidden_carriers(obj: Any, *, declared: set[str]) -> list[str]:
    """Inspect public attributes for undeclared tensor carriers."""
    found: list[str] = []
    mapping: Mapping[str, Any]
    if isinstance(obj, Mapping):
        mapping = obj
    else:
        mapping = getattr(obj, "__dict__", {})
    for key, value in mapping.items():
        if str(key).startswith("_"):
            continue
        if str(key) in declared or str(key) in PRESERVE_EXACT:
            continue
        if _name_is_forbidden(str(key)):
            if value is not None:
                found.append(str(key))
            continue
        if isinstance(value, torch.Tensor):
            found.append(str(key))
        if isinstance(value, Workspace | WriteProposal):
            found.append(str(key))
    return sorted(set(found))
