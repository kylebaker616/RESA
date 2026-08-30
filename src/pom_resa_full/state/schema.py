"""Typed canonical integrated memory state.

Never canonical: token history, ordinary KV, generated transcript, W, P,
Python/session objects, dataloader position, hidden labels, optimizer
state for static trainable parameters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from pom_resa_full.errors import CanonicalStateError, UnknownStateFieldError

SCHEMA_VERSION = "0.1"
GENESIS_PARENT_HASH = "0" * 64

STATE_CLASSES = ("E", "S", "F", "R_state")

ALLOWED_METADATA_KEYS = frozenset(
    {
        "created_by",
        "work_package",
        "intervention_id",
        "notes",
        "donor_hash",
        "sham_pair_id",
    }
)

ALLOWED_E_TENSORS = ("keys", "values", "occupancy", "strength")
ALLOWED_S_TENSORS = ("hidden",)
ALLOWED_F_TENSORS = ("fast_weights", "momentum", "update_acc", "step_counter")
ALLOWED_R_TENSORS = ("hidden", "step_counter")

ALLOWED_JSON_KEYS = frozenset(
    {
        "schema_version",
        "lineage_parent_hash",
        "transition_index",
        "present",
        "tensors",
        "metadata",
        "work_package",
    }
)


def _require_tensor(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise CanonicalStateError(f"{name} must be a torch.Tensor")
    if not torch.isfinite(tensor.detach().float()).all():
        raise CanonicalStateError(f"{name} contains NaN/Inf")
    return tensor.detach()


def validate_metadata(metadata: Mapping[str, str]) -> dict[str, str]:
    extra = sorted(set(metadata) - ALLOWED_METADATA_KEYS)
    if extra:
        raise UnknownStateFieldError(f"unknown metadata key(s): {', '.join(extra)}")
    out: dict[str, str] = {}
    for key, value in metadata.items():
        if not isinstance(value, str):
            raise CanonicalStateError(f"metadata[{key!r}] must be a string")
        out[key] = value
    return out


@dataclass
class EpisodicState:
    """Dynamic K/V slot bank plus occupancy/strength. Static anchors are parameters."""

    keys: torch.Tensor
    values: torch.Tensor
    occupancy: torch.Tensor
    strength: torch.Tensor

    def __post_init__(self) -> None:
        self.keys = _require_tensor(self.keys, "E.keys")
        self.values = _require_tensor(self.values, "E.values")
        self.occupancy = _require_tensor(self.occupancy, "E.occupancy")
        self.strength = _require_tensor(self.strength, "E.strength")
        n_slots, key_dim = self.keys.shape
        if self.values.shape[0] != n_slots:
            raise CanonicalStateError("E.values slot count must match E.keys")
        if self.occupancy.shape != (n_slots,):
            raise CanonicalStateError("E.occupancy must be [n_slots]")
        if self.strength.shape != (n_slots,):
            raise CanonicalStateError("E.strength must be [n_slots]")
        _ = key_dim

    def tensor_map(self) -> dict[str, torch.Tensor]:
        return {
            "E.keys": self.keys,
            "E.values": self.values,
            "E.occupancy": self.occupancy,
            "E.strength": self.strength,
        }

    def clone(self) -> EpisodicState:
        return EpisodicState(
            keys=self.keys.clone(),
            values=self.values.clone(),
            occupancy=self.occupancy.clone(),
            strength=self.strength.clone(),
        )


@dataclass
class ContextState:
    hidden: torch.Tensor

    def __post_init__(self) -> None:
        self.hidden = _require_tensor(self.hidden, "S.hidden")

    def tensor_map(self) -> dict[str, torch.Tensor]:
        return {"S.hidden": self.hidden}

    def clone(self) -> ContextState:
        return ContextState(hidden=self.hidden.clone())


@dataclass
class FastPlasticState:
    """All fast weights plus momentum/update accumulators and step counter."""

    fast_weights: torch.Tensor
    momentum: torch.Tensor
    update_acc: torch.Tensor
    step_counter: torch.Tensor

    def __post_init__(self) -> None:
        self.fast_weights = _require_tensor(self.fast_weights, "F.fast_weights")
        self.momentum = _require_tensor(self.momentum, "F.momentum")
        self.update_acc = _require_tensor(self.update_acc, "F.update_acc")
        self.step_counter = _require_tensor(self.step_counter, "F.step_counter")
        if self.fast_weights.shape != self.momentum.shape:
            raise CanonicalStateError("F.momentum shape must match F.fast_weights")
        if self.fast_weights.shape != self.update_acc.shape:
            raise CanonicalStateError("F.update_acc shape must match F.fast_weights")
        if self.step_counter.shape != ():
            raise CanonicalStateError("F.step_counter must be a scalar tensor")

    def tensor_map(self) -> dict[str, torch.Tensor]:
        return {
            "F.fast_weights": self.fast_weights,
            "F.momentum": self.momentum,
            "F.update_acc": self.update_acc,
            "F.step_counter": self.step_counter,
        }

    def clone(self) -> FastPlasticState:
        return FastPlasticState(
            fast_weights=self.fast_weights.clone(),
            momentum=self.momentum.clone(),
            update_acc=self.update_acc.clone(),
            step_counter=self.step_counter.clone(),
        )


@dataclass
class ControllerState:
    hidden: torch.Tensor
    step_counter: torch.Tensor

    def __post_init__(self) -> None:
        self.hidden = _require_tensor(self.hidden, "R_state.hidden")
        self.step_counter = _require_tensor(self.step_counter, "R_state.step_counter")
        if self.step_counter.shape != ():
            raise CanonicalStateError("R_state.step_counter must be a scalar tensor")

    def tensor_map(self) -> dict[str, torch.Tensor]:
        return {
            "R_state.hidden": self.hidden,
            "R_state.step_counter": self.step_counter,
        }

    def clone(self) -> ControllerState:
        return ControllerState(
            hidden=self.hidden.clone(),
            step_counter=self.step_counter.clone(),
        )


@dataclass
class IntegratedMemoryState:
    """Canonical trajectory state: optional E/S/F/R_state plus lineage metadata."""

    schema_version: str = SCHEMA_VERSION
    lineage_parent_hash: str = GENESIS_PARENT_HASH
    transition_index: int = 0
    E: EpisodicState | None = None
    S: ContextState | None = None
    F: FastPlasticState | None = None
    R_state: ControllerState | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    work_package: str = "F01"

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise CanonicalStateError(f"unsupported schema_version {self.schema_version!r}")
        if self.transition_index < 0:
            raise CanonicalStateError("transition_index must be >= 0")
        if not isinstance(self.lineage_parent_hash, str) or len(self.lineage_parent_hash) != 64:
            raise CanonicalStateError("lineage_parent_hash must be a 64-char hex digest")
        self.metadata = validate_metadata(self.metadata)

    def present(self) -> dict[str, bool]:
        return {
            "E": self.E is not None,
            "S": self.S is not None,
            "F": self.F is not None,
            "R_state": self.R_state is not None,
        }

    def tensor_map(self) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {}
        if self.E is not None:
            tensors.update(self.E.tensor_map())
        if self.S is not None:
            tensors.update(self.S.tensor_map())
        if self.F is not None:
            tensors.update(self.F.tensor_map())
        if self.R_state is not None:
            tensors.update(self.R_state.tensor_map())
        return tensors

    def clone(self) -> IntegratedMemoryState:
        return IntegratedMemoryState(
            schema_version=self.schema_version,
            lineage_parent_hash=self.lineage_parent_hash,
            transition_index=self.transition_index,
            E=self.E.clone() if self.E is not None else None,
            S=self.S.clone() if self.S is not None else None,
            F=self.F.clone() if self.F is not None else None,
            R_state=self.R_state.clone() if self.R_state is not None else None,
            metadata=dict(self.metadata),
            work_package=self.work_package,
        )

    def with_parent(self, parent_hash: str, *, increment: bool = True) -> IntegratedMemoryState:
        nxt = self.clone()
        nxt.lineage_parent_hash = parent_hash
        if increment:
            nxt.transition_index = self.transition_index + 1
        return nxt


def empty_episodic(
    *,
    n_slots: int,
    key_dim: int,
    value_dim: int,
    dtype: torch.dtype = torch.float32,
) -> EpisodicState:
    """Zeroed E bank: unoccupied slots, byte-identical empty keys/values."""
    return EpisodicState(
        keys=torch.zeros(n_slots, key_dim, dtype=dtype),
        values=torch.zeros(n_slots, value_dim, dtype=dtype),
        occupancy=torch.zeros(n_slots, dtype=dtype),
        strength=torch.zeros(n_slots, dtype=dtype),
    )


def empty_context(
    *,
    hidden_dim: int,
    dtype: torch.dtype = torch.float32,
) -> ContextState:
    """Zeroed compact S. No convolutional / SSM buffer beyond ``hidden``."""
    return ContextState(hidden=torch.zeros(hidden_dim, dtype=dtype))


def empty_fast_plastic(
    *,
    n_layers: int,
    rank: int,
    hidden_dim: int,
    dtype: torch.dtype = torch.float32,
) -> FastPlasticState:
    """Zeroed F: fast weights, momentum, last update, and step counter."""
    shape = (n_layers, rank, hidden_dim)
    return FastPlasticState(
        fast_weights=torch.zeros(shape, dtype=dtype),
        momentum=torch.zeros(shape, dtype=dtype),
        update_acc=torch.zeros(shape, dtype=dtype),
        step_counter=torch.tensor(0, dtype=torch.int64),
    )


def empty_state(
    *, work_package: str = "F01", metadata: Mapping[str, str] | None = None
) -> IntegratedMemoryState:
    return IntegratedMemoryState(
        work_package=work_package,
        metadata=dict(metadata or {}),
    )


def tensor_shapes(state: IntegratedMemoryState) -> dict[str, list[int]]:
    return {name: list(tensor.shape) for name, tensor in state.tensor_map().items()}


def states_equal(left: IntegratedMemoryState, right: IntegratedMemoryState) -> bool:
    if (
        left.schema_version != right.schema_version
        or left.lineage_parent_hash != right.lineage_parent_hash
        or left.transition_index != right.transition_index
        or left.metadata != right.metadata
        or left.work_package != right.work_package
        or left.present() != right.present()
    ):
        return False
    left_t = left.tensor_map()
    right_t = right.tensor_map()
    if left_t.keys() != right_t.keys():
        return False
    for name, tensor in left_t.items():
        other = right_t[name]
        if tensor.dtype != other.dtype or tensor.shape != other.shape:
            return False
        if not torch.equal(tensor.cpu(), other.cpu()):
            return False
    return True


def replace_component(
    state: IntegratedMemoryState,
    *,
    E: EpisodicState | None | object = ...,
    S: ContextState | None | object = ...,
    F: FastPlasticState | None | object = ...,
    R_state: ControllerState | None | object = ...,
    metadata: dict[str, str] | None = None,
) -> IntegratedMemoryState:
    kwargs: dict[str, Any] = {}
    if E is not ...:
        kwargs["E"] = E
    if S is not ...:
        kwargs["S"] = S
    if F is not ...:
        kwargs["F"] = F
    if R_state is not ...:
        kwargs["R_state"] = R_state
    if metadata is not None:
        kwargs["metadata"] = metadata
    cloned = state.clone()
    return replace(cloned, **kwargs)
