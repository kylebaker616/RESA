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

LEGACY_SCHEMA_VERSION = "0.1"
SCHEMA_VERSION = "0.2"
G01_8B_SCHEMA_VERSION = "0.3"
SUPPORTED_SCHEMA_VERSIONS = frozenset(
    {LEGACY_SCHEMA_VERSION, SCHEMA_VERSION, G01_8B_SCHEMA_VERSION}
)
GENESIS_PARENT_HASH = "0" * 64
G01_8B_N_SLOTS = 32
G01_8B_E_DIM = 1024
G01_8B_S_DIM = 32
G01_8B_KV_DTYPE = torch.bfloat16
G01_8B_OCC_DTYPE = torch.float32
G01_8B_S_DTYPE = torch.float32
G01_8B_SLOT_STATUS_DTYPE = torch.int32

STATE_CLASSES = ("E", "S", "F", "R_state")

SLOT_STATUS_UNKNOWN = 0
SLOT_STATUS_CURRENT = 1
SLOT_STATUS_HISTORICAL = 2
SLOT_STATUS_SUPERSEDED = 3
SLOT_STATUS_NAMES: dict[int, str] = {
    SLOT_STATUS_UNKNOWN: "UNKNOWN",
    SLOT_STATUS_CURRENT: "CURRENT",
    SLOT_STATUS_HISTORICAL: "HISTORICAL",
    SLOT_STATUS_SUPERSEDED: "SUPERSEDED",
}
SLOT_STATUS_CODES: dict[str, int] = {name: value for value, name in SLOT_STATUS_NAMES.items()}
ALLOWED_SLOT_STATUS_VALUES = frozenset(SLOT_STATUS_NAMES)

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

ALLOWED_E_TENSORS = ("keys", "values", "occupancy", "strength", "slot_status")
LEGACY_E_TENSORS = ("keys", "values", "occupancy", "strength")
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


def empty_slot_status(n_slots: int) -> torch.Tensor:
    """Canonical empty currentness: UNKNOWN (0) for every slot."""
    return torch.zeros(int(n_slots), dtype=torch.int32)


def _validate_slot_status(tensor: torch.Tensor, n_slots: int) -> torch.Tensor:
    status = _require_tensor(tensor, "E.slot_status")
    if status.dtype != torch.int32:
        raise CanonicalStateError("E.slot_status must be int32")
    if status.shape != (n_slots,):
        raise CanonicalStateError("E.slot_status must be [n_slots]")
    codes = [int(v) for v in status.detach().cpu().reshape(-1).tolist()]
    extra = sorted(set(codes) - set(ALLOWED_SLOT_STATUS_VALUES))
    if extra:
        raise CanonicalStateError(f"E.slot_status contains unregistered code(s): {extra}")
    return status


@dataclass
class EpisodicState:
    """Dynamic K/V slot bank plus occupancy/strength/currentness.

    ``slot_status`` is required for live schema 0.2. Schema 0.1 snapshots omit it
    (``_omit_slot_status=True``) so historical hashes stay byte-identical.
    """

    keys: torch.Tensor
    values: torch.Tensor
    occupancy: torch.Tensor
    strength: torch.Tensor
    slot_status: torch.Tensor | None = None
    _omit_slot_status: bool = field(default=False, repr=False, compare=False)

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
        if self._omit_slot_status:
            self.slot_status = None
        elif self.slot_status is None:
            self.slot_status = empty_slot_status(n_slots)
        else:
            self.slot_status = _validate_slot_status(self.slot_status, n_slots)
        _ = key_dim

    def tensor_map(self) -> dict[str, torch.Tensor]:
        payload = {
            "E.keys": self.keys,
            "E.values": self.values,
            "E.occupancy": self.occupancy,
            "E.strength": self.strength,
        }
        if self.slot_status is not None:
            payload["E.slot_status"] = self.slot_status
        return payload

    def clone(self) -> EpisodicState:
        return EpisodicState(
            keys=self.keys.clone(),
            values=self.values.clone(),
            occupancy=self.occupancy.clone(),
            strength=self.strength.clone(),
            slot_status=None if self.slot_status is None else self.slot_status.clone(),
            _omit_slot_status=self._omit_slot_status,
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
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise CanonicalStateError(f"unsupported schema_version {self.schema_version!r}")
        if self.transition_index < 0:
            raise CanonicalStateError("transition_index must be >= 0")
        if not isinstance(self.lineage_parent_hash, str) or len(self.lineage_parent_hash) != 64:
            raise CanonicalStateError("lineage_parent_hash must be a 64-char hex digest")
        self.metadata = validate_metadata(self.metadata)
        if self.E is not None:
            if self.schema_version in {SCHEMA_VERSION, G01_8B_SCHEMA_VERSION} and (
                self.E.slot_status is None or self.E._omit_slot_status
            ):
                raise CanonicalStateError(f"schema {self.schema_version} requires E.slot_status")
            if self.schema_version == LEGACY_SCHEMA_VERSION and self.E.slot_status is not None:
                raise CanonicalStateError("schema 0.1 must not include E.slot_status")
        if self.schema_version == G01_8B_SCHEMA_VERSION:
            validate_g01_8b_schema(self)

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


def _require_g01_8b_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    if tensor.dtype != dtype or tuple(tensor.shape) != shape:
        raise CanonicalStateError(
            f"schema 0.3 {name} must be {shape} {str(dtype).replace('torch.', '')}; "
            f"got {tuple(tensor.shape)} {str(tensor.dtype).replace('torch.', '')}"
        )


def validate_g01_8b_schema(state: IntegratedMemoryState) -> None:
    """Fail closed on dtype/shape drift for the adopted 8B compact schema."""
    if state.schema_version != G01_8B_SCHEMA_VERSION:
        return
    if state.F is not None or state.R_state is not None:
        raise CanonicalStateError("schema 0.3 forbids F and R_state")
    if state.E is None:
        raise CanonicalStateError("schema 0.3 requires E")
    if state.S is None:
        raise CanonicalStateError("schema 0.3 requires S.hidden")
    extra_e = sorted(set(state.E.tensor_map()) - {f"E.{name}" for name in ALLOWED_E_TENSORS})
    if extra_e:
        raise UnknownStateFieldError(f"schema 0.3 undeclared E tensor(s): {extra_e}")
    extra_s = sorted(set(state.S.tensor_map()) - {f"S.{name}" for name in ALLOWED_S_TENSORS})
    if extra_s:
        raise UnknownStateFieldError(f"schema 0.3 undeclared S tensor(s): {extra_s}")
    _require_g01_8b_tensor(
        state.E.keys, name="E.keys", shape=(G01_8B_N_SLOTS, G01_8B_E_DIM), dtype=G01_8B_KV_DTYPE
    )
    _require_g01_8b_tensor(
        state.E.values,
        name="E.values",
        shape=(G01_8B_N_SLOTS, G01_8B_E_DIM),
        dtype=G01_8B_KV_DTYPE,
    )
    _require_g01_8b_tensor(
        state.E.occupancy, name="E.occupancy", shape=(G01_8B_N_SLOTS,), dtype=G01_8B_OCC_DTYPE
    )
    _require_g01_8b_tensor(
        state.E.strength, name="E.strength", shape=(G01_8B_N_SLOTS,), dtype=G01_8B_OCC_DTYPE
    )
    if state.E.slot_status is None:
        raise CanonicalStateError("schema 0.3 requires E.slot_status")
    _require_g01_8b_tensor(
        state.E.slot_status,
        name="E.slot_status",
        shape=(G01_8B_N_SLOTS,),
        dtype=G01_8B_SLOT_STATUS_DTYPE,
    )
    _require_g01_8b_tensor(
        state.S.hidden, name="S.hidden", shape=(G01_8B_S_DIM,), dtype=G01_8B_S_DTYPE
    )


def empty_episodic(
    *,
    n_slots: int,
    key_dim: int,
    value_dim: int,
    dtype: torch.dtype = torch.float32,
    include_slot_status: bool = True,
    kv_dtype: torch.dtype | None = None,
) -> EpisodicState:
    """Zeroed E bank: unoccupied slots, byte-identical empty keys/values.

    ``kv_dtype`` may differ from occupancy/strength. Compact 8B persistence uses
    BF16 keys/values with float32 occupancy/strength; occupancy dtype stays
    ``dtype`` (float32) so census bytes match the declared compact form.
    """
    keys_dtype = dtype if kv_dtype is None else kv_dtype
    return EpisodicState(
        keys=torch.zeros(n_slots, key_dim, dtype=keys_dtype),
        values=torch.zeros(n_slots, value_dim, dtype=keys_dtype),
        occupancy=torch.zeros(n_slots, dtype=dtype),
        strength=torch.zeros(n_slots, dtype=dtype),
        slot_status=empty_slot_status(n_slots) if include_slot_status else None,
        _omit_slot_status=not include_slot_status,
    )


def copy_episodic(
    episodic: EpisodicState,
    *,
    keys: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    occupancy: torch.Tensor | None = None,
    strength: torch.Tensor | None = None,
    slot_status: torch.Tensor | None | object = ...,
) -> EpisodicState:
    """Rebuild E while preserving omitted tensors, including slot_status."""
    new_status: torch.Tensor | None
    if slot_status is ...:
        new_status = episodic.slot_status
        omit = episodic._omit_slot_status
    elif isinstance(slot_status, torch.Tensor):
        new_status = slot_status
        omit = False
    elif slot_status is None:
        new_status = None
        omit = True
    else:
        raise CanonicalStateError("slot_status must be a tensor or None")
    return EpisodicState(
        keys=episodic.keys if keys is None else keys,
        values=episodic.values if values is None else values,
        occupancy=episodic.occupancy if occupancy is None else occupancy,
        strength=episodic.strength if strength is None else strength,
        slot_status=new_status,
        _omit_slot_status=omit,
    )


def empty_context(
    *,
    hidden_dim: int,
    dtype: torch.dtype = torch.float32,
) -> ContextState:
    """Zeroed compact S. No convolutional / SSM buffer beyond ``hidden``."""
    return ContextState(hidden=torch.zeros(hidden_dim, dtype=dtype))


def empty_adopted_8b_state(
    *, work_package: str, metadata: Mapping[str, str] | None = None
) -> IntegratedMemoryState:
    """Empty schema-0.3 {E,S} state for the adopted Qwen3-8B G01 substrate."""
    return IntegratedMemoryState(
        schema_version=G01_8B_SCHEMA_VERSION,
        work_package=work_package,
        metadata=dict(metadata or {}),
        E=empty_episodic(
            n_slots=G01_8B_N_SLOTS,
            key_dim=G01_8B_E_DIM,
            value_dim=G01_8B_E_DIM,
            dtype=G01_8B_OCC_DTYPE,
            kv_dtype=G01_8B_KV_DTYPE,
        ),
        S=empty_context(hidden_dim=G01_8B_S_DIM, dtype=G01_8B_S_DTYPE),
        F=None,
        R_state=None,
    )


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
