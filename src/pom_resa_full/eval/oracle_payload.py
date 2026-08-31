"""Experimenter-only oracle payload builder. Bypasses the learned writer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.config import OracleSpec
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.firewall import open_fixture
from pom_resa_full.paths import repo_root
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState


@dataclass(frozen=True)
class OracleBinding:
    id: str
    slot: int
    cue_token: int
    answer_token: int

    def cue_ids(self) -> torch.Tensor:
        return torch.tensor([[self.cue_token]], dtype=torch.long)


def default_oracle_fixture_path() -> Path:
    return repo_root() / "data" / "resa_full" / "dev" / "oracle_bindings.json"


def load_oracle_bindings(
    spec: OracleSpec, *, path: Path | None = None, role: str = "dev"
) -> list[OracleBinding]:
    payload = open_fixture(path or default_oracle_fixture_path(), command_role=role)
    if payload.get("partition") != "dev":
        raise InvalidConfigError("oracle bindings must live in the development partition")
    items = payload.get("items")
    if not isinstance(items, list) or len(items) != spec.n_bindings:
        raise InvalidConfigError(f"oracle fixture must contain exactly {spec.n_bindings} items")
    bindings: list[OracleBinding] = []
    for raw in items:
        if not isinstance(raw, dict):
            raise InvalidConfigError("oracle item must be a mapping")
        bindings.append(
            OracleBinding(
                id=str(raw["id"]),
                slot=int(raw["slot"]),
                cue_token=int(raw["cue_token"]),
                answer_token=int(raw["answer_token"]),
            )
        )
    slots = [b.slot for b in bindings]
    if sorted(slots) != list(range(spec.n_bindings)):
        raise InvalidConfigError("oracle slots must be 0..n_bindings-1")
    return bindings


def encode_key(decoder: FrozenDecoder, cue_ids: torch.Tensor) -> torch.Tensor:
    """Frozen last-token hidden of the cue. No memory, no writer."""
    with torch.no_grad():
        hidden = decoder.forward(cue_ids).hidden
    return hidden[0, -1].detach().cpu()


def encode_value(decoder: FrozenDecoder, answer_token: int, *, value_scale: float) -> torch.Tensor:
    """value_scale * L2-normalized frozen unembedding row of the answer token."""
    weight = decoder.unembedding_weight().detach().cpu()[answer_token].float()
    norm = float(torch.linalg.vector_norm(weight).item())
    if norm <= 0.0:
        raise InvalidConfigError("unembedding row has zero norm")
    return (value_scale * weight / norm).to(dtype=weight.dtype)


def build_oracle_episodic(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    *,
    n_slots: int,
    value_scale: float,
    key_dim: int,
    value_dim: int,
) -> EpisodicState:
    hidden_dim = decoder.hidden_dim()
    if key_dim != hidden_dim or value_dim != hidden_dim:
        raise InvalidConfigError("oracle E dims must match decoder hidden size")
    keys = torch.zeros(n_slots, key_dim)
    values = torch.zeros(n_slots, value_dim)
    occupancy = torch.zeros(n_slots)
    strength = torch.zeros(n_slots)
    for binding in bindings:
        if binding.slot < 0 or binding.slot >= n_slots:
            raise InvalidConfigError(f"binding slot {binding.slot} out of range")
        keys[binding.slot] = encode_key(decoder, binding.cue_ids())
        values[binding.slot] = encode_value(decoder, binding.answer_token, value_scale=value_scale)
        occupancy[binding.slot] = 1.0
        strength[binding.slot] = 1.0
    return EpisodicState(keys=keys, values=values, occupancy=occupancy, strength=strength)


def isolate_occupied_slot(episodic: EpisodicState, slot: int) -> EpisodicState:
    """Canonical E with exactly one occupied K/V; other slots zeroed and unoccupied."""
    n = int(episodic.occupancy.numel())
    if slot < 0 or slot >= n:
        raise InvalidConfigError(f"slot {slot} out of range")
    if float(episodic.occupancy[slot].item()) <= 0.0:
        raise InvalidConfigError(f"slot {slot} is not occupied in the source bank")
    keys = torch.zeros_like(episodic.keys)
    values = torch.zeros_like(episodic.values)
    occupancy = torch.zeros_like(episodic.occupancy)
    strength = torch.zeros_like(episodic.strength)
    keys[slot] = episodic.keys[slot]
    values[slot] = episodic.values[slot]
    occupancy[slot] = 1.0
    strength[slot] = 1.0
    status = None
    omit = episodic._omit_slot_status
    if episodic.slot_status is not None:
        status = torch.zeros_like(episodic.slot_status)
        status[slot] = episodic.slot_status[slot]
        omit = False
    return EpisodicState(
        keys=keys,
        values=values,
        occupancy=occupancy,
        strength=strength,
        slot_status=status,
        _omit_slot_status=omit,
    )


def oracle_state_from_e(
    episodic: EpisodicState, *, work_package: str = "F02"
) -> IntegratedMemoryState:
    return IntegratedMemoryState(
        E=episodic,
        metadata={"created_by": "oracle_payload_builder", "work_package": work_package},
        work_package=work_package,
    )


def permute_values(episodic: EpisodicState, *, shift: int = 1) -> EpisodicState:
    """Valid wrong/permuted bank: rotate occupied values, keep keys."""
    out = episodic.clone()
    n = int(out.values.shape[0])
    occupied = [i for i in range(n) if float(out.occupancy[i].item()) > 0.0]
    if occupied:
        rotated = occupied[shift:] + occupied[:shift]
        new_values = out.values.clone()
        for src, dst in zip(occupied, rotated, strict=True):
            new_values[src] = episodic.values[dst]
        out.values = new_values
    return out


def erase_bank(episodic: EpisodicState) -> EpisodicState:
    out = episodic.clone()
    out.keys = torch.zeros_like(out.keys)
    out.values = torch.zeros_like(out.values)
    out.occupancy = torch.zeros_like(out.occupancy)
    out.strength = torch.zeros_like(out.strength)
    if out.slot_status is not None:
        out.slot_status = torch.zeros_like(out.slot_status)
    return out


def random_same_shape(episodic: EpisodicState, *, seed: int) -> EpisodicState:
    g = torch.Generator().manual_seed(seed)
    return EpisodicState(
        keys=torch.randn(episodic.keys.shape, generator=g),
        values=torch.randn(episodic.values.shape, generator=g),
        occupancy=episodic.occupancy.clone(),
        strength=episodic.strength.clone(),
        slot_status=None if episodic.slot_status is None else episodic.slot_status.clone(),
        _omit_slot_status=episodic._omit_slot_status,
    )


def donor_answer_shifted(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    *,
    n_slots: int,
    value_scale: float,
    key_dim: int,
    value_dim: int,
) -> EpisodicState:
    """Donor bank: same cues/keys, values from the next binding's answer."""
    shifted: list[OracleBinding] = []
    n = len(bindings)
    by_slot = {b.slot: b for b in bindings}
    for binding in bindings:
        other = by_slot[(binding.slot + 1) % n]
        shifted.append(
            OracleBinding(
                id=f"{binding.id}-donor",
                slot=binding.slot,
                cue_token=binding.cue_token,
                answer_token=other.answer_token,
            )
        )
    return build_oracle_episodic(
        decoder,
        shifted,
        n_slots=n_slots,
        value_scale=value_scale,
        key_dim=key_dim,
        value_dim=value_dim,
    )
