"""Synthetic canonical-state constructors for tests and census (not trained memory)."""

from __future__ import annotations

import torch

from pom_resa_full.state.schema import (
    ContextState,
    ControllerState,
    EpisodicState,
    FastPlasticState,
    IntegratedMemoryState,
)


def make_episodic(
    *, seed: int = 0, n_slots: int = 4, key_dim: int = 8, value_dim: int = 16
) -> EpisodicState:
    g = torch.Generator().manual_seed(seed)
    return EpisodicState(
        keys=torch.randn(n_slots, key_dim, generator=g),
        values=torch.randn(n_slots, value_dim, generator=g),
        occupancy=torch.zeros(n_slots),
        strength=torch.zeros(n_slots),
        slot_status=torch.zeros(n_slots, dtype=torch.int32),
    )


def make_context(*, seed: int = 1, hidden_dim: int = 8) -> ContextState:
    g = torch.Generator().manual_seed(seed)
    return ContextState(hidden=torch.randn(hidden_dim, generator=g))


def make_fast_plastic(
    *, seed: int = 2, n_layers: int = 1, rank: int = 4, hidden_dim: int = 8
) -> FastPlasticState:
    g = torch.Generator().manual_seed(seed)
    shape = (n_layers, rank, hidden_dim)
    return FastPlasticState(
        fast_weights=torch.randn(*shape, generator=g),
        momentum=torch.zeros(*shape),
        update_acc=torch.zeros(*shape),
        step_counter=torch.tensor(0, dtype=torch.int64),
    )


def make_controller(*, seed: int = 3, hidden_dim: int = 8) -> ControllerState:
    g = torch.Generator().manual_seed(seed)
    return ControllerState(
        hidden=torch.randn(hidden_dim, generator=g),
        step_counter=torch.tensor(0, dtype=torch.int64),
    )


def make_state(
    *,
    with_e: bool = False,
    with_s: bool = False,
    with_f: bool = False,
    with_r: bool = False,
    seed: int = 0,
    metadata: dict[str, str] | None = None,
) -> IntegratedMemoryState:
    return IntegratedMemoryState(
        E=make_episodic(seed=seed) if with_e else None,
        S=make_context(seed=seed + 1) if with_s else None,
        F=make_fast_plastic(seed=seed + 2) if with_f else None,
        R_state=make_controller(seed=seed + 3) if with_r else None,
        metadata=dict(metadata or {}),
        work_package="F01",
    )
