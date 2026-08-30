"""F08 F-carrier qualification helpers: census omission, restore, E vs F, donor swap."""

from __future__ import annotations

from typing import Any

import torch

from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import FastPlasticState, IntegratedMemoryState, empty_fast_plastic


def f_logical_bytes(*, n_layers: int, rank: int, hidden_dim: int) -> int:
    """Weights + momentum + update_acc (float32) + int64 step."""
    matrix = n_layers * rank * hidden_dim * 4
    return 3 * matrix + 8


def omit_field(state: FastPlasticState, field: str) -> FastPlasticState:
    """Zero one registered F tensor. Used for census negative tests."""
    cloned = state.clone()
    if field == "fast_weights":
        cloned.fast_weights = torch.zeros_like(cloned.fast_weights)
    elif field == "momentum":
        cloned.momentum = torch.zeros_like(cloned.momentum)
    elif field == "update_acc":
        cloned.update_acc = torch.zeros_like(cloned.update_acc)
    elif field == "step_counter":
        cloned.step_counter = torch.zeros_like(cloned.step_counter)
    else:
        raise KeyError(field)
    return cloned


def continuation_diverges(
    module: MoNeDeltaFastPlastic,
    hidden: torch.Tensor,
    full: FastPlasticState,
    omitted: FastPlasticState,
    *,
    value: torch.Tensor | None = None,
) -> dict[str, Any]:
    """One more update from full vs omitted F. Divergence means the field is required."""
    next_full = module.update(hidden, full, value=value)
    next_omit = module.update(hidden, omitted, value=value)
    assert next_full is not None and next_omit is not None
    dummy_full = IntegratedMemoryState(F=next_full, work_package="F08")
    dummy_omit = IntegratedMemoryState(F=next_omit, work_package="F08")
    hash_diff = hash_state(dummy_full) != hash_state(dummy_omit)
    read_full = module.read(hidden, next_full)
    read_omit = module.read(hidden, next_omit)
    read_diff = True
    if read_full is not None and read_omit is not None:
        read_diff = not torch.allclose(read_full, read_omit, atol=0.0, rtol=0.0)
    return {
        "hash_differs": hash_diff,
        "read_differs": read_diff,
        "required": hash_diff or read_diff,
    }


def empty_same_shape(state: FastPlasticState) -> FastPlasticState:
    n_layers, rank, hidden_dim = (int(x) for x in state.fast_weights.shape)
    return empty_fast_plastic(n_layers=n_layers, rank=rank, hidden_dim=hidden_dim)


def random_same_shape(state: FastPlasticState, *, seed: int) -> FastPlasticState:
    g = torch.Generator().manual_seed(seed)
    return FastPlasticState(
        fast_weights=torch.randn(state.fast_weights.shape, generator=g),
        momentum=torch.zeros_like(state.momentum),
        update_acc=torch.zeros_like(state.update_acc),
        step_counter=torch.zeros_like(state.step_counter),
    )
