"""Frozen-backbone guards.

The v1 integrated chassis may train sidecar modules only. Any backbone
parameter with requires_grad=True, or a non-None gradient after a sidecar
step, is a freeze violation.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from pom_resa_full.errors import BackboneNotFrozenError


def freeze_module(module: nn.Module) -> None:
    """Disable gradients on every parameter of ``module``."""
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def unfrozen_parameter_names(module: nn.Module) -> list[str]:
    """Return names of parameters that still require grad."""
    return [name for name, param in module.named_parameters() if param.requires_grad]


def parameters_with_grad(module: nn.Module) -> list[str]:
    """Return names of parameters that currently hold a gradient tensor."""
    names: list[str] = []
    for name, param in module.named_parameters():
        if param.grad is not None:
            names.append(name)
    return names


def assert_backbone_frozen(
    module: nn.Module,
    *,
    context: str = "backbone",
) -> None:
    """Fail closed if any parameter is trainable."""
    names = unfrozen_parameter_names(module)
    if names:
        preview = ", ".join(names[:8])
        raise BackboneNotFrozenError(
            f"{context} freeze violation: {len(names)} trainable parameter(s): {preview}"
        )


def assert_no_backbone_grads(
    module: nn.Module,
    *,
    context: str = "backbone",
) -> None:
    """Fail closed if any parameter accumulated a gradient."""
    names = parameters_with_grad(module)
    if names:
        preview = ", ".join(names[:8])
        raise BackboneNotFrozenError(
            f"{context} gradient leak: {len(names)} parameter(s) have grads: {preview}"
        )


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Return trainable and frozen parameter counts."""
    trainable = 0
    frozen = 0
    for param in module.parameters():
        n = int(param.numel())
        if param.requires_grad:
            trainable += n
        else:
            frozen += n
    return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}


def zero_grads(params: Iterable[nn.Parameter]) -> None:
    for param in params:
        if param.grad is not None:
            param.grad = None


def parameter_checksum(module: nn.Module) -> str:
    """Stable SHA-256 of detached CPU parameter bytes for freeze canaries."""
    import hashlib

    digest = hashlib.sha256()
    for name, param in module.named_parameters():
        digest.update(name.encode("utf-8"))
        tensor = param.detach().float().cpu().contiguous()
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def tiny_linear_backbone(in_features: int = 16, hidden: int = 16) -> nn.Sequential:
    """Deterministic tiny stand-in used by freeze unit tests (no HF download)."""
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
    )
