from __future__ import annotations

import pytest
import torch
from torch import nn

from pom_resa_full.backbone.freeze import (
    assert_backbone_frozen,
    assert_no_backbone_grads,
    freeze_module,
    tiny_linear_backbone,
    unfrozen_parameter_names,
)
from pom_resa_full.backbone.sidecar import LinearSidecar
from pom_resa_full.errors import BackboneNotFrozenError


def test_freeze_module_sets_requires_grad_false() -> None:
    model = tiny_linear_backbone()
    freeze_module(model)
    assert unfrozen_parameter_names(model) == []
    assert_backbone_frozen(model)


def test_freeze_negative_detects_intentionally_unfrozen_parameter() -> None:
    model = tiny_linear_backbone()
    freeze_module(model)
    next(model.parameters()).requires_grad = True
    with pytest.raises(BackboneNotFrozenError, match="trainable parameter"):
        assert_backbone_frozen(model)


def test_sidecar_backward_does_not_write_backbone_grads() -> None:
    torch.manual_seed(0)
    backbone = tiny_linear_backbone(8, 8)
    freeze_module(backbone)
    sidecar = LinearSidecar(hidden_size=8, bottleneck=4)
    x = torch.randn(2, 8)
    hidden = backbone(x)
    loss = sidecar(hidden).pow(2).mean()
    loss.backward()
    assert_backbone_frozen(backbone)
    assert_no_backbone_grads(backbone)
    sidecar_grads = [p.grad is not None for p in sidecar.parameters()]
    assert any(sidecar_grads)


def test_unfrozen_sidecar_is_not_confused_with_backbone() -> None:
    backbone = nn.Linear(4, 4)
    sidecar = nn.Linear(4, 4)
    freeze_module(backbone)
    assert_backbone_frozen(backbone)
    assert sidecar.weight.requires_grad is True
