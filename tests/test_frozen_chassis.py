from __future__ import annotations

import pytest
import torch

from pom_resa_full.backbone.freeze import assert_backbone_frozen, assert_no_backbone_grads
from pom_resa_full.chassis import build_noop_chassis
from pom_resa_full.config import load_chassis_config
from pom_resa_full.errors import BackboneNotFrozenError
from pom_resa_full.paths import repo_root


def test_chassis_step_keeps_backbone_frozen() -> None:
    cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    chassis = build_noop_chassis(cfg)
    checksum = chassis.decoder.checksum
    input_ids = torch.randint(0, cfg.backbone.vocab_size, (1, 6))
    chassis.step(input_ids)
    chassis.decoder.assert_still_frozen()
    assert_backbone_frozen(chassis.decoder.module)
    assert_no_backbone_grads(chassis.decoder.module)
    assert chassis.decoder.checksum == checksum
    assert all(v == "noop" for v in chassis.module_variants().values())


def test_intentionally_unfrozen_backbone_is_rejected() -> None:
    cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    chassis = build_noop_chassis(cfg)
    next(chassis.decoder.module.parameters()).requires_grad = True
    with pytest.raises(BackboneNotFrozenError):
        chassis.decoder.assert_still_frozen()
