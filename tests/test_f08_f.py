from __future__ import annotations

from dataclasses import replace

import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import load_chassis_config, load_phase_f_config, parse_flags
from pom_resa_full.eval.fast_plastic import continuation_diverges, f_logical_bytes, omit_field
from pom_resa_full.memory.fast_plastic import MoNeDeltaFastPlastic
from pom_resa_full.paths import repo_root
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState, empty_fast_plastic


def test_phase_f_yaml_loads_f_only() -> None:
    cfg = load_phase_f_config(repo_root() / "configs" / "resa_full" / "phase_f.yaml")
    assert cfg.chassis.flags.enable_F is True
    assert cfg.chassis.flags.enable_E is False
    assert cfg.chassis.flags.enable_S is False
    assert cfg.chassis.flags.enable_trust_gate is False
    assert cfg.chassis.flags.enable_joint_arbitration is False
    assert cfg.f_operator.kind == "mone_delta_v1"
    assert cfg.f_curriculum.diffuse_len == 48
    assert cfg.thresholds.f_complementary_min_lift_vs_e == 0.05
    assert cfg.chassis.reader.interface == "noop"


def test_mone_delta_large_hidden_stays_finite() -> None:
    op = MoNeDeltaFastPlastic(input_dim=8, n_layers=1, rank=4, hidden_dim=8, projection_seed=0)
    hidden = torch.randn(1, 2, 8) * 1.0e4
    value = torch.randn(8) * 50.0
    state = empty_fast_plastic(n_layers=1, rank=4, hidden_dim=8)
    for _ in range(48):
        updated = op.update(hidden, state, value=value)
        assert updated is not None
        assert torch.isfinite(updated.fast_weights).all()
        state = updated
    residual = op.read(hidden, state)
    assert residual is not None
    assert torch.isfinite(residual).all()


def test_mone_delta_update_requires_all_f_fields() -> None:
    op = MoNeDeltaFastPlastic(input_dim=8, n_layers=1, rank=4, hidden_dim=8, projection_seed=0)
    hidden = torch.randn(1, 2, 8)
    value = torch.randn(8)
    s0 = empty_fast_plastic(n_layers=1, rank=4, hidden_dim=8)
    s1 = op.update(hidden, s0, value=value)
    assert s1 is not None
    assert int(s1.step_counter.item()) == 1
    assert not torch.equal(s1.fast_weights, s0.fast_weights)
    residual = op.read(hidden, s1)
    assert residual is not None
    assert residual.shape == (8,)
    for field in ("fast_weights", "momentum", "update_acc", "step_counter"):
        omitted = omit_field(s1, field)
        row = continuation_diverges(op, hidden, s1, omitted, value=value)
        assert row["required"] is True, field


def test_f_logical_bytes_matches_schema() -> None:
    state = empty_fast_plastic(n_layers=1, rank=8, hidden_dim=16)
    logical = sum(int(t.numel() * t.element_size()) for t in state.tensor_map().values())
    assert logical == f_logical_bytes(n_layers=1, rank=8, hidden_dim=16)
    wrapped = IntegratedMemoryState(F=state, work_package="F08")
    assert hash_state(wrapped) == hash_state(wrapped.clone())


def test_tiny_chassis_enable_f_injects_and_scans_clean() -> None:
    cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    flags = parse_flags({**cfg.flags.as_dict(), "enable_F": True})
    cfg = replace(cfg, flags=flags, work_package="F08")
    chassis = build_chassis(cfg)
    assert chassis.fast_plastic.variant == "mone_delta_v1"
    assert chassis.state.F is not None
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    chassis.write_fast_binding(ids, 3)
    after = chassis.probe(ids)
    chassis.runtime.force_no_memory = True
    forced = chassis.probe(ids)
    assert not torch.equal(after.detach().cpu(), forced.detach().cpu())
    assert chassis.hidden_carrier_scan() == []
