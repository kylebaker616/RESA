from __future__ import annotations

from dataclasses import replace

import torch

from pom_resa_full.chassis import build_noop_chassis
from pom_resa_full.config import load_chassis_config
from pom_resa_full.memory.governance import NoOpMemoryGovernance, none_decision
from pom_resa_full.paths import repo_root
from pom_resa_full.state.fixtures import make_state
from pom_resa_full.state.schema import IntegratedMemoryState


def _memory_class_bytes(state: IntegratedMemoryState) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for name, tensor in state.tensor_map().items():
        out[name] = tensor.detach().cpu().contiguous().numpy().tobytes()
    return out


def test_force_no_memory_produces_none_read_result() -> None:
    gov = NoOpMemoryGovernance()
    state = make_state(with_e=True, with_s=True, with_f=True, with_r=True, seed=4)
    hidden = torch.zeros(1, 8)
    decision = gov.decide(hidden, state, force_no_memory=True)
    assert decision.source == "NONE"
    assert decision.trust == 0.0
    assert decision.injection_strength == 0.0
    forced = none_decision(decision.r_state)
    assert forced.source == "NONE"
    assert forced.injection_strength == 0.0

    base_cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    cfg = replace(base_cfg, flags=replace(base_cfg.flags, force_no_memory=True))
    chassis = build_noop_chassis(cfg, state=state)
    input_ids = torch.randint(0, cfg.backbone.vocab_size, (1, 6))
    output = chassis.step(input_ids)
    assert output.decision.source == "NONE"
    assert output.decision.injection_strength == 0.0
    assert output.read.injected is False
    assert output.read.source == "NONE"
    assert output.trace.read.selected_source == "NONE"


def test_toggling_force_no_memory_does_not_mutate_canonical_memory_classes() -> None:
    base_cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    initial = make_state(with_e=True, with_s=True, with_f=True, with_r=True, seed=9)
    before = _memory_class_bytes(initial)
    input_ids = torch.randint(0, base_cfg.backbone.vocab_size, (1, 6))

    out_forced = build_noop_chassis(
        replace(base_cfg, flags=replace(base_cfg.flags, force_no_memory=True)),
        state=initial.clone(),
    ).step(input_ids)
    out_free = build_noop_chassis(
        replace(base_cfg, flags=replace(base_cfg.flags, force_no_memory=False)),
        state=initial.clone(),
    ).step(input_ids)

    assert _memory_class_bytes(out_forced.state) == before
    assert _memory_class_bytes(out_free.state) == before
    assert _memory_class_bytes(out_forced.state) == _memory_class_bytes(out_free.state)
