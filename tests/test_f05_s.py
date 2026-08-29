from __future__ import annotations

from dataclasses import replace

import torch

from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import load_frozen_reader_config, load_phase_s_config
from pom_resa_full.eval.s_qualification import (
    classify_squal,
    donor_swap_row,
    geometry_warning,
    pairwise_cosines,
    sham_state,
)
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.paths import repo_root
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import ContextState, empty_context, empty_episodic, empty_state
from pom_resa_full.training.curriculum import context_ids


def test_phase_s_yaml_loads_s_on() -> None:
    cfg = load_phase_s_config(repo_root() / "configs" / "resa_full" / "phase_s.yaml")
    assert cfg.chassis.flags.enable_S is True
    assert cfg.chassis.flags.enable_E is True
    assert cfg.chassis.flags.enable_Cpsi is True
    assert cfg.chassis.flags.freeze_E_writes is True
    assert cfg.chassis.flags.enable_context_gate is False
    assert cfg.s_operator.kind == "gdn2"
    assert cfg.s_operator.write_init_bias == 1.0
    assert cfg.context_curriculum.n_schemas == 2
    assert cfg.context_curriculum.schema_a_marker == 11000
    assert cfg.thresholds.squal_readout_min_accuracy == 0.875


def test_gdn2_recurrence_changes_state_and_has_grad() -> None:
    op = GDN2ContextState(input_dim=8, state_dim=4)
    hidden = torch.randn(1, 2, 8)
    s0 = torch.zeros(4)
    s1 = op.recurrence(hidden, s0)
    assert s1.shape == (4,)
    assert torch.isfinite(s1).all()
    loss = s1.pow(2).sum()
    loss.backward()  # type: ignore[no-untyped-call]
    grads = [p.grad for p in op.operator_parameters() if p.grad is not None]
    assert grads


def test_gdn2_erase_and_write_are_decoupled() -> None:
    op = GDN2ContextState(input_dim=8, state_dim=8)
    hidden = torch.ones(8)
    s = torch.arange(8, dtype=torch.float32)
    out = op.recurrence(hidden, s)
    assert out.shape == s.shape
    assert not torch.equal(out.detach(), s)


def test_query_bias_zero_at_init() -> None:
    op = GDN2ContextState(input_dim=8, state_dim=4)
    state = ContextState(hidden=torch.ones(4))
    bias = op.query_bias(state)
    assert torch.equal(bias.detach(), torch.zeros_like(bias))


def test_geometry_warning_is_not_a_fail() -> None:
    from pom_resa_full.config import ThresholdSpec

    thresh = ThresholdSpec()
    assert geometry_warning(mean_pairwise_cosine=0.999, rank=1.0, thresholds=thresh) is True
    assert geometry_warning(mean_pairwise_cosine=0.2, rank=4.0, thresholds=thresh) is False
    assert (
        classify_squal(
            readout_acc=1.0,
            donor_acc=1.0,
            sham_acc=0.5,
            e_hash_ok=True,
            thresholds=thresh,
        )
        == "SQUAL_PASS"
    )


def test_squal_fail_readout_and_causal() -> None:
    from pom_resa_full.config import ThresholdSpec

    thresh = ThresholdSpec()
    assert (
        classify_squal(
            readout_acc=0.5,
            donor_acc=1.0,
            sham_acc=0.5,
            e_hash_ok=True,
            thresholds=thresh,
        )
        == "SQUAL_FAIL_READOUT"
    )
    assert (
        classify_squal(
            readout_acc=1.0,
            donor_acc=0.5,
            sham_acc=0.5,
            e_hash_ok=True,
            thresholds=thresh,
        )
        == "SQUAL_FAIL_CAUSAL"
    )
    assert (
        classify_squal(
            readout_acc=1.0,
            donor_acc=1.0,
            sham_acc=0.9,
            e_hash_ok=True,
            thresholds=thresh,
        )
        == "SQUAL_FAIL_CAUSAL"
    )


def test_tiny_chassis_updates_s_and_not_e_when_writes_frozen() -> None:
    frozen = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    flags = replace(
        frozen.chassis.flags,
        enable_E=True,
        enable_admission=True,
        enable_S=True,
        freeze_E_writes=True,
    )
    reader = replace(frozen.chassis.reader, address_mode="cosine_top1_v1")
    cfg = replace(frozen.chassis, flags=flags, reader=reader, work_package="F05")
    chassis = build_chassis(cfg)
    assert chassis.state.S is not None
    before_e = chassis.state.E.clone() if chassis.state.E is not None else None
    before_s = chassis.state.S.hidden.clone()
    chassis.observe_context(context_ids(3), persist=True)
    assert chassis.state.S is not None
    assert not torch.equal(chassis.state.S.hidden, before_s)
    assert before_e is not None and chassis.state.E is not None
    assert torch.equal(before_e.keys, chassis.state.E.keys)


def test_donor_swap_leaves_e_hash() -> None:
    op = GDN2ContextState(input_dim=4, state_dim=4)
    e = empty_episodic(n_slots=4, key_dim=4, value_dim=4)
    recipient = empty_state(work_package="F05")
    recipient.E = e
    recipient.S = empty_context(hidden_dim=4)
    donor = ContextState(hidden=torch.tensor([1.0, 0.0, 0.0, 0.0]))
    row = donor_swap_row(op, recipient, donor, expected_schema=0, kind="valid_S_A", seed=0)
    assert row["e_hash_unchanged"] == 1
    assert hash_state(recipient) != 0


def test_pairwise_cosine_on_orthogonal() -> None:
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.0, 1.0])
    assert pairwise_cosines([a, b])[0] == 0.0


def test_sham_has_same_norm() -> None:
    template = ContextState(hidden=torch.ones(8) * 3.0)
    sham = sham_state(template, seed=0)
    assert torch.allclose(sham.hidden.norm(), template.hidden.norm(), rtol=1e-5)
