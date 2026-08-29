from __future__ import annotations

import pytest

from pom_resa_full.backbone.frozen_decoder import build_tiny_gpt2
from pom_resa_full.config import FrozenReaderConfig, load_chassis_config, load_frozen_reader_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.key_geometry import run_key_geometry
from pom_resa_full.eval.oracle_payload import (
    build_oracle_episodic,
    load_oracle_bindings,
    oracle_state_from_e,
)
from pom_resa_full.eval.oracle_reader import (
    SELECTIVE_PASS,
    evaluate_o1,
    make_reader_chassis,
    probe_binding,
    qualify_interface,
)
from pom_resa_full.interventions.runtime import make_intervention_id
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, substitute_slot
from pom_resa_full.memory.pattern_sep import PatternSeparator
from pom_resa_full.paths import repo_root


def _frozen() -> FrozenReaderConfig:
    return load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")


def test_frozen_reader_thresholds_are_sealed() -> None:
    frozen = _frozen()
    assert frozen.thresholds.o2_min_diagonal_accuracy == 1.0
    assert frozen.thresholds.o1_min_logprob_lift == 0.25
    assert frozen.oracle.partition == "dev"
    assert frozen.oracle.key_from == "frozen_last_hidden"
    assert frozen.chassis.reader.p_sep_enabled is False
    assert frozen.chassis.reader.trainable_parameter_count == 0


def test_oracle_bindings_are_dev_only() -> None:
    frozen = _frozen()
    bindings = load_oracle_bindings(frozen.oracle)
    assert len(bindings) == 8
    assert {b.slot for b in bindings} == set(range(8))


def test_p_sep_fails_closed_without_geometry_authorization() -> None:
    with pytest.raises(InvalidConfigError, match="P_sep"):
        PatternSeparator(enabled=True, geometry_failure_authorized=False)


def test_intervention_ids_are_deterministic() -> None:
    a = make_intervention_id("slot-substitute", {"slot": "3", "interface": "gated_residual"})
    b = make_intervention_id("slot-substitute", {"slot": "3", "interface": "gated_residual"})
    c = make_intervention_id("slot-substitute", {"slot": "4", "interface": "gated_residual"})
    assert a == b
    assert a != c
    assert a.startswith("slot-substitute:")


def test_gated_residual_o1_and_o2_selective_pass() -> None:
    frozen = _frozen()
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    report = qualify_interface(frozen, decoder, bindings, "gated_residual")
    assert report["o1"]["passed"] is True
    assert report["intact_accuracy"] == 1.0
    assert report["classification"] == SELECTIVE_PASS
    assert report["swap_ok"] is True
    assert report["trainable_parameter_count"] == 0


def test_single_slot_substitution_is_localized() -> None:
    frozen = _frozen()
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    report = qualify_interface(frozen, decoder, bindings, "gated_residual")
    donor_rows = [r for r in report["swap_rows"] if r["kind"] == "donor" and r["target_slot"] == 0]
    target = next(r for r in donor_rows if r["probe_slot"] == 0)
    unrelated = [r for r in donor_rows if r["probe_slot"] != 0]
    assert target["predicted_id"] != target["intact_id"]
    assert all(r["predicted_id"] == r["intact_id"] for r in unrelated)


def test_force_no_memory_blocks_oracle_injection() -> None:
    frozen = _frozen()
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    e = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=frozen.oracle.value_scale,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    o1 = evaluate_o1(frozen.chassis, decoder, e, bindings[0], frozen.thresholds, "gated_residual")
    assert o1["passed"] is True
    chassis = make_reader_chassis(frozen.chassis, decoder, oracle_state_from_e(e), "gated_residual")
    chassis.apply_intervention("force-no-memory", scope="unit")
    out = chassis.step(bindings[0].cue_ids())
    assert out.read.injected is False
    assert out.read.source == "NONE"
    assert out.trace.read.selected_source == "NONE"
    assert out.trace.intervention_id is not None


def test_telemetry_records_state_read_write_boundary() -> None:
    frozen = _frozen()
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    e = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=frozen.oracle.value_scale,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    chassis = make_reader_chassis(frozen.chassis, decoder, oracle_state_from_e(e), "gated_residual")
    out = chassis.step(bindings[0].cue_ids())
    trace = out.trace.as_dict()
    assert "state" in trace and "read" in trace and "write" in trace
    assert out.trace.state.e_before_hash
    assert out.trace.state.e_after_hash
    assert out.trace.read.interface == "gated_residual"
    assert out.trace.read.selected_source == "E"
    assert out.trace.read.injection_layer == -1
    assert out.sanitation.ok is True


def test_substitute_slot_keeps_untouched_bytes() -> None:
    frozen = _frozen()
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    e = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=frozen.oracle.value_scale,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    recipient = oracle_state_from_e(e)
    donor_e = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=frozen.oracle.value_scale * 0.5,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    donor = oracle_state_from_e(donor_e)
    out = substitute_slot(recipient, donor, 2)
    assert recipient.E is not None and out.E is not None
    assert_untouched_slots(recipient.E, out.E, touched={2})


def test_key_geometry_does_not_enable_p_sep() -> None:
    frozen = _frozen()
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    report = run_key_geometry(decoder, bindings, frozen.geometry)
    assert report["p_sep_enabled"] is False
    assert report["tap"] == "last_hidden"


def test_f01_chassis_yaml_still_noop() -> None:
    cfg = load_chassis_config(repo_root() / "configs" / "resa_full" / "chassis.yaml")
    assert cfg.reader.interface == "noop"


def test_cross_attention_and_kv_prefix_constructible() -> None:
    frozen = _frozen()
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
    bindings = load_oracle_bindings(frozen.oracle)
    e = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=frozen.oracle.value_scale,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    for name in ("cross_attention", "kv_prefix"):
        chassis = make_reader_chassis(frozen.chassis, decoder, oracle_state_from_e(e), name)
        result = probe_binding(chassis, bindings[0])
        assert result.logits.shape[-1] == frozen.chassis.backbone.vocab_size
