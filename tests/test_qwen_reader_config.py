from __future__ import annotations

from pom_resa_full.config import load_frozen_reader_config
from pom_resa_full.f02_runner import run_f02
from pom_resa_full.paths import artifacts_dir, repo_root


def test_qwen_config_copies_sealed_f02_protocol() -> None:
    tiny = load_frozen_reader_config(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml")
    qwen = load_frozen_reader_config(
        repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"
    )
    assert qwen.thresholds == tiny.thresholds
    assert qwen.oracle.partition == tiny.oracle.partition
    assert qwen.oracle.n_bindings == tiny.oracle.n_bindings
    assert qwen.oracle.seed == tiny.oracle.seed
    assert qwen.oracle.cue_token_start == tiny.oracle.cue_token_start
    assert qwen.oracle.answer_token_start == tiny.oracle.answer_token_start
    assert qwen.oracle.value_scale == tiny.oracle.value_scale
    assert qwen.oracle.key_from == tiny.oracle.key_from
    assert qwen.oracle.value_from == tiny.oracle.value_from
    assert qwen.oracle.payload_rule == tiny.oracle.payload_rule
    assert qwen.geometry == tiny.geometry
    assert qwen.chassis.reader.candidates == tiny.chassis.reader.candidates
    assert qwen.chassis.reader.injection_layer == tiny.chassis.reader.injection_layer
    assert qwen.chassis.reader.gating == tiny.chassis.reader.gating
    assert qwen.chassis.reader.gate == tiny.chassis.reader.gate
    assert qwen.chassis.reader.softmax_temperature == tiny.chassis.reader.softmax_temperature
    assert qwen.chassis.reader.n_heads == tiny.chassis.reader.n_heads
    assert qwen.chassis.reader.trainable_parameter_count == 0
    assert qwen.chassis.reader.p_sep_enabled is False
    assert qwen.chassis.reader.geometry_failure_authorized is False
    assert qwen.chassis.reader.selected_interface is None
    assert qwen.chassis.backbone.kind == "qwen3"
    assert qwen.chassis.backbone.model_id == "Qwen/Qwen3-0.6B"
    assert qwen.chassis.backbone.revision == "c1899de289a04d12100db370d81485cdf75e47ca"
    assert qwen.chassis.backbone.frozen is True
    assert qwen.chassis.backbone.scientific_use_cache is False
    assert qwen.chassis.backbone.n_embd == 1024
    assert qwen.chassis.episodic.key_dim == 1024
    assert qwen.chassis.episodic.value_dim == 1024
    assert tiny.chassis.reader.selected_interface == "gated_residual"


def test_qwen_qualification_refuses_to_overwrite_tiny_f02_artifacts() -> None:
    qwen_cfg = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"
    try:
        run_f02(config_path=qwen_cfg, out_dir=artifacts_dir() / "F02", persist_ledger=False)
    except RuntimeError as exc:
        assert "must not overwrite tiny-GPT2" in str(exc)
        return
    raise AssertionError("expected RuntimeError protecting tiny F02 artifacts")
