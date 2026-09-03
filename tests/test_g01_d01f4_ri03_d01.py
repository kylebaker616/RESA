"""CPU unit tests for G01-D01F4-RI03-D01 Direct Native K/V State-Existence Autopsy.

No 8B model loaded. Tests cover:
- Fixture collision-freeness and seed isolation
- Classification tree completeness
- Ephemeral K/V clamp utility
- Attention weight diagnostic shape
- Norm envelope helpers (CPU)
"""

from __future__ import annotations

import pytest
import torch

from pom_resa_full.backbone.memory_derived_kv import (
    EphemeralMemoryDerivedKV,
    MemoryKVTelemetry,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_d01_holdout import (
    DEV_CANARY_SEED_OFFSET,
    DIRECT_KV_OPT_SEED_OFFSET,
    DIRECT_V_OPT_SEED_OFFSET,
    GENERATION_CRN_SEED_OFFSET,
    INTERVENTION_SEED_OFFSET,
    NORM_ENVELOPE_SCALE,
    QUAL_NONCE_SEED_OFFSET,
    RI03_D01_DEV_NAMESPACE,
    RI03_D01_QUAL_NAMESPACE,
    SEMANTIC_DEV_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
    ri03_d01_seed,
)
from pom_resa_full.g01_d01f4_ri03_d01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    _clamp_to_envelope,
    classify_primary,
    next_stage_for,
)

# ---------------------------------------------------------------------------
# Fixture collision-freeness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "offset",
    [
        DEV_CANARY_SEED_OFFSET,
        QUAL_NONCE_SEED_OFFSET,
        DIRECT_V_OPT_SEED_OFFSET,
        DIRECT_KV_OPT_SEED_OFFSET,
        GENERATION_CRN_SEED_OFFSET,
        INTERVENTION_SEED_OFFSET,
        SEMANTIC_DEV_SEED_OFFSET,
    ],
)
def test_seed_offsets_collision_free(offset: int) -> None:
    assert_offset_collision_free(offset)


def test_dev_qual_namespaces_differ() -> None:
    assert RI03_D01_DEV_NAMESPACE != RI03_D01_QUAL_NAMESPACE


def test_dev_qual_seeds_differ() -> None:
    dev_seed = ri03_d01_seed(DEV_CANARY_SEED_OFFSET, qualification=False)
    qual_seed = ri03_d01_seed(QUAL_NONCE_SEED_OFFSET, qualification=True)
    assert dev_seed != qual_seed


def test_seed_offset_out_of_range_rejected() -> None:
    from pom_resa_full.errors import InvalidConfigError

    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(72_050)  # RI03 range


def test_seed_offset_72999_rejected() -> None:
    from pom_resa_full.errors import InvalidConfigError

    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(72_999)


def test_seed_offset_73000_accepted() -> None:
    assert_offset_collision_free(73_000)


def test_seed_offset_73999_accepted() -> None:
    assert_offset_collision_free(73_999)


def test_seed_offset_74000_rejected() -> None:
    from pom_resa_full.errors import InvalidConfigError

    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(74_000)


# ---------------------------------------------------------------------------
# Generator registration frozen shape
# ---------------------------------------------------------------------------


def test_freeze_generator_registration_keys() -> None:
    reg = freeze_generator_registration()
    assert "work_package" in reg
    assert reg["work_package"] == "G01-D01F4-RI03-D01"
    assert "direct_v_opt" in reg
    assert "direct_kv_opt" in reg
    assert "semantic_gates" in reg
    assert float(reg["direct_v_opt"]["norm_envelope_l2"]) == float(NORM_ENVELOPE_SCALE)


# ---------------------------------------------------------------------------
# Classification tree
# ---------------------------------------------------------------------------


def test_allowed_classes_complete() -> None:
    assert set(ALLOWED_CLASSES) == {CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F}


def test_classify_leakage_returns_f() -> None:
    primary = classify_primary(
        task2_passed=True,
        task3_passed=True,
        task4_passed=True,
        task5_passed=True,
        task5_ran=True,
        leakage_ok=False,
        ephemeral_ok=True,
    )
    assert primary == CLASS_F


def test_classify_ephemeral_fail_returns_f() -> None:
    primary = classify_primary(
        task2_passed=False,
        task3_passed=False,
        task4_passed=False,
        task5_passed=False,
        task5_ran=False,
        leakage_ok=True,
        ephemeral_ok=False,
    )
    assert primary == CLASS_F


def test_classify_all_pass_returns_a() -> None:
    primary = classify_primary(
        task2_passed=True,
        task3_passed=False,
        task4_passed=True,
        task5_passed=True,
        task5_ran=True,
        leakage_ok=True,
        ephemeral_ok=True,
    )
    assert primary == CLASS_A


def test_classify_task4_pass_no_semantic_returns_b() -> None:
    primary = classify_primary(
        task2_passed=True,
        task3_passed=False,
        task4_passed=True,
        task5_passed=False,
        task5_ran=True,
        leakage_ok=True,
        ephemeral_ok=True,
    )
    assert primary == CLASS_B


def test_classify_no_direct_kv_returns_e() -> None:
    primary = classify_primary(
        task2_passed=False,
        task3_passed=False,
        task4_passed=False,
        task5_passed=False,
        task5_ran=False,
        leakage_ok=True,
        ephemeral_ok=True,
    )
    assert primary == CLASS_E


def test_classify_task2_pass_task4_fail_returns_c_or_d() -> None:
    # When TASK 2 passes (direct V with fixed K) but TASK 4 (bank qualification) fails,
    # the classifier treats fixed-K success (task2) + bank failure as a heuristic-K or V failure.
    # The exact class depends on the tree; verify it's one of the expected classes.
    primary = classify_primary(
        task2_passed=True,
        task3_passed=False,
        task4_passed=False,
        task5_passed=False,
        task5_ran=False,
        leakage_ok=True,
        ephemeral_ok=True,
    )
    # task2 pass + task4 fail: CLASS_C or CLASS_D depending on tree
    assert primary in (CLASS_C, CLASS_D)


def test_classify_task3_pass_task2_fail_returns_c() -> None:
    primary = classify_primary(
        task2_passed=False,
        task3_passed=True,
        task4_passed=False,
        task5_passed=False,
        task5_ran=False,
        leakage_ok=True,
        ephemeral_ok=True,
    )
    assert primary == CLASS_C


def test_next_stage_for_all_classes() -> None:
    for cls in ALLOWED_CLASSES:
        ns = next_stage_for(cls)
        assert "next" in ns
        assert "ri03_classification_unchanged" in ns


# ---------------------------------------------------------------------------
# _clamp_to_envelope CPU
# ---------------------------------------------------------------------------


def test_clamp_to_envelope_under_ceiling() -> None:
    t = torch.ones(4, 8, 128) * 0.01
    result = _clamp_to_envelope(t, 50.0)
    norm = float(torch.linalg.vector_norm(result.float()).item())
    # Well within ceiling — should not be modified significantly
    orig_norm = float(torch.linalg.vector_norm(t.float()).item())
    assert abs(norm - orig_norm) < 1e-3


def test_clamp_to_envelope_over_ceiling() -> None:
    # _clamp_to_envelope norms along dim=-1, so each row of shape [128] is clamped independently
    t = torch.ones(1, 1, 128) * 10.0  # single row: large norm
    ceiling = 5.0
    result = _clamp_to_envelope(t, ceiling)
    # Each row's L2 norm should be <= ceiling
    per_row_norm = float(torch.linalg.vector_norm(result[0, 0].float()).item())
    assert per_row_norm <= ceiling + 1e-3


def test_clamp_to_envelope_zeros_unchanged() -> None:
    t = torch.zeros(1, 8, 128)
    result = _clamp_to_envelope(t, 50.0)
    assert float(result.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# MemoryKVTelemetry attention weight fields
# ---------------------------------------------------------------------------


def test_memory_kv_telemetry_has_attention_fields() -> None:
    tel = MemoryKVTelemetry()
    d = tel.as_dict()
    assert "memory_attention_mass" in d
    assert "max_memory_attention_weight" in d
    assert "ordinary_attention_mass" in d
    assert d["memory_attention_mass"] == 0.0


# ---------------------------------------------------------------------------
# EphemeralMemoryDerivedKV attention weight capture flag
# ---------------------------------------------------------------------------


def test_reader_has_capture_attention_weights_attr() -> None:
    from pom_resa_full.backbone.memory_derived_kv import QWEN3_8B_HEAD_DIM, QWEN3_8B_KV_HEADS

    reader = EphemeralMemoryDerivedKV(
        hidden_dim=3584,
        e_dim=1024,
        n_slots=32,
        layer_index=20,
        n_kv_heads=QWEN3_8B_KV_HEADS,
        head_dim=QWEN3_8B_HEAD_DIM,
        seed=73_050,
    )
    assert hasattr(reader, "capture_attention_weights")
    assert reader.capture_attention_weights is False


def test_reader_extract_attention_weight_diagnostics_without_weights() -> None:
    from pom_resa_full.backbone.memory_derived_kv import QWEN3_8B_HEAD_DIM, QWEN3_8B_KV_HEADS

    reader = EphemeralMemoryDerivedKV(
        hidden_dim=3584,
        e_dim=1024,
        n_slots=32,
        layer_index=20,
        n_kv_heads=QWEN3_8B_KV_HEADS,
        head_dim=QWEN3_8B_HEAD_DIM,
        seed=73_050,
    )
    diag = reader.extract_attention_weight_diagnostics()
    assert diag["memory_attention_mass"] == 0.0
    assert diag["max_memory_attention_weight"] == 0.0
    assert diag["ordinary_attention_mass"] == 0.0


def test_reader_extract_attention_weight_diagnostics_with_fake_weights() -> None:
    from pom_resa_full.backbone.memory_derived_kv import QWEN3_8B_HEAD_DIM, QWEN3_8B_KV_HEADS

    reader = EphemeralMemoryDerivedKV(
        hidden_dim=3584,
        e_dim=1024,
        n_slots=32,
        layer_index=20,
        n_kv_heads=QWEN3_8B_KV_HEADS,
        head_dim=QWEN3_8B_HEAD_DIM,
        seed=73_050,
    )
    # Fake attention weights: [batch=1, heads=4, q=2, k=5] (n_mem=2, n_current=3)
    w = torch.softmax(torch.randn(1, 4, 2, 5), dim=-1)
    reader._last_attn_weights = w
    reader._last_n_mem = 2
    diag = reader.extract_attention_weight_diagnostics()
    assert diag["memory_attention_mass"] > 0.0
    assert diag["max_memory_attention_weight"] > 0.0
    assert diag["ordinary_attention_mass"] > 0.0
    # Memory mass should be sum over first 2 positions / total
    mem_mass = float(w[..., :2].mean().item())
    assert abs(diag["memory_attention_mass"] - mem_mass) < 1e-5
