"""CPU unit tests for G01-D01F4-RI03-D02 Real-Prefill K/V Transplant."""

from __future__ import annotations

import pytest
import torch
from transformers.cache_utils import DynamicCache

from pom_resa_full.fixtures.g01_d01f4_ri03_d02_holdout import (
    DEV_CANARY_SEED_OFFSET,
    INTERVENTION_SEED_OFFSET,
    LOCALIZATION_SEED_OFFSET,
    MEMORY_DELIMITER,
    QUAL_NONCE_SEED_OFFSET,
    RECOVERY_FRAC_MIN,
    RI03_D02_DEV_NAMESPACE,
    RI03_D02_QUAL_NAMESPACE,
    assert_offset_collision_free,
    freeze_generator_registration,
    ri03_d02_seed,
)
from pom_resa_full.g01_d01f4_ri03_d02 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    classify_primary,
    clone_cache,
    empty_cache_like,
    kv_byte_size,
    mask_cache_positions,
    next_stage_for,
)


@pytest.mark.parametrize(
    "offset",
    [
        DEV_CANARY_SEED_OFFSET,
        QUAL_NONCE_SEED_OFFSET,
        INTERVENTION_SEED_OFFSET,
        LOCALIZATION_SEED_OFFSET,
    ],
)
def test_seed_offsets_collision_free(offset: int) -> None:
    assert_offset_collision_free(offset)


def test_dev_qual_namespaces_differ() -> None:
    assert RI03_D02_DEV_NAMESPACE != RI03_D02_QUAL_NAMESPACE


def test_freeze_generator_registration_shape() -> None:
    reg = freeze_generator_registration()
    assert reg["work_package"] == "G01-D01F4-RI03-D02"
    assert reg["memory_delimiter"] == MEMORY_DELIMITER
    assert float(reg["gates"]["recovery_frac_min"]) == RECOVERY_FRAC_MIN


def test_allowed_classes_complete() -> None:
    assert set(ALLOWED_CLASSES) == {CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F}


def test_classify_interface_failure() -> None:
    assert (
        classify_primary(
            interface_ok=False,
            causal_ok=True,
            recovery_ok=True,
            position_sensitive=False,
            reduced_argmax_rate=1.0,
            full_argmax_rate=1.0,
            transplant_passed=True,
        )
        == CLASS_F
    )


def test_classify_reducible() -> None:
    assert (
        classify_primary(
            interface_ok=True,
            causal_ok=True,
            recovery_ok=True,
            position_sensitive=False,
            reduced_argmax_rate=0.80,
            full_argmax_rate=0.0,
            transplant_passed=True,
        )
        == CLASS_A
    )


def test_cache_mask_and_byte_size() -> None:
    cache = DynamicCache()
    k = torch.randn(1, 8, 4, 128)
    v = torch.randn(1, 8, 4, 128)
    cache.update(k, v, 0)
    masked = mask_cache_positions(cache, [1, 3])
    sizes = kv_byte_size(masked, positions=[1, 3], layers={0})
    assert sizes["positions"] == 2
    assert sizes["total_bytes"] > 0
    cloned = clone_cache(cache)
    emptied = empty_cache_like(cache)
    assert torch.allclose(emptied.layers[0].keys, torch.zeros_like(k))


def test_next_stage_preserves_prior_classifications() -> None:
    payload = next_stage_for(CLASS_B)
    assert payload["ri03_classification_unchanged"] == "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED"
    assert payload["ri03_d01_classification_unchanged"] == "DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED"
