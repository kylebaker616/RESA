"""CPU unit tests for G01-D01F4-RI03-D02-R01."""

from __future__ import annotations

import pytest

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r01_holdout import (
    CALIBRATION_SEED_OFFSET,
    FREE_GEN_SEED_OFFSET,
    INTERVENTION_SEED_OFFSET,
    LAYER_DEV_SEED_OFFSET,
    LOCALIZATION_DEV_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    PROMPT_TEMPLATES,
    REDUCTION_QUAL_SEED_OFFSET,
    REDUCTION_RUNGS,
    RI03_D02_R01_DEV_NAMESPACE,
    RI03_D02_R01_QUAL_NAMESPACE,
    TASK1_QUAL_SEED_OFFSET,
    TRANSPLANT_RECOVERY_MIN,
    assert_offset_collision_free,
    freeze_generator_registration,
    ri03_d02_r01_seed,
    token_is_ordinary_surface,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri03_d02_r01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    INTERPRETATION_CORRECTIONS,
    WORK_PACKAGE,
    classify_primary,
    next_stage_for,
    select_template_id,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


@pytest.mark.parametrize(
    "offset",
    [
        CALIBRATION_SEED_OFFSET,
        TASK1_QUAL_SEED_OFFSET,
        LOCALIZATION_DEV_SEED_OFFSET,
        REDUCTION_QUAL_SEED_OFFSET,
        INTERVENTION_SEED_OFFSET,
        LAYER_DEV_SEED_OFFSET,
        FREE_GEN_SEED_OFFSET,
    ],
)
def test_seed_offsets_collision_free(offset: int) -> None:
    assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(61_000)


def test_does_not_reuse_d02_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(74_050)


def test_dev_qual_namespaces_differ() -> None:
    assert RI03_D02_R01_DEV_NAMESPACE != RI03_D02_R01_QUAL_NAMESPACE
    assert ri03_d02_r01_seed(CALIBRATION_SEED_OFFSET, qualification=False) != ri03_d02_r01_seed(
        TASK1_QUAL_SEED_OFFSET, qualification=True
    )


def test_exactly_three_registered_templates() -> None:
    assert len(PROMPT_TEMPLATES) == 3
    ids = [t.template_id for t in PROMPT_TEMPLATES]
    assert len(set(ids)) == 3
    for template in PROMPT_TEMPLATES:
        assert "{cue}" in template.memory
        assert "{answer}" in template.memory
        assert "{cue}" in template.query
        assert "Answer:" in template.query or "code=" in template.query


def test_ordinary_surface_rejects_nonce_like_tokens() -> None:
    assert token_is_ordinary_surface("apple")
    assert token_is_ordinary_surface("K7x")
    assert not token_is_ordinary_surface(" apple")
    assert not token_is_ordinary_surface("")
    assert not token_is_ordinary_surface("@@@")
    assert not token_is_ordinary_surface("x")
    assert not token_is_ordinary_surface("12")


def test_allowed_classes_complete() -> None:
    assert set(ALLOWED_CLASSES) == {CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F}


def test_classify_unqualified_task() -> None:
    assert (
        classify_primary(
            protocol_ok=True,
            task_qualified=False,
            transplant_ok=True,
            qualified_rungs=[{"total_bytes": 100, "rung": "1", "layer_group": "all_layers"}],
        )
        == CLASS_E
    )


def test_classify_transplant_failure() -> None:
    assert (
        classify_primary(
            protocol_ok=True,
            task_qualified=True,
            transplant_ok=False,
            qualified_rungs=[],
        )
        == CLASS_D
    )


def test_classify_protocol_failure() -> None:
    assert (
        classify_primary(
            protocol_ok=False,
            task_qualified=True,
            transplant_ok=True,
            qualified_rungs=[],
        )
        == CLASS_F
    )


def test_classify_within_budget() -> None:
    assert (
        classify_primary(
            protocol_ok=True,
            task_qualified=True,
            transplant_ok=True,
            qualified_rungs=[
                {
                    "rung": "1",
                    "layer_group": "all_layers",
                    "total_bytes": POM_INHERITED_STATE_CEILING_BYTES,
                }
            ],
        )
        == CLASS_A
    )


def test_classify_reducible_over_budget() -> None:
    assert (
        classify_primary(
            protocol_ok=True,
            task_qualified=True,
            transplant_ok=True,
            qualified_rungs=[
                {
                    "rung": "2",
                    "layer_group": "all_layers",
                    "total_bytes": POM_INHERITED_STATE_CEILING_BYTES + 1,
                }
            ],
        )
        == CLASS_B
    )


def test_classify_distributed_over_budget() -> None:
    assert (
        classify_primary(
            protocol_ok=True,
            task_qualified=True,
            transplant_ok=True,
            qualified_rungs=[
                {
                    "rung": "full",
                    "layer_group": "all_layers",
                    "total_bytes": 1_500_000,
                }
            ],
        )
        == CLASS_C
    )


def test_unqualified_one_position_is_not_in_budget_evidence() -> None:
    assert (
        classify_primary(
            protocol_ok=True,
            task_qualified=True,
            transplant_ok=True,
            qualified_rungs=[
                {
                    "rung": "full",
                    "layer_group": "all_layers",
                    "total_bytes": 1_500_000,
                }
            ],
        )
        != CLASS_A
    )


def test_select_template_highest_argmax() -> None:
    rows = [
        {"template_id": "T1_explicit_code_answer", "argmax_is_target_a": 1, "lift_a_minus_b": 0.1},
        {"template_id": "T1_explicit_code_answer", "argmax_is_target_a": 0, "lift_a_minus_b": 0.1},
        {"template_id": "T2_access_code_only", "argmax_is_target_a": 1, "lift_a_minus_b": 2.0},
        {"template_id": "T2_access_code_only", "argmax_is_target_a": 1, "lift_a_minus_b": 2.0},
        {"template_id": "T3_lookup_table", "argmax_is_target_a": 0, "lift_a_minus_b": 9.0},
        {"template_id": "T3_lookup_table", "argmax_is_target_a": 0, "lift_a_minus_b": 9.0},
    ]
    assert select_template_id(rows) == "T2_access_code_only"


def test_next_stage_preserves_prior_and_firewalls() -> None:
    payload = next_stage_for(CLASS_C)
    assert payload["ri03_classification_unchanged"] == "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED"
    assert payload["ri03_d01_classification_unchanged"] == "DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED"
    assert payload["ri03_d02_classification_unchanged"] == (
        "REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY"
    )
    assert payload["trained_reader"] is False
    assert payload["used_compact_e"] is False
    assert payload["scored_memorytrap"] is False
    assert payload["opened_61000"] is False
    assert payload["f12_implemented"] is False
    assert payload["do_not_implement_early_memory_token_architecture_in_this_run"] is True
    assert payload["authorize_early_continuous_memory_tokens_v1"] is True


def test_interpretation_corrections_are_prospective() -> None:
    assert INTERPRETATION_CORRECTIONS["original_control_a_argmax_accuracy"] == "0/8"
    assert INTERPRETATION_CORRECTIONS["do_not_rewrite_sealed_reports"] is True


def test_reduction_ladder_includes_requested_rungs() -> None:
    assert REDUCTION_RUNGS == ("full", 16, 8, 4, 2, 1)


def test_recovery_gate_is_stricter_than_d02_computation_equivalence() -> None:
    assert TRANSPLANT_RECOVERY_MIN == 0.90


def test_registration_shape() -> None:
    reg = freeze_generator_registration()
    assert reg["work_package"] == WORK_PACKAGE
    assert reg["does_not_open_61000"] is True
    assert len(reg["prompt_templates"]) == 3


def test_stale_rental_anchor_unchanged() -> None:
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
