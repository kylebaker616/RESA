"""CPU unit tests for G01-D01F4-RI03-D02-R02."""

from __future__ import annotations

import pytest

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r01_holdout import (
    FULL_CONTEXT_ARGMAX_MIN as R01_ARGMAX_MIN,
)
from pom_resa_full.fixtures.g01_d01f4_ri03_d02_r02_holdout import (
    CALIBRATION_SEED_OFFSET,
    FORMAT_ID,
    FREE_GEN_SEED_OFFSET,
    FULL_CONTEXT_CANDIDATE_ACC_MIN,
    INTERVENTION_SEED_OFFSET,
    LAYER_DEV_SEED_OFFSET,
    LOCALIZATION_DEV_SEED_OFFSET,
    MIN_QUAL_EVALUATIONS,
    N_BINDINGS,
    N_TASK4_QUAL_BANKS,
    POM_INHERITED_STATE_CEILING_BYTES,
    REDUCTION_QUAL_SEED_OFFSET,
    REDUCTION_RUNGS,
    RI03_D02_R02_DEV_NAMESPACE,
    RI03_D02_R02_QUAL_NAMESPACE,
    TASK4_QUAL_SEED_OFFSET,
    TRANSPLANT_MARGIN_RECOVERY_MIN,
    WRONG_PERM_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
    render_memory_text,
    render_query_text,
    ri03_d02_r02_seed,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as R01_CLASS_E
from pom_resa_full.g01_d01f4_ri03_d02_r02 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    INTERPRETATION_CORRECTIONS,
    WORK_PACKAGE,
    candidate_rank_and_margin,
    classify_primary,
    next_stage_for,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


@pytest.mark.parametrize(
    "offset",
    [
        CALIBRATION_SEED_OFFSET,
        TASK4_QUAL_SEED_OFFSET,
        LOCALIZATION_DEV_SEED_OFFSET,
        REDUCTION_QUAL_SEED_OFFSET,
        INTERVENTION_SEED_OFFSET,
        LAYER_DEV_SEED_OFFSET,
        FREE_GEN_SEED_OFFSET,
        WRONG_PERM_SEED_OFFSET,
    ],
)
def test_seed_offsets_collision_free(offset: int) -> None:
    assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(61_000)


def test_does_not_reuse_r01_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(75_050)


def test_does_not_reuse_d02_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(74_050)


def test_dev_qual_namespaces_differ() -> None:
    assert RI03_D02_R02_DEV_NAMESPACE != RI03_D02_R02_QUAL_NAMESPACE
    assert ri03_d02_r02_seed(CALIBRATION_SEED_OFFSET, qualification=False) != ri03_d02_r02_seed(
        TASK4_QUAL_SEED_OFFSET, qualification=True
    )


def test_r01_gate_is_preserved_and_not_rewritten() -> None:
    assert R01_CLASS_E == "FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED"
    assert R01_ARGMAX_MIN == 0.75
    assert INTERPRETATION_CORRECTIONS["r01_classification_preserved"] == R01_CLASS_E
    assert INTERPRETATION_CORRECTIONS["do_not_reinterpret_r01_as_cache_failure"] is True
    assert INTERPRETATION_CORRECTIONS["r01_frozen_gate_not_rewritten"] is True
    assert INTERPRETATION_CORRECTIONS["this_package_is_new_prospective_diagnostic"] is True
    assert CLASS_E != R01_CLASS_E


def test_candidate_set_is_not_global_argmax() -> None:
    assert FULL_CONTEXT_CANDIDATE_ACC_MIN == 0.875
    rank, margin, winner = candidate_rank_and_margin(
        [-1.0, -3.0, -0.2, -4.0, -5.0, -6.0, -7.0, -8.0], correct_index=2
    )
    assert rank == 0
    assert winner == 2
    assert margin == pytest.approx((-0.2) - (-1.0))


def test_eight_bindings_and_thirty_two_evaluations() -> None:
    assert N_BINDINGS == 8
    assert N_TASK4_QUAL_BANKS == 4
    assert MIN_QUAL_EVALUATIONS == 32
    assert N_BINDINGS * N_TASK4_QUAL_BANKS == 32


def test_lookup_format_has_no_correct_marker() -> None:
    memory = render_memory_text([("alpha", "bravo"), ("charlie", "delta")])
    query = render_query_text("alpha")
    assert memory.startswith("Lookup table:")
    assert "alpha -> bravo" in memory
    assert query == "Query:\nalpha -> "
    assert "correct" not in memory.lower()
    assert "correct" not in query.lower()
    assert FORMAT_ID == "lookup_table_eight_bindings_query_arrow_v1"


def test_allowed_classes_complete() -> None:
    assert set(ALLOWED_CLASSES) == {CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F}


def test_classify_unqualified_probe() -> None:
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


def test_next_stage_preserves_prior_and_firewalls() -> None:
    payload = next_stage_for(CLASS_C)
    assert payload["ri03_classification_unchanged"] == "NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED"
    assert payload["ri03_d01_classification_unchanged"] == "DIRECT_NATIVE_KV_STATE_NOT_DEMONSTRATED"
    assert payload["ri03_d02_classification_unchanged"] == (
        "REAL_PREFILL_KV_TRANSPLANT_PASS_DISTRIBUTED_ONLY"
    )
    assert payload["ri03_d02_r01_classification_unchanged"] == (
        "FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED"
    )
    assert payload["trained_reader"] is False
    assert payload["used_compact_e"] is False
    assert payload["scored_memorytrap"] is False
    assert payload["opened_61000"] is False
    assert payload["f12_implemented"] is False
    assert payload["do_not_resume_free_one_layer_kv_optimization"] is True
    assert payload["authorize_early_continuous_memory_tokens_v1"] is True
    assert payload["do_not_implement_early_memory_token_architecture_in_this_run"] is True


def test_reduction_ladder_includes_requested_rungs() -> None:
    assert REDUCTION_RUNGS == ("full", 16, 8, 4, 2, 1)


def test_recovery_gate_is_stricter_than_d02_computation_equivalence() -> None:
    assert TRANSPLANT_MARGIN_RECOVERY_MIN == 0.90


def test_registration_shape() -> None:
    reg = freeze_generator_registration()
    assert reg["work_package"] == WORK_PACKAGE
    assert reg["does_not_open_61000"] is True
    assert reg["does_not_rewrite_r01_frozen_gate"] is True
    assert reg["r01_gate_preserved"] == "FULL_CONTEXT_NONCE_TASK_NOT_QUALIFIED"
    assert reg["format_spec"]["n_bindings"] == 8
    assert reg["eligibility_not_defined_by_model_probability"] is True


def test_stale_rental_anchor_unchanged() -> None:
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
