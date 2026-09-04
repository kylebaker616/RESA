"""CPU unit tests for G01-D01F4-RI04-D03 large-universe token-ID compiler.

No 8B model loaded.
"""

from __future__ import annotations

from typing import Any

import torch

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_INPUT_DIMS,
    NonlinearSharedCompiler,
    bound_row_l2,
    compiler_features,
    row_l2_norms,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d03_holdout import (
    ALT_B_LM_HEAD_TOP1_MIN,
    CANDIDATE_ACC_MIN,
    COMPILER_ARMS,
    COMPILER_BIAS,
    CUES_PER_ANSWER,
    DECODE_EVAL_ANSWERS,
    DEV_EVAL_SEED_OFFSET,
    ELIGIBLE_TOKEN_TARGET_MIN,
    EXCLUSION_RULE_V1,
    EXPECTED_TOTAL_BYTES,
    HELD_OUT_QUERY_TEMPLATE_SPECS,
    MEAN_MARGIN_MIN_NATS,
    MIN_EXPOSURES_PER_ANSWER,
    MIN_QUAL_EVALUATIONS,
    OPTIONAL_ANSWER_SCALE,
    PARTITION_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    QUAL_SEED_OFFSET,
    QUERY_TEMPLATE_SPECS,
    REGISTERED_ANSWER_SCALES,
    SELECTED_M,
    SLOT_SELECTION_MIN,
    TRAIN_UNIVERSE_SEED_OFFSET,
    assert_offset_collision_free,
    d03_seed,
    freeze_generator_registration,
    steps_for_scale,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d03 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    RI04_D02_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    choose_winner,
    classify_primary,
    compact_nonce_gate,
    development_gate,
    ids_hash,
    interpretation_corrections,
    next_stage_for,
    positive_scale_trend,
    select_frozen_scale,
    should_open_optional_16384,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_seed_offsets_collision_free() -> None:
    for offset in (PARTITION_SEED_OFFSET, TRAIN_UNIVERSE_SEED_OFFSET, QUAL_SEED_OFFSET):
        assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    try:
        assert_offset_collision_free(61_000)
    except InvalidConfigError:
        return
    raise AssertionError("61000 must be rejected")


def test_does_not_reuse_d02_range() -> None:
    try:
        assert_offset_collision_free(79_100)
    except InvalidConfigError:
        return
    raise AssertionError("RI04-D02 range must be rejected")


def test_dev_qual_namespaces_differ() -> None:
    assert d03_seed(DEV_EVAL_SEED_OFFSET, qualification=False) != d03_seed(
        QUAL_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_020() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-03-RESA-FULL-020"
    assert "DR-2026-09-03-RESA-FULL-019" in INSPECTED_DR_IDS


def test_ri04_d02_evidence_and_class_preserved() -> None:
    assert RI04_D02_EVIDENCE_COMMIT == "211cc10aa7125fcc2dc2c681c683811e14aadf87"
    assert RI04_D02_PRIMARY == "E_VALUE_DECODABLE_COMPILER_GENERALIZATION_FAILURE"
    nxt = next_stage_for(CLASS_C)
    assert nxt["ri04_d02_classification_unchanged"] == RI04_D02_PRIMARY


def test_prospective_corrections_recorded_before_outputs() -> None:
    corr = interpretation_corrections()
    assert corr["recorded_before_outputs"] is True
    assert corr["compact_e_value_answer_information"] == "HELD_OUT_DECODABLE"
    assert corr["ri04_d02_did_not_test_registered_512_2048_8192_compiler_scales"] is True
    assert corr["ri04_d02_v_accuracy_47_of_64_is_descriptive_only"] is True
    assert corr["historical_ri04_d02_class_preserved"] == RI04_D02_PRIMARY
    assert corr["historical_ri04_d02_class_not_rewritten"] is True


def test_allowed_classes_complete() -> None:
    assert set(ALLOWED_CLASSES) == {
        CLASS_A,
        CLASS_B,
        CLASS_C,
        CLASS_D,
        CLASS_E,
        CLASS_F,
        CLASS_G,
        CLASS_H,
    }
    assert CLASS_C == "LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE"
    assert CLASS_D == "BROAD_TOKEN_E_VALUE_INFORMATION_FAILURE"
    assert CLASS_H == "INVALID_DATA_LEAKAGE_OR_CAUSAL_CONTROL_FAILURE"


def test_winner_rule_prefers_v() -> None:
    assert choose_winner(v_ok=True, kv_ok=True) == "V"
    assert choose_winner(v_ok=False, kv_ok=True) == "KV"
    assert choose_winner(v_ok=False, kv_ok=False) is None


def test_classify_value_pass() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            e_value_info_ok=True,
            compiler_ran=True,
            v_ok=True,
            kv_ok=True,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_A
    )


def test_classify_kv_pass() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            e_value_info_ok=True,
            compiler_ran=True,
            v_ok=False,
            kv_ok=True,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_B
    )


def test_classify_large_universe_compiler_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            e_value_info_ok=True,
            compiler_ran=True,
            v_ok=False,
            kv_ok=False,
            compact_semantic_ok=None,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_C
    )


def test_classify_information_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            e_value_info_ok=False,
            compiler_ran=False,
            v_ok=False,
            kv_ok=False,
            compact_semantic_ok=None,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_D
    )


def test_classify_semantic_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            e_value_info_ok=True,
            compiler_ran=True,
            v_ok=True,
            kv_ok=False,
            compact_semantic_ok=False,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_E
    )


def test_classify_multi_slot_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            e_value_info_ok=True,
            compiler_ran=True,
            v_ok=True,
            kv_ok=False,
            compact_semantic_ok=True,
            semantic_address_ok=False,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_F
    )


def test_classify_pom_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            e_value_info_ok=True,
            compiler_ran=True,
            v_ok=True,
            kv_ok=False,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=False,
            census_ok=True,
        )
        == CLASS_G
    )


def test_classify_leakage() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=True,
            e_value_info_ok=True,
            compiler_ran=True,
            v_ok=True,
            kv_ok=False,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_H
    )


def test_compiler_not_enlarged() -> None:
    assert COMPILER_ARMS == ("V", "KV")
    assert COMPILER_INPUT_DIMS["V"] == 1024
    assert COMPILER_INPUT_DIMS["KV"] == 2048
    assert COMPILER_BIAS is False
    v = NonlinearSharedCompiler(input_dim=1024, bias=False)
    kv = NonlinearSharedCompiler(input_dim=2048, bias=False)
    assert v.parameter_count() == 1024 * 4096 + 4096 * 4096 + 4096
    assert kv.parameter_count() == 2048 * 4096 + 4096 * 4096 + 4096
    key = torch.randn(1024)
    value = torch.randn(1024)
    assert compiler_features("V", key, value).shape[-1] == 1024
    assert compiler_features("KV", key, value).shape[-1] == 2048
    out = v(value, ceiling=1.5)
    assert tuple(out.shape) == (1, 4096)
    assert float(row_l2_norms(out).max().item()) <= 1.5 + 1.0e-5


def test_scale_selection_smallest_meeting() -> None:
    rows = [
        {"n_answers": 128, "v_dev_gate": False, "v_dev_accuracy": 0.4},
        {"n_answers": 512, "v_dev_gate": True, "v_dev_accuracy": 0.9},
        {"n_answers": 2048, "v_dev_gate": True, "v_dev_accuracy": 0.95},
    ]
    chosen = select_frozen_scale(scale_rows=rows)
    assert chosen["n_answers"] == 512
    assert chosen["rule"] == "smallest_v_scale_meeting_development_gate"


def test_scale_selection_largest_if_none_meet() -> None:
    rows = [
        {"n_answers": 128, "v_dev_gate": False, "v_dev_accuracy": 0.4},
        {"n_answers": 512, "v_dev_gate": False, "v_dev_accuracy": 0.7},
        {"n_answers": 2048, "v_dev_gate": False, "v_dev_accuracy": 0.65},
        {"n_answers": 8192, "v_dev_gate": False, "v_dev_accuracy": 0.60},
    ]
    chosen = select_frozen_scale(scale_rows=rows)
    assert chosen["n_answers"] == 8192
    assert chosen["rule"] == "largest_registered_scale"


def test_steps_scale_with_dataset() -> None:
    assert steps_for_scale(128) == 512
    assert steps_for_scale(512) == 2048
    assert steps_for_scale(2048) == 8192
    assert steps_for_scale(8192) == 32768
    assert steps_for_scale(128) != steps_for_scale(8192)


def test_positive_scale_trend() -> None:
    rows = [
        {"n_answers": 128, "v_dev_accuracy": 0.40},
        {"n_answers": 512, "v_dev_accuracy": 0.55},
        {"n_answers": 2048, "v_dev_accuracy": 0.70},
        {"n_answers": 8192, "v_dev_accuracy": 0.80},
    ]
    trend = positive_scale_trend(scale_rows=rows)
    assert trend["positive"] is True
    flat = [
        {"n_answers": 128, "v_dev_accuracy": 0.70},
        {"n_answers": 8192, "v_dev_accuracy": 0.71},
    ]
    assert positive_scale_trend(scale_rows=flat)["positive"] is False


def test_optional_16384_requires_improvement_and_wall() -> None:
    rows = [
        {"n_answers": 2048, "v_dev_accuracy": 0.50},
        {"n_answers": 8192, "v_dev_accuracy": 0.60},
    ]
    opened = should_open_optional_16384(scale_rows=rows, wall_s=1000.0)
    assert opened["open"] is True
    assert opened["registered_before_outcomes"] is True
    late = should_open_optional_16384(scale_rows=rows, wall_s=20_000.0)
    assert late["open"] is False
    not_improving = [
        {"n_answers": 2048, "v_dev_accuracy": 0.70},
        {"n_answers": 8192, "v_dev_accuracy": 0.60},
    ]
    assert should_open_optional_16384(scale_rows=not_improving, wall_s=100.0)["open"] is False


def test_gates_match_prompt() -> None:
    assert CANDIDATE_ACC_MIN == 0.875
    assert MEAN_MARGIN_MIN_NATS == 1.0
    assert SLOT_SELECTION_MIN == 0.875
    assert ALT_B_LM_HEAD_TOP1_MIN == 0.95
    assert EXPECTED_TOTAL_BYTES == 131_584
    assert POM_INHERITED_STATE_CEILING_BYTES == 262_144
    assert SELECTED_M == 1
    assert CUES_PER_ANSWER == 4
    assert REGISTERED_ANSWER_SCALES == (128, 512, 2048, 8192)
    assert OPTIONAL_ANSWER_SCALE == 16384
    assert MIN_EXPOSURES_PER_ANSWER == 4
    assert MIN_QUAL_EVALUATIONS == 128
    assert DECODE_EVAL_ANSWERS == 2048
    assert ELIGIBLE_TOKEN_TARGET_MIN == 16384
    assert len(QUERY_TEMPLATE_SPECS) == 3
    assert len(HELD_OUT_QUERY_TEMPLATE_SPECS) == 2


def test_development_and_final_gates() -> None:
    kwargs: dict[str, Any] = dict(
        accuracy=0.9,
        paraphrase_acc=0.9,
        donor_follow=0.9,
        swap_success=0.9,
        erase_removes=0.9,
        force_no_memory_removes=0.9,
        random_does_not_reproduce=0.9,
    )
    assert development_gate(**kwargs)
    kwargs["swap_success"] = 0.5
    assert not development_gate(**kwargs)
    final_kwargs: dict[str, Any] = dict(
        slot_selection=0.9,
        accuracy=0.9,
        mean_margin=1.2,
        paraphrase_acc=0.9,
        transfer_acc=0.9,
        donor_follows=0.9,
        swap_success=0.9,
        erase_removes=0.9,
        force_no_memory_removes=0.9,
        random_does_not_reproduce=0.9,
        sham_stable=0.9,
        perm_invariant=0.9,
        unrelated_stable=0.9,
    )
    assert compact_nonce_gate(**final_kwargs)
    final_kwargs["unrelated_stable"] = 0.5
    assert not compact_nonce_gate(**final_kwargs)


def test_exclusion_rule_does_not_require_printable() -> None:
    assert "Do not require printable surfaces" in EXCLUSION_RULE_V1
    assert "Do not require decode/re-encode" in EXCLUSION_RULE_V1
    reg = freeze_generator_registration()
    assert reg["answers_are_token_ids"] is True
    assert reg["no_decode_reencode_roundtrip"] is True
    assert reg["no_token_text_answer_correctness"] is True
    assert reg["no_direct_oracle_vector_regression"] is True


def test_ids_hash_stable() -> None:
    assert ids_hash([3, 1, 2]) != ids_hash([1, 2, 3])
    assert ids_hash([1, 2, 3]) == ids_hash([1, 2, 3])


def test_bound_and_grad() -> None:
    raw = torch.ones(1, 8) * 100.0
    bound = bound_row_l2(raw, 2.0)
    assert float(row_l2_norms(bound).max().item()) <= 2.0 + 1.0e-5


def test_pass_does_not_authorize_governance() -> None:
    nxt = next_stage_for(CLASS_A)
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_history_to_e_semantic_writer"] is True
    assert nxt["compiler_input"] == "V"
    nxt_b = next_stage_for(CLASS_B)
    assert nxt_b["compiler_input"] == "KV"
    assert nxt_b["authorizes_61000"] is False


def test_registration_shape() -> None:
    reg = freeze_generator_registration()
    assert reg["work_package"] == WORK_PACKAGE
    assert reg["does_not_open_61000"] is True
    assert reg["does_not_rewrite_ri04_d02"] is True
    assert reg["final_qual_unopened_until_scale_frozen"] is True
    assert "V only initially" in reg["winner_rule"]


def test_stale_rental_anchor_unchanged() -> None:
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
