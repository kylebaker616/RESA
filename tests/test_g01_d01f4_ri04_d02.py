"""CPU unit tests for G01-D01F4-RI04-D02 compact-E decodability / compiler scaling.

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
from pom_resa_full.fixtures.g01_d01f4_ri04_d02_holdout import (
    AUX_WEIGHT_IF_TASK1_PASSES,
    CANDIDATE_ACC_MIN,
    COMPILER_ARMS,
    COMPILER_BIAS,
    COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES,
    COMPILER_STEPS_BY_SCALE,
    COMPILER_TRAIN_QUERY_TEMPLATES,
    CUES_PER_ANSWER,
    DECODE_EVAL_ANSWERS_MIN,
    DECODE_TRAIN_ANSWERS_MIN,
    DEV_EVAL_SEED_OFFSET,
    EXPECTED_TOTAL_BYTES,
    MEAN_MARGIN_MIN_NATS,
    MIN_QUAL_EVALUATIONS,
    POM_INHERITED_STATE_CEILING_BYTES,
    QUAL_SEED_OFFSET,
    REGISTERED_ANSWER_SCALES,
    SELECTED_M,
    SLOT_SELECTION_MIN,
    TASK1_SEED_OFFSET,
    TRAIN_UNIVERSE_SEED_OFFSET,
    assert_offset_collision_free,
    d02_seed,
    freeze_generator_registration,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d02 import (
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
    ENTRY_COMPACT_E_INFORMATION_SUFFICIENCY,
    INSPECTED_DR_IDS,
    RI04_D01_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    SmallNonlinearEValueProbe,
    choose_winner,
    classify_primary,
    compact_nonce_gate,
    compiler_scale_plan,
    decode_split_sizes,
    decode_substantial,
    interpretation_corrections,
    next_stage_for,
    select_frozen_scale,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_seed_offsets_collision_free() -> None:
    for offset in (TASK1_SEED_OFFSET, TRAIN_UNIVERSE_SEED_OFFSET, QUAL_SEED_OFFSET):
        assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    try:
        assert_offset_collision_free(61_000)
    except InvalidConfigError:
        return
    raise AssertionError("61000 must be rejected")


def test_does_not_reuse_d01_range() -> None:
    try:
        assert_offset_collision_free(78_100)
    except InvalidConfigError:
        return
    raise AssertionError("RI04-D01 range must be rejected")


def test_dev_qual_namespaces_differ() -> None:
    assert d02_seed(DEV_EVAL_SEED_OFFSET, qualification=False) != d02_seed(
        QUAL_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_019() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-03-RESA-FULL-019"
    assert "DR-2026-09-03-RESA-FULL-018" in INSPECTED_DR_IDS


def test_ri04_d01_evidence_and_class_preserved() -> None:
    assert RI04_D01_EVIDENCE_COMMIT == "2ca1532635dbdf6ec2cc688b808e3b0802817561"
    assert RI04_D01_PRIMARY == "ORACLE_CONTINUOUS_STATE_NONIDENTIFIABLE"
    nxt = next_stage_for(CLASS_C)
    assert nxt["ri04_d01_classification_unchanged"] == RI04_D01_PRIMARY


def test_entry_information_sufficiency_unresolved() -> None:
    assert ENTRY_COMPACT_E_INFORMATION_SUFFICIENCY == "UNRESOLVED"
    corr = interpretation_corrections()
    assert corr["recorded_before_outputs"] is True
    assert corr["oracle_nonidentifiability_demonstrated"] is True
    assert corr["oracle_nonidentifiability_does_not_explain_shared_compiler_failure"] is True
    assert corr["per_binding_nonlinear_upper_bound_does_not_establish_compact_e_sufficiency"] is (
        True
    )
    assert corr["compact_e_information_sufficiency_at_entry"] == "UNRESOLVED"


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


def test_winner_rule_prefers_v() -> None:
    assert choose_winner(v_ok=True, kv_ok=True) == "V"
    assert choose_winner(v_ok=False, kv_ok=True) == "KV"
    assert choose_winner(v_ok=False, kv_ok=False) is None


def test_classify_value_pass() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            task1_pass=True,
            task2_substantial=True,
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
            task1_pass=True,
            task2_substantial=True,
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


def test_classify_decodable_compiler_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            task1_pass=True,
            task2_substantial=True,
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


def test_classify_information_not_qualified() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            task1_pass=False,
            task2_substantial=False,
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


def test_classify_task1_only_compiler_failure_is_information() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            task1_pass=True,
            task2_substantial=False,
            compiler_ran=True,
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
            task1_pass=True,
            task2_substantial=True,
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
            task1_pass=True,
            task2_substantial=True,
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
            task1_pass=True,
            task2_substantial=True,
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
            task1_pass=True,
            task2_substantial=True,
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


def test_diagnostic_probe_is_smaller_than_compiler() -> None:
    probe = SmallNonlinearEValueProbe()
    compiler = NonlinearSharedCompiler(input_dim=1024, bias=False)
    assert probe.parameter_count() < compiler.parameter_count()
    assert probe.fc1.bias is None and probe.fc2.bias is None
    out = probe(torch.randn(1024))
    assert tuple(out.shape) == (4096,)


def test_decode_substantial_thresholds() -> None:
    assert decode_substantial(top1=0.30, top8=0.10, nn_identity=0.10, mean_cosine=0.10)
    assert decode_substantial(top1=0.01, top8=0.60, nn_identity=0.10, mean_cosine=0.10)
    assert not decode_substantial(top1=0.01, top8=0.10, nn_identity=0.10, mean_cosine=0.10)


def test_scale_selection_smallest_meeting() -> None:
    rows = [
        {"n_answers": 128, "v_dev_gate": False, "v_dev_accuracy": 0.4},
        {"n_answers": 512, "v_dev_gate": True, "v_dev_accuracy": 0.9},
        {"n_answers": 2048, "v_dev_gate": True, "v_dev_accuracy": 0.95},
    ]
    chosen = select_frozen_scale(scale_rows=rows)
    assert chosen["n_answers"] == 512
    assert chosen["train_kv"] is False


def test_scale_selection_highest_accuracy() -> None:
    rows = [
        {"n_answers": 128, "v_dev_gate": False, "v_dev_accuracy": 0.4},
        {"n_answers": 512, "v_dev_gate": False, "v_dev_accuracy": 0.7},
        {"n_answers": 2048, "v_dev_gate": False, "v_dev_accuracy": 0.65},
    ]
    chosen = select_frozen_scale(scale_rows=rows)
    assert chosen["n_answers"] == 512
    assert chosen["train_kv"] is True


def test_decode_split_uses_registered_mins_when_pool_permits() -> None:
    split = decode_split_sizes(DECODE_TRAIN_ANSWERS_MIN + DECODE_EVAL_ANSWERS_MIN)
    assert split["n_train"] == DECODE_TRAIN_ANSWERS_MIN
    assert split["n_eval"] == DECODE_EVAL_ANSWERS_MIN
    assert split["tokenizer_capped"] is False
    extra = decode_split_sizes(DECODE_TRAIN_ANSWERS_MIN + DECODE_EVAL_ANSWERS_MIN + 100)
    assert extra["n_train"] == DECODE_TRAIN_ANSWERS_MIN
    assert extra["n_eval"] == DECODE_EVAL_ANSWERS_MIN + 100
    assert extra["tokenizer_capped"] is False


def test_decode_split_tokenizer_capped_keeps_both_sides() -> None:
    # Observed D02 leftover after qual reservation + TASK 1: 510-64-32 = 414.
    split = decode_split_sizes(414)
    assert split["tokenizer_capped"] is True
    assert split["n_train"] + split["n_eval"] == 414
    assert split["n_train"] >= 1
    assert split["n_eval"] >= 1
    empty = decode_split_sizes(0)
    assert empty == {"n_train": 0, "n_eval": 0, "tokenizer_capped": True}
    one = decode_split_sizes(1)
    assert one == {"n_train": 0, "n_eval": 1, "tokenizer_capped": True}


def test_compiler_scale_plan_holds_dev_eval_answers() -> None:
    plan = compiler_scale_plan(
        n_leftover_answers=412,
        n_leftover_cues=23_000,
        n_hold_dev_answers=32,
        n_hold_dev_cues=64,
    )
    assert plan["n_budget"] == 380
    assert plan["n_train"] == 128
    assert plan["scales"] == [128]
    full = compiler_scale_plan(
        n_leftover_answers=9_000,
        n_leftover_cues=50_000,
        n_hold_dev_answers=32,
        n_hold_dev_cues=64,
    )
    assert full["n_train"] == 8192
    assert full["scales"] == [128, 512, 2048, 8192]


def test_gates_match_prompt() -> None:
    assert CANDIDATE_ACC_MIN == 0.875
    assert MEAN_MARGIN_MIN_NATS == 1.0
    assert SLOT_SELECTION_MIN == 0.875
    assert EXPECTED_TOTAL_BYTES == 131_584
    assert POM_INHERITED_STATE_CEILING_BYTES == 262_144
    assert SELECTED_M == 1
    assert CUES_PER_ANSWER == 4
    assert REGISTERED_ANSWER_SCALES == (128, 512, 2048, 8192)
    assert COMPILER_STEPS_BY_SCALE[128] == 512
    assert DECODE_TRAIN_ANSWERS_MIN == 4096
    assert DECODE_EVAL_ANSWERS_MIN == 512
    assert MIN_QUAL_EVALUATIONS == 64
    assert AUX_WEIGHT_IF_TASK1_PASSES == 0.05
    assert len(COMPILER_TRAIN_QUERY_TEMPLATES) == 3
    assert len(COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES) == 2
    assert all("{cue}" in t for t in COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES)


def test_compact_nonce_gate_requires_transfer_and_fnm() -> None:
    kwargs: dict[str, Any] = dict(
        slot_selection=0.9,
        accuracy=0.9,
        mean_margin=1.2,
        paraphrase_acc=0.9,
        transfer_acc=0.9,
        donor_follows=True,
        erase_removes=True,
        force_no_memory_removes=True,
        random_does_not_reproduce=True,
        sham_stable=True,
        perm_invariant=True,
        unrelated_stable=True,
    )
    assert compact_nonce_gate(**kwargs)
    kwargs["transfer_acc"] = 0.5
    assert not compact_nonce_gate(**kwargs)
    kwargs["transfer_acc"] = 0.9
    kwargs["force_no_memory_removes"] = False
    assert not compact_nonce_gate(**kwargs)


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
    assert reg["does_not_rewrite_ri04_d01"] is True
    assert reg["entry_compact_e_information_sufficiency"] == "UNRESOLVED"
    assert reg["final_qual_unopened_until_scale_frozen"] is True
    assert reg["winner_rule"].startswith("V preferred")


def test_stale_rental_anchor_unchanged() -> None:
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
