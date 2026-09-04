"""CPU unit tests for G01-D01F4-RI04-D01 compiler autopsy.

No 8B model loaded.
"""

from __future__ import annotations

import torch

from pom_resa_full.backbone.early_continuous_memory import (
    COMPILER_ARMS,
    COMPILER_INPUT_DIMS,
    NonlinearSharedCompiler,
    bound_row_l2,
    compiler_features,
    row_l2_norms,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d01_holdout import (
    CANDIDATE_ACC_MIN,
    COMPILER_BIAS,
    COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES,
    COMPILER_STEPS,
    COMPILER_TRAIN_QUERY_TEMPLATES,
    EXPECTED_TOTAL_BYTES,
    FACTORIAL_SEED_OFFSET,
    MEAN_MARGIN_MIN_NATS,
    ORACLE_REPRESENTATION_LOSS_WEIGHT,
    POM_INHERITED_STATE_CEILING_BYTES,
    QUAL_SEED_OFFSET,
    SELECTED_M,
    SLOT_SELECTION_MIN,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    TRAIN_POOL_SEED_OFFSET,
    assert_offset_collision_free,
    d01_seed,
    freeze_generator_registration,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri04 import CLASS_E as RI04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    RI04_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    choose_winner,
    classify_primary,
    compact_nonce_gate,
    interpret_oracle_transfer,
    next_stage_for,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_seed_offsets_collision_free() -> None:
    for offset in (FACTORIAL_SEED_OFFSET, TRAIN_POOL_SEED_OFFSET, QUAL_SEED_OFFSET):
        assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    try:
        assert_offset_collision_free(61_000)
    except InvalidConfigError:
        return
    raise AssertionError("61000 must be rejected")


def test_does_not_reuse_ri04_range() -> None:
    try:
        assert_offset_collision_free(77_100)
    except InvalidConfigError:
        return
    raise AssertionError("RI04 range must be rejected")


def test_dev_qual_namespaces_differ() -> None:
    assert d01_seed(TRAIN_POOL_SEED_OFFSET, qualification=False) != d01_seed(
        QUAL_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_018() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-03-RESA-FULL-018"
    assert "DR-2026-09-03-RESA-FULL-017" in INSPECTED_DR_IDS


def test_ri04_evidence_and_class_preserved() -> None:
    assert RI04_EVIDENCE_COMMIT == "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"
    assert RI04_PRIMARY == "E_TO_CONTINUOUS_TOKEN_COMPILER_GENERALIZATION_FAILURE"
    nxt = next_stage_for(CLASS_C)
    assert nxt["ri04_classification_unchanged"] == RI04_PRIMARY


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
        CLASS_I,
    }


def test_winner_rule_prefers_v() -> None:
    assert choose_winner(v_ok=True, k_ok=True, kv_ok=True, k_leakage=False) == "V"
    assert choose_winner(v_ok=False, k_ok=False, kv_ok=True, k_leakage=False) == "KV"
    assert choose_winner(v_ok=False, k_ok=True, kv_ok=False, k_leakage=True) is None


def test_classify_value_pass() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=True,
            k_ok=False,
            kv_ok=True,
            k_leakage=False,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=True,
            census_ok=True,
            oracle_nonidentifiable=None,
            e_upper_bound_ok=None,
        )
        == CLASS_A
    )


def test_classify_kv_pass() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=False,
            k_ok=False,
            kv_ok=True,
            k_leakage=False,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=True,
            census_ok=True,
            oracle_nonidentifiable=None,
            e_upper_bound_ok=None,
        )
        == CLASS_B
    )


def test_classify_k_only_is_invalid() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=False,
            k_ok=True,
            kv_ok=False,
            k_leakage=True,
            compact_semantic_ok=None,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
            oracle_nonidentifiable=None,
            e_upper_bound_ok=None,
        )
        == CLASS_I
    )


def test_classify_nonlinear_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=False,
            k_ok=False,
            kv_ok=False,
            k_leakage=False,
            compact_semantic_ok=None,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
            oracle_nonidentifiable=False,
            e_upper_bound_ok=True,
        )
        == CLASS_C
    )


def test_classify_nonidentifiable() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=False,
            k_ok=False,
            kv_ok=False,
            k_leakage=False,
            compact_semantic_ok=None,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
            oracle_nonidentifiable=True,
            e_upper_bound_ok=True,
        )
        == CLASS_D
    )


def test_classify_e_insufficient() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=False,
            k_ok=False,
            kv_ok=False,
            k_leakage=False,
            compact_semantic_ok=None,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
            oracle_nonidentifiable=False,
            e_upper_bound_ok=False,
        )
        == CLASS_E
    )


def test_classify_semantic_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=True,
            k_ok=False,
            kv_ok=False,
            k_leakage=False,
            compact_semantic_ok=False,
            semantic_address_ok=None,
            restore_ok=None,
            census_ok=True,
            oracle_nonidentifiable=None,
            e_upper_bound_ok=None,
        )
        == CLASS_F
    )


def test_classify_multi_slot_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=True,
            k_ok=False,
            kv_ok=False,
            k_leakage=False,
            compact_semantic_ok=True,
            semantic_address_ok=False,
            restore_ok=True,
            census_ok=True,
            oracle_nonidentifiable=None,
            e_upper_bound_ok=None,
        )
        == CLASS_G
    )


def test_classify_pom_failure() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            v_ok=True,
            k_ok=False,
            kv_ok=False,
            k_leakage=False,
            compact_semantic_ok=True,
            semantic_address_ok=True,
            restore_ok=False,
            census_ok=True,
            oracle_nonidentifiable=None,
            e_upper_bound_ok=None,
        )
        == CLASS_H
    )


def test_compiler_no_bias_and_input_dims() -> None:
    assert COMPILER_ARMS == ("V", "K", "KV")
    assert COMPILER_INPUT_DIMS == {"V": 1024, "K": 1024, "KV": 2048}
    assert COMPILER_BIAS is False
    v = NonlinearSharedCompiler(input_dim=1024, bias=False)
    kv = NonlinearSharedCompiler(input_dim=2048, bias=False)
    assert v.fc1.bias is None and v.fc2.bias is None
    assert kv.fc1.bias is None
    assert v.parameter_count() == 1024 * 4096 + 4096 * 4096 + 4096
    assert kv.parameter_count() == 2048 * 4096 + 4096 * 4096 + 4096
    key = torch.randn(1024)
    value = torch.randn(1024)
    assert compiler_features("V", key, value).shape[-1] == 1024
    assert compiler_features("K", key, value).shape[-1] == 1024
    assert compiler_features("KV", key, value).shape[-1] == 2048
    out = v(value, ceiling=1.5)
    assert tuple(out.shape) == (1, 4096)
    assert float(row_l2_norms(out).max().item()) <= 1.5 + 1.0e-5


def test_compiler_rejects_bias() -> None:
    try:
        NonlinearSharedCompiler(input_dim=1024, bias=True)
    except InvalidConfigError:
        return
    raise AssertionError("bias must be rejected")


def test_bound_and_grad() -> None:
    raw = torch.ones(1, 8) * 100.0
    bound = bound_row_l2(raw, 2.0)
    assert float(row_l2_norms(bound).max().item()) <= 2.0 + 1.0e-5
    x = torch.randn(8, requires_grad=True)
    bound_row_l2(x, 3.0).sum().backward()
    assert x.grad is not None


def test_gates_match_prompt() -> None:
    assert CANDIDATE_ACC_MIN == 0.875
    assert MEAN_MARGIN_MIN_NATS == 1.0
    assert SLOT_SELECTION_MIN == 0.875
    assert TF_MEAN_DELTA_MIN == 0.10
    assert TF_POSITIVE_FRAC_MIN == 0.75
    assert EXPECTED_TOTAL_BYTES == 131_584
    assert POM_INHERITED_STATE_CEILING_BYTES == 262_144
    assert SELECTED_M == 1
    assert COMPILER_STEPS == 400
    assert ORACLE_REPRESENTATION_LOSS_WEIGHT == 0.0
    assert len(COMPILER_TRAIN_QUERY_TEMPLATES) == 3
    assert len(COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES) == 2
    assert all("{cue}" in t for t in COMPILER_HELD_OUT_PARAPHRASE_TEMPLATES)


def test_compact_nonce_gate() -> None:
    assert compact_nonce_gate(
        slot_selection=0.9,
        accuracy=0.9,
        mean_margin=1.2,
        paraphrase_acc=0.9,
        donor_follows=True,
        erase_removes=True,
        random_does_not_reproduce=True,
        sham_stable=True,
        perm_invariant=True,
        unrelated_stable=True,
    )
    assert not compact_nonce_gate(
        slot_selection=0.9,
        accuracy=0.5,
        mean_margin=1.2,
        paraphrase_acc=0.9,
        donor_follows=True,
        erase_removes=True,
        random_does_not_reproduce=True,
        sham_stable=True,
        perm_invariant=True,
        unrelated_stable=True,
    )


def test_transfer_interpretation_is_behavioral() -> None:
    ans = interpret_oracle_transfer(
        same_answer_acc=0.95, same_cue_wrong_answer_acc=0.1, donor_acc=0.8
    )
    assert ans["primary"] == "answer_identity"
    assert ans["geometry_not_used_for_this_conclusion"] is True
    bind = interpret_oracle_transfer(
        same_answer_acc=0.2, same_cue_wrong_answer_acc=0.1, donor_acc=0.1
    )
    assert bind["primary"] == "complete_binding_identity"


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
    assert reg["does_not_rewrite_ri04"] is True
    assert reg["oracle_representation_loss_weight"] == 0.0
    assert reg["winner_rule"].startswith("V preferred")


def test_stale_rental_anchor_unchanged() -> None:
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
