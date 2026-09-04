"""CPU unit tests for G01-D01F4-RI04-D04 composed reader qualification.

No 8B model loaded.
"""

from __future__ import annotations

import torch

from pom_resa_full.backbone.read_interfaces import select_candidate_without_values
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_holdout import (
    COMPILER_N_ANSWERS,
    DEV_COMPILER_N_ANSWERS,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    FINAL_BANK_SEED_OFFSET,
    OCCUPANCIES,
    PARTITION_SEED_OFFSET,
    ROUTING_DEV_SEED_OFFSET,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    assert_offset_collision_free,
    d04_seed,
    freeze_generator_registration,
    matched_binding_count,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri04_d03 import CLASS_C as RI04_D03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04 import (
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
    CLASS_J,
    CLASS_K,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    RI04_D03_EVIDENCE_COMMIT,
    WORK_PACKAGE,
    audit_d03_unrelated_from_source,
    causal_gate,
    classify_primary,
    interpretation_corrections,
    matched_routing_gate,
    next_stage_for,
    no_memory_equivalence_ok,
    open_set_null_gate,
    payload_gate,
    route_with_null,
    select_open_set_tau,
)
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_seed_offsets_collision_free() -> None:
    for offset in (PARTITION_SEED_OFFSET, ROUTING_DEV_SEED_OFFSET, FINAL_BANK_SEED_OFFSET):
        assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    try:
        assert_offset_collision_free(61_000)
    except InvalidConfigError:
        return
    raise AssertionError("61000 must be rejected")


def test_does_not_reuse_d03_range() -> None:
    try:
        assert_offset_collision_free(80_050)
    except InvalidConfigError:
        return
    raise AssertionError("RI04-D03 range must be rejected")


def test_dev_qual_namespaces_differ() -> None:
    assert d04_seed(ROUTING_DEV_SEED_OFFSET, qualification=False) != d04_seed(
        FINAL_BANK_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_021() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-04-RESA-FULL-021"
    assert "DR-2026-09-03-RESA-FULL-020" in INSPECTED_DR_IDS


def test_d03_evidence_and_class_preserved() -> None:
    assert RI04_D03_EVIDENCE_COMMIT == "10adcd404e026f740afafd53477dba4754a91dde"
    assert RI04_D03_PRIMARY == "LARGE_UNIVERSE_CONTINUOUS_COMPILER_GENERALIZATION_FAILURE"
    nxt = next_stage_for(CLASS_A)
    assert nxt["ri04_d03_classification_unchanged"] == RI04_D03_PRIMARY
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_governance_training"] is False


def test_prospective_corrections_recorded_before_outputs() -> None:
    corr = interpretation_corrections()
    assert corr["recorded_before_outputs"] is True
    assert corr["d03_historical_primary_unchanged"] == RI04_D03_PRIMARY
    assert corr["d03_remains_valid_failure_under_own_battery"] is True
    assert corr["does_not_rewrite_d03"] is True
    assert corr["does_not_retrospectively_declare_d03_pass"] is True
    assert corr["forced_mismatched_payload_is_intervention"] is True
    assert corr["open_set_null_is_routing_eligibility_only"] is True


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
        CLASS_J,
        CLASS_K,
    }
    assert CLASS_A == "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
    assert CLASS_B == "OPEN_SET_RETRIEVAL_NULL_FAILURE"
    assert CLASS_J == "D03_UNRELATED_CONTROL_REINTERPRETATION_INVALID"


def test_d03_unrelated_source_audit() -> None:
    audit = audit_d03_unrelated_from_source()
    assert audit["d03_unrelated_changed_query"] is True
    assert audit["d03_unrelated_reused_selected_slot"] is True
    assert audit["d03_unrelated_reused_e_value"] is True
    assert audit["d03_unrelated_reused_compiled_token"] is True
    assert audit["d03_unrelated_reran_key_retrieval"] is False
    assert audit["verified"] is True


def test_classify_stops_at_unverified_d03() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            d03_unrelated_verified=False,
            open_set_ok=True,
            matched_routing_ok=True,
            causal_ok=True,
            nonce_payload_ok=True,
            semantic_routing_ok=True,
            semantic_payload_ok=True,
            semantic_multi_ok=True,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_J
    )


def test_classify_open_set_failure_before_routing() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            d03_unrelated_verified=True,
            open_set_ok=False,
            matched_routing_ok=False,
            causal_ok=None,
            nonce_payload_ok=None,
            semantic_routing_ok=None,
            semantic_payload_ok=None,
            semantic_multi_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_B
    )


def test_classify_full_pass() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            d03_unrelated_verified=True,
            open_set_ok=True,
            matched_routing_ok=True,
            causal_ok=True,
            nonce_payload_ok=True,
            semantic_routing_ok=True,
            semantic_payload_ok=True,
            semantic_multi_ok=True,
            restore_ok=True,
            census_ok=True,
        )
        == CLASS_A
    )


def test_classify_semantic_payload_after_routing() -> None:
    assert (
        classify_primary(
            hidden_carrier_ok=True,
            leakage_or_contamination=False,
            d03_unrelated_verified=True,
            open_set_ok=True,
            matched_routing_ok=True,
            causal_ok=True,
            nonce_payload_ok=True,
            semantic_routing_ok=True,
            semantic_payload_ok=False,
            semantic_multi_ok=None,
            restore_ok=None,
            census_ok=True,
        )
        == CLASS_G
    )


def test_tau_selects_lowest_qualifying() -> None:
    matched = [0.99, 0.98, 0.97, 0.96]
    correct = [True, True, True, True]
    unmatched = [0.20, 0.22, 0.18, 0.25]
    result = select_open_set_tau(
        matched_max_cosines=matched,
        matched_correct_top1=correct,
        unmatched_max_cosines=unmatched,
    )
    assert result["ok"] is True
    assert result["tau"] is not None
    assert float(result["tau"]) <= min(matched)
    assert float(result["unmatched_rejection"]) >= 0.95
    assert float(result["matched_recall"]) >= 0.95


def test_tau_fails_when_inseparable() -> None:
    matched = [0.50, 0.51, 0.49, 0.52]
    correct = [True, True, True, True]
    unmatched = [0.50, 0.51, 0.49, 0.52]
    result = select_open_set_tau(
        matched_max_cosines=matched,
        matched_correct_top1=correct,
        unmatched_max_cosines=unmatched,
    )
    assert result["ok"] is False
    assert result["failure"] == CLASS_B


def test_route_with_null_does_not_read_values() -> None:
    keys = torch.zeros(G01_8B_N_SLOTS, G01_8B_E_DIM)
    values = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    occ = torch.zeros(G01_8B_N_SLOTS)
    strength = torch.zeros(G01_8B_N_SLOTS)
    keys[3] = torch.ones(G01_8B_E_DIM)
    occ[3] = 1.0
    strength[3] = 1.0
    episodic = compact_episodic(keys, values, occ, strength)
    query = torch.ones(G01_8B_E_DIM)
    low = route_with_null(query, episodic, tau=0.5)
    assert low.selected_slot == 3
    high = route_with_null(query, episodic, tau=1.1)
    assert high.selected_slot is None
    assert high.top1_score == low.top1_score
    baseline = select_candidate_without_values(query, episodic)
    assert baseline.selected_slot == 3


def test_occupancy_ladder_and_binding_count() -> None:
    assert OCCUPANCIES == (1, 2, 4, 8, 16, 32)
    assert matched_binding_count() == 252


def test_frozen_compiler_is_n2048_not_8192() -> None:
    assert COMPILER_N_ANSWERS == 2048
    assert DEV_COMPILER_N_ANSWERS == 8192
    reg = freeze_generator_registration()
    assert reg["does_not_train_compiler"] is True
    assert reg["does_not_use_n8192_for_final"] is True
    assert reg["frozen_compiler_n_answers"] == 2048


def test_gates() -> None:
    assert matched_routing_gate(correct_selected_slot=0.95)
    assert not matched_routing_gate(correct_selected_slot=0.94)
    assert open_set_null_gate(unmatched_null_rate=0.96, false_memory_activation=0.04)
    assert not open_set_null_gate(unmatched_null_rate=0.90, false_memory_activation=0.04)
    assert payload_gate(accuracy=0.90, mean_margin=1.2, paraphrase_acc=0.90, transfer_acc=0.90)
    assert not payload_gate(accuracy=0.80, mean_margin=1.2, paraphrase_acc=0.90, transfer_acc=0.90)
    assert causal_gate(
        value_swap=0.90,
        key_swap=0.90,
        forced_donor=0.90,
        erase_removes=0.90,
        force_no_memory=0.90,
        random_e=0.90,
        sham_stable=0.90,
        perm_invariant=0.95,
    )
    assert no_memory_equivalence_ok(max_abs_logit_delta=0.0, argmax_agreement=1.0)
    assert no_memory_equivalence_ok(max_abs_logit_delta=0.01, argmax_agreement=1.0)


def test_pass_does_not_authorize_writer_or_governance() -> None:
    nxt = next_stage_for(CLASS_A)
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_jeong_m6"] is False
    assert nxt["d04_does_not_claim_full_governance"] is True


def test_billing_is_user_observed_arithmetic() -> None:
    assert USER_OBSERVED_TOTAL_FUNDED_USD == 125.00
    assert USER_OBSERVED_BALANCE_USD == 14.00
    assert ESTIMATED_CUMULATIVE_CONSUMED_USD == 111.00
    assert ESTIMATED_REMAINING_TO_HARD_STOP_USD == 89.00
    assert USER_OBSERVED_CUMULATIVE_USD == 42.34
    reg = freeze_generator_registration()
    assert reg["billing"]["not_exact_runpod_billed_total"] is True


def test_stage_ledger() -> None:
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"


def test_registration_shape() -> None:
    reg = freeze_generator_registration()
    assert reg["work_package"] == WORK_PACKAGE
    assert reg["does_not_open_61000"] is True
    assert reg["does_not_rewrite_ri04_d03"] is True
    assert reg["final_unopened_until_tau_metrics_gates_frozen"] is True
    assert "Exactly one scalar tau" in reg["null_rule"]
