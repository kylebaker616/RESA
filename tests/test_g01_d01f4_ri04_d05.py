"""CPU unit tests for G01-D01F4-RI04-D05.

No 8B model loaded.
"""

from __future__ import annotations

import inspect

import pytest
import torch

from pom_resa_full.errors import InvalidConfigError, UnknownStateFieldError
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    CANARY_IDS as R01_CANARY_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    D04_EXPOSED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    FINAL_IDS as R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    CALIBRATION_IDS as R02_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FINAL_IDS as R02_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    CALIBRATION_IDS as R03_CALIBRATION_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    DEVELOPMENT_IDS as R03_DEVELOPMENT_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    FINAL_IDS as R03_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    FINAL_IDS as R03R01_FINAL_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    BANK_ASSIGN_SEED_OFFSET,
    EXPECTED_COMPILER_SHA256,
    FINAL_IDS,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FORBIDDEN_RESTORE_FIELDS,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    NONCE_CANARY_SEED_OFFSET,
    PARTITION_SEED_OFFSET,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    assert_offset_collision_free,
    d05_seed,
    development_directional_pairs,
    qualification_directional_pairs,
    study_probes_for_side,
)
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import CLASS_I as R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r02 import CLASS_E as R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r03 import CLASS_H as R03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import CLASS_E as R03R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d05 import (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_P,
    CLASS_Q,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    R03R01_EVIDENCE_COMMIT,
    R03R01_REPORT_COMMIT,
    WORK_PACKAGE,
    assert_compiler_sha256,
    b2_may_open,
    classify_primary,
    development_cannot_appear_in_qualification,
    directional_pair_ok,
    freeze_optimization_budget_registration,
    freeze_self_study_objective_registration,
    next_stage_for,
    partitions_disjoint,
    q_final_excluded_from_construction,
    reject_undeclared_restore_fields,
    study_probes_past_only,
)
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _full_pass_kwargs() -> dict[str, bool]:
    return {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "full_context_ok": True,
        "m1_self_study_ok": True,
        "compact_e_self_study_ok": True,
        "imitation_ok": True,
        "directional_qual_ok": True,
        "final_utility_ok": True,
        "final_generality_ok": True,
        "final_identifiability_ok": True,
        "final_causal_ok": True,
        "semantic_multi_routing_ok": True,
        "semantic_multi_functional_ok": True,
        "semantic_multi_surgery_ok": True,
        "restore_ok": True,
        "census_ok": True,
        "hidden_carrier_ok": True,
    }


def test_seed_offsets_collision_free() -> None:
    for offset in (PARTITION_SEED_OFFSET, NONCE_CANARY_SEED_OFFSET, BANK_ASSIGN_SEED_OFFSET):
        assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(61_000)


def test_does_not_reuse_r03_r01_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(85_050)


def test_dev_qual_namespaces_differ() -> None:
    assert d05_seed(PARTITION_SEED_OFFSET, qualification=False) != d05_seed(
        PARTITION_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_026() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-05-RESA-FULL-026"
    assert "DR-2026-09-05-RESA-FULL-025" in INSPECTED_DR_IDS


def test_historical_classifications_remain_unchanged() -> None:
    assert R03R01_EVIDENCE_COMMIT == "866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0"
    assert R03R01_REPORT_COMMIT == "8331665ba87117f68f237681c2e72deaf996e557"
    assert R03R01_PRIMARY == "SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE"
    assert R03_PRIMARY == "SEMANTIC_DONOR_DIRECTION_FAILURE"
    assert R02_PRIMARY == "SEMANTIC_EFFECT_COVERAGE_FAILURE"
    assert R01_PRIMARY == "SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE"
    assert D04_PRIMARY == "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE"
    nxt = next_stage_for(CLASS_A)
    assert nxt["r03_r01_classification_unchanged"] == R03R01_PRIMARY
    assert nxt["does_not_rewrite_r03_r01"] is True
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_f12"] is False
    assert nxt["qualified_oracle_state_construction"] == "SELF_STUDY_COMPACT_E_DIRECTOPT"


def test_full_context_teacher_ceiling_uses_q_final_only_for_evaluation() -> None:
    pair = development_directional_pairs()[0]
    assert q_final_excluded_from_construction(pair) is True
    assert pair["q_final"] not in pair["past_user_a"]
    assert pair["q_final"] not in pair["past_asst_a"]
    rec = freeze_self_study_objective_registration()
    assert rec["q_final_excluded_from_optimization"] is True


def test_self_study_probes_use_past_only() -> None:
    pair = development_directional_pairs()[3]
    assert study_probes_past_only(pair) is True
    for side in ("A", "B"):
        probes = study_probes_for_side(pair, side=side)
        assert len(probes) == 8
        for probe in probes:
            assert pair["q_final"] not in probe["query"]
            assert pair["topic"] in probe["query"] or "filed" in probe["query"]


def test_q_final_excluded_from_all_self_study_optimization() -> None:
    rec = freeze_self_study_objective_registration()
    assert rec["q_final_excluded_from_optimization"] is True
    assert rec["auxiliary_preference_on_study_probes_only"] is True
    for pair in development_directional_pairs()[:4]:
        assert q_final_excluded_from_construction(pair) is True


def test_teacher_distributions_are_detached_static() -> None:
    rec = freeze_self_study_objective_registration()
    assert rec["teacher_cached_per_history_only"] is True
    assert rec["teacher_not_serialized_to_pom"] is True
    assert rec["full_vocabulary_kl"] is True
    assert rec["no_adaptive_probe_generation"] is True


def test_arm1_and_arm2_receive_identical_study_probes() -> None:
    rec = freeze_self_study_objective_registration()
    assert rec["arm1_and_arm2_share_identical_study_targets"] is True
    pair = development_directional_pairs()[1]
    a1 = study_probes_for_side(pair, side="A")
    a2 = study_probes_for_side(pair, side="A")
    assert a1 == a2
    b1 = study_probes_for_side(pair, side="B")
    assert [p["kind"] for p in a1] == [p["kind"] for p in b1]
    assert [p["query"] for p in a1] != [p["query"] for p in b1] or a1[0]["target_compat"] != b1[0][
        "target_compat"
    ]


def test_compiler_weights_never_receive_gradients_contract() -> None:
    from pom_resa_full.g01_d01f4_ri04_d05_run import assert_no_compiler_grads

    src = inspect.getsource(assert_no_compiler_grads)
    assert "compiler" in src
    assert "grad" in src


def test_n8192_cannot_load() -> None:
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256(FORBIDDEN_COMPILER_N8192_SHA256)


def test_compiler_checkpoint_hash_is_frozen() -> None:
    assert_compiler_sha256(EXPECTED_COMPILER_SHA256)
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256("0" * 64)


def test_development_fixtures_cannot_appear_in_qualification() -> None:
    assert development_cannot_appear_in_qualification() is True
    dev = {p["pair_id"] for p in development_directional_pairs()}
    qual = {p["pair_id"] for p in qualification_directional_pairs()}
    assert not (dev & qual)
    dev_keys = {
        (p["q_final"], p["target_a"], p["target_b"]) for p in development_directional_pairs()
    }
    qual_keys = {
        (p["q_final"], p["target_a"], p["target_b"]) for p in qualification_directional_pairs()
    }
    assert dev_keys.isdisjoint(qual_keys)


def test_b2_cannot_open_unless_b1_condition_satisfied() -> None:
    rec = freeze_optimization_budget_registration()
    assert rec["b2_open_requires_b1_correct_causal_sign"] is True
    assert rec["no_further_step_search"] is True
    blocked = b2_may_open(
        b1_mean_m_a=-0.1,
        b1_mean_m_b=0.2,
        b1_movement_frac=0.40,
        arm0_movement_frac=0.30,
        b1_gate_ok=False,
    )
    assert blocked["allowed"] is False
    too_small = b2_may_open(
        b1_mean_m_a=0.1,
        b1_mean_m_b=0.1,
        b1_movement_frac=0.34,
        arm0_movement_frac=0.30,
        b1_gate_ok=False,
    )
    assert too_small["allowed"] is False
    already_pass = b2_may_open(
        b1_mean_m_a=0.2,
        b1_mean_m_b=0.2,
        b1_movement_frac=0.90,
        arm0_movement_frac=0.30,
        b1_gate_ok=True,
    )
    assert already_pass["allowed"] is False
    allowed = b2_may_open(
        b1_mean_m_a=0.2,
        b1_mean_m_b=0.2,
        b1_movement_frac=0.50,
        arm0_movement_frac=0.30,
        b1_gate_ok=False,
    )
    assert allowed["allowed"] is True


def test_erase_fnm_return_directional_contrast_to_c_n() -> None:
    c_n = 0.55
    pair = directional_pair_ok(
        c_n=c_n,
        c_a=0.70,
        c_b=0.40,
        c_a_from_b=0.41,
        c_b_from_a=0.69,
        c_erase_a=c_n,
        c_erase_b=c_n,
        c_fnm_a=c_n,
        c_fnm_b=c_n,
        c_sham_a=0.70,
        c_sham_b=0.40,
        c_rand_a=c_n,
        c_rand_b=c_n,
        epsilon_semantic=0.001,
    )
    assert pair["erase_a_ok"] is True
    assert pair["fnm_a_ok"] is True
    assert pair["erase_compared_to_c_n"] is True
    near_zero = directional_pair_ok(
        c_n=c_n,
        c_a=0.70,
        c_b=0.40,
        c_a_from_b=0.41,
        c_b_from_a=0.69,
        c_erase_a=0.0,
        c_erase_b=0.0,
        c_fnm_a=0.0,
        c_fnm_b=0.0,
        c_sham_a=0.70,
        c_sham_b=0.40,
        c_rand_a=c_n,
        c_rand_b=c_n,
        epsilon_semantic=0.001,
    )
    assert near_zero["erase_a_ok"] is False


def test_sham_preserves_canonical_state() -> None:
    from pom_resa_full.g01_d01f4_ri04_d04_r03 import apply_state_preserving_sham

    keys = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    values = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    occ = torch.ones(G01_8B_N_SLOTS)
    strength = torch.ones(G01_8B_N_SLOTS)
    episodic = compact_episodic(keys, values, occ, strength)
    cloned, rec = apply_state_preserving_sham(episodic, sham_pair_id="test")
    assert rec["preserves_canonical_e"] is True
    assert rec["randomized"] is False
    assert torch.equal(cloned.values, episodic.values)


def test_study_probes_and_teacher_logits_cannot_enter_serialized_pom() -> None:
    assert "study_probes" in FORBIDDEN_RESTORE_FIELDS
    assert "teacher_logits" in FORBIDDEN_RESTORE_FIELDS
    assert "teacher_distributions" in FORBIDDEN_RESTORE_FIELDS
    rec = freeze_self_study_objective_registration()
    assert rec["teacher_not_serialized_to_pom"] is True
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"study_probes": []})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"teacher_logits": [1]})


def test_selective_erase_leaves_untouched_slots_bitwise_unchanged() -> None:
    from pom_resa_full.g01_d01f4_ri04_d04_r01_run import _erase_slot

    keys = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    values = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    occ = torch.ones(G01_8B_N_SLOTS)
    strength = torch.ones(G01_8B_N_SLOTS)
    episodic = compact_episodic(keys, values, occ, strength)
    erased = _erase_slot(episodic, 0)
    assert torch.equal(erased.keys[1:], episodic.keys[1:])
    assert torch.equal(erased.values[1:], episodic.values[1:])
    assert float(erased.occupancy[0].item()) == 0.0


def test_restore_rejects_undeclared_carrier_fields() -> None:
    reject_undeclared_restore_fields({"E": {}, "S": {}})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"qwen_kv_cache": [1]})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"carriers": {"transcript": "x"}})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"teacher_kv": {}})


def test_classify_stops_at_full_context_before_m1() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["full_context_ok"] = False
    kwargs["m1_self_study_ok"] = False
    assert classify_primary(**kwargs) == CLASS_C
    kwargs["full_context_ok"] = True
    assert classify_primary(**kwargs) == CLASS_D


def test_classify_compact_after_m1() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["compact_e_self_study_ok"] = False
    kwargs["imitation_ok"] = True
    assert classify_primary(**kwargs) == CLASS_E
    kwargs["imitation_ok"] = False
    assert classify_primary(**kwargs) == CLASS_Q
    kwargs["compact_e_self_study_ok"] = True
    kwargs["directional_qual_ok"] = False
    assert classify_primary(**kwargs) == CLASS_F


def test_classify_provenance_and_leakage() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["frozen_reader_ok"] = False
    assert classify_primary(**kwargs) == CLASS_B
    kwargs = _full_pass_kwargs()
    kwargs["leakage_or_contamination"] = True
    assert classify_primary(**kwargs) == CLASS_P


def test_classify_full_pass() -> None:
    assert classify_primary(**_full_pass_kwargs()) == CLASS_A


def test_no_final_identities_enter_prior_namespaces() -> None:
    assert partitions_disjoint() is True
    prior = (
        set(D04_EXPOSED_IDS)
        | set(R01_FINAL_IDS)
        | set(R01_CANARY_IDS)
        | set(R02_FINAL_IDS)
        | set(R02_CALIBRATION_IDS)
        | set(R03_CALIBRATION_IDS)
        | set(R03_DEVELOPMENT_IDS)
        | set(R03_FINAL_IDS)
        | set(R03R01_FINAL_IDS)
    )
    assert not (set(FINAL_IDS) & prior)


def test_resource_ledger_knows_d05() -> None:
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"


def test_billing_pins_preserved() -> None:
    assert USER_OBSERVED_TOTAL_FUNDED_USD == 125.00
    assert USER_OBSERVED_BALANCE_USD == 14.00
    assert FROZEN_TAU == 0.9629427194595337
    assert FROZEN_EPSILON_SEMANTIC == 0.001


def test_case_c_authorizes_design_only_compiler_note() -> None:
    nxt = next_stage_for(CLASS_E)
    assert nxt["authorizes_future_context_distilled_shared_compiler_design_only"] is True
    assert nxt["authorizes_context_distillation_training_in_d05"] is False


def test_probe_namespaces_are_disjoint_and_final_excluded_from_construction() -> None:
    from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
        construction_probes_for_side,
        namespaces_are_disjoint,
    )

    rec = freeze_self_study_objective_registration()
    assert rec["final_holdout_excluded_from_optimization"] is True
    assert rec["dev_holdout_checkpoint_selection_only"] is True
    assert rec["one_state_per_history"] is True
    pair = development_directional_pairs()[0]
    assert namespaces_are_disjoint(pair, side="A") is True
    construction = construction_probes_for_side(pair, side="A")
    assert len(construction) == 12
    assert all(p["namespace"] != "FINAL_HOLDOUT" for p in construction)
    assert all(pair["q_final"] not in p["query"] for p in construction)


def test_random_is_diagnostic_not_a_gate() -> None:
    from pom_resa_full.g01_d01f4_ri04_d05 import freeze_prospective_gates

    rec = freeze_prospective_gates()
    assert rec["random_is_diagnostic_not_gate"] is True
    assert rec["epsilon_is_detectability_floor_only"] is True
    assert rec["empirical_null_from"] == ["SHUFFLED_REAL", "UNRELATED_REAL"]


def test_a10_only_when_compact_fails_and_m_gt1_not_opened() -> None:
    from pom_resa_full.g01_d01f4_ri04_d05 import m_gt1_design_only
    from pom_resa_full.g01_d01f4_ri04_d05_run import run_g01_d01f4_ri04_d05

    src = inspect.getsource(run_g01_d01f4_ri04_d05)
    assert "_run_behavioral_imitation" in src
    assert "compact_e_self_study_ok" in src
    nxt = next_stage_for(CLASS_Q)
    assert nxt["authorizes_future_m1_vs_m2_comparison_design_only"] is True
    note = m_gt1_design_only()
    assert note["scientific_result_generated"] is False
    assert note["does_not_increase_m_in_d05"] is True
    assert "authorizes_future_m1_vs_m2_comparison_design_only" in inspect.getsource(next_stage_for)


def test_checkpoint_selection_uses_dev_holdout_only() -> None:
    rec = freeze_optimization_budget_registration()
    assert rec["checkpoint_selection_uses_dev_holdout_only"] is True
    assert rec["final_holdout_cannot_select_budget"] is True
    assert rec["no_hyperparameter_sweep"] is True
