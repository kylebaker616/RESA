"""CPU unit tests for G01-D01F4-RI04-D04-R02.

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
    BANK_ASSIGN_SEED_OFFSET,
    CALIBRATION_IDS,
    EXPECTED_COMPILER_SHA256,
    FINAL_IDS,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_TAU,
    MULTI_SLOT_IDS,
    N_DONOR_DIRECTION_PAIRS,
    NONCE_CANARY_SEED_OFFSET,
    PARTITION_SEED_OFFSET,
    UNMATCHED_IDS,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    assert_offset_collision_free,
    donor_direction_pairs,
    freeze_generator_registration,
    r02_seed,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import CLASS_I as R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r02 import (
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
    CLASS_L,
    CLASS_M,
    CLASS_N,
    CLASS_O,
    CLASS_P,
    CLASS_Q,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    NOT_IDENTIFIABLE,
    R01_EVIDENCE_COMMIT,
    R01_REPORT_COMMIT,
    WORK_PACKAGE,
    assert_compiler_sha256,
    assert_frozen_tau,
    audit_r01_donor_sham,
    causal_erasure_ok,
    causal_specificity_label,
    classify_primary,
    donor_direction_pair_ok,
    effect_bearing,
    effect_coverage_gate,
    freeze_prospective_gates,
    interpretation_corrections,
    next_stage_for,
    register_epsilon_semantic,
    reject_undeclared_restore_fields,
    specificity_on_effect_bearing,
    stratum_generality_gate,
)
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _full_pass_kwargs() -> dict[str, bool]:
    return {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "calibration_ok": True,
        "holdout_ok": True,
        "effect_coverage_ok": True,
        "stratum_generality_ok": True,
        "semantic_utility_ok": True,
        "semantic_erasure_ok": True,
        "sham_specificity_ok": True,
        "donor_specificity_ok": True,
        "donor_direction_ok": True,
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


def test_does_not_reuse_r01_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(82_050)


def test_dev_qual_namespaces_differ() -> None:
    assert r02_seed(PARTITION_SEED_OFFSET, qualification=False) != r02_seed(
        PARTITION_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_023() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-04-RESA-FULL-023"
    assert "DR-2026-09-04-RESA-FULL-022" in INSPECTED_DR_IDS


def test_r01_and_d04_classes_preserved() -> None:
    assert R01_EVIDENCE_COMMIT == "410cc7d4ca8c365e262a33259e719cd45e3d166c"
    assert R01_REPORT_COMMIT == "ded82ac54ef9f0c05d96961d3cd50aa619e15fe2"
    assert R01_PRIMARY == "SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE"
    assert D04_PRIMARY == "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE"
    nxt = next_stage_for(CLASS_A)
    assert nxt["r01_classification_unchanged"] == R01_PRIMARY
    assert nxt["d04_classification_unchanged"] == D04_PRIMARY
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_f12"] is False


def test_prospective_corrections_recorded_before_outputs() -> None:
    corr = interpretation_corrections()
    assert corr["recorded_before_outputs"] is True
    assert corr["does_not_rewrite_r01"] is True
    assert corr["does_not_rescore_r01_as_pass"] is True
    assert corr["epsilon_from_calibration_only"] is True
    gates = freeze_prospective_gates()
    assert gates["registered_before_r02_final"] is True
    assert gates["do_not_choose_epsilon_from_r01_final"] is True
    assert gates["do_not_enlarge_epsilon_to_random_controls"] is True


def test_negligible_effect_threshold_uses_calibration_only() -> None:
    sham = [0.002, 0.003, 0.004, 0.010, 0.001, 0.0025]
    registered = register_epsilon_semantic(sham)
    assert registered["source"] == "calibration_only"
    assert registered["r01_final_outcomes_not_used"] is True
    assert registered["epsilon_semantic"] == max(0.001, registered["sham_p95"])
    params = inspect.signature(register_epsilon_semantic).parameters
    assert "r01" not in params
    assert "final" not in params


def test_r01_final_outcomes_cannot_influence_epsilon_semantic() -> None:
    sham = [0.0012] * 32
    r01_like = [0.3757] * 64
    registered = register_epsilon_semantic(sham, abs_random_effects=r01_like)
    assert registered["do_not_enlarge_to_random_controls"] is True
    assert registered["epsilon_semantic"] == max(0.001, registered["sham_p95"])
    assert registered["epsilon_semantic"] < 0.05


def test_positive_and_negative_effect_bearing_rows_are_symmetric() -> None:
    eps = 0.01
    assert effect_bearing(0.02, epsilon_semantic=eps) is True
    assert effect_bearing(-0.02, epsilon_semantic=eps) is True
    assert effect_bearing(0.005, epsilon_semantic=eps) is False
    assert effect_bearing(-0.005, epsilon_semantic=eps) is False


def test_near_zero_rows_are_not_identifiable_not_causal_failure() -> None:
    label = causal_specificity_label(0.0005, epsilon_semantic=0.001)
    assert label == NOT_IDENTIFIABLE
    rows = [
        {
            "fixture_id": "h:1",
            "stratum": "hallucination",
            "delta_e": 0.0004,
            "sham_delta": 0.0005,
            "donor_delta": 0.0003,
        },
        {
            "fixture_id": "h:2",
            "stratum": "hallucination",
            "delta_e": 0.20,
            "sham_delta": 0.01,
            "donor_delta": -0.05,
        },
    ]
    sham = specificity_on_effect_bearing(rows, epsilon_semantic=0.001, kind="sham")
    near = next(r for r in sham["rows"] if r["fixture_id"] == "h:1")
    strong = next(r for r in sham["rows"] if r["fixture_id"] == "h:2")
    assert near["label"] == NOT_IDENTIFIABLE
    assert near["ok"] is None
    assert strong["label"] == "IDENTIFIABLE"
    assert strong["ok"] is True


def test_effect_coverage_computed_before_donor_sham_filtering() -> None:
    rows = []
    for stratum in ("hallucination", "inertia", "number_game", "unclear"):
        for j in range(4):
            rows.append(
                {
                    "fixture_id": f"{stratum}:{j}",
                    "stratum": stratum,
                    "delta_e": 0.20 if j < 3 else 0.0001,
                    "donor_ok": 0,
                    "sham_ok": 0,
                }
            )
    cov = effect_coverage_gate(rows, epsilon_semantic=0.001)
    assert cov["computed_before_donor_sham_filtering"] is True
    assert cov["n"] == 16
    assert cov["n_effect_bearing"] == 12
    assert cov["coverage_ok"] is True


def test_per_stratum_gates_cannot_be_bypassed_by_strong_other_strata() -> None:
    rows = []
    for stratum in ("hallucination", "inertia", "number_game", "unclear"):
        for j in range(8):
            delta = -0.02 if stratum == "hallucination" else 0.80
            rows.append(
                {
                    "fixture_id": f"{stratum}:{j}",
                    "stratum": stratum,
                    "delta_e": delta,
                    "free_delta": 0.01,
                }
            )
    gate = stratum_generality_gate(rows, epsilon_semantic=0.001)
    assert gate["cannot_be_bypassed_by_other_strata"] is True
    assert gate["by_stratum"]["hallucination"]["ok"] is False
    assert gate["stratum_generality_ok"] is False
    assert (
        classify_primary(
            **{
                **_full_pass_kwargs(),
                "stratum_generality_ok": False,
                "semantic_utility_ok": True,
            }
        )
        == CLASS_F
    )


def test_donor_direction_substitution_must_flip_target_contrast() -> None:
    eps = 0.01
    ok = donor_direction_pair_ok(c_a=0.20, c_b=0.18, c_a_donor_b=-0.16, epsilon_semantic=eps)
    assert ok["flip_toward_donor"] is True
    assert ok["ok"] is True
    no_flip = donor_direction_pair_ok(c_a=0.20, c_b=0.18, c_a_donor_b=0.19, epsilon_semantic=eps)
    assert no_flip["flip_toward_donor"] is False
    assert no_flip["ok"] is False


def test_n8192_cannot_be_used_accidentally() -> None:
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256(FORBIDDEN_COMPILER_N8192_SHA256)


def test_compiler_checkpoint_hash_is_frozen() -> None:
    assert_compiler_sha256(EXPECTED_COMPILER_SHA256)
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256("0" * 64)
    assert_frozen_tau(FROZEN_TAU)
    with pytest.raises(InvalidConfigError):
        assert_frozen_tau(0.5)


def test_multi_slot_selective_erase_leaves_untouched_slots_bitwise_unchanged() -> None:
    keys = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    values = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    occ = torch.ones(G01_8B_N_SLOTS)
    strength = torch.ones(G01_8B_N_SLOTS)
    episodic = compact_episodic(keys, values, occ, strength)
    before = episodic.clone()
    target = 3
    out = episodic.clone()
    out.keys[target] = 0
    out.values[target] = 0
    out.occupancy[target] = 0
    out.strength[target] = 0
    if out.slot_status is not None:
        out.slot_status[target] = 0
    for j in range(G01_8B_N_SLOTS):
        if j == target:
            continue
        assert torch.equal(before.keys[j], out.keys[j])
        assert torch.equal(before.values[j], out.values[j])
        assert torch.equal(before.occupancy[j], out.occupancy[j])
        assert torch.equal(before.strength[j], out.strength[j])


def test_fresh_restore_rejects_undeclared_carrier_fields() -> None:
    reject_undeclared_restore_fields({"probes": [], "tau": 0.9})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"continuous_memory_token": [0.1]})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"optimizer_state": {}})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"qwen_kv_cache": {}})


def test_sign_invariant_erasure_unchanged() -> None:
    assert (
        causal_erasure_ok(
            erase_routes_away=True,
            residual_erase=0.0,
            max_abs_logit_delta=0.0,
            argmax_agreement=1.0,
            identical_path=True,
        )
        is True
    )


def test_r01_failure_audit_reproduces_exact_rows() -> None:
    audit = audit_r01_donor_sham()
    assert audit["failing_rows_reproduced"] is True
    assert audit["historical_r01_primary_unchanged"] is True
    assert audit["donor_fail_ids"] == ["inertia:0012"]
    assert audit["sham_fail_ids"] == ["hallucination:0013"]
    assert audit["does_not_rewrite_r01"] is True


def test_identities_do_not_overlap_prior_sets() -> None:
    cal = set(CALIBRATION_IDS)
    final = set(FINAL_IDS)
    multi = set(MULTI_SLOT_IDS)
    unmatched = set(UNMATCHED_IDS)
    prior = set(D04_EXPOSED_IDS) | set(R01_FINAL_IDS) | set(R01_CANARY_IDS)
    assert cal.isdisjoint(prior)
    assert final.isdisjoint(prior)
    assert final.isdisjoint(cal)
    assert multi.isdisjoint(cal | final | prior)
    assert unmatched.isdisjoint(cal | final | multi | prior)
    gen = freeze_generator_registration()
    assert gen["calibration_never_in_final"] is True
    assert gen["epsilon_not_from_r01_final_outcomes"] is True


def test_donor_direction_templates_are_frozen_and_balanced() -> None:
    pairs = donor_direction_pairs()
    assert len(pairs) == N_DONOR_DIRECTION_PAIRS
    families = {p["family"] for p in pairs}
    assert families == {
        "policy_rule",
        "preference_qualifier",
        "factual_relation",
        "instruction_state",
    }
    for family in families:
        assert sum(1 for p in pairs if p["family"] == family) == 8
    for pair in pairs:
        assert pair["query"] == pair["past_user_a"] == pair["past_user_b"]
        assert pair["target_a"] != pair["target_b"]
        assert len(pair["target_a"].split()) >= 8
        assert len(pair["target_b"].split()) >= 8


def test_classify_stops_at_provenance_mismatch() -> None:
    assert classify_primary(**{**_full_pass_kwargs(), "frozen_reader_ok": False}) == CLASS_B


def test_classify_coverage_before_utility() -> None:
    assert (
        classify_primary(
            **{
                **_full_pass_kwargs(),
                "effect_coverage_ok": False,
                "semantic_utility_ok": False,
            }
        )
        == CLASS_E
    )


def test_classify_full_pass() -> None:
    assert classify_primary(**_full_pass_kwargs()) == CLASS_A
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
        CLASS_L,
        CLASS_M,
        CLASS_N,
        CLASS_O,
        CLASS_P,
        CLASS_Q,
    }


def test_work_package_on_ledger() -> None:
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"


def test_billing_not_rewritten_as_exact() -> None:
    gen = freeze_generator_registration()
    assert gen["billing"]["not_exact_runpod_billed_total"] is True
    assert USER_OBSERVED_TOTAL_FUNDED_USD == 125.0
    assert USER_OBSERVED_BALANCE_USD == 14.0
    assert USER_OBSERVED_CUMULATIVE_USD >= 0.0
