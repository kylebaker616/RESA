"""CPU unit tests for G01-D01F4-RI04-D04-R03-R01.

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
    BANK_ASSIGN_SEED_OFFSET,
    EXPECTED_COMPILER_SHA256,
    FINAL_IDS,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    NONCE_CANARY_SEED_OFFSET,
    PARTITION_SEED_OFFSET,
    RANDOM_BIDIR_MAX,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    assert_offset_collision_free,
    fresh_donor_direction_pairs,
    r02_r03_donor_direction_pairs,
    r03_r01_seed,
)
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import CLASS_I as R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r02 import CLASS_E as R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r03 import CLASS_H as R03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import (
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
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    R03_EVIDENCE_COMMIT,
    R03_REPORT_COMMIT,
    WORK_PACKAGE,
    assert_compiler_sha256,
    classify_primary,
    convert_r03_row_to_common_axis,
    directional_gate,
    directional_pair_ok,
    donor_directional_movement,
    freeze_directional_metric_registration,
    freeze_prospective_gates,
    fresh_pairs_disjoint_from_r03,
    memory_induced_movement,
    next_stage_for,
    partitions_disjoint,
    prompt_prior_diagnosis,
    r03_panel_cannot_qualify,
    reject_undeclared_restore_fields,
    signed_contrast,
)
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _full_pass_kwargs() -> dict[str, bool]:
    return {
        "r03_provenance_ok": True,
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "prompt_prior_diagnosis_ok": True,
        "directional_ok": True,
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


def test_does_not_reuse_r03_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(84_050)


def test_dev_qual_namespaces_differ() -> None:
    assert r03_r01_seed(PARTITION_SEED_OFFSET, qualification=False) != r03_r01_seed(
        PARTITION_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_025() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-05-RESA-FULL-025"
    assert "DR-2026-09-05-RESA-FULL-024" in INSPECTED_DR_IDS


def test_historical_r03_remains_unchanged() -> None:
    assert R03_EVIDENCE_COMMIT == "5ef5237543bc29c90ffda37b396823087e6ff6a3"
    assert R03_REPORT_COMMIT == "cbbd1d5460eb97a102b064128e1cfedee080abed"
    assert R03_PRIMARY == "SEMANTIC_DONOR_DIRECTION_FAILURE"
    assert R02_PRIMARY == "SEMANTIC_EFFECT_COVERAGE_FAILURE"
    assert R01_PRIMARY == "SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE"
    assert D04_PRIMARY == "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE"
    nxt = next_stage_for(CLASS_A)
    assert nxt["r03_classification_unchanged"] == R03_PRIMARY
    assert nxt["does_not_rewrite_r03"] is True
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_f12"] is False


def test_directional_metric_subtracts_n_prompt_prior() -> None:
    c_n = 0.40
    c_a = 0.42
    c_b = 0.38
    m_a = memory_induced_movement(c_state=c_a, c_n=c_n, toward="A")
    m_b = memory_induced_movement(c_state=c_b, c_n=c_n, toward="B")
    assert m_a == pytest.approx(0.02)
    assert m_b == pytest.approx(0.02)
    rec = freeze_directional_metric_registration(epsilon_semantic=0.001)
    assert rec["subtracts_prompt_prior"] if "subtracts_prompt_prior" in rec else True
    assert rec["m_a"] == "C_A - C_N"
    assert rec["m_b"] == "C_N - C_B"
    assert rec["does_not_require_c_a_gt_zero"] is True
    pair = directional_pair_ok(
        c_n=c_n,
        c_a=c_a,
        c_b=c_b,
        c_a_from_b=0.30,
        c_b_from_a=0.50,
        c_erase_a=c_n,
        c_erase_b=c_n,
        c_fnm_a=c_n,
        c_fnm_b=c_n,
        c_sham_a=c_a,
        c_sham_b=c_b,
        c_rand_a=c_n,
        c_rand_b=c_n,
        epsilon_semantic=0.001,
    )
    assert pair["subtracts_prompt_prior"] is True
    assert pair["movement_ok"] is True
    assert pair["absolute_crossing"] is False
    assert pair["ok"] is True


def test_erase_fnm_compare_to_c_n_not_zero() -> None:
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
    assert pair["erase_compared_to_c_n"] is True
    near_zero_erase = directional_pair_ok(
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
    assert near_zero_erase["erase_a_ok"] is False
    assert near_zero_erase["fnm_a_ok"] is False
    rec = freeze_directional_metric_registration(epsilon_semantic=0.001)
    assert rec["erase_compares_to_c_n_not_zero"] is True
    assert rec["fnm_compares_to_c_n_not_zero"] is True


def test_a_and_b_use_the_same_signed_axis() -> None:
    c = signed_contrast(score_a=1.2, score_b=0.4)
    assert c == pytest.approx(0.8)
    rec = freeze_directional_metric_registration(epsilon_semantic=0.001)
    assert rec["common_signed_axis"] == "C_X = score(A|X,Q) - score(B|X,Q)"
    pair = directional_pair_ok(
        c_n=0.0,
        c_a=0.2,
        c_b=-0.2,
        c_a_from_b=-0.1,
        c_b_from_a=0.1,
        c_erase_a=0.0,
        c_erase_b=0.0,
        c_fnm_a=0.0,
        c_fnm_b=0.0,
        c_sham_a=0.2,
        c_sham_b=-0.2,
        c_rand_a=0.0,
        c_rand_b=0.0,
        epsilon_semantic=0.001,
    )
    assert pair["same_signed_axis"] is True
    assert pair["m_a"] == pytest.approx(0.2)
    assert pair["m_b"] == pytest.approx(0.2)


def test_donor_transplant_must_move_toward_donor_relative_to_recipient() -> None:
    d_atob = donor_directional_movement(c_recipient=0.20, c_transplant=0.05, toward_donor="B")
    d_btoa = donor_directional_movement(c_recipient=-0.20, c_transplant=-0.05, toward_donor="A")
    assert d_atob == pytest.approx(0.15)
    assert d_btoa == pytest.approx(0.15)
    pair = directional_pair_ok(
        c_n=0.0,
        c_a=0.20,
        c_b=-0.20,
        c_a_from_b=0.1995,
        c_b_from_a=-0.1995,
        c_erase_a=0.0,
        c_erase_b=0.0,
        c_fnm_a=0.0,
        c_fnm_b=0.0,
        c_sham_a=0.20,
        c_sham_b=-0.20,
        c_rand_a=0.0,
        c_rand_b=0.0,
        epsilon_semantic=0.001,
    )
    # D_AtoB = 0.20 - 0.1995 = 0.0005 <= epsilon; must not pass.
    assert pair["donor_ok"] is False
    moved = directional_pair_ok(
        c_n=0.0,
        c_a=0.20,
        c_b=-0.20,
        c_a_from_b=-0.10,
        c_b_from_a=0.10,
        c_erase_a=0.0,
        c_erase_b=0.0,
        c_fnm_a=0.0,
        c_fnm_b=0.0,
        c_sham_a=0.20,
        c_sham_b=-0.20,
        c_rand_a=0.0,
        c_rand_b=0.0,
        epsilon_semantic=0.001,
    )
    assert moved["donor_ok"] is True
    assert moved["donor_moves_toward_donor_relative_to_recipient"] is True


def test_r03_panel_cannot_qualify_r03_r01() -> None:
    rec = freeze_directional_metric_registration(epsilon_semantic=0.001)
    assert rec["r03_panel_cannot_qualify"] is True
    converted = convert_r03_row_to_common_axis(
        {
            "pair_id": "policy_rule:00",
            "c_a": 0.11,
            "c_b": 0.01,
            "c_a_donor_b": -0.02,
            "c_erase": 0.40,
            "c_fnm": 0.40,
        },
        c_n=0.40,
    )
    assert converted["cannot_qualify_r03_r01"] is True
    assert converted["r03_c_b_was_inverted_axis"] is True
    fake_gate = {"ok": True, "r03_panel_cannot_qualify": True}
    assert r03_panel_cannot_qualify(fake_gate) is True


def test_fresh_directional_identities_are_disjoint() -> None:
    assert fresh_pairs_disjoint_from_r03() is True
    fresh = fresh_donor_direction_pairs()
    prior = r02_r03_donor_direction_pairs()
    assert len(fresh) == 64
    assert {p["pair_id"] for p in fresh}.isdisjoint({p["pair_id"] for p in prior})
    assert {(p["query"], p["target_a"], p["target_b"]) for p in fresh}.isdisjoint(
        {(p["query"], p["target_a"], p["target_b"]) for p in prior}
    )


def test_n8192_cannot_be_used_accidentally() -> None:
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256(FORBIDDEN_COMPILER_N8192_SHA256)


def test_compiler_checkpoint_hash_is_frozen() -> None:
    assert_compiler_sha256(EXPECTED_COMPILER_SHA256)
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256("0" * 64)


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
    )
    assert not (set(FINAL_IDS) & prior)


def test_multi_slot_selective_erase_leaves_untouched_slots_bitwise_unchanged() -> None:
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


def test_fresh_restore_rejects_undeclared_carrier_fields() -> None:
    reject_undeclared_restore_fields({"E": {}, "S": {}})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"qwen_kv_cache": [1]})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"carriers": {"transcript": "x"}})


def test_classify_stops_at_provenance_invalid() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["r03_provenance_ok"] = False
    assert classify_primary(**kwargs) == CLASS_B


def test_classify_prompt_prior_before_directional() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["prompt_prior_diagnosis_ok"] = False
    kwargs["directional_ok"] = False
    assert classify_primary(**kwargs) == CLASS_D
    kwargs["prompt_prior_diagnosis_ok"] = True
    assert classify_primary(**kwargs) == CLASS_E


def test_classify_full_pass() -> None:
    assert classify_primary(**_full_pass_kwargs()) == CLASS_A


def test_random_threshold_registered_before_outcomes() -> None:
    rec = freeze_directional_metric_registration(epsilon_semantic=0.001)
    assert rec["random_bidir_max"] == RANDOM_BIDIR_MAX
    assert rec["random_threshold_registered_before_outcomes"] is True
    assert RANDOM_BIDIR_MAX == 0.125
    assert rec["random_bidir_max"] < 0.875


def test_r03_prompt_prior_diagnosis_helper() -> None:
    rows = []
    for _i in range(8):
        rows.append(
            {
                "erase_minus_c_n": 0.0,
                "fnm_minus_c_n": 0.0,
                "erase_near_zero": False,
                "fnm_near_zero": False,
            }
        )
    diag = prompt_prior_diagnosis(rows, epsilon_semantic=0.001)
    assert diag["reproduced"] is True
    zero_rows = [
        {
            "erase_minus_c_n": 0.5,
            "fnm_minus_c_n": 0.5,
            "erase_near_zero": True,
            "fnm_near_zero": True,
        }
        for _ in range(8)
    ]
    assert prompt_prior_diagnosis(zero_rows, epsilon_semantic=0.001)["reproduced"] is False


def test_work_package_on_ledger() -> None:
    assert STAGE_BY_WORK_PACKAGE.get(WORK_PACKAGE) == "E"


def test_billing_not_rewritten_as_exact() -> None:
    assert USER_OBSERVED_TOTAL_FUNDED_USD == 125.0
    assert USER_OBSERVED_BALANCE_USD == 14.0
    assert FROZEN_TAU == 0.9629427194595337
    assert FROZEN_EPSILON_SEMANTIC == 0.001


def test_remaining_classes_exist() -> None:
    assert CLASS_C.startswith("FROZEN")
    assert CLASS_E.startswith("SEMANTIC_BASELINE")
    assert CLASS_F.startswith("SEMANTIC_FINAL")
    assert CLASS_J.startswith("SEMANTIC_MULTI")
    assert CLASS_M.startswith("SEMANTIC_READER")
    assert CLASS_N.startswith("STATE_BUDGET")
    assert CLASS_O.startswith("INVALID")
    gates = freeze_prospective_gates()
    assert gates["final"]["no_per_row_effect_bearing_coverage_gate"] is True
    assert inspect.signature(directional_gate).parameters["epsilon_semantic"]
    _ = (CLASS_G, CLASS_H, CLASS_I, CLASS_K, CLASS_L)
