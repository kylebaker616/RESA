"""CPU unit tests for G01-D01F4-RI04-D04-R03.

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
    BANK_ASSIGN_SEED_OFFSET,
    CALIBRATION_IDS,
    DEVELOPMENT_IDS,
    EXPECTED_COMPILER_SHA256,
    FINAL_IDS,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_TAU,
    MULTI_SLOT_IDS,
    NONCE_CANARY_SEED_OFFSET,
    PARTITION_SEED_OFFSET,
    UNMATCHED_IDS,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    assert_offset_collision_free,
    r03_seed,
)
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import CLASS_I as R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r02 import CLASS_E as R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r03 import (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
    CLASS_L,
    CLASS_M,
    CLASS_N,
    CLASS_O,
    CLASS_P,
    CLASS_Q,
    CLASS_R,
    DECISION_RECORD_ID,
    DIAGNOSIS_B,
    INSPECTED_DR_IDS,
    R02_EVIDENCE_COMMIT,
    R02_REPORT_COMMIT,
    WORK_PACKAGE,
    apply_state_preserving_sham,
    assert_compiler_sha256,
    bootstrap_mean_ci,
    ci_excludes_negligible,
    classify_primary,
    donor_direction_pair_ok,
    freeze_prospective_gates,
    freeze_valid_sham_definition,
    interpretation_corrections,
    next_stage_for,
    partitions_disjoint,
    register_epsilon_semantic,
    reject_undeclared_restore_fields,
    stratum_generality,
)
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _full_pass_kwargs() -> dict[str, bool | str]:
    return {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "sham_diagnosis": DIAGNOSIS_B,
        "sham_definition_ok": True,
        "sham_handling_stable": True,
        "oracle_ok": True,
        "compact_ok": True,
        "donor_direction_ok": True,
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


def test_does_not_reuse_r02_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(83_050)


def test_dev_qual_namespaces_differ() -> None:
    assert r03_seed(PARTITION_SEED_OFFSET, qualification=False) != r03_seed(
        PARTITION_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_024() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-05-RESA-FULL-024"
    assert "DR-2026-09-04-RESA-FULL-023" in INSPECTED_DR_IDS


def test_historical_r02_remains_unchanged() -> None:
    assert R02_EVIDENCE_COMMIT == "9b3ddd14d9b1a51e054b0dbaaa19da8d81de8991"
    assert R02_REPORT_COMMIT == "139d4ebf0741b76caadb1bfbb399479d29bb9a29"
    assert R02_PRIMARY == "SEMANTIC_EFFECT_COVERAGE_FAILURE"
    assert R01_PRIMARY == "SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE"
    assert D04_PRIMARY == "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE"
    nxt = next_stage_for(CLASS_A)
    assert nxt["r02_classification_unchanged"] == R02_PRIMARY
    assert nxt["r01_classification_unchanged"] == R01_PRIMARY
    assert nxt["d04_classification_unchanged"] == D04_PRIMARY
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_f12"] is False
    assert nxt["authorizes_context_distillation_training_in_r03"] is False


def test_sham_preserves_canonical_target_state_exactly() -> None:
    keys = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    values = torch.randn(G01_8B_N_SLOTS, G01_8B_E_DIM)
    occ = torch.zeros(G01_8B_N_SLOTS)
    strength = torch.zeros(G01_8B_N_SLOTS)
    occ[0] = 1.0
    strength[0] = 1.0
    episodic = compact_episodic(keys, values, occ, strength)
    cloned, report = apply_state_preserving_sham(episodic, sham_pair_id="test:0")
    assert report["preserves_canonical_e"] is True
    assert report["preserves_e_key"] is True
    assert report["preserves_e_value"] is True
    assert report["randomized"] is False
    assert torch.equal(cloned.keys, episodic.keys)
    assert torch.equal(cloned.values, episodic.values)
    definition = freeze_valid_sham_definition()
    assert definition["ok"] is True
    assert definition["does_not_randomize"] is True


def test_epsilon_semantic_uses_sham_e_never_sham_n() -> None:
    sham_e = [0.0, 0.0, 0.0004, 0.0002]
    n_rep = [0.0, 0.0, 0.0001, 0.0]
    sham_n = [1.48, 1.50, 1.40, 1.60]
    registered = register_epsilon_semantic(
        sham_e, n_repeat_noise=n_rep, sham_minus_n=sham_n, random_minus_n=sham_n
    )
    assert registered["never_uses_sham_minus_n"] is True
    assert registered["epsilon_semantic"] == max(0.001, registered["sham_handling"]["p95"])
    assert registered["epsilon_semantic"] < 0.01
    assert registered["sham_minus_n_p95_reported_not_used"] is not None
    assert registered["sham_minus_n_p95_reported_not_used"] > 1.0
    params = inspect.signature(register_epsilon_semantic).parameters
    assert "sham_handling_noise" in params


def test_random_state_effects_cannot_define_nuisance_epsilon() -> None:
    sham_e = [0.0] * 16
    n_rep = [0.0] * 16
    random_n = [2.0] * 16
    registered = register_epsilon_semantic(sham_e, n_repeat_noise=n_rep, random_minus_n=random_n)
    assert registered["never_uses_random_minus_n"] is True
    assert registered["epsilon_semantic"] == 0.001
    assert registered["random_minus_n_p95_reported_not_used"] == 2.0


def test_direct_oracle_and_compact_e_use_identical_semantic_fixtures() -> None:
    gates = freeze_prospective_gates()
    corr = interpretation_corrections()
    assert corr["oracle_and_compact_share_identical_fixtures"] is True
    assert set(DEVELOPMENT_IDS).isdisjoint(set(CALIBRATION_IDS))
    assert set(DEVELOPMENT_IDS).isdisjoint(set(FINAL_IDS))
    assert gates["oracle"]["mean_delta_tf_min"] == gates["compact"]["mean_delta_tf_min"]


def test_n8192_cannot_be_used_accidentally() -> None:
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256(FORBIDDEN_COMPILER_N8192_SHA256)


def test_compiler_checkpoint_hash_is_frozen() -> None:
    assert_compiler_sha256(EXPECTED_COMPILER_SHA256)
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256("0" * 64)


def test_no_final_identities_enter_calibration_or_development() -> None:
    assert partitions_disjoint() is True
    prior_r02 = set(R02_FINAL_IDS) | set(R02_CALIBRATION_IDS)
    overlap = set(FINAL_IDS) & (set(CALIBRATION_IDS) | set(DEVELOPMENT_IDS) | prior_r02)
    assert not overlap
    prior = set(D04_EXPOSED_IDS) | set(R01_FINAL_IDS) | set(R01_CANARY_IDS)
    assert not (set(CALIBRATION_IDS) & prior)
    assert not (set(DEVELOPMENT_IDS) & prior)
    assert not (set(FINAL_IDS) & prior)


def test_per_stratum_gates_cannot_be_bypassed_by_aggregate_strength() -> None:
    rows = []
    for _i in range(8):
        rows.append({"stratum": "unclear", "delta_tf": 2.0})
        rows.append({"stratum": "number_game", "delta_tf": 1.5})
        rows.append({"stratum": "inertia", "delta_tf": 0.4})
        rows.append({"stratum": "hallucination", "delta_tf": -0.05})
    gate = stratum_generality(rows)
    assert gate["cannot_be_bypassed_by_other_strata"] is True
    assert gate["stratum_generality_ok"] is False
    assert gate["by_stratum"]["hallucination"]["ok"] is False


def test_donor_direction_requires_semantic_target_movement() -> None:
    moved = donor_direction_pair_ok(c_a=0.05, c_b=0.06, c_a_donor_b=-0.04, epsilon_semantic=0.001)
    assert moved["ok"] is True
    assert moved["requires_semantic_target_movement"] is True
    inequality_only = donor_direction_pair_ok(
        c_a=0.05, c_b=0.06, c_a_donor_b=0.049, epsilon_semantic=0.001
    )
    assert inequality_only["flip_ok"] is False
    assert inequality_only["ok"] is False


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


def test_classify_stops_at_provenance_mismatch() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["frozen_reader_ok"] = False
    assert classify_primary(**kwargs) == CLASS_B  # type: ignore[arg-type]


def test_classify_oracle_before_compact() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["oracle_ok"] = False
    kwargs["compact_ok"] = False
    assert classify_primary(**kwargs) == CLASS_F  # type: ignore[arg-type]
    kwargs["oracle_ok"] = True
    assert classify_primary(**kwargs) == CLASS_G  # type: ignore[arg-type]


def test_classify_full_pass() -> None:
    assert classify_primary(**_full_pass_kwargs()) == CLASS_A  # type: ignore[arg-type]


def test_identifiability_is_ci_not_per_row_coverage() -> None:
    gates = freeze_prospective_gates()
    assert gates["no_per_row_effect_bearing_coverage_gate"] is True
    ci = bootstrap_mean_ci([0.2] * 32, n_boot=200, seed_int=1)
    assert ci_excludes_negligible(ci, epsilon_semantic=0.001) is True
    tiny = bootstrap_mean_ci([0.0001] * 32, n_boot=200, seed_int=1)
    assert ci_excludes_negligible(tiny, epsilon_semantic=0.001) is False


def test_work_package_on_ledger() -> None:
    assert STAGE_BY_WORK_PACKAGE.get(WORK_PACKAGE) == "E"


def test_billing_not_rewritten_as_exact() -> None:
    assert USER_OBSERVED_TOTAL_FUNDED_USD == 125.0
    assert USER_OBSERVED_BALANCE_USD == 14.0
    nxt = next_stage_for(CLASS_G)
    assert nxt["authorizes_context_distillation_as_next_package"] is True
    assert nxt["compiler_readiness"]["does_not_train_in_r03"] is True
    assert nxt["authorizes_context_distillation_training_in_r03"] is False


def test_diagnosis_c_is_earliest_after_leakage() -> None:
    kwargs = _full_pass_kwargs()
    kwargs["sham_diagnosis"] = "R02_SHAM_CALIBRATION_DIAGNOSIS_NOT_REPRODUCED"
    assert classify_primary(**kwargs) == CLASS_C  # type: ignore[arg-type]


def test_remaining_classes_exist() -> None:
    assert CLASS_D.startswith("SHAM")
    assert CLASS_E.startswith("SEMANTIC_SHAM")
    assert CLASS_H.startswith("SEMANTIC_DONOR")
    assert CLASS_I.startswith("SEMANTIC_FINAL")
    assert CLASS_P.startswith("SEMANTIC_READER")
    assert CLASS_Q.startswith("STATE_BUDGET")
    assert CLASS_R.startswith("INVALID")
    assert CLASS_L.startswith("SEMANTIC_FINAL_CAUSAL")
    assert CLASS_M.startswith("SEMANTIC_MULTI")
    assert CLASS_N.startswith("SEMANTIC_MULTI")
    assert CLASS_O.startswith("SEMANTIC_MULTI")
    _ = (MULTI_SLOT_IDS, UNMATCHED_IDS, FROZEN_TAU)
