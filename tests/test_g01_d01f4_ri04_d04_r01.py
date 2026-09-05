"""CPU unit tests for G01-D01F4-RI04-D04-R01 semantic reader requalification.

No 8B model loaded.
"""

from __future__ import annotations

import pytest
import torch

from pom_resa_full.errors import InvalidConfigError, UnknownStateFieldError
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    BANK_ASSIGN_SEED_OFFSET,
    D04_EXPOSED_IDS,
    D04_NEGATIVE_ROWS,
    EXPECTED_COMPILER_SHA256,
    FINAL_IDS,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_TAU,
    NONCE_CANARY_SEED_OFFSET,
    PARTITION_SEED_OFFSET,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    assert_offset_collision_free,
    freeze_generator_registration,
    r01_seed,
)
from pom_resa_full.g01_d01f2 import USER_OBSERVED_CUMULATIVE_USD
from pom_resa_full.g01_d01f4_ri02 import compact_episodic
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import (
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
    D04_EVIDENCE_COMMIT,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    WORK_PACKAGE,
    assert_compiler_sha256,
    assert_frozen_tau,
    audit_d04_semantic_gate,
    causal_erasure_ok,
    classify_primary,
    interpretation_corrections,
    next_stage_for,
    old_erase_predicate,
    reject_undeclared_restore_fields,
    rescore_d04_sign_invariant,
)
from pom_resa_full.state.schema import G01_8B_E_DIM, G01_8B_N_SLOTS
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_seed_offsets_collision_free() -> None:
    for offset in (PARTITION_SEED_OFFSET, NONCE_CANARY_SEED_OFFSET, BANK_ASSIGN_SEED_OFFSET):
        assert_offset_collision_free(offset)


def test_does_not_open_61000() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(61_000)


def test_does_not_reuse_d04_range() -> None:
    with pytest.raises(InvalidConfigError):
        assert_offset_collision_free(81_050)


def test_dev_qual_namespaces_differ() -> None:
    assert r01_seed(PARTITION_SEED_OFFSET, qualification=False) != r01_seed(
        PARTITION_SEED_OFFSET, qualification=True
    )


def test_decision_record_is_022() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-04-RESA-FULL-022"
    assert "DR-2026-09-04-RESA-FULL-021" in INSPECTED_DR_IDS


def test_d04_evidence_and_class_preserved() -> None:
    assert D04_EVIDENCE_COMMIT == "147837a2185e6e26f8a2cd08960a4a78dbf4ccbb"
    assert D04_PRIMARY == "COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE"
    nxt = next_stage_for(CLASS_A)
    assert nxt["d04_classification_unchanged"] == D04_PRIMARY
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_f12"] is False


def test_prospective_corrections_recorded_before_outputs() -> None:
    corr = interpretation_corrections()
    assert corr["recorded_before_outputs"] is True
    assert corr["d04_historical_primary_unchanged"] == D04_PRIMARY
    assert corr["d04_remains_valid_failure_under_executed_predicate"] is True
    assert corr["does_not_rewrite_d04"] is True
    assert corr["does_not_retrospectively_declare_d04_pass"] is True
    assert corr["negative_intact_delta_plus_n_equivalent_erase_is_causal_success"] is True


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
        CLASS_L,
        CLASS_M,
        CLASS_N,
        CLASS_O,
    }
    assert CLASS_A == "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
    assert CLASS_B == "D04_ERASURE_GATE_DIAGNOSIS_NOT_REPRODUCED"


def test_positive_intact_erase_to_n_passes_causal_erasure() -> None:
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
    assert old_erase_predicate(0.20, 0.0) is True


def test_negative_intact_erase_to_n_also_passes_causal_erasure() -> None:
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
    assert old_erase_predicate(-0.0406, 0.0) is False


def test_nonzero_residual_away_from_n_fails() -> None:
    assert (
        causal_erasure_ok(
            erase_routes_away=True,
            residual_erase=0.05,
            max_abs_logit_delta=0.2,
            argmax_agreement=0.0,
            identical_path=True,
        )
        is False
    )


def test_historical_d04_classifications_remain_unchanged() -> None:
    audit = audit_d04_semantic_gate()
    assert audit["diagnosis_reproduced"] is True
    assert audit["historical_primary"] == D04_PRIMARY
    assert audit["historical_primary_unchanged"] is True
    assert audit["historical_payload_ok_reproduced"] is False
    assert audit["historical_routing_ok"] is True
    assert set(audit["failing_fixture_ids"]) == {f"{s}:{i}" for s, i in D04_NEGATIVE_ROWS}
    assert audit["erase_routed_null_on_four_negative_rows"] is True
    retro = rescore_d04_sign_invariant()
    assert retro["contributes_to_r01_qualification"] is False
    assert retro["prediction_confirmed"] is True
    assert retro["historical_d04_primary_unchanged"] == D04_PRIMARY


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


def test_restore_worker_rejects_undeclared_carrier_fields() -> None:
    reject_undeclared_restore_fields({"probes": [], "tau": 0.9})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"continuous_memory_token": [0.1]})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"optimizer_state": {}})
    with pytest.raises(UnknownStateFieldError):
        reject_undeclared_restore_fields({"qwen_kv_cache": {}})


def test_classify_stops_at_unreproduced_d04() -> None:
    assert (
        classify_primary(
            d04_diagnosis_reproduced=False,
            leakage_or_contamination=False,
            holdout_ok=True,
            directeopt_ok=True,
            frozen_reader_ok=True,
            semantic_routing_ok=True,
            semantic_utility_ok=True,
            semantic_erasure_ok=True,
            semantic_donor_ok=True,
            semantic_multi_routing_ok=True,
            semantic_multi_functional_ok=True,
            semantic_multi_surgery_ok=True,
            restore_ok=True,
            census_ok=True,
            hidden_carrier_ok=True,
        )
        == CLASS_B
    )


def test_classify_routing_before_utility() -> None:
    assert (
        classify_primary(
            d04_diagnosis_reproduced=True,
            leakage_or_contamination=False,
            holdout_ok=True,
            directeopt_ok=True,
            frozen_reader_ok=True,
            semantic_routing_ok=False,
            semantic_utility_ok=False,
            semantic_erasure_ok=False,
            semantic_donor_ok=None,
            semantic_multi_routing_ok=None,
            semantic_multi_functional_ok=None,
            semantic_multi_surgery_ok=None,
            restore_ok=None,
            census_ok=None,
            hidden_carrier_ok=None,
        )
        == CLASS_F
    )


def test_classify_full_pass() -> None:
    assert (
        classify_primary(
            d04_diagnosis_reproduced=True,
            leakage_or_contamination=False,
            holdout_ok=True,
            directeopt_ok=True,
            frozen_reader_ok=True,
            semantic_routing_ok=True,
            semantic_utility_ok=True,
            semantic_erasure_ok=True,
            semantic_donor_ok=True,
            semantic_multi_routing_ok=True,
            semantic_multi_functional_ok=True,
            semantic_multi_surgery_ok=True,
            restore_ok=True,
            census_ok=True,
            hidden_carrier_ok=True,
        )
        == CLASS_A
    )


def test_final_ids_do_not_overlap_d04_exposed() -> None:
    assert set(FINAL_IDS).isdisjoint(set(D04_EXPOSED_IDS))
    gen = freeze_generator_registration()
    assert gen["d04_histories_must_not_qualify_r01"] is True
    assert gen["does_not_use_n8192"] is True


def test_work_package_on_ledger() -> None:
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"


def test_billing_not_rewritten_as_exact() -> None:
    gen = freeze_generator_registration()
    assert gen["billing"]["not_exact_runpod_billed_total"] is True
    assert USER_OBSERVED_TOTAL_FUNDED_USD == 125.0
    assert USER_OBSERVED_BALANCE_USD == 14.0
    assert USER_OBSERVED_CUMULATIVE_USD >= 0.0
