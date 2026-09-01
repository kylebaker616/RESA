from __future__ import annotations

import torch

from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, S01_REPORT_COMMIT
from pom_resa_full.g01_d01f2_c01 import EXPECTED_E01_ROUTER_SHA256
from pom_resa_full.g01_d01f2_e01 import slot_interventions
from pom_resa_full.g01_d01f3_m01 import CLASS_B as M01_CLASS_B
from pom_resa_full.g01_d01f3_m01_d01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    M01_EVIDENCE_COMMIT,
    M01_REPORT_COMMIT,
    N_PERMUTATIONS,
    PERMUTATION_MASTER_SEED,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_autopsy_provenance,
    assert_firewalls,
    audit_intervention_semantics,
    classify_localization,
    discover_m01_report_commit,
    frozen_slot_permutations,
    next_stage_for,
    permute_episodic,
    snapshot_m01_artifacts,
)
from pom_resa_full.state.schema import empty_episodic
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _base(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "permutation_ordinary_prediction_invariant": True,
        "permutation_retrieved_semantic_invariant": True,
        "permutation_intervention_outcome_invariant": True,
        "same_semantic_binding_fails_across_assignments": False,
        "retrieval_slot_equals_provenance_slot": True,
        "intervention_targets_cosine_retrieval": True,
        "intervention_targets_write_order_index": False,
        "donor_identity_changed_when_permuted": False,
        "learned_router_targeted_ok": False,
        "first_empty_targeted_ok": False,
        "learned_ordinary_n_correct": 31,
        "first_empty_ordinary_n_correct": 31,
        "learned_is_slot_permutation_of_first_empty": True,
        "learned_kv_identical_after_canonicalize": True,
    }
    payload.update(overrides)
    return payload


def test_provenance_discovers_m01_report() -> None:
    pin = assert_autopsy_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["m01_evidence_commit"] == M01_EVIDENCE_COMMIT
    assert pin["m01_report_commit"] == M01_REPORT_COMMIT
    assert pin["m01_report_commit"] == discover_m01_report_commit()
    assert pin["m01_report_commit"] != M01_EVIDENCE_COMMIT
    assert pin["feasibility_head"] == S01_REPORT_COMMIT


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_sealed_m01_primary_unaltered() -> None:
    snap = snapshot_m01_artifacts()
    assert snap["primary"] == M01_CLASS_B
    assert M01_CLASS_B == "8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION"


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_F)
    assert classify_localization(**_base())["primary"] == CLASS_F
    assert (
        classify_localization(**_base(permutation_ordinary_prediction_invariant=False))["primary"]
        == CLASS_B
    )
    assert (
        classify_localization(**_base(retrieval_slot_equals_provenance_slot=False))["primary"]
        == CLASS_C
    )
    assert (
        classify_localization(**_base(same_semantic_binding_fails_across_assignments=True))[
            "primary"
        ]
        == CLASS_D
    )
    multi = classify_localization(
        **_base(
            permutation_ordinary_prediction_invariant=False,
            same_semantic_binding_fails_across_assignments=True,
        )
    )
    assert multi["primary"] == CLASS_E
    true_a = classify_localization(
        **_base(
            learned_router_targeted_ok=True,
            first_empty_targeted_ok=False,
            learned_ordinary_n_correct=32,
            first_empty_ordinary_n_correct=31,
            learned_is_slot_permutation_of_first_empty=False,
            learned_kv_identical_after_canonicalize=False,
        )
    )
    assert true_a["primary"] == CLASS_A
    assert true_a["learned_router_utility_earned"] is True
    not_a = classify_localization(
        **_base(
            learned_router_targeted_ok=True,
            first_empty_targeted_ok=False,
            learned_ordinary_n_correct=32,
            first_empty_ordinary_n_correct=31,
            learned_is_slot_permutation_of_first_empty=True,
            learned_kv_identical_after_canonicalize=True,
            permutation_ordinary_prediction_invariant=False,
        )
    )
    assert not_a["primary"] == CLASS_B
    assert not_a["learned_router_utility_earned"] is False


def test_contradiction_is_inconclusive() -> None:
    result = classify_localization(
        **_base(
            learned_router_targeted_ok=True,
            first_empty_targeted_ok=False,
            learned_ordinary_n_correct=32,
            first_empty_ordinary_n_correct=31,
            learned_is_slot_permutation_of_first_empty=True,
            learned_kv_identical_after_canonicalize=True,
        )
    )
    assert result["primary"] == CLASS_F
    assert result["diagnostic_contradiction_permutation_equivalent_states_disagree"] is True


def test_donor_physical_order_noninvariance_is_confound() -> None:
    result = classify_localization(
        **_base(
            permutation_intervention_outcome_invariant=False,
            donor_identity_changed_when_permuted=True,
        )
    )
    assert result["primary"] == CLASS_C


def test_frozen_permutations_are_distinct_and_non_identity() -> None:
    perms = frozen_slot_permutations()
    assert len(perms) == N_PERMUTATIONS
    identity = list(range(32))
    as_tuples = [tuple(p) for p in perms]
    assert len(set(as_tuples)) == N_PERMUTATIONS
    assert identity not in [list(p) for p in perms]
    assert PERMUTATION_MASTER_SEED == 20260901


def test_permute_episodic_moves_bindings_and_preserves_content() -> None:
    e = empty_episodic(n_slots=4, key_dim=8, value_dim=8)
    e.keys[0] = torch.arange(8, dtype=e.keys.dtype)
    e.values[1] = torch.ones(8, dtype=e.values.dtype)
    e.occupancy[0] = 1.0
    e.occupancy[1] = 1.0
    perm = [2, 3, 0, 1]
    moved = permute_episodic(e, perm)
    assert torch.equal(moved.keys[2], e.keys[0])
    assert torch.equal(moved.values[3], e.values[1])
    assert float(moved.occupancy[2].item()) == 1.0
    assert float(moved.occupancy[0].item()) == 0.0
    back = permute_episodic(moved, [2, 3, 0, 1])
    assert torch.equal(back.keys, e.keys)


def test_intervention_semantics_are_cosine_retrieval_not_write_order() -> None:
    audit = audit_intervention_semantics()
    assert audit["targets_cosine_retrieval_of_probe0"] is True
    assert audit["targets_registered_write_provenance"] is False
    assert audit["targets_physical_write_order_index"] is False
    assert audit["historical_m01_not_rewritten"] is True
    assert "permute_values" in audit["donor_construction"]
    assert "cosine_top1_select" in slot_interventions.__code__.co_names


def test_next_stage_does_not_authorize_repair_or_governance() -> None:
    nxt = next_stage_for(CLASS_D)
    assert nxt["authorizes_repair"] is False
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_rerun_m01"] is False
    assert nxt["authorizes_61000"] is False
    assert nxt["authorizes_f12"] is False
    assert nxt["return_for_external_review"] is True
    assert next_stage_for(CLASS_A)["authorizes_learned_router_restoration"] is True
    assert next_stage_for(CLASS_B)["authorizes_learned_router_restoration"] is False


def test_work_package_and_artifacts_and_stage() -> None:
    assert WORK_PACKAGE == "G01-D01F3-M01-D01"
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert "scientific_localization.json" in REQUIRED_ARTIFACTS
    assert EXPECTED_E01_ROUTER_SHA256.startswith("e1972ba3")
