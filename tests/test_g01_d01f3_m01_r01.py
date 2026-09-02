from __future__ import annotations

import json

import pytest
import torch

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_d01f2_c01_holdout import GOVERNING_SEED_OFFSET as C01_GOV
from pom_resa_full.fixtures.g01_d01f2_e01_holdout import GOVERNING_SEED_OFFSET as E01_GOV
from pom_resa_full.fixtures.g01_d01f2_r01_holdout import GOVERNING_SEED_OFFSET as R01_OFFSET
from pom_resa_full.fixtures.g01_d01f2_s01_holdout import GOVERNING_SEED_OFFSET as S01_GOV
from pom_resa_full.fixtures.g01_d01f3_m01_holdout import GOVERNING_SEED_OFFSET as M01_GOV
from pom_resa_full.fixtures.g01_d01f3_m01_r01_holdout import (
    DEV_CANARY_OFFSET,
    GOVERNING_SEED_OFFSET,
    INTERVENTION_PLAIN_LOADS,
    MIN_BASELINE_CORRECT,
    N_PERMUTATIONS,
    PERMUTATION_MASTER_SEED,
    R01_HOLDOUT_NAMESPACE,
    S_CONTEXT_OFFSET,
    VARIANT_SEED_OFFSET,
    assert_offset_collision_free,
    freeze_generator_registration,
    freeze_intervention_selection,
)
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import existing_resa_full_decision_numbers
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH, S01_REPORT_COMMIT
from pom_resa_full.g01_d01f2_e01 import inherited_compact_bytes
from pom_resa_full.g01_d01f2_s01 import compact_es_bytes, e_hash
from pom_resa_full.g01_d01f3_m01 import CLASS_B as M01_CLASS_B
from pom_resa_full.g01_d01f3_m01 import MATCH_MIN_COSINE as M01_MATCH
from pom_resa_full.g01_d01f3_m01 import WORK_PACKAGE as M01_WORK_PACKAGE
from pom_resa_full.g01_d01f3_m01_d01 import CLASS_D as D01_PRIMARY
from pom_resa_full.g01_d01f3_m01_d01 import M01_EVIDENCE_COMMIT, M01_REPORT_COMMIT
from pom_resa_full.g01_d01f3_m01_r01 import (
    ALLOWED_CLASSES,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    D01_EVIDENCE_COMMIT,
    D01_REPORT_COMMIT,
    DECISION_RECORD_ID,
    EXPECTED_COMPACT_BYTES,
    MATCH_MIN_COSINE,
    REQUIRED_ARTIFACTS,
    WORK_PACKAGE,
    assert_firewalls,
    assert_r01_provenance,
    classify_r01,
    discover_d01_report_commit,
    freeze_pass_thresholds,
    next_stage_for,
    preserve_snapshot_identity,
    schema_contract,
    select_semantic_roles,
    semantic_value_donor_state,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import repo_root
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import (
    G01_8B_SCHEMA_VERSION,
    SCHEMA_VERSION,
    empty_adopted_8b_state,
    replace_component,
)
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def test_provenance_discovers_m01_and_d01_reports() -> None:
    pin = assert_r01_provenance()
    assert pin["branch"] == ADOPTED_8B_BRANCH
    assert pin["m01_evidence_commit"] == M01_EVIDENCE_COMMIT
    assert pin["m01_report_commit"] == M01_REPORT_COMMIT
    assert pin["d01_evidence_commit"] == D01_EVIDENCE_COMMIT
    assert pin["d01_report_commit"] == D01_REPORT_COMMIT
    assert pin["d01_report_commit"] == discover_d01_report_commit()
    assert pin["feasibility_head"] == S01_REPORT_COMMIT
    assert pin["m01_report_commit"] != pin["m01_evidence_commit"]
    assert pin["d01_report_commit"] != pin["d01_evidence_commit"]


def test_firewalls_remain_closed() -> None:
    assert_firewalls()
    assert G01_PROMOTED_OFFSET == 61000
    assert MT3_PROMOTED_NAMESPACE_START == 63000
    assert f12_complete_release_freeze_allowed() is False
    assert_promoted_61000_untouched()


def test_holdout_69000_is_collision_free_and_not_68000() -> None:
    for offset in (GOVERNING_SEED_OFFSET, VARIANT_SEED_OFFSET, DEV_CANARY_OFFSET, S_CONTEXT_OFFSET):
        assert_offset_collision_free(offset)
        assert offset != R01_OFFSET
        assert offset != E01_GOV
        assert offset != C01_GOV
        assert offset != S01_GOV
        assert offset != M01_GOV
        assert not (68_000 <= offset <= 68_999)
    with pytest.raises(InvalidConfigError, match="68000"):
        assert_offset_collision_free(68_000)
    frozen = freeze_generator_registration()
    assert frozen["holdout_namespace"] == R01_HOLDOUT_NAMESPACE
    assert frozen["governing_seed_offset"] == 69_000
    assert frozen["does_not_use_68000_as_governing_evidence"] is True
    assert frozen["does_not_use_as_governing_evidence"]["m01_68000"] is True
    assert frozen["does_not_use_as_governing_evidence"]["61000"] is True
    assert frozen["frozen_before_execution"] is True
    assert frozen["no_answer_token_selection_based_on_observed_model_success"] is True


def test_intervention_selection_frozen_before_outputs() -> None:
    rule = freeze_intervention_selection()
    assert rule["frozen_before_execution"] is True
    assert rule["target"] == "lowest eligible write index"
    assert rule["donor"] == "next eligible write index != target"
    assert rule["unrelated"] == "next eligible write index distinct from both"
    assert rule["min_baseline_correct_distinct_bindings"] == MIN_BASELINE_CORRECT
    assert rule["does_not_rotate_values_by_physical_occupancy_order"] is True
    assert rule["physical_adjacency_not_used"] is True
    assert rule["registered_intervention_episodes"]["loads"] == list(INTERVENTION_PLAIN_LOADS)
    assert rule["permutation_canary"]["n_permutations"] == N_PERMUTATIONS
    assert rule["permutation_canary"]["master_seed"] == PERMUTATION_MASTER_SEED
    assert rule["permutation_canary"]["not_architecture_search"] is True


def test_select_semantic_roles_uses_write_index_not_margins() -> None:
    rows = [
        {"write_index": 4, "probe_index": 4, "correct": 1, "target_logprob_margin": 9.0},
        {"write_index": 1, "probe_index": 1, "correct": 0, "target_logprob_margin": 99.0},
        {"write_index": 2, "probe_index": 2, "correct": 1, "target_logprob_margin": 0.1},
        {"write_index": 0, "probe_index": 0, "correct": 1, "target_logprob_margin": -3.0},
        {"write_index": 3, "probe_index": 3, "correct": 1, "target_logprob_margin": 50.0},
    ]
    roles = select_semantic_roles(rows)
    assert roles["evaluable"] is True
    assert roles["target"]["write_index"] == 0
    assert roles["donor"]["write_index"] == 2
    assert roles["unrelated"]["write_index"] == 3
    few = select_semantic_roles(rows[:2])
    assert few["evaluable"] is False
    assert few["status"] == "NOT_EVALUABLE_BASELINE_CAPACITY"


def test_classification_tree_frozen() -> None:
    assert ALLOWED_CLASSES == (
        CLASS_A,
        CLASS_B,
        CLASS_C,
        CLASS_D,
        CLASS_E,
        CLASS_F,
        CLASS_G,
    )
    base = {
        "hidden_carrier": False,
        "native_4096": False,
        "compact_ok": True,
        "schema_ok": True,
        "baseline_ok": True,
        "locality_ok": True,
        "permutation_ok": True,
        "cpsi_ok": True,
        "reader_ok": True,
        "s_ok": True,
        "restore_ok": True,
    }
    assert classify_r01(**base) == CLASS_A
    assert classify_r01(**{**base, "baseline_ok": False}) == CLASS_B
    assert classify_r01(**{**base, "locality_ok": False}) == CLASS_C
    assert classify_r01(**{**base, "permutation_ok": False}) == CLASS_C
    assert classify_r01(**{**base, "cpsi_ok": False}) == CLASS_D
    assert classify_r01(**{**base, "reader_ok": False}) == CLASS_E
    assert classify_r01(**{**base, "s_ok": False}) == CLASS_E
    assert classify_r01(**{**base, "restore_ok": False}) == CLASS_F
    assert classify_r01(**{**base, "hidden_carrier": True}) == CLASS_G
    assert classify_r01(**{**base, "native_4096": True}) == CLASS_G


def test_pass_thresholds_and_next_stage_frozen_before_results() -> None:
    gates = freeze_pass_thresholds()
    assert gates["frozen_before_execution"] is True
    assert gates["match_min_cosine"] == 0.9995
    assert gates["match_min_cosine"] == M01_MATCH
    assert gates["do_not_tune_cpsi_threshold"] is True
    assert gates["learned_router_utility"] == "NOT_EARNED"
    assert gates["no_perfect_32_requirement_added_after_d01"] is True
    nxt = next_stage_for(CLASS_A)
    assert nxt["authorizes_prospective_g01_8b_governance_package"] is True
    assert nxt["authorizes_governance_training"] is False
    assert nxt["authorizes_learned_router_restoration"] is False
    assert nxt["authorizes_61000"] is False
    assert nxt["authorizes_f12"] is False
    assert nxt["sealed_m01_not_rewritten"] is True


def test_compact_schema_0_3_bytes_recomputed() -> None:
    assert SCHEMA_VERSION == "0.2"
    assert G01_8B_SCHEMA_VERSION == "0.3"
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    contract = schema_contract(state)
    assert contract["logical_bytes"] == EXPECTED_COMPACT_BYTES
    assert inherited_compact_bytes(state) == 131456
    assert compact_es_bytes(state) == 131584
    assert contract["logical_bytes"] <= HARD_CEILING_BYTES
    assert contract["f_absent"] is True
    assert contract["r_state_absent"] is True
    assert contract["e_context_signature_absent"] is True


def test_semantic_donor_replaces_target_value_only() -> None:
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    assert state.E is not None
    state.E.occupancy[:] = 1.0
    state.E.keys[0] = torch.full((1024,), 1.0, dtype=torch.bfloat16)
    state.E.keys[1] = torch.full((1024,), 2.0, dtype=torch.bfloat16)
    state.E.values[0] = torch.full((1024,), 3.0, dtype=torch.bfloat16)
    state.E.values[1] = torch.full((1024,), 4.0, dtype=torch.bfloat16)
    donor = semantic_value_donor_state(state, target_slot=0, donor_slot=1)
    assert donor.E is not None
    assert torch.equal(donor.E.keys[0].cpu(), state.E.keys[0].cpu())
    assert torch.equal(donor.E.values[0].cpu(), state.E.values[1].cpu())
    assert torch.equal(donor.E.values[1].cpu(), state.E.values[1].cpu())
    assert torch.equal(donor.E.keys[1].cpu(), state.E.keys[1].cpu())


def test_required_artifacts_stage_and_pins() -> None:
    assert WORK_PACKAGE == "G01-D01F3-M01-R01"
    assert DECISION_RECORD_ID == "DR-2026-09-01-RESA-FULL-012"
    assert "e_baseline.csv" in REQUIRED_ARTIFACTS
    assert "corrected_intervention_registration.json" in REQUIRED_ARTIFACTS
    assert "targeted_slot_interventions.csv" in REQUIRED_ARTIFACTS
    assert "permutation_canary.csv" in REQUIRED_ARTIFACTS
    assert "full_capacity_failure_analysis.csv" in REQUIRED_ARTIFACTS
    assert len(REQUIRED_ARTIFACTS) == 24
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"
    assert MATCH_MIN_COSINE == 0.9995
    assert M01_CLASS_B == "8B_SUBSTRATE_MINIMALIZATION_ROUTER_REGRESSION"
    assert D01_PRIMARY == "READER_OR_BINDING_FULL_CAPACITY_ROBUSTNESS_FAILURE"


def test_decision_record_012_is_collision_free() -> None:
    numbers = existing_resa_full_decision_numbers()
    assert 11 in numbers
    assert 12 in numbers
    docs = repo_root() / "docs" / "resa_full"
    matches = sorted(p.name for p in docs.glob("DR-*-RESA-FULL-012*"))
    allowed = {"DR-2026-09-01-RESA-FULL-012_Qwen3_8B_Corrected_Substrate_Requalification.md"}
    assert set(matches) <= allowed
    prior = docs / "DR-2026-09-01-RESA-FULL-011_Qwen3_8B_G01_Substrate_Adoption.md"
    assert prior.is_file()


def test_canonical_hash_includes_work_package_so_m01_worker_would_fail() -> None:
    r01 = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    m01 = empty_adopted_8b_state(work_package=M01_WORK_PACKAGE)
    assert hash_state(r01) != hash_state(m01)
    chassis = type("Chassis", (), {})()
    chassis.state = r01.clone()
    chassis.state.work_package = M01_WORK_PACKAGE
    preserve_snapshot_identity(
        chassis, work_package=WORK_PACKAGE, schema_version=G01_8B_SCHEMA_VERSION
    )
    assert chassis.state.work_package == WORK_PACKAGE
    assert hash_state(chassis.state) == hash_state(r01)


def test_e_hash_on_schema_0_3_does_not_require_dropping_s() -> None:
    state = empty_adopted_8b_state(work_package=WORK_PACKAGE)
    assert state.S is not None and state.E is not None
    digest = e_hash(state)
    assert len(digest) == 64
    other = replace_component(state, S=state.S.clone())
    assert e_hash(other) == digest
    mutated = state.clone()
    assert mutated.E is not None
    mutated.E.values = mutated.E.values.clone()
    mutated.E.values[0] = mutated.E.values[0] + 1
    assert e_hash(mutated) != digest


def test_sealed_m01_and_d01_classification_files_unaltered() -> None:
    m01 = json.loads(
        (
            repo_root()
            / "artifacts"
            / "resa_full"
            / "G01_D01F3_M01_8B_Substrate_Adoption"
            / "scientific_classification.json"
        ).read_text(encoding="utf-8")
    )
    d01 = json.loads(
        (
            repo_root()
            / "artifacts"
            / "resa_full"
            / "G01_D01F3_M01_D01_Router_Autopsy"
            / "scientific_localization.json"
        ).read_text(encoding="utf-8")
    )
    assert m01["primary"] == M01_CLASS_B
    assert d01["primary"] == D01_PRIMARY
    assert d01["learned_router_utility_earned"] is False
