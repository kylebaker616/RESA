"""CPU unit tests for G01-D01F4-RI04-D07.

No 8B model loaded.
"""

from __future__ import annotations

import inspect
import json

import pytest
import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    SELECTED_M,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    development_directional_pairs as d05_dev_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    development_directional_pairs as d06_dev_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    confirmation_directional_pairs as d06_r01_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d07_holdout import (
    CANONICAL_E_CONSTRUCTOR,
    CANONICAL_E_STEPS,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_NORM_CEILING,
    FAMILY_PASS_N,
    N_DIRECTION_PAIRS,
    N_HOLDOUT_PROBES,
    N_PER_FAMILY,
    ONE_STATE_PER_HISTORY,
    OVERALL_PASS_N,
    PARTITION_SEED_OFFSET,
    POM_INHERITED_STATE_CEILING_BYTES,
    construction_probes_for_side,
    d06_r01_confirmation_ids,
    d07_seed,
    freeze_canonical_e_construction_registration,
    holdout_probes_for_side,
    localization_directional_pairs,
    namespaces_are_disjoint,
    partitions_disjoint,
)
from pom_resa_full.g01_d01f4_ri04_d05 import CLASS_D as D05_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06 import CLASS_A as D06_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06_r01 import CLASS_A as D06R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d07 import (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    D05_EVIDENCE_COMMIT,
    D05_PRIMARY_PRESERVED,
    D05_REPORT_COMMIT,
    D06_EVIDENCE_COMMIT,
    D06_PRIMARY_PRESERVED,
    D06_R01_EVIDENCE_COMMIT,
    D06_R01_PRIMARY_PRESERVED,
    D06_R01_REPORT_COMMIT,
    D06_REPORT_COMMIT,
    DECISION_RECORD_ID,
    DECISION_RECORD_RELPATH,
    EXPECTED_DIRECTEOPT_SOURCE_SHA256,
    FORBIDDEN_RUNNER_TOKENS,
    INSPECTED_DR_IDS,
    WORK_PACKAGE,
    assert_canonical_directeopt_source,
    assert_census_under_ceiling,
    assert_compiler_frozen,
    assert_compiler_sha256,
    assert_m_is_one,
    assert_n8192_cannot_load,
    assert_no_d06r01_ids,
    assert_norm_ceiling,
    classify_primary,
    compiler_v2048_path,
    construction_excludes_holdouts,
    d05_dir,
    d06_dir,
    d06_r01_dir,
    freeze_prospective_gates,
    next_stage_for,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _pass_kwargs() -> dict[str, bool | None]:
    return {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "compiler_ok": True,
        "sham_ok": True,
        "full_context_ok": True,
        "compact_ok": True,
        "specificity_ok": True,
    }


def _runner_source() -> str:
    from pom_resa_full.g01_d01f4_ri04_d07_run import run_g01_d01f4_ri04_d07

    return inspect.getsource(run_g01_d01f4_ri04_d07)


def test_historical_classifications_remain_immutable() -> None:
    assert D05_EVIDENCE_COMMIT == "ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf"
    assert D05_REPORT_COMMIT == "d5e07b45502b7df175da7209e680c83778ce28df"
    assert D06_EVIDENCE_COMMIT == "26046012c070345dac821b5c24869e1925032d43"
    assert D06_REPORT_COMMIT == "0b8444bbea8427f9b3fae850ead1c3b3b8bb5992"
    assert D06_R01_EVIDENCE_COMMIT == "7d6efd8f6a7f6591aedd1eb8d15d85cf9dd5da35"
    assert D06_R01_REPORT_COMMIT == "48ee59b95c9406e88de19b9b21d5c12b1740869f"
    assert D05_PRIMARY == "M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE"
    assert D06_PRIMARY == "M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE"
    assert D06R01_PRIMARY == "DIRECT_M1_SEMANTIC_CONSTRUCTION_QUALIFIED"
    assert D05_PRIMARY_PRESERVED == D05_PRIMARY
    assert D06_PRIMARY_PRESERVED == D06_PRIMARY
    assert D06_R01_PRIMARY_PRESERVED == D06R01_PRIMARY
    d05 = json.loads((d05_dir() / "scientific_classification.json").read_text(encoding="utf-8"))
    d06 = json.loads((d06_dir() / "scientific_classification.json").read_text(encoding="utf-8"))
    d06r01 = json.loads(
        (d06_r01_dir() / "scientific_classification.json").read_text(encoding="utf-8")
    )
    assert d05["primary"] == D05_PRIMARY
    assert d06["primary"] == D06_PRIMARY
    assert d06r01["primary"] == D06R01_PRIMARY
    nxt = next_stage_for(CLASS_A)
    assert nxt["does_not_rewrite_d05"] is True
    assert nxt["does_not_rewrite_d06"] is True
    assert nxt["does_not_rewrite_d06_r01"] is True


def test_d07_identities_are_fresh_and_disjoint() -> None:
    assert partitions_disjoint() is True
    pairs = localization_directional_pairs()
    assert len(pairs) == N_DIRECTION_PAIRS == 64
    d05_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in d05_dev_pairs()}
    d06_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in d06_dev_pairs()}
    d06r01_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in d06_r01_pairs()}
    d07_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in pairs}
    assert d07_keys.isdisjoint(d05_keys)
    assert d07_keys.isdisjoint(d06_keys)
    assert d07_keys.isdisjoint(d06r01_keys)
    d07_ids = {p["pair_id"] for p in pairs}
    assert d07_ids.isdisjoint(d06_r01_confirmation_ids())
    assert_no_d06r01_ids(list(pairs))
    families = {p["family"] for p in pairs}
    assert families == {
        "policy_rule",
        "preference_qualifier",
        "factual_relation",
        "instruction_state",
    }
    for name in families:
        assert sum(1 for p in pairs if p["family"] == name) == N_PER_FAMILY == 16


def test_no_d06r01_confirmation_ids_in_d07() -> None:
    with pytest.raises(InvalidConfigError):
        assert_no_d06r01_ids([{"pair_id": "d06r01-policy_rule-00"}])
    with pytest.raises(InvalidConfigError):
        assert_no_d06r01_ids([{"pair_id": next(iter(d06_r01_confirmation_ids()))}])


def test_contaminated_fixture_split_is_rejected() -> None:
    with pytest.raises(InvalidConfigError):
        assert_no_d06r01_ids([{"pair_id": "d06r01-instruction_state-15"}])


def test_holdout_never_enters_e_construction() -> None:
    pair = localization_directional_pairs()[0]
    assert construction_excludes_holdouts(pair) is True
    assert namespaces_are_disjoint(pair, side="A") is True
    for side in ("A", "B"):
        for probe in construction_probes_for_side(pair, side=side):
            assert probe["namespace"] not in {"D07_HOLDOUT", "CONFIRM_HOLDOUT"}
        for probe in holdout_probes_for_side(pair, side=side):
            assert probe["namespace"] == "D07_HOLDOUT"
    src = _runner_source()
    assert "_direct_eopt_value(" in src
    assert "holdout_used" in src


def test_canonical_e_is_d04_directeopt_not_a_lookalike() -> None:
    rec = freeze_canonical_e_construction_registration()
    assert rec["constructor"] == CANONICAL_E_CONSTRUCTOR
    assert rec["steps"] == CANONICAL_E_STEPS == 40
    assert rec["source_function"].endswith("_direct_eopt_value")
    digest = assert_canonical_directeopt_source()
    assert digest == EXPECTED_DIRECTEOPT_SOURCE_SHA256
    module = __import__("pom_resa_full.g01_d01f4_ri04_d07_run", fromlist=["_direct_eopt_value"])
    module_src = inspect.getsource(module)
    assert "from pom_resa_full.g01_d01f4_ri04_d04_r01_run import _direct_eopt_value" in module_src
    assert "def _direct_eopt_value" not in module_src


def test_one_e_state_services_all_holdout_probes() -> None:
    rec = freeze_canonical_e_construction_registration()
    assert rec["holdout_excluded"] is True
    pair = localization_directional_pairs()[3]
    probes = holdout_probes_for_side(pair, side="A")
    assert len(probes) == N_HOLDOUT_PROBES == 4
    assert {p["category"] for p in probes} >= {
        "supported_proposition",
        "incompatible_alternative_negation",
        "relation_role_reversal",
        "temporal_qualifier_implication",
    }
    src = _runner_source()
    assert "same_state_services_all_holdout" in src
    assert "same_e_as_construction" in src
    assert ONE_STATE_PER_HISTORY is True


def test_incompatible_alternative_negation_is_retained() -> None:
    src = _runner_source()
    assert "incompatible_alternative_negation_retained" in src
    probes = holdout_probes_for_side(localization_directional_pairs()[0], side="A")
    assert any(p["category"] == "incompatible_alternative_negation" for p in probes)


def test_norm_ceiling_and_m_remain_frozen() -> None:
    assert_norm_ceiling(EXPECTED_NORM_CEILING)
    with pytest.raises(InvalidConfigError):
        assert_norm_ceiling(2.0)
    assert SELECTED_M == 1
    assert_m_is_one(1)
    with pytest.raises(InvalidConfigError):
        assert_m_is_one(2)
    rec = freeze_prospective_gates()
    assert rec["canonical_e_steps"] == 40
    src = _runner_source()
    assert "does_not_change_norm_ceiling" in src
    assert "d06_r01_all_clipped_not_used_to_relax_ceiling" in src


def test_exact_frozen_compiler_hash_is_required() -> None:
    path = compiler_v2048_path()
    assert path.is_file()
    digest = sha256_file(path)
    assert digest == EXPECTED_COMPILER_SHA256
    assert_compiler_sha256(digest)
    with pytest.raises(InvalidConfigError):
        assert_compiler_sha256("deadbeef" * 8)
    with pytest.raises(InvalidConfigError):
        assert_n8192_cannot_load(FORBIDDEN_COMPILER_N8192_SHA256)
    src = _runner_source()
    assert "assert_compiler_sha256" in src
    assert "NonlinearSharedCompiler" in src
    module_src = inspect.getsource(
        __import__("pom_resa_full.g01_d01f4_ri04_d07_run", fromlist=["run_g01_d01f4_ri04_d07"])
    )
    assert "weights_only=True" in module_src
    n8192 = path.with_name("compiler_V_8192.pt")
    if n8192.is_file():
        n8192_sha = sha256_file(n8192)
        assert n8192_sha == FORBIDDEN_COMPILER_N8192_SHA256
        assert n8192_sha != EXPECTED_COMPILER_SHA256
    assert "n8192_not_loaded" in src


def test_trainable_compiler_parameter_is_hard_failure() -> None:
    class Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))

    dummy = Dummy()
    dummy.w.requires_grad_(True)
    with pytest.raises(InvalidConfigError, match="trainable"):
        assert_compiler_frozen(dummy)
    dummy.w.requires_grad_(False)
    assert_compiler_frozen(dummy)


def test_qwen_and_compiler_zero_trainable_in_runner() -> None:
    src = _runner_source()
    assert "assert_qwen_frozen" in src
    assert "assert_compiler_frozen" in src
    assert "assert_no_compiler_grads" in src
    assert "requires_grad_(False)" in src
    assert "qwen_trainable" in src
    assert "compiler_trainable" in src


def test_empirical_null_is_shuffled_unrelated_real_not_random() -> None:
    src = _runner_source()
    assert "SHUFFLED_REAL" in src or "shuffled" in src
    assert "UNRELATED_REAL" in src or "unrelated" in src
    assert "random_is_diagnostic_not_gate" in src
    assert "m_null_empirical" in src
    assert "empirical_null_from" in src
    assert "random_is_random_compact_e_through_frozen_compiler" in src
    rec = freeze_prospective_gates()
    assert rec["random_is_diagnostic_not_gate"] is True
    assert rec["empirical_null_from"] == ["SHUFFLED_REAL", "UNRELATED_REAL"]


def test_sham_is_state_preserving() -> None:
    src = _runner_source()
    assert "preserves_canonical_e" in src
    assert "true_a.clone()" in src
    assert "sham" in src


def test_no_native_cross_boundary_kv_and_census_ceiling() -> None:
    assert_census_under_ceiling(POM_INHERITED_STATE_CEILING_BYTES)
    assert_census_under_ceiling(131_584)
    with pytest.raises(InvalidConfigError):
        assert_census_under_ceiling(POM_INHERITED_STATE_CEILING_BYTES + 1)
    src = _runner_source()
    assert "no_native_cross_boundary_kv" in src
    assert "m1_not_counted_as_inherited" in src
    assert "qwen_kv_not_counted_as_inherited" in src


def test_historical_artifact_dirs_are_snapshotted() -> None:
    src = _runner_source()
    module_src = inspect.getsource(
        __import__("pom_resa_full.g01_d01f4_ri04_d07_run", fromlist=["run_g01_d01f4_ri04_d07"])
    )
    assert "snapshot_dir_artifacts" in src
    assert "expected_primary" in src
    assert "verify_sealed" in module_src
    assert "historical_artifact_fingerprints" in src


def test_failure_rows_are_retained() -> None:
    src = _runner_source()
    assert "failed_fixtures_cannot_be_removed" in src
    assert "failed_row_ids" in src
    assert "retained_on_teacher_failure" in src
    rec = freeze_prospective_gates()
    assert rec["does_not_create_post_hoc_threshold"] is True


def test_no_rerun_after_holdout_scoring() -> None:
    src = _runner_source()
    assert "no rerun is permitted after holdout scoring" in src
    assert "holdout_scoring_opened.json" in src
    assert "rerun_forbidden_after_scoring" in src


def test_seed_offsets_collision_free() -> None:
    d07_seed(PARTITION_SEED_OFFSET)
    with pytest.raises(InvalidConfigError):
        d07_seed(88_050)
    with pytest.raises(InvalidConfigError):
        d07_seed(61_000)


def test_decision_record_is_031() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-11-RESA-FULL-031"
    assert "DR-2026-09-09-RESA-FULL-030" in INSPECTED_DR_IDS
    assert (repo_root() / DECISION_RECORD_RELPATH).is_file()


def test_classify_paths() -> None:
    kwargs = _pass_kwargs()
    assert classify_primary(**kwargs) == CLASS_A  # type: ignore[arg-type]
    kwargs["specificity_ok"] = False
    assert classify_primary(**kwargs) == CLASS_B  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["compact_ok"] = False
    assert classify_primary(**kwargs) == CLASS_B  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["full_context_ok"] = False
    assert classify_primary(**kwargs) == CLASS_D  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["frozen_reader_ok"] = False
    assert classify_primary(**kwargs) == CLASS_C  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["leakage_or_contamination"] = True
    assert classify_primary(**kwargs) == CLASS_C  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["sham_ok"] = False
    assert classify_primary(**kwargs) == CLASS_C  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["compiler_ok"] = False
    assert classify_primary(**kwargs) == CLASS_C  # type: ignore[arg-type]


def test_next_stage_does_not_run_imitation_or_adopt_reader() -> None:
    nxt = next_stage_for(CLASS_A)
    assert nxt["adopts_early_continuous_memory_tokens_v1"] is False
    assert nxt["does_not_independently_confirm_compact_reader"] is True
    assert nxt["authorizes_later_independent_compact_confirmation"] is True
    assert nxt["authorizes_later_legal_e_imitation_localization"] is False
    assert nxt["does_not_run_imitation_in_this_package"] is True
    assert nxt["authorizes_compiler_retraining"] is False
    assert nxt["authorizes_m_gt1"] is False
    fail = next_stage_for(CLASS_B)
    assert fail["authorizes_later_legal_e_imitation_localization"] is True
    assert fail["does_not_run_imitation_in_this_package"] is True
    assert fail["authorizes_compiler_retraining"] is False


def test_resource_ledger_knows_d07() -> None:
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"


def test_frozen_pins() -> None:
    assert FROZEN_TAU == 0.9629427194595337
    assert FROZEN_EPSILON_SEMANTIC == 0.001
    assert OVERALL_PASS_N == 56
    assert FAMILY_PASS_N == 12
    assert EXPECTED_NORM_CEILING == 1.787191


def test_runner_forbids_redesign_tokens() -> None:
    src = _runner_source()
    assert "Jeong" not in src
    assert "GradMem" not in src
    assert "MemoryTrap" not in src
    assert "behavioral_imitation" not in src
    assert "OBJ0_C320" not in src
    assert "train_frozen_obj0" not in src
    assert "A10" not in src
    assert "does_not_optimize_m1_directly" in src
    assert "does_not_run_a10" in src or "a10_not_run" in src
    assert "m1_not_directly_optimized" in src
    assert "assert_compiler_sha256" in src
    remainder = src.replace("does_not_optimize_m1_directly", "").replace(
        "does_not_train_compiler", ""
    )
    assert "optimize_m1_directly" not in remainder
    _ = FORBIDDEN_RUNNER_TOKENS


def test_compiled_m1_is_regenerated_from_e() -> None:
    src = _runner_source()
    assert "hidden direct-M1 replacement detected" in src
    assert "_compile_m1" in src
    assert "compiled_from_canonical_e" in src
