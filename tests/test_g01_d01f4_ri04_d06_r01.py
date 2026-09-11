"""CPU unit tests for G01-D01F4-RI04-D06-R01.

No 8B model loaded.
"""

from __future__ import annotations

import inspect
import json
import shutil
from pathlib import Path

import pytest

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    LAMBDA_AGNOSTIC,
    LAMBDA_KL,
    LAMBDA_PREF,
    SELECTED_M,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    development_directional_pairs as d05_dev_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    development_directional_pairs as d06_dev_pairs,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    EXPECTED_NORM_CEILING,
    FAMILY_PASS_N,
    FROZEN_OBJ0_STEPS,
    N_DIRECTION_PAIRS,
    N_PER_FAMILY,
    NO_C160_SELECTION,
    NO_DEV_NAMESPACE,
    OVERALL_PASS_N,
    PARTITION_SEED_OFFSET,
    confirm_holdout_probes_for_side,
    confirmation_directional_pairs,
    construction_probes_for_side,
    d06_r01_seed,
    namespaces_are_disjoint,
    partitions_disjoint,
)
from pom_resa_full.g01_d01f4_ri04_d05 import CLASS_D as D05_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06 import CLASS_A as D06_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06_r01 import (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    D05_EVIDENCE_COMMIT,
    D05_PRIMARY_PRESERVED,
    D05_REPORT_COMMIT,
    D06_EVIDENCE_COMMIT,
    D06_PRIMARY_PRESERVED,
    D06_REPORT_COMMIT,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    INTERRUPTED_FILE_SHA256,
    INTERRUPTED_IDENTITIES_SHA256,
    INTERRUPTED_RUN_LOG_SHA256,
    M1_CONSTRUCTION_IN_PROGRESS,
    PARTIAL_CONFIRMATION_EXPOSURE,
    RECOVERY_DATA_INTEGRITY_FAILURE,
    RECOVERY_DECISION_RECORD_ID,
    RECOVERY_DECISION_RECORD_RELPATH,
    RECOVERY_INSPECTED_DR_IDS,
    WORK_PACKAGE,
    assert_compiler_hashed_only,
    assert_exactly_c320,
    assert_m_is_one,
    assert_n8192_cannot_load,
    assert_no_c160_selection,
    assert_norm_ceiling,
    classify_d06_r01_interruption,
    classify_primary,
    compiled_reader_absent_from_source,
    construction_excludes_holdouts,
    d05_dir,
    d06_dir,
    freeze_obj0_c320_registration,
    next_stage_for,
    out_dir,
    prepare_d06_r01_infrastructure_recovery,
    recovery_orchestration_flags,
    verify_d06_r01_frozen_integrity,
)
from pom_resa_full.paths import repo_root
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _pass_kwargs() -> dict[str, bool | None]:
    return {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "full_context_ok": True,
        "confirmation_ok": True,
        "specificity_ok": True,
    }


def test_d05_and_d06_evidence_remain_immutable() -> None:
    assert D05_EVIDENCE_COMMIT == "ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf"
    assert D05_REPORT_COMMIT == "d5e07b45502b7df175da7209e680c83778ce28df"
    assert D06_EVIDENCE_COMMIT == "26046012c070345dac821b5c24869e1925032d43"
    assert D06_REPORT_COMMIT == "0b8444bbea8427f9b3fae850ead1c3b3b8bb5992"
    assert D05_PRIMARY == "M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE"
    assert D06_PRIMARY == "M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE"
    assert D05_PRIMARY_PRESERVED == D05_PRIMARY
    assert D06_PRIMARY_PRESERVED == D06_PRIMARY
    d05 = json.loads((d05_dir() / "scientific_classification.json").read_text(encoding="utf-8"))
    d06 = json.loads((d06_dir() / "scientific_classification.json").read_text(encoding="utf-8"))
    assert d05["primary"] == D05_PRIMARY
    assert d06["primary"] == D06_PRIMARY
    nxt = next_stage_for(CLASS_A)
    assert nxt["does_not_rewrite_d05"] is True
    assert nxt["does_not_rewrite_d06"] is True
    assert nxt["d05_classification_unchanged"] == D05_PRIMARY
    assert nxt["d06_classification_unchanged"] == D06_PRIMARY


def test_confirmation_identities_are_fresh() -> None:
    assert partitions_disjoint() is True
    pairs = confirmation_directional_pairs()
    assert len(pairs) == N_DIRECTION_PAIRS == 64
    d05_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in d05_dev_pairs()}
    d06_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in d06_dev_pairs()}
    r01_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in pairs}
    assert r01_keys.isdisjoint(d05_keys)
    assert r01_keys.isdisjoint(d06_keys)
    d05_ids = {p["pair_id"] for p in d05_dev_pairs()}
    d06_ids = {p["pair_id"] for p in d06_dev_pairs()}
    r01_ids = {p["pair_id"] for p in pairs}
    assert r01_ids.isdisjoint(d05_ids)
    assert r01_ids.isdisjoint(d06_ids)
    families = {p["family"] for p in pairs}
    assert families == {
        "policy_rule",
        "preference_qualifier",
        "factual_relation",
        "instruction_state",
    }
    for name in families:
        assert sum(1 for p in pairs if p["family"] == name) == N_PER_FAMILY == 16


def test_no_dev_or_checkpoint_selection_namespace() -> None:
    assert NO_DEV_NAMESPACE is True
    rec = freeze_obj0_c320_registration()
    assert rec["no_checkpoint_selection"] is True
    assert rec["no_c160_selection"] is True
    assert rec["no_c640"] is True
    assert rec["no_obj1"] is True
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "DEV_HOLDOUT" not in src
    assert "obj0_c160" not in src
    assert "LOCAL_FINAL" not in src
    assert NO_C160_SELECTION is True


def test_exactly_320_steps_are_used() -> None:
    assert FROZEN_OBJ0_STEPS == 320
    rec = freeze_obj0_c320_registration()
    assert rec["steps"] == 320
    assert rec["exactly_320"] is True
    assert_exactly_c320(320)
    with pytest.raises(InvalidConfigError):
        assert_exactly_c320(160)
    with pytest.raises(InvalidConfigError):
        assert_exactly_c320(640)
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import train_frozen_obj0_c320

    src = inspect.getsource(train_frozen_obj0_c320)
    assert "FROZEN_OBJ0_STEPS" in src
    assert "assert_exactly_c320" in src


def test_no_c160_candidate_can_be_selected() -> None:
    assert_no_c160_selection(320)
    with pytest.raises(InvalidConfigError):
        assert_no_c160_selection(160)
    rec = freeze_obj0_c320_registration()
    assert rec["no_c160_selection"] is True
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "selected_checkpoint" not in src
    assert "C160" not in src or "no_c160" in src.lower()


def test_confirm_holdout_never_enters_construction() -> None:
    pair = confirmation_directional_pairs()[0]
    assert construction_excludes_holdouts(pair) is True
    assert namespaces_are_disjoint(pair, side="A") is True
    for side in ("A", "B"):
        for probe in construction_probes_for_side(pair, side=side):
            assert probe["namespace"] in {"STUDY", "CONTEXT_AGNOSTIC"}
            assert probe["namespace"] != "CONFIRM_HOLDOUT"
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import train_frozen_obj0_c320

    src = inspect.getsource(train_frozen_obj0_c320)
    src_run = inspect.getsource(
        __import__(
            "pom_resa_full.g01_d01f4_ri04_d06_r01_run", fromlist=["run_g01_d01f4_ri04_d06_r01"]
        ).run_g01_d01f4_ri04_d06_r01
    )
    assert "CONFIRM_HOLDOUT entered construction" in src_run
    assert "_obj0_step_loss" in src


def test_one_state_services_all_held_out_questions() -> None:
    rec = freeze_obj0_c320_registration()
    assert rec["one_state_per_history"] is True
    pair = confirmation_directional_pairs()[3]
    probes = confirm_holdout_probes_for_side(pair, side="A")
    assert len(probes) == 4
    assert {p["namespace"] for p in probes} == {"CONFIRM_HOLDOUT"}
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "same_state_services_all_holdout" in src
    assert "same_state_as_construction" in src


def test_norm_ceiling_remains_unchanged() -> None:
    assert_norm_ceiling(EXPECTED_NORM_CEILING)
    with pytest.raises(InvalidConfigError):
        assert_norm_ceiling(2.0)
    rec = freeze_obj0_c320_registration()
    assert rec["norm_ceiling"] == EXPECTED_NORM_CEILING == 1.787191


def test_m_remains_one() -> None:
    assert SELECTED_M == 1
    assert_m_is_one(1)
    with pytest.raises(InvalidConfigError):
        assert_m_is_one(2)
    rec = freeze_obj0_c320_registration()
    assert rec["m"] == 1


def test_e_compiled_reader_cannot_execute() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert compiled_reader_absent_from_source(src) is True
    assert "NonlinearSharedCompiler" not in src
    assert "_eval_read(" not in src
    assert "_direct_eopt_value(" not in src


def test_compiler_can_only_be_hashed_for_provenance() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "compiler_hashed_for_provenance_only" in src
    assert "compiler_not_instantiated" in src
    assert "NonlinearSharedCompiler" not in src
    with pytest.raises(InvalidConfigError):
        assert_n8192_cannot_load(FORBIDDEN_COMPILER_N8192_SHA256)
    with pytest.raises(InvalidConfigError):
        assert_compiler_hashed_only("deadbeef")


def test_empirical_null_is_shuffled_unrelated_real_not_random() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "SHUFFLED_REAL" in src or "shuffled" in src
    assert "UNRELATED_REAL" in src or "unrelated" in src
    assert "random_is_diagnostic_not_gate" in src
    assert "m_null_empirical" in src
    assert "empirical_null_from" in src


def test_failed_examples_cannot_be_removed_or_regenerated() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "failed_fixtures_cannot_be_removed" in src
    assert "hashed_before_scoring" in src
    rec = freeze_obj0_c320_registration()
    assert rec["no_construction_tuning"] is True


def test_no_rerun_after_confirmation_scoring() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import run_g01_d01f4_ri04_d06_r01

    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "no rerun is permitted after confirmation scoring" in src
    assert "confirmation_scoring_opened.json" in src
    assert "rerun_forbidden_after_confirmation_scoring" in src


def test_obj0_matches_frozen_d06_weights() -> None:
    rec = freeze_obj0_c320_registration()
    assert rec["lambda_kl"] == LAMBDA_KL == 1.0
    assert rec["lambda_pref"] == LAMBDA_PREF == 0.1
    assert rec["lambda_agnostic"] == LAMBDA_AGNOSTIC == 0.25
    assert rec["learning_rate"] == 0.05
    assert rec["initialization"] == "zeros"
    assert rec["optimizer"] == "adam"


def test_seed_offsets_collision_free() -> None:
    d06_r01_seed(PARTITION_SEED_OFFSET)
    with pytest.raises(InvalidConfigError):
        d06_r01_seed(87_050)
    with pytest.raises(InvalidConfigError):
        d06_r01_seed(61_000)


def test_decision_record_is_028() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-07-RESA-FULL-028"
    assert "DR-2026-09-07-RESA-FULL-027" in INSPECTED_DR_IDS


def test_classify_paths() -> None:
    kwargs = _pass_kwargs()
    assert classify_primary(**kwargs) == CLASS_A  # type: ignore[arg-type]
    kwargs["specificity_ok"] = False
    assert classify_primary(**kwargs) == CLASS_D  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["confirmation_ok"] = False
    assert classify_primary(**kwargs) == CLASS_C  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["full_context_ok"] = False
    assert classify_primary(**kwargs) == CLASS_B  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["frozen_reader_ok"] = False
    assert classify_primary(**kwargs) == CLASS_E  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["leakage_or_contamination"] = True
    assert classify_primary(**kwargs) == CLASS_F  # type: ignore[arg-type]


def test_next_stage_does_not_run_d07_or_adopt_reader() -> None:
    nxt = next_stage_for(CLASS_A)
    assert nxt["adopts_early_continuous_memory_tokens_v1"] is False
    assert nxt["authorizes_d07_compact_e_localization"] is True
    assert nxt["authorizes_compact_e_in_this_package"] is False
    assert nxt["d07_design_only"]["do_not_run_here"] is True
    assert nxt["authorizes_m_gt1"] is False
    assert nxt["authorizes_compiler_training"] is False
    assert nxt["authorizes_61000"] is False
    fail = next_stage_for(CLASS_C)
    assert fail["authorizes_d07_compact_e_localization"] is False


def test_resource_ledger_knows_d06_r01() -> None:
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"


def test_frozen_pins() -> None:
    assert FROZEN_TAU == 0.9629427194595337
    assert FROZEN_EPSILON_SEMANTIC == 0.001
    assert OVERALL_PASS_N == 56
    assert FAMILY_PASS_N == 12


def test_uses_frozen_d06_obj0_loss() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import train_frozen_obj0_c320
    from pom_resa_full.g01_d01f4_ri04_d06_run import _obj0_step_loss

    src = inspect.getsource(train_frozen_obj0_c320)
    assert "_obj0_step_loss" in src
    assert "nll_c - nll_i" in inspect.getsource(_obj0_step_loss)


def _copy_interrupted_artifacts(dst: Path) -> None:
    src = out_dir()
    dst.mkdir(parents=True, exist_ok=True)
    for name in (
        "registration.json",
        "confirmation_fixture_manifest.json",
        "confirmation_partition_hashes.json",
        "frozen_obj0_c320_registration.json",
        "full_context_confirmation.csv",
        "full_context_confirmation_gates.json",
        "interrupted_run.log",
        "run.log",
        "provenance.json",
    ):
        src_path = src / name
        if src_path.is_file():
            shutil.copy2(src_path, dst / name)


def test_recovery_classifies_m1_construction_in_progress() -> None:
    classification = classify_d06_r01_interruption(out_dir())
    assert classification["interruption_class"] == M1_CONSTRUCTION_IN_PROGRESS
    assert classification["confirm_holdout_opened"] is False
    assert classification["confirmation_exposure"] is False
    assert classification["task4_reached"] is False


def test_recovery_frozen_data_integrity_matches_pins() -> None:
    integrity = verify_d06_r01_frozen_integrity(out_dir())
    assert integrity["ok"] is True
    assert integrity["identities_sha256"] == INTERRUPTED_IDENTITIES_SHA256
    assert integrity["instruction_state_15_retained"] is True
    assert (
        integrity["file_sha256"]["registration.json"]
        == INTERRUPTED_FILE_SHA256["registration.json"]
    )
    assert (
        integrity["file_sha256"]["confirmation_fixture_manifest.json"]
        == INTERRUPTED_FILE_SHA256["confirmation_fixture_manifest.json"]
    )


def test_recovery_mode_loads_frozen_manifest_skips_teacher_restarts_from_zero(
    tmp_path: Path,
) -> None:
    dest = tmp_path / "art"
    _copy_interrupted_artifacts(dest)
    from pom_resa_full.g01_d01f4_ri04_d06_r01_run import (
        run_g01_d01f4_ri04_d06_r01,
        train_frozen_obj0_c320,
    )

    plan = prepare_d06_r01_infrastructure_recovery(dest)
    flags = recovery_orchestration_flags()
    assert plan["load_frozen_fixture_manifest"] is True
    assert plan["skip_completed_teacher_scoring"] is True
    assert plan["reconstruct_every_m1_state_from_zero"] is True
    assert plan["confirm_holdout_access_during_construction"] is False
    assert flags["confirm_holdout_access_during_construction"] is False
    assert plan["classification"]["interruption_class"] == M1_CONSTRUCTION_IN_PROGRESS
    assert (dest / "interrupted_run.log").is_file()
    assert plan["interrupted_run_log_sha256"] == INTERRUPTED_RUN_LOG_SHA256
    manifest = json.loads((dest / "confirmation_fixture_manifest.json").read_text(encoding="utf-8"))
    assert manifest["identities_sha256"] == INTERRUPTED_IDENTITIES_SHA256
    src = inspect.getsource(run_g01_d01f4_ri04_d06_r01)
    assert "load the exact frozen fixture manifest" in src
    assert "skip completed teacher scoring" in src
    assert "reconstruct every M1 state from zero" in src
    assert "open CONFIRM_HOLDOUT only after all construction completes" in src
    train_src = inspect.getsource(train_frozen_obj0_c320)
    assert "confirm_holdout_probes_for_side" not in train_src
    assert "restarted_from_zero" in train_src
    assert "FROZEN_OBJ0_STEPS" in train_src


def test_recovery_stops_on_confirmation_exposure(tmp_path: Path) -> None:
    dest = tmp_path / "art"
    _copy_interrupted_artifacts(dest)
    (dest / "confirmation_results.csv").write_text("pair_id,ok\n", encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=PARTIAL_CONFIRMATION_EXPOSURE):
        classify_d06_r01_interruption(dest)


def test_recovery_stops_on_integrity_failure(tmp_path: Path) -> None:
    dest = tmp_path / "art"
    _copy_interrupted_artifacts(dest)
    (dest / "confirmation_fixture_manifest.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=RECOVERY_DATA_INTEGRITY_FAILURE):
        verify_d06_r01_frozen_integrity(dest)


def test_recovery_decision_record_is_029() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-07-RESA-FULL-028"
    assert RECOVERY_DECISION_RECORD_ID == "DR-2026-09-08-RESA-FULL-029"
    assert DECISION_RECORD_ID in RECOVERY_INSPECTED_DR_IDS
    assert (repo_root() / RECOVERY_DECISION_RECORD_RELPATH).is_file()
