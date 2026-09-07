"""CPU unit tests for G01-D01F4-RI04-D06.

No 8B model loaded.
"""

from __future__ import annotations

import inspect
import json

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
    EXPECTED_NORM_CEILING,
    LAMBDA_DELTA,
    MAX_OBJ0_STEPS,
    N_DIRECTION_PAIRS,
    N_PER_FAMILY,
    OBJ0_C1_STEPS,
    OBJ0_C2_STEPS,
    OBJ0_C3_STEPS,
    OBJ1_STEPS,
    PARTITION_SEED_OFFSET,
    construction_probes_for_side,
    d06_seed,
    development_directional_pairs,
    local_final_probes_for_side,
    namespaces_are_disjoint,
    partitions_disjoint,
)
from pom_resa_full.g01_d01f4_ri04_d05 import CLASS_D as D05_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06 import (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
    D05_EVIDENCE_COMMIT,
    D05_PRIMARY_PRESERVED,
    D05_REPORT_COMMIT,
    DECISION_RECORD_ID,
    INSPECTED_DR_IDS,
    WORK_PACKAGE,
    assert_m_is_one,
    assert_n8192_cannot_load,
    assert_no_checkpoint_beyond_640,
    assert_norm_ceiling,
    audit_d05_loss,
    c2_authorized,
    c3_authorized,
    classify_primary,
    compiled_reader_absent_from_source,
    construction_excludes_holdouts,
    d05_dir,
    freeze_obj0_registration,
    freeze_obj1_registration,
    localize_failed_obj0,
    next_stage_for,
    obj1_authorized_from_c2_plateau,
)
from pom_resa_full.g01_d01f4_ri04_d06_run import continue_obj0, train_obj1
from pom_resa_full.telemetry.resource_ledger import STAGE_BY_WORK_PACKAGE


def _pass_kwargs() -> dict[str, bool | None]:
    return {
        "frozen_reader_ok": True,
        "leakage_or_contamination": False,
        "full_context_ok": True,
        "obj0_selected": True,
        "obj1_redundant": False,
        "obj1_ran": False,
        "obj1_ok": None,
        "budget_insufficient": None,
        "not_localized": None,
        "local_final_ok": True,
    }


def test_d05_evidence_and_classification_remain_immutable() -> None:
    assert D05_EVIDENCE_COMMIT == "ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf"
    assert D05_REPORT_COMMIT == "d5e07b45502b7df175da7209e680c83778ce28df"
    assert D05_PRIMARY == "M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE"
    assert D05_PRIMARY_PRESERVED == D05_PRIMARY
    payload = json.loads((d05_dir() / "scientific_classification.json").read_text(encoding="utf-8"))
    assert payload["primary"] == D05_PRIMARY
    nxt = next_stage_for(CLASS_A)
    assert nxt["does_not_rewrite_d05"] is True
    assert nxt["does_not_rescore_d05_as_pass"] is True
    assert nxt["d05_classification_unchanged"] == D05_PRIMARY


def test_d06_identities_disjoint_from_prior_semantic_sets() -> None:
    assert partitions_disjoint() is True
    d06 = development_directional_pairs()
    assert len(d06) == N_DIRECTION_PAIRS
    d05_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in d05_dev_pairs()}
    d06_keys = {(p["q_final"], p["target_a"], p["target_b"]) for p in d06}
    assert d05_keys.isdisjoint(d06_keys)
    d05_ids = {p["pair_id"] for p in d05_dev_pairs()}
    d06_ids = {p["pair_id"] for p in d06}
    assert d05_ids.isdisjoint(d06_ids)
    families = {p["family"] for p in d06}
    assert families == {
        "policy_rule",
        "preference_qualifier",
        "factual_relation",
        "instruction_state",
    }
    for name in families:
        assert sum(1 for p in d06 if p["family"] == name) == N_PER_FAMILY


def test_one_state_used_across_study_dev_local_final() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

    src = inspect.getsource(run_g01_d01f4_ri04_d06)
    assert "same_state_as_dev" in src
    assert "one_state_per_history" in src.lower() or "ONE_STATE_PER_HISTORY" in src
    rec = freeze_obj0_registration()
    assert rec["one_state_per_history"] is True


def test_dev_and_local_final_never_enter_optimization() -> None:
    pair = development_directional_pairs()[2]
    assert construction_excludes_holdouts(pair) is True
    assert namespaces_are_disjoint(pair, side="A") is True
    for side in ("A", "B"):
        for probe in construction_probes_for_side(pair, side=side):
            assert probe["namespace"] in {"STUDY", "CONTEXT_AGNOSTIC"}
        from pom_resa_full.g01_d01f4_ri04_d06_run import _obj0_step_loss, _obj1_step_loss

        src = (
            inspect.getsource(continue_obj0)
            + inspect.getsource(train_obj1)
            + inspect.getsource(_obj0_step_loss)
            + inspect.getsource(_obj1_step_loss)
        )
    assert "DEV_HOLDOUT" in src
    assert "holdout probe entered" in src


def test_local_final_cannot_affect_checkpoint_or_objective_selection() -> None:
    rec = freeze_obj0_registration()
    assert rec["local_final_excluded_from_selection"] is True
    assert rec["dev_and_local_final_excluded_from_optimization"] is True
    from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

    src = inspect.getsource(run_g01_d01f4_ri04_d06)
    assert src.index("selected =") < src.index("TASK 9: LOCAL_FINAL_HOLDOUT")
    assert "local_final_did_not_select" in src


def test_obj0_ladder_is_cumulative_not_restarted() -> None:
    rec = freeze_obj0_registration()
    assert rec["cumulative"] is True
    assert rec["restart_from_zero_between_checkpoints"] is False
    src = inspect.getsource(continue_obj0)
    assert "torch.zeros" not in src
    assert "start_step" in src
    from pom_resa_full.g01_d01f4_ri04_d06_run import _init_m1

    assert "torch.zeros" in inspect.getsource(_init_m1)
    assert "restarted_from_zero" in src


def test_c3_cannot_open_unless_registered_c2_condition() -> None:
    blocked = c3_authorized(
        c2_gate_ok=True,
        c1_movement_frac=0.5,
        c2_movement_frac=0.5,
        c1_mean_study_kl=1.0,
        c2_mean_study_kl=0.5,
    )
    assert blocked["allowed"] is False
    plateau = c3_authorized(
        c2_gate_ok=False,
        c1_movement_frac=0.50,
        c2_movement_frac=0.50,
        c1_mean_study_kl=1.0,
        c2_mean_study_kl=0.95,
    )
    assert plateau["allowed"] is False
    assert plateau["reason"] == "obj0_development_plateau_at_c2"
    by_dev = c3_authorized(
        c2_gate_ok=False,
        c1_movement_frac=0.50,
        c2_movement_frac=0.53125,
        c1_mean_study_kl=1.0,
        c2_mean_study_kl=0.99,
    )
    assert by_dev["allowed"] is True
    by_kl = c3_authorized(
        c2_gate_ok=False,
        c1_movement_frac=0.50,
        c2_movement_frac=0.50,
        c1_mean_study_kl=1.0,
        c2_mean_study_kl=0.89,
    )
    assert by_kl["allowed"] is True


def test_obj1_cannot_open_unless_registered_plateau() -> None:
    c3_open = c3_authorized(
        c2_gate_ok=False,
        c1_movement_frac=0.50,
        c2_movement_frac=0.53125,
        c1_mean_study_kl=1.0,
        c2_mean_study_kl=0.99,
    )
    blocked = obj1_authorized_from_c2_plateau(c3_decision=c3_open)
    assert blocked["allowed"] is False
    plateau = c3_authorized(
        c2_gate_ok=False,
        c1_movement_frac=0.50,
        c2_movement_frac=0.50,
        c1_mean_study_kl=1.0,
        c2_mean_study_kl=0.95,
    )
    allowed = obj1_authorized_from_c2_plateau(c3_decision=plateau)
    assert allowed["allowed"] is True
    loc = localize_failed_obj0(
        study_pref_agree=0.96,
        c2_mean_study_kl=0.4,
        c3_mean_study_kl=0.39,
        c3_gate_ok=False,
        c2_movement_frac=0.75,
        c3_movement_frac=0.75,
    )
    assert loc["pattern"] == "GENERALIZATION_PLATEAU"
    assert loc["open_obj1"] is True


def test_obj1_delta_supervision_uses_study_only() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_run import _obj1_step_loss

    src = inspect.getsource(train_obj1) + inspect.getsource(_obj1_step_loss)
    assert "CONTEXT_AGNOSTIC" in src
    assert "holdout probe entered OBJ1" in src
    assert "lambda_delta" in src.lower() or "LAMBDA_DELTA" in src
    rec = freeze_obj1_registration(authorized=True, reason="test")
    assert rec["delta_supervision_study_only"] is True
    assert rec["dev_answers_inaccessible"] is True


def test_no_memory_baseline_is_detached_static() -> None:
    audit = audit_d05_loss()
    assert audit["no_memory_baseline_enters_training"] is False
    assert audit["no_memory_baseline_detached_static"] is True
    from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

    src = inspect.getsource(run_g01_d01f4_ri04_d06)
    assert "margins_detached" in src
    assert "margin_n" in src


def test_obj1_lambda_delta_fixed_to_1() -> None:
    assert LAMBDA_DELTA == 1.0
    rec = freeze_obj1_registration(authorized=True, reason="test")
    assert rec["lambda_delta"] == 1.0
    assert rec["lambda_delta_fixed"] is True
    assert rec["no_hyperparameter_sweep"] is True
    assert rec["fixed_budget_steps"] == OBJ1_STEPS == 320


def test_no_checkpoint_beyond_640() -> None:
    assert MAX_OBJ0_STEPS == 640
    assert OBJ0_C1_STEPS == 160
    assert OBJ0_C2_STEPS == 320
    assert OBJ0_C3_STEPS == 640
    with pytest.raises(InvalidConfigError):
        assert_no_checkpoint_beyond_640(641)
    assert_no_checkpoint_beyond_640(640)
    c1 = c2_authorized(c1_gate_ok=True)
    assert c1["allowed"] is False


def test_m_remains_exactly_one() -> None:
    assert SELECTED_M == 1
    assert_m_is_one(1)
    with pytest.raises(InvalidConfigError):
        assert_m_is_one(2)
    rec = freeze_obj0_registration()
    assert rec["m"] == 1


def test_norm_ceiling_cannot_change() -> None:
    assert_norm_ceiling(EXPECTED_NORM_CEILING)
    with pytest.raises(InvalidConfigError):
        assert_norm_ceiling(2.0)
    rec = freeze_obj0_registration()
    assert rec["norm_ceiling"] == EXPECTED_NORM_CEILING


def test_e_compiled_reader_cannot_execute_in_d06() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

    src = inspect.getsource(run_g01_d01f4_ri04_d06)
    assert compiled_reader_absent_from_source(src) is True
    assert "NonlinearSharedCompiler" not in src
    assert "_eval_read(" not in src
    assert "_direct_eopt_value(" not in src


def test_n8192_compiler_cannot_load() -> None:
    with pytest.raises(InvalidConfigError):
        assert_n8192_cannot_load(FORBIDDEN_COMPILER_N8192_SHA256)


def test_historical_d05_final_never_opened() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

    src = inspect.getsource(run_g01_d01f4_ri04_d06)
    assert "qualification_directional_pairs" not in src
    assert "final_holdout_probes_for_side(" not in src
    pair = development_directional_pairs()[0]
    lf = local_final_probes_for_side(pair, side="A")
    assert all(p["namespace"] == "LOCAL_FINAL_HOLDOUT" for p in lf)
    assert "does_not_open_d05_final_holdout" in inspect.getsource(run_g01_d01f4_ri04_d06)


def test_empirical_null_uses_shuffled_and_unrelated_not_random_alone() -> None:
    from pom_resa_full.g01_d01f4_ri04_d06_run import run_g01_d01f4_ri04_d06

    src = inspect.getsource(run_g01_d01f4_ri04_d06)
    assert "SHUFFLED_REAL" in src or "shuffled" in src
    assert "UNRELATED_REAL" in src or "unrelated" in src
    assert "random_is_diagnostic_not_gate" in src
    assert "m_null_empirical" in src


def test_obj0_matches_d05_loss_weights() -> None:
    rec = freeze_obj0_registration()
    assert rec["lambda_kl"] == LAMBDA_KL == 1.0
    assert rec["lambda_pref"] == LAMBDA_PREF == 0.1
    assert rec["lambda_agnostic"] == LAMBDA_AGNOSTIC == 0.25
    audit = audit_d05_loss()
    assert audit["obj1_mathematically_identical_to_d05_preference"] is False
    assert audit["preference_loss_weight"] == 0.1
    assert audit["forward_kl_method"] == "full_vocabulary_token_level_kl"


def test_seed_offsets_collision_free() -> None:
    d06_seed(PARTITION_SEED_OFFSET, local_final=False)
    with pytest.raises(InvalidConfigError):
        d06_seed(86_050, local_final=False)
    with pytest.raises(InvalidConfigError):
        d06_seed(61_000, local_final=False)


def test_decision_record_is_027() -> None:
    assert DECISION_RECORD_ID == "DR-2026-09-07-RESA-FULL-027"
    assert "DR-2026-09-05-RESA-FULL-026" in INSPECTED_DR_IDS


def test_classify_paths() -> None:
    kwargs = _pass_kwargs()
    assert classify_primary(**kwargs) == CLASS_A  # type: ignore[arg-type]
    kwargs["local_final_ok"] = False
    assert classify_primary(**kwargs) == CLASS_G  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["full_context_ok"] = False
    assert classify_primary(**kwargs) == CLASS_B  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["frozen_reader_ok"] = False
    assert classify_primary(**kwargs) == CLASS_I  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["leakage_or_contamination"] = True
    assert classify_primary(**kwargs) == CLASS_H  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["obj0_selected"] = False
    kwargs["obj1_redundant"] = True
    assert classify_primary(**kwargs) == CLASS_E  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["obj0_selected"] = False
    kwargs["budget_insufficient"] = True
    assert classify_primary(**kwargs) == CLASS_C  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["obj0_selected"] = False
    kwargs["not_localized"] = True
    assert classify_primary(**kwargs) == CLASS_D  # type: ignore[arg-type]
    kwargs = _pass_kwargs()
    kwargs["obj0_selected"] = False
    kwargs["obj1_ran"] = True
    kwargs["obj1_ok"] = False
    assert classify_primary(**kwargs) == CLASS_F  # type: ignore[arg-type]


def test_resource_ledger_knows_d06() -> None:
    assert STAGE_BY_WORK_PACKAGE[WORK_PACKAGE] == "E"


def test_frozen_pins() -> None:
    assert FROZEN_TAU == 0.9629427194595337
    assert FROZEN_EPSILON_SEMANTIC == 0.001
    nxt = next_stage_for(CLASS_A)
    assert nxt["authorizes_independent_d06_r01_confirmation"] is True
    assert nxt["authorizes_compact_e_localization"] is False
    assert nxt["authorizes_history_to_e_semantic_writer"] is False
    assert nxt["authorizes_m_gt1_in_d06"] is False
