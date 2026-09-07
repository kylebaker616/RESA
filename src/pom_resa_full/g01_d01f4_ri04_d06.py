"""G01-D01F4-RI04-D06: direct M=1 semantic construction localization.

Convergence ladder, generalization diagnostics, one memory-delta challenger.

Does not rewrite D05. D05 remains M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE.

Does not optimize canonical E, run compact-E, train a compiler, load n=8192,
increase M, change the norm ceiling, persist M=1 tokens, train a writer,
implement Jeong/M.6 or GradMem, train governance, score MemoryTrap, open
61000, or implement F12.
"""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

from pom_resa_full.backbone.early_continuous_memory import READER_NAME
from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_MODEL_ID,
    QWEN3_8B_REVISION,
    QWEN3_8B_TOKENIZER_REVISION,
    pin_payload,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    EXPECTED_COMPILER_SHA256 as D05_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    FROZEN_TAU as D05_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    C3_DEV_IMPROVEMENT_MIN,
    C3_STUDY_KL_RELATIVE_DROP_MIN,
    DONOR_DIRECTION_PASS_FRAC,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_NORM_CEILING,
    FAMILY_DIRECTION_PASS_FRAC,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    LAMBDA_AGNOSTIC,
    LAMBDA_DELTA,
    LAMBDA_KL,
    LAMBDA_PREF,
    MAX_OBJ0_STEPS,
    N_AGNOSTIC_PROBES,
    N_CONSTRUCTION_PROBES,
    N_DEV_HOLDOUT_PROBES,
    N_DIRECTION_PAIRS,
    N_LOCAL_FINAL_HOLDOUT_PROBES,
    N_STUDY_PROBES,
    OBJ0_C1_STEPS,
    OBJ0_C2_STEPS,
    OBJ0_C3_STEPS,
    OBJ1_STEPS,
    ONE_STATE_PER_HISTORY,
    PROBES_PER_STEP,
    SELECTED_M,
    SELF_STUDY_INIT,
    SELF_STUDY_LR,
    STUDY_PREF_AGREE_MIN,
    TEACHER_KL_METHOD,
    construction_probes_for_side,
    partitions_disjoint,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import directional_gate
from pom_resa_full.g01_d01f4_ri04_d05 import (
    CLASS_D as D05_PRIMARY,
)
from pom_resa_full.g01_d01f4_ri04_d05 import (
    DIR_NAME as D05_DIR_NAME,
)
from pom_resa_full.g01_d01f4_ri04_d05 import (
    WORK_PACKAGE as D05_WORK_PACKAGE,
)
from pom_resa_full.g01_d01f4_ri04_d05 import (
    directional_family_ok,
    full_context_gate,
    full_context_pair_ok,
    identities_hash,
    paired_permutation_p,
    sha256_text,
    skip_row,
)
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI04-D06"
DIR_NAME = "G01_D01F4_RI04_D06_Direct_M1_Semantic_Construction_Localization"

CLASS_A = "M1_CONSTRUCTION_DEVELOPMENT_CANDIDATE"
CLASS_B = "D06_FULL_CONTEXT_REGRESSION_FAILURE"
CLASS_C = "M1_OPTIMIZATION_BUDGET_INSUFFICIENT"
CLASS_D = "M1_CONSTRUCTION_FAILURE_NOT_LOCALIZED"
CLASS_E = "M1_OBJECTIVE_CHALLENGER_REDUNDANT"
CLASS_F = "M1_DELTA_DISTILLATION_NOT_QUALIFIED"
CLASS_G = "M1_CONSTRUCTION_LOCAL_FINAL_FAILURE"
CLASS_H = "INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION"
CLASS_I = "FROZEN_ARCHITECTURE_PROVENANCE_MISMATCH"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
    CLASS_G,
    CLASS_H,
    CLASS_I,
)

D05_EVIDENCE_COMMIT = "ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf"
D05_REPORT_COMMIT = "d5e07b45502b7df175da7209e680c83778ce28df"
D05_REPORT_SUBJECT = "docs(G01-D01F4-RI04-D05): record semantic state construction qualification"
D05_PRIMARY_PRESERVED = D05_PRIMARY

DECISION_RECORD_ID = "DR-2026-09-07-RESA-FULL-027"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-07-RESA-FULL-027_Direct_M1_Semantic_Construction_Localization.md"
)
INSPECTED_DR_IDS: tuple[str, ...] = (
    "DR-2026-09-03-RESA-FULL-014",
    "DR-2026-09-03-RESA-FULL-015",
    "DR-2026-09-03-RESA-FULL-016",
    "DR-2026-09-03-RESA-FULL-017",
    "DR-2026-09-03-RESA-FULL-018",
    "DR-2026-09-03-RESA-FULL-019",
    "DR-2026-09-03-RESA-FULL-020",
    "DR-2026-09-04-RESA-FULL-021",
    "DR-2026-09-04-RESA-FULL-022",
    "DR-2026-09-04-RESA-FULL-023",
    "DR-2026-09-05-RESA-FULL-024",
    "DR-2026-09-05-RESA-FULL-025",
    "DR-2026-09-05-RESA-FULL-026",
)

D05_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "summary.json",
    "provenance.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "provenance.json",
    "d05_loss_audit.json",
    "d06_fixture_manifest.json",
    "d06_partition_hashes.json",
    "full_context_regression.csv",
    "full_context_regression_gates.json",
    "obj0_registration.json",
    "obj0_c160.csv",
    "obj0_c160_summary.json",
    "obj0_c320.csv",
    "obj0_c320_summary.json",
    "obj0_c640.csv",
    "obj0_c640_summary.json",
    "convergence_diagnostics.json",
    "study_vs_dev_generalization.json",
    "ab_asymmetry_analysis.json",
    "token_geometry_diagnostics.json",
    "obj1_registration.json",
    "obj1_c320.csv",
    "obj1_c320_summary.json",
    "selected_construction_procedure.json",
    "local_final_results.csv",
    "local_final_gates.json",
    "empirical_control_diagnostics.csv",
    "empirical_control_permutation_test.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)

FORBIDDEN_RUNNER_TOKENS: tuple[str, ...] = (
    "NonlinearSharedCompiler",
    "compiler_V_8192",
    "_eval_read(",
    "_direct_eopt_value(",
    "optimize_canonical_e",
    "Jeong",
    "GradMem",
    "MemoryTrap",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def d05_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D05_DIR_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; D06 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("D06 is sealed to M=1")
    if float(FROZEN_EPSILON_SEMANTIC) != 0.001:
        raise InvalidConfigError("epsilon_semantic drifted")
    if float(FROZEN_TAU) != float(D05_FROZEN_TAU):
        raise InvalidConfigError("D06 tau pin drifted from D05")
    if EXPECTED_COMPILER_SHA256 != D05_EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D06 compiler pin drifted from D05")


def assert_norm_ceiling(observed: float) -> None:
    if abs(float(observed) - float(EXPECTED_NORM_CEILING)) > 1.0e-5:
        raise InvalidConfigError(
            f"norm ceiling drifted: expected {EXPECTED_NORM_CEILING}, found {observed}"
        )


def assert_m_is_one(n_tokens: int) -> None:
    if int(n_tokens) != 1:
        raise InvalidConfigError(f"D06 is sealed to M=1, found M={n_tokens}")


def assert_no_checkpoint_beyond_640(steps: int) -> None:
    if int(steps) > int(MAX_OBJ0_STEPS):
        raise InvalidConfigError("no D06 checkpoint beyond 640 is authorized")


def assert_n8192_cannot_load(observed_sha256: str) -> None:
    if observed_sha256 == FORBIDDEN_COMPILER_N8192_SHA256:
        raise InvalidConfigError("D03 n=8192 development compiler must not be used")


def assert_compiler_sha256_unloaded(observed: str) -> None:
    assert_n8192_cannot_load(observed)
    if observed != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError(
            f"frozen compiler SHA-256 drifted: expected {EXPECTED_COMPILER_SHA256}, "
            f"found {observed}"
        )


def d05_direct_m1_source_sha256() -> str:
    from pom_resa_full.g01_d01f4_ri04_d05_run import optimize_self_study_state

    return sha256_text(inspect.getsource(optimize_self_study_state))


def audit_d05_loss() -> dict[str, Any]:
    from pom_resa_full.g01_d01f4_ri04_d05_run import optimize_self_study_state

    source = inspect.getsource(optimize_self_study_state)
    preference_is_nll_gap = "nll_c - nll_i" in source
    delta_absent = "smooth_l1" not in source.lower() and "SmoothL1" not in source
    identical_to_delta = False
    return {
        "registered_before_d06_outcomes": True,
        "d05_optimize_self_study_state_sha256": d05_direct_m1_source_sha256(),
        "forward_kl_definition": (
            "token-level full-vocabulary forward KL: mean_t [p_T(t) * (log p_T(t) - log p_S(t))]"
        ),
        "forward_kl_method": TEACHER_KL_METHOD,
        "study_preference_loss_definition": (
            "sequence-level teacher-forced NLL gap on STUDY probes only: "
            "NLL(compat) - NLL(incompat)"
        ),
        "preference_loss_weight": LAMBDA_PREF,
        "context_agnostic_loss_definition": (
            "forward KL only on CONTEXT_AGNOSTIC probes; no preference term"
        ),
        "context_agnostic_weight": LAMBDA_AGNOSTIC,
        "lambda_kl": LAMBDA_KL,
        "a_b_supervision_symmetric": True,
        "a_b_independent_histories": True,
        "kl_token_level": True,
        "preference_sequence_level": True,
        "loss_is_mixed_token_and_sequence": True,
        "no_memory_baseline_enters_training": False,
        "no_memory_baseline_detached_static": True,
        "optimizer_type": "adam",
        "optimizer_lr": SELF_STUDY_LR,
        "optimizer_init": SELF_STUDY_INIT,
        "d05_b1_b2_optimizer_state": "restart_from_zero_independent_runs",
        "d06_obj0_optimizer_state": "cumulative_continue_same_token_and_adam_state",
        "preference_uses_nll_gap": preference_is_nll_gap,
        "d05_source_has_no_smooth_l1_delta": delta_absent,
        "obj1_delta_definition": (
            "SmoothL1(delta_S, delta_T) with delta = (margin_state - margin_N); "
            "margin = NLL(incompat) - NLL(compat)"
        ),
        "obj1_mathematically_identical_to_d05_preference": identical_to_delta,
        "identity_reason": (
            "D05 preference maximizes student margin without a no-memory baseline "
            "and without regressing onto the teacher memory-induced delta. OBJ1 "
            "SmoothL1-matches teacher delta_T = margin_T - margin_N. Not identical."
        ),
        "n_study_probes": N_STUDY_PROBES,
        "n_agnostic_probes": N_AGNOSTIC_PROBES,
        "n_construction_probes": N_CONSTRUCTION_PROBES,
        "probes_per_step": PROBES_PER_STEP,
    }


def freeze_obj0_registration() -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "objective": "OBJ0_EXACT_D05_SELF_STUDY",
        "changes_from_d05": "cumulative_optimization_duration_only",
        "n_study_probes": N_STUDY_PROBES,
        "n_agnostic_probes": N_AGNOSTIC_PROBES,
        "n_dev_holdout_probes": N_DEV_HOLDOUT_PROBES,
        "n_local_final_holdout_probes": N_LOCAL_FINAL_HOLDOUT_PROBES,
        "lambda_kl": LAMBDA_KL,
        "lambda_pref": LAMBDA_PREF,
        "lambda_agnostic": LAMBDA_AGNOSTIC,
        "optimizer": "adam",
        "learning_rate": SELF_STUDY_LR,
        "initialization": SELF_STUDY_INIT,
        "norm_ceiling": EXPECTED_NORM_CEILING,
        "m": SELECTED_M,
        "cumulative": True,
        "restart_from_zero_between_checkpoints": False,
        "c1_steps": OBJ0_C1_STEPS,
        "c2_steps": OBJ0_C2_STEPS,
        "c3_steps": OBJ0_C3_STEPS,
        "max_steps": MAX_OBJ0_STEPS,
        "dev_and_local_final_excluded_from_optimization": True,
        "local_final_excluded_from_selection": True,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
    }


def freeze_obj1_registration(*, authorized: bool, reason: str) -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "objective": "OBJ1_MEMORY_DELTA_DISTILLATION",
        "authorized": bool(authorized),
        "reason": reason,
        "lambda_delta": LAMBDA_DELTA,
        "lambda_delta_fixed": True,
        "retains_d05_forward_kl": True,
        "retains_d05_context_agnostic": True,
        "retains_d05_preference_unless_identical": True,
        "fresh_zero_initialization": True,
        "fixed_budget_steps": OBJ1_STEPS,
        "no_ladder": True,
        "no_hyperparameter_sweep": True,
        "delta_supervision_study_only": True,
        "dev_answers_inaccessible": True,
        "local_final_answers_inaccessible": True,
        "m": SELECTED_M,
        "norm_ceiling": EXPECTED_NORM_CEILING,
    }


def practical_dev_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inherited = directional_gate(rows, epsilon_semantic=FROZEN_EPSILON_SEMANTIC)
    family = directional_family_ok(rows)
    n = len(rows)
    n_ok = sum(1 for r in rows if r.get("movement_ok"))
    frac = float(inherited["movement_frac"])
    overall_ok = frac >= float(DONOR_DIRECTION_PASS_FRAC)
    family_ok = bool(family["ok"])
    return {
        **inherited,
        "family": family,
        "n": n,
        "n_movement_ok": n_ok,
        "movement_frac": frac,
        "pass_frac_min": DONOR_DIRECTION_PASS_FRAC,
        "overall_requires_n": 28,
        "family_requires_n": 6,
        "family_frac_min": FAMILY_DIRECTION_PASS_FRAC,
        "overall_ok": overall_ok,
        "family_ok": family_ok,
        "ok": bool(overall_ok and family_ok),
        "random_is_diagnostic_not_gate": True,
    }


def relative_drop(previous: float, current: float) -> float:
    prev = float(previous)
    if prev <= 0.0:
        return 0.0
    return (prev - float(current)) / prev


def c2_authorized(*, c1_gate_ok: bool) -> dict[str, Any]:
    allowed = not bool(c1_gate_ok)
    return {
        "allowed": allowed,
        "reason": "c1_failed_practical_dev_gate" if allowed else "c1_passed_skip_c2_c3",
        "registered_before_outcomes": True,
    }


def c3_authorized(
    *,
    c2_gate_ok: bool,
    c1_movement_frac: float,
    c2_movement_frac: float,
    c1_mean_study_kl: float,
    c2_mean_study_kl: float,
) -> dict[str, Any]:
    if c2_gate_ok:
        return {
            "allowed": False,
            "reason": "c2_passed_skip_c3",
            "dev_improved": False,
            "study_kl_dropped": False,
            "registered_before_outcomes": True,
        }
    dev_delta = float(c2_movement_frac) - float(c1_movement_frac)
    dev_improved = dev_delta >= float(C3_DEV_IMPROVEMENT_MIN)
    kl_drop = relative_drop(c1_mean_study_kl, c2_mean_study_kl)
    study_kl_dropped = kl_drop >= float(C3_STUDY_KL_RELATIVE_DROP_MIN)
    allowed = bool(dev_improved or study_kl_dropped)
    reason = "c2_improved_dev_or_study_kl" if allowed else "obj0_development_plateau_at_c2"
    return {
        "allowed": allowed,
        "reason": reason,
        "dev_delta": dev_delta,
        "dev_improvement_min": C3_DEV_IMPROVEMENT_MIN,
        "dev_improved": dev_improved,
        "study_kl_relative_drop": kl_drop,
        "study_kl_drop_min": C3_STUDY_KL_RELATIVE_DROP_MIN,
        "study_kl_dropped": study_kl_dropped,
        "registered_before_outcomes": True,
    }


def obj1_authorized_from_c2_plateau(*, c3_decision: dict[str, Any]) -> dict[str, Any]:
    plateau = (not bool(c3_decision.get("allowed"))) and str(c3_decision.get("reason")) == (
        "obj0_development_plateau_at_c2"
    )
    return {
        "allowed": plateau,
        "reason": "c2_plateau" if plateau else "c3_authorized_or_passed",
        "registered_before_outcomes": True,
    }


def localize_failed_obj0(
    *,
    study_pref_agree: float,
    c2_mean_study_kl: float,
    c3_mean_study_kl: float,
    c3_gate_ok: bool,
    c2_movement_frac: float,
    c3_movement_frac: float,
) -> dict[str, Any]:
    if c3_gate_ok:
        return {"pattern": "C3_PASSED", "open_obj1": False, "stop_class": None}
    kl_drop = relative_drop(c2_mean_study_kl, c3_mean_study_kl)
    study_improving = kl_drop >= float(C3_STUDY_KL_RELATIVE_DROP_MIN)
    study_inadequate = float(study_pref_agree) < float(STUDY_PREF_AGREE_MIN)
    if study_inadequate and study_improving:
        return {
            "pattern": "STUDY_FIT_INADEQUATE_AND_IMPROVING",
            "open_obj1": False,
            "stop_class": CLASS_C,
            "study_pref_agree": float(study_pref_agree),
            "study_kl_relative_drop": kl_drop,
        }
    dev_delta = float(c3_movement_frac) - float(c2_movement_frac)
    gen_plateau = float(study_pref_agree) >= float(STUDY_PREF_AGREE_MIN) and (
        (not c3_gate_ok) or dev_delta < float(C3_DEV_IMPROVEMENT_MIN)
    )
    if gen_plateau:
        return {
            "pattern": "GENERALIZATION_PLATEAU",
            "open_obj1": True,
            "stop_class": None,
            "study_pref_agree": float(study_pref_agree),
            "dev_delta": dev_delta,
        }
    return {
        "pattern": "OTHER_MIXED",
        "open_obj1": False,
        "stop_class": CLASS_D,
        "study_pref_agree": float(study_pref_agree),
        "study_kl_relative_drop": kl_drop,
        "dev_delta": dev_delta,
    }


def classify_primary(
    *,
    frozen_reader_ok: bool,
    leakage_or_contamination: bool,
    full_context_ok: bool | None,
    obj0_selected: bool | None,
    obj1_redundant: bool | None,
    obj1_ran: bool | None,
    obj1_ok: bool | None,
    budget_insufficient: bool | None,
    not_localized: bool | None,
    local_final_ok: bool | None,
) -> str:
    if not frozen_reader_ok:
        return CLASS_I
    if leakage_or_contamination:
        return CLASS_H
    if full_context_ok is not True:
        return CLASS_B
    if obj1_redundant is True:
        return CLASS_E
    if budget_insufficient is True:
        return CLASS_C
    if not_localized is True:
        return CLASS_D
    if obj1_ran is True and obj1_ok is not True:
        return CLASS_F
    if obj0_selected is True or obj1_ok is True:
        if local_final_ok is True:
            return CLASS_A
        if local_final_ok is False:
            return CLASS_G
        return CLASS_D
    return CLASS_D


def next_stage_for(primary: str) -> dict[str, Any]:
    candidate = primary == CLASS_A
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": False,
        "candidate_reader_status": "NOT_ADOPTED",
        "authorizes_independent_d06_r01_confirmation": candidate,
        "authorizes_compact_e_localization": False,
        "authorizes_compact_e_after_independent_confirmation_only": candidate,
        "authorizes_history_to_e_semantic_writer": False,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_jeong_m6": False,
        "authorizes_admission_retention": False,
        "authorizes_history_conditioned_acquisition": False,
        "authorizes_m_gt1_in_d06": False,
        "authorizes_future_m_gt1_package_only": True,
        "does_not_rewrite_d05": True,
        "does_not_rescore_d05_as_pass": True,
        "d05_classification_unchanged": D05_PRIMARY_PRESERVED,
        "does_not_qualify_compact_e": True,
        "does_not_qualify_final_reader": True,
        "does_not_open_writer": True,
        "rationale": {
            CLASS_A: (
                "OBJ0 or OBJ1 passed DEV and LOCAL_FINAL; independent D06-R01 "
                "confirmation is the next package. Compact E remains closed."
            ),
            CLASS_B: "fresh 32-pair full-context teacher ceiling failed; stop.",
            CLASS_C: (
                "registered compute budget has not demonstrated STUDY convergence; "
                "does not claim M=1 impossibility."
            ),
            CLASS_D: "failed OBJ0 did not match a registered diagnostic pattern; stop.",
            CLASS_E: "OBJ1 delta term is mathematically identical to D05 preference; stop.",
            CLASS_F: "OBJ1 memory-delta distillation failed the practical DEV gate.",
            CLASS_G: "selected construction failed LOCAL_FINAL localization check.",
            CLASS_H: "data leakage or protocol violation.",
            CLASS_I: "frozen reader/tokenizer/insertion/M/norm/epsilon mismatch; stop.",
        }.get(primary, "unclassified"),
    }


def _assert_primary(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise InvalidConfigError(f"{name} classification missing at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("primary")) != expected:
        raise InvalidConfigError(
            f"{name} primary classification drifted: expected {expected}, "
            f"found {payload.get('primary')}"
        )


def assert_d06_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    for commit, label in (
        (D05_EVIDENCE_COMMIT, "D05 evidence"),
        (D05_REPORT_COMMIT, "D05 report"),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} commit {commit} not in git history") from exc
    discovered = _discover_report(
        evidence=D05_EVIDENCE_COMMIT,
        subject=D05_REPORT_SUBJECT,
        label="RI04-D05",
    )
    if discovered != D05_REPORT_COMMIT:
        raise InvalidConfigError(
            f"D05 report commit drifted: expected {D05_REPORT_COMMIT}, found {discovered}"
        )
    parent = _git("rev-parse", f"{D05_REPORT_COMMIT}^")
    if parent != D05_EVIDENCE_COMMIT:
        raise InvalidConfigError("D05 report parent is not the required evidence commit")
    _assert_primary(d05_dir() / "scientific_classification.json", D05_PRIMARY_PRESERVED, "D05")
    pin = pin_payload()
    if pin["repository_model_id"] != QWEN3_8B_MODEL_ID:
        raise InvalidConfigError("Qwen model id drifted")
    if pin["revision"] != QWEN3_8B_REVISION:
        raise InvalidConfigError("Qwen revision drifted")
    if pin["tokenizer_revision"] != QWEN3_8B_TOKENIZER_REVISION:
        raise InvalidConfigError("tokenizer revision drifted")
    if not partitions_disjoint():
        raise InvalidConfigError("D06 identities collide with prior semantic sets")
    return {
        "branch": branch,
        "head_commit": head,
        "d05_evidence_commit": D05_EVIDENCE_COMMIT,
        "d05_report_commit": D05_REPORT_COMMIT,
        "d05_report_parent": D05_EVIDENCE_COMMIT,
        "d05_primary_preserved": D05_PRIMARY_PRESERVED,
        "d05_work_package": D05_WORK_PACKAGE,
        "does_not_rewrite_d05": True,
        "does_not_rescore_d05_as_pass": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "expected_norm_ceiling": EXPECTED_NORM_CEILING,
        "selected_m": SELECTED_M,
        "qwen_model_id": QWEN3_8B_MODEL_ID,
        "qwen_revision": QWEN3_8B_REVISION,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "early_continuous_token_insertion": True,
        "reader_name": READER_NAME,
        "n_direction_pairs": N_DIRECTION_PAIRS,
        "d05_direct_m1_source_sha256": d05_direct_m1_source_sha256(),
        "d06_provenance_ok": True,
    }


def construction_excludes_holdouts(pair: dict[str, Any]) -> bool:
    for side in ("A", "B"):
        for probe in construction_probes_for_side(pair, side=side):
            ns = str(probe.get("namespace"))
            if ns in {"DEV_HOLDOUT", "LOCAL_FINAL_HOLDOUT", "FINAL_HOLDOUT"}:
                return False
    return True


def compiled_reader_absent_from_source(source: str) -> bool:
    return not any(token in source for token in FORBIDDEN_RUNNER_TOKENS)


def not_reached(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


__all__ = [
    "ALLOWED_CLASSES",
    "CLASS_A",
    "CLASS_B",
    "CLASS_C",
    "CLASS_D",
    "CLASS_E",
    "CLASS_F",
    "CLASS_G",
    "CLASS_H",
    "CLASS_I",
    "D05_EVIDENCE_COMMIT",
    "D05_PRIMARY_PRESERVED",
    "D05_REPORT_COMMIT",
    "DECISION_RECORD_ID",
    "DIR_NAME",
    "REQUIRED_ARTIFACTS",
    "WORK_PACKAGE",
    "assert_d06_provenance",
    "assert_firewalls",
    "assert_m_is_one",
    "assert_n8192_cannot_load",
    "assert_no_checkpoint_beyond_640",
    "assert_norm_ceiling",
    "audit_d05_loss",
    "c2_authorized",
    "c3_authorized",
    "classify_primary",
    "compiled_reader_absent_from_source",
    "construction_excludes_holdouts",
    "d05_dir",
    "d05_direct_m1_source_sha256",
    "directional_family_ok",
    "directional_gate",
    "freeze_obj0_registration",
    "freeze_obj1_registration",
    "full_context_gate",
    "full_context_pair_ok",
    "identities_hash",
    "localize_failed_obj0",
    "next_stage_for",
    "not_reached",
    "obj1_authorized_from_c2_plateau",
    "out_dir",
    "paired_permutation_p",
    "practical_dev_gate",
    "sha256_text",
    "skip_row",
]
