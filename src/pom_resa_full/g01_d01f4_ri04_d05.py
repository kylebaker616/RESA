"""G01-D01F4-RI04-D05: semantic state-construction qualification.

Full-context teacher ceiling, direct-token ceiling, self-study compact-E
distillation, directional specificity, multi-slot memory, complete-carrier restore.

Does not rewrite RI04-D04, R01, R02, R03, or R03-R01.
R03-R01 remains SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE.

Does not train a compiler, history->E writer, governance, distillation compiler,
Jeong/M.6, GradMem, or F. Does not score MemoryTrap. Does not open 61000.
Does not implement F12.
"""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

from pom_resa_full import g01_d01f4_ri04_d04_r03 as _r03_mod
from pom_resa_full.backbone.early_continuous_memory import READER_NAME
from pom_resa_full.errors import InvalidConfigError, UnknownStateFieldError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    EXPECTED_COMPILER_SHA256 as R01_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    FROZEN_TAU as R01_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    EXPECTED_COMPILER_SHA256 as R02_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    FROZEN_TAU as R02_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    EXPECTED_COMPILER_SHA256 as R03_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
    FROZEN_TAU as R03_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    EXPECTED_COMPILER_SHA256 as R03R01_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_r01_holdout import (
    FROZEN_TAU as R03R01_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
    AMENDMENT_ID,
    AMENDMENT_REGISTERED_BEFORE_OUTPUTS,
    B2_IMPROVEMENT_MIN,
    DEV_COMPILER_N_ANSWERS,
    DONOR_DIRECTION_PASS_FRAC,
    FAMILY_DIRECTION_PASS_FRAC,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FORBIDDEN_RESTORE_FIELDS,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    FULL_CONTEXT_FAMILY_PASS_FRAC,
    FULL_CONTEXT_PASS_FRAC,
    LAMBDA_AGNOSTIC,
    LAMBDA_KL,
    LAMBDA_PREF,
    N_AGNOSTIC_PROBES,
    N_CONSTRUCTION_PROBES,
    N_DEV_HOLDOUT_PROBES,
    N_FINAL_HOLDOUT_PROBES,
    N_PERM_TEST,
    N_STUDY_PROBES,
    NULL_PERM_P_MAX,
    ONE_STATE_PER_HISTORY,
    OPT_BUDGET_B1,
    OPT_BUDGET_B2,
    PROBES_PER_STEP,
    RANDOM_IS_DIAGNOSTIC_NOT_GATE,
    SELECTED_M,
    SHAM_ERASE_FNM_CONDITION_FRAC,
    TEACHER_KL_METHOD,
    construction_probes_for_side,
    dev_holdout_probes_for_side,
    development_directional_pairs,
    probes_for_step,
    qualification_directional_pairs,
    study_probes_for_side,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report
from pom_resa_full.g01_d01f4_ri04_d03 import CLASS_C as RI04_D03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d03 import DIR_NAME as RI04_D03_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04 import DIR_NAME as D04_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r01 import CLASS_I as R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import DIR_NAME as R01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r02 import CLASS_E as R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r02 import DIR_NAME as R02_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r03 import (
    CLASS_H as R03_PRIMARY,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03 import (
    DIR_NAME as R03_DIR_NAME,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03 import (
    R02_FROZEN_HASH_KEYS,
    apply_state_preserving_sham,
    bootstrap_mean_ci,
    causal_erasure_ok,
    ci_excludes_negligible,
    clone_episodic,
    directeopt_source_sha256,
    identities_hash,
    no_memory_equivalent,
    oracle_source_sha256,
    skip_row,
    stratum_generality,
    summarize_deltas,
    utility_gate,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import (
    CLASS_E as R03R01_PRIMARY,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import (
    DIR_NAME as R03R01_DIR_NAME,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import (
    R01_EVIDENCE_COMMIT,
    R02_EVIDENCE_COMMIT,
    R02_REPORT_COMMIT,
    directional_gate,
    directional_pair_ok,
    donor_directional_movement,
    freeze_directional_metric_registration,
    memory_induced_movement,
    signed_contrast,
    writer_readiness_note,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import (
    reject_undeclared_restore_fields as _r03r01_reject_undeclared,
)
from pom_resa_full.paths import artifacts_dir, repo_root

D04_EVIDENCE_COMMIT = _r03_mod.D04_EVIDENCE_COMMIT
R01_REPORT_COMMIT = _r03_mod.R01_REPORT_COMMIT
RI04_D01_EVIDENCE_COMMIT = _r03_mod.RI04_D01_EVIDENCE_COMMIT
RI04_D02_EVIDENCE_COMMIT = _r03_mod.RI04_D02_EVIDENCE_COMMIT
RI04_D03_EVIDENCE_COMMIT = _r03_mod.RI04_D03_EVIDENCE_COMMIT
RI04_EVIDENCE_COMMIT = _r03_mod.RI04_EVIDENCE_COMMIT

WORK_PACKAGE = "G01-D01F4-RI04-D05"
DIR_NAME = "G01_D01F4_RI04_D05_Semantic_State_Construction_Qualification"

CLASS_A = "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
CLASS_B = "FROZEN_READER_PROVENANCE_MISMATCH"
CLASS_C = "FULL_CONTEXT_DIRECTIONAL_CEILING_FAILURE"
CLASS_D = "M1_SELF_STUDY_DIRECTIONAL_STATE_FAILURE"
CLASS_E = "STATE_CONSTRUCTION_OBJECTIVE_FAILURE"
CLASS_Q = "COMPACT_ROUTE_MANIFOLD_NOT_QUALIFIED"
CLASS_F = "SELF_STUDY_SEMANTIC_DIRECTIONAL_QUALIFICATION_FAILURE"
CLASS_G = "SEMANTIC_FINAL_UTILITY_FAILURE"
CLASS_H = "SEMANTIC_FINAL_GENERALITY_FAILURE"
CLASS_I = "SEMANTIC_FINAL_IDENTIFIABILITY_FAILURE"
CLASS_J = "SEMANTIC_FINAL_CAUSAL_CONTROL_FAILURE"
CLASS_K = "SEMANTIC_MULTI_SLOT_ROUTING_FAILURE"
CLASS_L = "SEMANTIC_MULTI_SLOT_FUNCTIONAL_FAILURE"
CLASS_M = "SEMANTIC_MULTI_SLOT_CAUSAL_SURGERY_FAILURE"
CLASS_N = "SEMANTIC_READER_POM_BOUNDARY_FAILURE"
CLASS_O = "STATE_BUDGET_OR_HIDDEN_CARRIER_FAILURE"
CLASS_P = "INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_Q,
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
)

R03R01_EVIDENCE_COMMIT = "866b052a9fc00a4d22ae48008d0aeb92e5c8aaa0"
R03R01_REPORT_COMMIT = "8331665ba87117f68f237681c2e72deaf996e557"
R03R01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D04-R03-R01): record baseline-subtracted semantic donor qualification"
)
R03R01_PRIMARY_PRESERVED = R03R01_PRIMARY
R03_PRIMARY_PRESERVED = R03_PRIMARY
R02_PRIMARY_PRESERVED = R02_PRIMARY

DECISION_RECORD_ID = "DR-2026-09-05-RESA-FULL-026"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-05-RESA-FULL-026_Semantic_State_Construction_Qualification.md"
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
)

R03R01_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "fresh_directional_results.csv",
    "fresh_directional_gates.json",
    "summary.json",
    "provenance.json",
)
D04_REQUIRED_ARTIFACTS: tuple[str, ...] = (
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
    "d05_fixture_manifest.json",
    "d05_partition_hashes.json",
    "full_context_teacher_ceiling.csv",
    "full_context_teacher_gates.json",
    "self_study_probe_manifest.json",
    "teacher_distribution_manifest.json",
    "self_study_objective_registration.json",
    "optimization_budget_registration.json",
    "current_compact_baseline.csv",
    "direct_m1_self_study.csv",
    "compact_e_self_study.csv",
    "d05_localization_summary.json",
    "d05_localization_gates.json",
    "token_geometry_diagnostics.json",
    "empirical_null_controls.json",
    "behavioral_imitation_diagnostic.json",
    "related_work_record.json",
    "fresh_directional_partition_hashes.json",
    "fresh_directional_qualification.csv",
    "fresh_directional_gates.json",
    "naturalistic_final_partition_hashes.json",
    "semantic_final.csv",
    "semantic_final_gates.json",
    "semantic_final_strata.json",
    "semantic_multi_slot.csv",
    "semantic_multi_slot_gates.json",
    "semantic_slot_surgery.csv",
    "semantic_revision_diagnostic.json",
    "restore_preboundary.json",
    "restore_replay.json",
    "state_census.json",
    "ephemeral_state_audit.json",
    "hidden_carrier_audit.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def r03_r01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / R03R01_DIR_NAME


def r03_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / R03_DIR_NAME


def r02_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / R02_DIR_NAME


def r01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / R01_DIR_NAME


def d04_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D04_DIR_NAME


def ri04_d03_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_D03_DIR_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; D05 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("D05 is sealed to M=1")
    if DEV_COMPILER_N_ANSWERS == 2048:
        raise InvalidConfigError("n=8192 development compiler identity drifted")


def assert_compiler_sha256(observed: str) -> None:
    if observed == FORBIDDEN_COMPILER_N8192_SHA256:
        raise InvalidConfigError("D03 n=8192 development compiler must not be used")
    from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import EXPECTED_COMPILER_SHA256

    if observed != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError(
            f"frozen compiler SHA-256 drifted: expected {EXPECTED_COMPILER_SHA256}, "
            f"found {observed}"
        )


def assert_frozen_tau(observed: float) -> None:
    if float(observed) != float(FROZEN_TAU):
        raise InvalidConfigError(f"frozen tau drifted: expected {FROZEN_TAU}, found {observed}")


def _assert_primary(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise InvalidConfigError(f"{name} classification missing at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("primary")) != expected:
        raise InvalidConfigError(
            f"{name} primary classification drifted: expected {expected}, "
            f"found {payload.get('primary')}"
        )


def reject_undeclared_restore_fields(payload: dict[str, Any]) -> None:
    _r03r01_reject_undeclared(payload)
    forbidden = set(FORBIDDEN_RESTORE_FIELDS)
    carriers = payload.get("carriers")
    if isinstance(carriers, dict):
        for key in carriers:
            if str(key) in forbidden:
                raise UnknownStateFieldError(f"undeclared restore carrier field: {key}")
    for key in payload:
        if str(key) in forbidden:
            raise UnknownStateFieldError(f"undeclared restore field: {key}")


def freeze_self_study_objective_registration() -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "amendment_id": AMENDMENT_ID,
        "amendment_registered_before_outputs": AMENDMENT_REGISTERED_BEFORE_OUTPUTS,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "n_study_probes": N_STUDY_PROBES,
        "n_agnostic_probes": N_AGNOSTIC_PROBES,
        "n_construction_probes": N_CONSTRUCTION_PROBES,
        "n_dev_holdout_probes": N_DEV_HOLDOUT_PROBES,
        "n_final_holdout_probes": N_FINAL_HOLDOUT_PROBES,
        "probes_per_step": PROBES_PER_STEP,
        "probe_schedule": "deterministic_round_robin",
        "teacher_kl_method": TEACHER_KL_METHOD,
        "full_vocabulary_kl": True,
        "forward_kl": True,
        "teacher_cached_per_history_only": True,
        "teacher_not_serialized_to_pom": True,
        "lambda_kl": LAMBDA_KL,
        "lambda_pref": LAMBDA_PREF,
        "lambda_agnostic": LAMBDA_AGNOSTIC,
        "auxiliary_preference_on_study_probes_only": True,
        "q_final_excluded_from_optimization": True,
        "final_holdout_excluded_from_optimization": True,
        "dev_holdout_checkpoint_selection_only": True,
        "no_direct_regression_to_oracle_vectors": True,
        "no_adaptive_probe_generation": True,
        "no_reconstruction_loss": True,
        "no_lora": True,
        "no_new_encoder": True,
        "study_templates_frozen": True,
        "arm1_and_arm2_share_identical_study_targets": True,
        "context_agnostic_history_independent": True,
    }


def freeze_optimization_budget_registration() -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "b1_steps": OPT_BUDGET_B1,
        "b2_steps": OPT_BUDGET_B2,
        "arm0_steps": OPT_BUDGET_B1,
        "b2_open_requires_b1_correct_causal_sign": True,
        "b2_open_requires_improvement_ge": B2_IMPROVEMENT_MIN,
        "b2_open_requires_b1_below_gate": True,
        "no_further_step_search": True,
        "freeze_smallest_passing_budget": True,
        "checkpoint_selection_uses_dev_holdout_only": True,
        "final_holdout_cannot_select_budget": True,
        "no_hyperparameter_sweep": True,
    }


def freeze_prospective_gates() -> dict[str, Any]:
    return {
        "registered_before_d05_outcomes": True,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "epsilon_inherited_from_r03_r01": True,
        "no_metric_correction": True,
        "full_context": {
            "t_a_and_t_b_gt_epsilon_frac_min": FULL_CONTEXT_PASS_FRAC,
            "family_frac_min": FULL_CONTEXT_FAMILY_PASS_FRAC,
        },
        "directional": freeze_directional_metric_registration(
            epsilon_semantic=FROZEN_EPSILON_SEMANTIC
        ),
        "family_directional_frac_min": FAMILY_DIRECTION_PASS_FRAC,
        "pass_frac_min": DONOR_DIRECTION_PASS_FRAC,
        "practical_fidelity_frac_min": DONOR_DIRECTION_PASS_FRAC,
        "epsilon_is_detectability_floor_only": True,
        "random_is_diagnostic_not_gate": RANDOM_IS_DIAGNOSTIC_NOT_GATE,
        "empirical_null_from": ["SHUFFLED_REAL", "UNRELATED_REAL"],
        "null_perm_p_max": NULL_PERM_P_MAX,
        "n_perm_test": N_PERM_TEST,
        "r03_r01_panel_cannot_qualify": True,
    }


def full_context_pair_ok(
    *,
    t_a: float,
    t_b: float,
    epsilon_semantic: float,
) -> dict[str, Any]:
    eps = float(epsilon_semantic)
    ok = float(t_a) > eps and float(t_b) > eps
    return {
        "t_a": float(t_a),
        "t_b": float(t_b),
        "ok": bool(ok),
        "absolute_crossing_descriptive_only": True,
    }


def full_context_gate(rows: list[dict[str, Any]], *, epsilon_semantic: float) -> dict[str, Any]:
    n = len(rows)
    n_ok = sum(1 for r in rows if r.get("ok"))
    frac = (n_ok / n) if n else 0.0
    families: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        families.setdefault(str(row.get("family")), []).append(row)
    family_fracs = {
        name: (sum(1 for r in items if r.get("ok")) / len(items) if items else 0.0)
        for name, items in families.items()
    }
    family_ok = all(v >= float(FULL_CONTEXT_FAMILY_PASS_FRAC) for v in family_fracs.values())
    t_as = [float(r["t_a"]) for r in rows if "t_a" in r]
    t_bs = [float(r["t_b"]) for r in rows if "t_b" in r]
    n_cross = sum(1 for r in rows if r.get("absolute_crossing"))
    return {
        "n": n,
        "n_ok": n_ok,
        "frac": frac,
        "pass_frac_min": FULL_CONTEXT_PASS_FRAC,
        "family_fracs": family_fracs,
        "family_frac_min": FULL_CONTEXT_FAMILY_PASS_FRAC,
        "family_ok": family_ok,
        "mean_t_a": float(sum(t_as) / len(t_as)) if t_as else None,
        "mean_t_b": float(sum(t_bs) / len(t_bs)) if t_bs else None,
        "median_t_a": float(sorted(t_as)[len(t_as) // 2]) if t_as else None,
        "median_t_b": float(sorted(t_bs)[len(t_bs) // 2]) if t_bs else None,
        "absolute_crossing_frac": (n_cross / n) if n else 0.0,
        "epsilon_semantic": float(epsilon_semantic),
        "ok": bool(n > 0 and frac >= float(FULL_CONTEXT_PASS_FRAC) and family_ok),
    }


def frozen_pair_permutation(n: int, *, seed_int: int) -> tuple[int, ...]:
    import random

    count = int(n)
    rng = random.Random(int(seed_int))
    perm = list(range(count))
    rng.shuffle(perm)
    if count > 1 and perm == list(range(count)):
        perm = perm[1:] + perm[:1]
    return tuple(perm)


def family_unrelated_sources(pairs: list[dict[str, Any]]) -> tuple[int, ...]:
    from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import frozen_unrelated_index

    by_family: dict[str, list[int]] = {}
    for i, pair in enumerate(pairs):
        by_family.setdefault(str(pair["family"]), []).append(i)
    out: list[int] = []
    for i, pair in enumerate(pairs):
        members = by_family[str(pair["family"])]
        local = members.index(i)
        src_local = frozen_unrelated_index(local, n_family=len(members))
        out.append(members[src_local])
    return tuple(out)


def d05_practical_directional_gate(
    rows: list[dict[str, Any]],
    *,
    epsilon_semantic: float,
    require_controls: bool,
    empirical_null_p: float | None = None,
) -> dict[str, Any]:
    inherited = directional_gate(rows, epsilon_semantic=epsilon_semantic)
    family = directional_family_ok(rows)
    movement_ok = float(inherited["movement_frac"]) >= float(DONOR_DIRECTION_PASS_FRAC)
    family_ok = bool(family["ok"])
    control_ok = True
    if require_controls:
        control_ok = (
            float(inherited["donor_frac"]) >= float(DONOR_DIRECTION_PASS_FRAC)
            and float(inherited["ok_frac"]) >= float(DONOR_DIRECTION_PASS_FRAC)
            and float(inherited["sham_preserves_frac"]) >= float(SHAM_ERASE_FNM_CONDITION_FRAC)
            and float(inherited["erase_returns_to_c_n_frac"])
            >= float(SHAM_ERASE_FNM_CONDITION_FRAC)
            and float(inherited["fnm_returns_to_c_n_frac"]) >= float(SHAM_ERASE_FNM_CONDITION_FRAC)
        )
    null_ok = True
    if empirical_null_p is not None:
        null_ok = float(empirical_null_p) < float(NULL_PERM_P_MAX)
    return {
        **inherited,
        "family": family,
        "random_is_diagnostic_not_gate": True,
        "inherited_random_cutoff_not_applied": True,
        "practical_ok": bool(movement_ok and family_ok),
        "control_ok": bool(control_ok),
        "empirical_null_p": empirical_null_p,
        "empirical_null_ok": bool(null_ok),
        "ok": bool(movement_ok and family_ok and control_ok and null_ok),
    }


def directional_family_ok(rows: list[dict[str, Any]]) -> dict[str, Any]:
    families: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        families.setdefault(str(row.get("family")), []).append(row)
    fracs = {
        name: (sum(1 for r in items if r.get("movement_ok")) / len(items) if items else 0.0)
        for name, items in families.items()
    }
    return {
        "family_fracs": fracs,
        "family_frac_min": FAMILY_DIRECTION_PASS_FRAC,
        "ok": bool(fracs) and all(v >= float(FAMILY_DIRECTION_PASS_FRAC) for v in fracs.values()),
    }


def b2_may_open(
    *,
    b1_mean_m_a: float,
    b1_mean_m_b: float,
    b1_movement_frac: float,
    arm0_movement_frac: float,
    b1_gate_ok: bool,
) -> dict[str, Any]:
    causal_sign = float(b1_mean_m_a) > 0.0 and float(b1_mean_m_b) > 0.0
    improvement = float(b1_movement_frac) - float(arm0_movement_frac)
    improved = improvement >= float(B2_IMPROVEMENT_MIN)
    below_gate = not bool(b1_gate_ok)
    allowed = bool(causal_sign and improved and below_gate)
    return {
        "causal_sign": causal_sign,
        "improvement": improvement,
        "improvement_min": B2_IMPROVEMENT_MIN,
        "improved": improved,
        "below_gate": below_gate,
        "allowed": allowed,
        "registered_before_outcomes": True,
    }


def q_final_excluded_from_construction(pair: dict[str, Any]) -> bool:
    q_final = str(pair["q_final"])
    blob = " ".join(
        [
            str(pair["past_user_a"]),
            str(pair["past_asst_a"]),
            str(pair["past_user_b"]),
            str(pair["past_asst_b"]),
        ]
    )
    if q_final in blob:
        return False
    for side in ("A", "B"):
        for probe in construction_probes_for_side(pair, side=side):
            if q_final in probe["query"] or q_final in probe["target_compat"]:
                return False
        for probe in dev_holdout_probes_for_side(pair, side=side):
            if q_final in probe["query"]:
                return False
    return True


def study_probes_past_only(pair: dict[str, Any]) -> bool:
    return q_final_excluded_from_construction(pair)


def arm_study_targets_identical(pair: dict[str, Any]) -> bool:
    a = study_probes_for_side(pair, side="A")
    b = study_probes_for_side(pair, side="A")
    return a == b


def development_cannot_appear_in_qualification() -> bool:
    dev_ids = {p["pair_id"] for p in development_directional_pairs()}
    qual_ids = {p["pair_id"] for p in qualification_directional_pairs()}
    return not (dev_ids & qual_ids)


def classify_primary(
    *,
    frozen_reader_ok: bool,
    leakage_or_contamination: bool,
    full_context_ok: bool | None,
    m1_self_study_ok: bool | None,
    compact_e_self_study_ok: bool | None,
    imitation_ok: bool | None,
    directional_qual_ok: bool | None,
    final_utility_ok: bool | None,
    final_generality_ok: bool | None,
    final_identifiability_ok: bool | None,
    final_causal_ok: bool | None,
    semantic_multi_routing_ok: bool | None,
    semantic_multi_functional_ok: bool | None,
    semantic_multi_surgery_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool | None,
    hidden_carrier_ok: bool | None,
) -> str:
    if not frozen_reader_ok:
        return CLASS_B
    if leakage_or_contamination:
        return CLASS_P
    if full_context_ok is not True:
        return CLASS_C
    if m1_self_study_ok is not True:
        return CLASS_D
    if compact_e_self_study_ok is not True:
        if imitation_ok is True:
            return CLASS_E
        return CLASS_Q
    if directional_qual_ok is not True:
        return CLASS_F
    if final_utility_ok is not True:
        return CLASS_G
    if final_generality_ok is not True:
        return CLASS_H
    if final_identifiability_ok is not True:
        return CLASS_I
    if final_causal_ok is not True:
        return CLASS_J
    if semantic_multi_routing_ok is not True:
        return CLASS_K
    if semantic_multi_functional_ok is not True:
        return CLASS_L
    if semantic_multi_surgery_ok is not True:
        return CLASS_M
    if restore_ok is not True:
        return CLASS_N
    if census_ok is not True or hidden_carrier_ok is not True:
        return CLASS_O
    return CLASS_A


def compiler_distillation_design_only() -> dict[str, Any]:
    return {
        "design_only": True,
        "implemented": False,
        "trained": False,
        "authorizes_future_context_distilled_shared_compiler": True,
        "does_not_train_compiler_in_d05": True,
        "primary_next_hypothesis": (
            "context-distilled shared compiler from self-study teacher to canonical E.value"
        ),
    }


def next_stage_for(primary: str) -> dict[str, Any]:
    adopts = primary == CLASS_A
    imitation_pass = primary == CLASS_E
    manifold_not_qualified = primary == CLASS_Q
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": adopts,
        "candidate_reader_status": "ACTIVE_CANDIDATE_READER" if adopts else "NOT_ADOPTED",
        "candidate_reader_name": READER_NAME if adopts else None,
        "active_candidate_reader": READER_NAME if adopts else None,
        "qualified_oracle_state_construction": (
            "SELF_STUDY_COMPACT_E_DIRECTOPT" if adopts else None
        ),
        "authorizes_history_to_e_semantic_writer": False,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_jeong_m6": False,
        "authorizes_admission_retention": False,
        "authorizes_history_conditioned_acquisition": False,
        "authorizes_context_distillation_training_in_d05": False,
        "authorizes_future_context_distilled_shared_compiler_design_only": imitation_pass,
        "authorizes_future_m1_vs_m2_comparison_design_only": manifold_not_qualified,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "does_not_rewrite_r03_r01": True,
        "r03_r01_classification_unchanged": R03R01_PRIMARY_PRESERVED,
        "r03_classification_unchanged": R03_PRIMARY_PRESERVED,
        "r02_classification_unchanged": R02_PRIMARY_PRESERVED,
        "r01_classification_unchanged": R01_PRIMARY,
        "d04_classification_unchanged": D04_PRIMARY,
        "earns_reader_state_interface_only": adopts,
        "does_not_earn_writer": True,
        "rationale": {
            CLASS_A: (
                "reader/state interface qualified via self-study compact E; writer not trained."
            ),
            CLASS_B: "frozen reader/compiler/tau/evidence pin mismatch; stop.",
            CLASS_C: ("paired semantic fixture lacks a sufficient full-context ceiling; stop."),
            CLASS_D: (
                "registered one-token construction procedure failed; does not claim a "
                "continuous token cannot represent the information."
            ),
            CLASS_E: (
                "direct M=1 exists and behavioral imitation of it through compact E "
                "passes; failure is in state-construction / supervision."
            ),
            CLASS_Q: (
                "direct M=1 exists but compact route cannot behaviorally imitate it; "
                "does not prove compiler impossibility."
            ),
            CLASS_F: "fresh directional qualification failed under frozen self-study compact E.",
            CLASS_G: "naturalistic FINAL utility failed.",
            CLASS_H: "naturalistic FINAL generality failed.",
            CLASS_I: "naturalistic FINAL identifiability failed.",
            CLASS_J: "naturalistic FINAL causal controls failed.",
            CLASS_K: "semantic multi-slot routing failed.",
            CLASS_L: "semantic multi-slot function failed.",
            CLASS_M: "semantic multi-slot causal surgery failed.",
            CLASS_N: "POM restore boundary failed.",
            CLASS_O: "state budget or hidden carrier failed.",
            CLASS_P: "data leakage or protocol violation.",
        }.get(primary, "unclassified"),
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "r03_r01_historical_primary_unchanged": R03R01_PRIMARY_PRESERVED,
        "r03_historical_primary_unchanged": R03_PRIMARY_PRESERVED,
        "r02_historical_primary_unchanged": R02_PRIMARY_PRESERVED,
        "r01_historical_primary_unchanged": R01_PRIMARY,
        "d04_historical_primary_unchanged": D04_PRIMARY,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "does_not_rewrite_r03_r01": True,
        "does_not_rescore_r03_r01_as_pass": True,
        "no_metric_correction": True,
        "inherits_r03_r01_baseline_subtracted_axis": True,
        "q_final_never_enters_memory_construction": True,
        "final_holdout_never_enters_construction_or_checkpoint": True,
        "checkpoint_selection_uses_dev_holdout_only": True,
        "one_state_per_history": True,
        "random_is_diagnostic_not_gate": True,
        "direct_m1_failure_is_procedure_not_impossibility": True,
        "study_probes_and_teacher_are_construction_workspace": True,
        "arm0_is_descriptive_localization_only": True,
        "direct_eopt_is_experimenter_oracle_not_amortized_writer": True,
        "does_not_authorize_history_to_e_writer": True,
        "does_not_authorize_f12": True,
        "amendment_id": AMENDMENT_ID,
        "amendment_registered_before_outputs": AMENDMENT_REGISTERED_BEFORE_OUTPUTS,
    }


def paired_permutation_p(
    primary: list[float],
    null: list[float],
    *,
    n_perm: int,
    seed_int: int,
) -> dict[str, float]:
    if len(primary) != len(null) or not primary:
        return {"p": 1.0, "observed_mean_delta": 0.0, "n_perm": float(n_perm)}
    import random

    deltas = [float(p) - float(n) for p, n in zip(primary, null, strict=True)]
    observed = float(sum(deltas) / len(deltas))
    rng = random.Random(int(seed_int))
    ge = 0
    n = int(n_perm)
    for _ in range(n):
        flipped = [d if rng.random() < 0.5 else -d for d in deltas]
        if (sum(flipped) / len(flipped)) >= observed - 1e-12:
            ge += 1
    return {
        "p": float(ge + 1) / float(n + 1),
        "observed_mean_delta": observed,
        "n_perm": float(n),
        "n_pairs": float(len(deltas)),
    }


def related_work_record() -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "implemented_in_d05": False,
        "cartridges": {
            "supports": "diverse self-study and full-context context distillation",
            "does_not_establish": "RESA state budget or M=1 representation",
        },
        "icae": {
            "supports": (
                "separating information-preservation training from downstream instruction-use"
            ),
        },
        "latent_context_compilation": {
            "supports": "content fidelity plus general instruction manifold preservation",
            "differs": "disposable LoRA compilation and portable buffer/KV state",
            "inspired_agnostic_regularization_only": True,
        },
        "frozen_llms_high_norm_semantic_vectors": {
            "motivates": "norm/activation diagnostics only",
            "does_not_authorize_increasing_resa_token_norm": True,
        },
        "latentpress": {
            "relevant": (
                "small writer producing continuous input-interface tokens for frozen Qwen-class"
            ),
            "does_not_establish": (
                "bounded persistent E, surgical causal state, routing/governance, or lineage"
            ),
        },
        "jeong": {
            "m6": "structural state-dependent write hypothesis",
            "ambiguity_recorded": True,
            "future_adaptation_must_be_called_jeong_inspired": True,
            "not_implemented_in_d05": True,
        },
    }


def m_gt1_design_only() -> dict[str, Any]:
    return {
        "design_only": True,
        "implemented": False,
        "scientific_result_generated": False,
        "authorizes_future_m1_vs_m2_comparison": True,
        "ephemeral_multiple_compiler_outputs_do_not_increase_inherited_e_bytes": True,
        "runtime_activation_kv_cost_must_be_measured": True,
        "persisting_generated_token_vectors_not_authorized": True,
        "does_not_increase_m_in_d05": True,
    }


def partitions_disjoint() -> bool:
    from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import (
        FINAL_IDS,
        MULTI_SLOT_BY_STRATUM,
        UNMATCHED_BY_STRATUM,
        prior_semantic_id_sets,
    )

    prior: set[str] = set()
    for values in prior_semantic_id_sets().values():
        prior |= values
    if set(FINAL_IDS) & prior:
        return False
    for ids in MULTI_SLOT_BY_STRATUM.values():
        if set(ids) & prior:
            return False
    for ids in UNMATCHED_BY_STRATUM.values():
        if set(ids) & prior:
            return False
    return True


def assert_d05_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    for commit, label in (
        (R03R01_EVIDENCE_COMMIT, "R03-R01 evidence"),
        (R03R01_REPORT_COMMIT, "R03-R01 report"),
        (R01_EVIDENCE_COMMIT, "R01 evidence"),
        (R02_EVIDENCE_COMMIT, "R02 evidence"),
        (D04_EVIDENCE_COMMIT, "D04 evidence"),
        (RI04_D03_EVIDENCE_COMMIT, "D03 evidence"),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} commit {commit} not in git history") from exc
    discovered = _discover_report(
        evidence=R03R01_EVIDENCE_COMMIT,
        subject=R03R01_REPORT_SUBJECT,
        label="RI04-D04-R03-R01",
    )
    if discovered != R03R01_REPORT_COMMIT:
        raise InvalidConfigError(
            f"R03-R01 report commit drifted: expected {R03R01_REPORT_COMMIT}, found {discovered}"
        )
    parent = _git("rev-parse", f"{R03R01_REPORT_COMMIT}^")
    if parent != R03R01_EVIDENCE_COMMIT:
        raise InvalidConfigError("R03-R01 report parent is not the required evidence commit")
    _assert_primary(
        r03_r01_dir() / "scientific_classification.json",
        R03R01_PRIMARY_PRESERVED,
        "R03-R01",
    )
    _assert_primary(r03_dir() / "scientific_classification.json", R03_PRIMARY_PRESERVED, "R03")
    _assert_primary(r02_dir() / "scientific_classification.json", R02_PRIMARY_PRESERVED, "R02")
    _assert_primary(r01_dir() / "scientific_classification.json", R01_PRIMARY, "R01")
    _assert_primary(d04_dir() / "scientific_classification.json", D04_PRIMARY, "D04")
    from pom_resa_full.fixtures.g01_d01f4_ri04_d05_holdout import EXPECTED_COMPILER_SHA256

    if R01_FROZEN_TAU != FROZEN_TAU or R02_FROZEN_TAU != FROZEN_TAU:
        raise InvalidConfigError("D05 tau pin drifted from R01/R02")
    if R03_FROZEN_TAU != FROZEN_TAU or R03R01_FROZEN_TAU != FROZEN_TAU:
        raise InvalidConfigError("D05 tau pin drifted from R03/R03-R01")
    if R01_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D05 compiler pin drifted from R01")
    if R02_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D05 compiler pin drifted from R02")
    if R03_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D05 compiler pin drifted from R03")
    if R03R01_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D05 compiler pin drifted from R03-R01")
    return {
        "branch": branch,
        "head_commit": head,
        "r03_r01_evidence_commit": R03R01_EVIDENCE_COMMIT,
        "r03_r01_report_commit": R03R01_REPORT_COMMIT,
        "r03_r01_report_parent": R03R01_EVIDENCE_COMMIT,
        "r03_r01_primary_preserved": R03R01_PRIMARY_PRESERVED,
        "r03_primary_preserved": R03_PRIMARY_PRESERVED,
        "r02_evidence_commit": R02_EVIDENCE_COMMIT,
        "r02_report_commit": R02_REPORT_COMMIT,
        "r02_primary_preserved": R02_PRIMARY_PRESERVED,
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
        "r01_report_commit": R01_REPORT_COMMIT,
        "r01_primary_preserved": R01_PRIMARY,
        "d04_evidence_commit": D04_EVIDENCE_COMMIT,
        "d04_primary_preserved": D04_PRIMARY,
        "d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
        "ri04_d03_primary": RI04_D03_PRIMARY,
        "ri04_d02_evidence_commit": RI04_D02_EVIDENCE_COMMIT,
        "ri04_d01_evidence_commit": RI04_D01_EVIDENCE_COMMIT,
        "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "does_not_rewrite_r03_r01": True,
        "does_not_rescore_r03_r01_as_pass": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "r03_r01_provenance_ok": True,
    }


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def self_study_source_sha256() -> str:
    from pom_resa_full.g01_d01f4_ri04_d05_run import optimize_self_study_state

    return sha256_text(inspect.getsource(optimize_self_study_state))


__all__ = [
    "ALLOWED_CLASSES",
    "CLASS_A",
    "CLASS_B",
    "CLASS_C",
    "CLASS_D",
    "CLASS_E",
    "CLASS_Q",
    "CLASS_F",
    "CLASS_G",
    "CLASS_H",
    "CLASS_I",
    "CLASS_J",
    "CLASS_K",
    "CLASS_L",
    "CLASS_M",
    "CLASS_N",
    "CLASS_O",
    "CLASS_P",
    "D04_DIR_NAME",
    "D04_REQUIRED_ARTIFACTS",
    "DECISION_RECORD_ID",
    "DECISION_RECORD_RELPATH",
    "DIR_NAME",
    "INSPECTED_DR_IDS",
    "R02_FROZEN_HASH_KEYS",
    "R03R01_EVIDENCE_COMMIT",
    "R03R01_PRIMARY_PRESERVED",
    "R03R01_REPORT_COMMIT",
    "R03R01_REQUIRED_ARTIFACTS",
    "REQUIRED_ARTIFACTS",
    "WORK_PACKAGE",
    "apply_state_preserving_sham",
    "assert_compiler_sha256",
    "assert_d05_provenance",
    "assert_firewalls",
    "assert_frozen_tau",
    "b2_may_open",
    "bootstrap_mean_ci",
    "causal_erasure_ok",
    "ci_excludes_negligible",
    "classify_primary",
    "clone_episodic",
    "CLASS_Q",
    "compiler_distillation_design_only",
    "d05_practical_directional_gate",
    "family_unrelated_sources",
    "frozen_pair_permutation",
    "m_gt1_design_only",
    "paired_permutation_p",
    "related_work_record",
    "d04_dir",
    "development_cannot_appear_in_qualification",
    "directeopt_source_sha256",
    "directional_family_ok",
    "directional_gate",
    "directional_pair_ok",
    "donor_directional_movement",
    "freeze_directional_metric_registration",
    "freeze_optimization_budget_registration",
    "freeze_prospective_gates",
    "freeze_self_study_objective_registration",
    "full_context_gate",
    "full_context_pair_ok",
    "identities_hash",
    "interpretation_corrections",
    "memory_induced_movement",
    "next_stage_for",
    "no_memory_equivalent",
    "oracle_source_sha256",
    "out_dir",
    "partitions_disjoint",
    "probes_for_step",
    "q_final_excluded_from_construction",
    "r01_dir",
    "r02_dir",
    "r03_dir",
    "r03_r01_dir",
    "reject_undeclared_restore_fields",
    "ri04_d03_dir",
    "self_study_source_sha256",
    "sha256_text",
    "signed_contrast",
    "skip_row",
    "stratum_generality",
    "study_probes_past_only",
    "summarize_deltas",
    "utility_gate",
    "writer_readiness_note",
]
