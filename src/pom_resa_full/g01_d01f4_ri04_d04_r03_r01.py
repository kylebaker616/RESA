"""G01-D01F4-RI04-D04-R03-R01: baseline-subtracted semantic donor qualification.

Prompt-prior-controlled directional causality, fresh FINAL, multi-slot,
complete-carrier restore.

Does not rewrite RI04-D04, R01, R02, or R03.
R03 remains SEMANTIC_DONOR_DIRECTION_FAILURE.
R02 remains SEMANTIC_EFFECT_COVERAGE_FAILURE.
R01 remains SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE.
D04 remains COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE.

Does not train a compiler, history->E writer, governance, distillation, or F.
Does not score MemoryTrap. Does not open 61000. Does not implement F12.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any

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
    ABSOLUTE_CROSSING_NOT_REQUIRED,
    CATASTROPHIC_DROP_FRAC,
    DEV_COMPILER_N_ANSWERS,
    DONOR_DIRECTION_PASS_FRAC,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    FINAL_IDS,
    FINAL_ROUTING_MIN,
    FIXTURES_PERMIT_LOAD16,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FORBIDDEN_RESTORE_FIELDS,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    MULTI_SLOT_BY_STRATUM,
    MULTI_SLOT_ROUTING_MIN,
    N_DONOR_DIRECTION_PAIRS,
    OPEN_SET_NULL_MIN,
    RANDOM_BIDIR_MAX,
    SELECTED_M,
    SHAM_ERASE_FNM_CONDITION_FRAC,
    STRATUM_POSITIVE_FRAC_MIN,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    UNMATCHED_BY_STRATUM,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    fresh_donor_direction_pairs,
    r02_r03_donor_direction_pairs,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import CLASS_C as RI03_D02_R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import CLASS_E as RI04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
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
    D04_EVIDENCE_COMMIT,
    R01_EVIDENCE_COMMIT,
    R01_REPORT_COMMIT,
    R02_EVIDENCE_COMMIT,
    R02_FROZEN_HASH_KEYS,
    R02_REPORT_COMMIT,
    RI04_D01_EVIDENCE_COMMIT,
    RI04_D02_EVIDENCE_COMMIT,
    RI04_D03_EVIDENCE_COMMIT,
    RI04_EVIDENCE_COMMIT,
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
    writer_readiness_design_only,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03 import (
    DIR_NAME as R03_DIR_NAME,
)
from pom_resa_full.g01_d01f4_ri04_d04_r03 import (
    reject_undeclared_restore_fields as _r03_reject_undeclared,
)
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI04-D04-R03-R01"
DIR_NAME = "G01_D01F4_RI04_D04_R03_R01_Baseline_Subtracted_Semantic_Donor_Qualification"

CLASS_A = "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
CLASS_B = "R03_EVIDENCE_PROVENANCE_INVALID"
CLASS_C = "FROZEN_READER_PROVENANCE_MISMATCH"
CLASS_D = "R03_PROMPT_PRIOR_DIAGNOSIS_NOT_REPRODUCED"
CLASS_E = "SEMANTIC_BASELINE_SUBTRACTED_DONOR_FAILURE"
CLASS_F = "SEMANTIC_FINAL_UTILITY_FAILURE"
CLASS_G = "SEMANTIC_FINAL_GENERALITY_FAILURE"
CLASS_H = "SEMANTIC_FINAL_IDENTIFIABILITY_FAILURE"
CLASS_I = "SEMANTIC_FINAL_CAUSAL_CONTROL_FAILURE"
CLASS_J = "SEMANTIC_MULTI_SLOT_ROUTING_FAILURE"
CLASS_K = "SEMANTIC_MULTI_SLOT_FUNCTIONAL_FAILURE"
CLASS_L = "SEMANTIC_MULTI_SLOT_CAUSAL_SURGERY_FAILURE"
CLASS_M = "SEMANTIC_READER_POM_BOUNDARY_FAILURE"
CLASS_N = "STATE_BUDGET_OR_HIDDEN_CARRIER_FAILURE"
CLASS_O = "INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION"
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
    CLASS_J,
    CLASS_K,
    CLASS_L,
    CLASS_M,
    CLASS_N,
    CLASS_O,
)

R03_EVIDENCE_COMMIT = "5ef5237543bc29c90ffda37b396823087e6ff6a3"
R03_REPORT_COMMIT = "cbbd1d5460eb97a102b064128e1cfedee080abed"
R03_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D04-R03): record sham-control semantics and compiler generality"
)
R03_PRIMARY_PRESERVED = R03_PRIMARY
R02_PRIMARY_PRESERVED = R02_PRIMARY

DECISION_RECORD_ID = "DR-2026-09-05-RESA-FULL-025"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-05-RESA-FULL-025_Baseline_Subtracted_Semantic_Donor_Qualification.md"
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
)

R03_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "donor_direction_results.csv",
    "donor_direction_gates.json",
    "summary.json",
    "provenance.json",
    "negligible_effect_registration.json",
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
    "r03_provenance_repair.json",
    "r03_directional_metric_audit.json",
    "directional_metric_registration.json",
    "r03_retrospective_directional_rescore.json",
    "fresh_directional_fixture_manifest.json",
    "fresh_directional_results.csv",
    "fresh_directional_gates.json",
    "donor_transplant_directionality.json",
    "final_semantic_partition_hashes.json",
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
    "hidden_carrier_audit.json",
    "ephemeral_state_audit.json",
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
        raise InvalidConfigError("F12 release freeze already triggered; R03-R01 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("R03-R01 is sealed to M=1")
    if DEV_COMPILER_N_ANSWERS == 2048:
        raise InvalidConfigError("n=8192 development compiler identity drifted")


def assert_compiler_sha256(observed: str) -> None:
    if observed == FORBIDDEN_COMPILER_N8192_SHA256:
        raise InvalidConfigError("D03 n=8192 development compiler must not be used")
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
    _r03_reject_undeclared(payload)
    forbidden = set(FORBIDDEN_RESTORE_FIELDS)
    carriers = payload.get("carriers")
    if isinstance(carriers, dict):
        for key in carriers:
            if str(key) in forbidden:
                raise UnknownStateFieldError(f"undeclared restore carrier field: {key}")
    for key in payload:
        if str(key) in forbidden:
            raise UnknownStateFieldError(f"undeclared restore field: {key}")


def signed_contrast(*, score_a: float, score_b: float) -> float:
    """Common signed axis: score(target_A) - score(target_B)."""
    return float(score_a) - float(score_b)


def memory_induced_movement(*, c_state: float, c_n: float, toward: str) -> float:
    """M_A = C_A - C_N; M_B = C_N - C_B. Same signed axis."""
    if toward == "A":
        return float(c_state) - float(c_n)
    if toward == "B":
        return float(c_n) - float(c_state)
    raise InvalidConfigError(f"unknown movement direction {toward}")


def donor_directional_movement(
    *,
    c_recipient: float,
    c_transplant: float,
    toward_donor: str,
) -> float:
    """D_AtoB = C_A - C_A<-B; D_BtoA = C_B<-A - C_B."""
    if toward_donor == "B":
        return float(c_recipient) - float(c_transplant)
    if toward_donor == "A":
        return float(c_transplant) - float(c_recipient)
    raise InvalidConfigError(f"unknown donor direction {toward_donor}")


def freeze_directional_metric_registration(*, epsilon_semantic: float) -> dict[str, Any]:
    return {
        "registered_before_new_outcomes": True,
        "subtracts_prompt_prior": True,
        "common_signed_axis": "C_X = score(A|X,Q) - score(B|X,Q)",
        "c_n": "score(A|N,Q) - score(B|N,Q)",
        "c_a": "score(A|E_A,Q) - score(B|E_A,Q)",
        "c_b": "score(A|E_B,Q) - score(B|E_B,Q)",
        "m_a": "C_A - C_N",
        "m_b": "C_N - C_B",
        "primary_requires_m_a_and_m_b_gt_epsilon": True,
        "does_not_require_c_a_gt_zero": True,
        "does_not_require_c_b_lt_zero": True,
        "absolute_preference_crossing_is_descriptive_only": ABSOLUTE_CROSSING_NOT_REQUIRED,
        "erase_compares_to_c_n_not_zero": True,
        "fnm_compares_to_c_n_not_zero": True,
        "sham_preserves_intact_contrast": True,
        "donor_uses_recipient_key_donor_value": True,
        "d_atob": "C_A - C_A<-B",
        "d_btoa": "C_B<-A - C_B",
        "pass_frac_min": DONOR_DIRECTION_PASS_FRAC,
        "sham_erase_fnm_condition_frac_min": SHAM_ERASE_FNM_CONDITION_FRAC,
        "random_bidir_max": RANDOM_BIDIR_MAX,
        "random_threshold_registered_before_outcomes": True,
        "r03_panel_cannot_qualify": True,
        "epsilon_semantic": float(epsilon_semantic),
        "epsilon_inherited_from_r03": True,
        "epsilon_not_recalibrated": True,
    }


def directional_pair_ok(
    *,
    c_n: float,
    c_a: float,
    c_b: float,
    c_a_from_b: float,
    c_b_from_a: float,
    c_erase_a: float,
    c_erase_b: float,
    c_fnm_a: float,
    c_fnm_b: float,
    c_sham_a: float,
    c_sham_b: float,
    c_rand_a: float,
    c_rand_b: float,
    epsilon_semantic: float,
) -> dict[str, Any]:
    eps = float(epsilon_semantic)
    m_a = memory_induced_movement(c_state=c_a, c_n=c_n, toward="A")
    m_b = memory_induced_movement(c_state=c_b, c_n=c_n, toward="B")
    d_atob = donor_directional_movement(c_recipient=c_a, c_transplant=c_a_from_b, toward_donor="B")
    d_btoa = donor_directional_movement(c_recipient=c_b, c_transplant=c_b_from_a, toward_donor="A")
    movement_ok = m_a > eps and m_b > eps
    donor_ok = d_atob > eps and d_btoa > eps
    sham_a_ok = abs(c_sham_a - c_a) <= eps
    sham_b_ok = abs(c_sham_b - c_b) <= eps
    erase_a_ok = abs(c_erase_a - c_n) <= eps
    erase_b_ok = abs(c_erase_b - c_n) <= eps
    fnm_a_ok = abs(c_fnm_a - c_n) <= eps
    fnm_b_ok = abs(c_fnm_b - c_n) <= eps
    m_rand_a = memory_induced_movement(c_state=c_rand_a, c_n=c_n, toward="A")
    m_rand_b = memory_induced_movement(c_state=c_rand_b, c_n=c_n, toward="B")
    random_coherent = m_rand_a > eps and m_rand_b > eps
    abs_cross = c_a > 0.0 and c_b < 0.0
    donor_mag = 0.5 * (abs(d_atob) + abs(d_btoa))
    half_a = abs(d_atob) >= 0.5 * abs(m_a) if abs(m_a) > 0 else False
    half_b = abs(d_btoa) >= 0.5 * abs(m_b) if abs(m_b) > 0 else False
    return {
        "c_n": float(c_n),
        "c_a": float(c_a),
        "c_b": float(c_b),
        "c_a_from_b": float(c_a_from_b),
        "c_b_from_a": float(c_b_from_a),
        "m_a": float(m_a),
        "m_b": float(m_b),
        "d_atob": float(d_atob),
        "d_btoa": float(d_btoa),
        "movement_ok": bool(movement_ok),
        "donor_ok": bool(donor_ok),
        "sham_a_ok": bool(sham_a_ok),
        "sham_b_ok": bool(sham_b_ok),
        "erase_a_ok": bool(erase_a_ok),
        "erase_b_ok": bool(erase_b_ok),
        "fnm_a_ok": bool(fnm_a_ok),
        "fnm_b_ok": bool(fnm_b_ok),
        "random_coherent": bool(random_coherent),
        "absolute_crossing": bool(abs_cross),
        "ok": bool(movement_ok and donor_ok),
        "does_not_require_absolute_zero_crossing": True,
        "same_signed_axis": True,
        "subtracts_prompt_prior": True,
        "erase_compared_to_c_n": True,
        "donor_moves_toward_donor_relative_to_recipient": True,
        "donor_movement_magnitude": float(donor_mag),
        "donor_half_effect_a": bool(half_a),
        "donor_half_effect_b": bool(half_b),
    }


def directional_gate(rows: list[dict[str, Any]], *, epsilon_semantic: float) -> dict[str, Any]:
    n = len(rows)
    n_move = sum(1 for r in rows if r.get("movement_ok"))
    n_donor = sum(1 for r in rows if r.get("donor_ok"))
    n_ok = sum(1 for r in rows if r.get("ok"))
    sham_conds = 2 * n
    erase_conds = 2 * n
    fnm_conds = 2 * n
    n_sham = sum(int(bool(r.get("sham_a_ok"))) + int(bool(r.get("sham_b_ok"))) for r in rows)
    n_erase = sum(int(bool(r.get("erase_a_ok"))) + int(bool(r.get("erase_b_ok"))) for r in rows)
    n_fnm = sum(int(bool(r.get("fnm_a_ok"))) + int(bool(r.get("fnm_b_ok"))) for r in rows)
    n_rand = sum(1 for r in rows if r.get("random_coherent"))
    n_cross = sum(1 for r in rows if r.get("absolute_crossing"))
    n_half = sum(1 for r in rows if r.get("donor_half_effect_a") and r.get("donor_half_effect_b"))
    move_frac = (n_move / n) if n else 0.0
    donor_frac = (n_donor / n) if n else 0.0
    ok_frac = (n_ok / n) if n else 0.0
    sham_frac = (n_sham / sham_conds) if sham_conds else 0.0
    erase_frac = (n_erase / erase_conds) if erase_conds else 0.0
    fnm_frac = (n_fnm / fnm_conds) if fnm_conds else 0.0
    random_frac = (n_rand / n) if n else 0.0
    thr = float(DONOR_DIRECTION_PASS_FRAC)
    cond_thr = float(SHAM_ERASE_FNM_CONDITION_FRAC)
    rand_max = float(RANDOM_BIDIR_MAX)
    mags_a = [float(r["m_a"]) for r in rows if "m_a" in r]
    mags_b = [float(r["m_b"]) for r in rows if "m_b" in r]
    d_mags = [float(r["d_atob"]) for r in rows if "d_atob" in r]
    d_mags_b = [float(r["d_btoa"]) for r in rows if "d_btoa" in r]
    return {
        "n": n,
        "n_movement_ok": n_move,
        "n_donor_ok": n_donor,
        "n_ok": n_ok,
        "movement_frac": move_frac,
        "donor_frac": donor_frac,
        "ok_frac": ok_frac,
        "sham_preserves_frac": sham_frac,
        "erase_returns_to_c_n_frac": erase_frac,
        "fnm_returns_to_c_n_frac": fnm_frac,
        "random_coherent_frac": random_frac,
        "absolute_crossing_frac": (n_cross / n) if n else 0.0,
        "donor_half_effect_frac": (n_half / n) if n else 0.0,
        "pass_frac_min": thr,
        "condition_frac_min": cond_thr,
        "random_bidir_max": rand_max,
        "mean_m_a": float(sum(mags_a) / len(mags_a)) if mags_a else None,
        "mean_m_b": float(sum(mags_b) / len(mags_b)) if mags_b else None,
        "mean_d_atob": float(sum(d_mags) / len(d_mags)) if d_mags else None,
        "mean_d_btoa": float(sum(d_mags_b) / len(d_mags_b)) if d_mags_b else None,
        "r03_panel_cannot_qualify": True,
        "ok": bool(
            n > 0
            and move_frac >= thr
            and donor_frac >= thr
            and ok_frac >= thr
            and sham_frac >= cond_thr
            and erase_frac >= cond_thr
            and fnm_frac >= cond_thr
            and random_frac < rand_max
        ),
        "epsilon_semantic": float(epsilon_semantic),
    }


def convert_r03_row_to_common_axis(row: dict[str, Any], *, c_n: float) -> dict[str, Any]:
    """R03 stored C_B on an inverted axis. Convert without rewriting R03 files."""
    c_a = float(row["c_a"])
    c_b_inverted = float(row["c_b"])
    c_b = -c_b_inverted
    c_a_from_b = float(row["c_a_donor_b"])
    c_erase_a = float(row["c_erase"])
    c_fnm_a = float(row["c_fnm"])
    return {
        "pair_id": row.get("pair_id"),
        "family": row.get("family"),
        "c_n": float(c_n),
        "c_a": c_a,
        "c_b": c_b,
        "c_a_from_b": c_a_from_b,
        "c_erase_a": c_erase_a,
        "c_fnm_a": c_fnm_a,
        "r03_c_b_was_inverted_axis": True,
        "m_a": memory_induced_movement(c_state=c_a, c_n=c_n, toward="A"),
        "m_b": memory_induced_movement(c_state=c_b, c_n=c_n, toward="B"),
        "d_atob": donor_directional_movement(
            c_recipient=c_a, c_transplant=c_a_from_b, toward_donor="B"
        ),
        "erase_minus_c_n": abs(c_erase_a - float(c_n)),
        "fnm_minus_c_n": abs(c_fnm_a - float(c_n)),
        "erase_near_zero": abs(c_erase_a) <= FROZEN_EPSILON_SEMANTIC,
        "fnm_near_zero": abs(c_fnm_a) <= FROZEN_EPSILON_SEMANTIC,
        "cannot_qualify_r03_r01": True,
    }


def prompt_prior_diagnosis(
    rows: list[dict[str, Any]], *, epsilon_semantic: float
) -> dict[str, Any]:
    n = len(rows)
    n_erase_n = sum(1 for r in rows if float(r["erase_minus_c_n"]) <= float(epsilon_semantic))
    n_fnm_n = sum(1 for r in rows if float(r["fnm_minus_c_n"]) <= float(epsilon_semantic))
    n_erase_zero = sum(1 for r in rows if r.get("erase_near_zero"))
    n_fnm_zero = sum(1 for r in rows if r.get("fnm_near_zero"))
    erase_to_n = (n_erase_n / n) if n else 0.0
    fnm_to_n = (n_fnm_n / n) if n else 0.0
    erase_to_zero = (n_erase_zero / n) if n else 0.0
    fnm_to_zero = (n_fnm_zero / n) if n else 0.0
    reproduced = bool(n > 0 and erase_to_n >= 0.75 and fnm_to_n >= 0.75 and erase_to_zero < 0.50)
    return {
        "n": n,
        "erase_returns_to_c_n_frac": erase_to_n,
        "fnm_returns_to_c_n_frac": fnm_to_n,
        "erase_near_zero_frac": erase_to_zero,
        "fnm_near_zero_frac": fnm_to_zero,
        "diagnosis": "C_ERASE≈C_N and C_FNM≈C_N rather than C_ERASE≈0",
        "reproduced": reproduced,
        "epsilon_semantic": float(epsilon_semantic),
    }


def load_r03_donor_direction_csv(*, root: Path | None = None) -> list[dict[str, Any]]:
    path = r03_dir(root=root) / "donor_direction_results.csv"
    if not path.is_file():
        raise InvalidConfigError(f"R03 donor_direction_results.csv missing at {path}")
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = []
        for rec in reader:
            parsed: dict[str, Any] = dict(rec)
            for key, value in rec.items():
                if key in {"pair_id", "family"}:
                    continue
                if value in {"True", "False"}:
                    parsed[key] = value == "True"
                else:
                    try:
                        parsed[key] = float(value)
                    except (TypeError, ValueError):
                        parsed[key] = value
            rows.append(parsed)
    return rows


def r03_panel_cannot_qualify(gate: dict[str, Any]) -> bool:
    return bool(gate.get("r03_panel_cannot_qualify") is True)


def classify_primary(
    *,
    r03_provenance_ok: bool,
    frozen_reader_ok: bool,
    leakage_or_contamination: bool,
    prompt_prior_diagnosis_ok: bool | None,
    directional_ok: bool | None,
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
    if not r03_provenance_ok:
        return CLASS_B
    if not frozen_reader_ok:
        return CLASS_C
    if leakage_or_contamination:
        return CLASS_O
    if prompt_prior_diagnosis_ok is not True:
        return CLASS_D
    if directional_ok is not True:
        return CLASS_E
    if final_utility_ok is not True:
        return CLASS_F
    if final_generality_ok is not True:
        return CLASS_G
    if final_identifiability_ok is not True:
        return CLASS_H
    if final_causal_ok is not True:
        return CLASS_I
    if semantic_multi_routing_ok is not True:
        return CLASS_J
    if semantic_multi_functional_ok is not True:
        return CLASS_K
    if semantic_multi_surgery_ok is not True:
        return CLASS_L
    if restore_ok is not True:
        return CLASS_M
    if census_ok is not True or hidden_carrier_ok is not True:
        return CLASS_N
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    adopts = primary == CLASS_A
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": adopts,
        "candidate_reader_status": "ACTIVE_CANDIDATE_READER" if adopts else "NOT_ADOPTED",
        "candidate_reader_name": READER_NAME if adopts else None,
        "active_candidate_reader": READER_NAME if adopts else None,
        "authorizes_history_to_e_semantic_writer": False,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_jeong_m6": False,
        "authorizes_admission_retention": False,
        "authorizes_history_conditioned_acquisition": False,
        "authorizes_context_distillation_training_in_r03_r01": False,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "r03_classification_unchanged": R03_PRIMARY_PRESERVED,
        "r02_classification_unchanged": R02_PRIMARY_PRESERVED,
        "r01_classification_unchanged": R01_PRIMARY,
        "d04_classification_unchanged": D04_PRIMARY,
        "earns_reader_state_interface_only": adopts,
        "does_not_earn_writer": True,
        "rationale": {
            CLASS_A: "reader/state interface qualified; writer not trained.",
            CLASS_B: "R03 evidence provenance could not be repaired; stop.",
            CLASS_C: "frozen reader architecture drifted from R03; stop.",
            CLASS_D: "R03 prompt-prior diagnosis was not reproduced; stop.",
            CLASS_E: "baseline-subtracted directional donor panel failed.",
            CLASS_F: "FINAL utility gates failed.",
            CLASS_G: "FINAL stratum generality failed.",
            CLASS_H: "FINAL identifiability CI did not exclude the negligible region.",
            CLASS_I: "FINAL causal controls failed.",
            CLASS_J: "multi-slot intended-slot routing or open-set NULL failed.",
            CLASS_K: "multi-slot aggregate utility failed or dropped catastrophically.",
            CLASS_L: "multi-slot causal surgery failed.",
            CLASS_M: "fresh-process restore failed.",
            CLASS_N: "state budget exceeded or hidden carrier required.",
            CLASS_O: "leakage or protocol violation; invalid.",
        }[primary],
        "writer_readiness": {
            "design_only": True,
            "not_written": not adopts,
            "reason": None if adopts else "reader_did_not_qualify",
        },
    }


def freeze_prospective_gates() -> dict[str, Any]:
    return {
        "registered_before_r03_r01_outcomes": True,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "epsilon_inherited_from_r03": True,
        "directional": freeze_directional_metric_registration(
            epsilon_semantic=FROZEN_EPSILON_SEMANTIC
        ),
        "final": {
            "routing_min": FINAL_ROUTING_MIN,
            "mean_delta_tf_min": TF_MEAN_DELTA_MIN,
            "positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": "> 0",
            "stratum_mean": "> 0",
            "stratum_positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
            "no_per_row_effect_bearing_coverage_gate": True,
        },
        "multi_slot": {
            "routing_min": MULTI_SLOT_ROUTING_MIN,
            "open_set_null_min": OPEN_SET_NULL_MIN,
            "catastrophic_drop_frac": CATASTROPHIC_DROP_FRAC,
            "fixtures_permit_load16": FIXTURES_PERMIT_LOAD16,
        },
        "n_fresh_directional_pairs": N_DONOR_DIRECTION_PAIRS,
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "r03_historical_primary_unchanged": R03_PRIMARY_PRESERVED,
        "r02_historical_primary_unchanged": R02_PRIMARY_PRESERVED,
        "r01_historical_primary_unchanged": R01_PRIMARY,
        "d04_historical_primary_unchanged": D04_PRIMARY,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "does_not_rescore_r03_as_pass": True,
        "subtracts_n_prompt_prior": True,
        "erase_fnm_compare_to_c_n_not_zero": True,
        "a_and_b_use_same_signed_axis": True,
        "donor_must_move_toward_donor_relative_to_recipient": True,
        "r03_panel_cannot_qualify_r03_r01": True,
        "absolute_zero_crossing_not_required": True,
        "direct_eopt_is_experimenter_oracle_not_amortized_writer": True,
        "does_not_authorize_history_to_e_writer": True,
        "does_not_authorize_f12": True,
    }


def partitions_disjoint() -> bool:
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
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
        MULTI_SLOT_IDS as R02_MULTI_SLOT_IDS,
    )
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
        UNMATCHED_IDS as R02_UNMATCHED_IDS,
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
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
        MULTI_SLOT_IDS as R03_MULTI_SLOT_IDS,
    )
    from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r03_holdout import (
        UNMATCHED_IDS as R03_UNMATCHED_IDS,
    )

    prior = (
        set(D04_EXPOSED_IDS)
        | set(R01_FINAL_IDS)
        | set(R01_CANARY_IDS)
        | set(R02_CALIBRATION_IDS)
        | set(R02_FINAL_IDS)
        | set(R02_MULTI_SLOT_IDS)
        | set(R02_UNMATCHED_IDS)
        | set(R03_CALIBRATION_IDS)
        | set(R03_DEVELOPMENT_IDS)
        | set(R03_FINAL_IDS)
        | set(R03_MULTI_SLOT_IDS)
        | set(R03_UNMATCHED_IDS)
    )
    if set(FINAL_IDS) & prior:
        return False
    for ids in MULTI_SLOT_BY_STRATUM.values():
        if set(ids) & prior:
            return False
    for ids in UNMATCHED_BY_STRATUM.values():
        if set(ids) & prior:
            return False
    return True


def fresh_pairs_disjoint_from_r03() -> bool:
    prior = {(p["query"], p["target_a"], p["target_b"]) for p in r02_r03_donor_direction_pairs()}
    fresh = {(p["query"], p["target_a"], p["target_b"]) for p in fresh_donor_direction_pairs()}
    return not (prior & fresh)


def freeze_directeopt_audit_contract() -> dict[str, Any]:
    return {
        "optimizer": "Adam",
        "steps": 40,
        "lr": 0.05,
        "init": "zero",
        "inherited_from_r01_r03": True,
        "budget_not_enlarged_adaptively": True,
        "stop_class_if_leakage": CLASS_O,
    }


def writer_readiness_note() -> dict[str, Any]:
    base = writer_readiness_design_only()
    return {
        **base,
        "design_only": True,
        "trained": False,
        "implemented": False,
        "preserves": {
            "A": "simple event-only RESA writer",
            "B": "Jeong-inspired state-dependent sparse write addressing",
            "C": "fully state-conditioned writer r=Read(E_old,H_C); v_new=f(H_C,r,S_old)",
        },
        "separate_controls": [
            "WRITE/NO_WRITE",
            "revision",
            "novelty/allocation",
            "retention",
        ],
        "does_not_train_any_writer_here": True,
    }


def assert_r03_r01_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    for commit, label in (
        (R03_EVIDENCE_COMMIT, "R03 evidence"),
        (R03_REPORT_COMMIT, "R03 report"),
        (R02_EVIDENCE_COMMIT, "R02 evidence"),
        (R02_REPORT_COMMIT, "R02 report"),
        (R01_EVIDENCE_COMMIT, "R01 evidence"),
        (D04_EVIDENCE_COMMIT, "D04 evidence"),
        (RI04_D03_EVIDENCE_COMMIT, "D03 evidence"),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} commit {commit} not in git history") from exc
    discovered = _discover_report(
        evidence=R03_EVIDENCE_COMMIT,
        subject=R03_REPORT_SUBJECT,
        label="RI04-D04-R03",
    )
    if discovered != R03_REPORT_COMMIT:
        raise InvalidConfigError(
            f"R03 report commit drifted: expected {R03_REPORT_COMMIT}, found {discovered}"
        )
    parent = _git("rev-parse", f"{R03_REPORT_COMMIT}^")
    if parent != R03_EVIDENCE_COMMIT:
        raise InvalidConfigError("R03 report parent is not the required evidence commit")
    _assert_primary(r03_dir() / "scientific_classification.json", R03_PRIMARY_PRESERVED, "R03")
    _assert_primary(r02_dir() / "scientific_classification.json", R02_PRIMARY_PRESERVED, "R02")
    _assert_primary(r01_dir() / "scientific_classification.json", R01_PRIMARY, "R01")
    _assert_primary(d04_dir() / "scientific_classification.json", D04_PRIMARY, "D04")
    if R01_FROZEN_TAU != FROZEN_TAU or R02_FROZEN_TAU != FROZEN_TAU or R03_FROZEN_TAU != FROZEN_TAU:
        raise InvalidConfigError("R03-R01 tau pin drifted from R01/R02/R03")
    if R01_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("R03-R01 compiler pin drifted from R01")
    if R02_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("R03-R01 compiler pin drifted from R02")
    if R03_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("R03-R01 compiler pin drifted from R03")
    r03_eps = json.loads(
        (r03_dir() / "negligible_effect_registration.json").read_text(encoding="utf-8")
    )
    if float(r03_eps["epsilon_semantic"]) != float(FROZEN_EPSILON_SEMANTIC):
        raise InvalidConfigError("inherited R03 epsilon_semantic drifted")
    return {
        "branch": branch,
        "head_commit": head,
        "r03_evidence_commit": R03_EVIDENCE_COMMIT,
        "r03_report_commit": R03_REPORT_COMMIT,
        "r03_report_parent": R03_EVIDENCE_COMMIT,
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
        "ri04_d02_primary": RI04_D02_PRIMARY,
        "ri04_d01_evidence_commit": RI04_D01_EVIDENCE_COMMIT,
        "ri04_d01_primary": RI04_D01_PRIMARY,
        "ri04_evidence_commit": RI04_EVIDENCE_COMMIT,
        "ri04_primary": RI04_PRIMARY,
        "ri03_primary": RI03_PRIMARY,
        "ri03_d01_primary": RI03_D01_PRIMARY,
        "ri03_d02_primary": RI03_D02_PRIMARY,
        "ri03_d02_r01_primary": RI03_D02_R01_PRIMARY,
        "ri03_d02_r02_primary": RI03_D02_R02_PRIMARY,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rewrite_r02": True,
        "does_not_rewrite_r03": True,
        "does_not_rescore_r03_as_pass": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
        "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
        "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
        "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
        "r03_provenance_ok": True,
    }


def r03_provenance_repair_record() -> dict[str, Any]:
    return {
        "scientific_computation_rerun": False,
        "r03_outputs_modified": False,
        "r03_rescored": False,
        "git_lock_observed_at_r03_r01_start": False,
        "active_git_process_using_index": False,
        "stale_index_lock_removed": False,
        "r03_evidence_already_committed": True,
        "r03_evidence_commit": R03_EVIDENCE_COMMIT,
        "r03_report_parent": R03_EVIDENCE_COMMIT,
        "r03_report_commit": R03_REPORT_COMMIT,
        "r03_primary_preserved": R03_PRIMARY_PRESERVED,
        "repair_status": "report_committed_from_existing_evidence",
    }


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
    "CLASS_J",
    "CLASS_K",
    "CLASS_L",
    "CLASS_M",
    "CLASS_N",
    "CLASS_O",
    "D04_DIR_NAME",
    "D04_REQUIRED_ARTIFACTS",
    "DECISION_RECORD_ID",
    "DECISION_RECORD_RELPATH",
    "DIR_NAME",
    "INSPECTED_DR_IDS",
    "R01_EVIDENCE_COMMIT",
    "R01_PRIMARY",
    "R02_EVIDENCE_COMMIT",
    "R02_FROZEN_HASH_KEYS",
    "R02_PRIMARY_PRESERVED",
    "R02_REPORT_COMMIT",
    "R03_EVIDENCE_COMMIT",
    "R03_PRIMARY_PRESERVED",
    "R03_REPORT_COMMIT",
    "R03_REQUIRED_ARTIFACTS",
    "REQUIRED_ARTIFACTS",
    "WORK_PACKAGE",
    "apply_state_preserving_sham",
    "assert_compiler_sha256",
    "assert_firewalls",
    "assert_frozen_tau",
    "assert_r03_r01_provenance",
    "bootstrap_mean_ci",
    "causal_erasure_ok",
    "ci_excludes_negligible",
    "classify_primary",
    "clone_episodic",
    "convert_r03_row_to_common_axis",
    "d04_dir",
    "directeopt_source_sha256",
    "directional_gate",
    "directional_pair_ok",
    "donor_directional_movement",
    "freeze_directeopt_audit_contract",
    "freeze_directional_metric_registration",
    "freeze_prospective_gates",
    "fresh_pairs_disjoint_from_r03",
    "identities_hash",
    "interpretation_corrections",
    "load_r03_donor_direction_csv",
    "memory_induced_movement",
    "next_stage_for",
    "no_memory_equivalent",
    "oracle_source_sha256",
    "out_dir",
    "partitions_disjoint",
    "prompt_prior_diagnosis",
    "r01_dir",
    "r02_dir",
    "r03_dir",
    "r03_panel_cannot_qualify",
    "r03_provenance_repair_record",
    "reject_undeclared_restore_fields",
    "ri04_d03_dir",
    "signed_contrast",
    "skip_row",
    "stratum_generality",
    "summarize_deltas",
    "utility_gate",
    "writer_readiness_note",
]
