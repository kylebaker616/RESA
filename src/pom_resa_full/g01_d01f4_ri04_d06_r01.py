"""G01-D01F4-RI04-D06-R01: independent confirmation of frozen OBJ0-C320.

Does not rewrite D05 or D06. Does not select C160. Does not run C640 or OBJ1.
Does not optimize canonical E, train a compiler, load n=8192, increase M,
change the norm ceiling, persist M=1 tokens, train a writer, implement
Jeong/M.6 or GradMem, train governance, score MemoryTrap, open 61000, or
implement F12.
"""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
from datetime import UTC, datetime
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
    EXPECTED_COMPILER_SHA256 as D06_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    EXPECTED_NORM_CEILING as D06_EXPECTED_NORM_CEILING,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_holdout import (
    FROZEN_TAU as D06_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    DONOR_DIRECTION_PASS_FRAC,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_NORM_CEILING,
    FAMILY_DIRECTION_PASS_FRAC,
    FAMILY_PASS_N,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_OBJ0_STEPS,
    FROZEN_TAU,
    LAMBDA_AGNOSTIC,
    LAMBDA_KL,
    LAMBDA_PREF,
    N_AGNOSTIC_PROBES,
    N_CONFIRM_HOLDOUT_PROBES,
    N_DIRECTION_PAIRS,
    N_STUDY_PROBES,
    ONE_STATE_PER_HISTORY,
    OVERALL_PASS_N,
    SELECTED_M,
    SELF_STUDY_INIT,
    SELF_STUDY_LR,
    TEACHER_KL_METHOD,
    confirmation_directional_pairs,
    construction_probes_for_side,
    pair_identity_material,
    partitions_disjoint,
    study_template_material,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report
from pom_resa_full.g01_d01f4_ri04_d04_r03_r01 import directional_gate
from pom_resa_full.g01_d01f4_ri04_d05 import CLASS_D as D05_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d05 import DIR_NAME as D05_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d05 import WORK_PACKAGE as D05_WORK_PACKAGE
from pom_resa_full.g01_d01f4_ri04_d05 import (
    directional_family_ok,
    full_context_gate,
    full_context_pair_ok,
    identities_hash,
    sha256_text,
    skip_row,
)
from pom_resa_full.g01_d01f4_ri04_d06 import CLASS_A as D06_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06 import DIR_NAME as D06_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d06 import WORK_PACKAGE as D06_WORK_PACKAGE
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file

WORK_PACKAGE = "G01-D01F4-RI04-D06-R01"
DIR_NAME = "G01_D01F4_RI04_D06_R01_Independent_Confirmation_Direct_M1_Semantic_Construction"

CLASS_A = "DIRECT_M1_SEMANTIC_CONSTRUCTION_QUALIFIED"
CLASS_B = "D06_R01_FULL_CONTEXT_CEILING_FAILURE"
CLASS_C = "M1_INDEPENDENT_CONFIRMATION_FAILURE"
CLASS_D = "M1_INDEPENDENT_SPECIFICITY_FAILURE"
CLASS_E = "FROZEN_ARCHITECTURE_PROVENANCE_MISMATCH"
CLASS_F = "INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION"
ALLOWED_CLASSES: tuple[str, ...] = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_F,
)

D06_EVIDENCE_COMMIT = "26046012c070345dac821b5c24869e1925032d43"
D06_REPORT_COMMIT = "0b8444bbea8427f9b3fae850ead1c3b3b8bb5992"
D06_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D06): record direct M=1 semantic construction localization"
)
D06_PRIMARY_PRESERVED = D06_PRIMARY
D05_EVIDENCE_COMMIT = "ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf"
D05_REPORT_COMMIT = "d5e07b45502b7df175da7209e680c83778ce28df"
D05_REPORT_SUBJECT = "docs(G01-D01F4-RI04-D05): record semantic state construction qualification"
D05_PRIMARY_PRESERVED = D05_PRIMARY

DECISION_RECORD_ID = "DR-2026-09-07-RESA-FULL-028"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-07-RESA-FULL-028_"
    "Independent_Confirmation_Direct_M1_Semantic_Construction.md"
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
    "DR-2026-09-07-RESA-FULL-027",
)

RECOVERY_DECISION_RECORD_ID = "DR-2026-09-08-RESA-FULL-029"
RECOVERY_DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-08-RESA-FULL-029_Infrastructure_Recovery_D06_R01_M1_Construction.md"
)
CHECKPOINT_AMENDMENT_DECISION_RECORD_ID = "DR-2026-09-09-RESA-FULL-030"
CHECKPOINT_AMENDMENT_DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-09-RESA-FULL-030_Crash_Safe_C320_Construction_Checkpointing.md"
)
RECOVERY_INSPECTED_DR_IDS: tuple[str, ...] = (
    *INSPECTED_DR_IDS,
    DECISION_RECORD_ID,
)
CHECKPOINT_AMENDMENT_INSPECTED_DR_IDS: tuple[str, ...] = (
    *RECOVERY_INSPECTED_DR_IDS,
    RECOVERY_DECISION_RECORD_ID,
)
M1_CONSTRUCTION_IN_PROGRESS = "M1_CONSTRUCTION_IN_PROGRESS"
PARTIAL_CONFIRMATION_EXPOSURE = "PARTIAL_CONFIRMATION_EXPOSURE_REQUIRES_RECOVERY_DR_REVIEW"
RECOVERY_DATA_INTEGRITY_FAILURE = "RECOVERY_DATA_INTEGRITY_FAILURE"
INTERRUPTED_RUNNER_SHA256 = "1973f3678e7dcbc87f05e6414fba14da3853d9a335cf1a4af38a7693e20b6687"
INTERRUPTED_RUN_LOG_SHA256 = "671a134913ff2575702d8464fd59371495ca0eb6132dc368477d64ca71cdcbfd"
INTERRUPTED_FILE_SHA256: dict[str, str] = {
    "registration.json": "507eb70248b0d6591e3d7c088024349f2811962c04c24f9b7db8e58cff6e41a7",
    "confirmation_fixture_manifest.json": (
        "aadc01c034b8e08d9551475c562bcb952df205a4fd3da5cfa0d0c189bb530139"
    ),
    "confirmation_partition_hashes.json": (
        "a4b4da28c395d6ababf7fd0f98cc79167c79f622f4adf941875eb30d69f38f34"
    ),
    "frozen_obj0_c320_registration.json": (
        "82439e9005130cf23ab88fb78eacdf58c48b7378783bd2726bca2e24febab1de"
    ),
}
INTERRUPTED_FULL_CONTEXT_CSV_SHA256 = (
    "6f88347432022e4f31bb486cfa1a4a8a7d96e5b3482138c946e3ddc5c86d0dc8"
)
INTERRUPTED_FULL_CONTEXT_GATES_SHA256 = (
    "466f398b69d5f6e6c68543d15a5457c111a2f8b48f93caab88c40dbc5405f10c"
)
INTERRUPTED_IDENTITIES_SHA256 = "b0eeea4bd54b6ce72f1c6c9f0a9c0525783403c264a86c9e794b165c4525a68c"
INTERRUPTED_PARTITION_SHA256: dict[str, str] = {
    "histories_sha256": INTERRUPTED_IDENTITIES_SHA256,
    "study_templates_sha256": "5ea960ae4671ce668cb7154fc58a1fe2e582168004c9f515f79ab91ab3c85579",
    "agnostic_probes_sha256": "aa538a2fedbd95cdd69b596eab2741d87a758422cf813db58ef6815c1487df79",
    "confirm_holdout_probes_sha256": (
        "950bac66ff79ce8043302d2693581fb94bdadbcd0895776c39ad0feb71523385"
    ),
    "semantic_targets_sha256": "26cfec4ad565a4b171550957c852e5a26401c8aeec2986fd64551743c2752b35",
}
CONFIRMATION_RESULT_ARTIFACTS: tuple[str, ...] = (
    "confirmation_scoring_opened.json",
    "confirmation_results.csv",
    "confirmation_gates.json",
    "confirmation_family_summary.json",
    "multi_question_fidelity.json",
    "semantic_probe_category_summary.json",
    "sham_controls.csv",
    "empirical_real_state_controls.csv",
    "empirical_specificity_test.json",
    "scientific_classification.json",
)
PARTIAL_STATE_SUFFIXES: tuple[str, ...] = (".pt", ".pth", ".bin", ".safetensors", ".ckpt")
RECOVERY_ARTIFACTS: tuple[str, ...] = (
    "infrastructure_recovery_record.json",
    "recovery_decision_record_pin.json",
    "checkpoint_amendment_decision_record_pin.json",
    "interrupted_run.log",
    "interrupted_run_reconnect.log",
    "interrupted_provenance.json",
    "construction_checkpoint_manifest.json",
    "planned_stop_checkpointing_amendment.json",
)
LOG_EXPOSURE_MARKERS: tuple[str, ...] = (
    "TASK 4: open CONFIRM_HOLDOUT",
    "TASK 4 confirmation",
    "confirmation scoring",
    "confirmation_results",
    "confirmation_gates",
)

D05_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "summary.json",
    "provenance.json",
)
D06_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "summary.json",
    "provenance.json",
    "selected_construction_procedure.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "provenance.json",
    "confirmation_fixture_manifest.json",
    "confirmation_partition_hashes.json",
    "full_context_confirmation.csv",
    "full_context_confirmation_gates.json",
    "frozen_obj0_c320_registration.json",
    "construction_diagnostics.csv",
    "confirmation_results.csv",
    "confirmation_gates.json",
    "confirmation_family_summary.json",
    "multi_question_fidelity.json",
    "semantic_probe_category_summary.json",
    "sham_controls.csv",
    "empirical_real_state_controls.csv",
    "empirical_specificity_test.json",
    "token_geometry_replication.json",
    "optimization_diagnostics.json",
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
    "DEV_HOLDOUT",
    "obj0_c160",
    "OBJ0_C1_STEPS",
    "OBJ0_C3_STEPS",
    "OBJ1_STEPS",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def d05_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D05_DIR_NAME


def d06_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D06_DIR_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; D06-R01 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("D06-R01 is sealed to M=1")
    if float(FROZEN_EPSILON_SEMANTIC) != 0.001:
        raise InvalidConfigError("epsilon_semantic drifted")
    if float(FROZEN_TAU) != float(D05_FROZEN_TAU) or float(FROZEN_TAU) != float(D06_FROZEN_TAU):
        raise InvalidConfigError("D06-R01 tau pin drifted from D05/D06")
    if EXPECTED_COMPILER_SHA256 != D05_EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D06-R01 compiler pin drifted from D05")
    if EXPECTED_COMPILER_SHA256 != D06_EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D06-R01 compiler pin drifted from D06")
    if abs(float(EXPECTED_NORM_CEILING) - float(D06_EXPECTED_NORM_CEILING)) > 1.0e-9:
        raise InvalidConfigError("D06-R01 norm ceiling drifted from D06")


def assert_norm_ceiling(observed: float) -> None:
    if abs(float(observed) - float(EXPECTED_NORM_CEILING)) > 1.0e-5:
        raise InvalidConfigError(
            f"norm ceiling drifted: expected {EXPECTED_NORM_CEILING}, found {observed}"
        )


def assert_m_is_one(n_tokens: int) -> None:
    if int(n_tokens) != 1:
        raise InvalidConfigError(f"D06-R01 is sealed to M=1, found M={n_tokens}")


def assert_exactly_c320(steps: int) -> None:
    if int(steps) != int(FROZEN_OBJ0_STEPS):
        raise InvalidConfigError(
            f"D06-R01 is sealed to exactly {FROZEN_OBJ0_STEPS} steps, found {steps}"
        )


def assert_no_c160_selection(selected_steps: int) -> None:
    if int(selected_steps) == 160:
        raise InvalidConfigError("D06-R01 forbids C160 checkpoint selection")


def assert_n8192_cannot_load(observed_sha256: str) -> None:
    if observed_sha256 == FORBIDDEN_COMPILER_N8192_SHA256:
        raise InvalidConfigError("D03 n=8192 development compiler must not be used")


def assert_compiler_hashed_only(observed: str) -> None:
    assert_n8192_cannot_load(observed)
    if observed != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError(
            f"frozen compiler SHA-256 drifted: expected {EXPECTED_COMPILER_SHA256}, "
            f"found {observed}"
        )


def freeze_obj0_c320_registration() -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "objective": "OBJ0_EXACT_D05_SELF_STUDY",
        "frozen_from": "D06_OBJ0_C320",
        "n_study_probes": N_STUDY_PROBES,
        "n_agnostic_probes": N_AGNOSTIC_PROBES,
        "n_confirm_holdout_probes": N_CONFIRM_HOLDOUT_PROBES,
        "lambda_kl": LAMBDA_KL,
        "lambda_pref": LAMBDA_PREF,
        "lambda_agnostic": LAMBDA_AGNOSTIC,
        "optimizer": "adam",
        "learning_rate": SELF_STUDY_LR,
        "initialization": SELF_STUDY_INIT,
        "norm_ceiling": EXPECTED_NORM_CEILING,
        "m": SELECTED_M,
        "steps": FROZEN_OBJ0_STEPS,
        "exactly_320": True,
        "no_c160_selection": True,
        "no_c640": True,
        "no_obj1": True,
        "no_checkpoint_selection": True,
        "no_early_stopping": True,
        "no_adaptive_extension": True,
        "confirm_holdout_excluded_from_optimization": True,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "teacher_kl_method": TEACHER_KL_METHOD,
        "no_construction_tuning": True,
    }


def practical_confirm_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inherited = directional_gate(rows, epsilon_semantic=FROZEN_EPSILON_SEMANTIC)
    family = directional_family_ok(rows)
    n = len(rows)
    n_ok = sum(1 for r in rows if r.get("movement_ok"))
    frac = float(inherited["movement_frac"])
    overall_ok = n_ok >= int(OVERALL_PASS_N) and frac >= float(DONOR_DIRECTION_PASS_FRAC)
    family_ok = bool(family["ok"])
    family_n_ok = True
    family_counts: dict[str, dict[str, int]] = {}
    families: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        families.setdefault(str(row.get("family")), []).append(row)
    for name, items in families.items():
        n_fam_ok = sum(1 for r in items if r.get("movement_ok"))
        family_counts[name] = {"n": len(items), "n_ok": n_fam_ok}
        if n_fam_ok < int(FAMILY_PASS_N):
            family_n_ok = False
    return {
        **inherited,
        "family": family,
        "family_counts": family_counts,
        "n": n,
        "n_movement_ok": n_ok,
        "movement_frac": frac,
        "pass_frac_min": DONOR_DIRECTION_PASS_FRAC,
        "overall_requires_n": OVERALL_PASS_N,
        "family_requires_n": FAMILY_PASS_N,
        "family_frac_min": FAMILY_DIRECTION_PASS_FRAC,
        "overall_ok": overall_ok,
        "family_ok": bool(family_ok and family_n_ok),
        "ok": bool(overall_ok and family_ok and family_n_ok),
        "random_is_diagnostic_not_gate": True,
        "positive_mean_cannot_substitute": True,
    }


def _binom_cdf_le(k: int, n: int, p: float) -> float:
    if n < 0 or k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0 if k < n else 1.0
    q = 1.0 - p
    term = q**n
    total = term
    for i in range(k):
        term *= (n - i) * p / ((i + 1) * q)
        total += term
    return float(min(1.0, max(0.0, total)))


def exact_binomial_ci(k: int, n: int, *, alpha: float = 0.05) -> dict[str, float]:
    kk = int(k)
    nn = int(n)
    if nn <= 0:
        return {"lo": 0.0, "hi": 0.0, "k": 0.0, "n": 0.0, "alpha": float(alpha)}
    if kk <= 0:
        lo = 0.0
    else:
        target = float(alpha) / 2.0

        def _lo_fn(p: float) -> float:
            return (1.0 - _binom_cdf_le(kk - 1, nn, p)) - target

        a, b = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (a + b)
            if _lo_fn(mid) > 0.0:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)
    if kk >= nn:
        hi = 1.0
    else:
        target = float(alpha) / 2.0

        def _hi_fn(p: float) -> float:
            return _binom_cdf_le(kk, nn, p) - target

        a, b = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (a + b)
            if _hi_fn(mid) > 0.0:
                b = mid
            else:
                a = mid
        hi = 0.5 * (a + b)
    return {
        "lo": float(lo),
        "hi": float(hi),
        "k": float(kk),
        "n": float(nn),
        "alpha": float(alpha),
        "method": 1.0,
    }


def classify_primary(
    *,
    frozen_reader_ok: bool,
    leakage_or_contamination: bool,
    full_context_ok: bool | None,
    confirmation_ok: bool | None,
    specificity_ok: bool | None,
) -> str:
    if not frozen_reader_ok:
        return CLASS_E
    if leakage_or_contamination:
        return CLASS_F
    if full_context_ok is not True:
        return CLASS_B
    if confirmation_ok is not True:
        return CLASS_C
    if specificity_ok is not True:
        return CLASS_D
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    qualified = primary == CLASS_A
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": False,
        "candidate_reader_status": "NOT_ADOPTED",
        "qualifies_direct_m1_construction_procedure_only": qualified,
        "authorizes_d07_compact_e_localization": qualified,
        "authorizes_compact_e_in_this_package": False,
        "authorizes_history_to_e_semantic_writer": False,
        "authorizes_governance_training": False,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_jeong_m6": False,
        "authorizes_admission_retention": False,
        "authorizes_history_conditioned_acquisition": False,
        "authorizes_m_gt1": False,
        "authorizes_compiler_training": False,
        "does_not_rewrite_d05": True,
        "does_not_rewrite_d06": True,
        "does_not_rescore_d05_as_pass": True,
        "does_not_rescore_d06": True,
        "d05_classification_unchanged": D05_PRIMARY_PRESERVED,
        "d06_classification_unchanged": D06_PRIMARY_PRESERVED,
        "d07_design_only": {
            "work_package": "G01-D01F4-RI04-D07",
            "title": "COMPACT-E LOCALIZATION",
            "freeze_qualified_obj0_c320_target": qualified,
            "compare": [
                "DIRECT M1 (this qualified ceiling)",
                "canonical E.value -> frozen D03 compiler -> M=1",
            ],
            "if_compact_e_fails": (
                "open the already designed behavioral-imitation localization "
                "before training a new compiler"
            ),
            "do_not_run_here": True,
        },
        "rationale": {
            CLASS_A: (
                "Independent confirmation passed practical directional and empirical "
                "specificity gates. Direct M=1 construction is qualified. Compact E "
                "remains closed until D07."
            ),
            CLASS_B: "independent 64-pair full-context teacher ceiling failed; stop.",
            CLASS_C: "frozen OBJ0-C320 failed independent confirmation directional gate.",
            CLASS_D: "practical confirmation passed but empirical specificity failed.",
            CLASS_E: "frozen reader/tokenizer/insertion/M/norm/epsilon mismatch; stop.",
            CLASS_F: "data leakage or protocol violation.",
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


def assert_d06_r01_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    for commit, label in (
        (D05_EVIDENCE_COMMIT, "D05 evidence"),
        (D05_REPORT_COMMIT, "D05 report"),
        (D06_EVIDENCE_COMMIT, "D06 evidence"),
        (D06_REPORT_COMMIT, "D06 report"),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} commit {commit} not in git history") from exc
    discovered_d06 = _discover_report(
        evidence=D06_EVIDENCE_COMMIT,
        subject=D06_REPORT_SUBJECT,
        label="RI04-D06",
    )
    if discovered_d06 != D06_REPORT_COMMIT:
        raise InvalidConfigError(
            f"D06 report commit drifted: expected {D06_REPORT_COMMIT}, found {discovered_d06}"
        )
    parent = _git("rev-parse", f"{D06_REPORT_COMMIT}^")
    if parent != D06_EVIDENCE_COMMIT:
        raise InvalidConfigError("D06 report parent is not the required evidence commit")
    discovered_d05 = _discover_report(
        evidence=D05_EVIDENCE_COMMIT,
        subject=D05_REPORT_SUBJECT,
        label="RI04-D05",
    )
    if discovered_d05 != D05_REPORT_COMMIT:
        raise InvalidConfigError(
            f"D05 report commit drifted: expected {D05_REPORT_COMMIT}, found {discovered_d05}"
        )
    _assert_primary(d05_dir() / "scientific_classification.json", D05_PRIMARY_PRESERVED, "D05")
    _assert_primary(d06_dir() / "scientific_classification.json", D06_PRIMARY_PRESERVED, "D06")
    pin = pin_payload()
    if pin["repository_model_id"] != QWEN3_8B_MODEL_ID:
        raise InvalidConfigError("Qwen model id drifted")
    if pin["revision"] != QWEN3_8B_REVISION:
        raise InvalidConfigError("Qwen revision drifted")
    if pin["tokenizer_revision"] != QWEN3_8B_TOKENIZER_REVISION:
        raise InvalidConfigError("tokenizer revision drifted")
    if not partitions_disjoint():
        raise InvalidConfigError("D06-R01 identities collide with prior semantic sets")
    return {
        "branch": branch,
        "head_commit": head,
        "d06_evidence_commit": D06_EVIDENCE_COMMIT,
        "d06_report_commit": D06_REPORT_COMMIT,
        "d06_report_parent": D06_EVIDENCE_COMMIT,
        "d06_primary_preserved": D06_PRIMARY_PRESERVED,
        "d06_work_package": D06_WORK_PACKAGE,
        "d05_evidence_commit": D05_EVIDENCE_COMMIT,
        "d05_report_commit": D05_REPORT_COMMIT,
        "d05_primary_preserved": D05_PRIMARY_PRESERVED,
        "d05_work_package": D05_WORK_PACKAGE,
        "does_not_rewrite_d05": True,
        "does_not_rewrite_d06": True,
        "does_not_rescore_d05_as_pass": True,
        "does_not_rescore_d06": True,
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
        "frozen_obj0_steps": FROZEN_OBJ0_STEPS,
        "d06_r01_provenance_ok": True,
    }


def construction_excludes_holdouts(pair: dict[str, Any]) -> bool:
    for side in ("A", "B"):
        for probe in construction_probes_for_side(pair, side=side):
            ns = str(probe.get("namespace"))
            if ns in {"DEV_HOLDOUT", "LOCAL_FINAL_HOLDOUT", "FINAL_HOLDOUT", "CONFIRM_HOLDOUT"}:
                return False
    return True


def compiled_reader_absent_from_source(source: str) -> bool:
    return not any(token in source for token in FORBIDDEN_RUNNER_TOKENS)


def d06_obj0_source_sha256() -> str:
    from pom_resa_full.g01_d01f4_ri04_d06_run import _obj0_step_loss

    return sha256_text(inspect.getsource(_obj0_step_loss))


def not_reached(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    return float(ordered[len(ordered) // 2])


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def expected_confirmation_fixture_payloads() -> dict[str, Any]:
    pairs = list(confirmation_directional_pairs())
    probe_manifest = [study_template_material(p) for p in pairs]
    identities = identities_hash([pair_identity_material(p) for p in pairs])
    manifest = {
        "n_pairs": len(pairs),
        "hashed_before_scoring": True,
        "identities_sha256": identities,
        "pairs": [pair_identity_material(p) for p in pairs],
        "q_final_excluded_from_construction": True,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "no_dev_namespace": True,
        "failed_fixtures_cannot_be_removed": True,
    }
    partitions = {
        "histories_sha256": identities,
        "study_templates_sha256": identities_hash(probe_manifest),
        "agnostic_probes_sha256": identities_hash(
            [
                {"kind": p["kind"], "query": p["query"]}
                for p in probe_manifest[0]["context_agnostic"]
            ]
            if probe_manifest
            else []
        ),
        "confirm_holdout_probes_sha256": identities_hash(
            [
                {"pair_id": p["pair_id"], "confirm": p.get("confirm_holdout_a")}
                for p in probe_manifest
            ]
        ),
        "semantic_targets_sha256": identities_hash(
            [{"a": p["target_a"], "b": p["target_b"]} for p in pairs]
        ),
        "hashed_before_scoring": True,
        "disjoint_from_prior_semantic_sets": True,
        "no_dev_namespace": True,
    }
    return {
        "pairs": pairs,
        "probe_manifest": probe_manifest,
        "manifest": manifest,
        "partitions": partitions,
        "frozen_obj0": freeze_obj0_c320_registration(),
    }


def recovery_orchestration_flags() -> dict[str, bool]:
    return {
        "load_frozen_fixture_manifest": True,
        "skip_completed_teacher_scoring": True,
        "reconstruct_every_m1_state_from_zero": True,
        "reuse_valid_complete_c320_checkpoints": True,
        "confirm_holdout_access_during_construction": False,
        "reuse_partial_construction_states": False,
        "open_confirm_holdout_only_after_construction": True,
        "does_not_change_scientific_thresholds": True,
    }


def interruption_artifacts_present(artifact_dir: Path) -> bool:
    return (artifact_dir / "confirmation_fixture_manifest.json").is_file() and not (
        artifact_dir / "confirmation_scoring_opened.json"
    ).is_file()


def complete_checkpoint_count_from_manifest(artifact_dir: Path) -> int:
    path = artifact_dir / "construction_checkpoint_manifest.json"
    if not path.is_file():
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return 0
    states = payload.get("states") or {}
    if not isinstance(states, dict):
        return 0
    return sum(
        1 for row in states.values() if isinstance(row, dict) and row.get("status") == "COMPLETE"
    )


def _read_log_text(artifact_dir: Path) -> str:
    chunks: list[str] = []
    names = sorted({p.name for p in artifact_dir.glob("interrupted_run*.log")})
    names.append("run.log")
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        path = artifact_dir / name
        if path.is_file():
            chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


def _confirmation_exposure_hits(artifact_dir: Path, log_text: str) -> list[str]:
    hits: list[str] = []
    for name in CONFIRMATION_RESULT_ARTIFACTS:
        if (artifact_dir / name).is_file():
            hits.append(f"artifact:{name}")
    for marker in LOG_EXPOSURE_MARKERS:
        if marker in log_text:
            hits.append(f"log:{marker}")
    return hits


def classify_d06_r01_interruption(
    artifact_dir: Path, *, runner_source: str | None = None
) -> dict[str, Any]:
    log_text = _read_log_text(artifact_dir)
    hits = _confirmation_exposure_hits(artifact_dir, log_text)
    train_src = runner_source or ""
    run_path = repo_root() / "src/pom_resa_full/g01_d01f4_ri04_d06_r01_run.py"
    if "def train_frozen_obj0_c320" not in train_src and run_path.is_file():
        train_src = run_path.read_text(encoding="utf-8")
    construction_body = train_src
    if "def train_frozen_obj0_c320" in train_src:
        construction_body = train_src.split("def train_frozen_obj0_c320", 1)[-1].split("\ndef ", 1)[
            0
        ]
    if "confirm_holdout_probes_for_side" in construction_body:
        hits.append("construction_fn:confirm_holdout_probes_for_side")
    confirm_opened = bool(hits)
    full_context_ok = False
    gates_path = artifact_dir / "full_context_confirmation_gates.json"
    if gates_path.is_file():
        gates = json.loads(gates_path.read_text(encoding="utf-8"))
        full_context_ok = bool(gates.get("ok")) and float(gates.get("frac") or 0.0) == 0.984375
    task3 = "TASK 3: frozen M=1 OBJ0 construction" in log_text
    task4 = "TASK 4: open CONFIRM_HOLDOUT" in log_text
    construction_done = (artifact_dir / "construction_diagnostics.csv").is_file()
    n_ckpt = complete_checkpoint_count_from_manifest(artifact_dir)
    if confirm_opened:
        raise InvalidConfigError(PARTIAL_CONFIRMATION_EXPOSURE)
    if not (full_context_ok and task3 and not task4):
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if construction_done and n_ckpt < (N_DIRECTION_PAIRS * 2):
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    return {
        "interruption_class": M1_CONSTRUCTION_IN_PROGRESS,
        "confirm_holdout_opened": False,
        "confirmation_exposure": False,
        "last_durable_scientific_stage": ("full-context teacher ceiling complete and passed"),
        "interrupted_stage": "frozen M=1 OBJ0-C320 construction",
        "full_context_ok": True,
        "full_context_frac": 0.984375,
        "task3_started": True,
        "task4_reached": False,
        "exposure_hits": hits,
    }


def verify_d06_r01_frozen_integrity(artifact_dir: Path) -> dict[str, Any]:
    expected = expected_confirmation_fixture_payloads()
    file_hashes: dict[str, str] = {}
    for name, pinned in INTERRUPTED_FILE_SHA256.items():
        path = artifact_dir / name
        if not path.is_file():
            raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
        digest = sha256_file(path)
        file_hashes[name] = digest
        if digest != pinned:
            raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    manifest = json.loads(
        (artifact_dir / "confirmation_fixture_manifest.json").read_text(encoding="utf-8")
    )
    partitions = json.loads(
        (artifact_dir / "confirmation_partition_hashes.json").read_text(encoding="utf-8")
    )
    frozen = json.loads(
        (artifact_dir / "frozen_obj0_c320_registration.json").read_text(encoding="utf-8")
    )
    registration = json.loads((artifact_dir / "registration.json").read_text(encoding="utf-8"))
    if manifest != expected["manifest"]:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if partitions != expected["partitions"]:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if frozen != expected["frozen_obj0"]:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if manifest["identities_sha256"] != INTERRUPTED_IDENTITIES_SHA256:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    for key, pinned in INTERRUPTED_PARTITION_SHA256.items():
        if partitions.get(key) != pinned:
            raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    pair_ids = [str(p["pair_id"]) for p in manifest["pairs"]]
    if "d06r01-instruction_state-15" not in pair_ids or len(pair_ids) != N_DIRECTION_PAIRS:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if registration.get("decision_record_id") != DECISION_RECORD_ID:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if int(registration.get("frozen_obj0_steps") or 0) != FROZEN_OBJ0_STEPS:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if int(registration.get("selected_m") or 0) != SELECTED_M:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    csv_path = artifact_dir / "full_context_confirmation.csv"
    gates_path = artifact_dir / "full_context_confirmation_gates.json"
    if not csv_path.is_file() or not gates_path.is_file():
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    csv_sha = sha256_file(csv_path)
    gates_sha = sha256_file(gates_path)
    if csv_sha != INTERRUPTED_FULL_CONTEXT_CSV_SHA256:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    if gates_sha != INTERRUPTED_FULL_CONTEXT_GATES_SHA256:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    csv_text = csv_path.read_text(encoding="utf-8")
    if "d06r01-instruction_state-15" not in csv_text:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    return {
        "ok": True,
        "file_sha256": file_hashes,
        "identities_sha256": INTERRUPTED_IDENTITIES_SHA256,
        "partition_sha256": dict(INTERRUPTED_PARTITION_SHA256),
        "full_context_csv_sha256": csv_sha,
        "full_context_gates_sha256": gates_sha,
        "instruction_state_15_retained": True,
        "n_pairs": N_DIRECTION_PAIRS,
    }


def audit_d06_r01_partial_construction(artifact_dir: Path) -> dict[str, Any]:
    found: list[str] = []
    if artifact_dir.is_dir():
        for path in artifact_dir.rglob("*"):
            if not path.is_file():
                continue
            if "recovery_checkpoints" in path.parts:
                continue
            if path.suffix.lower() in PARTIAL_STATE_SUFFIXES:
                found.append(str(path.relative_to(artifact_dir)))
            if path.name in {"construction_diagnostics.csv", "optimization_diagnostics.json"}:
                found.append(path.name)
    return {
        "durable_partial_states": found,
        "reuse_partial_states": False,
        "restart_all_histories_from_zero": True,
        "reuse_complete_c320_checkpoints": True,
    }


def prepare_d06_r01_infrastructure_recovery(
    artifact_dir: Path, *, runner_source: str | None = None
) -> dict[str, Any]:
    classification = classify_d06_r01_interruption(artifact_dir, runner_source=runner_source)
    integrity = verify_d06_r01_frozen_integrity(artifact_dir)
    audit = audit_d06_r01_partial_construction(artifact_dir)
    if audit["durable_partial_states"]:
        for rel in list(audit["durable_partial_states"]):
            path = artifact_dir / rel
            if path.is_file() and path.suffix.lower() in PARTIAL_STATE_SUFFIXES:
                path.unlink()
        audit = audit_d06_r01_partial_construction(artifact_dir)
        if any(name.endswith(PARTIAL_STATE_SUFFIXES) for name in audit["durable_partial_states"]):
            raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    interrupted_log = artifact_dir / "interrupted_run.log"
    live_log = artifact_dir / "run.log"
    reconnect_log = artifact_dir / "interrupted_run_reconnect.log"
    if interrupted_log.is_file() and live_log.is_file():
        live_sha = sha256_file(live_log)
        if live_sha != INTERRUPTED_RUN_LOG_SHA256 and not reconnect_log.is_file():
            shutil.copy2(live_log, reconnect_log)
    if interrupted_log.is_file():
        if sha256_file(interrupted_log) != INTERRUPTED_RUN_LOG_SHA256:
            raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    elif live_log.is_file():
        if sha256_file(live_log) != INTERRUPTED_RUN_LOG_SHA256:
            raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
        shutil.copy2(live_log, interrupted_log)
        if sha256_file(interrupted_log) != INTERRUPTED_RUN_LOG_SHA256:
            raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    else:
        raise InvalidConfigError(RECOVERY_DATA_INTEGRITY_FAILURE)
    provenance_src = artifact_dir / "provenance.json"
    if provenance_src.is_file():
        interrupted_prov = artifact_dir / "interrupted_provenance.json"
        if not interrupted_prov.is_file():
            shutil.copy2(provenance_src, interrupted_prov)
    flags = recovery_orchestration_flags()
    timestamp = datetime.now(UTC).isoformat()
    subsequent: dict[str, Any] | None = None
    if reconnect_log.is_file():
        subsequent = {
            "cause": "RunPod connection loss during recovered OBJ0-C320 construction",
            "reconnect_run_log": "interrupted_run_reconnect.log",
            "reconnect_run_log_sha256": sha256_file(reconnect_log),
            "confirm_holdout_opened": False,
            "restart_all_histories_from_zero": True,
        }
    return {
        "cause": "RunPod pod terminated due account balance exhaustion.",
        "persistence": "network volume survived.",
        "subsequent_infrastructure_interruption": subsequent,
        "recovery_decision_record_id": RECOVERY_DECISION_RECORD_ID,
        "scientific_decision_record_id": DECISION_RECORD_ID,
        "recovery_start_timestamp": timestamp,
        "interrupted_run_log_sha256": INTERRUPTED_RUN_LOG_SHA256,
        "interrupted_runner_sha256": INTERRUPTED_RUNNER_SHA256,
        "classification": classification,
        "integrity": integrity,
        "audit": audit,
        "does_not_change_d06_r01_scientific_thresholds": True,
        "does_not_change_hypotheses_datasets_objective_m_norm_or_stopping_rule": True,
        **flags,
    }


__all__ = [
    "ALLOWED_CLASSES",
    "CLASS_A",
    "CLASS_B",
    "CLASS_C",
    "CLASS_D",
    "CLASS_E",
    "CLASS_F",
    "D05_EVIDENCE_COMMIT",
    "D05_PRIMARY_PRESERVED",
    "D05_REPORT_COMMIT",
    "D06_EVIDENCE_COMMIT",
    "D06_PRIMARY_PRESERVED",
    "D06_REPORT_COMMIT",
    "DECISION_RECORD_ID",
    "DIR_NAME",
    "CHECKPOINT_AMENDMENT_DECISION_RECORD_ID",
    "CHECKPOINT_AMENDMENT_DECISION_RECORD_RELPATH",
    "CHECKPOINT_AMENDMENT_INSPECTED_DR_IDS",
    "complete_checkpoint_count_from_manifest",
    "INTERRUPTED_FILE_SHA256",
    "INTERRUPTED_IDENTITIES_SHA256",
    "INTERRUPTED_RUN_LOG_SHA256",
    "M1_CONSTRUCTION_IN_PROGRESS",
    "PARTIAL_CONFIRMATION_EXPOSURE",
    "RECOVERY_ARTIFACTS",
    "RECOVERY_DATA_INTEGRITY_FAILURE",
    "RECOVERY_DECISION_RECORD_ID",
    "RECOVERY_DECISION_RECORD_RELPATH",
    "RECOVERY_INSPECTED_DR_IDS",
    "REQUIRED_ARTIFACTS",
    "WORK_PACKAGE",
    "assert_compiler_hashed_only",
    "audit_d06_r01_partial_construction",
    "classify_d06_r01_interruption",
    "assert_d06_r01_provenance",
    "assert_exactly_c320",
    "assert_firewalls",
    "assert_m_is_one",
    "assert_n8192_cannot_load",
    "assert_no_c160_selection",
    "assert_norm_ceiling",
    "classify_primary",
    "compiled_reader_absent_from_source",
    "construction_excludes_holdouts",
    "d05_dir",
    "d06_dir",
    "d06_obj0_source_sha256",
    "exact_binomial_ci",
    "expected_confirmation_fixture_payloads",
    "freeze_obj0_c320_registration",
    "full_context_gate",
    "full_context_pair_ok",
    "identities_hash",
    "interruption_artifacts_present",
    "mean",
    "median",
    "next_stage_for",
    "prepare_d06_r01_infrastructure_recovery",
    "recovery_orchestration_flags",
    "not_reached",
    "out_dir",
    "practical_confirm_gate",
    "sha256_text",
    "skip_row",
    "verify_d06_r01_frozen_integrity",
]
