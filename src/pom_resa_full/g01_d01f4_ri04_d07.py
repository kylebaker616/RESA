"""G01-D01F4-RI04-D07: compact-E semantic localization vs qualified direct-M1.

Does not rewrite D06-R01, D06, D05, R03-R01, R03, R02, R01, or D04.
Does not retrain the compiler, increase M, train a writer, run A10 imitation,
optimize E toward holdout behavior, or open governance / MemoryTrap / 61000 / F12.
"""

from __future__ import annotations

import json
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
    EXPECTED_COMPILER_SHA256 as D06R01_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d07_holdout import (
    CANONICAL_E_STEPS,
    DONOR_DIRECTION_PASS_FRAC,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_NORM_CEILING,
    FAMILY_DIRECTION_PASS_FRAC,
    FAMILY_PASS_N,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FROZEN_EPSILON_SEMANTIC,
    FROZEN_TAU,
    N_DIRECTION_PAIRS,
    N_HOLDOUT_PROBES,
    ONE_STATE_PER_HISTORY,
    OVERALL_PASS_N,
    POM_INHERITED_STATE_CEILING_BYTES,
    SELECTED_M,
    construction_probes_for_side,
    freeze_canonical_e_construction_registration,
    freeze_generator_registration,
    holdout_probes_for_side,
    localization_directional_pairs,
    namespaces_are_disjoint,
    pair_identity_material,
    partitions_disjoint,
    study_template_material,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report
from pom_resa_full.g01_d01f4_ri04_d04 import D03_COMPILER_V_2048_NAME, D03_COMPILER_V_8192_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r03 import identities_hash
from pom_resa_full.g01_d01f4_ri04_d05 import CLASS_D as D05_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d05 import DIR_NAME as D05_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d05 import (
    full_context_gate,
    full_context_pair_ok,
    sha256_text,
    skip_row,
)
from pom_resa_full.g01_d01f4_ri04_d06 import CLASS_A as D06_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06 import DIR_NAME as D06_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d06_r01 import CLASS_A as D06R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d06_r01 import DIR_NAME as D06R01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d06_r01 import (
    exact_binomial_ci,
    mean,
    median,
    practical_confirm_gate,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file

WORK_PACKAGE = "G01-D01F4-RI04-D07"
DIR_NAME = "G01_D01F4_RI04_D07_Compact_E_Semantic_Localization"

CLASS_A = "COMPACT_E_SEMANTIC_DEVELOPMENT_CANDIDATE"
CLASS_B = "COMPACT_E_SEMANTIC_LOCALIZATION_FAILURE"
CLASS_C = "COMPACT_E_SEMANTIC_LOCALIZATION_INVALID"
CLASS_D = "D07_FULL_CONTEXT_CEILING_FAILURE"
ALLOWED_CLASSES: tuple[str, ...] = (CLASS_A, CLASS_B, CLASS_C, CLASS_D)

D06_R01_EVIDENCE_COMMIT = "7d6efd8f6a7f6591aedd1eb8d15d85cf9dd5da35"
D06_R01_REPORT_COMMIT = "48ee59b95c9406e88de19b9b21d5c12b1740869f"
D06_R01_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D06-R01): record independent confirmation of "
    "direct M=1 semantic construction"
)
D06_EVIDENCE_COMMIT = "26046012c070345dac821b5c24869e1925032d43"
D06_REPORT_COMMIT = "0b8444bbea8427f9b3fae850ead1c3b3b8bb5992"
D05_EVIDENCE_COMMIT = "ea15b73577559cd503f1cd3b6a38ccf14fd1f7bf"
D05_REPORT_COMMIT = "d5e07b45502b7df175da7209e680c83778ce28df"
D05_PRIMARY_PRESERVED = D05_PRIMARY
D06_PRIMARY_PRESERVED = D06_PRIMARY
D06_R01_PRIMARY_PRESERVED = D06R01_PRIMARY

DECISION_RECORD_ID = "DR-2026-09-11-RESA-FULL-031"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-11-RESA-FULL-031_Compact_E_Semantic_Localization.md"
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
    "DR-2026-09-07-RESA-FULL-028",
    "DR-2026-09-08-RESA-FULL-029",
    "DR-2026-09-09-RESA-FULL-030",
)

EXPECTED_DIRECTEOPT_SOURCE_SHA256 = (
    "7b7c4d3f0b7ec521e07ca198a18ac6550f0ededef56ac7b94e983d6b506e1448"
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
)
D06_R01_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "summary.json",
    "provenance.json",
    "confirmation_gates.json",
    "confirmation_family_summary.json",
    "empirical_specificity_test.json",
    "multi_question_fidelity.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "provenance.json",
    "fixture_manifest.json",
    "partition_hashes.json",
    "teacher_results.csv",
    "teacher_gates.json",
    "compact_e_construction.csv",
    "compact_e_state_census.json",
    "frozen_compiler_pin.json",
    "compiled_m1_geometry.json",
    "semantic_results.csv",
    "semantic_family_summary.json",
    "semantic_gates.json",
    "multi_question_fidelity.json",
    "semantic_probe_category_summary.json",
    "sham_controls.csv",
    "empirical_real_state_controls.csv",
    "empirical_specificity_test.json",
    "direct_m1_reference_comparison.json",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)

FORBIDDEN_RUNNER_TOKENS: tuple[str, ...] = (
    "Jeong",
    "GradMem",
    "MemoryTrap",
    "optimize_m1_directly",
    "A10",
    "behavioral_imitation",
    "compiler_V_8192",
    "train_compiler",
    "OBJ0_C320",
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


def d06_r01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D06R01_DIR_NAME


def ri04_d03_dir(*, root: Path | None = None) -> Path:
    from pom_resa_full.g01_d01f4_ri04_d03 import DIR_NAME as D03_DIR

    return artifacts_dir(root) / D03_DIR


def compiler_v2048_path(*, root: Path | None = None) -> Path:
    return ri04_d03_dir(root=root) / D03_COMPILER_V_2048_NAME


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; D07 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("D07 is sealed to M=1")
    if float(FROZEN_EPSILON_SEMANTIC) != 0.001:
        raise InvalidConfigError("epsilon_semantic drifted")
    if float(FROZEN_TAU) != float(D05_FROZEN_TAU) or float(FROZEN_TAU) != float(D06_FROZEN_TAU):
        raise InvalidConfigError("D07 tau pin drifted from D05/D06")
    if EXPECTED_COMPILER_SHA256 != D05_EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D07 compiler pin drifted from D05")
    if EXPECTED_COMPILER_SHA256 != D06_EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D07 compiler pin drifted from D06")
    if EXPECTED_COMPILER_SHA256 != D06R01_EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("D07 compiler pin drifted from D06-R01")
    if abs(float(EXPECTED_NORM_CEILING) - float(D06_EXPECTED_NORM_CEILING)) > 1.0e-9:
        raise InvalidConfigError("D07 norm ceiling drifted from D06")


def assert_norm_ceiling(observed: float) -> None:
    if abs(float(observed) - float(EXPECTED_NORM_CEILING)) > 1.0e-5:
        raise InvalidConfigError(
            f"norm ceiling drifted: expected {EXPECTED_NORM_CEILING}, found {observed}"
        )


def assert_m_is_one(n_tokens: int) -> None:
    if int(n_tokens) != 1:
        raise InvalidConfigError(f"D07 is sealed to M=1, found M={n_tokens}")


def assert_n8192_cannot_load(observed_sha256: str) -> None:
    if observed_sha256 == FORBIDDEN_COMPILER_N8192_SHA256:
        raise InvalidConfigError("D03 n=8192 development compiler must not be used")


def assert_compiler_sha256(observed: str) -> None:
    assert_n8192_cannot_load(observed)
    if observed != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError(
            f"frozen compiler SHA-256 drifted: expected {EXPECTED_COMPILER_SHA256}, "
            f"found {observed}"
        )


def assert_compiler_frozen(compiler: Any) -> None:
    trainable = [p for p in compiler.parameters() if p.requires_grad]
    if trainable:
        raise InvalidConfigError("D07 compiler has trainable parameters; hard failure")
    n = sum(int(p.numel()) for p in compiler.parameters())
    if n <= 0:
        raise InvalidConfigError("D07 compiler has no parameters; refuse lookalike")


def assert_qwen_frozen(decoder: Any) -> None:
    decoder.assert_still_frozen()
    module = decoder.module
    trainable = [p for p in module.parameters() if p.requires_grad]
    if trainable:
        raise InvalidConfigError("D07 Qwen has trainable parameters; hard failure")


def assert_canonical_directeopt_source() -> str:
    from pom_resa_full.g01_d01f4_ri04_d04_r03 import directeopt_source_sha256

    digest = directeopt_source_sha256()
    if digest != EXPECTED_DIRECTEOPT_SOURCE_SHA256:
        raise InvalidConfigError(
            f"canonical DirectEOpt source drifted: expected "
            f"{EXPECTED_DIRECTEOPT_SOURCE_SHA256}, found {digest}"
        )
    return digest


def construction_excludes_holdouts(pair: dict[str, Any]) -> bool:
    for side in ("A", "B"):
        namespaces_are_disjoint(pair, side=side)
        for probe in construction_probes_for_side(pair, side=side):
            if probe["namespace"] in {"D07_HOLDOUT", "CONFIRM_HOLDOUT"}:
                raise InvalidConfigError("holdout probe leaked into D07 construction")
        for probe in holdout_probes_for_side(pair, side=side):
            if probe["namespace"] != "D07_HOLDOUT":
                raise InvalidConfigError("D07 holdout namespace drifted")
    return True


def assert_no_d06r01_ids(pairs: list[dict[str, Any]]) -> None:
    from pom_resa_full.fixtures.g01_d01f4_ri04_d07_holdout import d06_r01_confirmation_ids

    blocked = d06_r01_confirmation_ids()
    for pair in pairs:
        if str(pair["pair_id"]) in blocked:
            raise InvalidConfigError("D06-R01 confirmation fixture ID leaked into D07")
        if str(pair["pair_id"]).startswith("d06r01-"):
            raise InvalidConfigError("D06-R01 confirmation fixture ID leaked into D07")


def assert_census_under_ceiling(total_bytes: int) -> None:
    if int(total_bytes) > int(POM_INHERITED_STATE_CEILING_BYTES):
        raise InvalidConfigError(
            f"inherited state census {total_bytes} exceeds {POM_INHERITED_STATE_CEILING_BYTES}"
        )


def _assert_primary(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise InvalidConfigError(f"{name} classification missing at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("primary")) != expected:
        raise InvalidConfigError(
            f"{name} primary classification drifted: expected {expected}, "
            f"found {payload.get('primary')}"
        )


def assert_d07_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    for commit, label in (
        (D05_EVIDENCE_COMMIT, "D05 evidence"),
        (D05_REPORT_COMMIT, "D05 report"),
        (D06_EVIDENCE_COMMIT, "D06 evidence"),
        (D06_REPORT_COMMIT, "D06 report"),
        (D06_R01_EVIDENCE_COMMIT, "D06-R01 evidence"),
        (D06_R01_REPORT_COMMIT, "D06-R01 report"),
    ):
        try:
            _git("cat-file", "-t", commit)
        except Exception as exc:
            raise InvalidConfigError(f"{label} commit {commit} not in git history") from exc
        try:
            _git("merge-base", "--is-ancestor", commit, "HEAD")
        except Exception as exc:
            raise InvalidConfigError(f"{label} commit {commit} is not an ancestor of HEAD") from exc
    discovered = _discover_report(
        evidence=D06_R01_EVIDENCE_COMMIT,
        subject=D06_R01_REPORT_SUBJECT,
        label="RI04-D06-R01",
    )
    if discovered != D06_R01_REPORT_COMMIT:
        raise InvalidConfigError(
            f"D06-R01 report commit drifted: expected {D06_R01_REPORT_COMMIT}, found {discovered}"
        )
    _assert_primary(d05_dir() / "scientific_classification.json", D05_PRIMARY_PRESERVED, "D05")
    _assert_primary(d06_dir() / "scientific_classification.json", D06_PRIMARY_PRESERVED, "D06")
    _assert_primary(
        d06_r01_dir() / "scientific_classification.json", D06_R01_PRIMARY_PRESERVED, "D06-R01"
    )
    pin = pin_payload()
    if pin["repository_model_id"] != QWEN3_8B_MODEL_ID:
        raise InvalidConfigError("Qwen model id drifted")
    if pin["revision"] != QWEN3_8B_REVISION:
        raise InvalidConfigError("Qwen revision drifted")
    compiler_path = compiler_v2048_path()
    if not compiler_path.is_file():
        raise InvalidConfigError("D03 V n=2048 compiler artifact missing")
    compiler_sha = sha256_file(compiler_path)
    assert_compiler_sha256(compiler_sha)
    n8192 = ri04_d03_dir() / D03_COMPILER_V_8192_NAME
    if n8192.is_file():
        n8192_sha = sha256_file(n8192)
        if n8192_sha == compiler_sha:
            raise InvalidConfigError("n=2048 and n=8192 compiler hashes collided")
    if not partitions_disjoint():
        raise InvalidConfigError("D07 fixtures overlap prior semantic identities")
    pairs = list(localization_directional_pairs())
    assert_no_d06r01_ids(pairs)
    for pair in pairs:
        construction_excludes_holdouts(pair)
    if not (d05_dir() / "scientific_classification.json").is_file():
        raise InvalidConfigError("D05 artifacts missing")
    return {
        "branch": branch,
        "head": head,
        "d06_r01_evidence_commit": D06_R01_EVIDENCE_COMMIT,
        "d06_r01_report_commit": D06_R01_REPORT_COMMIT,
        "qwen_model_id": QWEN3_8B_MODEL_ID,
        "qwen_revision": QWEN3_8B_REVISION,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "compiler_sha256": compiler_sha,
        "reader_name": READER_NAME,
        "recorded_at": datetime.now(UTC).isoformat(),
    }


def classify_primary(
    *,
    frozen_reader_ok: bool,
    leakage_or_contamination: bool,
    compiler_ok: bool,
    sham_ok: bool,
    full_context_ok: bool | None,
    compact_ok: bool | None,
    specificity_ok: bool | None,
) -> str:
    if not frozen_reader_ok or not compiler_ok or leakage_or_contamination or not sham_ok:
        return CLASS_C
    if full_context_ok is not True:
        return CLASS_D
    if compact_ok is not True or specificity_ok is not True:
        return CLASS_B
    return CLASS_A


def next_stage_for(primary: str) -> dict[str, Any]:
    candidate = primary == CLASS_A
    failed_valid = primary == CLASS_B
    return {
        "primary": primary,
        "adopts_early_continuous_memory_tokens_v1": False,
        "candidate_reader_status": "NOT_ADOPTED",
        "d07_is_development_localization_only": True,
        "does_not_independently_confirm_compact_reader": True,
        "authorizes_later_independent_compact_confirmation": candidate,
        "authorizes_later_legal_e_imitation_localization": failed_valid,
        "does_not_run_imitation_in_this_package": True,
        "authorizes_compiler_retraining": False,
        "authorizes_m_gt1": False,
        "authorizes_query_conditioned_compiler": False,
        "authorizes_history_to_e_semantic_writer": False,
        "authorizes_governance_training": False,
        "authorizes_memorytrap_scoring": False,
        "authorizes_61000": False,
        "authorizes_f12": False,
        "authorizes_jeong_m6": False,
        "does_not_rewrite_d05": True,
        "does_not_rewrite_d06": True,
        "does_not_rewrite_d06_r01": True,
        "d05_classification_unchanged": D05_PRIMARY_PRESERVED,
        "d06_classification_unchanged": D06_PRIMARY_PRESERVED,
        "d06_r01_classification_unchanged": D06_R01_PRIMARY_PRESERVED,
        "if_d07_fails": (
            "authorize but do not run legal-E behavioral-imitation localization "
            "against the qualified direct-M1 ceiling; do not retrain the compiler "
            "or increase M in this package"
        ),
        "if_d07_passes": (
            "development candidate only; later independent confirmation of compact "
            "semantic reading is required before reconnecting multi-slot E, "
            "selective retrieval, donor transplant, or fresh-process restore"
        ),
        "rationale": {
            CLASS_A: (
                "Canonical compact E produced semantically useful behavior through "
                "the frozen compiler at the registered practical standard. This does "
                "not independently confirm the compact reader."
            ),
            CLASS_B: (
                "Valid package; canonical compact path missed the registered semantic "
                "or specificity gate. Remaining problem is localized to normal E "
                "construction and/or the frozen E->M1 compiler/manifold."
            ),
            CLASS_C: "invalid package: contamination, pin mismatch, or broken invariant.",
            CLASS_D: "full-context teacher ceiling too weak on the registered D07 population.",
        }.get(primary, "unclassified"),
    }


def load_sealed_d06_r01_reference() -> dict[str, Any]:
    gates = json.loads((d06_r01_dir() / "confirmation_gates.json").read_text(encoding="utf-8"))
    family = json.loads(
        (d06_r01_dir() / "confirmation_family_summary.json").read_text(encoding="utf-8")
    )
    spec = json.loads(
        (d06_r01_dir() / "empirical_specificity_test.json").read_text(encoding="utf-8")
    )
    multi = json.loads((d06_r01_dir() / "multi_question_fidelity.json").read_text(encoding="utf-8"))
    return {
        "source": "sealed D06-R01 artifacts; not rerun",
        "evidence_commit": D06_R01_EVIDENCE_COMMIT,
        "primary": D06_R01_PRIMARY_PRESERVED,
        "overall_n_ok": int(gates.get("n_movement_ok") or 0),
        "overall_n": int(gates.get("n") or N_DIRECTION_PAIRS),
        "overall_frac": float(gates.get("movement_frac") or 0.0),
        "family_counts": family.get("family_counts"),
        "specificity_p": float((spec.get("perm_test") or {}).get("p") or 1.0),
        "sham_preserves_frac": float(spec.get("sham_preserves_frac") or 0.0),
        "multi_ge_3_of_4": float(multi.get("frac_ge_3_of_4") or 0.0),
        "multi_4_of_4": float(multi.get("frac_4_of_4") or 0.0),
        "mean_m_a": float(gates.get("mean_m_a") or 0.0),
        "mean_m_b": float(gates.get("mean_m_b") or 0.0),
        "not_formal_noninferiority": True,
        "wording": (
            "behavioral localization relative to the independently qualified direct-M1 ceiling"
        ),
    }


def historical_artifact_fingerprints() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, directory in (
        ("d05_classification", d05_dir() / "scientific_classification.json"),
        ("d06_classification", d06_dir() / "scientific_classification.json"),
        ("d06_r01_classification", d06_r01_dir() / "scientific_classification.json"),
        ("d06_r01_confirmation_gates", d06_r01_dir() / "confirmation_gates.json"),
    ):
        out[name] = sha256_file(directory)
    return out


def freeze_prospective_gates() -> dict[str, Any]:
    return {
        "registered_before_outcomes": True,
        "overall_pass_n": OVERALL_PASS_N,
        "overall_pass_frac": DONOR_DIRECTION_PASS_FRAC,
        "family_pass_n": FAMILY_PASS_N,
        "family_pass_frac": FAMILY_DIRECTION_PASS_FRAC,
        "epsilon_semantic": FROZEN_EPSILON_SEMANTIC,
        "epsilon_is_detectability_floor_only": True,
        "absolute_crossing_not_required": True,
        "random_is_diagnostic_not_gate": True,
        "empirical_null_from": ["SHUFFLED_REAL", "UNRELATED_REAL"],
        "n_perm": 10_000,
        "specificity_p_max": 0.01,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "n_holdout_probes": N_HOLDOUT_PROBES,
        "canonical_e_steps": CANONICAL_E_STEPS,
        "does_not_create_post_hoc_threshold": True,
    }


def expected_fixture_payloads() -> dict[str, Any]:
    pairs = list(localization_directional_pairs())
    probe_manifest = [study_template_material(p) for p in pairs]
    identities = identities_hash([pair_identity_material(p) for p in pairs])
    manifest = {
        "n_pairs": len(pairs),
        "hashed_before_scoring": True,
        "identities_sha256": identities,
        "pairs": [pair_identity_material(p) for p in pairs],
        "q_final_excluded_from_construction": True,
        "one_state_per_history": ONE_STATE_PER_HISTORY,
        "failed_fixtures_cannot_be_removed": True,
        "disjoint_from_d06_r01_confirmation": True,
    }
    partitions = {
        "localization_identities_sha256": identities,
        "study_templates_sha256": identities_hash(probe_manifest),
        "hashed_before_scoring": True,
        "disjoint_from_prior_semantic_sets": True,
    }
    return {
        "manifest": manifest,
        "partitions": partitions,
        "canonical_e": freeze_canonical_e_construction_registration(),
        "generator": freeze_generator_registration(),
        "gates": freeze_prospective_gates(),
    }


def not_reached(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


__all__ = [
    "ALLOWED_CLASSES",
    "CLASS_A",
    "CLASS_B",
    "CLASS_C",
    "CLASS_D",
    "D05_PRIMARY_PRESERVED",
    "D06_PRIMARY_PRESERVED",
    "D06_R01_EVIDENCE_COMMIT",
    "D06_R01_PRIMARY_PRESERVED",
    "D06_R01_REPORT_COMMIT",
    "DECISION_RECORD_ID",
    "DECISION_RECORD_RELPATH",
    "DIR_NAME",
    "EXPECTED_DIRECTEOPT_SOURCE_SHA256",
    "INSPECTED_DR_IDS",
    "REQUIRED_ARTIFACTS",
    "WORK_PACKAGE",
    "assert_canonical_directeopt_source",
    "assert_census_under_ceiling",
    "assert_compiler_frozen",
    "assert_compiler_sha256",
    "assert_d07_provenance",
    "assert_firewalls",
    "assert_m_is_one",
    "assert_n8192_cannot_load",
    "assert_no_d06r01_ids",
    "assert_norm_ceiling",
    "assert_qwen_frozen",
    "classify_primary",
    "compiler_v2048_path",
    "construction_excludes_holdouts",
    "d05_dir",
    "d06_dir",
    "d06_r01_dir",
    "exact_binomial_ci",
    "expected_fixture_payloads",
    "freeze_prospective_gates",
    "full_context_gate",
    "full_context_pair_ok",
    "historical_artifact_fingerprints",
    "identities_hash",
    "load_sealed_d06_r01_reference",
    "mean",
    "median",
    "next_stage_for",
    "not_reached",
    "out_dir",
    "practical_confirm_gate",
    "sha256_text",
    "skip_row",
]
