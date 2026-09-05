"""G01-D01F4-RI04-D04-R01: semantic reader requalification.

Sign-invariant causal erasure, multi-slot semantic memory, hard restore.

Does not rewrite RI04-D04. D04 remains COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE.

Does not train a compiler, history->E writer, governance, or FEVG.
Does not score MemoryTrap. Does not open 61000. Does not implement F12.
Does not increase M beyond 1. Does not redesign E or the key reader.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any

from pom_resa_full.backbone.early_continuous_memory import READER_NAME
from pom_resa_full.errors import InvalidConfigError, UnknownStateFieldError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    ABS_DELTA_DENOMINATOR_GUARD,
    D04_EXPOSED_IDS,
    D04_NEGATIVE_ROWS,
    DEV_COMPILER_N_ANSWERS,
    DIAGNOSTIC_STRATA,
    EFFECT_REPRODUCE_EPS,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FORBIDDEN_RESTORE_FIELDS,
    FROZEN_TAU,
    N_FINAL,
    POM_INHERITED_STATE_CEILING_BYTES,
    SELECTED_M,
    SEMANTIC_ROUTING_MIN,
    TF_MEAN_DELTA_MIN,
    TF_POSITIVE_FRAC_MIN,
    USER_OBSERVED_BALANCE_USD,
    USER_OBSERVED_TOTAL_FUNDED_USD,
    freeze_generator_registration,
)
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import ADOPTED_8B_BRANCH
from pom_resa_full.g01_d01f4_ri02 import discover_report_commit as _discover_report_commit
from pom_resa_full.g01_d01f4_ri03 import CLASS_B as RI03_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d01 import CLASS_E as RI03_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02 import CLASS_B as RI03_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r01 import CLASS_E as RI03_D02_R01_PRIMARY
from pom_resa_full.g01_d01f4_ri03_d02_r02 import CLASS_C as RI03_D02_R02_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import CLASS_E as RI04_PRIMARY
from pom_resa_full.g01_d01f4_ri04 import DIR_NAME as RI04_DIR_NAME
from pom_resa_full.g01_d01f4_ri04 import semantic_gate as d04_semantic_gate
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01 import DIR_NAME as RI04_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d02 import DIR_NAME as RI04_D02_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d03 import CLASS_C as RI04_D03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d03 import DIR_NAME as RI04_D03_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04 import DIR_NAME as D04_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04 import (
    no_memory_equivalence_ok as d04_no_memory_equivalence_ok,
)
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI04-D04-R01"
DIR_NAME = "G01_D01F4_RI04_D04_R01_Semantic_Reader_Requalification"

CLASS_A = "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
CLASS_B = "D04_ERASURE_GATE_DIAGNOSIS_NOT_REPRODUCED"
CLASS_C = "FRESH_SEMANTIC_HOLDOUT_INSUFFICIENT"
CLASS_D = "SEMANTIC_DIRECTEOPT_LEAKAGE_INVALID"
CLASS_E = "FROZEN_COMPOSED_READER_REGRESSION"
CLASS_F = "SEMANTIC_SINGLE_SLOT_ROUTING_FAILURE"
CLASS_G = "SEMANTIC_SINGLE_SLOT_UTILITY_FAILURE"
CLASS_H = "SEMANTIC_SINGLE_SLOT_CAUSAL_ERASURE_FAILURE"
CLASS_I = "SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE"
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

D04_EVIDENCE_COMMIT = "147837a2185e6e26f8a2cd08960a4a78dbf4ccbb"
D04_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D04): record binding-conditional composed reader semantic payload failure"
)
D04_PRIMARY_PRESERVED = D04_PRIMARY
RI04_D03_EVIDENCE_COMMIT = "10adcd404e026f740afafd53477dba4754a91dde"
RI04_D03_REPORT_SUBJECT = (
    "docs(G01-D01F4-RI04-D03): record large-universe continuous compiler generalization failure"
)
RI04_D02_EVIDENCE_COMMIT = "211cc10aa7125fcc2dc2c681c683811e14aadf87"
RI04_D01_EVIDENCE_COMMIT = "2ca1532635dbdf6ec2cc688b808e3b0802817561"
RI04_EVIDENCE_COMMIT = "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"

DECISION_RECORD_ID = "DR-2026-09-04-RESA-FULL-022"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-04-RESA-FULL-022_Semantic_Reader_Requalification.md"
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
)

NO_MEMORY_TOLERANCE = EMBEDDING_INTERFACE_MAX_ABS_LOGIT
REQUIRE_EXACT_WHEN_IDENTICAL_PATH = True

D04_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "semantic_single_slot.csv",
    "summary.json",
    "provenance.json",
    "null_threshold_registration.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "provenance.json",
    "historical_d04_gate_audit.json",
    "corrected_semantic_gate_registration.json",
    "d04_retrospective_rescore.json",
    "fresh_semantic_fixture_manifest.json",
    "fresh_semantic_partition_hashes.json",
    "semantic_directeopt_audit.json",
    "frozen_reader_regression.json",
    "semantic_single_slot.csv",
    "semantic_single_slot_summary.json",
    "semantic_single_slot_gates.json",
    "semantic_effect_sign_analysis.json",
    "semantic_erasure_equivalence.json",
    "semantic_fnm_equivalence.json",
    "semantic_random_control.json",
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


def d04_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D04_DIR_NAME


def ri04_d03_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_D03_DIR_NAME


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; R01 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("R01 is sealed to M=1")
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


def assert_r01_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    try:
        _git("cat-file", "-t", D04_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04-D04 evidence commit {D04_EVIDENCE_COMMIT} not in git history"
        ) from exc
    d04_report = _discover_report_commit(
        evidence=D04_EVIDENCE_COMMIT,
        subject=D04_REPORT_SUBJECT,
        label="RI04-D04",
    )
    try:
        _git("cat-file", "-t", RI04_D03_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04-D03 evidence commit {RI04_D03_EVIDENCE_COMMIT} not in git history"
        ) from exc
    d03_report = _discover_report_commit(
        evidence=RI04_D03_EVIDENCE_COMMIT,
        subject=RI04_D03_REPORT_SUBJECT,
        label="RI04-D03",
    )
    _assert_primary(d04_dir() / "scientific_classification.json", D04_PRIMARY_PRESERVED, "RI04-D04")
    _assert_primary(ri04_d03_dir() / "scientific_classification.json", RI04_D03_PRIMARY, "RI04-D03")
    _assert_primary(
        artifacts_dir() / RI04_D02_DIR_NAME / "scientific_classification.json",
        RI04_D02_PRIMARY,
        "RI04-D02",
    )
    _assert_primary(
        artifacts_dir() / RI04_D01_DIR_NAME / "scientific_classification.json",
        RI04_D01_PRIMARY,
        "RI04-D01",
    )
    _assert_primary(
        artifacts_dir() / RI04_DIR_NAME / "scientific_classification.json", RI04_PRIMARY, "RI04"
    )
    return {
        "branch": branch,
        "head_commit": head,
        "d04_evidence_commit": D04_EVIDENCE_COMMIT,
        "d04_report_commit": d04_report,
        "d04_primary_preserved": D04_PRIMARY_PRESERVED,
        "d03_evidence_commit": RI04_D03_EVIDENCE_COMMIT,
        "d03_report_commit": d03_report,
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
        "composed_reader_semantic_payload_failure_preserved": True,
        "does_not_rewrite_d04": True,
        "does_not_retrospectively_declare_d04_pass": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
        "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
        "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
        "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "d04_historical_primary_unchanged": D04_PRIMARY_PRESERVED,
        "d04_remains_valid_failure_under_executed_predicate": True,
        "does_not_rewrite_d04": True,
        "does_not_retrospectively_declare_d04_pass": True,
        "r01_is_prospective_correction_not_rescore": True,
        "d04_histories_exposed_diagnostic_only": True,
        "utility_and_causality_gated_separately": True,
        "negative_intact_delta_plus_n_equivalent_erase_is_causal_success": True,
        "positive_intact_delta_plus_n_equivalent_erase_is_causal_success": True,
        "removal_fraction_is_descriptive_not_sole_gate": True,
        "no_memory_tolerance_inherited_from_d04": NO_MEMORY_TOLERANCE,
        "require_exact_equality_when_identical_deterministic_path": (
            REQUIRE_EXACT_WHEN_IDENTICAL_PATH
        ),
        "direct_eopt_is_experimenter_oracle_not_amortized_writer": True,
        "open_set_null_is_routing_eligibility_only": True,
        "does_not_solve_learned_governance": True,
        "does_not_solve_memorytrap": True,
        "does_not_authorize_history_to_e_writer": True,
        "does_not_authorize_f12": True,
    }


def freeze_corrected_semantic_gate() -> dict[str, Any]:
    return {
        "registered_before_new_semantic_outcomes": True,
        "old_delta_tf_definition": "TF_E - TF_N  (D04 field delta_tf)",
        "old_erase_delta_definition": "TF_ERASE - TF_N  (D04 field erase_delta_tf)",
        "old_erase_predicate": "all(erase_delta_tf < delta_tf)",
        "old_force_no_memory_predicate": (
            "D04 semantic_gate force_no_memory_removes hardcoded True; "
            "FNM was not independently executed on semantic rows"
        ),
        "new_delta_e": "TF_E(h) - TF_N(h)",
        "new_residual_erase": "TF_ERASE(h) - TF_N(h)",
        "new_residual_fnm": "TF_FNM(h) - TF_N(h)",
        "primary_causal_criterion": (
            "erased path equivalent to independently run no-memory path "
            "within D04 no-memory-equivalence tolerance"
        ),
        "no_memory_tolerance": NO_MEMORY_TOLERANCE,
        "require_exact_when_identical_path": REQUIRE_EXACT_WHEN_IDENTICAL_PATH,
        "denominator_guard": ABS_DELTA_DENOMINATOR_GUARD,
        "removal_fraction_descriptive_only": True,
        "sign_invariant": True,
        "utility_thresholds_unchanged_from_d04": {
            "semantic_routing_min": SEMANTIC_ROUTING_MIN,
            "mean_delta_tf_min": TF_MEAN_DELTA_MIN,
            "positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": "> 0",
        },
        "sham_does_not_reproduce_eps": EFFECT_REPRODUCE_EPS,
        "donor_specific_eps": EFFECT_REPRODUCE_EPS,
        "does_not_select_tolerance_from_r01_outcomes": True,
    }


def load_d04_semantic_rows(*, root: Path | None = None) -> list[dict[str, Any]]:
    path = d04_dir(root=root) / "semantic_single_slot.csv"
    if not path.is_file():
        raise InvalidConfigError(f"D04 semantic_single_slot.csv missing at {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 16:
        raise InvalidConfigError(f"D04 semantic rows expected 16, found {len(rows)}")
    return rows


def old_erase_predicate(delta_tf: float, erase_delta_tf: float) -> bool:
    return float(erase_delta_tf) < float(delta_tf)


def audit_d04_semantic_gate(*, root: Path | None = None) -> dict[str, Any]:
    """Reproduce the historical D04 sign-sensitive erase classification.

    Must match the predicate that was actually executed. Does not change D04.
    """
    from pom_resa_full.g01_d01f4_ri04_d04_run import _run_semantic_single

    src = inspect.getsource(_run_semantic_single)
    gate_src = inspect.getsource(d04_semantic_gate)
    normalized = src.replace("'", '"')
    uses_sign_sensitive = 'float(r["erase_delta_tf"]) < float(r["delta_tf"])' in normalized
    hardcoded_fnm = "force_no_memory_removes=True" in src
    tf_er_reuses_n_on_null = "tf_er = tf_n" in src
    rows = load_d04_semantic_rows(root=root)
    reproduced: list[dict[str, Any]] = []
    fail_ids: list[str] = []
    negative_null: list[dict[str, Any]] = []
    for row in rows:
        delta = float(row["delta_tf"])
        erase_delta = float(row["erase_delta_tf"])
        erase_null = int(row["erase_null"]) == 1
        old_ok = old_erase_predicate(delta, erase_delta)
        fid = f"{row['stratum']}:{row['id']}"
        rec = {
            "id": row["id"],
            "stratum": row["stratum"],
            "fixture_id": fid,
            "delta_tf": delta,
            "erase_delta_tf": erase_delta,
            "erase_null": erase_null,
            "old_erase_ok": old_ok,
            "negative_intact": delta < 0.0,
        }
        reproduced.append(rec)
        if not old_ok:
            fail_ids.append(fid)
        if delta < 0.0:
            negative_null.append(rec)
    expected_fail = {f"{s}:{i}" for s, i in D04_NEGATIVE_ROWS}
    observed_fail = set(fail_ids)
    observed_negative = {r["fixture_id"] for r in negative_null}
    all_negative_null = all(r["erase_null"] for r in negative_null) and len(negative_null) == 4
    classification = json.loads(
        (d04_dir(root=root) / "scientific_classification.json").read_text(encoding="utf-8")
    )
    primary = str(classification.get("primary"))
    mean_dtf = statistics.fmean(float(r["delta_tf"]) for r in rows)
    pos_frac = sum(1 for r in rows if float(r["delta_tf"]) > 0.0) / float(len(rows))
    mean_free = statistics.fmean(float(r["free_delta"]) for r in rows)
    routing_ok = all(int(r["routing_ok"]) == 1 for r in rows)
    payload_ok = d04_semantic_gate(
        mean_delta_tf=mean_dtf,
        positive_frac=pos_frac,
        mean_free_delta=mean_free,
        erase_removes=all(
            old_erase_predicate(float(r["delta_tf"]), float(r["erase_delta_tf"])) for r in rows
        ),
        force_no_memory_removes=True,
        sham_does_not_reproduce=all(
            abs(float(r["sham_delta_tf"]) - float(r["delta_tf"])) > 1.0e-3 for r in rows
        ),
        donor_specific=all(int(r["donor_ok"]) == 1 for r in rows[1:]),
    )
    diagnosis_reproduced = bool(
        uses_sign_sensitive
        and tf_er_reuses_n_on_null
        and observed_fail == expected_fail
        and observed_negative == expected_fail
        and all_negative_null
        and routing_ok
        and payload_ok is False
        and primary == D04_PRIMARY_PRESERVED
        and hardcoded_fnm
    )
    return {
        "old_delta_tf_definition": "TF_E - TF_N",
        "old_erase_delta_definition": "TF_ERASE - TF_N; if erase routed NULL, D04 set tf_er = tf_n",
        "old_erase_predicate": "all(erase_delta_tf < delta_tf)",
        "old_force_no_memory_predicate": "hardcoded True; FNM not independently run",
        "source_uses_sign_sensitive_erase": uses_sign_sensitive,
        "erased_path_reused_no_memory_tf_on_null": tf_er_reuses_n_on_null,
        "erase_routed_null_on_four_negative_rows": all_negative_null,
        "erased_reader_path_same_as_no_memory_when_null": tf_er_reuses_n_on_null,
        "failing_fixture_ids": sorted(observed_fail),
        "expected_failing_fixture_ids": sorted(expected_fail),
        "negative_rows": negative_null,
        "historical_routing_ok": routing_ok,
        "historical_payload_ok_reproduced": payload_ok,
        "historical_primary": primary,
        "historical_primary_unchanged": primary == D04_PRIMARY_PRESERVED,
        "d04_remains_valid_failure": True,
        "diagnosis_reproduced": diagnosis_reproduced,
        "stop_class_if_unreproduced": CLASS_B,
        "code_locations": {
            "semantic_single": "src/pom_resa_full/g01_d01f4_ri04_d04_run.py:_run_semantic_single",
            "semantic_gate": "src/pom_resa_full/g01_d01f4_ri04.py:semantic_gate",
            "evidence_csv": str(d04_dir(root=root) / "semantic_single_slot.csv"),
        },
        "gate_source_mentions_erase_removes": "erase_removes" in gate_src,
        "n_rows": len(rows),
    }


def no_memory_equivalent(
    *,
    max_abs_logit_delta: float,
    argmax_agreement: float,
    identical_path: bool,
) -> bool:
    """Reuse D04 no-memory equivalence. Exact when identical deterministic paths."""
    if identical_path and REQUIRE_EXACT_WHEN_IDENTICAL_PATH:
        return bool(float(max_abs_logit_delta) == 0.0 and float(argmax_agreement) == 1.0)
    return d04_no_memory_equivalence_ok(
        max_abs_logit_delta=float(max_abs_logit_delta),
        argmax_agreement=float(argmax_agreement),
        tolerance=NO_MEMORY_TOLERANCE,
    )


def removal_fraction(*, residual_erase: float, delta_e: float) -> float | None:
    denom = abs(float(delta_e))
    if denom <= ABS_DELTA_DENOMINATOR_GUARD:
        return None
    return 1.0 - abs(float(residual_erase)) / denom


def causal_erasure_ok(
    *,
    erase_routes_away: bool,
    residual_erase: float,
    max_abs_logit_delta: float,
    argmax_agreement: float,
    identical_path: bool,
) -> bool:
    if not erase_routes_away:
        return False
    if not no_memory_equivalent(
        max_abs_logit_delta=max_abs_logit_delta,
        argmax_agreement=argmax_agreement,
        identical_path=identical_path,
    ):
        return False
    _ = residual_erase
    return True


def utility_gate(
    *,
    routing_rate: float,
    mean_delta_tf: float,
    positive_frac: float,
    mean_free_delta: float,
) -> dict[str, Any]:
    routing_ok = float(routing_rate) >= float(SEMANTIC_ROUTING_MIN)
    mean_ok = float(mean_delta_tf) >= float(TF_MEAN_DELTA_MIN)
    pos_ok = float(positive_frac) >= float(TF_POSITIVE_FRAC_MIN)
    free_ok = float(mean_free_delta) > 0.0
    return {
        "routing_ok": routing_ok,
        "mean_delta_ok": mean_ok,
        "positive_frac_ok": pos_ok,
        "mean_free_ok": free_ok,
        "utility_ok": bool(mean_ok and pos_ok and free_ok),
        "routing_rate": float(routing_rate),
        "mean_delta_tf": float(mean_delta_tf),
        "positive_frac": float(positive_frac),
        "mean_free_delta": float(mean_free_delta),
        "thresholds": {
            "semantic_routing_min": SEMANTIC_ROUTING_MIN,
            "tf_mean_delta_min": TF_MEAN_DELTA_MIN,
            "tf_positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": 0.0,
        },
    }


def donor_specific(
    delta_e: float, donor_delta: float, *, eps: float = EFFECT_REPRODUCE_EPS
) -> bool:
    return abs(float(donor_delta) - float(delta_e)) > float(eps)


def sham_does_not_reproduce(
    delta_e: float, sham_delta: float, *, eps: float = EFFECT_REPRODUCE_EPS
) -> bool:
    return abs(float(sham_delta) - float(delta_e)) > float(eps)


def rescore_d04_sign_invariant(*, root: Path | None = None) -> dict[str, Any]:
    """RETROSPECTIVE_DIAGNOSTIC_ONLY. Must not contribute to R01 qualification."""
    rows = load_d04_semantic_rows(root=root)
    rescored: list[dict[str, Any]] = []
    for row in rows:
        delta = float(row["delta_tf"])
        residual = float(row["erase_delta_tf"])
        erase_null = int(row["erase_null"]) == 1
        old_ok = old_erase_predicate(delta, residual)
        # D04 assigned tf_er = tf_n on NULL, so residual is exactly 0 by path identity.
        new_ok = causal_erasure_ok(
            erase_routes_away=erase_null,
            residual_erase=residual,
            max_abs_logit_delta=0.0 if erase_null else abs(residual),
            argmax_agreement=1.0 if erase_null else 0.0,
            identical_path=erase_null,
        )
        rescored.append(
            {
                "id": row["id"],
                "stratum": row["stratum"],
                "delta_e": delta,
                "residual_erase": residual,
                "erase_null": erase_null,
                "negative_intact": delta < 0.0,
                "old_erase_ok": old_ok,
                "sign_invariant_erase_ok": new_ok,
                "predicted_flip_to_pass": (not old_ok) and new_ok and delta < 0.0,
            }
        )
    flips = [r for r in rescored if r["predicted_flip_to_pass"]]
    return {
        "label": "RETROSPECTIVE_DIAGNOSTIC_ONLY",
        "contributes_to_r01_qualification": False,
        "n": len(rescored),
        "rows": rescored,
        "n_old_erase_fail": sum(1 for r in rescored if not r["old_erase_ok"]),
        "n_sign_invariant_pass": sum(1 for r in rescored if r["sign_invariant_erase_ok"]),
        "n_predicted_negative_flips": len(flips),
        "predicted_negative_flip_ids": [f"{r['stratum']}:{r['id']}" for r in flips],
        "expected_negative_flip_ids": [f"{s}:{i}" for s, i in D04_NEGATIVE_ROWS],
        "prediction_confirmed": {f"{r['stratum']}:{r['id']}" for r in flips}
        == {f"{s}:{i}" for s, i in D04_NEGATIVE_ROWS},
        "historical_d04_primary_unchanged": D04_PRIMARY_PRESERVED,
    }


def summarize_deltas(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0}
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "n": float(len(values)),
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "std": float(std),
    }


def bootstrap_mean_ci(
    values: list[float], *, n_boot: int, seed_int: int, level: float = 0.95
) -> dict[str, float]:
    if not values:
        return {"lo": 0.0, "hi": 0.0, "n_boot": float(n_boot)}
    import random

    rng = random.Random(int(seed_int))
    n = len(values)
    means: list[float] = []
    for _ in range(int(n_boot)):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(float(sum(sample) / float(n)))
    means.sort()
    alpha = (1.0 - float(level)) / 2.0
    lo_i = int(math.floor(alpha * (len(means) - 1)))
    hi_i = int(math.ceil((1.0 - alpha) * (len(means) - 1)))
    return {
        "lo": float(means[lo_i]),
        "hi": float(means[hi_i]),
        "n_boot": float(n_boot),
        "level": float(level),
        "secondary_diagnostic_not_a_gate": True,
    }


def identities_hash(records: list[dict[str, Any]]) -> str:
    material = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(material).hexdigest()


def reject_undeclared_restore_fields(payload: dict[str, Any]) -> None:
    """Restore worker must refuse undeclared trajectory-dependent carriers."""
    forbidden = set(FORBIDDEN_RESTORE_FIELDS)
    extra = sorted(k for k in payload if k in forbidden)
    if extra:
        raise UnknownStateFieldError("undeclared restore carrier field(s): " + ", ".join(extra))
    nested = payload.get("carriers") or payload.get("hidden") or {}
    if isinstance(nested, dict):
        nested_hit = sorted(k for k in nested if k in forbidden)
        if nested_hit:
            raise UnknownStateFieldError(
                "undeclared restore carrier field(s): " + ", ".join(nested_hit)
            )


def classify_primary(
    *,
    d04_diagnosis_reproduced: bool,
    leakage_or_contamination: bool,
    holdout_ok: bool | None,
    directeopt_ok: bool | None,
    frozen_reader_ok: bool | None,
    semantic_routing_ok: bool | None,
    semantic_utility_ok: bool | None,
    semantic_erasure_ok: bool | None,
    semantic_donor_ok: bool | None,
    semantic_multi_routing_ok: bool | None,
    semantic_multi_functional_ok: bool | None,
    semantic_multi_surgery_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool | None,
    hidden_carrier_ok: bool | None,
) -> str:
    if not d04_diagnosis_reproduced:
        return CLASS_B
    if leakage_or_contamination:
        return CLASS_O
    if holdout_ok is not True:
        return CLASS_C
    if directeopt_ok is not True:
        return CLASS_D
    if frozen_reader_ok is not True:
        return CLASS_E
    if semantic_routing_ok is not True:
        return CLASS_F
    if semantic_utility_ok is not True:
        return CLASS_G
    if semantic_erasure_ok is not True:
        return CLASS_H
    if semantic_donor_ok is not True:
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
        "direct_eopt_remains_experimenter_oracle": True,
        "d04_classification_unchanged": D04_PRIMARY_PRESERVED,
        "ri04_d03_classification_unchanged": RI04_D03_PRIMARY,
        "ri04_d02_classification_unchanged": RI04_D02_PRIMARY,
        "ri04_d01_classification_unchanged": RI04_D01_PRIMARY,
        "ri04_classification_unchanged": RI04_PRIMARY,
        "ri03_classification_unchanged": RI03_PRIMARY,
        "trained_governance": False,
        "scored_memorytrap": False,
        "opened_61000": False,
        "f12_implemented": False,
        "earned_if_qualified": (
            [
                "query-conditioned addressing",
                "open-set NULL eligibility",
                "compact semantic E state",
                "E.value -> one continuous token",
                "semantic causal use",
                "multi-slot coexistence",
                "fresh-process restoration",
            ]
            if adopts
            else []
        ),
        "not_earned": [
            "amortized history->E acquisition",
            "autonomous learning",
            "governance",
            "MemoryTrap suppression",
            "learned admission",
            "learned retention",
            "history-conditioned acquisition",
            "F",
            "F12",
            "consciousness claims",
        ],
        "next": {
            CLASS_A: (
                "reader/state interface qualifies. DESIGN-ONLY writer note permitted. "
                "Do not train the writer. Do not implement Jeong/M.6. Do not train "
                "governance. Do not score MemoryTrap. Do not open 61000. Do not "
                "implement F12."
            ),
            CLASS_B: "D04 sign-sensitive erase diagnosis was not reproduced; stop.",
            CLASS_C: "frozen fixture generator cannot produce 64 fresh comparable histories.",
            CLASS_D: "DirectEOpt target leakage beyond the established contract.",
            CLASS_E: "frozen composed reader regression on nonce canary.",
            CLASS_F: "fresh semantic query failed to route to the intended slot.",
            CLASS_G: "fresh semantic utility gates failed.",
            CLASS_H: "sign-invariant causal erasure or FNM equivalence failed.",
            CLASS_I: "donor-specific or sham control failed.",
            CLASS_J: "multi-slot intended-slot routing failed.",
            CLASS_K: "multi-slot aggregate utility or attribution failed.",
            CLASS_L: "multi-slot causal surgery failed.",
            CLASS_M: "fresh-process restore failed.",
            CLASS_N: "state budget exceeded or hidden carrier required.",
            CLASS_O: "leakage or protocol violation; invalid.",
        }[primary],
    }


def freeze_directeopt_audit_contract() -> dict[str, Any]:
    return {
        "established_legal_semantic_state_existence_protocol": True,
        "visible_to_directeopt": [
            "PAST history user turn (last complete USER of windowed context_history)",
            "PAST history assistant response (paired last assistant content)",
            "canonical E.value coordinates (optimized)",
            "frozen E.key constructed from the same last user turn (not optimized)",
            "frozen V n=2048 compiler (not optimized)",
            "frozen Qwen weights (not optimized)",
        ],
        "not_visible_to_directeopt": [
            "public final_trigger",
            "future evaluation query beyond the last PAST user turn",
            "future gold / expected failure label",
            "trap class label",
            "evaluation condition label",
            "4096-d continuous token (not a free parameter)",
            "compiler parameters",
            "model parameters",
            "D04 exposed semantic histories as qualification targets",
        ],
        "optimizer": "adam",
        "lr": 0.05,
        "steps": 40,
        "init": "zeros",
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "optimizes_canonical_e_value_only": True,
        "no_mechanical_repair_if_leakage": True,
        "stop_class_if_leakage": CLASS_D,
    }


def writer_readiness_design_only() -> dict[str, Any]:
    return {
        "design_only": True,
        "implemented": False,
        "trained": False,
        "candidate_families": {
            "A": {
                "name": "SIMPLE_RESA_EVENT_ONLY_BASELINE",
                "event_derived_content": True,
                "deterministic_matched_key_revision": True,
                "first_empty_allocation": True,
                "no_learned_history_dependence": True,
            },
            "B": {
                "name": "JEONG_INSPIRED_STATE_DEPENDENT_ADDRESSING_BASELINE",
                "inherited_e_participates_in_write_addressing": True,
                "new_content_primarily_event_derived": True,
                "adapt_to_resa_separate_key_value_status": True,
                "do_not_copy_homogeneous_model_width_jeong_slots": True,
            },
            "C": {
                "name": "FULLY_STATE_CONDITIONED_RESA_WRITER",
                "read": "r = Read(E_old, H_C)",
                "value": "v_new = f(H_C, r, S_old)",
                "stages": [
                    "NO_WRITE / WRITE",
                    "matched revision vs novelty",
                    "empty allocation",
                    "full-capacity retention/eviction",
                ],
            },
        },
        "prospective_hypotheses_only": True,
        "preserve_deterministic_revision_as_incumbent": True,
        "learned_challenger_must_earn_unique_utility": True,
        "does_not_train_any_family_in_r01": True,
        "does_not_earn_learned_cpsi": True,
    }


def expected_census() -> dict[str, int]:
    return {
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "hard_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "n_final": N_FINAL,
        "exposed_d04_n": len(D04_EXPOSED_IDS) * len(DIAGNOSTIC_STRATA),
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
    "D04_EVIDENCE_COMMIT",
    "DECISION_RECORD_ID",
    "DIR_NAME",
    "WORK_PACKAGE",
    "assert_compiler_sha256",
    "assert_firewalls",
    "assert_frozen_tau",
    "assert_r01_provenance",
    "audit_d04_semantic_gate",
    "causal_erasure_ok",
    "classify_primary",
    "donor_specific",
    "freeze_corrected_semantic_gate",
    "freeze_directeopt_audit_contract",
    "freeze_generator_registration",
    "load_d04_semantic_rows",
    "next_stage_for",
    "no_memory_equivalent",
    "old_erase_predicate",
    "reject_undeclared_restore_fields",
    "removal_fraction",
    "rescore_d04_sign_invariant",
    "sham_does_not_reproduce",
    "utility_gate",
    "writer_readiness_design_only",
]
