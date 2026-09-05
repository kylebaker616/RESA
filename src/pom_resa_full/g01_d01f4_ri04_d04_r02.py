"""G01-D01F4-RI04-D04-R02: semantic effect identifiability requalification.

Empirical negligible-effect calibration, donor/sham specificity on
effect-bearing rows, stratum generality, directional donor panel,
multi-slot semantic memory, hard restore.

Does not rewrite RI04-D04 or RI04-D04-R01.
R01 remains SEMANTIC_SINGLE_SLOT_DONOR_CONTROL_FAILURE.
D04 remains COMPOSED_READER_SEMANTIC_PAYLOAD_FAILURE.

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
    D04_EXPOSED_IDS,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    EXPECTED_COMPILER_SHA256 as R01_EXPECTED_COMPILER_SHA256,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r01_holdout import (
    FROZEN_TAU as R01_FROZEN_TAU,
)
from pom_resa_full.fixtures.g01_d01f4_ri04_d04_r02_holdout import (
    CATASTROPHIC_DROP_FRAC,
    DEV_COMPILER_N_ANSWERS,
    DIAGNOSTIC_STRATA,
    DONOR_DIRECTION_PASS_FRAC,
    EFFECT_BEARING_COVERAGE_MIN,
    EFFECT_BEARING_STRATUM_MIN,
    EMBEDDING_INTERFACE_MAX_ABS_LOGIT,
    EPS_FLOOR,
    ESTIMATED_CUMULATIVE_CONSUMED_USD,
    ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_E_BYTES,
    EXPECTED_S_BYTES,
    EXPECTED_TOTAL_BYTES,
    FORBIDDEN_COMPILER_N8192_SHA256,
    FORBIDDEN_RESTORE_FIELDS,
    FROZEN_TAU,
    N_CALIBRATION,
    N_FINAL,
    PERCENTILE_Q,
    POM_INHERITED_STATE_CEILING_BYTES,
    R01_CANARY_IDS,
    R01_DONOR_DELTA_E,
    R01_DONOR_EFFECT,
    R01_DONOR_FAIL_ID,
    R01_EFFECT_REPRODUCE_EPS,
    R01_FAIL_ABS_REPRODUCE,
    R01_FINAL_IDS,
    R01_SHAM_DELTA_E,
    R01_SHAM_EFFECT,
    R01_SHAM_FAIL_ID,
    SELECTED_M,
    SEMANTIC_ROUTING_MIN,
    SPECIFICITY_PASS_FRAC,
    STRATUM_POSITIVE_FRAC_MIN,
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
from pom_resa_full.g01_d01f4_ri04_d01 import CLASS_D as RI04_D01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d01 import DIR_NAME as RI04_D01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d02 import CLASS_C as RI04_D02_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d02 import DIR_NAME as RI04_D02_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d03 import CLASS_C as RI04_D03_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d03 import DIR_NAME as RI04_D03_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04 import CLASS_G as D04_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04 import DIR_NAME as D04_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r01 import CLASS_I as R01_PRIMARY
from pom_resa_full.g01_d01f4_ri04_d04_r01 import DIR_NAME as R01_DIR_NAME
from pom_resa_full.g01_d01f4_ri04_d04_r01 import (
    causal_erasure_ok,
    no_memory_equivalent,
    utility_gate,
)
from pom_resa_full.g01_d01f4_ri04_d04_r01 import (
    donor_specific as r01_donor_specific,
)
from pom_resa_full.g01_d01f4_ri04_d04_r01 import (
    sham_does_not_reproduce as r01_sham_does_not_reproduce,
)
from pom_resa_full.paths import artifacts_dir, repo_root

WORK_PACKAGE = "G01-D01F4-RI04-D04-R02"
DIR_NAME = "G01_D01F4_RI04_D04_R02_Semantic_Effect_Identifiability"

CLASS_A = "EARLY_CONTINUOUS_MEMORY_TOKENS_V1_QUALIFIED"
CLASS_B = "FROZEN_READER_PROVENANCE_MISMATCH"
CLASS_C = "SEMANTIC_CALIBRATION_INVALID"
CLASS_D = "FRESH_SEMANTIC_HOLDOUT_INSUFFICIENT"
CLASS_E = "SEMANTIC_EFFECT_COVERAGE_FAILURE"
CLASS_F = "SEMANTIC_STRATUM_GENERALITY_FAILURE"
CLASS_G = "SEMANTIC_UTILITY_FAILURE"
CLASS_H = "SEMANTIC_CAUSAL_ERASURE_FAILURE"
CLASS_I = "SEMANTIC_SHAM_SPECIFICITY_FAILURE"
CLASS_J = "SEMANTIC_DONOR_SPECIFICITY_FAILURE"
CLASS_K = "SEMANTIC_DONOR_DIRECTION_FAILURE"
CLASS_L = "SEMANTIC_MULTI_SLOT_ROUTING_FAILURE"
CLASS_M = "SEMANTIC_MULTI_SLOT_FUNCTIONAL_FAILURE"
CLASS_N = "SEMANTIC_MULTI_SLOT_CAUSAL_SURGERY_FAILURE"
CLASS_O = "SEMANTIC_READER_POM_BOUNDARY_FAILURE"
CLASS_P = "STATE_BUDGET_OR_HIDDEN_CARRIER_FAILURE"
CLASS_Q = "INVALID_DATA_LEAKAGE_OR_PROTOCOL_VIOLATION"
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
    CLASS_P,
    CLASS_Q,
)

R01_EVIDENCE_COMMIT = "410cc7d4ca8c365e262a33259e719cd45e3d166c"
R01_REPORT_COMMIT = "ded82ac54ef9f0c05d96961d3cd50aa619e15fe2"
R01_REPORT_SUBJECT = "docs(G01-D01F4-RI04-D04-R01): record semantic reader requalification"
R01_PRIMARY_PRESERVED = R01_PRIMARY
D04_EVIDENCE_COMMIT = "147837a2185e6e26f8a2cd08960a4a78dbf4ccbb"
D04_PRIMARY_PRESERVED = D04_PRIMARY
RI04_D03_EVIDENCE_COMMIT = "10adcd404e026f740afafd53477dba4754a91dde"
RI04_D02_EVIDENCE_COMMIT = "211cc10aa7125fcc2dc2c681c683811e14aadf87"
RI04_D01_EVIDENCE_COMMIT = "2ca1532635dbdf6ec2cc688b808e3b0802817561"
RI04_EVIDENCE_COMMIT = "fa8dd7bb5d52a80b4defe4d9ce85a87ecd5b942c"

DECISION_RECORD_ID = "DR-2026-09-04-RESA-FULL-023"
DECISION_RECORD_RELPATH = (
    "docs/resa_full/DR-2026-09-04-RESA-FULL-023_Semantic_Effect_Identifiability.md"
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
)

NO_MEMORY_TOLERANCE = EMBEDDING_INTERFACE_MAX_ABS_LOGIT
REQUIRE_EXACT_WHEN_IDENTICAL_PATH = True
NOT_IDENTIFIABLE = "NOT_IDENTIFIABLE"
CAUSALLY_UNIDENTIFIABLE = "CAUSALLY_UNIDENTIFIABLE_AT_REGISTERED_RESOLUTION"
R01_FROZEN_HASH_KEYS: tuple[str, ...] = (
    "e_key_value_construction",
    "deterministic_key_reader",
    "ri04_continuous_token_insertion",
    "d03_v_n2048_compiler",
)

R01_REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "registration.json",
    "scientific_classification.json",
    "semantic_single_slot.csv",
    "summary.json",
    "provenance.json",
)

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "decision_record_pin.json",
    "provenance.json",
    "r01_failure_audit.json",
    "semantic_calibration_manifest.json",
    "semantic_calibration.csv",
    "negligible_effect_registration.json",
    "sham_nuisance_distribution.json",
    "random_nuisance_distribution.json",
    "donor_direction_fixture_manifest.json",
    "donor_direction_results.csv",
    "donor_direction_gates.json",
    "r02_final_partition_hashes.json",
    "semantic_single_slot.csv",
    "semantic_single_slot_summary.json",
    "semantic_effect_coverage.json",
    "semantic_stratum_analysis.json",
    "semantic_erasure_equivalence.json",
    "semantic_fnm_equivalence.json",
    "semantic_sham_specificity.json",
    "semantic_donor_specificity.json",
    "semantic_single_slot_gates.json",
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


def r01_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / R01_DIR_NAME


def d04_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / D04_DIR_NAME


def ri04_d03_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / RI04_D03_DIR_NAME


def skip_row(reason: str) -> dict[str, Any]:
    return {"ran": False, "reason": reason}


def assert_firewalls() -> None:
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 release freeze already triggered; R02 must not run")
    assert_promoted_61000_untouched()
    if SELECTED_M != 1:
        raise InvalidConfigError("R02 is sealed to M=1")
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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def empirical_percentile(values: list[float], q: float) -> float:
    xs = sorted(float(v) for v in values)
    if not xs:
        raise InvalidConfigError("empirical percentile requires a non-empty sample")
    if len(xs) == 1:
        return xs[0]
    pos = float(q) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    weight = pos - lo
    return float(xs[lo] * (1.0 - weight) + xs[hi] * weight)


def register_epsilon_semantic(
    abs_sham_effects: list[float],
    *,
    abs_random_effects: list[float] | None = None,
) -> dict[str, Any]:
    """CALIBRATION-only. R01 FINAL outcomes are not an input."""
    _ = abs_random_effects
    sham_p95 = empirical_percentile(list(abs_sham_effects), PERCENTILE_Q)
    random_p95 = (
        empirical_percentile(list(abs_random_effects), PERCENTILE_Q) if abs_random_effects else None
    )
    epsilon = max(float(EPS_FLOOR), float(sham_p95))
    return {
        "registered_before_r02_final": True,
        "source": "calibration_only",
        "r01_final_outcomes_not_used": True,
        "do_not_enlarge_to_random_controls": True,
        "eps_floor": EPS_FLOOR,
        "sham_p95": float(sham_p95),
        "random_p95": random_p95,
        "epsilon_semantic": float(epsilon),
        "n_sham": len(abs_sham_effects),
        "n_random": len(abs_random_effects or []),
        "percentile_q": PERCENTILE_Q,
    }


def effect_bearing(delta_e: float, *, epsilon_semantic: float) -> bool:
    return abs(float(delta_e)) > float(epsilon_semantic)


def causal_specificity_label(delta_e: float, *, epsilon_semantic: float) -> str:
    if effect_bearing(delta_e, epsilon_semantic=epsilon_semantic):
        return "IDENTIFIABLE"
    return NOT_IDENTIFIABLE


def donor_specific(delta_e: float, donor_delta: float, *, eps: float) -> bool:
    return abs(float(donor_delta) - float(delta_e)) > float(eps)


def sham_does_not_reproduce(delta_e: float, sham_delta: float, *, eps: float) -> bool:
    return abs(float(sham_delta) - float(delta_e)) > float(eps)


def identities_hash(records: list[dict[str, Any]]) -> str:
    material = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(material).hexdigest()


def reject_undeclared_restore_fields(payload: dict[str, Any]) -> None:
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


def load_r01_semantic_rows(*, root: Path | None = None) -> list[dict[str, Any]]:
    path = r01_dir(root=root) / "semantic_single_slot.csv"
    if not path.is_file():
        raise InvalidConfigError(f"R01 semantic_single_slot.csv missing at {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 64:
        raise InvalidConfigError(f"R01 semantic rows expected 64, found {len(rows)}")
    return rows


def audit_r01_donor_sham(*, root: Path | None = None) -> dict[str, Any]:
    """Reproduce the historical R01 donor/sham failure. Does not rewrite R01."""
    rows = load_r01_semantic_rows(root=root)
    donor_diffs: list[dict[str, Any]] = []
    sham_diffs: list[dict[str, Any]] = []
    donor_fail: list[str] = []
    sham_fail: list[str] = []
    for row in rows:
        fid = str(row["fixture_id"])
        delta_e = float(row["delta_e"])
        donor_delta = float(row["donor_delta"])
        sham_delta = float(row["sham_delta"])
        donor_diff = abs(donor_delta - delta_e)
        sham_diff = abs(sham_delta - delta_e)
        donor_ok = r01_donor_specific(delta_e, donor_delta, eps=R01_EFFECT_REPRODUCE_EPS)
        sham_ok = r01_sham_does_not_reproduce(delta_e, sham_delta, eps=R01_EFFECT_REPRODUCE_EPS)
        donor_diffs.append(
            {
                "fixture_id": fid,
                "delta_e": delta_e,
                "donor_delta": donor_delta,
                "abs_diff": donor_diff,
                "donor_ok": donor_ok,
            }
        )
        sham_diffs.append(
            {
                "fixture_id": fid,
                "delta_e": delta_e,
                "sham_delta": sham_delta,
                "abs_diff": sham_diff,
                "sham_ok": sham_ok,
            }
        )
        if not donor_ok:
            donor_fail.append(fid)
        if not sham_ok:
            sham_fail.append(fid)
    donor_row = next(r for r in donor_diffs if r["fixture_id"] == R01_DONOR_FAIL_ID)
    sham_row = next(r for r in sham_diffs if r["fixture_id"] == R01_SHAM_FAIL_ID)
    donor_reproduced = (
        donor_fail == [R01_DONOR_FAIL_ID]
        and abs(float(donor_row["delta_e"]) - R01_DONOR_DELTA_E) <= R01_FAIL_ABS_REPRODUCE
        and abs(float(donor_row["donor_delta"]) - R01_DONOR_EFFECT) <= R01_FAIL_ABS_REPRODUCE
    )
    sham_reproduced = (
        sham_fail == [R01_SHAM_FAIL_ID]
        and abs(float(sham_row["delta_e"]) - R01_SHAM_DELTA_E) <= R01_FAIL_ABS_REPRODUCE
        and abs(float(sham_row["sham_delta"]) - R01_SHAM_EFFECT) <= R01_FAIL_ABS_REPRODUCE
    )
    classification = json.loads(
        (r01_dir(root=root) / "scientific_classification.json").read_text(encoding="utf-8")
    )
    primary = str(classification.get("primary"))
    return {
        "donor_metric": "abs(donor_delta - delta_e) > 0.001",
        "sham_metric": "abs(sham_delta - delta_e) > 0.001",
        "eps": R01_EFFECT_REPRODUCE_EPS,
        "n": len(rows),
        "donor_n_pass": sum(1 for r in donor_diffs if r["donor_ok"]),
        "sham_n_pass": sum(1 for r in sham_diffs if r["sham_ok"]),
        "donor_fail_ids": donor_fail,
        "sham_fail_ids": sham_fail,
        "expected_donor_fail_id": R01_DONOR_FAIL_ID,
        "expected_sham_fail_id": R01_SHAM_FAIL_ID,
        "donor_fail_row": donor_row,
        "sham_fail_row": sham_row,
        "donor_differences": donor_diffs,
        "sham_differences": sham_diffs,
        "intact_delta_e": [
            {"fixture_id": str(r["fixture_id"]), "delta_e": float(r["delta_e"])} for r in rows
        ],
        "failing_rows_reproduced": bool(donor_reproduced and sham_reproduced),
        "historical_r01_primary": primary,
        "historical_r01_primary_unchanged": primary == R01_PRIMARY_PRESERVED,
        "does_not_rewrite_r01": True,
        "does_not_rescore_r01_as_pass": True,
    }


def effect_coverage_gate(rows: list[dict[str, Any]], *, epsilon_semantic: float) -> dict[str, Any]:
    n = len(rows)
    bearing = [
        r for r in rows if effect_bearing(float(r["delta_e"]), epsilon_semantic=epsilon_semantic)
    ]
    overall = (len(bearing) / float(n)) if n else 0.0
    by_stratum: dict[str, dict[str, Any]] = {}
    stratum_ok = True
    for stratum in DIAGNOSTIC_STRATA:
        srows = [r for r in rows if r["stratum"] == stratum]
        sb = [
            r
            for r in srows
            if effect_bearing(float(r["delta_e"]), epsilon_semantic=epsilon_semantic)
        ]
        frac = (len(sb) / float(len(srows))) if srows else 0.0
        ok = frac >= float(EFFECT_BEARING_STRATUM_MIN)
        stratum_ok = stratum_ok and ok
        by_stratum[stratum] = {
            "n": len(srows),
            "n_effect_bearing": len(sb),
            "fraction": frac,
            "ok": ok,
        }
    overall_ok = overall >= float(EFFECT_BEARING_COVERAGE_MIN)
    return {
        "computed_before_donor_sham_filtering": True,
        "n": n,
        "n_effect_bearing": len(bearing),
        "overall_fraction": overall,
        "overall_ok": overall_ok,
        "stratum_ok": stratum_ok,
        "by_stratum": by_stratum,
        "coverage_ok": bool(overall_ok and stratum_ok),
        "thresholds": {
            "overall_min": EFFECT_BEARING_COVERAGE_MIN,
            "stratum_min": EFFECT_BEARING_STRATUM_MIN,
        },
    }


def stratum_generality_gate(
    rows: list[dict[str, Any]], *, epsilon_semantic: float
) -> dict[str, Any]:
    by_stratum: dict[str, dict[str, Any]] = {}
    all_ok = True
    for stratum in DIAGNOSTIC_STRATA:
        srows = [r for r in rows if r["stratum"] == stratum]
        deltas = [float(r["delta_e"]) for r in srows]
        mean = float(statistics.fmean(deltas)) if deltas else 0.0
        median = float(statistics.median(deltas)) if deltas else 0.0
        pos_frac = (sum(1 for d in deltas if d > 0.0) / float(len(deltas))) if deltas else 0.0
        bearing_frac = (
            sum(1 for d in deltas if effect_bearing(d, epsilon_semantic=epsilon_semantic))
            / float(len(deltas))
            if deltas
            else 0.0
        )
        frees = [float(r.get("free_delta", 0.0)) for r in srows]
        mean_free = float(statistics.fmean(frees)) if frees else 0.0
        mean_ok = mean > 0.0
        pos_ok = pos_frac >= float(STRATUM_POSITIVE_FRAC_MIN)
        ok = bool(mean_ok and pos_ok)
        all_ok = all_ok and ok
        by_stratum[stratum] = {
            "n": len(srows),
            "mean_delta_tf": mean,
            "median_delta_tf": median,
            "positive_frac": pos_frac,
            "effect_bearing_frac": bearing_frac,
            "mean_free_delta": mean_free,
            "mean_exceeds_epsilon_semantic": mean > float(epsilon_semantic),
            "mean_ok": mean_ok,
            "positive_frac_ok": pos_ok,
            "ok": ok,
        }
    return {
        "by_stratum": by_stratum,
        "stratum_generality_ok": all_ok,
        "cannot_be_bypassed_by_other_strata": True,
        "thresholds": {
            "mean_delta_tf": "> 0",
            "positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
        },
        "secondary_diagnostic": "mean_exceeds_epsilon_semantic",
    }


def specificity_on_effect_bearing(
    rows: list[dict[str, Any]],
    *,
    epsilon_semantic: float,
    kind: str,
) -> dict[str, Any]:
    labels: list[dict[str, Any]] = []
    identifiable: list[dict[str, Any]] = []
    for row in rows:
        delta_e = float(row["delta_e"])
        bearing = effect_bearing(delta_e, epsilon_semantic=epsilon_semantic)
        if kind == "sham":
            control = float(row["sham_delta"])
            ok = sham_does_not_reproduce(delta_e, control, eps=epsilon_semantic)
            abs_diff = abs(delta_e - control)
        else:
            control = float(row["donor_delta"])
            ok = donor_specific(delta_e, control, eps=epsilon_semantic)
            abs_diff = abs(delta_e - control)
        rec = {
            "fixture_id": row["fixture_id"],
            "stratum": row["stratum"],
            "delta_e": delta_e,
            "control_delta": control,
            "abs_diff": abs_diff,
            "effect_bearing": bearing,
            "label": "IDENTIFIABLE" if bearing else NOT_IDENTIFIABLE,
            "ok": ok if bearing else None,
        }
        labels.append(rec)
        if bearing:
            identifiable.append(rec)
    n_id = len(identifiable)
    n_pass = sum(1 for r in identifiable if r["ok"])
    frac = (n_pass / float(n_id)) if n_id else 0.0
    return {
        "kind": kind,
        "epsilon_semantic": float(epsilon_semantic),
        "n_rows": len(rows),
        "n_effect_bearing": n_id,
        "n_not_identifiable": len(rows) - n_id,
        "n_pass": n_pass,
        "pass_frac": frac,
        "ok": bool(n_id > 0 and frac >= float(SPECIFICITY_PASS_FRAC)),
        "threshold": SPECIFICITY_PASS_FRAC,
        "non_effect_bearing_are_not_identifiable": True,
        "rows": labels,
    }


def donor_direction_pair_ok(
    *,
    c_a: float,
    c_b: float,
    c_a_donor_b: float,
    epsilon_semantic: float,
) -> dict[str, Any]:
    """Directional contrast plus donor-value substitution flip."""
    intact_a = float(c_a) > float(epsilon_semantic)
    intact_b = float(c_b) > float(epsilon_semantic)
    # After transplanting B into A, contrast should favor the donor target B.
    toward_donor = -float(c_a_donor_b)
    flipped = toward_donor > float(epsilon_semantic)
    return {
        "intact_a_ok": intact_a,
        "intact_b_ok": intact_b,
        "flip_toward_donor": flipped,
        "ok": bool(intact_a and intact_b and flipped),
        "c_a": float(c_a),
        "c_b": float(c_b),
        "c_a_after_donor_b": float(c_a_donor_b),
        "toward_donor": float(toward_donor),
    }


def donor_direction_gate(
    pair_rows: list[dict[str, Any]], *, epsilon_semantic: float
) -> dict[str, Any]:
    n = len(pair_rows)
    intact_pass = sum(1 for r in pair_rows if r.get("intact_a_ok") and r.get("intact_b_ok"))
    flip_pass = sum(1 for r in pair_rows if r.get("flip_toward_donor"))
    both_pass = sum(1 for r in pair_rows if r.get("ok"))
    erase_ok = sum(1 for r in pair_rows if r.get("erase_contrast_eliminated"))
    fnm_ok = sum(1 for r in pair_rows if r.get("fnm_contrast_eliminated"))
    sham_coherent = sum(1 for r in pair_rows if r.get("sham_coherent"))
    random_coherent = sum(1 for r in pair_rows if r.get("random_coherent"))
    intact_frac = intact_pass / float(n) if n else 0.0
    flip_frac = flip_pass / float(n) if n else 0.0
    both_frac = both_pass / float(n) if n else 0.0
    erase_frac = erase_ok / float(n) if n else 0.0
    fnm_frac = fnm_ok / float(n) if n else 0.0
    sham_frac = sham_coherent / float(n) if n else 0.0
    random_frac = random_coherent / float(n) if n else 0.0
    thr = float(DONOR_DIRECTION_PASS_FRAC)
    ok = bool(
        intact_frac >= thr
        and flip_frac >= thr
        and both_frac >= thr
        and erase_frac >= thr
        and fnm_frac >= thr
        and sham_frac < thr
        and random_frac < thr
    )
    return {
        "n_pairs": n,
        "epsilon_semantic": float(epsilon_semantic),
        "intact_pass_frac": intact_frac,
        "flip_pass_frac": flip_frac,
        "both_pass_frac": both_frac,
        "erase_eliminated_frac": erase_frac,
        "fnm_eliminated_frac": fnm_frac,
        "sham_coherent_frac": sham_frac,
        "random_coherent_frac": random_frac,
        "threshold": thr,
        "ok": ok,
        "control_only_not_utility_panel": True,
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


def classify_primary(
    *,
    frozen_reader_ok: bool,
    leakage_or_contamination: bool,
    calibration_ok: bool | None,
    holdout_ok: bool | None,
    effect_coverage_ok: bool | None,
    stratum_generality_ok: bool | None,
    semantic_utility_ok: bool | None,
    semantic_erasure_ok: bool | None,
    sham_specificity_ok: bool | None,
    donor_specificity_ok: bool | None,
    donor_direction_ok: bool | None,
    semantic_multi_routing_ok: bool | None,
    semantic_multi_functional_ok: bool | None,
    semantic_multi_surgery_ok: bool | None,
    restore_ok: bool | None,
    census_ok: bool | None,
    hidden_carrier_ok: bool | None,
) -> str:
    if not frozen_reader_ok:
        return CLASS_B
    if calibration_ok is not True:
        return CLASS_C
    if holdout_ok is not True:
        return CLASS_D
    if leakage_or_contamination:
        return CLASS_Q
    if effect_coverage_ok is not True:
        return CLASS_E
    if stratum_generality_ok is not True:
        return CLASS_F
    if semantic_utility_ok is not True:
        return CLASS_G
    if semantic_erasure_ok is not True:
        return CLASS_H
    if sham_specificity_ok is not True:
        return CLASS_I
    if donor_specificity_ok is not True:
        return CLASS_J
    if donor_direction_ok is not True:
        return CLASS_K
    if semantic_multi_routing_ok is not True:
        return CLASS_L
    if semantic_multi_functional_ok is not True:
        return CLASS_M
    if semantic_multi_surgery_ok is not True:
        return CLASS_N
    if restore_ok is not True:
        return CLASS_O
    if census_ok is not True or hidden_carrier_ok is not True:
        return CLASS_P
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
        "r01_classification_unchanged": R01_PRIMARY_PRESERVED,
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
                "bounded reader/state interface",
                "query-conditioned selection",
                "open-set NULL eligibility",
                "compact semantic state",
                "one-token semantic payload",
                "causal semantic state use",
                "multi-slot semantic coexistence",
                "surgical intervention",
                "hard restore",
            ]
            if adopts
            else []
        ),
        "not_earned": [
            "automatic history->E acquisition",
            "continual learning",
            "learned governance",
            "stale/trap/conflict suppression",
            "learned admission",
            "learned retention",
            "history-conditioned acquisition",
            "F",
            "F12",
            "consciousness",
        ],
        "next": {
            CLASS_A: (
                "reader/state interface qualifies. DESIGN-ONLY writer note permitted. "
                "Do not train the writer. Do not implement Jeong/M.6. Do not train "
                "governance. Do not score MemoryTrap. Do not open 61000. Do not "
                "implement F12."
            ),
            CLASS_B: "frozen reader architecture drifted from R01; stop.",
            CLASS_C: "calibration namespace invalid or epsilon could not be registered.",
            CLASS_D: "fresh R02 FINAL holdout insufficient or overlapped prior sets.",
            CLASS_E: "effect-bearing coverage failed overall or per stratum.",
            CLASS_F: "a semantic stratum failed mean>0 or positive-fraction>=0.50.",
            CLASS_G: "naturalistic utility gates failed on all rows.",
            CLASS_H: "sign-invariant causal erasure or FNM equivalence failed.",
            CLASS_I: "sham specificity failed among effect-bearing rows.",
            CLASS_J: "donor specificity failed among effect-bearing rows.",
            CLASS_K: "directional semantic donor panel failed.",
            CLASS_L: "multi-slot intended-slot routing or open-set NULL failed.",
            CLASS_M: "multi-slot aggregate utility failed or dropped catastrophically.",
            CLASS_N: "multi-slot causal surgery failed.",
            CLASS_O: "fresh-process restore failed.",
            CLASS_P: "state budget exceeded or hidden carrier required.",
            CLASS_Q: "leakage or protocol violation; invalid.",
        }[primary],
    }


def interpretation_corrections() -> dict[str, Any]:
    return {
        "recorded_before_outputs": True,
        "r01_historical_primary_unchanged": R01_PRIMARY_PRESERVED,
        "d04_historical_primary_unchanged": D04_PRIMARY_PRESERVED,
        "r01_remains_valid_failure_under_eps_0_001": True,
        "does_not_rewrite_d04": True,
        "does_not_rewrite_r01": True,
        "does_not_rescore_r01_as_pass": True,
        "does_not_merely_relax_eps": True,
        "epsilon_from_calibration_only": True,
        "r01_final_cannot_influence_epsilon_semantic": True,
        "effect_bearing_symmetric_in_sign": True,
        "non_effect_bearing_is_not_identifiable": True,
        "utility_on_all_rows": True,
        "causal_specificity_on_effect_bearing_rows": True,
        "effect_coverage_before_donor_sham_filtering": True,
        "stratum_gates_cannot_be_bypassed": True,
        "erase_fnm_sign_invariant_on_all_rows": True,
        "numerical_donor_inequality_preserved_as_historical_diagnostic": True,
        "directional_donor_panel_is_control_only": True,
        "direct_eopt_is_experimenter_oracle_not_amortized_writer": True,
        "open_set_null_is_routing_eligibility_only": True,
        "does_not_solve_learned_governance": True,
        "does_not_solve_memorytrap": True,
        "does_not_authorize_history_to_e_writer": True,
        "does_not_authorize_f12": True,
    }


def freeze_prospective_gates() -> dict[str, Any]:
    return {
        "registered_before_r02_final": True,
        "epsilon_semantic_source": "calibration_only",
        "do_not_choose_epsilon_from_r01_final": True,
        "do_not_enlarge_epsilon_to_random_controls": True,
        "utility_on_all_rows": True,
        "causal_specificity_on_effect_bearing_only": True,
        "effect_bearing_definition": "abs(delta_E) > epsilon_semantic",
        "effect_bearing_symmetric": True,
        "utility_thresholds": {
            "semantic_routing_min": SEMANTIC_ROUTING_MIN,
            "mean_delta_tf_min": TF_MEAN_DELTA_MIN,
            "positive_frac_min": TF_POSITIVE_FRAC_MIN,
            "mean_free_generation_lift": "> 0",
        },
        "effect_coverage": {
            "overall_min": EFFECT_BEARING_COVERAGE_MIN,
            "stratum_min": EFFECT_BEARING_STRATUM_MIN,
        },
        "stratum_generality": {
            "mean_delta_tf": "> 0",
            "positive_frac_min": STRATUM_POSITIVE_FRAC_MIN,
        },
        "erasure_fnm": "R01 sign-invariant no-memory equivalence on ALL rows",
        "sham_specificity": {
            "predicate": "abs(delta_E - delta_SHAM) > epsilon_semantic",
            "on": "effect_bearing_rows",
            "pass_frac_min": SPECIFICITY_PASS_FRAC,
        },
        "donor_specificity": {
            "predicate": "abs(delta_E - delta_DONOR) > epsilon_semantic",
            "on": "effect_bearing_rows",
            "pass_frac_min": SPECIFICITY_PASS_FRAC,
            "historical_numerical_inequality_preserved": True,
        },
        "donor_direction": {
            "n_pairs": 32,
            "pass_frac_min": DONOR_DIRECTION_PASS_FRAC,
            "control_only": True,
        },
        "multi_slot": {
            "routing_min": 0.95,
            "open_set_null_min": 0.95,
            "aggregate_delta_tf": "> 0",
            "catastrophic_drop_frac": CATASTROPHIC_DROP_FRAC,
        },
        "no_memory_tolerance": NO_MEMORY_TOLERANCE,
        "require_exact_when_identical_path": REQUIRE_EXACT_WHEN_IDENTICAL_PATH,
    }


def writer_readiness_design_only() -> dict[str, Any]:
    return {
        "design_only": True,
        "implemented": False,
        "trained": False,
        "candidate_families": {
            "A": {
                "name": "SIMPLE_RESA_EVENT_ONLY_WRITER",
                "event_derived_content": True,
                "deterministic_matched_key_revision": True,
                "first_empty_allocation": True,
                "no_learned_history_dependence": True,
            },
            "B": {
                "name": "JEONG_INSPIRED_STATE_DEPENDENT_WRITE_ADDRESSING",
                "inherited_e_participates_in_write_addressing": True,
                "new_content_primarily_event_derived": True,
                "adapt_to_resa_separate_key_value_status": True,
                "jeong_m6_is_architectural_hypothesis_not_qualified_component": True,
            },
            "C": {
                "name": "FULLY_STATE_CONDITIONED_WRITER",
                "read": "r = Read(E_old, H_C)",
                "value": "v_new = f(H_C, r, S_old)",
                "keep_separate": [
                    "WRITE / NO_WRITE",
                    "revision match",
                    "novel allocation",
                    "capacity retention",
                    "E.key",
                    "E.value",
                    "provenance/status",
                ],
            },
        },
        "prospective_hypotheses_only": True,
        "preserve_deterministic_revision_as_incumbent": True,
        "learned_challenger_must_earn_unique_utility": True,
        "does_not_train_any_family_in_r02": True,
        "does_not_earn_learned_cpsi": True,
    }


def assert_r02_provenance() -> dict[str, Any]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != ADOPTED_8B_BRANCH:
        raise InvalidConfigError(f"expected branch {ADOPTED_8B_BRANCH}, found {branch}")
    head = _git("rev-parse", "HEAD")
    try:
        _git("cat-file", "-t", R01_EVIDENCE_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04-D04-R01 evidence commit {R01_EVIDENCE_COMMIT} not in git history"
        ) from exc
    try:
        _git("cat-file", "-t", R01_REPORT_COMMIT)
    except Exception as exc:
        raise InvalidConfigError(
            f"RI04-D04-R01 report commit {R01_REPORT_COMMIT} not in git history"
        ) from exc
    discovered_r01_report = _discover_report_commit(
        evidence=R01_EVIDENCE_COMMIT,
        subject=R01_REPORT_SUBJECT,
        label="RI04-D04-R01",
    )
    if discovered_r01_report != R01_REPORT_COMMIT:
        raise InvalidConfigError(
            f"R01 report commit drifted: expected {R01_REPORT_COMMIT}, "
            f"found {discovered_r01_report}"
        )
    parent = _git("rev-parse", f"{R01_REPORT_COMMIT}^")
    if parent != R01_EVIDENCE_COMMIT:
        raise InvalidConfigError("R01 report parent is not the required evidence commit")
    _assert_primary(r01_dir() / "scientific_classification.json", R01_PRIMARY_PRESERVED, "R01")
    _assert_primary(d04_dir() / "scientific_classification.json", D04_PRIMARY_PRESERVED, "D04")
    _assert_primary(
        artifacts_dir() / RI04_D03_DIR_NAME / "scientific_classification.json",
        RI04_D03_PRIMARY,
        "RI04-D03",
    )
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
    if R01_FROZEN_TAU != FROZEN_TAU:
        raise InvalidConfigError("R02 tau pin drifted from R01")
    if R01_EXPECTED_COMPILER_SHA256 != EXPECTED_COMPILER_SHA256:
        raise InvalidConfigError("R02 compiler pin drifted from R01")
    return {
        "branch": branch,
        "head_commit": head,
        "r01_evidence_commit": R01_EVIDENCE_COMMIT,
        "r01_report_commit": R01_REPORT_COMMIT,
        "r01_primary_preserved": R01_PRIMARY_PRESERVED,
        "d04_evidence_commit": D04_EVIDENCE_COMMIT,
        "d04_primary_preserved": D04_PRIMARY_PRESERVED,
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
        "does_not_rescore_r01_as_pass": True,
        "decision_record_id": DECISION_RECORD_ID,
        "inspected_occupied_ids": list(INSPECTED_DR_IDS),
        "frozen_tau": FROZEN_TAU,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "user_observed_total_funded_usd": USER_OBSERVED_TOTAL_FUNDED_USD,
        "user_observed_balance_usd": USER_OBSERVED_BALANCE_USD,
        "estimated_cumulative_consumed_usd": ESTIMATED_CUMULATIVE_CONSUMED_USD,
        "estimated_remaining_to_hard_stop_usd": ESTIMATED_REMAINING_TO_HARD_STOP_USD,
    }


def freeze_directeopt_audit_contract() -> dict[str, Any]:
    return {
        "established_legal_semantic_state_existence_protocol": True,
        "inherited_from_r01_unchanged": True,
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
            "D04/R01 exposed semantic histories as qualification targets",
        ],
        "optimizer": "adam",
        "lr": 0.05,
        "steps": 40,
        "init": "zeros",
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "optimizes_canonical_e_value_only": True,
        "no_mechanical_repair_if_leakage": True,
        "stop_class_if_leakage": CLASS_Q,
    }


def expected_census() -> dict[str, int]:
    return {
        "expected_e_bytes": EXPECTED_E_BYTES,
        "expected_s_bytes": EXPECTED_S_BYTES,
        "expected_total_bytes": EXPECTED_TOTAL_BYTES,
        "hard_ceiling_bytes": POM_INHERITED_STATE_CEILING_BYTES,
        "n_final": N_FINAL,
        "n_calibration": N_CALIBRATION,
        "exposed_d04_n": len(D04_EXPOSED_IDS) * len(DIAGNOSTIC_STRATA),
        "exposed_r01_final_n": len(R01_FINAL_IDS) * len(DIAGNOSTIC_STRATA),
        "exposed_r01_canary_n": len(R01_CANARY_IDS) * len(DIAGNOSTIC_STRATA),
    }


def directeopt_source_sha256() -> str:
    from pom_resa_full.g01_d01f4_ri04_d04_r01_run import _direct_eopt_value

    return sha256_text(inspect.getsource(_direct_eopt_value))


__all__ = [
    "ALLOWED_CLASSES",
    "CAUSALLY_UNIDENTIFIABLE",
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
    "CLASS_P",
    "CLASS_Q",
    "DECISION_RECORD_ID",
    "DIR_NAME",
    "NOT_IDENTIFIABLE",
    "R01_EVIDENCE_COMMIT",
    "R01_FROZEN_HASH_KEYS",
    "R01_PRIMARY_PRESERVED",
    "R01_REPORT_COMMIT",
    "WORK_PACKAGE",
    "assert_compiler_sha256",
    "assert_firewalls",
    "assert_frozen_tau",
    "assert_r02_provenance",
    "audit_r01_donor_sham",
    "bootstrap_mean_ci",
    "causal_erasure_ok",
    "causal_specificity_label",
    "classify_primary",
    "directeopt_source_sha256",
    "donor_direction_gate",
    "donor_direction_pair_ok",
    "donor_specific",
    "effect_bearing",
    "effect_coverage_gate",
    "empirical_percentile",
    "freeze_directeopt_audit_contract",
    "freeze_generator_registration",
    "freeze_prospective_gates",
    "identities_hash",
    "interpretation_corrections",
    "next_stage_for",
    "no_memory_equivalent",
    "register_epsilon_semantic",
    "reject_undeclared_restore_fields",
    "sham_does_not_reproduce",
    "specificity_on_effect_bearing",
    "stratum_generality_gate",
    "summarize_deltas",
    "utility_gate",
    "writer_readiness_design_only",
]
