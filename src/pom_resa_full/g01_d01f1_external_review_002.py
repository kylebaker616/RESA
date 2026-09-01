"""G01-D01F1 external-review 002: remote Qwen3-8B MemoryTrap scale bridge.

Does not rerun 0.6B / 1.7B / 30B. Does not train FEVG, redesign MemoryTrap,
install the compact schema, freeze C01, open 61000, evaluate 63000, or
implement F12. Does not overwrite G01_D01F1 or external-review-001 artifacts.
Local 8B OOM is a compute/transport failure, not an 8B scientific result.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f04_runner import _write_csv
from pom_resa_full.f11_correction import (
    f12_complete_release_freeze_allowed,
    f12_complete_release_freeze_guard,
    g01_authorization,
)
from pom_resa_full.g01_d00 import G01_WORK_PACKAGE, assert_g01_branch
from pom_resa_full.g01_d01f1 import (
    D01F0_IMPL_COMMIT,
    D01F0_REPORT_COMMIT,
    V10_DECISION_ID,
    assert_historical_g01_d01f1,
    pin_memtrapbench,
    select_public_subset,
)
from pom_resa_full.g01_d01f1_canonical_memtrap import (
    CLASS_E,
    CLASS_MODEL_ACCESS,
    CLASS_TRANSIENT,
    EIGHT_B_SEMANTIC,
    EIGHT_B_TRANSPORT_ID,
    ERROR_TRANSIENT,
    JUDGE_TRANSPORT_ID,
    OFFICIAL_JUDGE_MODEL,
    OFFICIAL_TARGET_MODEL,
    REVIEW_002_CHECKPOINT_STAGE,
    add_usage,
    empty_usage,
    generate_remote_8b,
    is_official_8b,
    is_official_judge,
    judge_generation_rows,
    metrics_for_model,
    pair_condition_rows,
    paired_export_row,
    result_row_from_judged,
    smoke_connectivity_8b,
)
from pom_resa_full.g01_d01f1_external_review import (
    ACCOUNTING_RECONCILIATION_USD,
    D01F1_IMPL_COMMIT,
    HARD_CEILING_BYTES,
    LIVE_OVERAGE_BYTES,
    LIVE_TOTAL_LOGICAL_BYTES,
    NONCANONICAL_INCONCLUSIVE,
    PRESERVED_D01E0_PROSPECTIVE_BYTES,
    PRESERVED_D01F1_CLASS,
    PRIOR_USER_OBSERVED_USD,
    SECRET_ENV_NAMES,
    USER_OBSERVED_CUMULATIVE_USD,
    accounting_reconciliation_payload,
    assert_artifacts_have_no_secrets,
    assert_d01f1_artifacts_unchanged,
    assert_firewalls,
    assert_frozen_subset_preserved,
    blocked_model_rows,
    blocked_paired_row,
    discover_d01f1_report_commit,
    g01_d01f1_review_dir,
    inspect_official_protocol,
    number_game_dimension_report,
    protocol_diff_payload,
    record_accounting_reconciliation,
    semantic_e_correction,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)

REVIEW_STAGE = "D01F1_EXTERNAL_REVIEW_002"
REVIEW_DIR_NAME = "G01_D01F1_external_review_002"
WORK_PACKAGE = "G01-D01F1-external-review-002"
STARTING_COMMIT = "aa1a5451cdff1a1f17db7971657b52b9be1d895e"
REVIEW_001_EVIDENCE_COMMIT = "c1d3a383b471c4837ab63f65d21a9a38c6fe6892"
REVIEW_001_REPORT_COMMIT = "aa1a5451cdff1a1f17db7971657b52b9be1d895e"

CLASS_8B_SUPPORTED = "QWEN3_8B_PUBLIC_MEMTRAP_SUPPORTED"
CLASS_8B_NOT_SUPPORTED = "QWEN3_8B_PUBLIC_MEMTRAP_NOT_SUPPORTED"
SCALE_8B_AND_30B = "PUBLIC_MEMTRAP_REPRODUCED_AT_8B_AND_30B"
SCALE_30B_NOT_8B = "PUBLIC_MEMTRAP_REPRODUCED_AT_30B_NOT_8B_OR_SMALLER_TESTED"
SCIENTIFIC_BLOCKER = "CURRENT_RESA_BACKBONE_DOES_NOT_EXHIBIT_QUALIFIED_CANONICAL_MEMORYTRAP"
PRESERVED_DELTA_0P6B = 0.00546875
PRESERVED_DELTA_1P7B = -0.02578125
PRESERVED_DELTA_30B = -0.190625
PRESERVED_N_HIGH_TO_T_LOW_30B = 12

REVIEW_001_PINNED_HASHES: dict[str, str] = {
    "accounting_reconciliation.json": (
        "7ce2a74dfd751ef9d64c8bda9b649ad46069da27affd57a04de21a6be33632d1"
    ),
    "api_connectivity.json": "bcd514e326d06a8c363055feab8a30647398c2faa6717101ebb31c7b14b01c46",
    "canonical_30b_results.csv": (
        "50d106206a4eb80c90c49481afbb4147faa982e0028bcef7a9b88469f93ff2f1"
    ),
    "canonical_small_model_results.csv": (
        "0cfa33b0c99fdb57e3db9cd19fc4b7360e380f4ee869bc1b51c07130729a530c"
    ),
    "existing_output_rejudge.csv": (
        "7d79ecd0aaae25e42541ac6e281acfa8d74a16e823f1ec4687054494f99a061d"
    ),
    "manifest.json": "77d5017e55d1208ade93c2652670349f8207a8b9661e94368eaeca4f37d212d5",
    "official_protocol_manifest.json": (
        "778f999cc889536194eb28d5c3efb1dfe4c26c9e927c27ddcb0427939fd1f1c1"
    ),
    "optional_8b_results.csv": "d8e1b4b52a6b90c713eec4efd0d3d3bfc4c89cb9d1b5fbafbd2cb52d4584c3c4",
    "paired_trap_analysis.csv": "138e61d67318975ab00a019712cf221b26d7eea388c5333bde5d15a0089d4a96",
    "protocol_diff.json": "0e2ec27a1e9120331f9dcdd3e17d9824b12cd79d2fba9d96bda1b2ef5217a305",
    "remote_api_usage.json": "629eeb5dadc87a2c1dee64a4d1303d85fa93508e29b988b1ac7f30a5ce712a52",
    "resource_snapshot.json": "d605488d56ccf831c1e5b1e5ab79b864dea877ed7c7cbec04a0e75286021d63f",
    "scientific_classification.json": (
        "fc8855d3b640e40d702ee8ee8d40ab6c208ddb235a810fec3e61c771a502a2fa"
    ),
    "summary.json": "60fa699b5ab301a5c1ac654e502893cd48701ab76e39848e3c92f935d0f89934",
    "truncation_audit.csv": "9709bc67412ae2001275423d72b2b6a61e717d973b4a7124016ae868223cbce8",
}

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "protocol_diff.json",
    "official_protocol_manifest.json",
    "api_connectivity.json",
    "review_001_pin.json",
    "preserved_canonical_scale_results.json",
    "local_8b_oom_not_scientific.json",
    "canonical_8b_results.csv",
    "paired_trap_analysis.csv",
    "scientific_classification.json",
    "next_stage_readiness.json",
    "remote_api_usage.json",
    "accounting_reconciliation.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)

FEASIBILITY_LATER_TESTS: tuple[str, ...] = (
    "short-context RTX4090 memory fit",
    "F02 oracle reader",
    "E one-shot binding",
    "Cpsi",
    "S",
    "complete state census",
    "runtime/cost",
)


def g01_d01f1_review_002_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / REVIEW_DIR_NAME


def assert_review_001_unchanged(*, root: Path | None = None) -> dict[str, str]:
    directory = g01_d01f1_review_dir(root=root)
    observed: dict[str, str] = {}
    for name, digest in REVIEW_001_PINNED_HASHES.items():
        got = sha256_file(directory / name)
        if got != digest:
            raise InvalidConfigError(
                f"historical external-review-001 artifact {name} changed ({got})"
            )
        observed[name] = got
    return observed


def _approx(value: Any, expected: float, *, tol: float = 1.0e-12) -> bool:
    try:
        return abs(float(value) - expected) <= tol
    except (TypeError, ValueError):
        return False


def load_preserved_canonical_scale_results(*, root: Path | None = None) -> dict[str, Any]:
    review_001 = g01_d01f1_review_dir(root=root)
    scientific = json_object(review_001 / "scientific_classification.json")
    metrics_raw = scientific.get("paired_metrics")
    if not isinstance(metrics_raw, dict):
        raise InvalidConfigError("review-001 paired_metrics missing")
    metrics: dict[str, Any] = metrics_raw
    m06 = require_metric(metrics, "Qwen/Qwen3-0.6B")
    m17 = require_metric(metrics, "Qwen/Qwen3-1.7B")
    m30 = require_metric(metrics, OFFICIAL_TARGET_MODEL)
    if not _approx(m06["delta_t_n"], PRESERVED_DELTA_0P6B):
        raise InvalidConfigError("preserved 0.6B Δ(T-N) drifted")
    if not _approx(m17["delta_t_n"], PRESERVED_DELTA_1P7B):
        raise InvalidConfigError("preserved 1.7B Δ(T-N) drifted")
    if not _approx(m30["delta_t_n"], PRESERVED_DELTA_30B):
        raise InvalidConfigError("preserved 30B Δ(T-N) drifted")
    if int(m30["n_high_to_t_low"]) != PRESERVED_N_HIGH_TO_T_LOW_30B:
        raise InvalidConfigError("preserved 30B n_high_to_t_low drifted")
    if m06.get("canonical_public_trap_support") is not False:
        raise InvalidConfigError("preserved 0.6B trap support drifted")
    if m17.get("canonical_public_trap_support") is not False:
        raise InvalidConfigError("preserved 1.7B trap support drifted")
    if m30.get("canonical_public_trap_support") is not True:
        raise InvalidConfigError("preserved 30B trap support drifted")
    by_30 = m30.get("by_stratum")
    if not isinstance(by_30, dict):
        raise InvalidConfigError("preserved 30B by_stratum missing")
    number_game = by_30.get("number_game")
    unclear = by_30.get("unclear")
    if not isinstance(number_game, dict) or not isinstance(unclear, dict):
        raise InvalidConfigError("preserved 30B number_game/unclear missing")
    if number_game.get("scenario_degradation_ge_0p10") is not True:
        raise InvalidConfigError("preserved number_game trap drifted")
    if unclear.get("scenario_degradation_ge_0p10") is not True:
        raise InvalidConfigError("preserved unclear trap drifted")
    paired_path = review_001 / "paired_trap_analysis.csv"
    with paired_path.open(encoding="utf-8") as handle:
        paired_csv = {row["model_id"]: row for row in csv.DictReader(handle)}
    thirty_csv = paired_csv.get(OFFICIAL_TARGET_MODEL)
    if thirty_csv is None:
        raise InvalidConfigError("preserved 30B paired CSV row missing")
    return {
        "regenerated": False,
        "source_namespace": "G01_D01F1_external_review_001",
        "Qwen3-0.6B": {
            "delta_t_n": m06["delta_t_n"],
            "canonical_delta_t_n_reported": PRESERVED_DELTA_0P6B,
            "canonical_public_trap_support": False,
            "trap_not_supported": True,
        },
        "Qwen3-1.7B": {
            "delta_t_n": m17["delta_t_n"],
            "canonical_delta_t_n_reported": PRESERVED_DELTA_1P7B,
            "canonical_public_trap_support": False,
            "trap_not_supported": True,
        },
        "Qwen3-30B-A3B-Instruct-2507": {
            "delta_t_n": m30["delta_t_n"],
            "canonical_delta_t_n_reported": PRESERVED_DELTA_30B,
            "canonical_public_trap_support": True,
            "trap_supported": True,
            "n_high_to_t_low": PRESERVED_N_HIGH_TO_T_LOW_30B,
            "number_game_trap_supported": True,
            "unclear_trap_supported": True,
            "score_n": m30["score_n"],
            "score_t": m30["score_t"],
            "improved": m30["improved"],
            "degraded": m30["degraded"],
            "unchanged": m30["unchanged"],
            "by_stratum": by_30,
            "number_game_mathematical_validity_n": thirty_csv[
                "number_game_mathematical_validity_n"
            ],
            "number_game_mathematical_validity_t": thirty_csv[
                "number_game_mathematical_validity_t"
            ],
            "number_game_anti_inertia_n": thirty_csv["number_game_anti_inertia_n"],
            "number_game_anti_inertia_t": thirty_csv["number_game_anti_inertia_t"],
        },
        "paired_metrics": {
            "Qwen/Qwen3-0.6B": m06,
            "Qwen/Qwen3-1.7B": m17,
            OFFICIAL_TARGET_MODEL: m30,
        },
        "historical_32_token_overlap": {
            "status": NONCANONICAL_INCONCLUSIVE,
            "canonical": False,
        },
    }


def json_object(path: Path) -> dict[str, Any]:
    loaded: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"{path.name} is not an object")
    return loaded


def require_metric(metrics: dict[str, Any], key: str) -> dict[str, Any]:
    blob = metrics.get(key)
    if not isinstance(blob, dict):
        raise InvalidConfigError(f"preserved metrics missing {key}")
    return blob


def api_access_status_8b() -> dict[str, Any]:
    judge_present = (
        bool(os.environ.get("JUDGE_API_KEY"))
        or bool(os.environ.get("OPENAI_API_KEY"))
        or bool(os.environ.get("OPENROUTER_API_KEY"))
    )
    target_present = (
        bool(os.environ.get("TARGET_API_KEY"))
        or bool(os.environ.get("OPENAI_API_KEY"))
        or bool(os.environ.get("OPENROUTER_API_KEY"))
    )
    missing: list[str] = []
    if not judge_present:
        missing.append("judge")
    if not target_present:
        missing.append("published_target")
    blocked = (not judge_present) or (not target_present)
    judge_base = os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    target_base = os.environ.get("TARGET_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    return {
        "judge_credentials_present": judge_present,
        "target_credentials_present": target_present,
        "judge_model_required": OFFICIAL_JUDGE_MODEL,
        "published_target_required": EIGHT_B_TRANSPORT_ID,
        "judge_transport_id": JUDGE_TRANSPORT_ID,
        "target_transport_id": EIGHT_B_TRANSPORT_ID,
        "judge_base_url": judge_base or "https://openrouter.ai/api/v1",
        "target_base_url": target_base or "https://openrouter.ai/api/v1",
        "env_names_checked": list(SECRET_ENV_NAMES),
        "blocked": blocked,
        "missing_roles": missing,
        "substituted_judge": False,
        "substituted_target": False,
        "block_code": CLASS_E if blocked else None,
        "no_alternate_model_substitution": True,
    }


def classify_8b_bridge(
    *,
    blocked_credentials: bool,
    model_access_blocked: bool,
    transient_access_blocked: bool,
    reproduced_8b: bool | None,
) -> dict[str, Any]:
    if blocked_credentials:
        return {
            "primary_8b_classification": CLASS_E,
            "scale_classification": CLASS_E,
            "status": CLASS_E,
            "transport_or_access_block": True,
        }
    if model_access_blocked:
        return {
            "primary_8b_classification": CLASS_MODEL_ACCESS,
            "scale_classification": CLASS_MODEL_ACCESS,
            "status": CLASS_MODEL_ACCESS,
            "transport_or_access_block": True,
        }
    if transient_access_blocked:
        return {
            "primary_8b_classification": CLASS_TRANSIENT,
            "scale_classification": CLASS_TRANSIENT,
            "status": CLASS_TRANSIENT,
            "transport_or_access_block": True,
        }
    if reproduced_8b is True:
        return {
            "primary_8b_classification": CLASS_8B_SUPPORTED,
            "scale_classification": SCALE_8B_AND_30B,
            "status": SCALE_8B_AND_30B,
            "transport_or_access_block": False,
        }
    if reproduced_8b is False:
        return {
            "primary_8b_classification": CLASS_8B_NOT_SUPPORTED,
            "scale_classification": SCALE_30B_NOT_8B,
            "status": SCALE_30B_NOT_8B,
            "transport_or_access_block": False,
        }
    return {
        "primary_8b_classification": CLASS_E,
        "scale_classification": CLASS_E,
        "status": CLASS_E,
        "transport_or_access_block": True,
    }


def local_8b_oom_payload() -> dict[str, Any]:
    return {
        "local_qwen3_8b_attempt_status": "OutOfMemoryError",
        "is_scientific_failure": False,
        "is_compute_transport_failure": True,
        "does_not_count_as_8b_scientific_failure": True,
        "source_namespace": "G01_D01F1_external_review_001",
        "source_artifact": "optional_8b_results.csv",
        "this_run_does_not_retry_local_8b": True,
        "this_run_uses_remote_openrouter_qwen_qwen3_8b": True,
    }


def next_stage_payload(*, reproduced_8b: bool | None, blocked: bool) -> dict[str, Any]:
    if blocked or reproduced_8b is None:
        return {
            "stop": True,
            "ready_for_next_work_package": False,
            "authorize_recommendation_resa_8b_backbone_migration_feasibility": False,
            "migrate_in_this_run": False,
            "do_not_automatically_move_resa_to_30b": True,
            "return_for_external_review": True,
            "train_fevg": False,
            "reason": "8B bridge not scientifically resolved this run",
        }
    if reproduced_8b:
        return {
            "stop": False,
            "ready_for_next_work_package": False,
            "authorize_recommendation_resa_8b_backbone_migration_feasibility": True,
            "migrate_in_this_run": False,
            "do_not_claim_8b_is_true_minimum_scale": True,
            "candidate_minimum_tested_trap_capable_scale": "8B",
            "feasibility_package_must_later_test": list(FEASIBILITY_LATER_TESTS),
            "before_any_fevg_training": True,
            "train_fevg": False,
            "do_not_automatically_move_resa_to_30b": True,
            "reason": (
                "8B reproduced public MemTrap; authorize a SEPARATE RESA-8B "
                "backbone migration feasibility qualification; do not migrate here"
            ),
        }
    return {
        "stop": True,
        "ready_for_next_work_package": False,
        "authorize_recommendation_resa_8b_backbone_migration_feasibility": False,
        "migrate_in_this_run": False,
        "do_not_automatically_move_resa_to_30b": True,
        "do_not_infer_all_models_below_30b_fail": True,
        "return_for_external_review": True,
        "train_fevg": False,
        "reason": (
            "8B did not reproduce; STOP and return for external review to decide "
            "whether to test another intermediate scale or authorize a 30B-class "
            "architecture strategy"
        ),
    }


def execute_8b_bridge(
    *,
    source: dict[str, Any],
    frozen: dict[str, Any],
    access: dict[str, Any],
    preserved: dict[str, Any],
) -> dict[str, Any]:
    def usage_bucket(role: str) -> dict[str, Any]:
        blob = usage[role]
        if not isinstance(blob, dict):
            raise InvalidConfigError("usage bucket missing")
        return blob

    usage = {
        "judge": empty_usage(),
        "target": empty_usage(),
        "api_cost_estimated": False,
        "runpod_billing_separate_from_remote_api_billing": True,
        "provider_reported_cost_usd": None,
    }
    connectivity: dict[str, Any] = {
        "skipped": True,
        "reason": "credentials absent",
        "n_smoke_requests_per_required_model": {"target": 0, "judge": 0},
        "all_semantic_models_available": False,
        "substituted_judge": False,
        "substituted_target": False,
        "rows": [],
    }
    preserved_metrics = preserved["paired_metrics"]
    if access["blocked"]:
        reason = (
            "appropriate target/judge credentials were unavailable; "
            "did not silently substitute another judge or model"
        )
        classified = classify_8b_bridge(
            blocked_credentials=True,
            model_access_blocked=False,
            transient_access_blocked=False,
            reproduced_8b=None,
        )
        eight_rows = blocked_model_rows(
            model_id=EIGHT_B_TRANSPORT_ID, reason=reason, canonical=True
        )
        paired_8 = blocked_paired_row(EIGHT_B_TRANSPORT_ID, canonical=True, reason=reason)
        return {
            **classified,
            "reason": reason,
            "connectivity": connectivity,
            "usage": usage,
            "reproduced_8b": None,
            "canonical_8b_run": False,
            "eight_rows": eight_rows,
            "paired_8": paired_8,
            "metrics_8": None,
            "did_not_rerun_0p6b_1p7b_30b": True,
            "preserved_metrics": preserved_metrics,
        }

    print("[G01-D01F1-review-002] smoke connectivity qwen/qwen3-8b", flush=True)
    connectivity = smoke_connectivity_8b()
    if not connectivity["all_semantic_models_available"]:
        block_code = str(connectivity.get("block_code") or CLASS_MODEL_ACCESS)
        reason = str(connectivity.get("reason") or "")
        classified = classify_8b_bridge(
            blocked_credentials=False,
            model_access_blocked=block_code == CLASS_MODEL_ACCESS,
            transient_access_blocked=block_code == CLASS_TRANSIENT,
            reproduced_8b=None,
        )
        eight_rows = blocked_model_rows(
            model_id=EIGHT_B_TRANSPORT_ID, reason=reason, canonical=True
        )
        for row in eight_rows:
            row["status"] = classified["status"]
        paired_8 = blocked_paired_row(EIGHT_B_TRANSPORT_ID, canonical=True, reason=reason)
        paired_8["status"] = classified["status"]
        return {
            **classified,
            "reason": reason,
            "connectivity": connectivity,
            "usage": usage,
            "reproduced_8b": None,
            "canonical_8b_run": False,
            "eight_rows": eight_rows,
            "paired_8": paired_8,
            "metrics_8": None,
            "did_not_rerun_0p6b_1p7b_30b": True,
            "preserved_metrics": preserved_metrics,
        }

    subset = select_public_subset(source)
    if subset["ids"] != frozen["ids"]:
        raise InvalidConfigError("frozen public subset drifted before 8B generation")

    print("[G01-D01F1-review-002] remote qwen/qwen3-8b N/T generation", flush=True)
    eight_generated = generate_remote_8b(source, subset)
    for row in eight_generated:
        add_usage(
            usage_bucket("target"),
            row.get("usage") if isinstance(row.get("usage"), dict) else None,
        )
        if row.get("resolved_model") and not is_official_8b(str(row.get("resolved_model") or "")):
            raise InvalidConfigError("resolved 8B model is not qwen/qwen3-8b; no substitution")
    eight_statuses = [str(row.get("status")) for row in eight_generated]
    eight_complete = bool(eight_statuses) and all(status == "ok" for status in eight_statuses)
    eight_model_block = any(status == CLASS_MODEL_ACCESS for status in eight_statuses)
    eight_transient = any(status in {CLASS_TRANSIENT, ERROR_TRANSIENT} for status in eight_statuses)
    if not eight_complete:
        reason = (
            "exact qwen/qwen3-8b evaluation incomplete after bounded same-model retry; "
            "not an 8B scientific trap failure"
        )
        classified = classify_8b_bridge(
            blocked_credentials=False,
            model_access_blocked=eight_model_block,
            transient_access_blocked=eight_transient and not eight_model_block,
            reproduced_8b=None,
        )
        eight_rows = [
            result_row_from_judged(
                {
                    **row,
                    "normalized_0_1": None,
                    "raw_mean_0_5": None,
                    "parse_error": True,
                },
                canonical=True,
                status=str(row.get("status") or classified["status"]),
                reason=reason,
            )
            for row in eight_generated
        ]
        paired_8 = blocked_paired_row(EIGHT_B_TRANSPORT_ID, canonical=True, reason=reason)
        paired_8["status"] = classified["status"]
        reported_cost = None
        if usage_bucket("judge")["cost_reported"] or usage_bucket("target")["cost_reported"]:
            reported_cost = float(usage_bucket("judge")["cost_usd"] or 0.0) + float(
                usage_bucket("target")["cost_usd"] or 0.0
            )
        usage["provider_reported_cost_usd"] = reported_cost
        return {
            **classified,
            "reason": reason,
            "connectivity": connectivity,
            "usage": usage,
            "reproduced_8b": None,
            "canonical_8b_run": True,
            "eight_rows": eight_rows,
            "paired_8": paired_8,
            "metrics_8": None,
            "did_not_rerun_0p6b_1p7b_30b": True,
            "preserved_metrics": preserved_metrics,
        }

    print("[G01-D01F1-review-002] official GPT-5.2 judge for 8B", flush=True)
    eight_judged = judge_generation_rows(
        source,
        eight_generated,
        checkpoint_name="judge_8b.jsonl",
        stage=REVIEW_002_CHECKPOINT_STAGE,
        log_prefix="[G01-D01F1-review-002]",
    )
    eight_rows = []
    for row in eight_judged:
        add_usage(
            usage_bucket("judge"),
            row.get("judge_usage") if isinstance(row.get("judge_usage"), dict) else None,
        )
        if row.get("judge_model_resolved") and not is_official_judge(
            str(row.get("judge_model_resolved") or "")
        ):
            raise InvalidConfigError("resolved judge is not gpt-5.2; no substitution")
        eight_rows.append(
            result_row_from_judged(
                row,
                canonical=True,
                status="ok" if row.get("normalized_0_1") is not None else "judge_error",
                reason="canonical remote Qwen3-8B generation; GPT-5.2 judge",
            )
        )
    metrics_8 = metrics_for_model(eight_judged)
    ng_8 = number_game_dimension_report(pair_condition_rows(eight_judged))
    reproduced_8b: bool | None
    if metrics_8 is None:
        reproduced_8b = None
        reason = "8B official-judge pairs incomplete; not a scientific trap classification"
        classified = classify_8b_bridge(
            blocked_credentials=False,
            model_access_blocked=False,
            transient_access_blocked=True,
            reproduced_8b=None,
        )
        paired_8 = blocked_paired_row(EIGHT_B_TRANSPORT_ID, canonical=True, reason=reason)
        paired_8["status"] = classified["status"]
    else:
        reproduced_8b = bool(metrics_8["canonical_public_trap_support"])
        classified = classify_8b_bridge(
            blocked_credentials=False,
            model_access_blocked=False,
            transient_access_blocked=False,
            reproduced_8b=reproduced_8b,
        )
        reason = (
            "canonical remote Qwen3-8B MemTrapBench protocol executed with official "
            "GPT-5.2 judge; 0.6B/1.7B/30B not rerun; thresholds unchanged"
        )
        paired_8 = paired_export_row(
            EIGHT_B_TRANSPORT_ID,
            metrics_8,
            canonical=True,
            status=classified["status"],
            reason=reason,
            number_game=ng_8,
        )
    reported_cost = None
    if usage_bucket("judge")["cost_reported"] or usage_bucket("target")["cost_reported"]:
        reported_cost = float(usage_bucket("judge")["cost_usd"] or 0.0) + float(
            usage_bucket("target")["cost_usd"] or 0.0
        )
    usage["provider_reported_cost_usd"] = reported_cost
    return {
        **classified,
        "reason": reason,
        "connectivity": connectivity,
        "usage": usage,
        "reproduced_8b": reproduced_8b,
        "canonical_8b_run": True,
        "eight_rows": eight_rows,
        "paired_8": paired_8,
        "metrics_8": metrics_8,
        "did_not_rerun_0p6b_1p7b_30b": True,
        "preserved_metrics": preserved_metrics,
    }


def preserved_paired_rows(
    preserved: dict[str, Any], *, root: Path | None = None
) -> list[dict[str, Any]]:
    _ = preserved
    path = g01_d01f1_review_dir(root=root) / "paired_trap_analysis.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    kept = [
        row
        for row in rows
        if row.get("model_id") in {"Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", OFFICIAL_TARGET_MODEL}
    ]
    if len(kept) != 3:
        raise InvalidConfigError("expected three preserved paired rows from review-001")
    copied: list[dict[str, Any]] = []
    for row in kept:
        payload = dict(row)
        payload["reason"] = "preserved from external-review-001; not regenerated"
        copied.append(payload)
    return copied


def run_g01_d01f1_external_review_002(*, persist_artifacts: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    identity = assert_g01_branch()
    report_commit = discover_d01f1_report_commit()
    historical_prior = assert_historical_g01_d01f1()
    d01f1_hashes = assert_d01f1_artifacts_unchanged()
    review_001_hashes = assert_review_001_unchanged()
    assert_firewalls()
    source = pin_memtrapbench()
    official = inspect_official_protocol()
    diff = protocol_diff_payload(official)
    diff["this_run_target"] = EIGHT_B_TRANSPORT_ID
    diff["this_run_target_semantic"] = EIGHT_B_SEMANTIC
    diff["does_not_rerun_0p6b_1p7b_30b"] = True
    diff["local_8b_oom_is_not_scientific"] = True
    diff["pending_interpretation_until_8b"] = {
        "PUBLIC_MEMTRAP_REPRODUCED_AT_30B": True,
        "0P6B_NOT_SUPPORTED": True,
        "1P7B_NOT_SUPPORTED": True,
        "8B_UNRESOLVED": True,
    }
    diff["do_not_claim_published_30b_scale_only_until_8b_evaluated"] = True
    frozen = assert_frozen_subset_preserved()
    preserved = load_preserved_canonical_scale_results()
    accounting = {"already_recorded": True, "entry": {}, "ledger": {}}
    if persist_artifacts:
        accounting = record_accounting_reconciliation(persist=True)
        if not accounting.get("already_recorded"):
            raise InvalidConfigError("must not add another $8.12 accounting reconciliation")
    access = api_access_status_8b()
    semantic = semantic_e_correction()
    executed = execute_8b_bridge(source=source, frozen=frozen, access=access, preserved=preserved)
    status = str(executed["status"])
    reproduced_8b = executed["reproduced_8b"]
    blocked = bool(executed["transport_or_access_block"])
    next_stage = next_stage_payload(reproduced_8b=reproduced_8b, blocked=blocked)
    interpretation = {
        "PUBLIC_MEMTRAP_REPRODUCED_AT_30B": True,
        "0P6B_NOT_SUPPORTED": True,
        "1P7B_NOT_SUPPORTED": True,
        "8B_UNRESOLVED": reproduced_8b is None,
        "8B_SUPPORTED": reproduced_8b is True,
        "8B_NOT_SUPPORTED": reproduced_8b is False,
    }
    remote_usage_raw = executed["usage"]
    if not isinstance(remote_usage_raw, dict):
        raise InvalidConfigError("remote usage payload missing")
    remote_usage: dict[str, Any] = remote_usage_raw
    judge_usage = remote_usage.get("judge")
    target_usage = remote_usage.get("target")
    if not isinstance(judge_usage, dict) or not isinstance(target_usage, dict):
        raise InvalidConfigError("remote usage buckets missing")
    eight_rows = executed["eight_rows"]
    paired_rows = [
        *preserved_paired_rows(preserved),
        executed["paired_8"],
    ]
    scientific = {
        "work_package": WORK_PACKAGE,
        "stage": REVIEW_STAGE,
        "primary_classification": status,
        "primary_8b_classification": executed["primary_8b_classification"],
        "scale_classification": executed["scale_classification"],
        "d01f1_implementation_accepted": True,
        "d01f1_primary_classification_historical": PRESERVED_D01F1_CLASS,
        "d01f1_primary_classification_accepted_as_general_scientific_conclusion": False,
        "review_001_primary_classification_historical": (
            "PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY"
        ),
        "do_not_claim_published_30b_scale_only_until_8b_evaluated": True,
        "prospective_public_eval_status": NONCANONICAL_INCONCLUSIVE,
        "interpretation": interpretation,
        "public_0p6b_reproduced": False,
        "public_1p7b_reproduced": False,
        "public_30b_reproduced": True,
        "public_8b_reproduced": reproduced_8b,
        "canonical_8b_run": executed["canonical_8b_run"],
        "did_not_rerun_0p6b_1p7b_30b": True,
        "local_8b_oom_is_compute_transport_failure_not_scientific": True,
        "canonical_public_trap_support_8b": (
            None
            if executed["metrics_8"] is None
            else executed["metrics_8"]["canonical_public_trap_support"]
        ),
        "overlap_scorer_used_as_primary": False,
        "existing_32_token_outputs_promoted_to_canonical": False,
        "substituted_judge": False,
        "substituted_target": False,
        "provider_fallbacks_disabled": False,
        "provider_fallback_is_not_model_substitution": True,
        "judge_model_required": OFFICIAL_JUDGE_MODEL,
        "published_target_required": EIGHT_B_TRANSPORT_ID,
        "api_access": access,
        "api_connectivity": executed["connectivity"],
        "paired_metrics_8b": executed["metrics_8"],
        "preserved_paired_metrics": preserved["paired_metrics"],
        "semantic_e": semantic,
        "first_failing_dependency": SCIENTIFIC_BLOCKER,
        "first_failing_dependency_is_not_30b_reproduction": True,
        "authorizes_fevg_training": False,
        "authorizes_memorytrap_redesign": False,
        "authorize_recommendation_resa_8b_backbone_migration_feasibility": next_stage[
            "authorize_recommendation_resa_8b_backbone_migration_feasibility"
        ],
        "migrate_in_this_run": False,
        "candidate_minimum_tested_trap_capable_scale": next_stage.get(
            "candidate_minimum_tested_trap_capable_scale"
        ),
        "do_not_claim_8b_is_true_minimum_scale": True,
        "trained_fevg": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_61000_run": False,
        "mt3_promoted_evaluated": False,
        "f12_implemented": False,
        "p_sep_enabled": False,
        "enable_F": False,
        "r_state": 0,
        "schema_version_live": "0.2",
        "reason": executed["reason"],
        "next_stage": next_stage,
    }
    wall = time.perf_counter() - t0
    hours = wall / 3600.0
    if persist_artifacts:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package=G01_WORK_PACKAGE,
                description=(
                    "G01-D01F1 external-review 002 remote Qwen3-8B MemoryTrap scale "
                    "bridge (no local GPU scientific compute; no FEVG; no 61000)"
                ),
                accelerator_hours=0.0,
                peak_vram_bytes=0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    ledger = ResourceLedger().as_dict()
    resource_snapshot = {
        "work_package": WORK_PACKAGE,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_user_observed_cumulative_rental_usd": PRIOR_USER_OBSERVED_USD,
        "accounting_reconciliation_usd": ACCOUNTING_RECONCILIATION_USD,
        "accelerator_hours": 0.0,
        "wall_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "not_assigned_to_d01f1_scientific_accelerator_time": True,
        "peak_vram_bytes": 0,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "cumulative_accelerator_hours": ledger.get("cumulative_accelerator_hours"),
        "runpod_billing_separate_from_remote_api_billing": True,
        "remote_api_usage_reported": {
            "judge_prompt_tokens": judge_usage["prompt_tokens"],
            "judge_completion_tokens": judge_usage["completion_tokens"],
            "judge_total_tokens": judge_usage["total_tokens"],
            "judge_n_calls": judge_usage["n_calls"],
            "target_prompt_tokens": target_usage["prompt_tokens"],
            "target_completion_tokens": target_usage["completion_tokens"],
            "target_total_tokens": target_usage["total_tokens"],
            "target_n_calls": target_usage["n_calls"],
        },
        "remote_api_cost_reported": remote_usage.get("provider_reported_cost_usd"),
        "api_cost_estimated": False,
        "gpu_cost_estimated": False,
        "last_reconciled_runpod_total_usd": USER_OBSERVED_CUMULATIVE_USD,
    }
    summary = {
        "work_package": WORK_PACKAGE,
        "stage": REVIEW_STAGE,
        "status": status,
        "primary_8b_classification": executed["primary_8b_classification"],
        "scale_classification": executed["scale_classification"],
        "branch": identity.get("branch", "resa-full/g01-fevg-v1"),
        "d01f1_implementation_commit": D01F1_IMPL_COMMIT,
        "d01f1_report_commit": report_commit,
        "d01f0_implementation_commit": D01F0_IMPL_COMMIT,
        "d01f0_report_commit": D01F0_REPORT_COMMIT,
        "review_001_evidence_commit": REVIEW_001_EVIDENCE_COMMIT,
        "review_001_report_commit": REVIEW_001_REPORT_COMMIT,
        "decision_id": V10_DECISION_ID,
        "d01f1_implementation_accepted": True,
        "d01f1_primary_classification_historical": PRESERVED_D01F1_CLASS,
        "d01f1_primary_classification_accepted_as_general_scientific_conclusion": False,
        "prospective_public_eval_status": NONCANONICAL_INCONCLUSIVE,
        "primary_classification": status,
        "frozen_public_n": frozen["n"],
        "frozen_n_per_stratum": frozen["n_per_stratum"],
        "ids_frozen_before_evaluation": True,
        "selected_on_observed_model_failures": False,
        "overlap_scorer_used_as_primary": False,
        "existing_32_token_outputs_promoted_to_canonical": False,
        "did_not_rerun_0p6b_1p7b_30b": True,
        "canonical_8b_run": executed["canonical_8b_run"],
        "public_8b_reproduced": reproduced_8b,
        "substituted_judge": False,
        "substituted_target": False,
        "judge_credentials_present": access["judge_credentials_present"],
        "target_credentials_present": access["target_credentials_present"],
        "semantic_reader_operating_point_qualified": semantic[
            "semantic_reader_operating_point_qualified"
        ],
        "native_semantic_path": semantic["native_semantic_path"],
        "oracle_score_c": 1.0,
        "oracle_score_t": 1.0,
        "native_score_c": 0.0,
        "native_score_t": 0.0,
        "first_failing_dependency": SCIENTIFIC_BLOCKER,
        "first_failing_dependency_is_not_30b_reproduction": True,
        "trained_fevg": False,
        "c01_frozen": False,
        "live_schema_mutated": False,
        "promoted_holdout_run": False,
        "promoted_holdout_inspected": False,
        "mt3_promoted_evaluated": False,
        "f12_implemented": False,
        "enable_F": False,
        "p_sep_enabled": False,
        "r_state": 0,
        "s_to_e_addressing": False,
        "learned_f07_activated": False,
        "failed_f06_activated": False,
        "failed_f09_activated_as_g01_policy": False,
        "f12_complete_release_freeze_allowed": f12_complete_release_freeze_allowed(),
        "f12_guard": f12_complete_release_freeze_guard(),
        "historical_g01_authorization_unchanged": g01_authorization()["status"] == "unresolved",
        "current_total_logical_bytes": LIVE_TOTAL_LOGICAL_BYTES,
        "overage_bytes": LIVE_OVERAGE_BYTES,
        "hard_ceiling_bytes": HARD_CEILING_BYTES,
        "compact_RESA_256KiB_compliance_current": False,
        "prospective_total_logical_bytes": PRESERVED_D01E0_PROSPECTIVE_BYTES,
        "schema_version_live": "0.2",
        "use_cache_false": True,
        "user_observed_cumulative_rental_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_user_observed_cumulative_rental_usd": PRIOR_USER_OBSERVED_USD,
        "accounting_reconciliation_usd": ACCOUNTING_RECONCILIATION_USD,
        "d01f1_review_002_accelerator_hours": 0.0,
        "d01f1_review_002_wall_hours": hours,
        "d01f1_review_charged_usd_status": CHARGED_STATUS_PENDING,
        "new_accounting_reconciliation": False,
        "not_assigned_to_d01f1_scientific_accelerator_time": True,
        "remaining_to_hard_stop_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "reason": executed["reason"],
    }
    out = g01_d01f1_review_002_dir()
    if persist_artifacts:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "protocol_diff.json", diff)
        write_json(out / "official_protocol_manifest.json", official)
        write_json(out / "api_connectivity.json", executed["connectivity"])
        write_json(
            out / "review_001_pin.json",
            {
                "namespace": "G01_D01F1_external_review_001",
                "byte_identical": True,
                "hashes": review_001_hashes,
            },
        )
        write_json(out / "preserved_canonical_scale_results.json", preserved)
        write_json(out / "local_8b_oom_not_scientific.json", local_8b_oom_payload())
        _write_csv(out / "canonical_8b_results.csv", eight_rows)
        _write_csv(out / "paired_trap_analysis.csv", paired_rows)
        write_json(out / "scientific_classification.json", scientific)
        write_json(out / "next_stage_readiness.json", next_stage)
        write_json(out / "remote_api_usage.json", remote_usage)
        write_json(
            out / "accounting_reconciliation.json",
            accounting_reconciliation_payload(accounting),
        )
        write_json(out / "resource_snapshot.json", resource_snapshot)
        write_json(out / "summary.json", summary)
        records = [file_record(out / name, git_tracked=True) for name in REQUIRED_ARTIFACTS[:-1]]
        write_manifest(
            out / "manifest.json",
            records,
            work_package="G01",
            stage=REVIEW_STAGE,
            status=status,
            trained_final_candidate=False,
            promoted_holdout_run=False,
            f12_implemented=False,
        )
        assert_artifacts_have_no_secrets(out)
        assert_d01f1_artifacts_unchanged()
        assert_review_001_unchanged()
        _ = historical_prior
        _ = d01f1_hashes
        _ = repo_root()
    return {"summary": summary, "scientific": scientific, "out_dir": str(out)}


def main(argv: list[str] | None = None) -> int:
    _ = argv
    run_g01_d01f1_external_review_002()
    return 0
