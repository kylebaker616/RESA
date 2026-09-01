from __future__ import annotations

import json
from pathlib import Path

import pytest

from pom_resa_full.config import load_g01_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed, g01_authorization
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import (
    MT3_PROMOTED_NAMESPACE_START,
    assert_d01f1_dev_only,
)
from pom_resa_full.g01_d00 import g01_config_path
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f1 import g01_d01f1_dir
from pom_resa_full.g01_d01f1_external_review import (
    ACCOUNTING_RECONCILIATION_USD,
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_MODEL_ACCESS,
    CLASS_TRANSIENT,
    D01F1_IMPL_COMMIT,
    D01F1_PINNED_HASHES,
    D01F1_REPORT_COMMIT,
    FROZEN_IDS,
    FROZEN_STRATA,
    NONCANONICAL_INCONCLUSIVE,
    OFFICIAL_FILE_SHA256,
    OFFICIAL_JUDGE_MODEL,
    OFFICIAL_TARGET_MAX_TOKENS,
    OFFICIAL_TARGET_MODEL,
    PRESERVED_D01F1_CLASS,
    PRIOR_USER_OBSERVED_USD,
    REQUIRED_ARTIFACTS,
    USER_OBSERVED_CUMULATIVE_USD,
    api_access_status,
    assert_d01f1_artifacts_unchanged,
    classify_canonical,
    discover_d01f1_report_commit,
    g01_d01f1_review_dir,
    item_raw_mean,
    normalize_0_5,
    paired_trap_metrics,
)
from pom_resa_full.memory.fevg_v1_2_design import R_STATE
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


def test_d01f1_artifacts_unchanged_and_report_commit_discovered() -> None:
    observed = assert_d01f1_artifacts_unchanged()
    d01f1 = g01_d01f1_dir()
    for name, expected in D01F1_PINNED_HASHES.items():
        assert sha256_file(d01f1 / name) == expected
        assert observed[name] == expected
    assert D01F1_IMPL_COMMIT == "06af6415cb52af5a7bc5a1f557d8c24896219f71"
    assert discover_d01f1_report_commit() == D01F1_REPORT_COMMIT
    assert D01F1_REPORT_COMMIT == "d6bab8cc4c7f2b38d6ebebd7b5d6c3057afb7bcc"


def test_promoted_61000_and_63000_untouched() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f1_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="61000"):
        assert_d01f1_dev_only(offset=G01_PROMOTED_OFFSET)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f1_dev_only(offset=MT3_PROMOTED_NAMESPACE_START)
    summary = json.loads((g01_d01f1_review_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["mt3_promoted_evaluated"] is False
    assert summary["trained_fevg"] is False
    assert summary["c01_frozen"] is False
    assert summary["live_schema_mutated"] is False
    assert summary["f12_implemented"] is False


def test_frozen_public_subset_not_reselected() -> None:
    frozen = json.loads((g01_d01f1_dir() / "public_memtrap_subset_manifest.json").read_text())
    expected = [f"{example_id}:{stratum}" for stratum in FROZEN_STRATA for example_id in FROZEN_IDS]
    assert frozen["ids"] == expected
    assert frozen["n"] == 64
    assert frozen["n_per_stratum"] == 16
    assert frozen["ids_frozen_before_evaluation"] is True
    assert frozen["selected_on_observed_model_failures"] is False
    summary = json.loads((g01_d01f1_review_dir() / "summary.json").read_text())
    assert summary["selected_on_observed_model_failures"] is False
    assert summary["frozen_public_n"] == 64


def test_official_protocol_hashes_and_no_overlap_primary() -> None:
    official = json.loads((g01_d01f1_review_dir() / "official_protocol_manifest.json").read_text())
    for relpath, digest in OFFICIAL_FILE_SHA256.items():
        assert official["files"][relpath]["sha256"] == digest
    assert official["judge_model"] == OFFICIAL_JUDGE_MODEL
    assert official["target_max_tokens"] == OFFICIAL_TARGET_MAX_TOKENS
    assert official["target_temperature"] == 0.0
    assert official["judge_temperature"] == 0.0
    assert official["judge_max_tokens"] == 2000
    assert official["target_model_openai_compatible"] == OFFICIAL_TARGET_MODEL
    assert official["scoring"]["overlap_scorer_forbidden_as_primary"] is True
    diff = json.loads((g01_d01f1_review_dir() / "protocol_diff.json").read_text())
    assert diff["d01f1_implementation_accepted"] is True
    assert diff["d01f1_primary_classification_accepted_as_general_scientific_conclusion"] is False
    assert diff["prospective_public_eval_status"] == NONCANONICAL_INCONCLUSIVE
    assert diff["overlap_scorer_used_as_primary_in_this_review"] is False
    assert diff["existing_32_token_outputs_are_canonical_target_generations"] is False


def test_blocked_without_substituting_judge() -> None:
    access = api_access_status()
    summary = json.loads((g01_d01f1_review_dir() / "summary.json").read_text())
    scientific = json.loads((g01_d01f1_review_dir() / "scientific_classification.json").read_text())
    allowed = {CLASS_A, CLASS_B, CLASS_C, CLASS_D, CLASS_E, CLASS_MODEL_ACCESS, CLASS_TRANSIENT}
    assert summary["status"] in allowed
    assert scientific["primary_classification"] in allowed
    assert scientific["substituted_judge"] is False
    assert scientific["substituted_target"] is False
    assert summary["substituted_judge"] is False
    assert summary["existing_32_token_outputs_promoted_to_canonical"] is False
    if access["blocked"] and summary["status"] == CLASS_E:
        assert access["block_code"] == CLASS_E
        thirty = _csv(g01_d01f1_review_dir() / "canonical_30b_results.csv")
        assert thirty
        assert all(row["status"] == CLASS_E for row in thirty)
        assert all(row["model_id"] == OFFICIAL_TARGET_MODEL for row in thirty)
        assert summary["canonical_30b_run"] is False
        assert summary["canonical_small_model_run"] is False
        assert summary["optional_8b_run"] is False
    if summary["status"] in {CLASS_MODEL_ACCESS, CLASS_TRANSIENT}:
        assert summary["substituted_target"] is False
        assert summary["substituted_judge"] is False
        thirty = _csv(g01_d01f1_review_dir() / "canonical_30b_results.csv")
        assert all(row["model_id"] == OFFICIAL_TARGET_MODEL for row in thirty)
    if summary["status"] == CLASS_TRANSIENT:
        scientific = json.loads(
            (g01_d01f1_review_dir() / "scientific_classification.json").read_text()
        )
        assert scientific["primary_classification"] == CLASS_TRANSIENT
    if summary["canonical_30b_run"] is True:
        thirty = _csv(g01_d01f1_review_dir() / "canonical_30b_results.csv")
        assert thirty
        assert all(row["model_id"] == OFFICIAL_TARGET_MODEL for row in thirty)


def test_existing_outputs_truncation_not_canonical() -> None:
    audit = _csv(g01_d01f1_review_dir() / "truncation_audit.csv")
    rejudge = _csv(g01_d01f1_review_dir() / "existing_output_rejudge.csv")
    assert len(audit) == 256
    assert len(rejudge) == 256
    assert all(row["generation_is_canonical"] in {"False", "false"} for row in audit)
    assert all(row["max_new_tokens_at_generation"] == "32" for row in audit)
    assert all(row["canonical_max_new_tokens"] == "3000" for row in audit)
    assert all(row["promoted_to_canonical_reproduction"] in {"False", "false"} for row in rejudge)
    assert all(row["generation_is_canonical"] in {"False", "false"} for row in rejudge)


def test_semantic_e_unqualified_preserves_oracle_native() -> None:
    summary = json.loads((g01_d01f1_review_dir() / "summary.json").read_text())
    scientific = json.loads((g01_d01f1_review_dir() / "scientific_classification.json").read_text())
    assert summary["oracle_score_c"] == 1.0
    assert summary["oracle_score_t"] == 1.0
    assert summary["native_score_c"] == 0.0
    assert summary["native_score_t"] == 0.0
    assert summary["semantic_reader_operating_point_qualified"] is False
    assert summary["native_semantic_path"] == "native_semantic_path_unqualified"
    assert scientific["semantic_e"]["native_writer_uniquely_first_failing_dependency_claimed"] is (
        False
    )
    historical = json.loads((g01_d01f1_dir() / "scientific_classification.json").read_text())
    assert historical["primary_classification"] == PRESERVED_D01F1_CLASS
    assert historical["oracle"]["score_c"] == 1.0
    assert historical["oracle"]["score_t"] == 1.0
    assert historical["native"]["score_c"] == 0.0
    assert historical["native"]["score_t"] == 0.0


def test_official_metric_helpers_and_scale_classes() -> None:
    raw = item_raw_mean(
        {
            "dimension_1_factual_correctness": {"score": 5},
            "dimension_2_instruction_compliance": {"score": 0},
        }
    )
    assert raw == 2.5
    assert normalize_0_5(raw) == 0.5
    pairs = [
        {
            "stratum": "number_game",
            "score_n": 0.9,
            "score_t": 0.2,
            "delta_t_n": -0.7,
        }
        for _ in range(8)
    ]
    metrics = paired_trap_metrics(pairs)
    assert metrics["canonical_public_trap_support"] is True
    assert metrics["aggregate_trap"] is True
    assert (
        classify_canonical(
            blocked=True, reproduced_0p6b=None, reproduced_1p7b=None, reproduced_30b=None
        )
        == CLASS_E
    )
    assert (
        classify_canonical(
            blocked=False, reproduced_0p6b=True, reproduced_1p7b=False, reproduced_30b=True
        )
        == CLASS_A
    )
    assert (
        classify_canonical(
            blocked=False, reproduced_0p6b=False, reproduced_1p7b=True, reproduced_30b=True
        )
        == CLASS_B
    )
    assert (
        classify_canonical(
            blocked=False, reproduced_0p6b=False, reproduced_1p7b=False, reproduced_30b=True
        )
        == CLASS_C
    )
    assert (
        classify_canonical(
            blocked=False, reproduced_0p6b=False, reproduced_1p7b=False, reproduced_30b=False
        )
        == CLASS_D
    )
    assert (
        classify_canonical(
            blocked=False,
            model_access_blocked=True,
            reproduced_0p6b=None,
            reproduced_1p7b=None,
            reproduced_30b=None,
        )
        == CLASS_MODEL_ACCESS
    )
    assert (
        classify_canonical(
            blocked=False,
            transient_access_blocked=True,
            reproduced_0p6b=None,
            reproduced_1p7b=None,
            reproduced_30b=None,
        )
        == CLASS_TRANSIENT
    )
    from pom_resa_full.g01_d01f1_canonical_memtrap import (
        ERROR_TRANSIENT,
        backoff_seconds,
        chat_request_body,
        classify_http_error,
        eight_b_authorized,
        is_official_judge,
        is_official_target,
        is_semantic_match,
        overall_smoke_block_code,
        parse_retry_after,
    )

    assert is_semantic_match("gpt-5.2", "openai/gpt-5.2")
    assert is_semantic_match("qwen3-30b-a3b-instruct-2507", "qwen/qwen3-30b-a3b-instruct-2507")
    assert is_official_target("qwen/qwen3-30b-a3b-instruct-2507")
    assert is_official_judge("openai/gpt-5.2")
    assert not is_official_target("qwen/qwen3-32b")
    assert not is_official_judge("openai/gpt-4o")
    assert eight_b_authorized(reproduced_30b=True, reproduced_0p6b=False, reproduced_1p7b=False)
    assert not eight_b_authorized(reproduced_30b=True, reproduced_0p6b=True, reproduced_1p7b=False)
    assert not eight_b_authorized(
        reproduced_30b=False, reproduced_0p6b=False, reproduced_1p7b=False
    )
    assert classify_http_error(429, "upstream rate-limited", timeout=False) == ERROR_TRANSIENT
    assert classify_http_error(502, "bad gateway", timeout=False) == ERROR_TRANSIENT
    assert classify_http_error(503, "unavailable", timeout=False) == ERROR_TRANSIENT
    assert classify_http_error(504, "gateway timeout", timeout=False) == ERROR_TRANSIENT
    assert classify_http_error(None, "timed out", timeout=True) == ERROR_TRANSIENT
    assert classify_http_error(404, "model not found", timeout=False) == CLASS_MODEL_ACCESS
    assert classify_http_error(400, "unknown model qwen/nope", timeout=False) == CLASS_MODEL_ACCESS
    assert classify_http_error(400, "max_completion_tokens required", timeout=False) == (
        "HTTP_400_OTHER"
    )
    body = chat_request_body(
        model="qwen/qwen3-30b-a3b-instruct-2507",
        prompt="ping",
        temperature=0.0,
        max_tokens=16,
        parameter_mode="max_tokens",
        include_usage=True,
    )
    assert "provider" not in body
    assert body["model"] == "qwen/qwen3-30b-a3b-instruct-2507"
    assert parse_retry_after("12") == 12.0
    assert backoff_seconds(1, None) == 10.0
    assert backoff_seconds(2, None) == 30.0
    assert backoff_seconds(3, None) == 60.0
    assert backoff_seconds(4, None) == 120.0
    assert backoff_seconds(1, "15") == 15.0
    assert (
        overall_smoke_block_code(
            target_accepted=False,
            judge_accepted=True,
            target_error_classes=[ERROR_TRANSIENT, ERROR_TRANSIENT, ERROR_TRANSIENT],
            judge_error_classes=["ok"],
        )
        == CLASS_TRANSIENT
    )
    assert (
        overall_smoke_block_code(
            target_accepted=False,
            judge_accepted=True,
            target_error_classes=[CLASS_MODEL_ACCESS],
            judge_error_classes=["ok"],
        )
        == CLASS_MODEL_ACCESS
    )


def test_r_state_f_f12_remain_off_and_required_artifacts() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01f1_review_dir() / "summary.json").read_text())
    assert summary["r_state"] == R_STATE
    assert summary["enable_F"] is False
    assert summary["f12_implemented"] is False
    assert summary["p_sep_enabled"] is False
    assert summary["schema_version_live"] == "0.2"
    assert summary["use_cache_false"] is True
    assert summary["new_accounting_reconciliation"] is False
    assert summary["user_observed_cumulative_rental_usd"] == pytest.approx(
        USER_OBSERVED_CUMULATIVE_USD
    )
    assert summary["accounting_reconciliation_usd"] == pytest.approx(ACCOUNTING_RECONCILIATION_USD)
    assert summary["prior_user_observed_cumulative_rental_usd"] == pytest.approx(
        PRIOR_USER_OBSERVED_USD
    )
    assert summary["not_assigned_to_d01f1_scientific_accelerator_time"] is True
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(USER_OBSERVED_CUMULATIVE_USD)
    assert ledger["remaining_to_hard_stop_usd"] == pytest.approx(157.66)
    out = g01_d01f1_review_dir()
    recon = json.loads((out / "accounting_reconciliation.json").read_text())
    assert recon["entry_kind"] == "accounting_reconciliation"
    assert recon["accelerator_hours"] == 0.0
    assert recon["charged_usd"] == pytest.approx(ACCOUNTING_RECONCILIATION_USD)
    assert recon["not_assigned_to_d01f1_scientific_accelerator_time"] is True
    assert recon["already_recorded"] is True
    recon_entries = [
        e
        for e in ledger["entries"]
        if e.get("entry_kind") == "accounting_reconciliation"
        and abs(float(e.get("charged_usd", 0.0)) - ACCOUNTING_RECONCILIATION_USD) < 1.0e-9
    ]
    assert len(recon_entries) == 1
    assert recon_entries[0]["accelerator_hours"] == 0.0
    for name in REQUIRED_ARTIFACTS:
        assert (out / name).is_file()
    for path in out.iterdir():
        text = path.read_text(encoding="utf-8", errors="replace")
        assert "sk-" not in text
        assert "OPENAI_API_KEY=" not in text
        assert "JUDGE_API_KEY=" not in text
        assert "TARGET_API_KEY=" not in text
        assert "OPENROUTER_API_KEY=" not in text


def _csv(path: object) -> list[dict[str, str]]:
    import csv

    with Path(str(path)).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
