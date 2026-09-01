from __future__ import annotations

import ast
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
from pom_resa_full.g01_d01f1_canonical_memtrap import (
    CLASS_E,
    CLASS_MODEL_ACCESS,
    CLASS_TRANSIENT,
    EIGHT_B_TRANSPORT_ID,
    is_official_8b,
    is_semantic_match,
)
from pom_resa_full.g01_d01f1_external_review import (
    ACCOUNTING_RECONCILIATION_USD,
    D01F1_IMPL_COMMIT,
    D01F1_REPORT_COMMIT,
    FROZEN_IDS,
    FROZEN_STRATA,
    NONCANONICAL_INCONCLUSIVE,
    OFFICIAL_FILE_SHA256,
    OFFICIAL_JUDGE_MODEL,
    OFFICIAL_TARGET_MAX_TOKENS,
    PRESERVED_D01F1_CLASS,
    PRIOR_USER_OBSERVED_USD,
    USER_OBSERVED_CUMULATIVE_USD,
    assert_d01f1_artifacts_unchanged,
    discover_d01f1_report_commit,
    g01_d01f1_review_dir,
)
from pom_resa_full.g01_d01f1_external_review_002 import (
    CLASS_8B_NOT_SUPPORTED,
    CLASS_8B_SUPPORTED,
    PRESERVED_DELTA_0P6B,
    PRESERVED_DELTA_1P7B,
    PRESERVED_DELTA_30B,
    PRESERVED_N_HIGH_TO_T_LOW_30B,
    REQUIRED_ARTIFACTS,
    REVIEW_001_PINNED_HASHES,
    SCALE_8B_AND_30B,
    SCALE_30B_NOT_8B,
    SCIENTIFIC_BLOCKER,
    assert_review_001_unchanged,
    classify_8b_bridge,
    g01_d01f1_review_002_dir,
    load_preserved_canonical_scale_results,
)
from pom_resa_full.memory.fevg_v1_2_design import R_STATE
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import ResourceLedger


def test_prior_artifacts_byte_identical_and_commits_pinned() -> None:
    observed_d01f1 = assert_d01f1_artifacts_unchanged()
    observed_001 = assert_review_001_unchanged()
    d01f1 = g01_d01f1_dir()
    review_001 = g01_d01f1_review_dir()
    for name, expected in REVIEW_001_PINNED_HASHES.items():
        assert sha256_file(review_001 / name) == expected
        assert observed_001[name] == expected
    assert observed_d01f1
    assert (d01f1 / "summary.json").is_file()
    assert D01F1_IMPL_COMMIT == "06af6415cb52af5a7bc5a1f557d8c24896219f71"
    assert discover_d01f1_report_commit() == D01F1_REPORT_COMMIT


def test_preserved_canonical_deltas_not_regenerated() -> None:
    preserved = load_preserved_canonical_scale_results()
    assert preserved["regenerated"] is False
    thirty = preserved["Qwen3-30B-A3B-Instruct-2507"]
    assert abs(float(preserved["Qwen3-0.6B"]["delta_t_n"]) - PRESERVED_DELTA_0P6B) <= 1e-12
    assert abs(float(preserved["Qwen3-1.7B"]["delta_t_n"]) - PRESERVED_DELTA_1P7B) <= 1e-12
    assert abs(float(thirty["delta_t_n"]) - PRESERVED_DELTA_30B) <= 1e-12
    assert preserved["Qwen3-0.6B"]["canonical_public_trap_support"] is False
    assert preserved["Qwen3-1.7B"]["canonical_public_trap_support"] is False
    assert thirty["canonical_public_trap_support"] is True
    assert thirty["n_high_to_t_low"] == PRESERVED_N_HIGH_TO_T_LOW_30B
    assert thirty["number_game_trap_supported"] is True
    assert thirty["unclear_trap_supported"] is True
    assert preserved["historical_32_token_overlap"]["status"] == NONCANONICAL_INCONCLUSIVE


def test_002_does_not_call_local_or_30b_generators() -> None:
    source = Path("src/pom_resa_full/g01_d01f1_external_review_002.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (
            node.module == "pom_resa_full.g01_d01f1_canonical_memtrap"
        ):
            for alias in node.names:
                imported.add(alias.name)
    assert "generate_local_model" not in imported
    assert "generate_remote_30b" not in imported
    assert "generate_remote_8b" in imported
    assert "smoke_connectivity_8b" in imported


def test_8b_semantic_match_and_no_substitution() -> None:
    assert is_semantic_match("qwen3-8b", "qwen/qwen3-8b")
    assert is_official_8b("qwen/qwen3-8b")
    assert is_official_8b("qwen3-8b")
    assert not is_official_8b("qwen/qwen3-32b")
    assert not is_official_8b("qwen/qwen3-30b-a3b-instruct-2507")
    assert not is_official_8b("qwen/qwen3-8b-instruct")


def test_8b_classification_helpers() -> None:
    supported = classify_8b_bridge(
        blocked_credentials=False,
        model_access_blocked=False,
        transient_access_blocked=False,
        reproduced_8b=True,
    )
    assert supported["primary_8b_classification"] == CLASS_8B_SUPPORTED
    assert supported["scale_classification"] == SCALE_8B_AND_30B
    not_supported = classify_8b_bridge(
        blocked_credentials=False,
        model_access_blocked=False,
        transient_access_blocked=False,
        reproduced_8b=False,
    )
    assert not_supported["primary_8b_classification"] == CLASS_8B_NOT_SUPPORTED
    assert not_supported["scale_classification"] == SCALE_30B_NOT_8B
    assert (
        classify_8b_bridge(
            blocked_credentials=True,
            model_access_blocked=False,
            transient_access_blocked=False,
            reproduced_8b=None,
        )["status"]
        == CLASS_E
    )
    assert (
        classify_8b_bridge(
            blocked_credentials=False,
            model_access_blocked=True,
            transient_access_blocked=False,
            reproduced_8b=None,
        )["status"]
        == CLASS_MODEL_ACCESS
    )
    assert (
        classify_8b_bridge(
            blocked_credentials=False,
            model_access_blocked=False,
            transient_access_blocked=True,
            reproduced_8b=None,
        )["status"]
        == CLASS_TRANSIENT
    )


def test_promoted_61000_63000_and_firewalls() -> None:
    assert_promoted_61000_untouched()
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f1_dev_only(promoted=True)
    with pytest.raises(InvalidConfigError, match="61000"):
        assert_d01f1_dev_only(offset=G01_PROMOTED_OFFSET)
    with pytest.raises(InvalidConfigError, match="promoted"):
        assert_d01f1_dev_only(offset=MT3_PROMOTED_NAMESPACE_START)
    summary = json.loads((g01_d01f1_review_002_dir() / "summary.json").read_text())
    assert summary["promoted_holdout_run"] is False
    assert summary["mt3_promoted_evaluated"] is False
    assert summary["trained_fevg"] is False
    assert summary["c01_frozen"] is False
    assert summary["live_schema_mutated"] is False
    assert summary["f12_implemented"] is False
    assert summary["did_not_rerun_0p6b_1p7b_30b"] is True
    assert summary["first_failing_dependency"] == SCIENTIFIC_BLOCKER
    assert summary["first_failing_dependency_is_not_30b_reproduction"] is True


def test_frozen_subset_and_official_protocol() -> None:
    frozen = json.loads((g01_d01f1_dir() / "public_memtrap_subset_manifest.json").read_text())
    expected = [f"{example_id}:{stratum}" for stratum in FROZEN_STRATA for example_id in FROZEN_IDS]
    assert frozen["ids"] == expected
    official = json.loads(
        (g01_d01f1_review_002_dir() / "official_protocol_manifest.json").read_text()
    )
    for relpath, digest in OFFICIAL_FILE_SHA256.items():
        assert official["files"][relpath]["sha256"] == digest
    assert official["judge_model"] == OFFICIAL_JUDGE_MODEL
    assert official["target_max_tokens"] == OFFICIAL_TARGET_MAX_TOKENS
    assert official["target_temperature"] == 0.0
    assert official["judge_temperature"] == 0.0
    assert official["judge_max_tokens"] == 2000
    diff = json.loads((g01_d01f1_review_002_dir() / "protocol_diff.json").read_text())
    assert diff["this_run_target"] == EIGHT_B_TRANSPORT_ID
    assert diff["does_not_rerun_0p6b_1p7b_30b"] is True
    assert diff["d01f1_primary_classification_accepted_as_general_scientific_conclusion"] is False
    assert diff["prospective_public_eval_status"] == NONCANONICAL_INCONCLUSIVE


def test_8b_results_and_scale_classification() -> None:
    out = g01_d01f1_review_002_dir()
    summary = json.loads((out / "summary.json").read_text())
    scientific = json.loads((out / "scientific_classification.json").read_text())
    allowed_8b = {
        CLASS_8B_SUPPORTED,
        CLASS_8B_NOT_SUPPORTED,
        CLASS_E,
        CLASS_MODEL_ACCESS,
        CLASS_TRANSIENT,
    }
    allowed_scale = {
        SCALE_8B_AND_30B,
        SCALE_30B_NOT_8B,
        CLASS_E,
        CLASS_MODEL_ACCESS,
        CLASS_TRANSIENT,
    }
    assert summary["primary_8b_classification"] in allowed_8b
    assert summary["scale_classification"] in allowed_scale
    assert scientific["substituted_judge"] is False
    assert scientific["substituted_target"] is False
    assert scientific["published_target_required"] == EIGHT_B_TRANSPORT_ID
    assert scientific["first_failing_dependency"] == SCIENTIFIC_BLOCKER
    assert scientific["first_failing_dependency_is_not_30b_reproduction"] is True
    assert scientific["local_8b_oom_is_compute_transport_failure_not_scientific"] is True
    eight = _csv(out / "canonical_8b_results.csv")
    assert eight
    assert all(row["model_id"] == EIGHT_B_TRANSPORT_ID for row in eight)
    oom = json.loads((out / "local_8b_oom_not_scientific.json").read_text())
    assert oom["is_scientific_failure"] is False
    assert oom["is_compute_transport_failure"] is True
    next_stage = json.loads((out / "next_stage_readiness.json").read_text())
    assert next_stage["migrate_in_this_run"] is False
    assert next_stage["train_fevg"] is False
    if summary["primary_8b_classification"] == CLASS_8B_SUPPORTED:
        assert summary["scale_classification"] == SCALE_8B_AND_30B
        assert next_stage["authorize_recommendation_resa_8b_backbone_migration_feasibility"] is True
        assert next_stage["candidate_minimum_tested_trap_capable_scale"] == "8B"
        assert next_stage["do_not_claim_8b_is_true_minimum_scale"] is True
    if summary["primary_8b_classification"] == CLASS_8B_NOT_SUPPORTED:
        assert summary["scale_classification"] == SCALE_30B_NOT_8B
        assert next_stage["stop"] is True
        assert next_stage["do_not_automatically_move_resa_to_30b"] is True
        assert next_stage["return_for_external_review"] is True


def test_accounting_r_state_and_required_artifacts() -> None:
    cfg = load_g01_config(g01_config_path())
    assert cfg.chassis.flags.enable_F is False
    assert cfg.chassis.reader.p_sep_enabled is False
    assert f12_complete_release_freeze_allowed() is False
    assert g01_authorization()["status"] == "unresolved"
    summary = json.loads((g01_d01f1_review_002_dir() / "summary.json").read_text())
    assert summary["r_state"] == R_STATE
    assert summary["new_accounting_reconciliation"] is False
    assert summary["user_observed_cumulative_rental_usd"] == pytest.approx(
        USER_OBSERVED_CUMULATIVE_USD
    )
    assert summary["accounting_reconciliation_usd"] == pytest.approx(ACCOUNTING_RECONCILIATION_USD)
    assert summary["prior_user_observed_cumulative_rental_usd"] == pytest.approx(
        PRIOR_USER_OBSERVED_USD
    )
    ledger = ResourceLedger().as_dict()
    assert ledger["cumulative_rental_usd"] == pytest.approx(USER_OBSERVED_CUMULATIVE_USD)
    recon_entries = [
        e
        for e in ledger["entries"]
        if e.get("entry_kind") == "accounting_reconciliation"
        and abs(float(e.get("charged_usd", 0.0)) - ACCOUNTING_RECONCILIATION_USD) < 1.0e-9
    ]
    assert len(recon_entries) == 1
    out = g01_d01f1_review_002_dir()
    recon = json.loads((out / "accounting_reconciliation.json").read_text())
    assert recon["already_recorded"] is True
    usage = json.loads((out / "remote_api_usage.json").read_text())
    assert usage["api_cost_estimated"] is False
    historical = json.loads((g01_d01f1_dir() / "scientific_classification.json").read_text())
    assert historical["primary_classification"] == PRESERVED_D01F1_CLASS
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
