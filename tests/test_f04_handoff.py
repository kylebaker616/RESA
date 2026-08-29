from __future__ import annotations

import json
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file

from pom_resa_full.errors import BudgetExceededError
from pom_resa_full.f04_correction import (
    F04_REVIEW_CUMULATIVE_USD,
    F04_REVIEW_DELTA_USD,
    HISTORICAL_F04_SHA256,
    PROMOTED_CPSI,
    _cpsi_payload_from_weights,
    apply_f04_billing_and_stage_c,
    verify_historical_f04_hashes,
)
from pom_resa_full.governance.sources import (
    EXPECTED_SOURCE_SHA256,
    EXPECTED_WORKING_COPY_SHA256,
    SourceLabelError,
    format_milestone_source_hash_block,
    inventory_sources,
    validate_report_source_labels,
)
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import sha256_file
from pom_resa_full.telemetry.resource_ledger import (
    HARD_STOP_USD,
    REVIEW_USD,
    ResourceLedger,
    SpendEntry,
    accounting_spend_entry,
)


def test_historical_f04_artifacts_unchanged() -> None:
    observed = verify_historical_f04_hashes()
    for rel, expected in HISTORICAL_F04_SHA256.items():
        assert observed[rel] == expected
    summary = json.loads((artifacts_dir() / "F04" / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["cpsi_earned"] is True
    assert summary["cpsi_active"] is True
    report = repo_root() / "docs" / "progress" / "resa_full" / "p_f04_report.md"
    assert report.is_file()
    assert "Work package: F04" in report.read_text(encoding="utf-8")


def test_authoritative_docx_hashes_differ_from_working_copies() -> None:
    inventory = inventory_sources(repo_root())
    assert inventory["all_authoritative_match"] is True
    for row in inventory["authoritative"]:
        assert row["role"] == "authoritative"
    by_path = {row["path"]: row for row in inventory["working_copies"]}
    for md_rel, md_hash in EXPECTED_WORKING_COPY_SHA256.items():
        assert by_path[md_rel]["sha256"] == md_hash
        assert by_path[md_rel]["role"] == "working_copy"
        stem = Path(md_rel).stem
        docx_rel = f"docs/{stem}.docx"
        assert EXPECTED_SOURCE_SHA256[docx_rel] != md_hash


def test_milestone_hash_block_does_not_label_working_copy_as_docx() -> None:
    block = format_milestone_source_hash_block()
    validate_report_source_labels(block)
    for docx_rel, expected in EXPECTED_SOURCE_SHA256.items():
        if docx_rel.endswith(".docx"):
            assert expected in block
            assert docx_rel in block
    for md_hash in EXPECTED_WORKING_COPY_SHA256.values():
        assert md_hash in block
    bad = (
        "- `POM_RESA_Architecture_and_Experimental_Specification_v0.1.6` "
        "SHA-256: b8b018f115c0da78f5568e404570403175c5ad2dc54d775250c048fb7589b9a9\n"
    )
    with pytest.raises(SourceLabelError, match="working-copy hash"):
        validate_report_source_labels(bad)
    historical = (repo_root() / "docs" / "progress" / "resa_full" / "p_f04_report.md").read_text(
        encoding="utf-8"
    )
    with pytest.raises(SourceLabelError):
        validate_report_source_labels(historical)


def test_cpsi_safetensors_roundtrip(tmp_path: Path) -> None:
    payload = _cpsi_payload_from_weights(PROMOTED_CPSI)
    path = tmp_path / "cpsi.safetensors"
    save_file(payload, str(path))
    loaded = LearnedBoundaryConsolidator()
    loaded.load_state_dict(load_file(str(path), device="cpu"))
    assert float(loaded.match_scale.item()) == pytest.approx(PROMOTED_CPSI["match_scale"])
    assert float(loaded.match_bias.item()) == pytest.approx(PROMOTED_CPSI["match_bias"])
    assert float(loaded.residual_scale.item()) == pytest.approx(PROMOTED_CPSI["residual_scale"])


def test_f04_reconciliation_and_stage_c_authorization(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        accounting_spend_entry(
            work_package="F03",
            description="prior F03 review",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            quoted_usd_per_hour=0.74,
            charged_usd=1.27,
        ),
        persist=False,
    )
    hours_before = ledger.state.cumulative_accelerator_hours
    result = apply_f04_billing_and_stage_c(ledger)
    assert ledger.state.cumulative_rental_usd == pytest.approx(F04_REVIEW_CUMULATIVE_USD)
    assert ledger.state.cumulative_accelerator_hours == hours_before
    assert result["reconciliation_delta_usd"] == pytest.approx(F04_REVIEW_DELTA_USD)
    payload = ledger.as_dict()
    assert payload["stage_c_authorized"] is True
    assert payload["review_authorized"] is False
    assert payload["review_ceiling_usd"] == REVIEW_USD
    assert payload["stage_c_ceiling_usd"] == REVIEW_USD
    assert payload["remaining_to_review_usd"] == pytest.approx(96.52)
    assert payload["remaining_to_hard_stop_usd"] == pytest.approx(196.52)
    assert payload["active_hard_ceiling_usd"] == HARD_STOP_USD
    with pytest.raises(BudgetExceededError, match=r"\$100 review"):
        ledger.record(
            SpendEntry(
                work_package="F05",
                description="over review",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=97.0,
            ),
            persist=False,
        )
    ledger.record(
        SpendEntry(
            work_package="F05",
            description="to review ceiling",
            provider="RunPod",
            gpu_name="NVIDIA GeForce RTX 4090",
            accelerator_hours=0.0,
            quoted_usd_per_hour=0.74,
            charged_usd=96.52,
            review_authorization=True,
        ),
        persist=False,
    )
    with pytest.raises(BudgetExceededError, match=r"\$200 hard stop"):
        ledger.record(
            SpendEntry(
                work_package="F10",
                description="over hard stop",
                provider="RunPod",
                gpu_name="NVIDIA GeForce RTX 4090",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.74,
                charged_usd=101.0,
                review_authorization=True,
            ),
            persist=False,
        )


def test_source_hashes_json_still_valid() -> None:
    inventory = json.loads(
        (repo_root() / "docs" / "resa_full" / "source_hashes.json").read_text(encoding="utf-8")
    )
    assert inventory["all_authoritative_match"] is True
    by_path = {row["path"]: row for row in inventory["authoritative"]}
    for rel, expected in EXPECTED_SOURCE_SHA256.items():
        assert by_path[rel]["sha256"] == expected
        assert sha256_file(repo_root() / rel) == expected
