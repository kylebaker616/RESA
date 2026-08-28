from __future__ import annotations

from pathlib import Path

import pytest

from pom_resa_full.errors import BudgetExceededError
from pom_resa_full.telemetry.resource_ledger import (
    HARD_STOP_USD,
    REVIEW_USD,
    STAGE_A_USD,
    ResourceLedger,
    SpendEntry,
    estimate_cost,
    estimate_stage_hours_from_rate,
)


def _entry(
    work_package: str,
    charged: float,
    *,
    review_authorization: bool = False,
    hard_stop_authorization: bool = False,
) -> SpendEntry:
    return SpendEntry(
        work_package=work_package,
        description="test",
        provider="local",
        gpu_name="test",
        accelerator_hours=0.0,
        quoted_usd_per_hour=0.0,
        charged_usd=charged,
        review_authorization=review_authorization,
        hard_stop_authorization=hard_stop_authorization,
    )


def test_stage_a_allows_spend_at_ceiling(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(_entry("F00", STAGE_A_USD), persist=True)
    assert ledger.state.cumulative_rental_usd == STAGE_A_USD


def test_stage_a_rejects_over_25(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(_entry("F00", 20.0), persist=False)
    with pytest.raises(BudgetExceededError, match="Stage A"):
        ledger.record(_entry("F01", 6.0), persist=False)


def test_review_gate_rejects_over_100_without_authorization(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(_entry("F05", 90.0), persist=False)
    with pytest.raises(BudgetExceededError, match=r"\$100 review"):
        ledger.record(_entry("F06", 15.0), persist=False)


def test_review_authorization_allows_past_100_but_not_200(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        _entry("F05", 120.0, review_authorization=True),
        persist=False,
    )
    assert ledger.state.cumulative_rental_usd == 120.0
    with pytest.raises(BudgetExceededError, match=r"\$200 hard stop"):
        ledger.record(_entry("F10", 90.0), persist=False)


def test_hard_stop_200(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    ledger.record(
        _entry("F10", HARD_STOP_USD, review_authorization=True),
        persist=False,
    )
    with pytest.raises(BudgetExceededError, match=r"\$200 hard stop"):
        ledger.record(_entry("F11", 0.01, review_authorization=True), persist=False)


def test_f13_not_authorized(tmp_path: Path) -> None:
    ledger = ResourceLedger(tmp_path / "ledger.json")
    with pytest.raises(BudgetExceededError, match="F13"):
        ledger.record(_entry("F13", 1.0), persist=False)


def test_estimate_cost_and_stage_hours() -> None:
    cost = estimate_cost(
        planned_examples=3600,
        examples_per_s=1.0,
        quoted_usd_per_hour=2.0,
    )
    assert cost["estimated_accelerator_hours"] == pytest.approx(1.0)
    assert cost["estimated_usd"] == pytest.approx(2.0)
    hours = estimate_stage_hours_from_rate(5.0, "A")
    assert hours["dollar_ceiling_usd"] == STAGE_A_USD
    assert hours["binding_accel_hours"] == pytest.approx(5.0)
    _ = REVIEW_USD
