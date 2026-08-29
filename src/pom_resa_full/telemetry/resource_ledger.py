"""Resource ledger and stage-budget calculator.

Ceilings (cumulative rental USD):
- Stage A (F00-F02): $25
- Stage B (F03-F04): $60
- Stage C (F05-F07): $100 mandatory review
- Stage D (F08-F09): $150
- Stage E (F10-F12): $200 hard stop
- F13: separate authorization, not part of the $200 ceiling
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pom_resa_full.errors import BudgetExceededError, InvalidConfigError
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import write_json

STAGE_A_USD = 25.0
STAGE_B_USD = 60.0
REVIEW_USD = 100.0
STAGE_D_USD = 150.0
HARD_STOP_USD = 200.0

STAGE_BY_WORK_PACKAGE = {
    "F00": "A",
    "F01": "A",
    "F02": "A",
    "F02-R01": "A",
    "F03": "B",
    "F04": "B",
    "F05": "C",
    "F06": "C",
    "F07": "C",
    "F08": "D",
    "F09": "D",
    "F10": "E",
    "F11": "E",
    "F12": "E",
    "F13": "optional",
}

STAGE_CUMULATIVE_USD = {
    "A": STAGE_A_USD,
    "B": STAGE_B_USD,
    "C": REVIEW_USD,
    "D": STAGE_D_USD,
    "E": HARD_STOP_USD,
}

STAGE_PROVISIONAL_ACCEL_HOURS = {
    "A": 20.0,
    "B": 60.0,
    "C": 120.0,
    "D": 200.0,
    "E": 300.0,
}


@dataclass(frozen=True)
class SpendEntry:
    work_package: str
    description: str
    provider: str
    gpu_name: str
    accelerator_hours: float
    quoted_usd_per_hour: float
    charged_usd: float
    peak_vram_bytes: int = 0
    throughput_tokens_per_s: float = 0.0
    failed_run: bool = False
    review_authorization: bool = False
    hard_stop_authorization: bool = False
    recorded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class LedgerState:
    entries: list[dict[str, Any]]
    cumulative_rental_usd: float
    cumulative_accelerator_hours: float
    failed_run_usd: float
    review_authorized: bool
    hard_stop_authorized: bool


def stage_ceiling_usd(stage: str) -> float:
    if stage not in STAGE_CUMULATIVE_USD:
        raise InvalidConfigError(f"unknown budget stage {stage!r}")
    return STAGE_CUMULATIVE_USD[stage]


def estimate_cost(
    *,
    planned_examples: int,
    examples_per_s: float,
    quoted_usd_per_hour: float,
) -> dict[str, float]:
    """Convert a measured sidecar throughput into a wall-clock / dollar estimate."""
    if examples_per_s <= 0:
        raise InvalidConfigError("examples_per_s must be positive")
    hours = (planned_examples / examples_per_s) / 3600.0
    return {
        "planned_examples": float(planned_examples),
        "examples_per_s": examples_per_s,
        "estimated_accelerator_hours": hours,
        "estimated_usd": hours * quoted_usd_per_hour,
        "quoted_usd_per_hour": quoted_usd_per_hour,
    }


def estimate_stage_hours_from_rate(quoted_usd_per_hour: float, stage: str) -> dict[str, Any]:
    """Recalibrate provisional GPU-hour ceilings from a measured provider rate."""
    ceiling = stage_ceiling_usd(stage)
    if quoted_usd_per_hour < 0:
        raise InvalidConfigError("quoted_usd_per_hour must be >= 0")
    hours_from_dollars = float("inf") if quoted_usd_per_hour == 0 else ceiling / quoted_usd_per_hour
    provisional = STAGE_PROVISIONAL_ACCEL_HOURS[stage]
    binding = min(hours_from_dollars, provisional)
    return {
        "stage": stage,
        "dollar_ceiling_usd": ceiling,
        "quoted_usd_per_hour": quoted_usd_per_hour,
        "hours_from_dollar_ceiling": hours_from_dollars,
        "provisional_accel_hours": provisional,
        "binding_accel_hours": binding,
    }


class ResourceLedger:
    """Append-only rental ledger that fails closed at unauthorized ceilings."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (artifacts_dir() / "resource_ledger.json")
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.state = LedgerState(
                entries=list(raw.get("entries", [])),
                cumulative_rental_usd=float(raw.get("cumulative_rental_usd", 0.0)),
                cumulative_accelerator_hours=float(raw.get("cumulative_accelerator_hours", 0.0)),
                failed_run_usd=float(raw.get("failed_run_usd", 0.0)),
                review_authorized=bool(raw.get("review_authorized", False)),
                hard_stop_authorized=bool(raw.get("hard_stop_authorized", False)),
            )
        else:
            self.state = LedgerState(
                entries=[],
                cumulative_rental_usd=0.0,
                cumulative_accelerator_hours=0.0,
                failed_run_usd=0.0,
                review_authorized=False,
                hard_stop_authorized=False,
            )

    def projected_usd(self, charged_usd: float) -> float:
        return self.state.cumulative_rental_usd + charged_usd

    def _enforce(self, entry: SpendEntry) -> None:
        projected = self.projected_usd(entry.charged_usd)
        stage = STAGE_BY_WORK_PACKAGE.get(entry.work_package)
        if stage is None:
            raise InvalidConfigError(f"unknown work package {entry.work_package!r}")
        if stage == "optional":
            raise BudgetExceededError(
                "F13 is not authorized by the initial $200 ceiling; record a new decision first"
            )
        review_ok = self.state.review_authorized or entry.review_authorization
        hard_ok = self.state.hard_stop_authorized or entry.hard_stop_authorization
        if projected > HARD_STOP_USD and not hard_ok:
            raise BudgetExceededError(
                f"$200 hard stop would be exceeded (projected ${projected:.2f})"
            )
        if projected > REVIEW_USD and not review_ok:
            raise BudgetExceededError(
                f"$100 review gate would be exceeded (projected ${projected:.2f})"
            )
        stage_ceiling = STAGE_CUMULATIVE_USD[stage]
        if stage in {"A", "B"} and projected > stage_ceiling:
            raise BudgetExceededError(
                f"Stage {stage} ceiling ${stage_ceiling:.2f} would be exceeded "
                f"(projected ${projected:.2f})"
            )
        if stage == "D" and projected > STAGE_D_USD:
            raise BudgetExceededError(
                f"Stage D ceiling ${STAGE_D_USD:.2f} would be exceeded (projected ${projected:.2f})"
            )

    def record(self, entry: SpendEntry, *, persist: bool = True) -> LedgerState:
        self._enforce(entry)
        if entry.review_authorization:
            self.state.review_authorized = True
        if entry.hard_stop_authorization:
            self.state.hard_stop_authorized = True
        self.state.entries.append(asdict(entry))
        self.state.cumulative_rental_usd += entry.charged_usd
        self.state.cumulative_accelerator_hours += entry.accelerator_hours
        if entry.failed_run:
            self.state.failed_run_usd += entry.charged_usd
        if persist:
            self.save()
        return self.state

    def as_dict(self) -> dict[str, Any]:
        return {
            "entries": self.state.entries,
            "cumulative_rental_usd": self.state.cumulative_rental_usd,
            "cumulative_accelerator_hours": self.state.cumulative_accelerator_hours,
            "failed_run_usd": self.state.failed_run_usd,
            "review_authorized": self.state.review_authorized,
            "hard_stop_authorized": self.state.hard_stop_authorized,
            "active_hard_ceiling_usd": HARD_STOP_USD,
            "review_ceiling_usd": REVIEW_USD,
            "stage_a_ceiling_usd": STAGE_A_USD,
            "remaining_to_hard_stop_usd": HARD_STOP_USD - self.state.cumulative_rental_usd,
        }

    def save(self) -> None:
        write_json(self.path, self.as_dict())


def default_ledger_path() -> Path:
    return artifacts_dir(repo_root()) / "resource_ledger.json"
