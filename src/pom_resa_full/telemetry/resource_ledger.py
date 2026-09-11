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

import yaml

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
    "G01": "E",
    "G01-D01F2": "E",
    "G01-D01F2-D01": "E",
    "G01-D01F2-R01": "E",
    "G01-D01F2-E01": "E",
    "G01-D01F2-C01": "E",
    "G01-D01F2-S01": "E",
    "G01-D01F3-M01": "E",
    "G01-D01F3-M01-D01": "E",
    "G01-D01F3-M01-R01": "E",
    "G01-D01F4-G00": "E",
    "G01-D01F4-G00-D01": "E",
    "G01-D01F4-G00-D02": "E",
    "G01-D01F4-G00-D01-R01": "E",
    "G01-D01F4-RI01": "E",
    "G01-D01F4-RI02": "E",
    "G01-D01F4-RI03": "E",
    "G01-D01F4-RI03-D01": "E",
    "G01-D01F4-RI03-D02": "E",
    "G01-D01F4-RI03-D02-R01": "E",
    "G01-D01F4-RI03-D02-R02": "E",
    "G01-D01F4-RI04": "E",
    "G01-D01F4-RI04-D01": "E",
    "G01-D01F4-RI04-D02": "E",
    "G01-D01F4-RI04-D03": "E",
    "G01-D01F4-RI04-D04": "E",
    "G01-D01F4-RI04-D04-R01": "E",
    "G01-D01F4-RI04-D04-R02": "E",
    "G01-D01F4-RI04-D04-R03": "E",
    "G01-D01F4-RI04-D04-R03-R01": "E",
    "G01-D01F4-RI04-D05": "E",
    "G01-D01F4-RI04-D06": "E",
    "G01-D01F4-RI04-D06-R01": "E",
    "G01-D01F4-RI04-D07": "E",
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

ENTRY_KIND_SCIENTIFIC = "scientific"
ENTRY_KIND_ACCOUNTING = "accounting_reconciliation"
CHARGED_STATUS_FINAL = "final"
CHARGED_STATUS_PENDING = "pending_user_observed_billing"
CHARGED_STATUS_NOT_APPORTIONED = "not_apportioned"
LOCAL_PROVIDER_NAMES = frozenset({"local", "none", ""})


@dataclass(frozen=True)
class ProviderQuote:
    """Declared execution provider. Rented quotes must not collapse to local/$0."""

    name: str
    gpu_name: str
    quoted_usd_per_hour: float
    rented: bool
    rate_source: str = ""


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
    stage_c_authorization: bool = False
    stage_d_authorization: bool = False
    recorded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    entry_kind: str = ENTRY_KIND_SCIENTIFIC
    charged_usd_status: str = CHARGED_STATUS_FINAL


@dataclass
class LedgerState:
    entries: list[dict[str, Any]]
    cumulative_rental_usd: float
    cumulative_accelerator_hours: float
    failed_run_usd: float
    review_authorized: bool
    hard_stop_authorized: bool
    stage_c_authorized: bool = False
    stage_d_authorized: bool = False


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


def provider_quote_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "resource_provider.yaml"


def baseline_provider_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "resource_baseline.yaml"


def load_provider_quote(path: Path | None = None) -> ProviderQuote:
    """Load the declared execution provider. Prefer live pin over F00 baseline."""
    target = path or provider_quote_path()
    if not target.is_file():
        target = baseline_provider_path()
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"provider config {target} is not a mapping")
    raw = loaded.get("provider", loaded)
    if not isinstance(raw, dict):
        raise InvalidConfigError("provider config missing provider mapping")
    name = str(raw.get("name", "local"))
    rented_raw = raw.get("rented")
    rented = (
        bool(rented_raw)
        if rented_raw is not None
        else name.strip().lower() not in LOCAL_PROVIDER_NAMES
    )
    quoted = float(raw.get("quoted_usd_per_hour", 0.0))
    return ProviderQuote(
        name=name,
        gpu_name=str(raw.get("gpu_name", "")),
        quoted_usd_per_hour=quoted,
        rented=rented,
        rate_source=str(raw.get("rate_source", "")),
    )


def assert_rented_provider_not_silent_local(
    quote: ProviderQuote, *, provider: str, quoted_usd_per_hour: float
) -> None:
    """Fail closed when a rented quote would be recorded as local / $0/h."""
    if not quote.rented:
        return
    if provider.strip().lower() in LOCAL_PROVIDER_NAMES:
        raise InvalidConfigError(
            f"rented provider {quote.name!r} forbids recording provider={provider!r}"
        )
    if quoted_usd_per_hour == 0.0:
        raise InvalidConfigError(
            f"rented provider {quote.name!r} forbids recording quoted_usd_per_hour=0"
        )


def scientific_spend_entry(
    quote: ProviderQuote,
    *,
    work_package: str,
    description: str,
    accelerator_hours: float,
    peak_vram_bytes: int = 0,
    throughput_tokens_per_s: float = 0.0,
    failed_run: bool = False,
    gpu_name: str | None = None,
    charged_usd: float = 0.0,
    charged_usd_status: str = CHARGED_STATUS_NOT_APPORTIONED,
) -> SpendEntry:
    """Build a scientific run entry that cannot silently default a rental to local/$0."""
    provider = quote.name
    quoted = quote.quoted_usd_per_hour
    assert_rented_provider_not_silent_local(quote, provider=provider, quoted_usd_per_hour=quoted)
    status = CHARGED_STATUS_FINAL if not quote.rented else charged_usd_status
    return SpendEntry(
        work_package=work_package,
        description=description,
        provider=provider,
        gpu_name=gpu_name if gpu_name is not None else quote.gpu_name,
        accelerator_hours=accelerator_hours,
        quoted_usd_per_hour=quoted,
        charged_usd=charged_usd,
        peak_vram_bytes=peak_vram_bytes,
        throughput_tokens_per_s=throughput_tokens_per_s,
        failed_run=failed_run,
        entry_kind=ENTRY_KIND_SCIENTIFIC,
        charged_usd_status=status,
    )


def accounting_spend_entry(
    *,
    work_package: str,
    description: str,
    provider: str,
    gpu_name: str,
    quoted_usd_per_hour: float,
    charged_usd: float,
    stage_c_authorization: bool = False,
    stage_d_authorization: bool = False,
    review_authorization: bool = False,
) -> SpendEntry:
    """Pod/allocation billing that must not inflate accelerator-active hours."""
    if charged_usd < 0:
        raise InvalidConfigError("accounting charged_usd must be >= 0")
    return SpendEntry(
        work_package=work_package,
        description=description,
        provider=provider,
        gpu_name=gpu_name,
        accelerator_hours=0.0,
        quoted_usd_per_hour=quoted_usd_per_hour,
        charged_usd=charged_usd,
        entry_kind=ENTRY_KIND_ACCOUNTING,
        charged_usd_status=CHARGED_STATUS_FINAL,
        stage_c_authorization=stage_c_authorization,
        stage_d_authorization=stage_d_authorization,
        review_authorization=review_authorization,
    )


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
                stage_c_authorized=bool(raw.get("stage_c_authorized", False)),
                stage_d_authorized=bool(raw.get("stage_d_authorized", False)),
            )
        else:
            self.state = LedgerState(
                entries=[],
                cumulative_rental_usd=0.0,
                cumulative_accelerator_hours=0.0,
                failed_run_usd=0.0,
                review_authorized=False,
                hard_stop_authorized=False,
                stage_c_authorized=False,
                stage_d_authorized=False,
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
        stage_d_ok = self.state.stage_d_authorized or entry.stage_d_authorization
        if projected > HARD_STOP_USD and not hard_ok:
            raise BudgetExceededError(
                f"$200 hard stop would be exceeded (projected ${projected:.2f})"
            )
        if projected > REVIEW_USD and not review_ok and not stage_d_ok:
            raise BudgetExceededError(
                f"$100 review gate would be exceeded (projected ${projected:.2f})"
            )
        stage_ceiling = STAGE_CUMULATIVE_USD[stage]
        if stage in {"A", "B"} and projected > stage_ceiling:
            raise BudgetExceededError(
                f"Stage {stage} ceiling ${stage_ceiling:.2f} would be exceeded "
                f"(projected ${projected:.2f})"
            )
        if stage == "D":
            if not stage_d_ok:
                raise BudgetExceededError(
                    "Stage D is not authorized; record Stage D authorization before F08/F09 spend"
                )
            if projected > STAGE_D_USD:
                raise BudgetExceededError(
                    f"Stage D ceiling ${STAGE_D_USD:.2f} would be exceeded "
                    f"(projected ${projected:.2f})"
                )

    def record(self, entry: SpendEntry, *, persist: bool = True) -> LedgerState:
        if entry.entry_kind == ENTRY_KIND_ACCOUNTING and entry.accelerator_hours != 0.0:
            raise InvalidConfigError(
                "accounting_reconciliation entries must use accelerator_hours=0; "
                "do not add Pod allocation duration to scientific accelerator-active hours"
            )
        self._enforce(entry)
        if entry.review_authorization:
            self.state.review_authorized = True
        if entry.hard_stop_authorization:
            self.state.hard_stop_authorized = True
        if entry.stage_c_authorization:
            self.state.stage_c_authorized = True
        if entry.stage_d_authorization:
            self.state.stage_d_authorized = True
        self.state.entries.append(asdict(entry))
        self.state.cumulative_rental_usd += entry.charged_usd
        if entry.entry_kind != ENTRY_KIND_ACCOUNTING:
            self.state.cumulative_accelerator_hours += entry.accelerator_hours
        if entry.failed_run:
            self.state.failed_run_usd += entry.charged_usd
        if persist:
            self.save()
        return self.state

    def as_dict(self) -> dict[str, Any]:
        rental = self.state.cumulative_rental_usd
        return {
            "entries": self.state.entries,
            "cumulative_rental_usd": rental,
            "cumulative_accelerator_hours": self.state.cumulative_accelerator_hours,
            "failed_run_usd": self.state.failed_run_usd,
            "review_authorized": self.state.review_authorized,
            "hard_stop_authorized": self.state.hard_stop_authorized,
            "stage_c_authorized": self.state.stage_c_authorized,
            "stage_d_authorized": self.state.stage_d_authorized,
            "active_hard_ceiling_usd": HARD_STOP_USD,
            "review_ceiling_usd": REVIEW_USD,
            "stage_a_ceiling_usd": STAGE_A_USD,
            "stage_b_ceiling_usd": STAGE_B_USD,
            "stage_c_ceiling_usd": REVIEW_USD,
            "stage_d_ceiling_usd": STAGE_D_USD,
            "remaining_stage_b_usd": STAGE_B_USD - rental,
            "remaining_to_review_usd": REVIEW_USD - rental,
            "remaining_stage_d_usd": STAGE_D_USD - rental,
            "remaining_to_hard_stop_usd": HARD_STOP_USD - rental,
        }

    def save(self) -> None:
        write_json(self.path, self.as_dict())


def default_ledger_path() -> Path:
    return artifacts_dir(repo_root()) / "resource_ledger.json"
