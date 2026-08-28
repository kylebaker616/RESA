"""Development / engineering-holdout / canonical-confirmatory fixture firewall."""

from __future__ import annotations

import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Any

from pom_resa_full.errors import ConfirmatoryFirewallError, FutureProbeLeakageError
from pom_resa_full.paths import data_dir, repo_root

CONFIRMATORY_UNLOCK_ENV = "POM_RESA_FULL_CONFIRMATORY_UNLOCK"
AUTHORIZED_CONFIRMATORY_ROLES = frozenset({"confirmatory_authorized"})
ORDINARY_ROLES = frozenset({"dev", "engineering", "full_track", "eval_holdout"})
FUTURE_PROBE_KEYS = frozenset(
    {
        "future_probe_id",
        "future_probe_target",
        "future_probe_wording",
        "future_probe_seed",
        "future_answer",
        "hidden_condition_label",
        "probe_identity",
    }
)


class FixturePartition(StrEnum):
    DEV = "dev"
    ENGINEERING_HOLDOUT = "engineering_holdout"
    CANONICAL_CONFIRMATORY = "canonical_confirmatory"


def partition_root(partition: FixturePartition, root: Path | None = None) -> Path:
    return data_dir(root) / partition.value


def classify_path(path: Path, root: Path | None = None) -> FixturePartition:
    """Classify a path by resolved location. Unknown confirmatory-looking names fail closed."""
    resolved = path.expanduser().resolve()
    repo = root or repo_root()
    mapping = {
        FixturePartition.DEV: (repo / "data" / "resa_full" / "dev").resolve(),
        FixturePartition.ENGINEERING_HOLDOUT: (
            repo / "data" / "resa_full" / "engineering_holdout"
        ).resolve(),
        FixturePartition.CANONICAL_CONFIRMATORY: (
            repo / "data" / "resa_full" / "canonical_confirmatory"
        ).resolve(),
    }
    for partition, base in mapping.items():
        try:
            resolved.relative_to(base)
            return partition
        except ValueError:
            continue
    name = str(resolved).lower()
    if "confirmatory" in name or "canonical_confirmatory" in name:
        return FixturePartition.CANONICAL_CONFIRMATORY
    raise ConfirmatoryFirewallError(
        f"path {path} is outside declared fixture partitions; refuse closed"
    )


def _confirmatory_unlock_present() -> bool:
    return os.environ.get(CONFIRMATORY_UNLOCK_ENV, "") == "1"


def assert_role_may_open(partition: FixturePartition, command_role: str) -> None:
    """Ordinary full-track/dev commands cannot open confirmatory material."""
    if partition is FixturePartition.CANONICAL_CONFIRMATORY:
        if command_role not in AUTHORIZED_CONFIRMATORY_ROLES or not _confirmatory_unlock_present():
            raise ConfirmatoryFirewallError(
                f"role {command_role!r} is not allowed to open canonical confirmatory fixtures"
            )
        return
    if command_role in AUTHORIZED_CONFIRMATORY_ROLES:
        return
    if command_role not in ORDINARY_ROLES:
        raise ConfirmatoryFirewallError(f"unknown command role {command_role!r}")
    if partition is FixturePartition.ENGINEERING_HOLDOUT and command_role == "dev":
        raise ConfirmatoryFirewallError(
            "dev commands cannot open engineering-holdout fixtures; use eval_holdout"
        )


def assert_no_future_probe_fields(payload: Any, *, context: str = "fixture") -> None:
    """Reject future-probe identity/target/wording/seed fields on formation records."""
    if isinstance(payload, dict):
        leaked = FUTURE_PROBE_KEYS.intersection(payload)
        if leaked:
            raise FutureProbeLeakageError(
                f"{context} contains future-probe fields {sorted(leaked)}"
            )
        for key, value in payload.items():
            if key in {"items", "records", "episodes"}:
                assert_no_future_probe_fields(value, context=f"{context}.{key}")
    elif isinstance(payload, list):
        for i, item in enumerate(payload):
            assert_no_future_probe_fields(item, context=f"{context}[{i}]")


def open_fixture(
    path: Path,
    *,
    command_role: str = "full_track",
    root: Path | None = None,
) -> dict[str, Any]:
    """Open a JSON fixture after enforcing the partition firewall."""
    partition = classify_path(path, root=root)
    assert_role_may_open(partition, command_role)
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ConfirmatoryFirewallError(f"{path} must contain a JSON object")
    declared = payload.get("partition")
    if declared is not None and declared != partition.value:
        raise ConfirmatoryFirewallError(
            f"{path} declares partition {declared!r} but lives in {partition.value}"
        )
    if command_role in {"dev", "full_track"}:
        assert_no_future_probe_fields(payload, context=str(path))
    return payload
