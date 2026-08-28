from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pom_resa_full.errors import ConfirmatoryFirewallError, FutureProbeLeakageError
from pom_resa_full.fixtures.firewall import open_fixture
from pom_resa_full.fixtures.holdout import derive_holdout_seed, regenerate_holdout_index
from pom_resa_full.paths import repo_root


def test_dev_fixture_opens_for_full_track() -> None:
    path = repo_root() / "data" / "resa_full" / "dev" / "sample.json"
    payload = open_fixture(path, command_role="full_track")
    assert payload["partition"] == "dev"


def test_dev_command_cannot_open_confirmatory() -> None:
    path = repo_root() / "data" / "resa_full" / "canonical_confirmatory" / "SEALED.json"
    with pytest.raises(ConfirmatoryFirewallError, match="canonical confirmatory"):
        open_fixture(path, command_role="dev")


def test_full_track_command_cannot_open_confirmatory() -> None:
    path = repo_root() / "data" / "resa_full" / "canonical_confirmatory" / "SEALED.json"
    with pytest.raises(ConfirmatoryFirewallError):
        open_fixture(path, command_role="full_track")


def test_confirmatory_cli_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POM_RESA_FULL_CONFIRMATORY_UNLOCK", raising=False)
    path = repo_root() / "data" / "resa_full" / "canonical_confirmatory" / "SEALED.json"
    proc = subprocess.run(
        [sys.executable, "-m", "pom_resa_full", "open-fixture", str(path), "--role", "dev"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "confirmatory" in proc.stderr.lower()


def test_dev_cannot_open_engineering_holdout() -> None:
    path = repo_root() / "data" / "resa_full" / "engineering_holdout" / "namespace.json"
    with pytest.raises(ConfirmatoryFirewallError, match="engineering-holdout"):
        open_fixture(path, command_role="dev")


def test_eval_holdout_can_open_namespace() -> None:
    path = repo_root() / "data" / "resa_full" / "engineering_holdout" / "namespace.json"
    payload = open_fixture(path, command_role="eval_holdout")
    assert payload["partition"] == "engineering_holdout"


def test_future_probe_fields_rejected(tmp_path: Path) -> None:
    path = tmp_path / "leaky.json"
    # Place inside dev partition via monkeypatch? classify requires repo data dir.
    # Write into the real dev dir would pollute; use a nested temp under data/dev.
    dev_dir = repo_root() / "data" / "resa_full" / "dev"
    path = dev_dir / ".tmp_leak_test.json"
    try:
        path.write_text(
            json.dumps(
                {
                    "partition": "dev",
                    "future_probe_target": "hidden-label",
                    "items": [],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(FutureProbeLeakageError):
            open_fixture(path, command_role="dev")
    finally:
        path.unlink(missing_ok=True)


def test_holdout_seeds_are_deterministic_and_not_confirmatory() -> None:
    assert derive_holdout_seed(0) != derive_holdout_seed(1)
    assert derive_holdout_seed(0) == derive_holdout_seed(0)
    items = regenerate_holdout_index(n=3)
    assert all(item["partition"] == "engineering_holdout" for item in items)
    assert "confirmatory" not in items[0]["namespace"]


def test_unknown_path_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "outside.json"
    path.write_text(json.dumps({"partition": "dev"}), encoding="utf-8")
    with pytest.raises(ConfirmatoryFirewallError, match="outside declared"):
        open_fixture(path, command_role="dev")


def test_confirmatory_authorized_requires_env(monkeypatch: pytest.MonkeyPatch) -> None:
    path = repo_root() / "data" / "resa_full" / "canonical_confirmatory" / "SEALED.json"
    monkeypatch.delenv("POM_RESA_FULL_CONFIRMATORY_UNLOCK", raising=False)
    with pytest.raises(ConfirmatoryFirewallError):
        open_fixture(path, command_role="confirmatory_authorized")
    monkeypatch.setenv("POM_RESA_FULL_CONFIRMATORY_UNLOCK", "1")
    payload = open_fixture(path, command_role="confirmatory_authorized")
    assert payload["status"] == "SEALED"
    os.environ.pop("POM_RESA_FULL_CONFIRMATORY_UNLOCK", None)
