from __future__ import annotations

from pom_resa_full.environment.doctor import collect_doctor
from pom_resa_full.governance.sources import EXPECTED_SOURCE_SHA256, inventory_sources
from pom_resa_full.paths import repo_root


def test_doctor_reports_required_fields() -> None:
    payload = collect_doctor()
    for key in (
        "python",
        "pytorch",
        "transformers",
        "cuda",
        "gpu",
        "provider",
        "disk",
        "cpu",
        "ram",
    ):
        assert key in payload
    assert payload["provider"]["name"] == "local"


def test_authoritative_sources_present_and_hashed() -> None:
    inventory = inventory_sources(repo_root())
    assert inventory["all_authoritative_present"] is True
    assert inventory["all_authoritative_match"] is True
    assert set(EXPECTED_SOURCE_SHA256) <= {row["path"] for row in inventory["authoritative"]}
