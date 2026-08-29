"""Explicit cold-archive stub. Disabled for POM latent-state tests."""

from __future__ import annotations

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_NOOP


class ExternalArchive:
    name = "external_archive"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return True

    def fetch(self, query: str) -> None:
        raise InvalidConfigError("external archive is a stub and must remain disabled")
