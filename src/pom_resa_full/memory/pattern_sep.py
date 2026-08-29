"""Pattern-separation projection P_sep. Disabled unless KeyGeometry-v1 fails."""

from __future__ import annotations

import torch

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_NOOP


class PatternSeparator:
    """Identity unless explicitly authorized after a geometry-failure criterion."""

    name = "pattern_separator"
    variant = VARIANT_NOOP

    def __init__(self, *, enabled: bool, geometry_failure_authorized: bool) -> None:
        if enabled and not geometry_failure_authorized:
            raise InvalidConfigError(
                "P_sep may be enabled only after the preregistered KeyGeometry-v1 failure"
            )
        self.enabled = enabled
        self.geometry_failure_authorized = geometry_failure_authorized
        self.variant = "enabled" if enabled else VARIANT_NOOP

    def is_noop(self) -> bool:
        return not self.enabled

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.enabled:
            raise InvalidConfigError("P_sep is registered but no projection was installed in F02")
        return hidden
