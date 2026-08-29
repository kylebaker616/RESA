"""TBPTT is horizon-1 for F03: write, hard boundary, then probe. No unrolled cache."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TBPTTSpec:
    horizon: int = 1
    detach_sites: tuple[str, ...] = ("hard_boundary", "workspace", "write_proposal")


def build_tbptt() -> TBPTTSpec:
    return TBPTTSpec()
