"""Shared no-op / identity contracts for F01 capability modules."""

from __future__ import annotations

from typing import Protocol

VARIANT_NOOP = "noop"
VARIANT_UNIMPLEMENTED = "unimplemented"


class NamedModule(Protocol):
    name: str
    variant: str

    def is_noop(self) -> bool: ...
