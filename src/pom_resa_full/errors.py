"""Fail-closed exceptions for RESA-Full invariants."""

from __future__ import annotations


class ResaFullError(RuntimeError):
    """Base error for the integrated track."""


class BackboneNotFrozenError(ResaFullError):
    """Raised when a backbone parameter is trainable or receives a gradient."""


class ScientificPathCacheError(ResaFullError):
    """Raised when a scientific path carries or requests an ordinary KV cache."""


class ConfirmatoryFirewallError(ResaFullError):
    """Raised when ordinary track commands attempt confirmatory fixture access."""


class FutureProbeLeakageError(ResaFullError):
    """Raised when state-formation inputs include future-probe fields."""


class BudgetExceededError(ResaFullError):
    """Raised when a ledger entry would cross an unauthorized spend ceiling."""


class InvalidConfigError(ResaFullError):
    """Raised when a configuration combination is illegal."""


class CanonicalStateError(ResaFullError):
    """Raised when canonical state is incomplete, corrupt, or undeclared."""


class UnknownStateFieldError(CanonicalStateError):
    """Raised when serialize/restore encounters a field outside the schema."""


class HiddenCarrierError(CanonicalStateError):
    """Raised when sanitation finds an undeclared trajectory carrier."""


class RestoreMismatchError(CanonicalStateError):
    """Raised when fresh-process restore diverges beyond declared tolerance."""


class ModuleNotActivatedError(InvalidConfigError):
    """Raised when a capability flag is ON but the module is not yet implemented."""
