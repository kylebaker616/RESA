"""Scientific-path KV-cache prohibition.

Accepted POM/RESA-Full transitions destroy ordinary token history and KV
cache. Scientific/hard-reset paths must call the decoder with
``use_cache=False`` and must not consume or emit ``past_key_values``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pom_resa_full.errors import ScientificPathCacheError

_FORBIDDEN_CACHE_KEYS = frozenset(
    {
        "past_key_values",
        "past_key_value",
        "cache_params",
        "cache_position",
        "key_cache",
        "value_cache",
    }
)


def scientific_forward_kwargs(**kwargs: Any) -> dict[str, Any]:
    """Return decoder kwargs that fail closed if a cache is requested."""
    if kwargs.get("use_cache", False):
        raise ScientificPathCacheError("scientific path requires use_cache=False")
    for key in _FORBIDDEN_CACHE_KEYS:
        value = kwargs.get(key)
        if value is not None:
            raise ScientificPathCacheError(
                f"scientific path forbids carrying {key} across an accepted boundary"
            )
    out = dict(kwargs)
    out["use_cache"] = False
    return out


def assert_no_kv_in_outputs(outputs: Any, *, context: str = "forward") -> None:
    """Fail closed if a model output still holds ordinary KV state."""
    past = getattr(outputs, "past_key_values", None)
    if past is None and isinstance(outputs, Mapping):
        past = outputs.get("past_key_values")
    if past is not None:
        raise ScientificPathCacheError(
            f"{context} returned past_key_values; scientific path requires use_cache=False"
        )


def assert_no_session_carriers(namespace: Mapping[str, Any]) -> None:
    """Fail closed if a Python/session namespace retains hidden sequence state."""
    for key in _FORBIDDEN_CACHE_KEYS:
        if namespace.get(key) is not None:
            raise ScientificPathCacheError(f"session carrier {key!r} is not reset")
