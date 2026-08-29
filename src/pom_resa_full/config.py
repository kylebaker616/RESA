"""Chassis feature flags and fail-closed configuration validation.

Roadmap §4.1 flags are exhaustive. Unknown keys and scientifically
inconsistent combinations raise InvalidConfigError. Capability modules
that are not yet implemented cannot be enabled (no silent no-op fallback).

``force_no_memory`` is a causal-baseline *intervention*, not an architectural
incompatibility. Precedence:

- ``force_no_memory=true`` forces the memory-use result to NONE / zero
  contribution at the memory-governance boundary.
- It does not require disabling E, S, F, or ``enable_joint_arbitration``.
- It does not by itself change write/update semantics; ``freeze_E_writes``,
  ``freeze_S``, and ``freeze_F`` remain the explicit write/update freezes.
- While it is true, no memory-derived tensor may be injected into the decoder.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from pom_resa_full.errors import InvalidConfigError, ModuleNotActivatedError

SCHEMA_VERSION = "0.1"

FEATURE_FLAG_NAMES: tuple[str, ...] = (
    "enable_E",
    "enable_Cpsi",
    "enable_S",
    "enable_context_gate",
    "enable_trust_gate",
    "enable_admission",
    "enable_retention",
    "enable_F",
    "enable_joint_arbitration",
    "force_no_memory",
    "freeze_E_writes",
    "freeze_S",
    "freeze_F",
    "restore_pre_event_state",
)

# Implemented as live capability in a later work package. Enabling any of
# these in F01 would silently no-op; refuse instead.
UNIMPLEMENTED_ENABLE_FLAGS: tuple[str, ...] = (
    "enable_E",
    "enable_Cpsi",
    "enable_S",
    "enable_context_gate",
    "enable_trust_gate",
    "enable_admission",
    "enable_retention",
    "enable_F",
    "enable_joint_arbitration",
)

ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "track",
        "work_package",
        "backbone",
        "episodic",
        "context",
        "fast_plastic",
        "controller",
        "flags",
        "restore_tolerance",
        "external_archive",
    }
)

ALLOWED_BACKBONE_KEYS = frozenset(
    {
        "kind",
        "n_layer",
        "n_head",
        "n_embd",
        "vocab_size",
        "n_positions",
        "n_inner",
        "frozen",
        "scientific_use_cache",
        "seed",
        "model_id",
        "revision",
        "dtype",
        "device",
    }
)

ALLOWED_EPISODIC_KEYS = frozenset({"n_slots", "key_dim", "value_dim", "dtype"})
ALLOWED_CONTEXT_KEYS = frozenset({"hidden_dim", "dtype"})
ALLOWED_FAST_PLASTIC_KEYS = frozenset({"n_layers", "rank", "hidden_dim", "dtype"})
ALLOWED_CONTROLLER_KEYS = frozenset({"hidden_dim", "dtype"})
ALLOWED_TOLERANCE_KEYS = frozenset({"logits_max_abs", "logits_rtol", "state_bytes_must_match"})
ALLOWED_ARCHIVE_KEYS = frozenset({"enabled"})


def _reject_unknown(mapping: dict[str, Any], allowed: frozenset[str], *, where: str) -> None:
    extra = sorted(set(mapping) - allowed)
    if extra:
        raise InvalidConfigError(f"unknown {where} key(s): {', '.join(extra)}")


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise InvalidConfigError(f"{name} must be a boolean")
    return value


def _require_int(value: Any, name: str, *, min_value: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < min_value:
        raise InvalidConfigError(f"{name} must be an integer >= {min_value}")
    return value


def _require_float(value: Any, name: str, *, min_value: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or float(value) < min_value:
        raise InvalidConfigError(f"{name} must be a number >= {min_value}")
    return float(value)


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise InvalidConfigError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class FeatureFlags:
    enable_E: bool = False
    enable_Cpsi: bool = False
    enable_S: bool = False
    enable_context_gate: bool = False
    enable_trust_gate: bool = False
    enable_admission: bool = False
    enable_retention: bool = False
    enable_F: bool = False
    enable_joint_arbitration: bool = False
    force_no_memory: bool = False  # causal override; compatible with joint arbitration
    freeze_E_writes: bool = False
    freeze_S: bool = False
    freeze_F: bool = False
    restore_pre_event_state: bool = False

    def as_dict(self) -> dict[str, bool]:
        return {f.name: bool(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class BackboneSpec:
    kind: str = "tiny_gpt2"
    n_layer: int = 1
    n_head: int = 2
    n_embd: int = 16
    vocab_size: int = 64
    n_positions: int = 32
    n_inner: int = 32
    frozen: bool = True
    scientific_use_cache: bool = False
    seed: int = 0
    model_id: str = "tiny-gpt2-chassis"
    revision: str = "local-untrained"
    dtype: str = "float32"
    device: str = "cpu"


@dataclass(frozen=True)
class EpisodicSpec:
    n_slots: int = 32
    key_dim: int = 64
    value_dim: int = 128
    dtype: str = "float32"


@dataclass(frozen=True)
class ContextSpec:
    hidden_dim: int = 32
    dtype: str = "float32"


@dataclass(frozen=True)
class FastPlasticSpec:
    n_layers: int = 1
    rank: int = 8
    hidden_dim: int = 16
    dtype: str = "float32"


@dataclass(frozen=True)
class ControllerSpec:
    hidden_dim: int = 16
    dtype: str = "float32"


@dataclass(frozen=True)
class RestoreTolerance:
    logits_max_abs: float = 1.0e-5
    logits_rtol: float = 0.0
    state_bytes_must_match: bool = True


@dataclass(frozen=True)
class ChassisConfig:
    schema_version: str
    track: str
    work_package: str
    backbone: BackboneSpec
    episodic: EpisodicSpec
    context: ContextSpec
    fast_plastic: FastPlasticSpec
    controller: ControllerSpec
    flags: FeatureFlags
    restore_tolerance: RestoreTolerance
    external_archive_enabled: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "track": self.track,
            "work_package": self.work_package,
            "backbone": self.backbone.__dict__,
            "episodic": self.episodic.__dict__,
            "context": self.context.__dict__,
            "fast_plastic": self.fast_plastic.__dict__,
            "controller": self.controller.__dict__,
            "flags": self.flags.as_dict(),
            "restore_tolerance": self.restore_tolerance.__dict__,
            "external_archive_enabled": self.external_archive_enabled,
        }


def validate_flag_consistency(flags: FeatureFlags) -> None:
    """Fail closed on illegal architectural combinations.

    ``force_no_memory`` may be combined with ``enable_joint_arbitration``
    whenever E and F are also enabled. The override forces NONE at the
    governance boundary without dismantling the configured chassis.
    """
    if flags.enable_Cpsi and not flags.enable_E:
        raise InvalidConfigError("enable_Cpsi requires enable_E")
    if flags.enable_S and not flags.enable_E:
        raise InvalidConfigError("enable_S requires enable_E (S is activated after E/C)")
    if flags.enable_context_gate and not flags.enable_S:
        raise InvalidConfigError("enable_context_gate requires enable_S")
    if flags.enable_trust_gate and not (flags.enable_E or flags.enable_F):
        raise InvalidConfigError("enable_trust_gate requires enable_E or enable_F")
    if flags.enable_admission and not flags.enable_E:
        raise InvalidConfigError("enable_admission requires enable_E")
    if flags.enable_retention and not flags.enable_E:
        raise InvalidConfigError("enable_retention requires enable_E")
    if flags.enable_joint_arbitration and not (flags.enable_E and flags.enable_F):
        raise InvalidConfigError("enable_joint_arbitration requires enable_E and enable_F")
    if flags.freeze_E_writes and not flags.enable_E:
        raise InvalidConfigError("freeze_E_writes requires enable_E")
    if flags.freeze_S and not flags.enable_S:
        raise InvalidConfigError("freeze_S requires enable_S")
    if flags.freeze_F and not flags.enable_F:
        raise InvalidConfigError("freeze_F requires enable_F")


def validate_implemented_capabilities(flags: FeatureFlags) -> None:
    """Refuse capability flags whose modules are not yet implemented."""
    enabled_unimplemented = [
        name for name in UNIMPLEMENTED_ENABLE_FLAGS if bool(getattr(flags, name))
    ]
    if enabled_unimplemented:
        raise ModuleNotActivatedError(
            "capability flag(s) ON but not implemented in F01 (no silent no-op): "
            + ", ".join(enabled_unimplemented)
        )


def validate_flags(flags: FeatureFlags) -> None:
    """Fail closed on illegal combinations, then on unimplemented enables."""
    validate_flag_consistency(flags)
    validate_implemented_capabilities(flags)


def parse_flags(raw: dict[str, Any]) -> FeatureFlags:
    _reject_unknown(raw, frozenset(FEATURE_FLAG_NAMES), where="flags")
    kwargs = {name: _require_bool(raw.get(name, False), name) for name in FEATURE_FLAG_NAMES}
    flags = FeatureFlags(**kwargs)
    validate_flags(flags)
    return flags


def _parse_backbone(raw: dict[str, Any]) -> BackboneSpec:
    _reject_unknown(raw, ALLOWED_BACKBONE_KEYS, where="backbone")
    kind = _require_str(raw.get("kind", "tiny_gpt2"), "backbone.kind")
    if kind != "tiny_gpt2":
        raise InvalidConfigError(f"F01 chassis backbone.kind must be 'tiny_gpt2', got {kind!r}")
    frozen = _require_bool(raw.get("frozen", True), "backbone.frozen")
    if not frozen:
        raise InvalidConfigError("backbone.frozen must be true in v1")
    use_cache = _require_bool(raw.get("scientific_use_cache", False), "scientific_use_cache")
    if use_cache:
        raise InvalidConfigError("scientific_use_cache must be false")
    return BackboneSpec(
        kind=kind,
        n_layer=_require_int(raw.get("n_layer", 1), "backbone.n_layer"),
        n_head=_require_int(raw.get("n_head", 2), "backbone.n_head"),
        n_embd=_require_int(raw.get("n_embd", 16), "backbone.n_embd"),
        vocab_size=_require_int(raw.get("vocab_size", 64), "backbone.vocab_size"),
        n_positions=_require_int(raw.get("n_positions", 32), "backbone.n_positions"),
        n_inner=_require_int(raw.get("n_inner", 32), "backbone.n_inner"),
        frozen=frozen,
        scientific_use_cache=use_cache,
        seed=int(raw.get("seed", 0)),
        model_id=_require_str(raw.get("model_id", "tiny-gpt2-chassis"), "backbone.model_id"),
        revision=_require_str(raw.get("revision", "local-untrained"), "backbone.revision"),
        dtype=_require_str(raw.get("dtype", "float32"), "backbone.dtype"),
        device=_require_str(raw.get("device", "cpu"), "backbone.device"),
    )


def load_chassis_config(path: Path) -> ChassisConfig:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    _reject_unknown(loaded, ALLOWED_TOP_LEVEL_KEYS, where="chassis")
    schema_version = _require_str(loaded.get("schema_version", SCHEMA_VERSION), "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise InvalidConfigError(f"unsupported schema_version {schema_version!r}")

    backbone_raw = loaded.get("backbone", {})
    episodic_raw = loaded.get("episodic", {})
    context_raw = loaded.get("context", {})
    fast_raw = loaded.get("fast_plastic", {})
    controller_raw = loaded.get("controller", {})
    flags_raw = loaded.get("flags", {})
    tol_raw = loaded.get("restore_tolerance", {})
    archive_raw = loaded.get("external_archive", {})
    if not isinstance(backbone_raw, dict):
        raise InvalidConfigError("backbone must be a mapping")
    if not isinstance(episodic_raw, dict):
        raise InvalidConfigError("episodic must be a mapping")
    if not isinstance(context_raw, dict):
        raise InvalidConfigError("context must be a mapping")
    if not isinstance(fast_raw, dict):
        raise InvalidConfigError("fast_plastic must be a mapping")
    if not isinstance(controller_raw, dict):
        raise InvalidConfigError("controller must be a mapping")
    if not isinstance(flags_raw, dict):
        raise InvalidConfigError("flags must be a mapping")
    if not isinstance(tol_raw, dict):
        raise InvalidConfigError("restore_tolerance must be a mapping")
    if not isinstance(archive_raw, dict):
        raise InvalidConfigError("external_archive must be a mapping")

    _reject_unknown(episodic_raw, ALLOWED_EPISODIC_KEYS, where="episodic")
    _reject_unknown(context_raw, ALLOWED_CONTEXT_KEYS, where="context")
    _reject_unknown(fast_raw, ALLOWED_FAST_PLASTIC_KEYS, where="fast_plastic")
    _reject_unknown(controller_raw, ALLOWED_CONTROLLER_KEYS, where="controller")
    _reject_unknown(tol_raw, ALLOWED_TOLERANCE_KEYS, where="restore_tolerance")
    _reject_unknown(archive_raw, ALLOWED_ARCHIVE_KEYS, where="external_archive")

    archive_enabled = _require_bool(archive_raw.get("enabled", False), "external_archive.enabled")
    if archive_enabled:
        raise InvalidConfigError("external archive is a stub and must remain disabled for F01")

    return ChassisConfig(
        schema_version=schema_version,
        track=_require_str(loaded.get("track", "resa-full"), "track"),
        work_package=_require_str(loaded.get("work_package", "F01"), "work_package"),
        backbone=_parse_backbone(backbone_raw),
        episodic=EpisodicSpec(
            n_slots=_require_int(episodic_raw.get("n_slots", 32), "episodic.n_slots"),
            key_dim=_require_int(episodic_raw.get("key_dim", 64), "episodic.key_dim"),
            value_dim=_require_int(episodic_raw.get("value_dim", 128), "episodic.value_dim"),
            dtype=_require_str(episodic_raw.get("dtype", "float32"), "episodic.dtype"),
        ),
        context=ContextSpec(
            hidden_dim=_require_int(context_raw.get("hidden_dim", 32), "context.hidden_dim"),
            dtype=_require_str(context_raw.get("dtype", "float32"), "context.dtype"),
        ),
        fast_plastic=FastPlasticSpec(
            n_layers=_require_int(fast_raw.get("n_layers", 1), "fast_plastic.n_layers"),
            rank=_require_int(fast_raw.get("rank", 8), "fast_plastic.rank"),
            hidden_dim=_require_int(fast_raw.get("hidden_dim", 16), "fast_plastic.hidden_dim"),
            dtype=_require_str(fast_raw.get("dtype", "float32"), "fast_plastic.dtype"),
        ),
        controller=ControllerSpec(
            hidden_dim=_require_int(controller_raw.get("hidden_dim", 16), "controller.hidden_dim"),
            dtype=_require_str(controller_raw.get("dtype", "float32"), "controller.dtype"),
        ),
        flags=parse_flags(flags_raw),
        restore_tolerance=RestoreTolerance(
            logits_max_abs=_require_float(tol_raw.get("logits_max_abs", 1.0e-5), "logits_max_abs"),
            logits_rtol=_require_float(tol_raw.get("logits_rtol", 0.0), "logits_rtol"),
            state_bytes_must_match=_require_bool(
                tol_raw.get("state_bytes_must_match", True), "state_bytes_must_match"
            ),
        ),
        external_archive_enabled=archive_enabled,
    )


def default_chassis_config_path() -> Path:
    from pom_resa_full.paths import repo_root

    return repo_root() / "configs" / "resa_full" / "chassis.yaml"
