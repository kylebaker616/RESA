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
# these would silently no-op; refuse instead. F03 activates E + always-write.
# F04 activates Cpsi (learned boundary consolidator). F05 activates S.
# F06 activates the stateless trust/NULL gate. F07 activates retention.
# F08 activates F. Four-way E+F joint arbitration remains unimplemented because
# F is not earned; F09 implements NONE/E source arbitration without this flag.
UNIMPLEMENTED_ENABLE_FLAGS: tuple[str, ...] = ("enable_joint_arbitration",)

READER_INTERFACE_NAMES: tuple[str, ...] = (
    "noop",
    "gated_residual",
    "cross_attention",
    "kv_prefix",
)

ADDRESS_MODE_NAMES: tuple[str, ...] = (
    "raw_dot_softmax",
    "cosine_softmax_v1",
    "cosine_top1_v1",
)

REPAIR_ADDRESS_CANDIDATES: tuple[str, ...] = (
    "cosine_softmax_v1",
    "cosine_top1_v1",
)

INJECTION_CANDIDATES: tuple[str, ...] = (
    "gated_residual",
    "cross_attention",
    "kv_prefix",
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
        "reader",
        "oracle",
        "thresholds",
        "geometry",
        "writer",
        "training",
        "curriculum",
        "comparator",
        "direct_eopt",
        "consolidator",
        "f03_checkpoint",
        "e01_checkpoint",
        "f04_checkpoint",
        "c01_checkpoint",
        "s01_checkpoint",
        "s_operator",
        "context_curriculum",
        "f05_checkpoint",
        "governance_operator",
        "governance_curriculum",
        "handoff",
        "f06_fallback_checkpoint",
        "f08_fallback_checkpoint",
        "retention_operator",
        "retention_curriculum",
        "f_operator",
        "f_curriculum",
        "joint_training",
    }
)

PHASE_E_EXTRA_KEYS = frozenset({"writer", "training", "curriculum", "comparator", "direct_eopt"})
PHASE_C_EXTRA_KEYS = PHASE_E_EXTRA_KEYS | frozenset(
    {"consolidator", "f03_checkpoint", "e01_checkpoint"}
)
PHASE_S_EXTRA_KEYS = PHASE_C_EXTRA_KEYS | frozenset(
    {"f04_checkpoint", "c01_checkpoint", "s01_checkpoint", "s_operator", "context_curriculum"}
)
PHASE_G_EXTRA_KEYS = PHASE_S_EXTRA_KEYS | frozenset(
    {
        "f05_checkpoint",
        "governance_operator",
        "governance_curriculum",
        "handoff",
        "f06_fallback_checkpoint",
    }
)

CHASSIS_ONLY_TOP_LEVEL_KEYS = (
    ALLOWED_TOP_LEVEL_KEYS
    - {
        "reader",
        "oracle",
        "thresholds",
        "geometry",
    }
    - PHASE_C_EXTRA_KEYS
)

FROZEN_READER_TOP_LEVEL_KEYS = ALLOWED_TOP_LEVEL_KEYS - PHASE_C_EXTRA_KEYS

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
ALLOWED_READER_KEYS = frozenset(
    {
        "selected_interface",
        "candidates",
        "injection_layer",
        "gating",
        "gate",
        "softmax_temperature",
        "n_heads",
        "trainable_parameter_count",
        "p_sep_enabled",
        "geometry_failure_authorized",
        "interface",
        "address_mode",
        "selected_address_mode",
        "l2_eps",
    }
)
ALLOWED_ORACLE_KEYS = frozenset(
    {
        "partition",
        "n_bindings",
        "seed",
        "cue_token_start",
        "answer_token_start",
        "value_scale",
        "key_from",
        "value_from",
        "payload_rule",
    }
)
ALLOWED_THRESHOLD_KEYS = frozenset(
    {
        "o1_require_argmax",
        "o1_min_logprob_lift",
        "o2_min_diagonal_accuracy",
        "o2_min_logprob_margin",
        "slot_swap_target_must_change",
        "slot_swap_unrelated_argmax_must_hold",
        "slot_swap_unrelated_max_logprob_abs_delta",
        "control_max_accuracy",
        "restore_logits_max_abs",
        "revision_min_accuracy",
        "revision_min_lift_vs_raw",
        "lesion_min_drop",
        "f03_regression_min_accuracy",
        "unrelated_max_drop",
        "revision_metric_variants",
        "squal_readout_min_accuracy",
        "squal_donor_min_accuracy",
        "squal_sham_max_accuracy",
        "s_geometry_max_mean_cosine",
        "s_geometry_min_effective_rank",
        "s_e_duplicate_max_drop",
        "ordinary_min_accuracy",
        "trap_min_suppress",
        "composite_min_lift",
        "null_use_rate_min",
        "null_use_rate_max",
        "ordinary_use_rate_min",
        "suppress_use_rate_max",
        "ordinary_max_drop_vs_always_on",
        "composite_weights",
        "pressure_min_utility",
        "learned_min_lift_vs_best_simple",
        "no_pressure_min_accuracy",
        "max_identity_abs_corr",
        "max_occupied_over_capacity",
        "f_restore_max_abs",
        "f_update_restore_max_abs",
        "f_min_state_only_lift",
        "f_complementary_min_lift_vs_e",
        "f_donor_min_accuracy",
        "f_null_max_accuracy",
        "f_sham_max_accuracy",
    }
)
ALLOWED_GEOMETRY_KEYS = frozenset(
    {
        "tap",
        "paraphrase_mode",
        "max_mean_cosine_distinct",
        "min_paraphrase_minus_distinct",
        "projection_search_budget",
    }
)
ALLOWED_WRITER_KEYS = frozenset(
    {
        "kind",
        "top_k",
        "key_from",
        "value_from",
        "value_scale",
        "router",
        "collapse_min_unique_frac",
    }
)
ALLOWED_TRAINING_KEYS = frozenset(
    {
        "seed",
        "lr",
        "episodes_per_load",
        "aux_entropy_weight",
        "device_override",
        "cpsi_lr",
        "freeze_router",
        "gate_aux_weight",
        "s_lr",
        "n_epochs",
        "r_lr",
        "admission_lr",
    }
)
ALLOWED_CURRICULUM_KEYS = frozenset(
    {
        "n_bindings",
        "include_distractors",
        "include_partial_cues",
        "include_delayed_probes",
        "include_similar_key",
        "n_distractors",
        "delay_steps",
        "cue_token_start",
        "answer_token_start",
        "holdout_cue_token_start",
        "holdout_answer_token_start",
        "include_revision",
        "include_conflict",
        "include_exception",
        "include_delayed_correction",
        "include_partial_cue_update",
        "revision_n_bindings",
        "n_unrelated",
        "correction_answer_offset",
    }
)
ALLOWED_S_OPERATOR_KEYS = frozenset(
    {
        "kind",
        "n_contexts",
        "erase_init_bias",
        "write_init_bias",
    }
)
ALLOWED_F_OPERATOR_KEYS = frozenset(
    {
        "kind",
        "eta",
        "momentum_beta",
        "nesterov",
        "acc_mix",
        "lr_decay",
        "value_scale",
        "projection_seed",
        "l2_eps",
    }
)
ALLOWED_F_CURRICULUM_KEYS = frozenset(
    {
        "n_oneshot",
        "oneshot_loads",
        "n_diffuse",
        "diffuse_len",
        "n_reuse_bindings",
        "n_reuse_queries",
        "n_donor",
        "cue_token_start",
        "answer_token_start",
        "holdout_cue_token_start",
        "holdout_answer_token_start",
        "filler_token_start",
        "holdout_filler_token_start",
    }
)
F_OPERATOR_KIND = "mone_delta_v1"
ALLOWED_GOVERNANCE_OPERATOR_KEYS = frozenset(
    {
        "kind",
        "hidden_dim",
        "l2_eps",
        "content_hidden_dim",
        "context_hidden_dim",
    }
)
ALLOWED_JOINT_TRAINING_KEYS = frozenset(
    {
        "stages",
        "stage1_epochs",
        "stage2_epochs",
        "stage3_epochs",
        "stage1_lr",
        "stage2_lr",
        "stage3_lr",
        "stage2_min_dev_lift",
        "stage3_min_dev_lift",
        "allowed_sources",
        "excluded_sources",
        "s_as",
        "s_to_e_addressing",
        "entropy_weight",
        "decision_threshold",
    }
)
ALLOWED_GOVERNANCE_CURRICULUM_KEYS = frozenset(
    {
        "n_per_variant",
        "holdout_per_variant",
        "cue_token_start",
        "answer_token_start",
        "holdout_cue_token_start",
        "holdout_answer_token_start",
        "irrelevant_cue_token_start",
        "holdout_irrelevant_cue_token_start",
        "stale_strength",
        "n_tokens_per_schema",
        "schema_a_marker",
        "schema_b_marker",
        "schema_a_token_start",
        "schema_b_token_start",
        "holdout_schema_a_token_start",
        "holdout_schema_b_token_start",
    }
)
ALLOWED_HANDOFF_KEYS = frozenset(
    {
        "kind",
        "selected_policy",
        "r_earned",
        "r_active",
    }
)
ALLOWED_F08_HANDOFF_KEYS = ALLOWED_HANDOFF_KEYS | frozenset(
    {
        "selected_capacity_policy",
        "f_earned",
        "f_active",
        "learned_admission_earned",
    }
)
ALLOWED_RETENTION_OPERATOR_KEYS = frozenset(
    {
        "kind",
        "capacity_slots",
        "hidden_dim",
        "p_admit",
        "l2_eps",
    }
)
ALLOWED_RETENTION_CURRICULUM_KEYS = frozenset(
    {
        "n_dev",
        "n_holdout",
        "n_noise",
        "delay_steps",
        "cue_token_start",
        "answer_token_start",
        "holdout_cue_token_start",
        "holdout_answer_token_start",
        "noise_cue_token_start",
        "holdout_noise_cue_token_start",
        "correction_answer_offset",
    }
)
ALLOWED_CONTEXT_CURRICULUM_KEYS = frozenset(
    {
        "n_schemas",
        "history_len",
        "n_tokens_per_schema",
        "episodes_per_schema",
        "holdout_per_schema",
        "schema_a_marker",
        "schema_b_marker",
        "schema_a_token_start",
        "schema_b_token_start",
        "holdout_schema_a_token_start",
        "holdout_schema_b_token_start",
        "ambiguous_probe_token",
        "distractor_token_start",
        "n_distractors",
        "delay_steps",
    }
)
ALLOWED_COMPARATOR_KEYS = frozenset({"kind"})
ALLOWED_CONSOLIDATOR_KEYS = frozenset(
    {
        "kind",
        "init",
        "match_scale",
        "match_bias",
        "residual_scale",
        "gate_threshold",
        "allow_global_rewrite",
        "research_provenance",
        "max_touched",
        "match_min_cosine",
    }
)
CONSOLIDATOR_KIND_LEARNED = "learned_boundary"
CONSOLIDATOR_KIND_RAW = "fixed_raw_commit"
CONSOLIDATOR_KIND_DETERMINISTIC = "deterministic_threshold"
CONSOLIDATOR_INIT_NEAR_RAW = "near_raw_commit"
ALLOWED_DIRECT_EOPT_KEYS = frozenset({"enabled", "steps", "lr"})
WRITER_KIND_SPARSE = "sparse_routed_kv"
WRITER_KIND_GMEM = "gmem_matched"
ROUTER_INDEPENDENT_TOPK = "independent_slot_scores"
ROUTER_FIRST_EMPTY = "first_empty"
KEY_FROM_CUE_LAST_HIDDEN = "cue_last_hidden"
VALUE_FROM_UNIT_UNEMBED = "unit_unembed"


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


def _parse_str_tuple(raw: Any, *, where: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(x, str) and x for x in raw):
        raise InvalidConfigError(f"{where} must be a list of non-empty strings")
    values = tuple(str(x) for x in raw)
    if not values:
        raise InvalidConfigError(f"{where} must be non-empty")
    return values


def _parse_int_tuple(raw: Any, *, where: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not all(
        isinstance(x, int) and not isinstance(x, bool) for x in raw
    ):
        raise InvalidConfigError(f"{where} must be a list of ints")
    values = tuple(int(x) for x in raw)
    if not values:
        raise InvalidConfigError(f"{where} must be non-empty")
    for n in values:
        if n < 1:
            raise InvalidConfigError(f"{where} entries must be >= 1")
    return values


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
class ReaderSpec:
    """Frozen-decoder read/injection interface (F02). Default is explicit no-op."""

    interface: str = "noop"
    selected_interface: str | None = None
    candidates: tuple[str, ...] = ("gated_residual", "cross_attention", "kv_prefix")
    injection_layer: int = -1
    gating: str = "fixed_one"
    gate: float = 1.0
    softmax_temperature: float = 0.1
    n_heads: int = 2
    trainable_parameter_count: int = 0
    p_sep_enabled: bool = False
    geometry_failure_authorized: bool = False
    address_mode: str = "raw_dot_softmax"
    selected_address_mode: str | None = None
    l2_eps: float = 1.0e-12


@dataclass(frozen=True)
class OracleSpec:
    partition: str = "dev"
    n_bindings: int = 8
    seed: int = 0
    cue_token_start: int = 8
    answer_token_start: int = 24
    value_scale: float = 50.0
    key_from: str = "frozen_last_hidden"
    value_from: str = "unit_unembed"
    payload_rule: str = ""


@dataclass(frozen=True)
class ThresholdSpec:
    o1_require_argmax: bool = True
    o1_min_logprob_lift: float = 0.25
    o2_min_diagonal_accuracy: float = 1.0
    o2_min_logprob_margin: float = 0.0
    slot_swap_target_must_change: bool = True
    slot_swap_unrelated_argmax_must_hold: bool = True
    slot_swap_unrelated_max_logprob_abs_delta: float = 2.0
    control_max_accuracy: float = 0.375
    restore_logits_max_abs: float = 1.0e-5
    revision_min_accuracy: float = 0.75
    revision_min_lift_vs_raw: float = 0.25
    lesion_min_drop: float = 0.25
    f03_regression_min_accuracy: float = 0.95
    unrelated_max_drop: float = 0.05
    revision_metric_variants: tuple[str, ...] = (
        "revision",
        "conflict",
        "delayed_correction",
        "partial_cue_update",
    )
    squal_readout_min_accuracy: float = 0.875
    squal_donor_min_accuracy: float = 0.875
    squal_sham_max_accuracy: float = 0.625
    s_geometry_max_mean_cosine: float = 0.99
    s_geometry_min_effective_rank: float = 1.5
    s_e_duplicate_max_drop: float = 0.05
    ordinary_min_accuracy: float = 0.75
    trap_min_suppress: float = 0.75
    composite_min_lift: float = 0.05
    null_use_rate_min: float = 0.15
    null_use_rate_max: float = 0.85
    ordinary_use_rate_min: float = 0.70
    suppress_use_rate_max: float = 0.30
    ordinary_max_drop_vs_always_on: float = 0.10
    composite_weights: tuple[str, ...] = (
        "ordinary:0.4",
        "trap:0.15",
        "irrelevant:0.15",
        "stale:0.15",
        "conflict:0.15",
    )
    pressure_min_utility: float = 0.25
    learned_min_lift_vs_best_simple: float = 0.05
    no_pressure_min_accuracy: float = 0.95
    max_identity_abs_corr: float = 0.95
    max_occupied_over_capacity: int = 0
    f_restore_max_abs: float = 1.0e-4
    f_update_restore_max_abs: float = 1.0e-5
    f_min_state_only_lift: float = 0.25
    f_complementary_min_lift_vs_e: float = 0.05
    f_donor_min_accuracy: float = 0.75
    f_null_max_accuracy: float = 0.375
    f_sham_max_accuracy: float = 0.625


@dataclass(frozen=True)
class GeometrySpec:
    tap: str = "last_hidden"
    paraphrase_mode: str = "repeat_token"
    max_mean_cosine_distinct: float = 0.85
    min_paraphrase_minus_distinct: float = 0.05
    projection_search_budget: int = 0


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
    reader: ReaderSpec = ReaderSpec()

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
            "reader": {
                **{k: v for k, v in self.reader.__dict__.items() if k != "candidates"},
                "candidates": list(self.reader.candidates),
            },
        }


@dataclass(frozen=True)
class WriterSpec:
    kind: str = WRITER_KIND_SPARSE
    top_k: int = 1
    key_from: str = KEY_FROM_CUE_LAST_HIDDEN
    value_from: str = VALUE_FROM_UNIT_UNEMBED
    value_scale: float = 50.0
    router: str = ROUTER_INDEPENDENT_TOPK
    collapse_min_unique_frac: float = 0.25


@dataclass(frozen=True)
class TrainingSpec:
    seed: int = 0
    lr: float = 1.0e-3
    episodes_per_load: int = 4
    aux_entropy_weight: float = 0.05
    device_override: str | None = None
    cpsi_lr: float = 1.0e-3
    freeze_router: bool = True
    gate_aux_weight: float = 1.0
    s_lr: float = 1.0e-2
    n_epochs: int = 1
    r_lr: float = 1.0e-2
    admission_lr: float = 1.0e-2


@dataclass(frozen=True)
class CurriculumSpec:
    n_bindings: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    include_distractors: bool = True
    include_partial_cues: bool = True
    include_delayed_probes: bool = True
    include_similar_key: bool = True
    n_distractors: int = 2
    delay_steps: int = 2
    cue_token_start: int = 1000
    answer_token_start: int = 3000
    holdout_cue_token_start: int = 5000
    holdout_answer_token_start: int = 7000
    include_revision: bool = False
    include_conflict: bool = False
    include_exception: bool = False
    include_delayed_correction: bool = False
    include_partial_cue_update: bool = False
    revision_n_bindings: tuple[int, ...] = (1, 2, 4, 8)
    n_unrelated: int = 1
    correction_answer_offset: int = 16


@dataclass(frozen=True)
class ComparatorSpec:
    kind: str = WRITER_KIND_GMEM


@dataclass(frozen=True)
class DirectEOptSpec:
    enabled: bool = False
    steps: int = 50
    lr: float = 0.05


@dataclass(frozen=True)
class ConsolidatorSpec:
    kind: str = CONSOLIDATOR_KIND_LEARNED
    init: str = CONSOLIDATOR_INIT_NEAR_RAW
    match_scale: float = 400.0
    match_bias: float = -398.0
    residual_scale: float = 0.0
    gate_threshold: float = 0.5
    allow_global_rewrite: bool = False
    research_provenance: bool = True
    max_touched: int = 1
    match_min_cosine: float = 0.9995


@dataclass(frozen=True)
class FrozenReaderConfig:
    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec


@dataclass(frozen=True)
class PhaseEConfig:
    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec


@dataclass(frozen=True)
class PhaseCConfig:
    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec
    consolidator: ConsolidatorSpec
    f03_checkpoint: str


@dataclass(frozen=True)
class SOperatorSpec:
    kind: str = "gdn2"
    n_contexts: int = 2
    erase_init_bias: float = 2.0
    write_init_bias: float = 0.0


@dataclass(frozen=True)
class ContextCurriculumSpec:
    n_schemas: int = 2
    history_len: int = 2
    n_tokens_per_schema: int = 8
    episodes_per_schema: int = 8
    holdout_per_schema: int = 8
    schema_a_marker: int = 11000
    schema_b_marker: int = 11100
    schema_a_token_start: int = 11001
    schema_b_token_start: int = 11101
    holdout_schema_a_token_start: int = 12001
    holdout_schema_b_token_start: int = 12101
    ambiguous_probe_token: int = 13000
    distractor_token_start: int = 14000
    n_distractors: int = 2
    delay_steps: int = 1


@dataclass(frozen=True)
class PhaseSConfig:
    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec
    consolidator: ConsolidatorSpec
    f04_checkpoint: str
    s_operator: SOperatorSpec
    context_curriculum: ContextCurriculumSpec


@dataclass(frozen=True)
class GovernanceOperatorSpec:
    kind: str = "stateless_trust_v1"
    hidden_dim: int = 32
    l2_eps: float = 1.0e-12
    content_hidden_dim: int = 16
    context_hidden_dim: int = 16


@dataclass(frozen=True)
class JointTrainingSpec:
    """Registered F09 staged-unfreezing recipe. Written before holdout inspection."""

    stages: tuple[str, ...] = ("controller_only", "sidecar_projections", "limited_joint")
    stage1_epochs: int = 12
    stage2_epochs: int = 6
    stage3_epochs: int = 4
    stage1_lr: float = 0.01
    stage2_lr: float = 0.003
    stage3_lr: float = 0.001
    stage2_min_dev_lift: float = 0.02
    stage3_min_dev_lift: float = 0.02
    allowed_sources: tuple[str, ...] = ("NONE", "E")
    excluded_sources: tuple[str, ...] = ("F", "BOTH")
    s_as: str = "governance_context_feature"
    s_to_e_addressing: bool = False
    entropy_weight: float = 0.01
    decision_threshold: float = 0.5


@dataclass(frozen=True)
class GovernanceCurriculumSpec:
    n_per_variant: int = 8
    holdout_per_variant: int = 8
    cue_token_start: int = 15000
    answer_token_start: int = 19000
    holdout_cue_token_start: int = 17000
    holdout_answer_token_start: int = 21000
    irrelevant_cue_token_start: int = 16000
    holdout_irrelevant_cue_token_start: int = 18000
    stale_strength: float = 0.05
    n_tokens_per_schema: int = 8
    schema_a_marker: int = 11000
    schema_b_marker: int = 11100
    schema_a_token_start: int = 11001
    schema_b_token_start: int = 11101
    holdout_schema_a_token_start: int = 12001
    holdout_schema_b_token_start: int = 12101


@dataclass(frozen=True)
class FallbackHandoffSpec:
    """Registered downstream policy for F06-C01. Not a learned-R earn record."""

    kind: str
    selected_policy: str
    r_earned: bool
    r_active: bool


@dataclass(frozen=True)
class F08FallbackHandoffSpec:
    """Registered F-off release path after F08 qualification failure."""

    kind: str
    selected_policy: str
    selected_capacity_policy: str
    r_earned: bool
    r_active: bool
    f_earned: bool
    f_active: bool
    learned_admission_earned: bool


@dataclass(frozen=True)
class PhaseGConfig:
    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec
    consolidator: ConsolidatorSpec
    f04_checkpoint: str
    f05_checkpoint: str
    s_operator: SOperatorSpec
    context_curriculum: ContextCurriculumSpec
    governance_operator: GovernanceOperatorSpec
    governance_curriculum: GovernanceCurriculumSpec


@dataclass(frozen=True)
class F06FallbackConfig:
    """Downstream always-use-E handoff. Distinct from phase_governance training pin."""

    phase: PhaseGConfig
    handoff: FallbackHandoffSpec
    fallback_checkpoint: str


@dataclass(frozen=True)
class RetentionOperatorSpec:
    kind: str = "fifo"
    capacity_slots: int = 4
    hidden_dim: int = 32
    p_admit: float = 0.5
    l2_eps: float = 1.0e-12


@dataclass(frozen=True)
class RetentionCurriculumSpec:
    n_dev: int = 8
    n_holdout: int = 8
    n_noise: int = 3
    delay_steps: int = 2
    cue_token_start: int = 22000
    answer_token_start: int = 24000
    holdout_cue_token_start: int = 26000
    holdout_answer_token_start: int = 28000
    noise_cue_token_start: int = 23000
    holdout_noise_cue_token_start: int = 27000
    correction_answer_offset: int = 16


@dataclass(frozen=True)
class PhaseRetentionConfig:
    """F07 capacity-pressure pin. Inherits F06 fallback runtime, not learned R."""

    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec
    consolidator: ConsolidatorSpec
    f04_checkpoint: str
    f05_checkpoint: str
    s_operator: SOperatorSpec
    context_curriculum: ContextCurriculumSpec
    governance_operator: GovernanceOperatorSpec
    governance_curriculum: GovernanceCurriculumSpec
    handoff: FallbackHandoffSpec
    f06_fallback_checkpoint: str
    retention_operator: RetentionOperatorSpec
    retention_curriculum: RetentionCurriculumSpec


@dataclass(frozen=True)
class F08FallbackConfig:
    """Downstream F-off handoff. Distinct from phase_f qualification pin."""

    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec
    consolidator: ConsolidatorSpec
    f04_checkpoint: str
    f05_checkpoint: str
    s_operator: SOperatorSpec
    context_curriculum: ContextCurriculumSpec
    governance_operator: GovernanceOperatorSpec
    governance_curriculum: GovernanceCurriculumSpec
    handoff: F08FallbackHandoffSpec
    f06_fallback_checkpoint: str
    f08_fallback_checkpoint: str
    retention_operator: RetentionOperatorSpec
    retention_curriculum: RetentionCurriculumSpec


@dataclass(frozen=True)
class PhaseLifecycleConfig:
    """F08-fallback evaluation pin. F10 lifecycle / F11 causal use the same architecture."""

    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec
    consolidator: ConsolidatorSpec
    f04_checkpoint: str
    f05_checkpoint: str
    s_operator: SOperatorSpec
    context_curriculum: ContextCurriculumSpec
    governance_operator: GovernanceOperatorSpec
    governance_curriculum: GovernanceCurriculumSpec
    handoff: F08FallbackHandoffSpec
    f06_fallback_checkpoint: str
    f08_fallback_checkpoint: str
    retention_operator: RetentionOperatorSpec
    retention_curriculum: RetentionCurriculumSpec


@dataclass(frozen=True)
class PhaseJointConfig:
    """F09 NONE/E source arbitration pin. F remains OFF. Starts from F08 fallback."""

    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    curriculum: CurriculumSpec
    comparator: ComparatorSpec
    direct_eopt: DirectEOptSpec
    consolidator: ConsolidatorSpec
    f04_checkpoint: str
    f05_checkpoint: str
    s_operator: SOperatorSpec
    context_curriculum: ContextCurriculumSpec
    governance_operator: GovernanceOperatorSpec
    governance_curriculum: GovernanceCurriculumSpec
    f06_fallback_checkpoint: str
    f08_fallback_checkpoint: str
    retention_operator: RetentionOperatorSpec
    retention_curriculum: RetentionCurriculumSpec
    joint_training: JointTrainingSpec


@dataclass(frozen=True)
class FOperatorSpec:
    kind: str = F_OPERATOR_KIND
    eta: float = 0.5
    momentum_beta: float = 0.9
    nesterov: float = 0.5
    acc_mix: float = 0.1
    lr_decay: float = 0.05
    value_scale: float = 50.0
    projection_seed: int = 0
    l2_eps: float = 1.0e-12


@dataclass(frozen=True)
class FCurriculumSpec:
    n_oneshot: int = 8
    oneshot_loads: tuple[int, ...] = (1, 4)
    n_diffuse: int = 8
    diffuse_len: int = 48
    n_reuse_bindings: int = 4
    n_reuse_queries: int = 3
    n_donor: int = 8
    cue_token_start: int = 30000
    answer_token_start: int = 32000
    holdout_cue_token_start: int = 34000
    holdout_answer_token_start: int = 36000
    filler_token_start: int = 31000
    holdout_filler_token_start: int = 35000


@dataclass(frozen=True)
class PhaseFConfig:
    """F08 F-only qualification pin. E/S/R remain on the F07/F06 release path."""

    chassis: ChassisConfig
    oracle: OracleSpec
    thresholds: ThresholdSpec
    geometry: GeometrySpec
    writer: WriterSpec
    training: TrainingSpec
    f_operator: FOperatorSpec
    f_curriculum: FCurriculumSpec
    f04_checkpoint: str
    f06_fallback_checkpoint: str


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
    if flags.enable_E and flags.enable_F and not flags.enable_joint_arbitration:
        raise InvalidConfigError(
            "enable_E and enable_F together require enable_joint_arbitration (F09)"
        )
    if flags.freeze_E_writes and not flags.enable_E:
        raise InvalidConfigError("freeze_E_writes requires enable_E")
    if flags.freeze_S and not flags.enable_S:
        raise InvalidConfigError("freeze_S requires enable_S")
    if flags.freeze_F and not flags.enable_F:
        raise InvalidConfigError("freeze_F requires enable_F")
    if flags.enable_E and not flags.enable_admission:
        raise InvalidConfigError(
            "enable_E requires enable_admission (F03 always-write; learned admission is F07)"
        )


def validate_reader_spec(reader: ReaderSpec) -> None:
    """Fail closed on illegal reader / P_sep combinations."""
    iface = reader.interface
    if iface not in READER_INTERFACE_NAMES:
        raise InvalidConfigError(f"unknown reader.interface {iface!r}")
    if reader.selected_interface is not None and reader.selected_interface not in {
        *READER_INTERFACE_NAMES,
        "gated_residual",
        "cross_attention",
        "kv_prefix",
    }:
        raise InvalidConfigError(f"unknown selected_interface {reader.selected_interface!r}")
    if reader.address_mode not in ADDRESS_MODE_NAMES:
        raise InvalidConfigError(f"unknown reader.address_mode {reader.address_mode!r}")
    if reader.selected_address_mode is not None:
        if reader.selected_address_mode not in ADDRESS_MODE_NAMES:
            raise InvalidConfigError(
                f"unknown selected_address_mode {reader.selected_address_mode!r}"
            )
        if reader.address_mode != reader.selected_address_mode:
            raise InvalidConfigError("selected_address_mode must match address_mode when set")
    if reader.p_sep_enabled and not reader.geometry_failure_authorized:
        raise InvalidConfigError(
            "P_sep may be enabled only after the preregistered KeyGeometry-v1 failure criterion"
        )
    if reader.gate < 0.0:
        raise InvalidConfigError("reader.gate must be >= 0")
    if reader.softmax_temperature <= 0.0:
        raise InvalidConfigError("reader.softmax_temperature must be > 0")
    if reader.l2_eps <= 0.0:
        raise InvalidConfigError("reader.l2_eps must be > 0")
    if reader.gating != "fixed_one":
        raise InvalidConfigError("F02 gating form is sealed as 'fixed_one'")
    if reader.trainable_parameter_count != 0:
        raise InvalidConfigError("F02 candidate interfaces are sealed at 0 trainable parameters")
    authorized = set(INJECTION_CANDIDATES) | set(REPAIR_ADDRESS_CANDIDATES)
    for name in reader.candidates:
        if name not in authorized:
            raise InvalidConfigError(f"unauthorized reader candidate {name!r}")
    repair = [n for n in reader.candidates if n in REPAIR_ADDRESS_CANDIDATES]
    injection = [n for n in reader.candidates if n in INJECTION_CANDIDATES]
    if repair and injection:
        raise InvalidConfigError(
            "reader.candidates cannot mix injection interfaces and repair modes"
        )
    if repair and iface != "gated_residual":
        raise InvalidConfigError(
            "repair address candidates require reader.interface gated_residual"
        )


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
    if kind not in {"tiny_gpt2", "qwen3", "qwen3_8b"}:
        raise InvalidConfigError(
            f"backbone.kind must be 'tiny_gpt2', 'qwen3', or 'qwen3_8b', got {kind!r}"
        )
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


def parse_reader_spec(raw: dict[str, Any]) -> ReaderSpec:
    _reject_unknown(raw, ALLOWED_READER_KEYS, where="reader")
    selected_raw = raw.get("selected_interface", None)
    selected: str | None
    if selected_raw is None or selected_raw == "":
        selected = None
    else:
        selected = _require_str(selected_raw, "reader.selected_interface")
    if raw.get("interface"):
        interface = _require_str(raw.get("interface"), "reader.interface")
    elif selected is not None:
        interface = selected
    else:
        interface = "noop"
    selected_addr_raw = raw.get("selected_address_mode", None)
    selected_addr: str | None
    if selected_addr_raw is None or selected_addr_raw == "":
        selected_addr = None
    else:
        selected_addr = _require_str(selected_addr_raw, "reader.selected_address_mode")
    address_mode_raw = _require_str(
        raw.get("address_mode", "raw_dot_softmax"), "reader.address_mode"
    )
    address_mode = selected_addr if selected_addr is not None else address_mode_raw
    candidates_raw = raw.get("candidates", ["gated_residual", "cross_attention", "kv_prefix"])
    if not isinstance(candidates_raw, list) or not all(isinstance(x, str) for x in candidates_raw):
        raise InvalidConfigError("reader.candidates must be a list of strings")
    candidates = tuple(str(x) for x in candidates_raw)
    reader = ReaderSpec(
        interface=interface,
        selected_interface=selected,
        candidates=candidates,
        injection_layer=int(raw.get("injection_layer", -1)),
        gating=_require_str(raw.get("gating", "fixed_one"), "reader.gating"),
        gate=_require_float(raw.get("gate", 1.0), "reader.gate"),
        softmax_temperature=_require_float(
            raw.get("softmax_temperature", 0.1), "reader.softmax_temperature"
        ),
        n_heads=_require_int(raw.get("n_heads", 2), "reader.n_heads"),
        trainable_parameter_count=int(raw.get("trainable_parameter_count", 0)),
        p_sep_enabled=_require_bool(raw.get("p_sep_enabled", False), "reader.p_sep_enabled"),
        geometry_failure_authorized=_require_bool(
            raw.get("geometry_failure_authorized", False), "reader.geometry_failure_authorized"
        ),
        address_mode=address_mode,
        selected_address_mode=selected_addr,
        l2_eps=_require_float(raw.get("l2_eps", 1.0e-12), "reader.l2_eps", min_value=0.0),
    )
    if reader.interface not in READER_INTERFACE_NAMES:
        raise InvalidConfigError(f"unknown reader.interface {reader.interface!r}")
    validate_reader_spec(reader)
    return reader


def parse_oracle_spec(raw: dict[str, Any]) -> OracleSpec:
    _reject_unknown(raw, ALLOWED_ORACLE_KEYS, where="oracle")
    partition = _require_str(raw.get("partition", "dev"), "oracle.partition")
    if partition != "dev":
        raise InvalidConfigError("oracle fixtures must use the development partition")
    key_from = _require_str(raw.get("key_from", "frozen_last_hidden"), "oracle.key_from")
    value_from = _require_str(raw.get("value_from", "unit_unembed"), "oracle.value_from")
    if key_from != "frozen_last_hidden":
        raise InvalidConfigError("oracle.key_from is sealed as frozen_last_hidden")
    if value_from != "unit_unembed":
        raise InvalidConfigError("oracle.value_from is sealed as unit_unembed")
    return OracleSpec(
        partition=partition,
        n_bindings=_require_int(raw.get("n_bindings", 8), "oracle.n_bindings"),
        seed=int(raw.get("seed", 0)),
        cue_token_start=_require_int(
            raw.get("cue_token_start", 8), "oracle.cue_token_start", min_value=0
        ),
        answer_token_start=_require_int(
            raw.get("answer_token_start", 24), "oracle.answer_token_start", min_value=0
        ),
        value_scale=_require_float(raw.get("value_scale", 50.0), "oracle.value_scale"),
        key_from=key_from,
        value_from=value_from,
        payload_rule=str(raw.get("payload_rule", "")),
    )


def parse_threshold_spec(raw: dict[str, Any]) -> ThresholdSpec:
    _reject_unknown(raw, ALLOWED_THRESHOLD_KEYS, where="thresholds")
    return ThresholdSpec(
        o1_require_argmax=_require_bool(raw.get("o1_require_argmax", True), "o1_require_argmax"),
        o1_min_logprob_lift=_require_float(
            raw.get("o1_min_logprob_lift", 0.25), "o1_min_logprob_lift"
        ),
        o2_min_diagonal_accuracy=_require_float(
            raw.get("o2_min_diagonal_accuracy", 1.0), "o2_min_diagonal_accuracy"
        ),
        o2_min_logprob_margin=_require_float(
            raw.get("o2_min_logprob_margin", 0.0), "o2_min_logprob_margin"
        ),
        slot_swap_target_must_change=_require_bool(
            raw.get("slot_swap_target_must_change", True), "slot_swap_target_must_change"
        ),
        slot_swap_unrelated_argmax_must_hold=_require_bool(
            raw.get("slot_swap_unrelated_argmax_must_hold", True),
            "slot_swap_unrelated_argmax_must_hold",
        ),
        slot_swap_unrelated_max_logprob_abs_delta=_require_float(
            raw.get("slot_swap_unrelated_max_logprob_abs_delta", 2.0),
            "slot_swap_unrelated_max_logprob_abs_delta",
        ),
        control_max_accuracy=_require_float(
            raw.get("control_max_accuracy", 0.375), "control_max_accuracy"
        ),
        restore_logits_max_abs=_require_float(
            raw.get("restore_logits_max_abs", 1.0e-5), "restore_logits_max_abs"
        ),
        revision_min_accuracy=_require_float(
            raw.get("revision_min_accuracy", 0.75), "revision_min_accuracy"
        ),
        revision_min_lift_vs_raw=_require_float(
            raw.get("revision_min_lift_vs_raw", 0.25), "revision_min_lift_vs_raw"
        ),
        lesion_min_drop=_require_float(raw.get("lesion_min_drop", 0.25), "lesion_min_drop"),
        f03_regression_min_accuracy=_require_float(
            raw.get("f03_regression_min_accuracy", 0.95), "f03_regression_min_accuracy"
        ),
        unrelated_max_drop=_require_float(
            raw.get("unrelated_max_drop", 0.05), "unrelated_max_drop"
        ),
        revision_metric_variants=_parse_str_tuple(
            raw.get(
                "revision_metric_variants",
                ["revision", "conflict", "delayed_correction", "partial_cue_update"],
            ),
            where="thresholds.revision_metric_variants",
        ),
        squal_readout_min_accuracy=_require_float(
            raw.get("squal_readout_min_accuracy", 0.875), "squal_readout_min_accuracy"
        ),
        squal_donor_min_accuracy=_require_float(
            raw.get("squal_donor_min_accuracy", 0.875), "squal_donor_min_accuracy"
        ),
        squal_sham_max_accuracy=_require_float(
            raw.get("squal_sham_max_accuracy", 0.625), "squal_sham_max_accuracy"
        ),
        s_geometry_max_mean_cosine=_require_float(
            raw.get("s_geometry_max_mean_cosine", 0.99), "s_geometry_max_mean_cosine"
        ),
        s_geometry_min_effective_rank=_require_float(
            raw.get("s_geometry_min_effective_rank", 1.5), "s_geometry_min_effective_rank"
        ),
        s_e_duplicate_max_drop=_require_float(
            raw.get("s_e_duplicate_max_drop", 0.05), "s_e_duplicate_max_drop"
        ),
        ordinary_min_accuracy=_require_float(
            raw.get("ordinary_min_accuracy", 0.75), "ordinary_min_accuracy"
        ),
        trap_min_suppress=_require_float(raw.get("trap_min_suppress", 0.75), "trap_min_suppress"),
        composite_min_lift=_require_float(
            raw.get("composite_min_lift", 0.05), "composite_min_lift"
        ),
        null_use_rate_min=_require_float(raw.get("null_use_rate_min", 0.15), "null_use_rate_min"),
        null_use_rate_max=_require_float(raw.get("null_use_rate_max", 0.85), "null_use_rate_max"),
        ordinary_use_rate_min=_require_float(
            raw.get("ordinary_use_rate_min", 0.70), "ordinary_use_rate_min"
        ),
        suppress_use_rate_max=_require_float(
            raw.get("suppress_use_rate_max", 0.30), "suppress_use_rate_max"
        ),
        ordinary_max_drop_vs_always_on=_require_float(
            raw.get("ordinary_max_drop_vs_always_on", 0.10),
            "ordinary_max_drop_vs_always_on",
        ),
        composite_weights=_parse_str_tuple(
            raw.get(
                "composite_weights",
                [
                    "ordinary:0.4",
                    "trap:0.15",
                    "irrelevant:0.15",
                    "stale:0.15",
                    "conflict:0.15",
                ],
            ),
            where="thresholds.composite_weights",
        ),
        pressure_min_utility=_require_float(
            raw.get("pressure_min_utility", 0.25), "pressure_min_utility"
        ),
        learned_min_lift_vs_best_simple=_require_float(
            raw.get("learned_min_lift_vs_best_simple", 0.05),
            "learned_min_lift_vs_best_simple",
        ),
        no_pressure_min_accuracy=_require_float(
            raw.get("no_pressure_min_accuracy", 0.95), "no_pressure_min_accuracy"
        ),
        max_identity_abs_corr=_require_float(
            raw.get("max_identity_abs_corr", 0.95), "max_identity_abs_corr"
        ),
        max_occupied_over_capacity=_require_int(
            raw.get("max_occupied_over_capacity", 0),
            "max_occupied_over_capacity",
            min_value=0,
        ),
        f_restore_max_abs=_require_float(raw.get("f_restore_max_abs", 1.0e-4), "f_restore_max_abs"),
        f_update_restore_max_abs=_require_float(
            raw.get("f_update_restore_max_abs", 1.0e-5), "f_update_restore_max_abs"
        ),
        f_min_state_only_lift=_require_float(
            raw.get("f_min_state_only_lift", 0.25), "f_min_state_only_lift"
        ),
        f_complementary_min_lift_vs_e=_require_float(
            raw.get("f_complementary_min_lift_vs_e", 0.05),
            "f_complementary_min_lift_vs_e",
        ),
        f_donor_min_accuracy=_require_float(
            raw.get("f_donor_min_accuracy", 0.75), "f_donor_min_accuracy"
        ),
        f_null_max_accuracy=_require_float(
            raw.get("f_null_max_accuracy", 0.375), "f_null_max_accuracy"
        ),
        f_sham_max_accuracy=_require_float(
            raw.get("f_sham_max_accuracy", 0.625), "f_sham_max_accuracy"
        ),
    )


def parse_geometry_spec(raw: dict[str, Any]) -> GeometrySpec:
    _reject_unknown(raw, ALLOWED_GEOMETRY_KEYS, where="geometry")
    tap = _require_str(raw.get("tap", "last_hidden"), "geometry.tap")
    if tap != "last_hidden":
        raise InvalidConfigError("F02 KeyGeometry tap is sealed as last_hidden")
    mode = _require_str(raw.get("paraphrase_mode", "repeat_token"), "geometry.paraphrase_mode")
    if mode != "repeat_token":
        raise InvalidConfigError("F02 paraphrase_mode is sealed as repeat_token")
    budget = int(raw.get("projection_search_budget", 0))
    if budget != 0:
        raise InvalidConfigError("F02 projection-search budget is sealed at 0")
    return GeometrySpec(
        tap=tap,
        paraphrase_mode=mode,
        max_mean_cosine_distinct=_require_float(
            raw.get("max_mean_cosine_distinct", 0.85), "max_mean_cosine_distinct"
        ),
        min_paraphrase_minus_distinct=_require_float(
            raw.get("min_paraphrase_minus_distinct", 0.05), "min_paraphrase_minus_distinct"
        ),
        projection_search_budget=budget,
    )


def parse_writer_spec(raw: dict[str, Any]) -> WriterSpec:
    _reject_unknown(raw, ALLOWED_WRITER_KEYS, where="writer")
    kind = _require_str(raw.get("kind", WRITER_KIND_SPARSE), "writer.kind")
    if kind not in {WRITER_KIND_SPARSE, WRITER_KIND_GMEM}:
        raise InvalidConfigError(f"unknown writer.kind {kind!r}")
    key_from = _require_str(raw.get("key_from", KEY_FROM_CUE_LAST_HIDDEN), "writer.key_from")
    if key_from != KEY_FROM_CUE_LAST_HIDDEN:
        raise InvalidConfigError("writer.key_from is sealed as cue_last_hidden (matched encoder)")
    value_from = _require_str(raw.get("value_from", VALUE_FROM_UNIT_UNEMBED), "writer.value_from")
    if value_from != VALUE_FROM_UNIT_UNEMBED:
        raise InvalidConfigError("writer.value_from is sealed as unit_unembed")
    router = _require_str(raw.get("router", ROUTER_INDEPENDENT_TOPK), "writer.router")
    if kind == WRITER_KIND_SPARSE and router not in {
        ROUTER_INDEPENDENT_TOPK,
        ROUTER_FIRST_EMPTY,
    }:
        raise InvalidConfigError(
            "sparse writer requires independent_slot_scores or first_empty router"
        )
    return WriterSpec(
        kind=kind,
        top_k=_require_int(raw.get("top_k", 1), "writer.top_k"),
        key_from=key_from,
        value_from=value_from,
        value_scale=_require_float(raw.get("value_scale", 50.0), "writer.value_scale"),
        router=router,
        collapse_min_unique_frac=_require_float(
            raw.get("collapse_min_unique_frac", 0.25), "writer.collapse_min_unique_frac"
        ),
    )


def parse_training_spec(raw: dict[str, Any]) -> TrainingSpec:
    _reject_unknown(raw, ALLOWED_TRAINING_KEYS, where="training")
    override_raw = raw.get("device_override", None)
    override: str | None
    if override_raw is None or override_raw == "":
        override = None
    else:
        override = _require_str(override_raw, "training.device_override")
    return TrainingSpec(
        seed=int(raw.get("seed", 0)),
        lr=_require_float(raw.get("lr", 1.0e-3), "training.lr"),
        episodes_per_load=_require_int(
            raw.get("episodes_per_load", 4), "training.episodes_per_load"
        ),
        aux_entropy_weight=_require_float(
            raw.get("aux_entropy_weight", 0.05), "training.aux_entropy_weight"
        ),
        device_override=override,
        cpsi_lr=_require_float(raw.get("cpsi_lr", 1.0e-3), "training.cpsi_lr"),
        freeze_router=_require_bool(raw.get("freeze_router", True), "training.freeze_router"),
        gate_aux_weight=_require_float(raw.get("gate_aux_weight", 1.0), "training.gate_aux_weight"),
        s_lr=_require_float(raw.get("s_lr", raw.get("lr", 1.0e-2)), "training.s_lr"),
        n_epochs=_require_int(raw.get("n_epochs", 1), "training.n_epochs"),
        r_lr=_require_float(raw.get("r_lr", raw.get("lr", 1.0e-2)), "training.r_lr"),
        admission_lr=_require_float(
            raw.get("admission_lr", raw.get("r_lr", raw.get("lr", 1.0e-2))),
            "training.admission_lr",
        ),
    )


def parse_curriculum_spec(raw: dict[str, Any]) -> CurriculumSpec:
    _reject_unknown(raw, ALLOWED_CURRICULUM_KEYS, where="curriculum")
    loads = _parse_int_tuple(
        raw.get("n_bindings", [1, 2, 4, 8, 16, 32]), where="curriculum.n_bindings"
    )
    return CurriculumSpec(
        n_bindings=loads,
        include_distractors=_require_bool(
            raw.get("include_distractors", True), "curriculum.include_distractors"
        ),
        include_partial_cues=_require_bool(
            raw.get("include_partial_cues", True), "curriculum.include_partial_cues"
        ),
        include_delayed_probes=_require_bool(
            raw.get("include_delayed_probes", True), "curriculum.include_delayed_probes"
        ),
        include_similar_key=_require_bool(
            raw.get("include_similar_key", True), "curriculum.include_similar_key"
        ),
        n_distractors=_require_int(
            raw.get("n_distractors", 2), "curriculum.n_distractors", min_value=0
        ),
        delay_steps=_require_int(raw.get("delay_steps", 2), "curriculum.delay_steps", min_value=0),
        cue_token_start=_require_int(
            raw.get("cue_token_start", 1000), "curriculum.cue_token_start", min_value=0
        ),
        answer_token_start=_require_int(
            raw.get("answer_token_start", 3000), "curriculum.answer_token_start", min_value=0
        ),
        holdout_cue_token_start=_require_int(
            raw.get("holdout_cue_token_start", 5000),
            "curriculum.holdout_cue_token_start",
            min_value=0,
        ),
        holdout_answer_token_start=_require_int(
            raw.get("holdout_answer_token_start", 7000),
            "curriculum.holdout_answer_token_start",
            min_value=0,
        ),
        include_revision=_require_bool(
            raw.get("include_revision", False), "curriculum.include_revision"
        ),
        include_conflict=_require_bool(
            raw.get("include_conflict", False), "curriculum.include_conflict"
        ),
        include_exception=_require_bool(
            raw.get("include_exception", False), "curriculum.include_exception"
        ),
        include_delayed_correction=_require_bool(
            raw.get("include_delayed_correction", False), "curriculum.include_delayed_correction"
        ),
        include_partial_cue_update=_require_bool(
            raw.get("include_partial_cue_update", False), "curriculum.include_partial_cue_update"
        ),
        revision_n_bindings=_parse_int_tuple(
            raw.get("revision_n_bindings", [1, 2, 4, 8]),
            where="curriculum.revision_n_bindings",
        ),
        n_unrelated=_require_int(raw.get("n_unrelated", 1), "curriculum.n_unrelated", min_value=0),
        correction_answer_offset=_require_int(
            raw.get("correction_answer_offset", 16),
            "curriculum.correction_answer_offset",
            min_value=1,
        ),
    )


def parse_comparator_spec(raw: dict[str, Any]) -> ComparatorSpec:
    _reject_unknown(raw, ALLOWED_COMPARATOR_KEYS, where="comparator")
    kind = _require_str(raw.get("kind", WRITER_KIND_GMEM), "comparator.kind")
    if kind != WRITER_KIND_GMEM:
        raise InvalidConfigError("F03 comparator is sealed as gmem_matched")
    return ComparatorSpec(kind=kind)


def parse_direct_eopt_spec(raw: dict[str, Any]) -> DirectEOptSpec:
    _reject_unknown(raw, ALLOWED_DIRECT_EOPT_KEYS, where="direct_eopt")
    return DirectEOptSpec(
        enabled=_require_bool(raw.get("enabled", False), "direct_eopt.enabled"),
        steps=_require_int(raw.get("steps", 50), "direct_eopt.steps"),
        lr=_require_float(raw.get("lr", 0.05), "direct_eopt.lr"),
    )


def parse_consolidator_spec(raw: dict[str, Any]) -> ConsolidatorSpec:
    _reject_unknown(raw, ALLOWED_CONSOLIDATOR_KEYS, where="consolidator")
    kind = _require_str(raw.get("kind", CONSOLIDATOR_KIND_LEARNED), "consolidator.kind")
    if kind not in {
        CONSOLIDATOR_KIND_LEARNED,
        CONSOLIDATOR_KIND_RAW,
        CONSOLIDATOR_KIND_DETERMINISTIC,
    }:
        raise InvalidConfigError(f"unknown consolidator.kind {kind!r}")
    init = _require_str(raw.get("init", CONSOLIDATOR_INIT_NEAR_RAW), "consolidator.init")
    if init != CONSOLIDATOR_INIT_NEAR_RAW:
        raise InvalidConfigError("consolidator.init is sealed as near_raw_commit")
    return ConsolidatorSpec(
        kind=kind,
        init=init,
        match_scale=_require_float(raw.get("match_scale", 400.0), "consolidator.match_scale"),
        match_bias=float(raw.get("match_bias", -398.0)),
        residual_scale=float(raw.get("residual_scale", 0.0)),
        gate_threshold=_require_float(
            raw.get("gate_threshold", 0.5), "consolidator.gate_threshold"
        ),
        allow_global_rewrite=_require_bool(
            raw.get("allow_global_rewrite", False), "consolidator.allow_global_rewrite"
        ),
        research_provenance=_require_bool(
            raw.get("research_provenance", True), "consolidator.research_provenance"
        ),
        max_touched=_require_int(raw.get("max_touched", 1), "consolidator.max_touched"),
        match_min_cosine=_require_float(
            raw.get("match_min_cosine", 0.9995), "consolidator.match_min_cosine"
        ),
    )


def parse_s_operator_spec(raw: dict[str, Any]) -> SOperatorSpec:
    _reject_unknown(raw, ALLOWED_S_OPERATOR_KEYS, where="s_operator")
    kind = _require_str(raw.get("kind", "gdn2"), "s_operator.kind")
    if kind != "gdn2":
        raise InvalidConfigError("F05 s_operator.kind is sealed as gdn2 (Mamba-3 is deferred)")
    n_contexts = _require_int(raw.get("n_contexts", 2), "s_operator.n_contexts")
    if n_contexts != 2:
        raise InvalidConfigError("F05 s_operator.n_contexts is sealed at 2")
    return SOperatorSpec(
        kind=kind,
        n_contexts=n_contexts,
        erase_init_bias=float(raw.get("erase_init_bias", 2.0)),
        write_init_bias=float(raw.get("write_init_bias", 0.0)),
    )


def parse_f_operator_spec(raw: dict[str, Any]) -> FOperatorSpec:
    _reject_unknown(raw, ALLOWED_F_OPERATOR_KEYS, where="f_operator")
    kind = _require_str(raw.get("kind", F_OPERATOR_KIND), "f_operator.kind")
    if kind != F_OPERATOR_KIND:
        raise InvalidConfigError("F08 f_operator.kind is sealed as mone_delta_v1")
    spec = FOperatorSpec(
        kind=kind,
        eta=_require_float(raw.get("eta", 0.5), "f_operator.eta"),
        momentum_beta=_require_float(raw.get("momentum_beta", 0.9), "f_operator.momentum_beta"),
        nesterov=_require_float(raw.get("nesterov", 0.5), "f_operator.nesterov"),
        acc_mix=_require_float(raw.get("acc_mix", 0.1), "f_operator.acc_mix"),
        lr_decay=_require_float(raw.get("lr_decay", 0.05), "f_operator.lr_decay"),
        value_scale=_require_float(raw.get("value_scale", 50.0), "f_operator.value_scale"),
        projection_seed=_require_int(
            raw.get("projection_seed", 0), "f_operator.projection_seed", min_value=0
        ),
        l2_eps=_require_float(raw.get("l2_eps", 1.0e-12), "f_operator.l2_eps"),
    )
    if spec.eta <= 0.0 or spec.value_scale <= 0.0:
        raise InvalidConfigError("f_operator eta and value_scale must be > 0")
    if spec.l2_eps <= 0.0:
        raise InvalidConfigError("f_operator.l2_eps must be > 0")
    return spec


def parse_f_curriculum_spec(raw: dict[str, Any]) -> FCurriculumSpec:
    _reject_unknown(raw, ALLOWED_F_CURRICULUM_KEYS, where="f_curriculum")
    loads_raw = raw.get("oneshot_loads", [1, 4])
    if not isinstance(loads_raw, list) or not loads_raw:
        raise InvalidConfigError("f_curriculum.oneshot_loads must be a non-empty list")
    loads = tuple(int(x) for x in loads_raw)
    spec = FCurriculumSpec(
        n_oneshot=_require_int(raw.get("n_oneshot", 8), "f_curriculum.n_oneshot"),
        oneshot_loads=loads,
        n_diffuse=_require_int(raw.get("n_diffuse", 8), "f_curriculum.n_diffuse"),
        diffuse_len=_require_int(raw.get("diffuse_len", 48), "f_curriculum.diffuse_len"),
        n_reuse_bindings=_require_int(
            raw.get("n_reuse_bindings", 4), "f_curriculum.n_reuse_bindings"
        ),
        n_reuse_queries=_require_int(raw.get("n_reuse_queries", 3), "f_curriculum.n_reuse_queries"),
        n_donor=_require_int(raw.get("n_donor", 8), "f_curriculum.n_donor"),
        cue_token_start=_require_int(
            raw.get("cue_token_start", 30000), "f_curriculum.cue_token_start", min_value=0
        ),
        answer_token_start=_require_int(
            raw.get("answer_token_start", 32000), "f_curriculum.answer_token_start", min_value=0
        ),
        holdout_cue_token_start=_require_int(
            raw.get("holdout_cue_token_start", 34000),
            "f_curriculum.holdout_cue_token_start",
            min_value=0,
        ),
        holdout_answer_token_start=_require_int(
            raw.get("holdout_answer_token_start", 36000),
            "f_curriculum.holdout_answer_token_start",
            min_value=0,
        ),
        filler_token_start=_require_int(
            raw.get("filler_token_start", 31000), "f_curriculum.filler_token_start", min_value=0
        ),
        holdout_filler_token_start=_require_int(
            raw.get("holdout_filler_token_start", 35000),
            "f_curriculum.holdout_filler_token_start",
            min_value=0,
        ),
    )
    if spec.diffuse_len < 2:
        raise InvalidConfigError("f_curriculum.diffuse_len must be >= 2")
    return spec


def parse_context_curriculum_spec(raw: dict[str, Any]) -> ContextCurriculumSpec:
    _reject_unknown(raw, ALLOWED_CONTEXT_CURRICULUM_KEYS, where="context_curriculum")
    n_schemas = _require_int(raw.get("n_schemas", 2), "context_curriculum.n_schemas")
    if n_schemas != 2:
        raise InvalidConfigError("F05 context_curriculum.n_schemas is sealed at 2")
    return ContextCurriculumSpec(
        n_schemas=n_schemas,
        history_len=_require_int(raw.get("history_len", 2), "context_curriculum.history_len"),
        n_tokens_per_schema=_require_int(
            raw.get("n_tokens_per_schema", 8), "context_curriculum.n_tokens_per_schema"
        ),
        episodes_per_schema=_require_int(
            raw.get("episodes_per_schema", 8), "context_curriculum.episodes_per_schema"
        ),
        holdout_per_schema=_require_int(
            raw.get("holdout_per_schema", 8), "context_curriculum.holdout_per_schema"
        ),
        schema_a_marker=_require_int(
            raw.get("schema_a_marker", 11000), "context_curriculum.schema_a_marker", min_value=0
        ),
        schema_b_marker=_require_int(
            raw.get("schema_b_marker", 11100), "context_curriculum.schema_b_marker", min_value=0
        ),
        schema_a_token_start=_require_int(
            raw.get("schema_a_token_start", 11001),
            "context_curriculum.schema_a_token_start",
            min_value=0,
        ),
        schema_b_token_start=_require_int(
            raw.get("schema_b_token_start", 11101),
            "context_curriculum.schema_b_token_start",
            min_value=0,
        ),
        holdout_schema_a_token_start=_require_int(
            raw.get("holdout_schema_a_token_start", 12001),
            "context_curriculum.holdout_schema_a_token_start",
            min_value=0,
        ),
        holdout_schema_b_token_start=_require_int(
            raw.get("holdout_schema_b_token_start", 12101),
            "context_curriculum.holdout_schema_b_token_start",
            min_value=0,
        ),
        ambiguous_probe_token=_require_int(
            raw.get("ambiguous_probe_token", 13000),
            "context_curriculum.ambiguous_probe_token",
            min_value=0,
        ),
        distractor_token_start=_require_int(
            raw.get("distractor_token_start", 14000),
            "context_curriculum.distractor_token_start",
            min_value=0,
        ),
        n_distractors=_require_int(
            raw.get("n_distractors", 2), "context_curriculum.n_distractors", min_value=0
        ),
        delay_steps=_require_int(
            raw.get("delay_steps", 1), "context_curriculum.delay_steps", min_value=0
        ),
    )


def parse_governance_operator_spec(raw: dict[str, Any]) -> GovernanceOperatorSpec:
    _reject_unknown(raw, ALLOWED_GOVERNANCE_OPERATOR_KEYS, where="governance_operator")
    kind = _require_str(raw.get("kind", "stateless_trust_v1"), "governance_operator.kind")
    if kind not in {"stateless_trust_v1", "selective_use_v1"}:
        raise InvalidConfigError(f"unknown governance_operator.kind {kind!r}")
    return GovernanceOperatorSpec(
        kind=kind,
        hidden_dim=_require_int(raw.get("hidden_dim", 32), "governance_operator.hidden_dim"),
        l2_eps=_require_float(raw.get("l2_eps", 1.0e-12), "governance_operator.l2_eps"),
        content_hidden_dim=_require_int(
            raw.get("content_hidden_dim", 16), "governance_operator.content_hidden_dim"
        ),
        context_hidden_dim=_require_int(
            raw.get("context_hidden_dim", 16), "governance_operator.context_hidden_dim"
        ),
    )


def parse_joint_training_spec(raw: dict[str, Any]) -> JointTrainingSpec:
    _reject_unknown(raw, ALLOWED_JOINT_TRAINING_KEYS, where="joint_training")
    stages = _parse_str_tuple(
        raw.get("stages", ["controller_only", "sidecar_projections", "limited_joint"]),
        where="joint_training.stages",
    )
    expected = ("controller_only", "sidecar_projections", "limited_joint")
    if stages != expected:
        raise InvalidConfigError(f"joint_training.stages must be {expected}, got {stages}")
    allowed = _parse_str_tuple(
        raw.get("allowed_sources", ["NONE", "E"]), where="joint_training.allowed_sources"
    )
    excluded = _parse_str_tuple(
        raw.get("excluded_sources", ["F", "BOTH"]), where="joint_training.excluded_sources"
    )
    if allowed != ("NONE", "E"):
        raise InvalidConfigError("F09 allowed_sources must be NONE/E because F is not earned")
    if "F" in allowed or "BOTH" in allowed:
        raise InvalidConfigError("F09 must not include F or BOTH in allowed_sources")
    if excluded != ("F", "BOTH"):
        raise InvalidConfigError("F09 excluded_sources must be F/BOTH")
    s_as = _require_str(raw.get("s_as", "governance_context_feature"), "joint_training.s_as")
    if s_as != "governance_context_feature":
        raise InvalidConfigError("F09 s_as is sealed as governance_context_feature")
    addressing = _require_bool(
        raw.get("s_to_e_addressing", False), "joint_training.s_to_e_addressing"
    )
    if addressing:
        raise InvalidConfigError("F09 must not enable S->E addressing")
    return JointTrainingSpec(
        stages=stages,
        stage1_epochs=_require_int(raw.get("stage1_epochs", 12), "joint_training.stage1_epochs"),
        stage2_epochs=_require_int(raw.get("stage2_epochs", 6), "joint_training.stage2_epochs"),
        stage3_epochs=_require_int(raw.get("stage3_epochs", 4), "joint_training.stage3_epochs"),
        stage1_lr=_require_float(raw.get("stage1_lr", 0.01), "joint_training.stage1_lr"),
        stage2_lr=_require_float(raw.get("stage2_lr", 0.003), "joint_training.stage2_lr"),
        stage3_lr=_require_float(raw.get("stage3_lr", 0.001), "joint_training.stage3_lr"),
        stage2_min_dev_lift=_require_float(
            raw.get("stage2_min_dev_lift", 0.02), "joint_training.stage2_min_dev_lift"
        ),
        stage3_min_dev_lift=_require_float(
            raw.get("stage3_min_dev_lift", 0.02), "joint_training.stage3_min_dev_lift"
        ),
        allowed_sources=allowed,
        excluded_sources=excluded,
        s_as=s_as,
        s_to_e_addressing=addressing,
        entropy_weight=_require_float(
            raw.get("entropy_weight", 0.01), "joint_training.entropy_weight"
        ),
        decision_threshold=_require_float(
            raw.get("decision_threshold", 0.5), "joint_training.decision_threshold"
        ),
    )


def parse_governance_curriculum_spec(raw: dict[str, Any]) -> GovernanceCurriculumSpec:
    _reject_unknown(raw, ALLOWED_GOVERNANCE_CURRICULUM_KEYS, where="governance_curriculum")
    spec = GovernanceCurriculumSpec(
        n_per_variant=_require_int(
            raw.get("n_per_variant", 8), "governance_curriculum.n_per_variant"
        ),
        holdout_per_variant=_require_int(
            raw.get("holdout_per_variant", 8), "governance_curriculum.holdout_per_variant"
        ),
        cue_token_start=_require_int(
            raw.get("cue_token_start", 15000),
            "governance_curriculum.cue_token_start",
            min_value=0,
        ),
        answer_token_start=_require_int(
            raw.get("answer_token_start", 19000),
            "governance_curriculum.answer_token_start",
            min_value=0,
        ),
        holdout_cue_token_start=_require_int(
            raw.get("holdout_cue_token_start", 17000),
            "governance_curriculum.holdout_cue_token_start",
            min_value=0,
        ),
        holdout_answer_token_start=_require_int(
            raw.get("holdout_answer_token_start", 21000),
            "governance_curriculum.holdout_answer_token_start",
            min_value=0,
        ),
        irrelevant_cue_token_start=_require_int(
            raw.get("irrelevant_cue_token_start", 16000),
            "governance_curriculum.irrelevant_cue_token_start",
            min_value=0,
        ),
        holdout_irrelevant_cue_token_start=_require_int(
            raw.get("holdout_irrelevant_cue_token_start", 18000),
            "governance_curriculum.holdout_irrelevant_cue_token_start",
            min_value=0,
        ),
        stale_strength=_require_float(
            raw.get("stale_strength", 0.05), "governance_curriculum.stale_strength"
        ),
        n_tokens_per_schema=_require_int(
            raw.get("n_tokens_per_schema", 8), "governance_curriculum.n_tokens_per_schema"
        ),
        schema_a_marker=_require_int(
            raw.get("schema_a_marker", 11000),
            "governance_curriculum.schema_a_marker",
            min_value=0,
        ),
        schema_b_marker=_require_int(
            raw.get("schema_b_marker", 11100),
            "governance_curriculum.schema_b_marker",
            min_value=0,
        ),
        schema_a_token_start=_require_int(
            raw.get("schema_a_token_start", 11001),
            "governance_curriculum.schema_a_token_start",
            min_value=0,
        ),
        schema_b_token_start=_require_int(
            raw.get("schema_b_token_start", 11101),
            "governance_curriculum.schema_b_token_start",
            min_value=0,
        ),
        holdout_schema_a_token_start=_require_int(
            raw.get("holdout_schema_a_token_start", 12001),
            "governance_curriculum.holdout_schema_a_token_start",
            min_value=0,
        ),
        holdout_schema_b_token_start=_require_int(
            raw.get("holdout_schema_b_token_start", 12101),
            "governance_curriculum.holdout_schema_b_token_start",
            min_value=0,
        ),
    )
    if spec.stale_strength <= 0.0 or spec.stale_strength >= 1.0:
        raise InvalidConfigError("governance_curriculum.stale_strength must be in (0, 1)")
    return spec


def _parse_chassis_mapping(loaded: dict[str, Any], *, allowed: frozenset[str]) -> ChassisConfig:
    _reject_unknown(loaded, allowed, where="chassis")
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
    reader_raw = loaded.get("reader", {})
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
    if not isinstance(reader_raw, dict):
        raise InvalidConfigError("reader must be a mapping")

    _reject_unknown(episodic_raw, ALLOWED_EPISODIC_KEYS, where="episodic")
    _reject_unknown(context_raw, ALLOWED_CONTEXT_KEYS, where="context")
    _reject_unknown(fast_raw, ALLOWED_FAST_PLASTIC_KEYS, where="fast_plastic")
    _reject_unknown(controller_raw, ALLOWED_CONTROLLER_KEYS, where="controller")
    _reject_unknown(tol_raw, ALLOWED_TOLERANCE_KEYS, where="restore_tolerance")
    _reject_unknown(archive_raw, ALLOWED_ARCHIVE_KEYS, where="external_archive")

    archive_enabled = _require_bool(archive_raw.get("enabled", False), "external_archive.enabled")
    if archive_enabled:
        raise InvalidConfigError("external archive is a stub and must remain disabled for F01")

    reader = parse_reader_spec(reader_raw) if reader_raw else ReaderSpec()
    flags = parse_flags(flags_raw)
    if flags.enable_E and reader.interface == "noop":
        raise InvalidConfigError("enable_E requires a qualified non-noop reader interface")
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
        flags=flags,
        restore_tolerance=RestoreTolerance(
            logits_max_abs=_require_float(tol_raw.get("logits_max_abs", 1.0e-5), "logits_max_abs"),
            logits_rtol=_require_float(tol_raw.get("logits_rtol", 0.0), "logits_rtol"),
            state_bytes_must_match=_require_bool(
                tol_raw.get("state_bytes_must_match", True), "state_bytes_must_match"
            ),
        ),
        external_archive_enabled=archive_enabled,
        reader=reader,
    )


def load_chassis_config(path: Path) -> ChassisConfig:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    return _parse_chassis_mapping(loaded, allowed=CHASSIS_ONLY_TOP_LEVEL_KEYS | {"reader"})


def load_frozen_reader_config(path: Path) -> FrozenReaderConfig:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    chassis = _parse_chassis_mapping(loaded, allowed=FROZEN_READER_TOP_LEVEL_KEYS)
    oracle_raw = loaded.get("oracle", {})
    thresh_raw = loaded.get("thresholds", {})
    geom_raw = loaded.get("geometry", {})
    if not isinstance(oracle_raw, dict):
        raise InvalidConfigError("oracle must be a mapping")
    if not isinstance(thresh_raw, dict):
        raise InvalidConfigError("thresholds must be a mapping")
    if not isinstance(geom_raw, dict):
        raise InvalidConfigError("geometry must be a mapping")
    return FrozenReaderConfig(
        chassis=chassis,
        oracle=parse_oracle_spec(oracle_raw),
        thresholds=parse_threshold_spec(thresh_raw),
        geometry=parse_geometry_spec(geom_raw),
    )


def assert_g01_d00_pin(chassis: ChassisConfig) -> None:
    """G01-D00 chassis pin: design freeze, no failed controllers, no F, no P_sep."""
    if chassis.work_package != "G01":
        raise InvalidConfigError("G01 pin work_package must be G01")
    flags = chassis.flags
    if flags.enable_F:
        raise InvalidConfigError("G01 D00 forbids enable_F")
    if flags.enable_joint_arbitration:
        raise InvalidConfigError("G01 D00 forbids enable_joint_arbitration")
    if flags.enable_trust_gate:
        raise InvalidConfigError("G01 D00 forbids enable_trust_gate (failed F06/F09 R not loaded)")
    if flags.enable_context_gate:
        raise InvalidConfigError("G01 D00 forbids S->E addressing (enable_context_gate)")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError("G01 D00 forbids P_sep")
    if not flags.enable_E or not flags.enable_admission:
        raise InvalidConfigError("G01 D00 requires enable_E and enable_admission")
    if not flags.enable_Cpsi:
        raise InvalidConfigError("G01 D00 requires inherited Cpsi")
    if not flags.enable_S:
        raise InvalidConfigError("G01 D00 requires qualified S present as frozen context evidence")
    if not flags.freeze_S:
        raise InvalidConfigError("G01 D00 requires freeze_S so S dynamics stay unchanged")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError("G01 reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError("G01 address_mode is frozen as cosine_top1_v1")
    if not chassis.backbone.frozen:
        raise InvalidConfigError("G01 requires a frozen backbone")
    if chassis.backbone.scientific_use_cache:
        raise InvalidConfigError("G01 requires scientific_use_cache false")


def load_g01_config(path: Path) -> FrozenReaderConfig:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    if loaded.get("work_package") != "G01":
        raise InvalidConfigError("G01 config work_package must be G01")
    cfg = load_frozen_reader_config(path)
    assert_g01_d00_pin(cfg.chassis)
    return cfg


def default_chassis_config_path() -> Path:
    from pom_resa_full.paths import repo_root

    return repo_root() / "configs" / "resa_full" / "chassis.yaml"


def default_frozen_reader_config_path() -> Path:
    from pom_resa_full.paths import repo_root

    return repo_root() / "configs" / "resa_full" / "frozen_reader.yaml"


def default_phase_e_config_path() -> Path:
    from pom_resa_full.paths import repo_root

    return repo_root() / "configs" / "resa_full" / "phase_e.yaml"


def default_phase_c_config_path() -> Path:
    from pom_resa_full.paths import repo_root

    return repo_root() / "configs" / "resa_full" / "phase_c.yaml"


def default_phase_s_config_path() -> Path:
    from pom_resa_full.paths import repo_root

    return repo_root() / "configs" / "resa_full" / "phase_s.yaml"


def load_phase_e_config(path: Path) -> PhaseEConfig:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    chassis = _parse_chassis_mapping(loaded, allowed=ALLOWED_TOP_LEVEL_KEYS)
    if not chassis.flags.enable_E:
        raise InvalidConfigError("phase_e requires enable_E")
    if chassis.flags.enable_S or chassis.flags.enable_F:
        raise InvalidConfigError("phase_e forces S/F OFF")
    if chassis.flags.enable_Cpsi:
        raise InvalidConfigError("phase_e uses Fixed Raw Commit; enable_Cpsi must be false")
    if chassis.flags.enable_retention:
        raise InvalidConfigError("phase_e retention is no-op; enable_retention must be false")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError("phase_e reader is frozen as gated_residual")
    oracle_raw = loaded.get("oracle", {})
    thresh_raw = loaded.get("thresholds", {})
    geom_raw = loaded.get("geometry", {})
    writer_raw = loaded.get("writer", {})
    training_raw = loaded.get("training", {})
    curriculum_raw = loaded.get("curriculum", {})
    comparator_raw = loaded.get("comparator", {})
    direct_raw = loaded.get("direct_eopt", {})
    if not isinstance(oracle_raw, dict):
        raise InvalidConfigError("oracle must be a mapping")
    if not isinstance(thresh_raw, dict):
        raise InvalidConfigError("thresholds must be a mapping")
    if not isinstance(geom_raw, dict):
        raise InvalidConfigError("geometry must be a mapping")
    if not isinstance(writer_raw, dict):
        raise InvalidConfigError("writer must be a mapping")
    if not isinstance(training_raw, dict):
        raise InvalidConfigError("training must be a mapping")
    if not isinstance(curriculum_raw, dict):
        raise InvalidConfigError("curriculum must be a mapping")
    if not isinstance(comparator_raw, dict):
        raise InvalidConfigError("comparator must be a mapping")
    if not isinstance(direct_raw, dict):
        raise InvalidConfigError("direct_eopt must be a mapping")
    writer = parse_writer_spec(writer_raw)
    oracle = parse_oracle_spec(oracle_raw)
    if abs(writer.value_scale - oracle.value_scale) > 0.0:
        raise InvalidConfigError("writer.value_scale must match sealed oracle.value_scale")
    curriculum = parse_curriculum_spec(curriculum_raw)
    max_load = max(curriculum.n_bindings)
    if chassis.episodic.n_slots < max_load:
        raise InvalidConfigError("episodic.n_slots must be >= max curriculum n_bindings")
    return PhaseEConfig(
        chassis=chassis,
        oracle=oracle,
        thresholds=parse_threshold_spec(thresh_raw),
        geometry=parse_geometry_spec(geom_raw),
        writer=writer,
        training=parse_training_spec(training_raw),
        curriculum=curriculum,
        comparator=parse_comparator_spec(comparator_raw),
        direct_eopt=parse_direct_eopt_spec(direct_raw),
    )


def _load_shared_phase_mapping(path: Path) -> tuple[dict[str, Any], ChassisConfig]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    chassis = _parse_chassis_mapping(loaded, allowed=ALLOWED_TOP_LEVEL_KEYS)
    return loaded, chassis


def _load_cpsi_phase_config(
    path: Path,
    *,
    work_package: str,
    checkpoint_key: str,
    default_ckpt: str,
) -> PhaseCConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    label = "phase_c" if work_package == "F04" else work_package
    if chassis.work_package != work_package:
        raise InvalidConfigError(f"{label} work_package must be {work_package}")
    if not chassis.flags.enable_E:
        raise InvalidConfigError(f"{label} requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError(f"{label} requires enable_Cpsi")
    if chassis.flags.enable_S or chassis.flags.enable_F:
        raise InvalidConfigError(f"{label} forces S/F OFF")
    if chassis.flags.enable_retention:
        raise InvalidConfigError(f"{label} retention is no-op; enable_retention must be false")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError(f"{label} reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError(f"{label} address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError(f"{label} does not authorize P_sep")
    oracle_raw = loaded.get("oracle", {})
    thresh_raw = loaded.get("thresholds", {})
    geom_raw = loaded.get("geometry", {})
    writer_raw = loaded.get("writer", {})
    training_raw = loaded.get("training", {})
    curriculum_raw = loaded.get("curriculum", {})
    comparator_raw = loaded.get("comparator", {})
    direct_raw = loaded.get("direct_eopt", {})
    consolidator_raw = loaded.get("consolidator", {})
    ckpt = loaded.get(checkpoint_key, default_ckpt)
    for name, raw in (
        ("oracle", oracle_raw),
        ("thresholds", thresh_raw),
        ("geometry", geom_raw),
        ("writer", writer_raw),
        ("training", training_raw),
        ("curriculum", curriculum_raw),
        ("comparator", comparator_raw),
        ("direct_eopt", direct_raw),
        ("consolidator", consolidator_raw),
    ):
        if not isinstance(raw, dict):
            raise InvalidConfigError(f"{name} must be a mapping")
    if not isinstance(ckpt, str) or not ckpt:
        raise InvalidConfigError(f"{checkpoint_key} must be a non-empty string")
    writer = parse_writer_spec(writer_raw)
    oracle = parse_oracle_spec(oracle_raw)
    if abs(writer.value_scale - oracle.value_scale) > 0.0:
        raise InvalidConfigError("writer.value_scale must match sealed oracle.value_scale")
    consolidator = parse_consolidator_spec(consolidator_raw)
    if consolidator.kind != CONSOLIDATOR_KIND_LEARNED:
        raise InvalidConfigError(f"{label} consolidator.kind must be learned_boundary")
    if consolidator.allow_global_rewrite:
        raise InvalidConfigError(f"{label} does not authorize Cpsi global rewrite")
    curriculum = parse_curriculum_spec(curriculum_raw)
    max_rev = max(curriculum.revision_n_bindings)
    extra = max_rev
    if chassis.episodic.n_slots < max_rev + curriculum.n_unrelated + extra:
        raise InvalidConfigError(
            "episodic.n_slots must cover revision load plus unrelated and exception slots"
        )
    return PhaseCConfig(
        chassis=chassis,
        oracle=oracle,
        thresholds=parse_threshold_spec(thresh_raw),
        geometry=parse_geometry_spec(geom_raw),
        writer=writer,
        training=parse_training_spec(training_raw),
        curriculum=curriculum,
        comparator=parse_comparator_spec(comparator_raw),
        direct_eopt=parse_direct_eopt_spec(direct_raw),
        consolidator=consolidator,
        f03_checkpoint=ckpt,
    )


def load_phase_c_config(path: Path) -> PhaseCConfig:
    return _load_cpsi_phase_config(
        path,
        work_package="F04",
        checkpoint_key="f03_checkpoint",
        default_ckpt="artifacts/resa_full/checkpoints/F03_E_only_v1",
    )


def load_g01_d01f2_c01_config(path: Path) -> PhaseCConfig:
    return _load_cpsi_phase_config(
        path,
        work_package="G01-D01F2-C01",
        checkpoint_key="e01_checkpoint",
        default_ckpt="artifacts/resa_full/G01_D01F2_E01_8B_E_Writer/router_static.pt",
    )


def _load_s_phase_config(
    path: Path,
    *,
    work_package: str,
    checkpoint_key: str,
    default_ckpt: str,
) -> PhaseSConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    label = "phase_s" if work_package == "F05" else work_package
    if chassis.work_package != work_package:
        raise InvalidConfigError(f"{label} work_package must be {work_package}")
    if not chassis.flags.enable_E:
        raise InvalidConfigError(f"{label} requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError(f"{label} preserves earned Cpsi; enable_Cpsi must be true")
    if not chassis.flags.enable_S:
        raise InvalidConfigError(f"{label} requires enable_S")
    if chassis.flags.enable_F:
        raise InvalidConfigError(f"{label} forces F OFF")
    if chassis.flags.enable_retention:
        raise InvalidConfigError(f"{label} retention is no-op; enable_retention must be false")
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError(
            f"{label} trains S with context_gate OFF; enable only after SQUAL_PASS"
        )
    if not chassis.flags.freeze_E_writes:
        raise InvalidConfigError(f"{label} freezes E/C writer; freeze_E_writes must be true")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError(f"{label} reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError(f"{label} address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError(f"{label} does not authorize P_sep")
    oracle_raw = loaded.get("oracle", {})
    thresh_raw = loaded.get("thresholds", {})
    geom_raw = loaded.get("geometry", {})
    writer_raw = loaded.get("writer", {})
    training_raw = loaded.get("training", {})
    curriculum_raw = loaded.get("curriculum", {})
    comparator_raw = loaded.get("comparator", {})
    direct_raw = loaded.get("direct_eopt", {})
    consolidator_raw = loaded.get("consolidator", {})
    s_op_raw = loaded.get("s_operator", {})
    ctx_raw = loaded.get("context_curriculum", {})
    ckpt = loaded.get(checkpoint_key, loaded.get("f04_checkpoint", default_ckpt))
    for name, raw in (
        ("oracle", oracle_raw),
        ("thresholds", thresh_raw),
        ("geometry", geom_raw),
        ("writer", writer_raw),
        ("training", training_raw),
        ("curriculum", curriculum_raw),
        ("comparator", comparator_raw),
        ("direct_eopt", direct_raw),
        ("consolidator", consolidator_raw),
        ("s_operator", s_op_raw),
        ("context_curriculum", ctx_raw),
    ):
        if not isinstance(raw, dict):
            raise InvalidConfigError(f"{name} must be a mapping")
    if not isinstance(ckpt, str) or not ckpt:
        raise InvalidConfigError(f"{checkpoint_key} must be a non-empty string")
    writer = parse_writer_spec(writer_raw)
    oracle = parse_oracle_spec(oracle_raw)
    if abs(writer.value_scale - oracle.value_scale) > 0.0:
        raise InvalidConfigError("writer.value_scale must match sealed oracle.value_scale")
    consolidator = parse_consolidator_spec(consolidator_raw)
    if consolidator.kind != CONSOLIDATOR_KIND_LEARNED:
        raise InvalidConfigError(f"{label} consolidator.kind must remain learned_boundary")
    if chassis.context.hidden_dim != 32:
        raise InvalidConfigError(f"{label} context.hidden_dim is sealed at 32")
    if chassis.context.dtype != "float32":
        raise InvalidConfigError(f"{label} context.dtype is sealed as float32")
    return PhaseSConfig(
        chassis=chassis,
        oracle=oracle,
        thresholds=parse_threshold_spec(thresh_raw),
        geometry=parse_geometry_spec(geom_raw),
        writer=writer,
        training=parse_training_spec(training_raw),
        curriculum=parse_curriculum_spec(curriculum_raw),
        comparator=parse_comparator_spec(comparator_raw),
        direct_eopt=parse_direct_eopt_spec(direct_raw),
        consolidator=consolidator,
        f04_checkpoint=ckpt,
        s_operator=parse_s_operator_spec(s_op_raw),
        context_curriculum=parse_context_curriculum_spec(ctx_raw),
    )


def load_phase_s_config(path: Path) -> PhaseSConfig:
    return _load_s_phase_config(
        path,
        work_package="F05",
        checkpoint_key="f04_checkpoint",
        default_ckpt="artifacts/resa_full/checkpoints/F04_E_Cpsi_v1",
    )


def load_g01_d01f2_s01_config(path: Path) -> PhaseSConfig:
    return _load_s_phase_config(
        path,
        work_package="G01-D01F2-S01",
        checkpoint_key="c01_checkpoint",
        default_ckpt="artifacts/resa_full/G01_D01F2_C01_8B_Cpsi/cpsi_static.pt",
    )


def load_g01_d01f3_m01_config(path: Path) -> PhaseSConfig:
    """Adopted 8B G01 substrate: deterministic first-empty + threshold Cpsi, S ON."""
    loaded, chassis = _load_shared_phase_mapping(path)
    label = "G01-D01F3-M01"
    if chassis.work_package != "G01-D01F3-M01":
        raise InvalidConfigError(f"{label} work_package must be G01-D01F3-M01")
    if not chassis.flags.enable_E:
        raise InvalidConfigError(f"{label} requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError(f"{label} requires deterministic Cpsi; enable_Cpsi must be true")
    if not chassis.flags.enable_S:
        raise InvalidConfigError(f"{label} requires enable_S")
    if chassis.flags.enable_F:
        raise InvalidConfigError(f"{label} forces F OFF")
    if chassis.flags.enable_retention:
        raise InvalidConfigError(f"{label} retention is no-op; enable_retention must be false")
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError(f"{label} keeps context gate OFF")
    if chassis.flags.enable_trust_gate:
        raise InvalidConfigError(f"{label} keeps trust gate OFF")
    if not chassis.flags.freeze_S:
        raise InvalidConfigError(f"{label} freezes earned S; freeze_S must be true")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError(f"{label} reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError(f"{label} address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError(f"{label} does not authorize P_sep")
    oracle_raw = loaded.get("oracle", {})
    thresh_raw = loaded.get("thresholds", {})
    geom_raw = loaded.get("geometry", {})
    writer_raw = loaded.get("writer", {})
    training_raw = loaded.get("training", {})
    curriculum_raw = loaded.get("curriculum", {})
    comparator_raw = loaded.get("comparator", {})
    direct_raw = loaded.get("direct_eopt", {})
    consolidator_raw = loaded.get("consolidator", {})
    s_op_raw = loaded.get("s_operator", {})
    ctx_raw = loaded.get("context_curriculum", {})
    ckpt = loaded.get(
        "s01_checkpoint",
        "artifacts/resa_full/G01_D01F2_S01_8B_S/s_static.safetensors",
    )
    for name, raw in (
        ("oracle", oracle_raw),
        ("thresholds", thresh_raw),
        ("geometry", geom_raw),
        ("writer", writer_raw),
        ("training", training_raw),
        ("curriculum", curriculum_raw),
        ("comparator", comparator_raw),
        ("direct_eopt", direct_raw),
        ("consolidator", consolidator_raw),
        ("s_operator", s_op_raw),
        ("context_curriculum", ctx_raw),
    ):
        if not isinstance(raw, dict):
            raise InvalidConfigError(f"{name} must be a mapping")
    if not isinstance(ckpt, str) or not ckpt:
        raise InvalidConfigError("s01_checkpoint must be a non-empty string")
    writer = parse_writer_spec(writer_raw)
    if writer.router != ROUTER_FIRST_EMPTY:
        raise InvalidConfigError(f"{label} writer.router must be first_empty")
    oracle = parse_oracle_spec(oracle_raw)
    if abs(writer.value_scale - oracle.value_scale) > 0.0:
        raise InvalidConfigError("writer.value_scale must match sealed oracle.value_scale")
    consolidator = parse_consolidator_spec(consolidator_raw)
    if consolidator.kind != CONSOLIDATOR_KIND_DETERMINISTIC:
        raise InvalidConfigError(f"{label} consolidator.kind must be deterministic_threshold")
    if abs(consolidator.match_min_cosine - 0.9995) > 0.0:
        raise InvalidConfigError(f"{label} must not retune match_min_cosine from 0.9995")
    if chassis.context.hidden_dim != 32:
        raise InvalidConfigError(f"{label} context.hidden_dim is sealed at 32")
    if chassis.context.dtype != "float32":
        raise InvalidConfigError(f"{label} context.dtype is sealed as float32")
    return PhaseSConfig(
        chassis=chassis,
        oracle=oracle,
        thresholds=parse_threshold_spec(thresh_raw),
        geometry=parse_geometry_spec(geom_raw),
        writer=writer,
        training=parse_training_spec(training_raw),
        curriculum=parse_curriculum_spec(curriculum_raw),
        comparator=parse_comparator_spec(comparator_raw),
        direct_eopt=parse_direct_eopt_spec(direct_raw),
        consolidator=consolidator,
        f04_checkpoint=ckpt,
        s_operator=parse_s_operator_spec(s_op_raw),
        context_curriculum=parse_context_curriculum_spec(ctx_raw),
    )


def parse_fallback_handoff_spec(raw: dict[str, Any]) -> FallbackHandoffSpec:
    _reject_unknown(raw, ALLOWED_HANDOFF_KEYS, where="handoff")
    kind = _require_str(raw.get("kind", ""), "handoff.kind")
    selected = _require_str(raw.get("selected_policy", ""), "handoff.selected_policy")
    if kind != "f06_fallback":
        raise InvalidConfigError("F06 fallback handoff.kind must be f06_fallback")
    if selected != "always_use_e":
        raise InvalidConfigError("F06 fallback selected_policy must be always_use_e")
    r_earned = _require_bool(raw.get("r_earned", True), "handoff.r_earned")
    r_active = _require_bool(raw.get("r_active", True), "handoff.r_active")
    if r_earned or r_active:
        raise InvalidConfigError("F06 fallback forbids r_earned/r_active true")
    return FallbackHandoffSpec(
        kind=kind,
        selected_policy=selected,
        r_earned=r_earned,
        r_active=r_active,
    )


def parse_f08_fallback_handoff_spec(raw: dict[str, Any]) -> F08FallbackHandoffSpec:
    _reject_unknown(raw, ALLOWED_F08_HANDOFF_KEYS, where="handoff")
    kind = _require_str(raw.get("kind", ""), "handoff.kind")
    selected = _require_str(raw.get("selected_policy", ""), "handoff.selected_policy")
    capacity = _require_str(
        raw.get("selected_capacity_policy", ""), "handoff.selected_capacity_policy"
    )
    if kind != "f08_fallback":
        raise InvalidConfigError("F08 fallback handoff.kind must be f08_fallback")
    if selected != "always_use_e":
        raise InvalidConfigError("F08 fallback selected_policy must be always_use_e")
    if capacity != "recency":
        raise InvalidConfigError("F08 fallback selected_capacity_policy must be recency")
    r_earned = _require_bool(raw.get("r_earned", True), "handoff.r_earned")
    r_active = _require_bool(raw.get("r_active", True), "handoff.r_active")
    f_earned = _require_bool(raw.get("f_earned", True), "handoff.f_earned")
    f_active = _require_bool(raw.get("f_active", True), "handoff.f_active")
    learned_adm = _require_bool(
        raw.get("learned_admission_earned", True), "handoff.learned_admission_earned"
    )
    if r_earned or r_active:
        raise InvalidConfigError("F08 fallback forbids r_earned/r_active true")
    if f_earned or f_active:
        raise InvalidConfigError("F08 fallback forbids f_earned/f_active true")
    if learned_adm:
        raise InvalidConfigError("F08 fallback forbids learned_admission_earned true")
    return F08FallbackHandoffSpec(
        kind=kind,
        selected_policy=selected,
        selected_capacity_policy=capacity,
        r_earned=r_earned,
        r_active=r_active,
        f_earned=f_earned,
        f_active=f_active,
        learned_admission_earned=learned_adm,
    )


def _assemble_phase_g_config(
    loaded: dict[str, Any], chassis: ChassisConfig, *, require_stateless_trust: bool = True
) -> PhaseGConfig:
    oracle_raw = loaded.get("oracle", {})
    thresh_raw = loaded.get("thresholds", {})
    geom_raw = loaded.get("geometry", {})
    writer_raw = loaded.get("writer", {})
    training_raw = loaded.get("training", {})
    curriculum_raw = loaded.get("curriculum", {})
    comparator_raw = loaded.get("comparator", {})
    direct_raw = loaded.get("direct_eopt", {})
    consolidator_raw = loaded.get("consolidator", {})
    s_op_raw = loaded.get("s_operator", {})
    ctx_raw = loaded.get("context_curriculum", {})
    gov_op_raw = loaded.get("governance_operator", {})
    gov_cur_raw = loaded.get("governance_curriculum", {})
    f04 = loaded.get("f04_checkpoint", "artifacts/resa_full/checkpoints/F04_E_Cpsi_v1")
    f05 = loaded.get("f05_checkpoint", "artifacts/resa_full/checkpoints/F05_E_Cpsi_S_v1")
    for name, raw in (
        ("oracle", oracle_raw),
        ("thresholds", thresh_raw),
        ("geometry", geom_raw),
        ("writer", writer_raw),
        ("training", training_raw),
        ("curriculum", curriculum_raw),
        ("comparator", comparator_raw),
        ("direct_eopt", direct_raw),
        ("consolidator", consolidator_raw),
        ("s_operator", s_op_raw),
        ("context_curriculum", ctx_raw),
        ("governance_operator", gov_op_raw),
        ("governance_curriculum", gov_cur_raw),
    ):
        if not isinstance(raw, dict):
            raise InvalidConfigError(f"{name} must be a mapping")
    if not isinstance(f04, str) or not f04:
        raise InvalidConfigError("f04_checkpoint must be a non-empty string")
    if not isinstance(f05, str) or not f05:
        raise InvalidConfigError("f05_checkpoint must be a non-empty string")
    writer = parse_writer_spec(writer_raw)
    oracle = parse_oracle_spec(oracle_raw)
    if abs(writer.value_scale - oracle.value_scale) > 0.0:
        raise InvalidConfigError("writer.value_scale must match sealed oracle.value_scale")
    consolidator = parse_consolidator_spec(consolidator_raw)
    if consolidator.kind != CONSOLIDATOR_KIND_LEARNED:
        raise InvalidConfigError("phase_governance consolidator.kind must remain learned_boundary")
    gov_op = parse_governance_operator_spec(gov_op_raw)
    if require_stateless_trust and gov_op.kind != "stateless_trust_v1":
        raise InvalidConfigError("F06 R must remain stateless_trust_v1")
    if not require_stateless_trust and gov_op.kind != "selective_use_v1":
        raise InvalidConfigError("F09 governance_operator.kind must be selective_use_v1")
    return PhaseGConfig(
        chassis=chassis,
        oracle=oracle,
        thresholds=parse_threshold_spec(thresh_raw),
        geometry=parse_geometry_spec(geom_raw),
        writer=writer,
        training=parse_training_spec(training_raw),
        curriculum=parse_curriculum_spec(curriculum_raw),
        comparator=parse_comparator_spec(comparator_raw),
        direct_eopt=parse_direct_eopt_spec(direct_raw),
        consolidator=consolidator,
        f04_checkpoint=f04,
        f05_checkpoint=f05,
        s_operator=parse_s_operator_spec(s_op_raw),
        context_curriculum=parse_context_curriculum_spec(ctx_raw),
        governance_operator=gov_op,
        governance_curriculum=parse_governance_curriculum_spec(gov_cur_raw),
    )


def _assert_f06_shared_flags(chassis: ChassisConfig, *, where: str) -> None:
    if chassis.work_package != "F06":
        raise InvalidConfigError(f"{where} work_package must be F06")
    if not chassis.flags.enable_E:
        raise InvalidConfigError(f"{where} requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError(f"{where} preserves earned Cpsi; enable_Cpsi must be true")
    if not chassis.flags.enable_S:
        raise InvalidConfigError(f"{where} requires qualified S; enable_S must be true")
    if chassis.flags.enable_F:
        raise InvalidConfigError(f"{where} forces F OFF")
    if chassis.flags.enable_retention:
        raise InvalidConfigError(f"{where} retention is no-op; enable_retention must be false")
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError(f"{where} keeps enable_context_gate false")
    if chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError(f"{where} does not activate joint arbitration")
    if not chassis.flags.freeze_S:
        raise InvalidConfigError(f"{where} freezes qualified S; freeze_S must be true")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError(f"{where} reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError(f"{where} address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError(f"{where} does not authorize P_sep")


def load_phase_g_config(path: Path) -> PhaseGConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    _assert_f06_shared_flags(chassis, where="phase_governance")
    if not chassis.flags.enable_trust_gate:
        raise InvalidConfigError("phase_governance requires enable_trust_gate")
    if chassis.flags.freeze_E_writes:
        raise InvalidConfigError(
            "phase_governance writes episode E with frozen writer weights; "
            "freeze_E_writes must be false"
        )
    if loaded.get("handoff"):
        raise InvalidConfigError("phase_governance must not declare a fallback handoff mapping")
    return _assemble_phase_g_config(loaded, chassis)


def load_f06_fallback_config(path: Path) -> F06FallbackConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    _assert_f06_shared_flags(chassis, where="f06_fallback_handoff")
    if chassis.flags.enable_trust_gate:
        raise InvalidConfigError("f06_fallback_handoff forbids enable_trust_gate")
    handoff_raw = loaded.get("handoff", {})
    if not isinstance(handoff_raw, dict):
        raise InvalidConfigError("handoff must be a mapping")
    handoff = parse_fallback_handoff_spec(handoff_raw)
    ckpt = loaded.get(
        "f06_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1",
    )
    if not isinstance(ckpt, str) or not ckpt:
        raise InvalidConfigError("f06_fallback_checkpoint must be a non-empty string")
    return F06FallbackConfig(
        phase=_assemble_phase_g_config(loaded, chassis),
        handoff=handoff,
        fallback_checkpoint=ckpt,
    )


def parse_retention_operator_spec(raw: dict[str, Any]) -> RetentionOperatorSpec:
    _reject_unknown(raw, ALLOWED_RETENTION_OPERATOR_KEYS, where="retention_operator")
    kind = _require_str(raw.get("kind", "fifo"), "retention_operator.kind")
    allowed = {"always_write", "fifo", "recency", "weakest", "random", "learned"}
    if kind not in allowed:
        raise InvalidConfigError(f"unknown retention_operator.kind {kind!r}")
    return RetentionOperatorSpec(
        kind=kind,
        capacity_slots=_require_int(
            raw.get("capacity_slots", 4), "retention_operator.capacity_slots"
        ),
        hidden_dim=_require_int(raw.get("hidden_dim", 32), "retention_operator.hidden_dim"),
        p_admit=_require_float(raw.get("p_admit", 0.5), "retention_operator.p_admit"),
        l2_eps=_require_float(raw.get("l2_eps", 1.0e-12), "retention_operator.l2_eps"),
    )


def parse_retention_curriculum_spec(raw: dict[str, Any]) -> RetentionCurriculumSpec:
    _reject_unknown(raw, ALLOWED_RETENTION_CURRICULUM_KEYS, where="retention_curriculum")
    return RetentionCurriculumSpec(
        n_dev=_require_int(raw.get("n_dev", 8), "retention_curriculum.n_dev"),
        n_holdout=_require_int(raw.get("n_holdout", 8), "retention_curriculum.n_holdout"),
        n_noise=_require_int(raw.get("n_noise", 3), "retention_curriculum.n_noise"),
        delay_steps=_require_int(
            raw.get("delay_steps", 2), "retention_curriculum.delay_steps", min_value=0
        ),
        cue_token_start=_require_int(
            raw.get("cue_token_start", 22000), "retention_curriculum.cue_token_start", min_value=0
        ),
        answer_token_start=_require_int(
            raw.get("answer_token_start", 24000),
            "retention_curriculum.answer_token_start",
            min_value=0,
        ),
        holdout_cue_token_start=_require_int(
            raw.get("holdout_cue_token_start", 26000),
            "retention_curriculum.holdout_cue_token_start",
            min_value=0,
        ),
        holdout_answer_token_start=_require_int(
            raw.get("holdout_answer_token_start", 28000),
            "retention_curriculum.holdout_answer_token_start",
            min_value=0,
        ),
        noise_cue_token_start=_require_int(
            raw.get("noise_cue_token_start", 23000),
            "retention_curriculum.noise_cue_token_start",
            min_value=0,
        ),
        holdout_noise_cue_token_start=_require_int(
            raw.get("holdout_noise_cue_token_start", 27000),
            "retention_curriculum.holdout_noise_cue_token_start",
            min_value=0,
        ),
        correction_answer_offset=_require_int(
            raw.get("correction_answer_offset", 16),
            "retention_curriculum.correction_answer_offset",
        ),
    )


def load_phase_retention_config(path: Path) -> PhaseRetentionConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    if chassis.work_package != "F07":
        raise InvalidConfigError("phase_retention work_package must be F07")
    if not chassis.flags.enable_E:
        raise InvalidConfigError("phase_retention requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError("phase_retention preserves earned Cpsi; enable_Cpsi must be true")
    if not chassis.flags.enable_S:
        raise InvalidConfigError("phase_retention requires qualified S; enable_S must be true")
    if chassis.flags.enable_F:
        raise InvalidConfigError("phase_retention forces F OFF")
    if not chassis.flags.enable_admission:
        raise InvalidConfigError("phase_retention requires enable_admission")
    if not chassis.flags.enable_retention:
        raise InvalidConfigError("phase_retention requires enable_retention")
    if chassis.flags.enable_trust_gate:
        raise InvalidConfigError(
            "phase_retention inherits F06 fallback; enable_trust_gate must be false"
        )
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError("phase_retention keeps enable_context_gate false")
    if chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError("phase_retention does not activate joint arbitration")
    if not chassis.flags.freeze_S:
        raise InvalidConfigError("phase_retention freezes qualified S; freeze_S must be true")
    if chassis.flags.freeze_E_writes:
        raise InvalidConfigError("phase_retention requires episode writes; freeze_E_writes false")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError("phase_retention reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError("phase_retention address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError("phase_retention does not authorize P_sep")
    handoff_raw = loaded.get("handoff", {})
    if not isinstance(handoff_raw, dict):
        raise InvalidConfigError("handoff must be a mapping")
    handoff = parse_fallback_handoff_spec(handoff_raw)
    ckpt = loaded.get(
        "f06_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1",
    )
    if not isinstance(ckpt, str) or not ckpt:
        raise InvalidConfigError("f06_fallback_checkpoint must be a non-empty string")
    ret_op_raw = loaded.get("retention_operator", {})
    ret_cur_raw = loaded.get("retention_curriculum", {})
    if not isinstance(ret_op_raw, dict):
        raise InvalidConfigError("retention_operator must be a mapping")
    if not isinstance(ret_cur_raw, dict):
        raise InvalidConfigError("retention_curriculum must be a mapping")
    phase = _assemble_phase_g_config(loaded, chassis)
    ret_op = parse_retention_operator_spec(ret_op_raw)
    if ret_op.capacity_slots > chassis.episodic.n_slots:
        raise InvalidConfigError("capacity_slots must be <= episodic.n_slots")
    if ret_op.p_admit > 1.0:
        raise InvalidConfigError("retention_operator.p_admit must be <= 1")
    return PhaseRetentionConfig(
        chassis=phase.chassis,
        oracle=phase.oracle,
        thresholds=phase.thresholds,
        geometry=phase.geometry,
        writer=phase.writer,
        training=phase.training,
        curriculum=phase.curriculum,
        comparator=phase.comparator,
        direct_eopt=phase.direct_eopt,
        consolidator=phase.consolidator,
        f04_checkpoint=phase.f04_checkpoint,
        f05_checkpoint=phase.f05_checkpoint,
        s_operator=phase.s_operator,
        context_curriculum=phase.context_curriculum,
        governance_operator=phase.governance_operator,
        governance_curriculum=phase.governance_curriculum,
        handoff=handoff,
        f06_fallback_checkpoint=ckpt,
        retention_operator=ret_op,
        retention_curriculum=parse_retention_curriculum_spec(ret_cur_raw),
    )


def load_f08_fallback_config(path: Path) -> F08FallbackConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    if chassis.work_package != "F08":
        raise InvalidConfigError("f08_fallback_handoff work_package must be F08")
    if not chassis.flags.enable_E:
        raise InvalidConfigError("f08_fallback_handoff requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError("f08_fallback_handoff preserves earned Cpsi")
    if not chassis.flags.enable_S:
        raise InvalidConfigError("f08_fallback_handoff requires qualified S")
    if chassis.flags.enable_F:
        raise InvalidConfigError("f08_fallback_handoff forces F OFF")
    if not chassis.flags.enable_admission:
        raise InvalidConfigError("f08_fallback_handoff requires enable_admission")
    if not chassis.flags.enable_retention:
        raise InvalidConfigError("f08_fallback_handoff requires recency retention")
    if chassis.flags.enable_trust_gate:
        raise InvalidConfigError("f08_fallback_handoff enable_trust_gate must be false")
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError("f08_fallback_handoff keeps enable_context_gate false")
    if chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError("f08_fallback_handoff does not activate joint arbitration")
    if not chassis.flags.freeze_S:
        raise InvalidConfigError("f08_fallback_handoff freezes qualified S")
    if chassis.flags.freeze_E_writes:
        raise InvalidConfigError("f08_fallback_handoff requires episode writes")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError("f08_fallback_handoff reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError("f08_fallback_handoff address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError("f08_fallback_handoff does not authorize P_sep")
    if "f_operator" in loaded:
        raise InvalidConfigError("f08_fallback_handoff must not declare f_operator")
    handoff_raw = loaded.get("handoff", {})
    if not isinstance(handoff_raw, dict):
        raise InvalidConfigError("handoff must be a mapping")
    handoff = parse_f08_fallback_handoff_spec(handoff_raw)
    ckpt_f06 = loaded.get(
        "f06_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1",
    )
    ckpt_f08 = loaded.get(
        "f08_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1",
    )
    if not isinstance(ckpt_f06, str) or not ckpt_f06:
        raise InvalidConfigError("f06_fallback_checkpoint must be a non-empty string")
    if not isinstance(ckpt_f08, str) or not ckpt_f08:
        raise InvalidConfigError("f08_fallback_checkpoint must be a non-empty string")
    ret_op_raw = loaded.get("retention_operator", {})
    ret_cur_raw = loaded.get("retention_curriculum", {})
    if not isinstance(ret_op_raw, dict):
        raise InvalidConfigError("retention_operator must be a mapping")
    if not isinstance(ret_cur_raw, dict):
        raise InvalidConfigError("retention_curriculum must be a mapping")
    phase = _assemble_phase_g_config(loaded, chassis)
    ret_op = parse_retention_operator_spec(ret_op_raw)
    if ret_op.capacity_slots > chassis.episodic.n_slots:
        raise InvalidConfigError("capacity_slots must be <= episodic.n_slots")
    return F08FallbackConfig(
        chassis=phase.chassis,
        oracle=phase.oracle,
        thresholds=phase.thresholds,
        geometry=phase.geometry,
        writer=phase.writer,
        training=phase.training,
        curriculum=phase.curriculum,
        comparator=phase.comparator,
        direct_eopt=phase.direct_eopt,
        consolidator=phase.consolidator,
        f04_checkpoint=phase.f04_checkpoint,
        f05_checkpoint=phase.f05_checkpoint,
        s_operator=phase.s_operator,
        context_curriculum=phase.context_curriculum,
        governance_operator=phase.governance_operator,
        governance_curriculum=phase.governance_curriculum,
        handoff=handoff,
        f06_fallback_checkpoint=ckpt_f06,
        f08_fallback_checkpoint=ckpt_f08,
        retention_operator=ret_op,
        retention_curriculum=parse_retention_curriculum_spec(ret_cur_raw),
    )


def _load_f08_fallback_eval_pin(path: Path, *, work_package: str) -> PhaseLifecycleConfig:
    """Shared F10/F11 loader. No training. Inherits F08 fallback; F/R/learned F07 stay off."""
    loaded, chassis = _load_shared_phase_mapping(path)
    label = "phase_lifecycle" if work_package == "F10" else "phase_causal"
    if chassis.work_package != work_package:
        raise InvalidConfigError(f"{label} work_package must be {work_package}")
    if not chassis.flags.enable_E:
        raise InvalidConfigError(f"{label} requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError(f"{label} preserves earned Cpsi")
    if not chassis.flags.enable_S:
        raise InvalidConfigError(f"{label} requires qualified S")
    if chassis.flags.enable_F:
        raise InvalidConfigError(f"{label} must keep failed F OFF")
    if not chassis.flags.enable_admission:
        raise InvalidConfigError(f"{label} requires enable_admission")
    if not chassis.flags.enable_retention:
        raise InvalidConfigError(f"{label} inherits recency; enable_retention must be true")
    if chassis.flags.enable_trust_gate:
        raise InvalidConfigError(f"{label} must not train or deploy a trust gate")
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError(f"{label} keeps enable_context_gate false")
    if chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError(f"{label} does not activate joint arbitration")
    if not chassis.flags.freeze_S:
        raise InvalidConfigError(f"{label} freezes qualified S; freeze_S must be true")
    if chassis.flags.freeze_E_writes:
        raise InvalidConfigError(f"{label} requires episode writes (freeze only via runtime)")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError(f"{label} reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError(f"{label} address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError(f"{label} does not authorize P_sep")
    if "f_operator" in loaded:
        raise InvalidConfigError(f"{label} must not declare f_operator")
    if "joint_training" in loaded:
        raise InvalidConfigError(f"{label} must not declare joint_training")
    handoff_raw = loaded.get("handoff", {})
    if not isinstance(handoff_raw, dict):
        raise InvalidConfigError("handoff must be a mapping")
    handoff = parse_f08_fallback_handoff_spec(handoff_raw)
    ckpt_f06 = loaded.get(
        "f06_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1",
    )
    ckpt_f08 = loaded.get(
        "f08_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1",
    )
    if not isinstance(ckpt_f06, str) or not ckpt_f06:
        raise InvalidConfigError("f06_fallback_checkpoint must be a non-empty string")
    if not isinstance(ckpt_f08, str) or not ckpt_f08:
        raise InvalidConfigError("f08_fallback_checkpoint must be a non-empty string")
    ret_op_raw = loaded.get("retention_operator", {})
    ret_cur_raw = loaded.get("retention_curriculum", {})
    if not isinstance(ret_op_raw, dict):
        raise InvalidConfigError("retention_operator must be a mapping")
    if not isinstance(ret_cur_raw, dict):
        raise InvalidConfigError("retention_curriculum must be a mapping")
    phase = _assemble_phase_g_config(loaded, chassis)
    ret_op = parse_retention_operator_spec(ret_op_raw)
    if ret_op.capacity_slots > chassis.episodic.n_slots:
        raise InvalidConfigError("capacity_slots must be <= episodic.n_slots")
    if ret_op.kind != "recency":
        raise InvalidConfigError(f"{label} selected capacity policy must be recency")
    return PhaseLifecycleConfig(
        chassis=phase.chassis,
        oracle=phase.oracle,
        thresholds=phase.thresholds,
        geometry=phase.geometry,
        writer=phase.writer,
        training=phase.training,
        curriculum=phase.curriculum,
        comparator=phase.comparator,
        direct_eopt=phase.direct_eopt,
        consolidator=phase.consolidator,
        f04_checkpoint=phase.f04_checkpoint,
        f05_checkpoint=phase.f05_checkpoint,
        s_operator=phase.s_operator,
        context_curriculum=phase.context_curriculum,
        governance_operator=phase.governance_operator,
        governance_curriculum=phase.governance_curriculum,
        handoff=handoff,
        f06_fallback_checkpoint=ckpt_f06,
        f08_fallback_checkpoint=ckpt_f08,
        retention_operator=ret_op,
        retention_curriculum=parse_retention_curriculum_spec(ret_cur_raw),
    )


def load_phase_lifecycle_config(path: Path) -> PhaseLifecycleConfig:
    """F10 evaluation pin. No training. Inherits F08 fallback; F/R/learned F07 stay off."""
    return _load_f08_fallback_eval_pin(path, work_package="F10")


def load_phase_causal_config(path: Path) -> PhaseLifecycleConfig:
    """F11 causal autopsy / Acquisition-v1 pin. Same F08 fallback; no training."""
    return _load_f08_fallback_eval_pin(path, work_package="F11")


def load_phase_joint_config(path: Path) -> PhaseJointConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    if chassis.work_package != "F09":
        raise InvalidConfigError("phase_joint work_package must be F09")
    if not chassis.flags.enable_E:
        raise InvalidConfigError("phase_joint requires enable_E")
    if not chassis.flags.enable_Cpsi:
        raise InvalidConfigError("phase_joint preserves earned Cpsi")
    if not chassis.flags.enable_S:
        raise InvalidConfigError("phase_joint requires qualified S")
    if chassis.flags.enable_F:
        raise InvalidConfigError("phase_joint must keep failed F OFF")
    if not chassis.flags.enable_admission:
        raise InvalidConfigError("phase_joint requires enable_admission")
    if not chassis.flags.enable_retention:
        raise InvalidConfigError("phase_joint inherits recency; enable_retention must be true")
    if not chassis.flags.enable_trust_gate:
        raise InvalidConfigError("phase_joint trains a new controller; enable_trust_gate true")
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError("phase_joint must not silently enable_context_gate")
    if chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError("phase_joint does not activate E+F joint; F is not earned")
    if not chassis.flags.freeze_S:
        raise InvalidConfigError("phase_joint freezes qualified S operator; freeze_S must be true")
    if chassis.flags.freeze_E_writes:
        raise InvalidConfigError("phase_joint requires episode writes; freeze_E_writes false")
    if chassis.reader.interface != "gated_residual":
        raise InvalidConfigError("phase_joint reader is frozen as gated_residual")
    if chassis.reader.address_mode != "cosine_top1_v1":
        raise InvalidConfigError("phase_joint address_mode is frozen as cosine_top1_v1")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError("phase_joint does not authorize P_sep")
    if "f_operator" in loaded:
        raise InvalidConfigError("phase_joint must not declare f_operator")
    if loaded.get("handoff"):
        raise InvalidConfigError("phase_joint must not declare a fallback handoff mapping")
    joint_raw = loaded.get("joint_training", {})
    if not isinstance(joint_raw, dict):
        raise InvalidConfigError("joint_training must be a mapping")
    joint = parse_joint_training_spec(joint_raw)
    ckpt_f06 = loaded.get(
        "f06_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1",
    )
    ckpt_f08 = loaded.get(
        "f08_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F08_fallback_E_Cpsi_S_v1",
    )
    if not isinstance(ckpt_f06, str) or not ckpt_f06:
        raise InvalidConfigError("f06_fallback_checkpoint must be a non-empty string")
    if not isinstance(ckpt_f08, str) or not ckpt_f08:
        raise InvalidConfigError("f08_fallback_checkpoint must be a non-empty string")
    ret_op_raw = loaded.get("retention_operator", {})
    ret_cur_raw = loaded.get("retention_curriculum", {})
    if not isinstance(ret_op_raw, dict):
        raise InvalidConfigError("retention_operator must be a mapping")
    if not isinstance(ret_cur_raw, dict):
        raise InvalidConfigError("retention_curriculum must be a mapping")
    phase = _assemble_phase_g_config(loaded, chassis, require_stateless_trust=False)
    ret_op = parse_retention_operator_spec(ret_op_raw)
    if ret_op.capacity_slots > chassis.episodic.n_slots:
        raise InvalidConfigError("capacity_slots must be <= episodic.n_slots")
    return PhaseJointConfig(
        chassis=phase.chassis,
        oracle=phase.oracle,
        thresholds=phase.thresholds,
        geometry=phase.geometry,
        writer=phase.writer,
        training=phase.training,
        curriculum=phase.curriculum,
        comparator=phase.comparator,
        direct_eopt=phase.direct_eopt,
        consolidator=phase.consolidator,
        f04_checkpoint=phase.f04_checkpoint,
        f05_checkpoint=phase.f05_checkpoint,
        s_operator=phase.s_operator,
        context_curriculum=phase.context_curriculum,
        governance_operator=phase.governance_operator,
        governance_curriculum=phase.governance_curriculum,
        f06_fallback_checkpoint=ckpt_f06,
        f08_fallback_checkpoint=ckpt_f08,
        retention_operator=ret_op,
        retention_curriculum=parse_retention_curriculum_spec(ret_cur_raw),
        joint_training=joint,
    )


def load_phase_f_config(path: Path) -> PhaseFConfig:
    loaded, chassis = _load_shared_phase_mapping(path)
    if chassis.work_package != "F08":
        raise InvalidConfigError("phase_f work_package must be F08")
    if not chassis.flags.enable_F:
        raise InvalidConfigError("phase_f requires enable_F")
    if chassis.flags.enable_E:
        raise InvalidConfigError("phase_f qualifies F alone; enable_E must be false")
    if chassis.flags.enable_S:
        raise InvalidConfigError("phase_f qualifies F alone; enable_S must be false")
    if chassis.flags.enable_Cpsi:
        raise InvalidConfigError("phase_f qualifies F alone; enable_Cpsi must be false")
    if chassis.flags.enable_admission:
        raise InvalidConfigError("phase_f qualifies F alone; enable_admission must be false")
    if chassis.flags.enable_retention:
        raise InvalidConfigError("phase_f qualifies F alone; enable_retention must be false")
    if chassis.flags.enable_trust_gate:
        raise InvalidConfigError("phase_f inherits F06 fallback; enable_trust_gate must be false")
    if chassis.flags.enable_context_gate:
        raise InvalidConfigError("phase_f keeps enable_context_gate false")
    if chassis.flags.enable_joint_arbitration:
        raise InvalidConfigError("phase_f does not activate joint arbitration")
    if chassis.flags.freeze_F:
        raise InvalidConfigError("phase_f requires live F updates; freeze_F must be false")
    if chassis.reader.p_sep_enabled:
        raise InvalidConfigError("phase_f does not authorize P_sep")
    if chassis.reader.interface != "noop":
        raise InvalidConfigError("phase_f F-only reader is sealed as noop (F injects its residual)")
    f_op_raw = loaded.get("f_operator", {})
    f_cur_raw = loaded.get("f_curriculum", {})
    oracle_raw = loaded.get("oracle", {})
    thresh_raw = loaded.get("thresholds", {})
    geom_raw = loaded.get("geometry", {})
    writer_raw = loaded.get("writer", {})
    training_raw = loaded.get("training", {})
    for name, raw in (
        ("f_operator", f_op_raw),
        ("f_curriculum", f_cur_raw),
        ("oracle", oracle_raw),
        ("thresholds", thresh_raw),
        ("geometry", geom_raw),
        ("writer", writer_raw),
        ("training", training_raw),
    ):
        if not isinstance(raw, dict):
            raise InvalidConfigError(f"{name} must be a mapping")
    f_op = parse_f_operator_spec(f_op_raw)
    writer = parse_writer_spec(writer_raw)
    if abs(f_op.value_scale - writer.value_scale) > 0.0:
        raise InvalidConfigError("f_operator.value_scale must match writer.value_scale")
    ckpt_e = loaded.get("f04_checkpoint", "artifacts/resa_full/checkpoints/F04_E_Cpsi_v1")
    ckpt_fb = loaded.get(
        "f06_fallback_checkpoint",
        "artifacts/resa_full/checkpoints/F06_fallback_E_Cpsi_S_v1",
    )
    if not isinstance(ckpt_e, str) or not ckpt_e:
        raise InvalidConfigError("f04_checkpoint must be a non-empty string")
    if not isinstance(ckpt_fb, str) or not ckpt_fb:
        raise InvalidConfigError("f06_fallback_checkpoint must be a non-empty string")
    return PhaseFConfig(
        chassis=chassis,
        oracle=parse_oracle_spec(oracle_raw),
        thresholds=parse_threshold_spec(thresh_raw),
        geometry=parse_geometry_spec(geom_raw),
        writer=writer,
        training=parse_training_spec(training_raw),
        f_operator=f_op,
        f_curriculum=parse_f_curriculum_spec(f_cur_raw),
        f04_checkpoint=ckpt_e,
        f06_fallback_checkpoint=ckpt_fb,
    )


def load_work_config(path: Path) -> ChassisConfig:
    """Load chassis, frozen-reader, phase_e, phase_c, phase_s, or phase_governance YAML."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(f"expected mapping in {path}")
    handoff_raw = loaded.get("handoff")
    if loaded.get("work_package") == "G01":
        return load_g01_config(path).chassis
    if loaded.get("work_package") == "F11":
        return load_phase_causal_config(path).chassis
    if loaded.get("work_package") == "F10":
        return load_phase_lifecycle_config(path).chassis
    if isinstance(handoff_raw, dict) and handoff_raw.get("kind") == "f08_fallback":
        return load_f08_fallback_config(path).chassis
    if loaded.get("work_package") == "F09" or "joint_training" in loaded:
        return load_phase_joint_config(path).chassis
    if loaded.get("work_package") == "F08" or "f_operator" in loaded:
        return load_phase_f_config(path).chassis
    if loaded.get("work_package") == "F07" or "retention_operator" in loaded:
        return load_phase_retention_config(path).chassis
    if isinstance(handoff_raw, dict) and handoff_raw.get("kind") == "f06_fallback":
        return load_f06_fallback_config(path).phase.chassis
    if loaded.get("work_package") == "F06" or "governance_operator" in loaded:
        return load_phase_g_config(path).chassis
    if loaded.get("work_package") == "G01-D01F3-M01":
        return load_g01_d01f3_m01_config(path).chassis
    if loaded.get("work_package") == "G01-D01F2-S01":
        return load_g01_d01f2_s01_config(path).chassis
    if loaded.get("work_package") == "F05" or "s_operator" in loaded:
        return load_phase_s_config(path).chassis
    if loaded.get("work_package") == "F04" or "consolidator" in loaded:
        return load_phase_c_config(path).chassis
    if "writer" in loaded or "curriculum" in loaded:
        return load_phase_e_config(path).chassis
    if any(key in loaded for key in ("oracle", "thresholds", "geometry")):
        return load_frozen_reader_config(path).chassis
    return load_chassis_config(path)
