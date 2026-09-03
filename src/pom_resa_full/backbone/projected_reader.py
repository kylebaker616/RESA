"""8B feasibility reader/writer adapters that preserve canonical E dimensions.

Gated-residual injection remains the qualified 0.6B family. Query and stored
K/V live in canonical E dim; retrieved values are projected up only at the
ephemeral injection site.

STATUS (G01-D01F4-RI01): ``LEGACY_R01_READER``. Retained, not deleted; its
historical narrow single-token evidence stands. Superseded as the active
semantic candidate by ``CROSS_ATTENTION_READER_V1``
(:mod:`pom_resa_full.backbone.cross_attention_reader`). Not run simultaneously
with the cross-attention reader. The oracle-E constructors here remain in use
for experimenter-installed nonce banks under both readers.
"""

from __future__ import annotations

import torch

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.memory_interface import MemoryInterface, MemoryReadResult
from pom_resa_full.backbone.read_interfaces import retrieve_memory
from pom_resa_full.backbone.static_projection import StaticSharedProjection
from pom_resa_full.config import ReaderSpec
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    encode_key,
    encode_value,
)
from pom_resa_full.memory.governance import GovernanceDecision
from pom_resa_full.memory.kv_writer import MatchedKVWriter
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState
from pom_resa_full.telemetry.traces import ReadTrace


def _trace(
    *,
    interface: str,
    occupied: list[int],
    alpha: torch.Tensor | None,
    decision: GovernanceDecision,
    injected: bool,
    layer: int,
) -> ReadTrace:
    from pom_resa_full.backbone.read_interfaces import _trace as base_trace

    return base_trace(
        interface=interface,
        occupied=occupied,
        alpha=alpha,
        decision=decision,
        injected=injected,
        layer=layer,
    )


class DualProjectedGatedResidualInterface(MemoryInterface):
    """gated_residual with separate static key and value projections.

    Query/keys use the D01F2 PCA map. Stored values are ALT-B coordinates
    reconstructed through the tied ALT-B ``W_up`` at the injection site.
    """

    variant = "gated_residual"
    name = "gated_residual_dual_projected"

    def __init__(
        self,
        spec: ReaderSpec,
        key_projection: StaticSharedProjection,
        value_projection: StaticSharedProjection,
    ) -> None:
        if key_projection.e_dim != value_projection.e_dim:
            from pom_resa_full.errors import InvalidConfigError

            raise InvalidConfigError("key and value projections must share canonical E dim")
        self.spec = spec
        self.key_projection = key_projection
        self.value_projection = value_projection

    def is_noop(self) -> bool:
        return False

    def read(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        decision: GovernanceDecision,
        *,
        decoder: object | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> MemoryReadResult:
        _ = decoder
        _ = input_ids
        if decision.source == "NONE" or decision.injection_strength == 0.0 or state.E is None:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=_trace(
                    interface=self.variant,
                    occupied=[],
                    alpha=None,
                    decision=decision,
                    injected=False,
                    layer=self.spec.injection_layer,
                ),
            )
        last = hidden[:, -1, :]
        query = self.key_projection.project_down(last)
        retrieved_e, alpha, occupied = retrieve_memory(
            query,
            state.E,
            temperature=self.spec.softmax_temperature,
            address_mode=self.spec.address_mode,
            eps=self.spec.l2_eps,
        )
        if not occupied:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=_trace(
                    interface=self.variant,
                    occupied=[],
                    alpha=alpha,
                    decision=decision,
                    injected=False,
                    layer=self.spec.injection_layer,
                ),
            )
        retrieved_h = self.value_projection.project_up(retrieved_e).to(
            device=last.device, dtype=last.dtype
        )
        injected_hidden = hidden.clone()
        injected_hidden[:, -1, :] = (
            last + self.spec.gate * decision.injection_strength * retrieved_h
        )
        return MemoryReadResult(
            hidden=injected_hidden,
            injected=True,
            source="E",
            trace=_trace(
                interface=self.variant,
                occupied=occupied,
                alpha=alpha,
                decision=decision,
                injected=True,
                layer=self.spec.injection_layer,
            ),
        )


class ProjectedGatedResidualInterface(MemoryInterface):
    """gated_residual with static down-project query and up-project value."""

    variant = "gated_residual"
    name = "gated_residual_projected"

    def __init__(self, spec: ReaderSpec, projection: StaticSharedProjection) -> None:
        self.spec = spec
        self.projection = projection

    def is_noop(self) -> bool:
        return False

    def read(
        self,
        hidden: torch.Tensor,
        state: IntegratedMemoryState,
        decision: GovernanceDecision,
        *,
        decoder: object | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> MemoryReadResult:
        _ = decoder
        _ = input_ids
        if decision.source == "NONE" or decision.injection_strength == 0.0 or state.E is None:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=_trace(
                    interface=self.variant,
                    occupied=[],
                    alpha=None,
                    decision=decision,
                    injected=False,
                    layer=self.spec.injection_layer,
                ),
            )
        last = hidden[:, -1, :]
        query = self.projection.project_down(last)
        retrieved_e, alpha, occupied = retrieve_memory(
            query,
            state.E,
            temperature=self.spec.softmax_temperature,
            address_mode=self.spec.address_mode,
            eps=self.spec.l2_eps,
        )
        if not occupied:
            return MemoryReadResult(
                hidden=hidden,
                injected=False,
                source="NONE",
                trace=_trace(
                    interface=self.variant,
                    occupied=[],
                    alpha=alpha,
                    decision=decision,
                    injected=False,
                    layer=self.spec.injection_layer,
                ),
            )
        retrieved_h = self.projection.project_up(retrieved_e).to(
            device=last.device, dtype=last.dtype
        )
        injected_hidden = hidden.clone()
        injected_hidden[:, -1, :] = (
            last + self.spec.gate * decision.injection_strength * retrieved_h
        )
        return MemoryReadResult(
            hidden=injected_hidden,
            injected=True,
            source="E",
            trace=_trace(
                interface=self.variant,
                occupied=occupied,
                alpha=alpha,
                decision=decision,
                injected=True,
                layer=self.spec.injection_layer,
            ),
        )


class ProjectedMatchedKVWriter(MatchedKVWriter):
    """Matched K/V encoder that stores canonical-E-dim keys/values."""

    variant = "matched_cue_unembed_projected"

    def __init__(self, *, value_scale: float, projection: StaticSharedProjection) -> None:
        super().__init__(value_scale=value_scale)
        self.projection = projection

    def encode_key(self, decoder: FrozenDecoder, cue_ids: torch.Tensor) -> torch.Tensor:
        key = super().encode_key(decoder, cue_ids)
        return self.projection.project_down(key).detach().cpu()

    def encode_value(self, decoder: FrozenDecoder, answer_token: int) -> torch.Tensor:
        value = super().encode_value(decoder, answer_token)
        return self.projection.project_down(value).detach().cpu()


class DualProjectedMatchedKVWriter(MatchedKVWriter):
    """F03 matched encoder with separate frozen key PCA and value ALT-B maps.

    Keys written to E are 1024-d PCA coordinates. Values written to E are
    1024-d ALT-B coordinates. Native 4096-d tensors are not returned.
    """

    variant = "matched_cue_unembed_dual_projected"

    def __init__(
        self,
        *,
        value_scale: float,
        key_projection: StaticSharedProjection,
        value_projection: StaticSharedProjection,
    ) -> None:
        super().__init__(value_scale=value_scale)
        self.key_projection = key_projection
        self.value_projection = value_projection

    def encode_key(self, decoder: FrozenDecoder, cue_ids: torch.Tensor) -> torch.Tensor:
        key = super().encode_key(decoder, cue_ids)
        encoded = self.key_projection.project_down(key).detach().cpu()
        if int(encoded.shape[-1]) != self.key_projection.e_dim:
            from pom_resa_full.errors import InvalidConfigError

            raise InvalidConfigError("dual projected key is not canonical E dim")
        return encoded

    def encode_value(self, decoder: FrozenDecoder, answer_token: int) -> torch.Tensor:
        value = super().encode_value(decoder, answer_token)
        encoded = self.value_projection.project_down(value).detach().cpu()
        if int(encoded.shape[-1]) != self.value_projection.e_dim:
            from pom_resa_full.errors import InvalidConfigError

            raise InvalidConfigError("dual projected value is not canonical E dim")
        return encoded


def build_projected_oracle_episodic(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    projection: StaticSharedProjection,
    *,
    n_slots: int,
    value_scale: float,
    key_dim: int,
    value_dim: int,
) -> EpisodicState:
    if key_dim != projection.e_dim or value_dim != projection.e_dim:
        from pom_resa_full.errors import InvalidConfigError

        raise InvalidConfigError("projected oracle E dims must match canonical E dim")
    keys = torch.zeros(n_slots, key_dim)
    values = torch.zeros(n_slots, value_dim)
    occupancy = torch.zeros(n_slots)
    strength = torch.zeros(n_slots)
    for binding in bindings:
        keys[binding.slot] = (
            projection.project_down(encode_key(decoder, binding.cue_ids())).detach().cpu()
        )
        values[binding.slot] = (
            projection.project_down(
                encode_value(decoder, binding.answer_token, value_scale=value_scale)
            )
            .detach()
            .cpu()
        )
        occupancy[binding.slot] = 1.0
        strength[binding.slot] = 1.0
    return EpisodicState(keys=keys, values=values, occupancy=occupancy, strength=strength)


def build_dual_projected_oracle_episodic(
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    key_projection: StaticSharedProjection,
    value_projection: StaticSharedProjection,
    *,
    n_slots: int,
    value_scale: float,
    key_dim: int,
    value_dim: int,
) -> EpisodicState:
    if key_dim != key_projection.e_dim or value_dim != value_projection.e_dim:
        from pom_resa_full.errors import InvalidConfigError

        raise InvalidConfigError("dual projected oracle E dims must match canonical E dim")
    keys = torch.zeros(n_slots, key_dim)
    values = torch.zeros(n_slots, value_dim)
    occupancy = torch.zeros(n_slots)
    strength = torch.zeros(n_slots)
    for binding in bindings:
        keys[binding.slot] = (
            key_projection.project_down(encode_key(decoder, binding.cue_ids())).detach().cpu()
        )
        values[binding.slot] = (
            value_projection.project_down(
                encode_value(decoder, binding.answer_token, value_scale=value_scale)
            )
            .detach()
            .cpu()
        )
        occupancy[binding.slot] = 1.0
        strength[binding.slot] = 1.0
    return EpisodicState(keys=keys, values=values, occupancy=occupancy, strength=strength)
