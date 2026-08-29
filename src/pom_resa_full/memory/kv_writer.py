"""Amortized K/V encoder for F03 episodic writes.

Matched encoder (GMem-like): EncodeKey is the frozen cue last-hidden used by
the qualified reader query; EncodeValue is the sealed unit-unembed payload.
This is invoked at write time from the current write event, not by the
experimenter oracle installer.
"""

from __future__ import annotations

import torch

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import encode_key, encode_value
from pom_resa_full.memory.contracts import VARIANT_NOOP


class MatchedKVWriter:
    """Closed-form matched K/V encoder. No learned parameters."""

    name = "kv_writer"
    variant = "matched_cue_unembed"

    def __init__(self, *, value_scale: float) -> None:
        if value_scale <= 0.0:
            raise InvalidConfigError("writer value_scale must be > 0")
        self.value_scale = float(value_scale)

    def is_noop(self) -> bool:
        return False

    def encode_key(self, decoder: FrozenDecoder, cue_ids: torch.Tensor) -> torch.Tensor:
        return encode_key(decoder, cue_ids)

    def encode_value(self, decoder: FrozenDecoder, answer_token: int) -> torch.Tensor:
        return encode_value(decoder, answer_token, value_scale=self.value_scale)

    def parameters(self) -> list[torch.nn.Parameter]:
        return []


class NoOpKVWriter:
    name = "kv_writer"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return True

    def encode_key(self, decoder: FrozenDecoder, cue_ids: torch.Tensor) -> torch.Tensor:
        raise InvalidConfigError("NoOpKVWriter cannot encode keys")

    def encode_value(self, decoder: FrozenDecoder, answer_token: int) -> torch.Tensor:
        raise InvalidConfigError("NoOpKVWriter cannot encode values")

    def parameters(self) -> list[torch.nn.Parameter]:
        return []
