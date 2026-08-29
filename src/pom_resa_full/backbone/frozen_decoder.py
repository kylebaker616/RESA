"""Frozen decoder wrapper. Scientific path always uses use_cache=False."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from pom_resa_full.backbone.cache_policy import assert_no_kv_in_outputs, scientific_forward_kwargs
from pom_resa_full.backbone.freeze import (
    assert_backbone_frozen,
    count_parameters,
    freeze_module,
    parameter_checksum,
)
from pom_resa_full.config import BackboneSpec
from pom_resa_full.errors import InvalidConfigError

DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def resolve_dtype(name: str) -> torch.dtype:
    dtype = DTYPE_MAP.get(name)
    if dtype is None:
        raise InvalidConfigError(f"unsupported dtype {name!r}")
    return dtype


@dataclass
class DecoderOutput:
    logits: torch.Tensor
    hidden: torch.Tensor


class FrozenDecoder:
    """Frozen decoder-only LM used as the v1 backbone."""

    def __init__(self, module: nn.Module, *, device: str, dtype: torch.dtype) -> None:
        freeze_module(module)
        self.module = module.to(device=device)
        if device != "cpu" or dtype != torch.float32:
            self.module = self.module.to(dtype=dtype)
        self.device = device
        self.dtype = dtype
        assert_backbone_frozen(self.module, context="FrozenDecoder")
        self._checksum = parameter_checksum(self.module)

    @property
    def checksum(self) -> str:
        return self._checksum

    def parameter_counts(self) -> dict[str, int]:
        return count_parameters(self.module)

    def assert_still_frozen(self) -> None:
        assert_backbone_frozen(self.module, context="FrozenDecoder")
        current = parameter_checksum(self.module)
        if current != self._checksum:
            raise InvalidConfigError("backbone parameter checksum changed; freeze violated")

    def forward(self, input_ids: torch.Tensor) -> DecoderOutput:
        self.assert_still_frozen()
        ids = input_ids.to(device=self.device)
        kwargs = scientific_forward_kwargs(
            input_ids=ids,
            use_cache=False,
            output_hidden_states=True,
        )
        outputs = self.module(**kwargs)
        assert_no_kv_in_outputs(outputs, context="FrozenDecoder")
        logits = cast(torch.Tensor, outputs.logits)
        hidden_states = outputs.hidden_states
        if not hidden_states:
            raise InvalidConfigError("decoder did not return hidden_states")
        hidden = cast(torch.Tensor, hidden_states[-1])
        return DecoderOutput(logits=logits, hidden=hidden)

    def state_dict(self) -> dict[str, Any]:
        return {k: v.detach().cpu() for k, v in self.module.state_dict().items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.module.load_state_dict(state_dict)
        freeze_module(self.module)
        self._checksum = parameter_checksum(self.module)
        self.assert_still_frozen()


def build_tiny_gpt2(spec: BackboneSpec) -> FrozenDecoder:
    torch.manual_seed(spec.seed)
    if spec.n_embd % spec.n_head != 0:
        raise InvalidConfigError("n_embd must be divisible by n_head")
    config = GPT2Config(
        n_layer=spec.n_layer,
        n_head=spec.n_head,
        n_embd=spec.n_embd,
        vocab_size=spec.vocab_size,
        n_positions=spec.n_positions,
        n_inner=spec.n_inner,
        use_cache=False,
        attn_pdrop=0.0,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    model = GPT2LMHeadModel(config)  # type: ignore[no-untyped-call]
    dtype = resolve_dtype(spec.dtype)
    return FrozenDecoder(model, device=spec.device, dtype=dtype)
