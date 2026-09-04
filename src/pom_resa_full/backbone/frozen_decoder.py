"""Frozen decoder wrapper. Scientific path always uses use_cache=False."""

from __future__ import annotations

import hashlib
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

QWEN3_PIN_MODEL_ID = "Qwen/Qwen3-0.6B"
QWEN3_PIN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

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

    def __init__(
        self,
        module: nn.Module,
        *,
        device: str,
        dtype: torch.dtype,
        identity: str | None = None,
    ) -> None:
        freeze_module(module)
        self.module = module.to(device=device)
        if device != "cpu" or dtype != torch.float32:
            self.module = self.module.to(dtype=dtype)
        self.device = device
        self.dtype = dtype
        assert_backbone_frozen(self.module, context="FrozenDecoder")
        # Full weight hashing is reserved for tiny local chassis. Pretrained
        # pins identify the static model by (model_id, revision, frozen count).
        self._checksum = identity if identity is not None else parameter_checksum(self.module)

    @property
    def checksum(self) -> str:
        return self._checksum

    def parameter_counts(self) -> dict[str, int]:
        return count_parameters(self.module)

    def assert_still_frozen(self) -> None:
        assert_backbone_frozen(self.module, context="FrozenDecoder")

    def _last_hidden(self, outputs: Any) -> torch.Tensor:
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is not None:
            return cast(torch.Tensor, hidden)
        hidden_states = getattr(outputs, "hidden_states", None)
        if not hidden_states:
            raise InvalidConfigError("decoder did not return last_hidden_state")
        return cast(torch.Tensor, hidden_states[-1])

    def forward(self, input_ids: torch.Tensor) -> DecoderOutput:
        self.assert_still_frozen()
        ids = input_ids.to(device=self.device)
        kwargs = scientific_forward_kwargs(
            input_ids=ids,
            use_cache=False,
            output_hidden_states=True,
        )
        with torch.no_grad():
            outputs = self.module(**kwargs)
        assert_no_kv_in_outputs(outputs, context="FrozenDecoder")
        logits = cast(torch.Tensor, outputs.logits)
        return DecoderOutput(logits=logits, hidden=self._last_hidden(outputs))

    def decode_logits(self, hidden: torch.Tensor, *, allow_grad: bool = False) -> torch.Tensor:
        """Map last-layer hidden states through the frozen LM head.

        ``allow_grad`` is training-only (DirectEOpt / sidecar). Backbone weights
        remain frozen; the graph may flow to injected memory tensors.
        """
        self.assert_still_frozen()
        head = getattr(self.module, "lm_head", None)
        if head is None:
            raise InvalidConfigError("decoder has no lm_head")
        hidden_dev = hidden.to(device=self.device)
        if allow_grad:
            return cast(torch.Tensor, head(hidden_dev))
        with torch.no_grad():
            return cast(torch.Tensor, head(hidden_dev))

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings for ephemeral prefix construction. Not canonical state."""
        self.assert_still_frozen()
        ids = input_ids.to(device=self.device)
        getter = getattr(self.module, "get_input_embeddings", None)
        if not callable(getter):
            raise InvalidConfigError("decoder has no get_input_embeddings")
        table = getter()
        if table is None:
            raise InvalidConfigError("decoder input embedding table is missing")
        with torch.no_grad():
            return cast(torch.Tensor, table(ids))

    def input_embedding_weight(self) -> torch.Tensor:
        """Frozen input-embedding table [vocab, hidden]."""
        self.assert_still_frozen()
        getter = getattr(self.module, "get_input_embeddings", None)
        if not callable(getter):
            raise InvalidConfigError("decoder has no get_input_embeddings")
        table = getter()
        if table is None:
            raise InvalidConfigError("decoder input embedding table is missing")
        return cast(torch.Tensor, table.weight.detach())

    def unembedding_weight(self) -> torch.Tensor:
        """Frozen LM-head weight [vocab, hidden]. Used only by the oracle builder."""
        self.assert_still_frozen()
        head = getattr(self.module, "lm_head", None)
        if head is None:
            raise InvalidConfigError("decoder has no lm_head")
        return cast(torch.Tensor, head.weight.detach())

    def _enable_input_checkpointing(self) -> None:
        """Checkpoint activations so grads can reach injected embeds."""
        enable = getattr(self.module, "gradient_checkpointing_enable", None)
        if not callable(enable):
            return
        try:
            enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            enable()

    def _disable_input_checkpointing(self) -> None:
        disable = getattr(self.module, "gradient_checkpointing_disable", None)
        if callable(disable):
            disable()

    def forward_from_embeds(
        self, inputs_embeds: torch.Tensor, *, allow_grad: bool = False
    ) -> DecoderOutput:
        """Scientific-path forward from embeddings (ephemeral prefix; no KV cache).

        ``allow_grad`` is training-only (DirectTokenOpt / decompressor). Backbone
        weights remain frozen; the graph may flow to injected embedding tensors.
        Gradient checkpointing is enabled only on that path so an 8B backward
        can fit; inference stays a plain no-grad forward.
        """
        self.assert_still_frozen()
        embeds = inputs_embeds.to(device=self.device)
        attn = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        kwargs = scientific_forward_kwargs(
            inputs_embeds=embeds,
            attention_mask=attn,
            use_cache=False,
            output_hidden_states=not allow_grad,
        )
        if allow_grad:
            was_training = bool(self.module.training)
            self._enable_input_checkpointing()
            self.module.train(True)
            try:
                self.assert_still_frozen()
                outputs = self.module(**kwargs)
            finally:
                self.module.train(was_training)
                self._disable_input_checkpointing()
                self.module.eval()
            logits = cast(torch.Tensor, outputs.logits)
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None:
                hidden = logits
            assert_no_kv_in_outputs(outputs, context="FrozenDecoder.forward_from_embeds")
            return DecoderOutput(logits=logits, hidden=cast(torch.Tensor, hidden))
        with torch.no_grad():
            outputs = self.module(**kwargs)
        assert_no_kv_in_outputs(outputs, context="FrozenDecoder.forward_from_embeds")
        logits = cast(torch.Tensor, outputs.logits)
        return DecoderOutput(logits=logits, hidden=self._last_hidden(outputs))

    def hidden_dim(self) -> int:
        weight = self.unembedding_weight()
        return int(weight.shape[1])

    def state_dict(self) -> dict[str, Any]:
        return {k: v.detach().cpu() for k, v in self.module.state_dict().items()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.module.load_state_dict(state_dict)
        freeze_module(self.module)
        self._checksum = parameter_checksum(self.module)
        self.assert_still_frozen()


def _pretrained_identity(spec: BackboneSpec, frozen_count: int) -> str:
    payload = f"{spec.model_id}\n{spec.revision}\n{spec.dtype}\n{frozen_count}".encode()
    return hashlib.sha256(payload).hexdigest()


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


def build_qwen3(spec: BackboneSpec) -> FrozenDecoder:
    """Load the pinned Qwen3-0.6B development backbone. Weights stay frozen."""
    if spec.kind != "qwen3":
        raise InvalidConfigError(f"build_qwen3 requires kind='qwen3', got {spec.kind!r}")
    if spec.model_id != QWEN3_PIN_MODEL_ID or spec.revision != QWEN3_PIN_REVISION:
        raise InvalidConfigError(
            "Qwen qualification requires "
            f"{QWEN3_PIN_MODEL_ID}@{QWEN3_PIN_REVISION}, "
            f"got {spec.model_id}@{spec.revision}"
        )
    if spec.device == "mps" and not torch.backends.mps.is_available():
        raise InvalidConfigError("Qwen3-0.6B requires MPS on this host")
    if spec.device == "cuda" and not torch.cuda.is_available():
        raise InvalidConfigError("Qwen3-0.6B requires CUDA on this host")
    from transformers import AutoModelForCausalLM

    dtype = resolve_dtype(spec.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    generation = getattr(model, "generation_config", None)
    if generation is not None:
        generation.use_cache = False
    hidden = int(model.config.hidden_size)
    vocab = int(model.config.vocab_size)
    if hidden != spec.n_embd:
        raise InvalidConfigError(f"Qwen hidden_size {hidden} != backbone.n_embd {spec.n_embd}")
    if vocab != spec.vocab_size:
        raise InvalidConfigError(
            f"Qwen vocab_size {vocab} != backbone.vocab_size {spec.vocab_size}"
        )
    frozen = FrozenDecoder(
        cast(nn.Module, model), device=spec.device, dtype=dtype, identity="pending"
    )
    counts = frozen.parameter_counts()
    if counts["trainable"] != 0:
        raise InvalidConfigError("Qwen backbone has trainable parameters after freeze")
    frozen._checksum = _pretrained_identity(spec, counts["frozen"])
    frozen.assert_still_frozen()
    return frozen


def build_decoder(spec: BackboneSpec) -> FrozenDecoder:
    if spec.kind == "tiny_gpt2":
        return build_tiny_gpt2(spec)
    if spec.kind == "qwen3":
        return build_qwen3(spec)
    raise InvalidConfigError(f"unsupported backbone.kind {spec.kind!r}")
