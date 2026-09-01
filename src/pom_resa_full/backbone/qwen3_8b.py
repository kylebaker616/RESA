"""Pinned local Qwen3-8B loader for G01-D01F2 feasibility only.

Does not replace the production Qwen3-0.6B pin in ``build_qwen3``.
Does not migrate the canonical G01 YAML backbone.
"""

from __future__ import annotations

import os
from typing import Any, cast

import torch
from torch import nn

from pom_resa_full.backbone.frozen_decoder import (
    FrozenDecoder,
    _pretrained_identity,
    resolve_dtype,
)
from pom_resa_full.config import BackboneSpec
from pom_resa_full.errors import InvalidConfigError

QWEN3_8B_MODEL_ID = "Qwen/Qwen3-8B"
QWEN3_8B_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
QWEN3_8B_TOKENIZER_REVISION = QWEN3_8B_REVISION
QWEN3_8B_HIDDEN = 4096
QWEN3_8B_LAYERS = 36
QWEN3_8B_HEADS = 32
QWEN3_8B_KV_HEADS = 8
QWEN3_8B_INNER = 12288
QWEN3_8B_VOCAB = 151936
QWEN3_8B_MAX_POSITIONS = 40960
QWEN3_8B_DTYPE_NAME = "bfloat16"
QWEN3_8B_ATTN_IMPLEMENTATION = "sdpa"
REMOTE_OPENROUTER_SEMANTIC_ID = "qwen/qwen3-8b"

KIND_QWEN3_8B = "qwen3_8b"


def pin_payload() -> dict[str, Any]:
    return {
        "repository_model_id": QWEN3_8B_MODEL_ID,
        "revision": QWEN3_8B_REVISION,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "remote_openrouter_semantic_id": REMOTE_OPENROUTER_SEMANTIC_ID,
        "hidden_size": QWEN3_8B_HIDDEN,
        "num_hidden_layers": QWEN3_8B_LAYERS,
        "num_attention_heads": QWEN3_8B_HEADS,
        "num_key_value_heads": QWEN3_8B_KV_HEADS,
        "intermediate_size": QWEN3_8B_INNER,
        "vocab_size": QWEN3_8B_VOCAB,
        "max_position_embeddings": QWEN3_8B_MAX_POSITIONS,
        "dtype": QWEN3_8B_DTYPE_NAME,
        "attention_implementation": QWEN3_8B_ATTN_IMPLEMENTATION,
        "backbone_frozen": True,
        "scientific_use_cache": False,
        "kind": KIND_QWEN3_8B,
    }


def _from_pretrained(spec: BackboneSpec, dtype: torch.dtype) -> Any:
    from transformers import AutoModelForCausalLM

    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    kwargs: dict[str, Any] = {
        "revision": spec.revision,
        "low_cpu_mem_usage": True,
        "attn_implementation": QWEN3_8B_ATTN_IMPLEMENTATION,
        "local_files_only": True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(spec.model_id, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(spec.model_id, torch_dtype=dtype, **kwargs)
    return model


def build_qwen3_8b(spec: BackboneSpec) -> FrozenDecoder:
    """Load the pinned local Qwen3-8B feasibility backbone. Weights stay frozen."""
    if spec.kind != KIND_QWEN3_8B:
        raise InvalidConfigError(
            f"build_qwen3_8b requires kind={KIND_QWEN3_8B!r}, got {spec.kind!r}"
        )
    if spec.model_id != QWEN3_8B_MODEL_ID or spec.revision != QWEN3_8B_REVISION:
        raise InvalidConfigError(
            "Qwen3-8B feasibility requires "
            f"{QWEN3_8B_MODEL_ID}@{QWEN3_8B_REVISION}, got {spec.model_id}@{spec.revision}"
        )
    if spec.device == "cuda" and not torch.cuda.is_available():
        raise InvalidConfigError("Qwen3-8B feasibility requires CUDA on this host")
    dtype = resolve_dtype(spec.dtype)
    if dtype != torch.bfloat16:
        raise InvalidConfigError("Qwen3-8B feasibility requires bfloat16; no quantization")
    model = _from_pretrained(spec, dtype)
    model.config.use_cache = False
    generation = getattr(model, "generation_config", None)
    if generation is not None:
        generation.use_cache = False
    hidden = int(model.config.hidden_size)
    vocab = int(model.config.vocab_size)
    layers = int(getattr(model.config, "num_hidden_layers", 0))
    if hidden != spec.n_embd or hidden != QWEN3_8B_HIDDEN:
        raise InvalidConfigError(f"Qwen3-8B hidden_size {hidden} != backbone.n_embd {spec.n_embd}")
    if vocab != spec.vocab_size or vocab != QWEN3_8B_VOCAB:
        raise InvalidConfigError(
            f"Qwen3-8B vocab_size {vocab} != backbone.vocab_size {spec.vocab_size}"
        )
    if layers != QWEN3_8B_LAYERS:
        raise InvalidConfigError(f"Qwen3-8B num_hidden_layers {layers} != {QWEN3_8B_LAYERS}")
    frozen = FrozenDecoder(
        cast(nn.Module, model), device=spec.device, dtype=dtype, identity="pending"
    )
    counts = frozen.parameter_counts()
    if counts["trainable"] != 0:
        raise InvalidConfigError("Qwen3-8B backbone has trainable parameters after freeze")
    frozen._checksum = _pretrained_identity(spec, counts["frozen"])
    frozen.assert_still_frozen()
    return frozen


def tokenizer_and_generation_semantics() -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        QWEN3_8B_MODEL_ID,
        revision=QWEN3_8B_TOKENIZER_REVISION,
        local_files_only=True,
    )
    template = str(getattr(tokenizer, "chat_template", "") or "")
    thinking_in_template = "enable_thinking" in template or "<think>" in template
    generation = {
        "bos_token_id": 151643,
        "do_sample": True,
        "eos_token_id": [151645, 151643],
        "pad_token_id": 151643,
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "source": "generation_config.json of the pinned snapshot",
    }
    return {
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "chat_template_present": bool(template),
        "thinking_tokens_in_tokenizer": thinking_in_template,
        "enable_thinking_in_chat_template": "enable_thinking" in template,
        "generation_config_pin": generation,
        "scientific_resa_path": {
            "uses_chat_template": False,
            "uses_generation_config_sampling": False,
            "forward": "FrozenDecoder.forward raw input_ids, use_cache=false",
            "enable_thinking_setting_used": "not_applied_scientific_raw_forward",
        },
        "remote_memtrap_bridge": {
            "semantic_id": REMOTE_OPENROUTER_SEMANTIC_ID,
            "temperature": 0.0,
            "max_tokens": 3000,
            "provider_thinking_flag": "unknown",
        },
    }
