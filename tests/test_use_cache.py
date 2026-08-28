from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from pom_resa_full.backbone.cache_policy import (
    assert_no_kv_in_outputs,
    scientific_forward_kwargs,
)
from pom_resa_full.backbone.freeze import freeze_module
from pom_resa_full.errors import ScientificPathCacheError


def test_scientific_kwargs_force_use_cache_false() -> None:
    kwargs = scientific_forward_kwargs(input_ids=torch.tensor([[1, 2]]))
    assert kwargs["use_cache"] is False


def test_scientific_kwargs_reject_use_cache_true() -> None:
    with pytest.raises(ScientificPathCacheError, match="use_cache=False"):
        scientific_forward_kwargs(use_cache=True)


def test_scientific_kwargs_reject_past_key_values() -> None:
    with pytest.raises(ScientificPathCacheError, match="past_key_values"):
        scientific_forward_kwargs(past_key_values=("not-allowed",))


def test_assert_no_kv_rejects_populated_cache() -> None:
    with pytest.raises(ScientificPathCacheError):
        assert_no_kv_in_outputs(SimpleNamespace(past_key_values=(1,)))


def test_tiny_decoder_scientific_forward_has_no_kv() -> None:
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(
        n_layer=1,
        n_head=2,
        n_embd=16,
        vocab_size=64,
        n_positions=32,
        n_inner=32,
        use_cache=True,
    )
    model = GPT2LMHeadModel(config)
    freeze_module(model)
    input_ids = torch.randint(0, 64, (1, 6))
    outputs = model(**scientific_forward_kwargs(input_ids=input_ids, use_cache=False))
    assert_no_kv_in_outputs(outputs)
