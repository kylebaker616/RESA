"""EARLY_CONTINUOUS_MEMORY_TOKENS_V1 — ephemeral layer-0 memory embeddings.

Canonical trajectory state remains schema 0.3 {E, S}. Continuous memory
tokens and the K/V they induce are current-call only.

STATUS (G01-D01F4-RI04): candidate under test. Prior readers are not rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.qwen3_8b import QWEN3_8B_HIDDEN
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.state.schema import G01_8B_E_DIM

READER_NAME = "EARLY_CONTINUOUS_MEMORY_TOKENS_V1"
READER_FAMILY = "early_continuous_input_embeddings_v1"

MEMORY_PREFIX_TEXT = "Relevant memory:\n"
QUERY_PREFIX_TEXT = "\nCurrent query:\n"
SCAFFOLD_ID = "relevant_memory_current_query_v1"

REGISTERED_TOKEN_COUNTS: tuple[int, ...] = (1, 4, 8, 16)


def bound_row_l2(tensor: torch.Tensor, ceiling: float) -> torch.Tensor:
    """Project each last-dim row so L2 norm cannot exceed ``ceiling``.

    Applied on every injection forward. Makes it mechanically impossible for
    effective injected embedding norms to exceed the registered ceiling.
    """
    if ceiling <= 0.0:
        raise InvalidConfigError("embedding norm ceiling must be positive")
    rows = tensor.float()
    norms = torch.linalg.vector_norm(rows, dim=-1, keepdim=True)
    scale = torch.clamp(ceiling / norms.clamp_min(1.0e-12), max=1.0)
    return (rows * scale).to(dtype=tensor.dtype)


def row_l2_norms(tensor: torch.Tensor) -> torch.Tensor:
    return cast(torch.Tensor, torch.linalg.vector_norm(tensor.float(), dim=-1))


class PerTokenRMSNorm(nn.Module):
    """Shared RMSNorm applied independently to each of M tokens."""

    def __init__(self, hidden: int, *, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = float(eps)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = tokens.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight.float() * x).to(dtype=tokens.dtype)


class StaticEValueDecompressor(nn.Module):
    """Shared static E.value [1024] -> [M, 4096]. Not trajectory state."""

    def __init__(
        self,
        *,
        n_tokens: int,
        e_dim: int = G01_8B_E_DIM,
        hidden: int = QWEN3_8B_HIDDEN,
        use_rmsnorm: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if n_tokens not in REGISTERED_TOKEN_COUNTS:
            raise InvalidConfigError(f"unregistered token count {n_tokens}")
        if bias:
            raise InvalidConfigError("V1 decompressor bias is not mechanically required")
        self.n_tokens = int(n_tokens)
        self.e_dim = int(e_dim)
        self.hidden = int(hidden)
        self.linear = nn.Linear(self.e_dim, self.n_tokens * self.hidden, bias=False)
        self.rmsnorm: PerTokenRMSNorm | None
        if use_rmsnorm:
            self.rmsnorm = PerTokenRMSNorm(self.hidden)
        else:
            self.rmsnorm = None

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, e_value: torch.Tensor, *, ceiling: float) -> torch.Tensor:
        if e_value.ndim == 1:
            value = e_value.unsqueeze(0)
        else:
            value = e_value
        flat = self.linear(value.float())
        tokens = flat.view(value.shape[0], self.n_tokens, self.hidden)
        if self.rmsnorm is not None:
            tokens = self.rmsnorm(tokens)
        bound = bound_row_l2(tokens, ceiling)
        if e_value.ndim == 1:
            return bound[0]
        return bound


COMPILER_ARMS: tuple[str, ...] = ("V", "K", "KV")
COMPILER_INPUT_DIMS: dict[str, int] = {"V": G01_8B_E_DIM, "K": G01_8B_E_DIM, "KV": 2 * G01_8B_E_DIM}
COMPILER_ACTIVATION = "silu"


class NonlinearSharedCompiler(nn.Module):
    """Shared static compiler: Linear -> SiLU -> Linear -> RMSNorm -> bound_row_l2.

    Output is exactly one 4096-d continuous token (M=1). Weights are shared
    model parameters, not trajectory state. Used by G01-D01F4-RI04-D01.
    Does not rewrite the RI04 V1 linear decompressor.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        hidden: int = QWEN3_8B_HIDDEN,
        activation: str = COMPILER_ACTIVATION,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if input_dim not in {G01_8B_E_DIM, 2 * G01_8B_E_DIM}:
            raise InvalidConfigError(f"unregistered compiler input_dim {input_dim}")
        if bias:
            raise InvalidConfigError("D01 compiler bias is not prospectively justified")
        if activation != "silu":
            raise InvalidConfigError("D01 compiler activation is frozen as SiLU")
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.n_tokens = 1
        self.fc1 = nn.Linear(self.input_dim, self.hidden, bias=False)
        self.fc2 = nn.Linear(self.hidden, self.hidden, bias=False)
        self.activation = nn.SiLU()
        self.rmsnorm = PerTokenRMSNorm(self.hidden)

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, features: torch.Tensor, *, ceiling: float) -> torch.Tensor:
        if features.ndim == 1:
            x = features.unsqueeze(0)
            squeeze = True
        else:
            x = features
            squeeze = False
        if int(x.shape[-1]) != self.input_dim:
            raise InvalidConfigError(
                f"compiler expected last dim {self.input_dim}, got {int(x.shape[-1])}"
            )
        hidden = self.activation(self.fc1(x.float()))
        hidden = self.fc2(hidden)
        tokens = hidden.view(x.shape[0], self.n_tokens, self.hidden)
        tokens = self.rmsnorm(tokens)
        bound = bound_row_l2(tokens, ceiling)
        if squeeze:
            return bound[0]
        return bound


def compiler_features(arm: str, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    name = str(arm)
    if name not in COMPILER_INPUT_DIMS:
        raise InvalidConfigError(f"unregistered compiler arm {name}")
    if name == "V":
        return value
    if name == "K":
        return key
    return torch.cat([key, value], dim=-1)


@dataclass(frozen=True)
class FrozenScaffold:
    """Content-independent token embeddings around the continuous payload."""

    scaffold_id: str
    memory_prefix_text: str
    query_prefix_text: str
    memory_prefix_ids: tuple[int, ...]
    query_prefix_ids: tuple[int, ...]


def freeze_scaffold(tokenizer: Any) -> FrozenScaffold:
    mem_ids = tuple(int(x) for x in tokenizer.encode(MEMORY_PREFIX_TEXT, add_special_tokens=False))
    qry_ids = tuple(int(x) for x in tokenizer.encode(QUERY_PREFIX_TEXT, add_special_tokens=False))
    if not mem_ids or not qry_ids:
        raise InvalidConfigError("frozen memory scaffold encoded empty")
    return FrozenScaffold(
        scaffold_id=SCAFFOLD_ID,
        memory_prefix_text=MEMORY_PREFIX_TEXT,
        query_prefix_text=QUERY_PREFIX_TEXT,
        memory_prefix_ids=mem_ids,
        query_prefix_ids=qry_ids,
    )


def embed_ids(decoder: FrozenDecoder, ids: list[int] | tuple[int, ...]) -> torch.Tensor:
    tensor = torch.tensor([list(ids)], dtype=torch.long, device=decoder.device)
    return decoder.embed(tensor)


def assemble_inputs_embeds(
    decoder: FrozenDecoder,
    scaffold: FrozenScaffold,
    payload: torch.Tensor | None,
    query_ids: list[int],
    *,
    include_memory: bool,
    ceiling: float,
) -> torch.Tensor:
    """Build layer-0 embeddings. Payload is ephemeral; not returned to the caller as state."""
    query = embed_ids(decoder, query_ids)
    if not include_memory:
        return query
    if payload is None:
        raise InvalidConfigError("memory path requires a payload tensor")
    if payload.ndim != 2 or int(payload.shape[-1]) != QWEN3_8B_HIDDEN:
        raise InvalidConfigError("payload must be [M, 4096]")
    bound = bound_row_l2(payload, ceiling)
    prefix = embed_ids(decoder, scaffold.memory_prefix_ids)
    infix = embed_ids(decoder, scaffold.query_prefix_ids)
    payload_b = bound.to(device=decoder.device, dtype=prefix.dtype).unsqueeze(0)
    return torch.cat([prefix, payload_b, infix, query], dim=1)


def last_token_logits_from_embeds(
    decoder: FrozenDecoder,
    inputs_embeds: torch.Tensor,
    *,
    allow_grad: bool = False,
) -> torch.Tensor:
    out = decoder.forward_from_embeds(inputs_embeds, allow_grad=allow_grad)
    return out.logits[0, -1]


def teacher_forced_nll_from_embeds(
    decoder: FrozenDecoder,
    prefix_embeds: torch.Tensor,
    target_ids: list[int],
    *,
    allow_grad: bool = False,
) -> torch.Tensor:
    if not target_ids:
        raise InvalidConfigError("teacher-forced target is empty")
    target = torch.tensor([target_ids], dtype=torch.long, device=decoder.device)
    target_embeds = decoder.embed(target)
    full = torch.cat([prefix_embeds, target_embeds], dim=1)
    out = decoder.forward_from_embeds(full, allow_grad=allow_grad)
    prompt_len = int(prefix_embeds.shape[1])
    logits = out.logits[0, prompt_len - 1 : prompt_len - 1 + len(target_ids)]
    return torch.nn.functional.cross_entropy(logits.float(), target[0])


def mean_logprob_from_embeds(
    decoder: FrozenDecoder,
    prefix_embeds: torch.Tensor,
    target_ids: list[int],
) -> dict[str, Any]:
    if not target_ids:
        return {"mean_logprob": 0.0, "n_tokens": 0, "ok": False}
    nll = teacher_forced_nll_from_embeds(decoder, prefix_embeds, target_ids, allow_grad=False)
    mean_lp = float((-nll).item())
    return {"mean_logprob": mean_lp, "n_tokens": len(target_ids), "ok": True}


def embedding_table_norm_stats(decoder: FrozenDecoder) -> dict[str, float]:
    table = decoder.input_embedding_weight().float()
    norms = torch.linalg.vector_norm(table, dim=-1)
    sorted_n, _ = torch.sort(norms)
    n = int(sorted_n.numel())

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return float(sorted_n[idx].item())

    return {
        "n_rows": float(n),
        "mean": float(norms.mean().item()),
        "std": float(norms.std(unbiased=False).item()),
        "min": float(norms.min().item()),
        "p50": _pct(50.0),
        "p95": _pct(95.0),
        "p99": _pct(99.0),
        "max": float(norms.max().item()),
    }


def freeze_norm_ceiling(stats: dict[str, float]) -> float:
    """Mechanical ceiling: 99th percentile of frozen embedding-table row L2."""
    ceiling = float(stats["p99"])
    if ceiling <= 0.0:
        raise InvalidConfigError("embedding-table p99 ceiling is non-positive")
    return ceiling
