"""RESA v0.1.6 low-complexity read interfaces (F02).

Authorized candidates, all 0 trainable parameters:
(a) gated_residual — fixed-layer gated residual/readback
(b) cross_attention — small parallel cross-attention/memory branch
(c) kv_prefix — ephemeral memory-derived K/V prefix

Synthesized prefix tensors are current-forward only and must be destroyed
at the accepted boundary; only canonical E crosses transitions.

STATUS (G01-D01F4-RI01): the final post-RMSNorm / pre-``lm_head`` gated-residual
injection family in this module is ``LEGACY_R01_READER``. Its historical
arbitrary single-token R01/E01/C01/S01/M01 evidence remains valid and is not
rewritten, but it is no longer the active candidate for rich semantic RESA
(entry finding ``FINAL_LMHEAD_READER_SEMANTIC_EXPRESSIVITY_FAILURE``). The code
is retained, not deleted. ``CROSS_ATTENTION_READER_V1`` (RI01) is
``NOT_ADOPTED``. ``STRUCTURED_READBACK_V2`` is ``NOT_ADOPTED``.
``EPHEMERAL_MEMORY_DERIVED_KV_V1`` remains
``NATIVE_MEMORY_KV_INTERFACE_NOT_QUALIFIED`` (RI03; not rewritten).
G01-D01F4-RI04 tests ``EARLY_CONTINUOUS_MEMORY_TOKENS_V1`` in
:mod:`pom_resa_full.backbone.early_continuous_memory` as the next
reader candidate. Reader paths are never run simultaneously.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, cast

import torch
import torch.nn.functional as F

from pom_resa_full.backbone.frozen_decoder import DecoderOutput
from pom_resa_full.backbone.memory_interface import MemoryInterface, MemoryReadResult
from pom_resa_full.config import ReaderSpec
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.governance import GovernanceDecision
from pom_resa_full.state.schema import EpisodicState, IntegratedMemoryState
from pom_resa_full.telemetry.traces import ReadTrace

LEGACY_R01_READER_STATUS = "LEGACY_R01_READER"
LEGACY_R01_READER_FAMILY = "final_post_rmsnorm_pre_lm_head_gated_residual"
LEGACY_R01_READER_SUCCESSOR = "CROSS_ATTENTION_READER_V1"

ADDRESS_MODE_RAW_DOT_SOFTMAX = "raw_dot_softmax"
ADDRESS_MODE_COSINE_SOFTMAX_V1 = "cosine_softmax_v1"
ADDRESS_MODE_COSINE_TOP1_V1 = "cosine_top1_v1"
L2_EPS_DEFAULT = 1.0e-12
TIE_RULE_LOWEST_INDEX = "lowest_occupied_slot_index"


class DecoderReadView(Protocol):
    def decode_logits(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor: ...

    def forward_from_embeds(self, inputs_embeds: torch.Tensor) -> DecoderOutput: ...


def occupied_indices(state: EpisodicState) -> list[int]:
    occ = state.occupancy.detach().cpu()
    return [i for i in range(int(occ.numel())) if float(occ[i].item()) > 0.0]


def content_addressed_mix(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Softmax mix of occupied slots. query: [B, D], keys/values: [N, D]."""
    keys = episodic.keys.to(device=query.device, dtype=query.dtype)
    values = episodic.values.to(device=query.device, dtype=query.dtype)
    occ = episodic.occupancy.to(device=query.device)
    occupied = occupied_indices(episodic)
    if not occupied:
        zeros = torch.zeros_like(query)
        empty = torch.zeros(query.shape[0], keys.shape[0], device=query.device, dtype=query.dtype)
        return zeros, empty, []
    dim = query.shape[-1]
    if keys.shape[-1] != dim or values.shape[-1] != dim:
        raise InvalidConfigError("oracle reader requires key_dim == value_dim == hidden_dim")
    scale = math.sqrt(dim) * temperature
    scores = query @ keys.transpose(0, 1) / scale
    mask = occ <= 0
    scores = scores.masked_fill(mask.unsqueeze(0), torch.finfo(scores.dtype).min)
    alpha = torch.softmax(scores, dim=-1)
    retrieved = alpha @ values
    return retrieved, alpha, occupied


def _l2_normalize_rows(tensor: torch.Tensor, *, eps: float) -> torch.Tensor:
    """L2-normalize last dim in a float32 workspace. Transient; not persistent state."""
    x = tensor.float()
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    normalized: torch.Tensor = x / norms.clamp_min(eps)
    return normalized


def cosine_matrix(
    query: torch.Tensor,
    keys: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Pairwise cosine in float32: (B, D) x (N, D) -> (B, N)."""
    q_hat = _l2_normalize_rows(query, eps=eps)
    k_hat = _l2_normalize_rows(keys, eps=eps)
    return q_hat @ k_hat.transpose(0, 1)


def cosine_softmax_mix(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    temperature: float,
    eps: float = L2_EPS_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Candidate A: L2-normalized cosine / T softmax mix. No sqrt(hidden_dim)."""
    keys = episodic.keys.to(device=query.device)
    values = episodic.values.to(device=query.device)
    occ = episodic.occupancy.to(device=query.device)
    occupied = occupied_indices(episodic)
    n = int(keys.shape[0])
    if not occupied:
        zeros = torch.zeros_like(query)
        empty = torch.zeros(query.shape[0], n, device=query.device, dtype=torch.float32)
        return zeros, empty, []
    dim = query.shape[-1]
    if keys.shape[-1] != dim or values.shape[-1] != dim:
        raise InvalidConfigError("oracle reader requires key_dim == value_dim == hidden_dim")
    if temperature <= 0.0:
        raise InvalidConfigError("cosine_softmax_v1 temperature must be > 0")
    scores = cosine_matrix(query, keys, eps=eps) / temperature
    mask = occ <= 0
    scores = scores.masked_fill(mask.unsqueeze(0), torch.finfo(scores.dtype).min)
    alpha = torch.softmax(scores, dim=-1)
    retrieved = (alpha @ values.float()).to(dtype=query.dtype)
    return retrieved, alpha, occupied


def cosine_top1_select(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    eps: float = L2_EPS_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Candidate B: L2-normalized cosine argmax. Ties: lowest occupied slot index."""
    keys = episodic.keys.to(device=query.device)
    values = episodic.values.to(device=query.device)
    occ = episodic.occupancy.to(device=query.device)
    occupied = occupied_indices(episodic)
    n = int(keys.shape[0])
    batch = int(query.shape[0])
    if not occupied:
        zeros = torch.zeros_like(query)
        empty = torch.zeros(batch, n, device=query.device, dtype=torch.float32)
        return zeros, empty, []
    dim = query.shape[-1]
    if keys.shape[-1] != dim or values.shape[-1] != dim:
        raise InvalidConfigError("oracle reader requires key_dim == value_dim == hidden_dim")
    scores = cosine_matrix(query, keys, eps=eps)
    mask = occ <= 0
    scores = scores.masked_fill(mask.unsqueeze(0), torch.finfo(scores.dtype).min)
    selected = scores.argmax(dim=-1)
    alpha = F.one_hot(selected, num_classes=n).to(dtype=torch.float32)
    retrieved = values.float()[selected].to(dtype=query.dtype)
    return retrieved, alpha, occupied


@dataclass(frozen=True)
class CandidateSelection:
    """Top-k slot choice from occupied keys only. Does not read E.values."""

    occupied: tuple[int, ...]
    selected_slot: int | None
    top1_score: float
    top2_score: float
    score_margin: float
    scores: torch.Tensor


def select_candidate_without_values(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    eps: float = L2_EPS_DEFAULT,
) -> CandidateSelection:
    """Score occupied keys and select top-1 without indexing E.values.

    This is the G01 pre-injection retrieval surface. Value injection remains a
    later, separately authorized step. Ties use lowest occupied slot index via
    argmax on the masked cosine matrix (same rule as cosine_top1_v1).
    """
    keys = episodic.keys.to(device=query.device)
    occ = episodic.occupancy.to(device=query.device)
    occupied = tuple(occupied_indices(episodic))
    n = int(keys.shape[0])
    if query.ndim == 1:
        query_b = query.unsqueeze(0)
    elif query.ndim == 3:
        query_b = query[:, -1, :]
    else:
        query_b = query
    if not occupied:
        empty = torch.zeros(n, device=query.device, dtype=torch.float32)
        return CandidateSelection(
            occupied=(),
            selected_slot=None,
            top1_score=0.0,
            top2_score=0.0,
            score_margin=0.0,
            scores=empty,
        )
    scores = cosine_matrix(query_b, keys, eps=eps)[0]
    mask = occ <= 0
    scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    finite = scores[torch.isfinite(scores)]
    ranked = torch.sort(finite, descending=True).values
    top1 = float(ranked[0].item()) if int(ranked.numel()) else 0.0
    top2 = float(ranked[1].item()) if int(ranked.numel()) > 1 else 0.0
    selected = int(scores.argmax(dim=-1).item()) if int(finite.numel()) else None
    return CandidateSelection(
        occupied=occupied,
        selected_slot=selected,
        top1_score=top1,
        top2_score=top2,
        score_margin=float(top1 - top2) if int(ranked.numel()) > 1 else 0.0,
        scores=scores.detach(),
    )


DEPLOYED_K_CANDIDATES: tuple[int, ...] = (2, 4, 8)
MAX_DEPLOYED_TOPK = 8


@dataclass(frozen=True)
class RankedCandidate:
    """One key-side candidate. Does not carry E.values."""

    slot_id: int
    rank: int
    retrieval_score: float
    slot_status_code: int | None
    key: torch.Tensor


@dataclass(frozen=True)
class TopKCandidateSet:
    """Bounded key-side retrieval set. Ephemeral. Does not read E.values."""

    k: int
    occupied: tuple[int, ...]
    candidates: tuple[RankedCandidate, ...]
    scores: torch.Tensor

    @property
    def eligible_slots(self) -> frozenset[int]:
        return frozenset(int(c.slot_id) for c in self.candidates)

    @property
    def selected_slot(self) -> int | None:
        return int(self.candidates[0].slot_id) if self.candidates else None


def assert_deployed_topk_bounded(k: int) -> None:
    """Fail closed: the deployed candidate may not use unbounded or k>8 search."""
    if int(k) > MAX_DEPLOYED_TOPK:
        raise InvalidConfigError(
            f"deployed top-k {k} exceeds bound {MAX_DEPLOYED_TOPK}; do not silently use k=32"
        )
    if int(k) not in DEPLOYED_K_CANDIDATES:
        raise InvalidConfigError(f"deployed top-k must be one of {DEPLOYED_K_CANDIDATES}, got {k}")


def _query_row(query: torch.Tensor) -> torch.Tensor:
    if query.ndim == 1:
        return query.unsqueeze(0)
    if query.ndim == 3:
        return query[:, -1, :]
    return query


def select_topk_candidates_without_values(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    k: int,
    eps: float = L2_EPS_DEFAULT,
) -> TopKCandidateSet:
    """Rank occupied keys and return a bounded top-k set without indexing E.values.

    Ties break by lowest occupied slot index, matching cosine_top1_v1. Candidate
    keys are detached clones for ephemeral governance inspection. E.values are
    never indexed.
    """
    if int(k) < 1:
        raise InvalidConfigError("top-k must be >= 1")
    keys = episodic.keys.to(device=query.device)
    occ = episodic.occupancy.to(device=query.device)
    occupied = tuple(occupied_indices(episodic))
    n = int(keys.shape[0])
    query_b = _query_row(query)
    if not occupied:
        empty = torch.zeros(n, device=query.device, dtype=torch.float32)
        return TopKCandidateSet(k=int(k), occupied=(), candidates=(), scores=empty)
    scores = cosine_matrix(query_b, keys, eps=eps)[0]
    mask = occ <= 0
    scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    ordered = sorted(
        occupied,
        key=lambda slot: (-float(scores[int(slot)].item()), int(slot)),
    )
    take = ordered[: int(k)]
    status_tensor = episodic.slot_status
    candidates: list[RankedCandidate] = []
    for rank, slot in enumerate(take, start=1):
        status_code: int | None = None
        if status_tensor is not None:
            status_code = int(status_tensor[int(slot)].item())
        candidates.append(
            RankedCandidate(
                slot_id=int(slot),
                rank=int(rank),
                retrieval_score=float(scores[int(slot)].item()),
                slot_status_code=status_code,
                key=keys[int(slot)].detach().float().cpu().contiguous(),
            )
        )
    return TopKCandidateSet(
        k=int(k),
        occupied=occupied,
        candidates=tuple(candidates),
        scores=scores.detach(),
    )


def retrieve_memory(
    query: torch.Tensor,
    episodic: EpisodicState,
    *,
    temperature: float,
    address_mode: str,
    eps: float = L2_EPS_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Dispatch historical and F02-R01 addressers. Default preserves raw-dot softmax."""
    if address_mode == ADDRESS_MODE_RAW_DOT_SOFTMAX:
        return content_addressed_mix(query, episodic, temperature=temperature)
    if address_mode == ADDRESS_MODE_COSINE_SOFTMAX_V1:
        return cosine_softmax_mix(query, episodic, temperature=temperature, eps=eps)
    if address_mode == ADDRESS_MODE_COSINE_TOP1_V1:
        return cosine_top1_select(query, episodic, eps=eps)
    raise InvalidConfigError(f"unknown address_mode {address_mode!r}")


def _trace(
    *,
    interface: str,
    occupied: list[int],
    alpha: torch.Tensor | None,
    decision: GovernanceDecision,
    injected: bool,
    layer: int,
) -> ReadTrace:
    selected: list[int] = []
    similarity: float | None = None
    if alpha is not None and occupied:
        idx = int(alpha[0].argmax().item())
        selected = [idx]
        similarity = float(alpha[0, idx].item())
    source = decision.source if injected else "NONE"
    return ReadTrace(
        candidate_slots=occupied,
        candidate_sources=["E"] if occupied else [],
        content_similarity=similarity,
        context_score=None,
        trust_score=decision.trust,
        null_score=0.0 if injected else 1.0,
        selected_source=source,
        selected_slots=selected,
        injection_strength=decision.injection_strength if injected else 0.0,
        injection_layer=layer if injected else None,
        interface=interface,
    )


class GatedResidualInterface(MemoryInterface):
    """(a) Last-token residual: h <- h + g * mix(V). Identity projections."""

    variant = "gated_residual"
    name = "gated_residual"

    def __init__(self, spec: ReaderSpec) -> None:
        self.spec = spec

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
        query = hidden[:, -1, :]
        retrieved, alpha, occupied = retrieve_memory(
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
        injected_hidden = hidden.clone()
        injected_hidden[:, -1, :] = query + self.spec.gate * decision.injection_strength * retrieved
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


class CrossAttentionInterface(MemoryInterface):
    """(b) Parallel single-query cross-attention branch over occupied slots."""

    variant = "cross_attention"
    name = "cross_attention"

    def __init__(self, spec: ReaderSpec) -> None:
        self.spec = spec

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
        query = hidden[:, -1:, :]
        keys = state.E.keys.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(0)
        values = state.E.values.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(0)
        occupied = occupied_indices(state.E)
        if not occupied:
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
        # Identity in-projections; occupancy mask on keys.
        occ = state.E.occupancy.to(device=hidden.device)
        key_padding = occ <= 0
        n_heads = self.spec.n_heads
        dim = hidden.shape[-1]
        if dim % n_heads != 0:
            raise InvalidConfigError("hidden dim must be divisible by reader.n_heads")
        # Manual multi-head split of identity Q/K/V.
        head_dim = dim // n_heads
        q = query.view(query.shape[0], 1, n_heads, head_dim).transpose(1, 2)
        k = keys.view(keys.shape[0], keys.shape[1], n_heads, head_dim).transpose(1, 2)
        v = values.view(values.shape[0], values.shape[1], n_heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (
            math.sqrt(head_dim) * self.spec.softmax_temperature
        )
        scores = scores.masked_fill(key_padding.view(1, 1, 1, -1), torch.finfo(scores.dtype).min)
        alpha_heads = torch.softmax(scores, dim=-1)
        attended = torch.matmul(alpha_heads, v)
        attended = attended.transpose(1, 2).contiguous().view(query.shape[0], 1, dim)
        # Mean attention over heads for telemetry.
        alpha = alpha_heads.mean(dim=1).squeeze(1)
        injected_hidden = hidden.clone()
        injected_hidden[:, -1:, :] = query + self.spec.gate * decision.injection_strength * attended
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


class KvPrefixInterface(MemoryInterface):
    """(c) Ephemeral prefix: occupied V rows prepended as embeddings, then re-forward."""

    variant = "kv_prefix"
    name = "kv_prefix"

    def __init__(self, spec: ReaderSpec) -> None:
        self.spec = spec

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
        if (
            decision.source == "NONE"
            or decision.injection_strength == 0.0
            or state.E is None
            or decoder is None
            or input_ids is None
        ):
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
        occupied = occupied_indices(state.E)
        if not occupied:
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
        prefix = state.E.values[occupied].to(device=hidden.device, dtype=hidden.dtype)
        prefix = prefix.unsqueeze(0) * (self.spec.gate * decision.injection_strength)
        view = cast(DecoderReadView, decoder)
        token_embeds = view.embed(input_ids)
        full = torch.cat([prefix, token_embeds], dim=1)
        decoded = view.forward_from_embeds(full)
        # Drop prefix positions; keep current-input hidden.
        n_prefix = prefix.shape[1]
        kept = decoded.hidden[:, n_prefix:, :]
        # Content similarity: mean cosine of last hidden vs occupied values.
        last = F.normalize(kept[:, -1, :], dim=-1)
        vals = F.normalize(state.E.values[occupied].to(last.device, last.dtype), dim=-1)
        sims = last @ vals.transpose(0, 1)
        alpha = torch.softmax(sims / self.spec.softmax_temperature, dim=-1)
        return MemoryReadResult(
            hidden=kept,
            injected=True,
            source="E",
            logits=decoded.logits[:, n_prefix:, :],
            ephemeral_prefix=prefix,
            trace=_trace(
                interface=self.variant,
                occupied=occupied,
                alpha=alpha,
                decision=decision,
                injected=True,
                layer=self.spec.injection_layer,
            ),
        )


def build_memory_interface(spec: ReaderSpec) -> MemoryInterface:
    if spec.interface == "noop":
        from pom_resa_full.backbone.memory_interface import NoOpMemoryInterface

        return NoOpMemoryInterface()
    if spec.interface == "gated_residual":
        return GatedResidualInterface(spec)
    if spec.interface == "cross_attention":
        return CrossAttentionInterface(spec)
    if spec.interface == "kv_prefix":
        return KvPrefixInterface(spec)
    raise InvalidConfigError(f"unknown reader.interface {spec.interface!r}")


INTERFACE_COMPLEXITY: dict[str, tuple[int, int]] = {
    "gated_residual": (0, 0),
    "cross_attention": (0, 1),
    "kv_prefix": (0, 2),
}


def complexity_rank(name: str) -> tuple[int, int, str]:
    params, extra = INTERFACE_COMPLEXITY.get(name, (99, 99))
    return (params, extra, name)
