"""EPHEMERAL_MEMORY_DERIVED_KV_V1: native self-attention memory prefix.

Persistent compact E participates *inside* frozen Qwen self-attention at one
selected decoder layer. Occupied slots become ephemeral K/V concatenated to
the current-call token K/V *after* ordinary token keys receive RoPE
(position-neutral / identity / zero-phase memory keys). The ordinary Qwen
attention operation then consumes ``K_total = [K_mem ; K_current]`` and
``V_total = [V_mem ; V_current]``.

No learned ``Wq_mem``. No external cross-attention branch. No new attention
equation. Frozen ``q_proj`` / ``k_proj`` / ``v_proj`` / ``o_proj``, head
structure, qk RMSNorm, and the pinned attention implementation are reused.

Memory-derived K/V exist only during the current forward. They are not
written into ``past_key_values``. Ordinary current-call generation KV remains
current-call only. Canonical trajectory state remains exactly ``{E, S}``.

``EPHEMERAL_MEMORY_DERIVED_KV_V1`` is the RI03 candidate. Historical
``LEGACY_R01_READER`` remains historical. ``CROSS_ATTENTION_READER_V1`` and
``STRUCTURED_READBACK_V2`` remain ``NOT_ADOPTED``. Reader paths are never
run simultaneously.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError

READER_NAME = "EPHEMERAL_MEMORY_DERIVED_KV_V1"
READER_FAMILY = "ephemeral_memory_derived_kv_prefix"
LEGACY_READER_NAME = "LEGACY_R01_READER"
CROSS_ATTENTION_READER_NAME = "CROSS_ATTENTION_READER_V1"
CROSS_ATTENTION_STATUS = "NOT_ADOPTED"
STRUCTURED_READBACK_READER_NAME = "STRUCTURED_READBACK_V2"
STRUCTURED_READBACK_STATUS = "NOT_ADOPTED"

PRIMARY_LAYER = 20
FALLBACK_LAYER = 28
INSERTION_LAYERS: tuple[int, ...] = (PRIMARY_LAYER, FALLBACK_LAYER)
INSERTION_LAYER_ROLES: dict[int, str] = {PRIMARY_LAYER: "MIDDLE", FALLBACK_LAYER: "LATE-MIDDLE"}
FORBIDDEN_LAYERS: tuple[int, ...] = (12,)

QWEN3_8B_HEAD_DIM = 128
QWEN3_8B_KV_HEADS = 8
D_KV_TOTAL = QWEN3_8B_KV_HEADS * QWEN3_8B_HEAD_DIM

VALUE_PATH_ZERO_PARAM = "frozen_pca_altb_qwen_kv_proj"
VALUE_PATH_ADAPTER = "linear_1024_to_d_kv_total"
NATIVE_PATH = "native_layer_attention_head_space"

ROPE_POLICY = (
    "position_neutral_post_rope_concat: K_mem / V_mem are concatenated after "
    "ordinary token keys receive RoPE; memory keys are identity/zero-phase "
    "(no fake historical token positions)"
)

INIT_KIND = "declared_scaled_normal_linear_bridge_v1"
INIT_SEED = 72_700
RMS_EPS = 1.0e-6

STATIC_PARAM_NAMES_UNTRAINED: tuple[str, ...] = ()
STATIC_PARAM_NAMES_ADAPTER: tuple[str, ...] = (
    "bridge.key_bridge.weight",
    "bridge.value_bridge.weight",
)

EPHEMERAL_TENSOR_NAMES: tuple[str, ...] = (
    "K_mem",
    "V_mem",
    "k_hidden",
    "v_hidden",
    "memory_attention_mask_prefix",
    "current_call_attention_kv",
)

_BOUND_ATTRS: tuple[str, ...] = (
    "_bound_k_mem",
    "_bound_v_mem",
    "_bound_keys",
    "_bound_values",
    "_bound_occupancy",
)


@dataclass
class MemoryKVTelemetry:
    """Research telemetry for one forward. Never canonical state."""

    n_occupied: int = 0
    n_memory_keys: int = 0
    applied: bool = False
    source: str = "none"
    k_mem_norm: float = 0.0
    v_mem_norm: float = 0.0
    # Attention-weight diagnostics (set when capture_attention_weights=True)
    memory_attention_mass: float = 0.0
    max_memory_attention_weight: float = 0.0
    ordinary_attention_mass: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_occupied": self.n_occupied,
            "n_memory_keys": self.n_memory_keys,
            "applied": self.applied,
            "source": self.source,
            "k_mem_norm": self.k_mem_norm,
            "v_mem_norm": self.v_mem_norm,
            "memory_attention_mass": self.memory_attention_mass,
            "max_memory_attention_weight": self.max_memory_attention_weight,
            "ordinary_attention_mass": self.ordinary_attention_mass,
        }


def occupied_indices(occupancy: torch.Tensor) -> list[int]:
    occ = occupancy.detach().reshape(-1).float()
    return [i for i in range(int(occ.numel())) if float(occ[i].item()) > 0.0]


def attention_module(module: nn.Module, layer_index: int) -> nn.Module:
    inner = getattr(module, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if layers is None:
        layers = getattr(module, "layers", None)
    if layers is None:
        raise InvalidConfigError("decoder module exposes no transformer layer list")
    if layer_index < 0 or layer_index >= len(layers):
        raise InvalidConfigError(f"insertion layer {layer_index} out of range")
    attn = getattr(layers[layer_index], "self_attn", None)
    if attn is None:
        raise InvalidConfigError(f"layer {layer_index} exposes no self_attn")
    return cast(nn.Module, attn)


def _reshape_kv(flat: torch.Tensor, *, n_kv_heads: int, head_dim: int) -> torch.Tensor:
    if flat.ndim == 1:
        flat = flat.unsqueeze(0)
    n = int(flat.shape[0])
    expected = n_kv_heads * head_dim
    if int(flat.shape[-1]) != expected:
        raise InvalidConfigError(f"flattened K/V width {flat.shape[-1]} != {expected}")
    return flat.view(n, n_kv_heads, head_dim)


def prepend_memory_mask(
    attention_mask: torch.Tensor | None,
    *,
    n_mem: int,
    query_len: int,
    key_current_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Occupied memory columns are visible to every current query position."""
    if n_mem < 1:
        raise InvalidConfigError("memory mask requires n_mem >= 1")
    prefix = torch.zeros(1, 1, query_len, n_mem, dtype=dtype, device=device)
    if attention_mask is None:
        rows = torch.arange(query_len, device=device)[:, None]
        cols = torch.arange(key_current_len, device=device)[None, :]
        if query_len == key_current_len:
            allowed = cols <= rows
        else:
            allowed = torch.ones(query_len, key_current_len, dtype=torch.bool, device=device)
        causal = torch.zeros(1, 1, query_len, key_current_len, dtype=dtype, device=device)
        blocked = ~allowed.view(1, 1, query_len, key_current_len)
        causal = causal.masked_fill(blocked, torch.finfo(dtype).min)
        return torch.cat([prefix, causal], dim=-1)
    mask = attention_mask
    if mask.dim() == 2:
        ones = torch.ones(mask.shape[0], n_mem, dtype=mask.dtype, device=mask.device)
        return torch.cat([ones, mask], dim=-1)
    if mask.dim() != 4:
        raise InvalidConfigError(f"unsupported attention mask rank {mask.dim()}")
    bsz, heads, q_len, _k_len = mask.shape
    prefix_b = torch.zeros(bsz, heads, q_len, n_mem, dtype=mask.dtype, device=mask.device)
    return torch.cat([prefix_b, mask], dim=-1)


class LinearKVBridge(nn.Module):
    """Optional static adapter: E.{key,value}[1024] -> flattened K/V heads."""

    def __init__(self, *, e_dim: int, d_kv_total: int) -> None:
        super().__init__()
        self.e_dim = int(e_dim)
        self.d_kv_total = int(d_kv_total)
        self.key_bridge = nn.Linear(self.e_dim, self.d_kv_total, bias=False)
        self.value_bridge = nn.Linear(self.e_dim, self.d_kv_total, bias=False)

    def parameter_count(self) -> int:
        return int(sum(int(p.numel()) for p in self.parameters()))


class EphemeralMemoryDerivedKV(nn.Module):
    """Static memory-derived K/V reader for one insertion depth."""

    name = READER_NAME
    family = READER_FAMILY

    def __init__(
        self,
        *,
        hidden_dim: int,
        e_dim: int,
        n_slots: int,
        layer_index: int,
        n_kv_heads: int = QWEN3_8B_KV_HEADS,
        head_dim: int = QWEN3_8B_HEAD_DIM,
        seed: int = INIT_SEED,
        use_adapter: bool = False,
    ) -> None:
        super().__init__()
        if layer_index in FORBIDDEN_LAYERS:
            raise InvalidConfigError(f"layer {layer_index} is forbidden for {READER_NAME}")
        if layer_index not in INSERTION_LAYERS:
            raise InvalidConfigError(
                f"layer {layer_index} is not one of the frozen insertion depths {INSERTION_LAYERS}"
            )
        self.hidden_dim = int(hidden_dim)
        self.e_dim = int(e_dim)
        self.n_slots = int(n_slots)
        self.layer_index = int(layer_index)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.d_kv_total = self.n_kv_heads * self.head_dim
        self.init_seed = int(seed)
        self.init_kind = INIT_KIND
        self.use_adapter = bool(use_adapter)
        self.bridge = LinearKVBridge(e_dim=self.e_dim, d_kv_total=self.d_kv_total)
        self.force_no_memory = False
        self.capture_telemetry = False
        self.capture_attention_weights = False
        self.last_telemetry: MemoryKVTelemetry | None = None
        # Side-channel for attention weight diagnostics (set by _forward_with_memory)
        self._last_attn_weights: torch.Tensor | None = None
        self._last_n_mem: int = 0
        self._bound_k_mem: torch.Tensor | None = None
        self._bound_v_mem: torch.Tensor | None = None
        self._bound_keys: torch.Tensor | None = None
        self._bound_values: torch.Tensor | None = None
        self._bound_occupancy: torch.Tensor | None = None
        self._pca_up: torch.Tensor | None = None
        self._alt_b_up: torch.Tensor | None = None
        self._attn: nn.Module | None = None
        self.reset_declared_init()
        if not self.use_adapter:
            self.freeze_bridge()

    def attach_projections(self, *, pca_up: torch.Tensor, alt_b_up: torch.Tensor) -> None:
        expected = (self.hidden_dim, self.e_dim)
        if tuple(int(x) for x in pca_up.shape) != expected:
            raise InvalidConfigError(f"PCA W_up must be {expected}, got {tuple(pca_up.shape)}")
        if tuple(int(x) for x in alt_b_up.shape) != expected:
            raise InvalidConfigError(f"ALT-B W_up must be {expected}, got {tuple(alt_b_up.shape)}")
        self._pca_up = pca_up.detach()
        self._alt_b_up = alt_b_up.detach()

    def attach_attention(self, attn: nn.Module) -> None:
        sliding = getattr(attn, "sliding_window", None)
        if sliding not in (None, 0, False):
            raise InvalidConfigError(
                "selected Qwen attention uses sliding_window; post-RoPE memory "
                "concat would change the attention equation; stop for review"
            )
        self._attn = attn
        live_head = int(getattr(attn, "head_dim", self.head_dim))
        k_proj = cast(nn.Linear, attn.k_proj)
        n_kv = int(k_proj.weight.shape[0] // max(1, live_head))
        if live_head != self.head_dim or n_kv != self.n_kv_heads:
            raise InvalidConfigError(
                f"attention K/V geometry {n_kv}x{live_head} != {self.n_kv_heads}x{self.head_dim}"
            )

    def enable_adapter(self) -> None:
        self.use_adapter = True
        for param in self.bridge.parameters():
            param.requires_grad_(True)

    def freeze_bridge(self) -> None:
        for param in self.bridge.parameters():
            param.requires_grad_(False)

    def reset_declared_init(self) -> None:
        generator = torch.Generator().manual_seed(self.init_seed + 1000 * self.layer_index)
        std = 1.0 / math.sqrt(float(self.e_dim))
        with torch.no_grad():
            self.bridge.key_bridge.weight.copy_(
                torch.empty(self.bridge.key_bridge.weight.shape, dtype=torch.float32).normal_(
                    mean=0.0, std=std, generator=generator
                )
            )
            self.bridge.value_bridge.weight.copy_(
                torch.empty(self.bridge.value_bridge.weight.shape, dtype=torch.float32).normal_(
                    mean=0.0, std=std, generator=generator
                )
            )

    def init_manifest(self) -> dict[str, Any]:
        return {
            "init_kind": self.init_kind,
            "init_seed": self.init_seed,
            "layer_index": self.layer_index,
            "bridge_std": 1.0 / math.sqrt(float(self.e_dim)),
            "data_dependent_calibration": False,
            "use_adapter": self.use_adapter,
            "hidden_mlp": False,
        }

    def trainable_parameters(self) -> list[nn.Parameter]:
        if self.use_adapter:
            return [p for p in self.parameters() if p.requires_grad]
        return []

    def parameter_count(self) -> int:
        if self.use_adapter:
            return self.bridge.parameter_count()
        return 0

    def live_parameter_names(self) -> tuple[str, ...]:
        return STATIC_PARAM_NAMES_ADAPTER if self.use_adapter else STATIC_PARAM_NAMES_UNTRAINED

    def parameter_manifest(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for name, param in self.named_parameters():
            active = self.use_adapter
            rows.append(
                {
                    "name": name,
                    "shape": [int(x) for x in param.shape],
                    "dtype": str(param.dtype),
                    "numel": int(param.numel()),
                    "logical_bytes": int(param.numel() * param.element_size()),
                    "classification": "static_parameter" if active else "unused_adapter_buffer",
                    "trajectory_state": False,
                    "crosses_pom_boundary": False,
                    "requires_grad": bool(param.requires_grad),
                    "active_on_current_path": bool(active),
                }
            )
        return rows

    def parameter_sha256(self) -> str:
        digest = hashlib.sha256()
        items = list(self.named_parameters()) if self.use_adapter else []
        for name, param in sorted(items, key=lambda kv: kv[0]):
            digest.update(name.encode("utf-8"))
            digest.update(str(param.dtype).encode("utf-8"))
            digest.update(str(tuple(int(x) for x in param.shape)).encode("utf-8"))
            digest.update(param.detach().float().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def static_state_dict(self) -> dict[str, torch.Tensor]:
        if not self.use_adapter:
            return {}
        return {k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}

    def load_static_state_dict(self, payload: dict[str, torch.Tensor]) -> None:
        if not payload:
            return
        if not self.use_adapter:
            raise InvalidConfigError("untrained path has no adapter checkpoint")
        device = self.bridge.key_bridge.weight.device
        mapped = {k: v.to(device=device) for k, v in payload.items()}
        self.load_state_dict({**self.state_dict(), **mapped})

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(False)

    def unfreeze_adapter(self) -> None:
        if not self.use_adapter:
            raise InvalidConfigError("untrained path has no trainable adapter")
        for param in self.bridge.parameters():
            param.requires_grad_(True)

    def bind_native(self, k_mem: torch.Tensor | None, v_mem: torch.Tensor | None) -> None:
        self._bound_k_mem = k_mem
        self._bound_v_mem = v_mem
        self._bound_keys = None
        self._bound_values = None
        self._bound_occupancy = None

    def bind_episodic(
        self,
        keys: torch.Tensor | None,
        values: torch.Tensor | None,
        occupancy: torch.Tensor | None,
    ) -> None:
        self._bound_keys = keys
        self._bound_values = values
        self._bound_occupancy = occupancy
        self._bound_k_mem = None
        self._bound_v_mem = None

    def clear_ephemeral(self) -> None:
        self._bound_k_mem = None
        self._bound_v_mem = None
        self._bound_keys = None
        self._bound_values = None
        self._bound_occupancy = None
        self.last_telemetry = None
        self._last_attn_weights = None
        self._last_n_mem = 0

    def has_ephemeral(self) -> bool:
        return any(getattr(self, attr) is not None for attr in _BOUND_ATTRS)

    def project_native_hidden_to_k(self, hidden: torch.Tensor) -> torch.Tensor:
        attn = self._require_attn()
        vec = hidden.reshape(-1, self.hidden_dim).to(dtype=attn.k_proj.weight.dtype)
        projected = attn.k_proj(vec)
        heads = _reshape_kv(projected, n_kv_heads=self.n_kv_heads, head_dim=self.head_dim)
        return cast(torch.Tensor, attn.k_norm(heads))

    def project_native_hidden_to_v(self, hidden: torch.Tensor) -> torch.Tensor:
        attn = self._require_attn()
        vec = hidden.reshape(-1, self.hidden_dim).to(dtype=attn.v_proj.weight.dtype)
        projected = attn.v_proj(vec)
        return _reshape_kv(projected, n_kv_heads=self.n_kv_heads, head_dim=self.head_dim)

    def derive_from_compact(
        self, keys: torch.Tensor, values: torch.Tensor, occupancy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = occupied_indices(occupancy)
        if not idx:
            empty_k = keys.new_zeros(0, self.n_kv_heads, self.head_dim)
            empty_v = values.new_zeros(0, self.n_kv_heads, self.head_dim)
            return empty_k, empty_v
        e_k = keys[idx].float()
        e_v = values[idx].float()
        attn = self._require_attn()
        device = attn.k_proj.weight.device
        dtype = attn.k_proj.weight.dtype
        if self.use_adapter:
            k_flat = self.bridge.key_bridge(e_k.to(device=device))
            v_flat = self.bridge.value_bridge(e_v.to(device=device))
            k_heads = _reshape_kv(k_flat, n_kv_heads=self.n_kv_heads, head_dim=self.head_dim)
            v_heads = _reshape_kv(v_flat, n_kv_heads=self.n_kv_heads, head_dim=self.head_dim)
            k_heads = cast(torch.Tensor, attn.k_norm(k_heads.to(dtype=dtype)))
            return k_heads, v_heads.to(dtype=dtype)
        if self._pca_up is None or self._alt_b_up is None:
            raise InvalidConfigError("zero-parameter path requires frozen PCA and ALT-B W_up")
        k_hidden = e_k.to(device=device) @ self._pca_up.to(device=device).float().transpose(0, 1)
        v_hidden = e_v.to(device=device) @ self._alt_b_up.to(device=device).float().transpose(0, 1)
        k_heads = self.project_native_hidden_to_k(k_hidden)
        v_heads = self.project_native_hidden_to_v(v_hidden)
        return k_heads, v_heads

    def memory_kv(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.force_no_memory:
            return None
        if self._bound_k_mem is not None and self._bound_v_mem is not None:
            k_mem = self._bound_k_mem
            v_mem = self._bound_v_mem
            source = NATIVE_PATH
        elif self._bound_keys is not None and self._bound_values is not None:
            occupancy = self._bound_occupancy
            if occupancy is None:
                return None
            k_mem, v_mem = self.derive_from_compact(self._bound_keys, self._bound_values, occupancy)
            source = VALUE_PATH_ADAPTER if self.use_adapter else VALUE_PATH_ZERO_PARAM
        else:
            return None
        if int(k_mem.shape[0]) == 0:
            return None
        if self.capture_telemetry:
            self.last_telemetry = MemoryKVTelemetry(
                n_occupied=int(k_mem.shape[0]),
                n_memory_keys=int(k_mem.shape[0]),
                applied=True,
                source=source,
                k_mem_norm=float(torch.linalg.vector_norm(k_mem.float().reshape(-1)).item()),
                v_mem_norm=float(torch.linalg.vector_norm(v_mem.float().reshape(-1)).item()),
            )
        return k_mem, v_mem

    def extract_attention_weight_diagnostics(self) -> dict[str, float]:
        """Extract memory/ordinary attention mass from captured attention weights.

        Returns zero diagnostics if capture_attention_weights was not set or weights
        are not available. Safe to call even when weights are None.
        """
        w = self._last_attn_weights
        n_mem = self._last_n_mem
        if w is None or n_mem <= 0:
            return {
                "memory_attention_mass": 0.0,
                "max_memory_attention_weight": 0.0,
                "ordinary_attention_mass": 0.0,
            }
        # w: [batch, heads, q_len, k_len] or None
        # For sdpa implementation, attn_weights may be None; handle gracefully.
        try:
            weights = w.detach().float()
            # memory slots are the first n_mem key positions
            mem_w = weights[..., :n_mem]  # [..., n_mem]
            ord_w = weights[..., n_mem:]  # [..., n_current]
            mem_mass = float(mem_w.mean().item())
            max_mem = float(mem_w.max().item())
            ord_mass = float(ord_w.mean().item())
        except Exception:
            mem_mass = max_mem = ord_mass = 0.0
        return {
            "memory_attention_mass": mem_mass,
            "max_memory_attention_weight": max_mem,
            "ordinary_attention_mass": ord_mass,
        }

    def _require_attn(self) -> Any:
        if self._attn is None:
            raise InvalidConfigError("reader has no attached Qwen attention module")
        return self._attn


class MemoryDerivedKVHook:
    """Replace one Qwen attention ``forward`` with post-RoPE memory concatenation."""

    def __init__(self, module: nn.Module, reader: EphemeralMemoryDerivedKV) -> None:
        self.module = module
        self.reader = reader
        self.layer_index = reader.layer_index
        self.n_calls = 0
        self._attn: nn.Module | None = None
        self._original_forward: Callable[..., Any] | None = None

    def install(self) -> None:
        if self._original_forward is not None:
            raise InvalidConfigError("memory-derived K/V hook already installed")
        attn = attention_module(self.module, self.layer_index)
        self.reader.attach_attention(attn)
        self._attn = attn
        original = attn.forward
        self._original_forward = original

        def wrapped_forward(
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            past_key_values: Any = None,
            **kwargs: Any,
        ) -> Any:
            self.n_calls += 1
            memory = self.reader.memory_kv()
            if memory is None:
                return original(
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    past_key_values,
                    **kwargs,
                )
            result = _forward_with_memory(
                attn,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                k_mem=memory[0],
                v_mem=memory[1],
                _capture_attention_weights=self.reader.capture_attention_weights,
                **kwargs,
            )
            # Capture attention weight side-channel for TASK 1 diagnostics
            if (
                self.reader.capture_attention_weights
                and isinstance(result, tuple)
                and len(result) >= 2
            ):
                self.reader._last_attn_weights = result[1]
                self.reader._last_n_mem = int(memory[0].shape[0])
            return result

        attn.forward = wrapped_forward

    def remove(self) -> None:
        if self._attn is not None and self._original_forward is not None:
            self._attn.forward = self._original_forward
        self._attn = None
        self._original_forward = None
        self.reader.clear_ephemeral()

    def __enter__(self) -> MemoryDerivedKVHook:
        self.install()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()


def _forward_with_memory(
    attn: Any,
    *,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Any,
    k_mem: torch.Tensor,
    v_mem: torch.Tensor,
    _capture_attention_weights: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pinned Qwen3Attention.forward with post-RoPE memory prefix. No RoPE on memory."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import (
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    query_states = attn.q_norm(attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, attn.layer_idx)
    n_mem = int(k_mem.shape[0])
    k_prefix = k_mem.to(device=key_states.device, dtype=key_states.dtype)
    v_prefix = v_mem.to(device=value_states.device, dtype=value_states.dtype)
    if k_prefix.ndim == 3:
        k_prefix = k_prefix.transpose(0, 1).unsqueeze(0)
        v_prefix = v_prefix.transpose(0, 1).unsqueeze(0)
    batch = int(key_states.shape[0])
    if int(k_prefix.shape[0]) == 1 and batch > 1:
        k_prefix = k_prefix.expand(batch, -1, -1, -1)
        v_prefix = v_prefix.expand(batch, -1, -1, -1)
    key_states = torch.cat([k_prefix, key_states], dim=2)
    value_states = torch.cat([v_prefix, value_states], dim=2)
    query_len = int(query_states.shape[2])
    key_current_len = int(key_states.shape[2]) - n_mem
    attention_mask = prepend_memory_mask(
        attention_mask,
        n_mem=n_mem,
        query_len=query_len,
        key_current_len=key_current_len,
        dtype=query_states.dtype,
        device=query_states.device,
    )
    # When capturing attention weights for diagnostics, force eager path so weights are returned.
    if _capture_attention_weights:
        attention_interface: Callable[..., Any] = eager_attention_forward
    else:
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            attn.config._attn_implementation, eager_attention_forward
        )
    attn_output, attn_weights = attention_interface(
        attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not attn.training else attn.attention_dropout,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
        **kwargs,
        is_causal=False,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn.o_proj(attn_output)
    return attn_output, attn_weights


@contextmanager
def bound_native(
    reader: EphemeralMemoryDerivedKV,
    k_mem: torch.Tensor | None,
    v_mem: torch.Tensor | None,
    *,
    force_no_memory: bool = False,
    capture_telemetry: bool = False,
    capture_attention_weights: bool = False,
) -> Iterator[EphemeralMemoryDerivedKV]:
    prev_force = reader.force_no_memory
    prev_capture = reader.capture_telemetry
    prev_cap_attn = reader.capture_attention_weights
    reader.force_no_memory = bool(force_no_memory)
    reader.capture_telemetry = bool(capture_telemetry)
    reader.capture_attention_weights = bool(capture_attention_weights)
    reader.bind_native(None if force_no_memory else k_mem, None if force_no_memory else v_mem)
    try:
        yield reader
    finally:
        reader.bind_native(None, None)
        reader.force_no_memory = prev_force
        reader.capture_telemetry = prev_capture
        reader.capture_attention_weights = prev_cap_attn
        reader.last_telemetry = None
        reader._last_attn_weights = None
        reader._last_n_mem = 0


@contextmanager
def bound_episodic(
    reader: EphemeralMemoryDerivedKV,
    keys: torch.Tensor | None,
    values: torch.Tensor | None,
    occupancy: torch.Tensor | None,
    *,
    force_no_memory: bool = False,
    capture_telemetry: bool = False,
) -> Iterator[EphemeralMemoryDerivedKV]:
    prev_force = reader.force_no_memory
    prev_capture = reader.capture_telemetry
    reader.force_no_memory = bool(force_no_memory)
    reader.capture_telemetry = bool(capture_telemetry)
    if force_no_memory:
        reader.bind_episodic(None, None, None)
    else:
        reader.bind_episodic(keys, values, occupancy)
    try:
        yield reader
    finally:
        reader.bind_episodic(None, None, None)
        reader.force_no_memory = prev_force
        reader.capture_telemetry = prev_capture
        reader.last_telemetry = None


def assert_no_ephemeral_retention(reader: EphemeralMemoryDerivedKV) -> list[str]:
    retained: list[str] = []
    for attr in _BOUND_ATTRS:
        if getattr(reader, attr) is not None:
            retained.append(attr)
    declared = {"_pca_up", "_alt_b_up", "_attn"}
    for name, value in vars(reader).items():
        if name.startswith("_parameters") or name.startswith("_buffers"):
            continue
        if isinstance(value, torch.Tensor) and name not in declared:
            retained.append(name)
    if reader.last_telemetry is not None:
        retained.append("last_telemetry")
    return sorted(set(retained))


def ephemeral_tensor_manifest() -> list[dict[str, Any]]:
    current_call = {
        "tensor": "current_call_attention_kv",
        "classification": "ephemeral_current_call_tensor",
        "trajectory_state": False,
        "crosses_pom_boundary": False,
        "survives_accepted_transition": False,
        "canonical_memory": False,
    }
    rows = [
        {
            "tensor": name,
            "classification": "ephemeral_current_forward_tensor",
            "trajectory_state": False,
            "crosses_pom_boundary": False,
            "survives_accepted_transition": False,
            "canonical_memory": False,
        }
        for name in EPHEMERAL_TENSOR_NAMES
        if name != "current_call_attention_kv"
    ]
    rows.append(current_call)
    return rows


def architecture_manifest(reader: EphemeralMemoryDerivedKV) -> dict[str, Any]:
    return {
        "reader_name": READER_NAME,
        "reader_family": READER_FAMILY,
        "legacy_reader_name": LEGACY_READER_NAME,
        "legacy_reader_status": LEGACY_READER_NAME,
        "cross_attention_reader_name": CROSS_ATTENTION_READER_NAME,
        "cross_attention_reader_status": CROSS_ATTENTION_STATUS,
        "structured_readback_reader_name": STRUCTURED_READBACK_READER_NAME,
        "structured_readback_reader_status": STRUCTURED_READBACK_STATUS,
        "insertion_layers": list(INSERTION_LAYERS),
        "insertion_layer_roles": {str(k): v for k, v in INSERTION_LAYER_ROLES.items()},
        "forbidden_layers": list(FORBIDDEN_LAYERS),
        "primary_layer": PRIMARY_LAYER,
        "fallback_layer": FALLBACK_LAYER,
        "layer_index": reader.layer_index,
        "hidden_dim": reader.hidden_dim,
        "e_key_width": reader.e_dim,
        "e_value_width": reader.e_dim,
        "n_slots": reader.n_slots,
        "n_kv_heads": reader.n_kv_heads,
        "head_dim": reader.head_dim,
        "d_kv_total": reader.d_kv_total,
        "rope_policy": ROPE_POLICY,
        "attention_mask_policy": (
            "occupied memory slots visible to every current response token; "
            "ordinary current-token causal masking unchanged; unoccupied slots omitted"
        ),
        "memory_slots_attend_or_write": False,
        "read_only": True,
        "uses_frozen_qwen_qkv_oproj": True,
        "learned_wq_mem": False,
        "external_cross_attention_branch": False,
        "new_attention_mechanism": False,
        "zero_param_key": "k_norm(k_proj(PCA_UP(E.keys_i)))",
        "zero_param_value": "v_proj(ALT_B_UP(E.values_i))",
        "native_oracle_kv": (
            "layer-l attention-head K/V from frozen k_proj/k_norm and v_proj of "
            "the selected-layer pre-attention hidden of the known cue/answer tokens"
        ),
        "value_path_untrained": VALUE_PATH_ZERO_PARAM,
        "value_path_adapter": VALUE_PATH_ADAPTER,
        "use_adapter": reader.use_adapter,
        "adapter_parameter_count": reader.bridge.parameter_count(),
        "adapter_is_only_trainable_reader_module": True,
        "one_branch_at_a_time": True,
        "branches_at_every_layer": False,
        "static_parameters_untrained": list(STATIC_PARAM_NAMES_UNTRAINED),
        "static_parameters_adapter": list(STATIC_PARAM_NAMES_ADAPTER),
        "static_parameter_count_current_path": reader.parameter_count(),
        "trainable_backbone_parameters": 0,
        "lora_on_backbone": False,
        "trajectory_state_added": False,
        "native_4096d_persistent_memory": False,
        "s_to_e_gating": False,
        "f_enabled": False,
        "p_sep_enabled": False,
        "governance_enabled": False,
        "supports_force_no_memory": True,
        "ephemeral_tensors": list(EPHEMERAL_TENSOR_NAMES),
        **reader.init_manifest(),
    }


def build_reader(
    *,
    layer_index: int,
    hidden_dim: int,
    e_dim: int,
    n_slots: int,
    device: str | torch.device = "cpu",
    use_adapter: bool = False,
    pca_up: torch.Tensor | None = None,
    alt_b_up: torch.Tensor | None = None,
    n_kv_heads: int = QWEN3_8B_KV_HEADS,
    head_dim: int = QWEN3_8B_HEAD_DIM,
) -> EphemeralMemoryDerivedKV:
    reader = EphemeralMemoryDerivedKV(
        hidden_dim=hidden_dim,
        e_dim=e_dim,
        n_slots=n_slots,
        layer_index=layer_index,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        use_adapter=use_adapter,
    )
    if pca_up is not None and alt_b_up is not None:
        reader.attach_projections(pca_up=pca_up, alt_b_up=alt_b_up)
    reader.to(device=device)
    if pca_up is not None and alt_b_up is not None:
        reader.attach_projections(
            pca_up=pca_up.to(device=device), alt_b_up=alt_b_up.to(device=device)
        )
    return reader


@dataclass
class NativeKVBank:
    """Experimenter-only native attention-head K/V. Never canonical state."""

    k: torch.Tensor
    v: torch.Tensor
    occupancy: torch.Tensor
    slots: list[int] = field(default_factory=list)

    def occupied_kv(self) -> tuple[torch.Tensor, torch.Tensor]:
        idx = occupied_indices(self.occupancy)
        if not idx:
            return self.k[:0], self.v[:0]
        return self.k[idx], self.v[idx]
