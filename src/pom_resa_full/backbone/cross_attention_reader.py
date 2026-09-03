"""CROSS_ATTENTION_READER_V1: parallel memory cross-attention read interface.

Persistent compact E participates *inside* frozen Transformer computation at one
selected decoder layer instead of being injected once at the final pre-``lm_head``
residual (the ``LEGACY_R01_READER`` family in
:mod:`pom_resa_full.backbone.read_interfaces` and
:mod:`pom_resa_full.backbone.projected_reader`).

At the selected layer ``l``::

    Q_mem = H_l Wq_mem
    K_mem = E.keys   Wk_mem
    V_mem = E.values Wv_mem
    A_mem = softmax(Q_mem K_mem^T / sqrt(d_mem) + occupancy_mask)
    C_mem = A_mem V_mem
    M_l   = C_mem Wo_mem
    H_l'  = H_l + g_l * M_l

``Wq_mem`` / ``Wk_mem`` / ``Wv_mem`` / ``Wo_mem`` / ``q_norm`` / ``k_norm`` /
``g_l`` are *static shared parameters*. They are not trajectory state and never
cross the POM boundary. Canonical E remains 32 sparse slots of 1024-d keys and
1024-d values; the reader projects 1024 -> memory head dims ephemerally.

``CROSS_ATTENTION_READER_V1`` is **not adopted** after G01-D01F4-RI01
(``CROSS_ATTENTION_NONCE_SELECTIVITY_FAILURE``). It is retained as
historical code. ``STRUCTURED_READBACK_V2`` is **not adopted**. The current
candidate is ``EPHEMERAL_MEMORY_DERIVED_KV_V1``. Reader paths are never run
simultaneously.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError

READER_NAME = "CROSS_ATTENTION_READER_V1"
READER_FAMILY = "parallel_memory_cross_attention"
LEGACY_READER_NAME = "LEGACY_R01_READER"

# One pinned-Qwen3-8B GQA memory attention head-group: the architecture has 32
# query heads over 8 key/value head groups, i.e. 4 query heads of head_dim 128
# per group. This is the smallest mechanically compatible multi-head memory
# attention for the pinned backbone.
MEM_N_HEADS = 4
MEM_HEAD_DIM = 128
MEM_DIM = MEM_N_HEADS * MEM_HEAD_DIM

# Frozen before any scientific output. Qwen3-8B has 36 layers in this pin.
INSERTION_LAYERS: tuple[int, ...] = (12, 20, 28)
INSERTION_LAYER_ROLES: dict[int, str] = {12: "EARLY-MIDDLE", 20: "MIDDLE", 28: "LATE-MIDDLE"}

INIT_KIND = "declared_scaled_normal_unit_gate_v1"
INIT_GATE = 1.0
INIT_SEED = 70_700

STATIC_PARAM_NAMES: tuple[str, ...] = (
    "wq_mem.weight",
    "wk_mem.weight",
    "wv_mem.weight",
    "wo_mem.weight",
    "q_norm.weight",
    "k_norm.weight",
    "g_l",
)

EPHEMERAL_TENSOR_NAMES: tuple[str, ...] = (
    "Q_mem",
    "K_mem",
    "V_mem",
    "A_mem",
    "C_mem",
    "M_l",
)

_BOUND_ATTRS: tuple[str, ...] = ("_bound_keys", "_bound_values", "_bound_occupancy")


@dataclass
class MemoryAttentionTelemetry:
    """Research telemetry for one forward. Never canonical state."""

    n_occupied: int = 0
    top_slot: int = -1
    top1_weight: float = 0.0
    top2_weight: float = 0.0
    top1_top2_margin: float = 0.0
    entropy: float = 0.0
    weights: list[float] = field(default_factory=list)
    memory_residual_norm: float = 0.0
    hidden_norm: float = 0.0
    applied: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_occupied": self.n_occupied,
            "top_slot": self.top_slot,
            "top1_weight": self.top1_weight,
            "top2_weight": self.top2_weight,
            "top1_top2_margin": self.top1_top2_margin,
            "attention_entropy": self.entropy,
            "per_slot_attention_weights": list(self.weights),
            "memory_residual_norm": self.memory_residual_norm,
            "hidden_norm": self.hidden_norm,
            "applied": self.applied,
        }


class MemoryRMSNorm(nn.Module):
    """Per-head RMSNorm matching the pinned Qwen3 attention q/k normalization."""

    def __init__(self, dim: int, *, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        normed = x.float() * torch.rsqrt(var + self.eps)
        return normed * self.weight.float()


class CrossAttentionMemoryReader(nn.Module):
    """Static memory cross-attention reader parameters for one insertion depth."""

    name = READER_NAME
    family = READER_FAMILY

    def __init__(
        self,
        *,
        hidden_dim: int,
        e_dim: int,
        n_slots: int,
        layer_index: int,
        n_heads: int = MEM_N_HEADS,
        head_dim: int = MEM_HEAD_DIM,
        seed: int = INIT_SEED,
        init_gate: float = INIT_GATE,
    ) -> None:
        super().__init__()
        if layer_index not in INSERTION_LAYERS:
            raise InvalidConfigError(
                f"layer {layer_index} is not one of the frozen insertion depths {INSERTION_LAYERS}"
            )
        if n_heads < 1 or head_dim < 1:
            raise InvalidConfigError("memory attention requires positive heads and head_dim")
        self.hidden_dim = int(hidden_dim)
        self.e_dim = int(e_dim)
        self.n_slots = int(n_slots)
        self.layer_index = int(layer_index)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.mem_dim = int(n_heads * head_dim)
        self.init_seed = int(seed)
        self.init_kind = INIT_KIND
        self.init_gate = float(init_gate)
        self.wq_mem = nn.Linear(self.hidden_dim, self.mem_dim, bias=False)
        self.wk_mem = nn.Linear(self.e_dim, self.mem_dim, bias=False)
        self.wv_mem = nn.Linear(self.e_dim, self.mem_dim, bias=False)
        self.wo_mem = nn.Linear(self.mem_dim, self.hidden_dim, bias=False)
        self.q_norm = MemoryRMSNorm(self.head_dim)
        self.k_norm = MemoryRMSNorm(self.head_dim)
        self.g_l = nn.Parameter(torch.tensor(float(init_gate)))
        self.force_no_memory = False
        self.capture_telemetry = False
        self.last_telemetry: MemoryAttentionTelemetry | None = None
        self._bound_keys: torch.Tensor | None = None
        self._bound_values: torch.Tensor | None = None
        self._bound_occupancy: torch.Tensor | None = None
        self.reset_declared_init()

    # -- initialization ---------------------------------------------------

    def reset_declared_init(self) -> None:
        """Prospectively declared simple initialization. No data-dependent tuning."""
        generator = torch.Generator().manual_seed(self.init_seed + 1000 * self.layer_index)
        with torch.no_grad():
            for linear, fan_in in (
                (self.wq_mem, self.hidden_dim),
                (self.wk_mem, self.e_dim),
                (self.wv_mem, self.e_dim),
                (self.wo_mem, self.mem_dim),
            ):
                sample = torch.empty(linear.weight.shape, dtype=torch.float32).normal_(
                    mean=0.0, std=1.0 / math.sqrt(float(fan_in)), generator=generator
                )
                linear.weight.copy_(sample)
            self.q_norm.weight.fill_(1.0)
            self.k_norm.weight.fill_(1.0)
            self.g_l.fill_(float(self.init_gate))

    def init_manifest(self) -> dict[str, Any]:
        return {
            "init_kind": self.init_kind,
            "init_seed": self.init_seed,
            "layer_index": self.layer_index,
            "wq_mem_std": 1.0 / math.sqrt(float(self.hidden_dim)),
            "wk_mem_std": 1.0 / math.sqrt(float(self.e_dim)),
            "wv_mem_std": 1.0 / math.sqrt(float(self.e_dim)),
            "wo_mem_std": 1.0 / math.sqrt(float(self.mem_dim)),
            "q_norm_weight_init": 1.0,
            "k_norm_weight_init": 1.0,
            "g_l_init": self.init_gate,
            "data_dependent_calibration": False,
        }

    # -- parameter accounting ---------------------------------------------

    def parameter_count(self) -> int:
        return int(sum(int(p.numel()) for p in self.parameters()))

    def parameter_manifest(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for name, param in self.named_parameters():
            rows.append(
                {
                    "name": name,
                    "shape": [int(x) for x in param.shape],
                    "dtype": str(param.dtype),
                    "numel": int(param.numel()),
                    "logical_bytes": int(param.numel() * param.element_size()),
                    "classification": "static_parameter",
                    "trajectory_state": False,
                    "crosses_pom_boundary": False,
                    "requires_grad": bool(param.requires_grad),
                }
            )
        return rows

    def buffer_manifest(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "shape": [int(x) for x in buf.shape],
                "dtype": str(buf.dtype),
                "classification": "static_parameter",
                "trajectory_state": False,
                "crosses_pom_boundary": False,
            }
            for name, buf in self.named_buffers()
        ]

    def parameter_sha256(self) -> str:
        digest = hashlib.sha256()
        for name, param in sorted(self.named_parameters()):
            digest.update(name.encode("utf-8"))
            digest.update(str(param.dtype).encode("utf-8"))
            digest.update(str(tuple(int(x) for x in param.shape)).encode("utf-8"))
            digest.update(param.detach().float().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def static_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}

    def load_static_state_dict(self, payload: dict[str, torch.Tensor]) -> None:
        device = self.g_l.device
        self.load_state_dict({k: v.to(device=device) for k, v in payload.items()})

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(False)

    def unfreeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)

    # -- ephemeral memory binding -----------------------------------------

    def bind(
        self,
        keys: torch.Tensor | None,
        values: torch.Tensor | None,
        occupancy: torch.Tensor | None,
    ) -> None:
        self._bound_keys = keys
        self._bound_values = values
        self._bound_occupancy = occupancy

    def clear_ephemeral(self) -> None:
        """Destroy every current-forward memory tensor held by the reader."""
        self._bound_keys = None
        self._bound_values = None
        self._bound_occupancy = None
        self.last_telemetry = None

    def has_ephemeral(self) -> bool:
        return any(getattr(self, attr) is not None for attr in _BOUND_ATTRS)

    # -- the read ----------------------------------------------------------

    def memory_residual(self, hidden: torch.Tensor) -> tuple[torch.Tensor | None, bool]:
        """Return ``g_l * M_l`` for ``H_l`` or ``None`` when memory contributes zero."""
        if self.force_no_memory:
            return None, False
        keys = self._bound_keys
        values = self._bound_values
        occupancy = self._bound_occupancy
        if keys is None or values is None or occupancy is None:
            return None, False
        occ = occupancy.detach().to(device=hidden.device).float().reshape(-1)
        occupied = occ > 0.0
        n_occupied = int(occupied.sum().item())
        if n_occupied == 0:
            return None, False
        h32 = hidden.float()
        batch, seq, _ = h32.shape
        q = self.wq_mem(h32).view(batch, seq, self.n_heads, self.head_dim)
        k = self.wk_mem(keys.to(device=hidden.device).float()).view(
            self.n_slots, self.n_heads, self.head_dim
        )
        v = self.wv_mem(values.to(device=hidden.device).float()).view(
            self.n_slots, self.n_heads, self.head_dim
        )
        q = self.q_norm.normalize(q)
        k = self.k_norm.normalize(k)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.einsum("bthd,shd->bhts", q, k) * scale
        mask = torch.zeros(self.n_slots, dtype=scores.dtype, device=scores.device)
        mask = mask.masked_fill(~occupied, float("-inf"))
        scores = scores + mask.view(1, 1, 1, self.n_slots)
        attn = torch.softmax(scores, dim=-1)
        context = torch.einsum("bhts,shd->bthd", attn, v)
        merged = context.reshape(batch, seq, self.mem_dim)
        memory = self.wo_mem(merged)
        residual = self.g_l.float() * memory
        if self.capture_telemetry:
            self.last_telemetry = self._telemetry(attn, residual, h32, n_occupied)
        return residual, True

    def _telemetry(
        self,
        attn: torch.Tensor,
        residual: torch.Tensor,
        hidden: torch.Tensor,
        n_occupied: int,
    ) -> MemoryAttentionTelemetry:
        with torch.no_grad():
            last = attn[0, :, -1, :].float().mean(dim=0)
            probs = last.clamp_min(0.0)
            total = float(probs.sum().item()) or 1.0
            probs = probs / total
            order = torch.argsort(probs, descending=True)
            top1 = float(probs[order[0]].item())
            top2 = float(probs[order[1]].item()) if int(order.numel()) > 1 else 0.0
            nonzero = probs[probs > 0.0]
            entropy = float((-nonzero * torch.log(nonzero)).sum().item())
            return MemoryAttentionTelemetry(
                n_occupied=n_occupied,
                top_slot=int(order[0].item()),
                top1_weight=top1,
                top2_weight=top2,
                top1_top2_margin=top1 - top2,
                entropy=entropy,
                weights=[float(x) for x in probs.tolist()],
                memory_residual_norm=float(
                    torch.linalg.vector_norm(residual[0, -1].float()).item()
                ),
                hidden_norm=float(torch.linalg.vector_norm(hidden[0, -1].float()).item()),
                applied=True,
            )

    def apply_to_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        residual, applied = self.memory_residual(hidden)
        if residual is None or not applied:
            return hidden
        return hidden + residual.to(dtype=hidden.dtype)


class MemoryCrossAttentionHook:
    """Install ``CROSS_ATTENTION_READER_V1`` on one frozen decoder layer."""

    def __init__(self, module: nn.Module, reader: CrossAttentionMemoryReader) -> None:
        self.module = module
        self.reader = reader
        self.layer_index = reader.layer_index
        self._handle: Any = None
        self.n_calls = 0

    def _layers(self) -> Any:
        inner = getattr(self.module, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if layers is None:
            layers = getattr(self.module, "layers", None)
        if layers is None:
            raise InvalidConfigError("decoder module exposes no transformer layer list")
        return layers

    def _hook(self, _mod: Any, _args: Any, output: Any) -> Any:
        self.n_calls += 1
        if isinstance(output, tuple):
            hidden = output[0]
            updated = self.reader.apply_to_hidden(hidden)
            if updated is hidden:
                return output
            return (updated,) + tuple(output[1:])
        updated = self.reader.apply_to_hidden(output)
        return updated

    def install(self) -> None:
        if self._handle is not None:
            raise InvalidConfigError("memory cross-attention hook already installed")
        layers = self._layers()
        if self.layer_index < 0 or self.layer_index >= len(layers):
            raise InvalidConfigError(f"insertion layer {self.layer_index} out of range")
        self._handle = layers[self.layer_index].register_forward_hook(self._hook)

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.reader.clear_ephemeral()

    def __enter__(self) -> MemoryCrossAttentionHook:
        self.install()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()


@contextmanager
def bound_memory(
    reader: CrossAttentionMemoryReader,
    keys: torch.Tensor | None,
    values: torch.Tensor | None,
    occupancy: torch.Tensor | None,
    *,
    force_no_memory: bool = False,
    capture_telemetry: bool = False,
) -> Iterator[CrossAttentionMemoryReader]:
    """Bind ephemeral memory K/V for one forward and destroy it on exit."""
    prev_force = reader.force_no_memory
    prev_capture = reader.capture_telemetry
    reader.force_no_memory = bool(force_no_memory)
    reader.capture_telemetry = bool(capture_telemetry)
    reader.bind(keys, values, occupancy)
    try:
        yield reader
    finally:
        reader.bind(None, None, None)
        reader.force_no_memory = prev_force
        reader.capture_telemetry = prev_capture


def assert_no_ephemeral_retention(reader: CrossAttentionMemoryReader) -> list[str]:
    """Fail-closed audit: no current-forward memory tensor may survive."""
    retained: list[str] = []
    for attr in _BOUND_ATTRS:
        if getattr(reader, attr) is not None:
            retained.append(attr)
    declared = set(STATIC_PARAM_NAMES)
    for name, value in vars(reader).items():
        if name.startswith("_parameters") or name.startswith("_buffers"):
            continue
        if isinstance(value, torch.Tensor) and name not in declared:
            retained.append(name)
    return sorted(set(retained))


def ephemeral_tensor_manifest() -> list[dict[str, Any]]:
    return [
        {
            "tensor": name,
            "classification": "ephemeral_current_forward_tensor",
            "trajectory_state": False,
            "crosses_pom_boundary": False,
            "survives_accepted_transition": False,
        }
        for name in EPHEMERAL_TENSOR_NAMES
    ]


def architecture_manifest(reader: CrossAttentionMemoryReader) -> dict[str, Any]:
    return {
        "reader_name": READER_NAME,
        "reader_family": READER_FAMILY,
        "legacy_reader_name": LEGACY_READER_NAME,
        "insertion_layers": list(INSERTION_LAYERS),
        "insertion_layer_roles": {str(k): v for k, v in INSERTION_LAYER_ROLES.items()},
        "layer_index": reader.layer_index,
        "hidden_dim": reader.hidden_dim,
        "e_key_width": reader.e_dim,
        "e_value_width": reader.e_dim,
        "n_slots": reader.n_slots,
        "memory_heads": reader.n_heads,
        "memory_head_dim": reader.head_dim,
        "memory_dim": reader.mem_dim,
        "head_group_rationale": (
            "one pinned Qwen3-8B GQA key/value head group = 4 query heads x head_dim 128; "
            "smallest mechanically compatible multi-head memory attention for this backbone"
        ),
        "attention_scale": "head_dim ** -0.5",
        "q_k_normalization": "per-head RMSNorm, pinned Qwen3 attention convention",
        "occupancy_mask": "additive -inf on unoccupied slots",
        "soft_query_dependent_attention": True,
        "cosine_top1_sole_read_operation": False,
        "residual_form": "H_l' = H_l + g_l * M_l",
        "one_branch_at_a_time": True,
        "branches_at_every_layer": False,
        "static_parameters": list(STATIC_PARAM_NAMES),
        "static_parameter_count": reader.parameter_count(),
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
        "telemetry": [
            "top attended slot",
            "attention entropy",
            "top1-top2 weight margin",
            "per-slot attention weights",
        ],
        **reader.init_manifest(),
    }


def build_reader(
    *,
    layer_index: int,
    hidden_dim: int,
    e_dim: int,
    n_slots: int,
    device: str | torch.device = "cpu",
) -> CrossAttentionMemoryReader:
    reader = CrossAttentionMemoryReader(
        hidden_dim=hidden_dim,
        e_dim=e_dim,
        n_slots=n_slots,
        layer_index=layer_index,
    )
    reader.to(device=device)
    return reader
