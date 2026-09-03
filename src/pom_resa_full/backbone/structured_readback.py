"""STRUCTURED_READBACK_V2: deterministic E addressing + intermediate value residual.

Persistent compact E participates *inside* frozen Transformer computation at one
selected decoder layer. Addressing is the already-qualified cosine-top1 E-key
geometry. Value integration is a residual of the selected slot's reconstructed
(or adapted) value. Query/key projections are never learned.

At the selected layer ``l``::

    q_current = frozen PCA of the current-query last hidden (no memory)
    scores_i  = cosine(q_current, E.keys_i)     # occupied slots only
    selected  = argmax(scores)
    v         = E.values[selected]
    h_mem     = ALT_B_UP(v)                     # untrained path
           or   ValueBridge(v)                  # optional static adapter
    H_l'      = H_l + g * Norm(h_mem)

Retrieval runs once from the current user query before response generation.
The selected physical slot remains fixed for that response. ``Q_mem`` /
learned ``Wk`` / learned slot routers are forbidden.

``STRUCTURED_READBACK_V2`` is **not adopted** after G01-D01F4-RI02
(``STRUCTURED_VALUE_INTEGRATION_GENERALIZATION_FAILURE``). It is retained as
historical code. The current candidate is ``EPHEMERAL_MEMORY_DERIVED_KV_V1``.
Reader paths are never run simultaneously.

``g``, the optional value-bridge weights, and RMSNorm scale (adapter path) are
*static shared parameters*. They are not trajectory state and never cross the
POM boundary. Canonical E remains 32 sparse slots of 1024-d keys and 1024-d
values.

``q_current``, cosine scores, ``selected_slot``, ``selected_value``, ``h_mem``
are current-forward tensors only. The reader refuses to retain them between
forwards; :func:`assert_no_ephemeral_retention` is the fail-closed check.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from pom_resa_full.backbone.read_interfaces import L2_EPS_DEFAULT, cosine_matrix
from pom_resa_full.errors import InvalidConfigError

READER_NAME = "STRUCTURED_READBACK_V2"
READER_FAMILY = "deterministic_cosine_top1_intermediate_residual"
LEGACY_READER_NAME = "LEGACY_R01_READER"
CROSS_ATTENTION_READER_NAME = "CROSS_ATTENTION_READER_V1"
CROSS_ATTENTION_STATUS = "NOT_ADOPTED"

# Frozen before any scientific output. Qwen3-8B has 36 layers in this pin.
# Layer 12 is explicitly not tested.
PRIMARY_LAYER = 28
FALLBACK_LAYER = 20
INSERTION_LAYERS: tuple[int, ...] = (PRIMARY_LAYER, FALLBACK_LAYER)
INSERTION_LAYER_ROLES: dict[int, str] = {PRIMARY_LAYER: "LATE-MIDDLE", FALLBACK_LAYER: "MIDDLE"}
FORBIDDEN_LAYERS: tuple[int, ...] = (12,)

VALUE_PATH_ALT_B = "alt_b_up_parameter_free_rmsnorm"
VALUE_PATH_ADAPTER = "value_bridge_1024_256_4096"

ADAPTER_HIDDEN = 256
GATE_INIT = 1.0
RMS_EPS = 1.0e-6
INIT_KIND = "declared_scaled_normal_unit_gate_v1"
INIT_SEED = 71_700
TIE_RULE = "lowest_occupied_slot_index"

STATIC_PARAM_NAMES_UNTRAINED: tuple[str, ...] = ("g",)
STATIC_PARAM_NAMES_ADAPTER: tuple[str, ...] = (
    "bridge.down.weight",
    "bridge.up.weight",
    "bridge.norm.weight",
    "g",
)

EPHEMERAL_TENSOR_NAMES: tuple[str, ...] = (
    "q_current",
    "cosine_scores",
    "selected_slot",
    "selected_value",
    "h_mem",
    "memory_residual",
)

_BOUND_ATTRS: tuple[str, ...] = ("_bound_value", "_bound_slot")


def parameter_free_rmsnorm(tensor: torch.Tensor, *, eps: float = RMS_EPS) -> torch.Tensor:
    """RMSNorm without a learned scale. Zero new parameters."""
    x = tensor.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps)


class ValueRMSNorm(nn.Module):
    """Learned-scale RMSNorm used only on the optional value-bridge path."""

    def __init__(self, dim: int, *, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        normed = x.float() * torch.rsqrt(var + self.eps)
        return normed * self.weight.float()


class ValueBridge(nn.Module):
    """Optional static adapter: E.value[1024] -> 256 -> 4096 -> RMSNorm.

    Approximate parameter count: 1024*256 + 256*4096 + 4096 ~= 1.31M.
    No query projection, no key projection, no attention parameters.
    """

    def __init__(self, *, e_dim: int, hidden_dim: int, bottleneck: int = ADAPTER_HIDDEN) -> None:
        super().__init__()
        self.e_dim = int(e_dim)
        self.hidden_dim = int(hidden_dim)
        self.bottleneck = int(bottleneck)
        self.down = nn.Linear(self.e_dim, self.bottleneck, bias=False)
        self.up = nn.Linear(self.bottleneck, self.hidden_dim, bias=False)
        self.norm = ValueRMSNorm(self.hidden_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.down(value.float()))
        return cast(torch.Tensor, self.norm(self.up(hidden)))

    def parameter_count(self) -> int:
        return int(sum(int(p.numel()) for p in self.parameters()))


@dataclass
class SlotSelection:
    """Query-level retrieval telemetry. Never canonical state."""

    selected_slot: int
    n_occupied: int
    top1_score: float
    top2_score: float
    score_margin: float
    scores: list[float] = field(default_factory=list)
    occupied: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "selected_slot": self.selected_slot,
            "n_occupied": self.n_occupied,
            "top1_score": self.top1_score,
            "top2_score": self.top2_score,
            "score_margin": self.score_margin,
            "scores": list(self.scores),
            "occupied": list(self.occupied),
        }


@dataclass
class MemoryResidualTelemetry:
    """Research telemetry for one forward. Never canonical state."""

    selected_slot: int = -1
    n_occupied: int = 0
    top1_score: float = 0.0
    top2_score: float = 0.0
    score_margin: float = 0.0
    memory_residual_norm: float = 0.0
    hidden_norm: float = 0.0
    applied: bool = False
    value_path: str = VALUE_PATH_ALT_B

    def as_dict(self) -> dict[str, Any]:
        return {
            "selected_slot": self.selected_slot,
            "n_occupied": self.n_occupied,
            "top1_score": self.top1_score,
            "top2_score": self.top2_score,
            "score_margin": self.score_margin,
            "memory_residual_norm": self.memory_residual_norm,
            "hidden_norm": self.hidden_norm,
            "applied": self.applied,
            "value_path": self.value_path,
        }


def select_slot_cosine(
    query: torch.Tensor,
    keys: torch.Tensor,
    occupancy: torch.Tensor,
    *,
    eps: float = L2_EPS_DEFAULT,
) -> SlotSelection:
    """Deterministic occupied-slot argmax. No learned parameters."""
    if query.ndim == 0:
        raise InvalidConfigError("query key must be a vector")
    q = query.reshape(-1).float()
    k = keys.to(device=q.device).float()
    occ = occupancy.detach().to(device=q.device).float().reshape(-1)
    occupied = [i for i in range(int(occ.numel())) if float(occ[i].item()) > 0.0]
    n = int(k.shape[0])
    if not occupied:
        return SlotSelection(
            selected_slot=-1,
            n_occupied=0,
            top1_score=0.0,
            top2_score=0.0,
            score_margin=0.0,
            scores=[0.0] * n,
            occupied=[],
        )
    scores = cosine_matrix(q.unsqueeze(0), k, eps=eps)[0]
    mask = occ <= 0
    scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    selected = int(scores.argmax(dim=-1).item())
    finite = scores[torch.isfinite(scores)]
    ranked = torch.sort(finite, descending=True).values
    top1 = float(ranked[0].item()) if int(ranked.numel()) else 0.0
    top2 = float(ranked[1].item()) if int(ranked.numel()) > 1 else 0.0
    return SlotSelection(
        selected_slot=selected,
        n_occupied=len(occupied),
        top1_score=top1,
        top2_score=top2,
        score_margin=float(top1 - top2) if int(ranked.numel()) > 1 else 0.0,
        scores=[float(x) for x in scores.detach().float().tolist()],
        occupied=occupied,
    )


class StructuredReadbackV2(nn.Module):
    """Static structured readback parameters for one insertion depth."""

    name = READER_NAME
    family = READER_FAMILY

    def __init__(
        self,
        *,
        hidden_dim: int,
        e_dim: int,
        n_slots: int,
        layer_index: int,
        seed: int = INIT_SEED,
        init_gate: float = GATE_INIT,
        use_adapter: bool = False,
    ) -> None:
        super().__init__()
        if layer_index in FORBIDDEN_LAYERS:
            raise InvalidConfigError(f"layer {layer_index} is forbidden for STRUCTURED_READBACK_V2")
        if layer_index not in INSERTION_LAYERS:
            raise InvalidConfigError(
                f"layer {layer_index} is not one of the frozen insertion depths {INSERTION_LAYERS}"
            )
        self.hidden_dim = int(hidden_dim)
        self.e_dim = int(e_dim)
        self.n_slots = int(n_slots)
        self.layer_index = int(layer_index)
        self.init_seed = int(seed)
        self.init_kind = INIT_KIND
        self.init_gate = float(init_gate)
        self.use_adapter = bool(use_adapter)
        self.g = nn.Parameter(torch.tensor(float(init_gate)))
        self.bridge = ValueBridge(e_dim=self.e_dim, hidden_dim=self.hidden_dim)
        self.force_no_memory = False
        self.capture_telemetry = False
        self.last_telemetry: MemoryResidualTelemetry | None = None
        self.last_selection: SlotSelection | None = None
        self._bound_value: torch.Tensor | None = None
        self._bound_slot: int | None = None
        self._alt_b_up: torch.Tensor | None = None
        self.reset_declared_init()
        if not self.use_adapter:
            self.freeze_bridge()

    def attach_alt_b_up(self, w_up: torch.Tensor) -> None:
        """Frozen ALT-B reconstruction matrix. Not a reader parameter."""
        if tuple(int(x) for x in w_up.shape) != (self.hidden_dim, self.e_dim):
            raise InvalidConfigError(
                f"ALT-B W_up must be [{self.hidden_dim}, {self.e_dim}], got {tuple(w_up.shape)}"
            )
        self._alt_b_up = w_up.detach()

    def enable_adapter(self) -> None:
        self.use_adapter = True
        for param in self.bridge.parameters():
            param.requires_grad_(True)

    def freeze_bridge(self) -> None:
        for param in self.bridge.parameters():
            param.requires_grad_(False)

    def reset_declared_init(self) -> None:
        """Prospectively declared simple initialization. No data-dependent tuning."""
        generator = torch.Generator().manual_seed(self.init_seed + 1000 * self.layer_index)
        with torch.no_grad():
            down_std = 1.0 / math.sqrt(float(self.e_dim))
            up_std = 1.0 / math.sqrt(float(self.bridge.bottleneck))
            self.bridge.down.weight.copy_(
                torch.empty(self.bridge.down.weight.shape, dtype=torch.float32).normal_(
                    mean=0.0, std=down_std, generator=generator
                )
            )
            self.bridge.up.weight.copy_(
                torch.empty(self.bridge.up.weight.shape, dtype=torch.float32).normal_(
                    mean=0.0, std=up_std, generator=generator
                )
            )
            self.bridge.norm.weight.fill_(1.0)
            self.g.fill_(float(self.init_gate))

    def init_manifest(self) -> dict[str, Any]:
        return {
            "init_kind": self.init_kind,
            "init_seed": self.init_seed,
            "layer_index": self.layer_index,
            "gate_init": self.init_gate,
            "gate_selection_rule": (
                "mechanically selected static scalar g=1.0; not tuned against qualification outputs"
            ),
            "adapter_down_std": 1.0 / math.sqrt(float(self.e_dim)),
            "adapter_up_std": 1.0 / math.sqrt(float(self.bridge.bottleneck)),
            "adapter_norm_weight_init": 1.0,
            "activation": "silu",
            "data_dependent_calibration": False,
            "use_adapter": self.use_adapter,
        }

    def trainable_parameters(self) -> list[nn.Parameter]:
        if self.use_adapter:
            return [p for p in self.parameters() if p.requires_grad]
        return []

    def parameter_count(self) -> int:
        if self.use_adapter:
            return int(self.g.numel()) + self.bridge.parameter_count()
        return int(self.g.numel())

    def live_parameter_names(self) -> tuple[str, ...]:
        return STATIC_PARAM_NAMES_ADAPTER if self.use_adapter else STATIC_PARAM_NAMES_UNTRAINED

    def parameter_manifest(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        live = set(self.live_parameter_names())
        for name, param in self.named_parameters():
            active = name in live or (self.use_adapter and name.startswith("bridge."))
            if name == "g":
                active = True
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
        items = []
        if self.use_adapter:
            items = list(self.named_parameters())
        else:
            items = [("g", self.g)]
        for name, param in sorted(items, key=lambda kv: kv[0]):
            digest.update(name.encode("utf-8"))
            digest.update(str(param.dtype).encode("utf-8"))
            digest.update(str(tuple(int(x) for x in param.shape)).encode("utf-8"))
            digest.update(param.detach().float().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def static_state_dict(self) -> dict[str, torch.Tensor]:
        if self.use_adapter:
            return {k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}
        return {"g": self.g.detach().float().cpu().contiguous()}

    def load_static_state_dict(self, payload: dict[str, torch.Tensor]) -> None:
        device = self.g.device
        mapped = {k: v.to(device=device) for k, v in payload.items()}
        if "g" not in mapped:
            raise InvalidConfigError("structured reader checkpoint missing g")
        with torch.no_grad():
            self.g.copy_(mapped["g"])
        if self.use_adapter:
            missing = [k for k in self.state_dict() if k != "g" and k not in mapped]
            if missing:
                raise InvalidConfigError(f"adapter checkpoint missing {missing}")
            self.load_state_dict({**self.state_dict(), **mapped})

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(False)

    def unfreeze_adapter(self) -> None:
        if not self.use_adapter:
            raise InvalidConfigError("untrained structured path has no trainable adapter")
        self.g.requires_grad_(True)
        for param in self.bridge.parameters():
            param.requires_grad_(True)

    def bind(self, slot: int | None, value: torch.Tensor | None) -> None:
        self._bound_slot = None if slot is None else int(slot)
        self._bound_value = value

    def clear_ephemeral(self) -> None:
        self._bound_value = None
        self._bound_slot = None
        self.last_telemetry = None
        self.last_selection = None

    def has_ephemeral(self) -> bool:
        return any(getattr(self, attr) is not None for attr in _BOUND_ATTRS)

    def reconstruct_h_mem(self, value: torch.Tensor) -> torch.Tensor:
        if self.use_adapter:
            return cast(torch.Tensor, self.bridge(value))
        if self._alt_b_up is None:
            raise InvalidConfigError("untrained path requires frozen ALT-B W_up")
        hidden = value.float() @ self._alt_b_up.to(device=value.device).float().transpose(0, 1)
        return parameter_free_rmsnorm(hidden)

    def memory_residual(self, hidden: torch.Tensor) -> tuple[torch.Tensor | None, bool]:
        if self.force_no_memory:
            return None, False
        value = self._bound_value
        slot = self._bound_slot
        if value is None or slot is None or int(slot) < 0:
            return None, False
        h_mem = self.reconstruct_h_mem(value.to(device=hidden.device))
        residual = self.g.float() * h_mem
        if residual.ndim == 1:
            residual = residual.view(1, 1, -1)
        elif residual.ndim == 2:
            residual = residual.view(residual.shape[0], 1, residual.shape[-1])
        if self.capture_telemetry:
            selection = self.last_selection
            self.last_telemetry = MemoryResidualTelemetry(
                selected_slot=int(slot),
                n_occupied=selection.n_occupied if selection is not None else 1,
                top1_score=selection.top1_score if selection is not None else 0.0,
                top2_score=selection.top2_score if selection is not None else 0.0,
                score_margin=selection.score_margin if selection is not None else 0.0,
                memory_residual_norm=float(
                    torch.linalg.vector_norm(residual.float().reshape(-1)).item()
                ),
                hidden_norm=float(torch.linalg.vector_norm(hidden[0, -1].float()).item()),
                applied=True,
                value_path=VALUE_PATH_ADAPTER if self.use_adapter else VALUE_PATH_ALT_B,
            )
        return residual, True

    def apply_to_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        residual, applied = self.memory_residual(hidden)
        if residual is None or not applied:
            return hidden
        return hidden + residual.to(dtype=hidden.dtype)


class StructuredReadbackHook:
    """Install ``STRUCTURED_READBACK_V2`` on one frozen decoder layer."""

    def __init__(self, module: nn.Module, reader: StructuredReadbackV2) -> None:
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
        return self.reader.apply_to_hidden(output)

    def install(self) -> None:
        if self._handle is not None:
            raise InvalidConfigError("structured readback hook already installed")
        layers = self._layers()
        if self.layer_index < 0 or self.layer_index >= len(layers):
            raise InvalidConfigError(f"insertion layer {self.layer_index} out of range")
        self._handle = layers[self.layer_index].register_forward_hook(self._hook)

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.reader.clear_ephemeral()

    def __enter__(self) -> StructuredReadbackHook:
        self.install()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()


@contextmanager
def bound_selected(
    reader: StructuredReadbackV2,
    slot: int | None,
    value: torch.Tensor | None,
    *,
    force_no_memory: bool = False,
    capture_telemetry: bool = False,
    selection: SlotSelection | None = None,
) -> Iterator[StructuredReadbackV2]:
    """Bind one selected slot value for one forward and destroy it on exit."""
    prev_force = reader.force_no_memory
    prev_capture = reader.capture_telemetry
    reader.force_no_memory = bool(force_no_memory)
    reader.capture_telemetry = bool(capture_telemetry)
    if selection is not None:
        reader.last_selection = selection
    reader.bind(slot, value)
    try:
        yield reader
    finally:
        reader.bind(None, None)
        reader.force_no_memory = prev_force
        reader.capture_telemetry = prev_capture
        reader.last_selection = None
        reader.last_telemetry = None


def assert_no_ephemeral_retention(reader: StructuredReadbackV2) -> list[str]:
    """Fail-closed audit: no current-forward memory tensor may survive."""
    retained: list[str] = []
    for attr in _BOUND_ATTRS:
        if getattr(reader, attr) is not None:
            retained.append(attr)
    declared = {"g"}
    for name, value in vars(reader).items():
        if name.startswith("_parameters") or name.startswith("_buffers"):
            continue
        if isinstance(value, torch.Tensor) and name not in declared and name != "_alt_b_up":
            retained.append(name)
    if reader.last_selection is not None:
        retained.append("last_selection")
    if reader.last_telemetry is not None:
        retained.append("last_telemetry")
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


def architecture_manifest(reader: StructuredReadbackV2) -> dict[str, Any]:
    adapter_count = reader.bridge.parameter_count() + int(reader.g.numel())
    return {
        "reader_name": READER_NAME,
        "reader_family": READER_FAMILY,
        "legacy_reader_name": LEGACY_READER_NAME,
        "legacy_reader_status": LEGACY_READER_NAME,
        "cross_attention_reader_name": CROSS_ATTENTION_READER_NAME,
        "cross_attention_reader_status": CROSS_ATTENTION_STATUS,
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
        "addressing": {
            "kind": "deterministic_cosine_top1",
            "query_encoder": "frozen_pca_of_current_query_last_hidden",
            "score": "cosine(q_current, E.keys_i) over occupied slots",
            "selection": "argmax",
            "tie_rule": TIE_RULE,
            "learned_query_projection": False,
            "learned_key_projection": False,
            "learned_slot_router": False,
            "query_level_once_per_response": True,
            "token_by_token_dynamic_switching": False,
            "prior_tokens_or_history_in_retrieval": False,
        },
        "value_path_untrained": VALUE_PATH_ALT_B,
        "value_path_adapter": VALUE_PATH_ADAPTER,
        "use_adapter": reader.use_adapter,
        "residual_form_untrained": "H_l' = H_l + g * parameter_free_rmsnorm(ALT_B_UP(v))",
        "residual_form_adapter": (
            "H_l' = H_l + g * RMSNorm(Linear_256_4096(silu(Linear_1024_256(v))))"
        ),
        "adapter_bottleneck": ADAPTER_HIDDEN,
        "adapter_parameter_count_including_gate": adapter_count,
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
    alt_b_up: torch.Tensor | None = None,
) -> StructuredReadbackV2:
    reader = StructuredReadbackV2(
        hidden_dim=hidden_dim,
        e_dim=e_dim,
        n_slots=n_slots,
        layer_index=layer_index,
        use_adapter=use_adapter,
    )
    if alt_b_up is not None:
        reader.attach_alt_b_up(alt_b_up)
    reader.to(device=device)
    if alt_b_up is not None:
        reader.attach_alt_b_up(alt_b_up.to(device=device))
    return reader
