"""MoNe-like fast-plastic lane F.

F01 ships an explicit no-op. F08 activates a rank-factorized delta-rule
fast-weight module around the frozen decoder. Trajectory state is only the
canonical ``FastPlasticState`` tensors; projections are frozen static
parameters (not F).
"""

from __future__ import annotations

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import FastPlasticState, empty_fast_plastic

VARIANT_MONE_DELTA = "mone_delta_v1"


def last_token_hidden(hidden: torch.Tensor) -> torch.Tensor:
    """Select the last-token feature used as φ(h). Transient; not canonical."""
    if hidden.ndim == 3:
        return hidden[0, -1]
    if hidden.ndim == 2:
        return hidden[0]
    if hidden.ndim == 1:
        return hidden
    raise InvalidConfigError("F hidden must be [B,T,D], [B,D], or [D]")


def _l2_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    denom = torch.linalg.vector_norm(x).clamp_min(eps)
    normalized: torch.Tensor = x / denom
    return normalized


class FastPlasticMemory:
    name = "fast_plastic"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def read(self, hidden: torch.Tensor, state: FastPlasticState | None) -> torch.Tensor | None:
        raise NotImplementedError

    def update(
        self,
        hidden: torch.Tensor,
        state: FastPlasticState | None,
        *,
        value: torch.Tensor | None = None,
    ) -> FastPlasticState | None:
        raise NotImplementedError


class NoOpFastPlastic(FastPlasticMemory):
    """Explicit no-op: no residual, no F update, no silent momentum."""

    variant = VARIANT_NOOP

    def read(self, hidden: torch.Tensor, state: FastPlasticState | None) -> torch.Tensor | None:
        _ = hidden
        _ = state
        return None

    def update(
        self,
        hidden: torch.Tensor,
        state: FastPlasticState | None,
        *,
        value: torch.Tensor | None = None,
    ) -> FastPlasticState | None:
        _ = hidden
        _ = value
        return state.clone() if state is not None else None


class MoNeDeltaFastPlastic(FastPlasticMemory):
    """Smallest practical MoNe-like fast weight: one layer, rank-r delta rule.

    Canonical F (all required for continuation):
    - ``fast_weights`` [L, R, D]: associative matrix W per layer
    - ``momentum`` [L, R, D]: heavy-ball velocity (also Nesterov look-ahead)
    - ``update_acc`` [L, R, D]: previous delta mixed into the next velocity
    - ``step_counter``: scalar used by the decaying learning-rate schedule

    Static (not F): frozen random key/value projections. No optimizer state.
    """

    variant = VARIANT_MONE_DELTA

    def __init__(
        self,
        *,
        input_dim: int,
        n_layers: int,
        rank: int,
        hidden_dim: int,
        eta: float = 0.5,
        momentum_beta: float = 0.9,
        nesterov: float = 0.5,
        acc_mix: float = 0.1,
        lr_decay: float = 0.05,
        value_scale: float = 50.0,
        projection_seed: int = 0,
        l2_eps: float = 1e-12,
    ) -> None:
        if n_layers < 1 or rank < 1 or hidden_dim < 1 or input_dim < 1:
            raise InvalidConfigError("F n_layers, rank, hidden_dim, input_dim must be >= 1")
        if eta <= 0.0 or value_scale <= 0.0:
            raise InvalidConfigError("F eta and value_scale must be > 0")
        if not 0.0 <= momentum_beta < 1.0:
            raise InvalidConfigError("F momentum_beta must be in [0, 1)")
        if nesterov < 0.0 or acc_mix < 0.0 or lr_decay < 0.0:
            raise InvalidConfigError("F nesterov, acc_mix, lr_decay must be >= 0")
        if l2_eps <= 0.0:
            raise InvalidConfigError("F l2_eps must be > 0")
        self.input_dim = int(input_dim)
        self.n_layers = int(n_layers)
        self.rank = int(rank)
        self.mem_dim = int(hidden_dim)
        self.eta = float(eta)
        self.momentum_beta = float(momentum_beta)
        self.nesterov = float(nesterov)
        self.acc_mix = float(acc_mix)
        self.lr_decay = float(lr_decay)
        self.value_scale = float(value_scale)
        self.l2_eps = float(l2_eps)
        generator = torch.Generator().manual_seed(int(projection_seed))
        self.W_k = nn.Linear(self.input_dim, self.mem_dim, bias=False)
        self.W_v = nn.Linear(self.input_dim, self.rank, bias=False)
        with torch.no_grad():
            self.W_k.weight.copy_(_seeded_rows(self.mem_dim, self.input_dim, generator))
            self.W_v.weight.copy_(_seeded_rows(self.rank, self.input_dim, generator))
        self.W_k.requires_grad_(False)
        self.W_v.requires_grad_(False)

    def is_noop(self) -> bool:
        return False

    def to(self, device: torch.device | str) -> MoNeDeltaFastPlastic:
        self.W_k = self.W_k.to(device)
        self.W_v = self.W_v.to(device)
        return self

    def _module_device(self) -> torch.device:
        return self.W_k.weight.device

    def _state_on_device(self, state: FastPlasticState) -> FastPlasticState:
        device = self._module_device()
        return FastPlasticState(
            fast_weights=state.fast_weights.to(device=device),
            momentum=state.momentum.to(device=device),
            update_acc=state.update_acc.to(device=device),
            step_counter=state.step_counter.to(device=device),
        )

    def _state_to_cpu(self, state: FastPlasticState, *, dtype: torch.dtype) -> FastPlasticState:
        return FastPlasticState(
            fast_weights=state.fast_weights.detach().cpu().to(dtype=dtype),
            momentum=state.momentum.detach().cpu().to(dtype=dtype),
            update_acc=state.update_acc.detach().cpu().to(dtype=dtype),
            step_counter=state.step_counter.detach().cpu().to(dtype=torch.int64),
        )

    def parameters(self) -> list[nn.Parameter]:
        return []

    def static_parameters(self) -> list[nn.Parameter]:
        """Frozen projection weights. Static; not canonical F."""
        params: list[nn.Parameter] = []
        params.extend(list(self.W_k.parameters()))
        params.extend(list(self.W_v.parameters()))
        return params

    def empty_state(self, *, dtype: torch.dtype = torch.float32) -> FastPlasticState:
        return empty_fast_plastic(
            n_layers=self.n_layers,
            rank=self.rank,
            hidden_dim=self.mem_dim,
            dtype=dtype,
        )

    def encode_key(self, hidden: torch.Tensor) -> torch.Tensor:
        h = last_token_hidden(hidden).float().reshape(-1)
        if int(h.numel()) != self.input_dim:
            raise InvalidConfigError(
                f"F key dim {int(h.numel())} != configured input_dim {self.input_dim}"
            )
        device = self.W_k.weight.device
        encoded: torch.Tensor = self.W_k(_l2_normalize(h.to(device=device), self.l2_eps))
        return _l2_normalize(encoded, self.l2_eps)

    def encode_value(self, value: torch.Tensor) -> torch.Tensor:
        v = value.float().reshape(-1)
        if int(v.numel()) != self.input_dim:
            raise InvalidConfigError(
                f"F value dim {int(v.numel())} != configured input_dim {self.input_dim}"
            )
        device = self.W_v.weight.device
        encoded: torch.Tensor = self.W_v(v.to(device=device))
        return encoded

    def reconstruct(self, retrieved: torch.Tensor) -> torch.Tensor:
        """Adjoint of W_v: rank-r vector -> decoder residual. Static, not F."""
        r = retrieved.float().reshape(-1).to(device=self.W_v.weight.device)
        if int(r.numel()) != self.rank:
            raise InvalidConfigError(f"F retrieve dim {int(r.numel())} != rank {self.rank}")
        out: torch.Tensor = r @ self.W_v.weight
        return out

    def effective_weights(self, state: FastPlasticState) -> torch.Tensor:
        """Nesterov look-ahead W + ν m. Omitting momentum changes the read."""
        return state.fast_weights.float() + self.nesterov * state.momentum.float()

    def eta_t(self, step: torch.Tensor) -> float:
        t = float(step.detach().float().reshape(()).item())
        return self.eta / (1.0 + self.lr_decay * t)

    def read(self, hidden: torch.Tensor, state: FastPlasticState | None) -> torch.Tensor | None:
        if state is None:
            return None
        self._check_state(state)
        aligned = self._state_on_device(state)
        k = self.encode_key(hidden)
        residual = torch.zeros(self.input_dim, device=self._module_device(), dtype=torch.float32)
        weights = self.effective_weights(aligned)
        for layer in range(self.n_layers):
            retrieved = weights[layer] @ k
            residual = residual + self.reconstruct(retrieved)
        return residual

    def update(
        self,
        hidden: torch.Tensor,
        state: FastPlasticState | None,
        *,
        value: torch.Tensor | None = None,
    ) -> FastPlasticState | None:
        current = state.clone() if state is not None else self.empty_state()
        self._check_state(current)
        aligned = self._state_on_device(current)
        k = self.encode_key(hidden)
        target = last_token_hidden(hidden) if value is None else value
        v = self.encode_value(target)
        eta = self.eta_t(aligned.step_counter)
        new_w = aligned.fast_weights.float().clone()
        new_m = aligned.momentum.float().clone()
        new_u = aligned.update_acc.float().clone()
        weights = self.effective_weights(aligned)
        for layer in range(self.n_layers):
            pred = weights[layer] @ k
            err = v - pred
            delta = eta * torch.outer(err, k)
            velocity = (
                self.momentum_beta * aligned.momentum.float()[layer]
                + delta
                + self.acc_mix * aligned.update_acc.float()[layer]
            )
            new_m[layer] = velocity
            new_w[layer] = aligned.fast_weights.float()[layer] + velocity
            new_u[layer] = delta
        updated = FastPlasticState(
            fast_weights=new_w,
            momentum=new_m,
            update_acc=new_u,
            step_counter=aligned.step_counter.to(dtype=torch.int64) + 1,
        )
        return self._state_to_cpu(updated, dtype=current.fast_weights.dtype)

    def _check_state(self, state: FastPlasticState) -> None:
        expected = (self.n_layers, self.rank, self.mem_dim)
        if tuple(state.fast_weights.shape) != expected:
            raise InvalidConfigError(
                f"F.fast_weights shape {tuple(state.fast_weights.shape)} != {expected}"
            )


def _seeded_rows(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """Deterministic row-normalized projection. Frozen; not trajectory state."""
    weight = torch.randn(rows, cols, generator=generator)
    norms = torch.linalg.vector_norm(weight, dim=1, keepdim=True).clamp_min(1e-12)
    normalized: torch.Tensor = weight / norms
    return normalized
