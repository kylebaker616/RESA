"""Compact context/access state S. F01 no-op; F05 activates GDN2-style S."""

from __future__ import annotations

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.memory.contracts import VARIANT_NOOP
from pom_resa_full.state.schema import ContextState

VARIANT_GDN2 = "gdn2"


def last_token_hidden(hidden: torch.Tensor) -> torch.Tensor:
    """Select the last-token feature used as φ(h). Transient; not canonical."""
    if hidden.ndim == 3:
        return hidden[0, -1]
    if hidden.ndim == 2:
        return hidden[0]
    if hidden.ndim == 1:
        return hidden
    raise InvalidConfigError("S hidden must be [B,T,D], [B,D], or [D]")


class ContextStateModule:
    name = "context_state"
    variant = VARIANT_NOOP

    def is_noop(self) -> bool:
        return self.variant == VARIANT_NOOP

    def step(self, hidden: torch.Tensor, state: ContextState | None) -> ContextState | None:
        raise NotImplementedError

    def parameters(self) -> list[nn.Parameter]:
        return []


class NoOpContextState(ContextStateModule):
    """Explicit no-op: S is not updated and remains absent or cloned."""

    variant = VARIANT_NOOP

    def step(self, hidden: torch.Tensor, state: ContextState | None) -> ContextState | None:
        _ = hidden
        return state.clone() if state is not None else None


class GatedDeltaNet2(nn.Module):
    """Vector GDN2-style recurrence: decoupled erase α and delta-rule write β.

    ``s' = α ⊙ (s − β (s·k̂) k̂) + β v`` with k, v, α, β from φ(h).
    Canonical trajectory state is only the vector ``s`` (no conv buffer).
    """

    def __init__(
        self,
        input_dim: int,
        state_dim: int,
        *,
        erase_init_bias: float = 2.0,
        write_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim < 1 or state_dim < 1:
            raise InvalidConfigError("GDN2 input_dim and state_dim must be >= 1")
        self.input_dim = int(input_dim)
        self.state_dim = int(state_dim)
        self.W_k = nn.Linear(input_dim, state_dim, bias=False)
        self.W_v = nn.Linear(input_dim, state_dim, bias=False)
        self.W_alpha = nn.Linear(input_dim, state_dim)
        self.W_beta = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.W_alpha.weight)
        nn.init.constant_(self.W_alpha.bias, float(erase_init_bias))
        nn.init.zeros_(self.W_beta.weight)
        nn.init.constant_(self.W_beta.bias, float(write_init_bias))

    def recurrence(self, hidden: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Differentiable S update. ``hidden`` must already be detached from the backbone."""
        h = last_token_hidden(hidden).float()
        s = state.float().reshape(-1)
        if int(s.numel()) != self.state_dim:
            raise InvalidConfigError(
                f"GDN2 state dim {int(s.numel())} != configured {self.state_dim}"
            )
        device = self.W_k.weight.device
        h = h.to(device=device)
        s = s.to(device=device)
        k = self.W_k(h)
        v = torch.tanh(self.W_v(h))
        alpha = torch.sigmoid(self.W_alpha(h))
        beta = torch.sigmoid(self.W_beta(h)).reshape(())
        k_hat = k / k.norm().clamp_min(1e-12)
        erased = s - beta * (s * k_hat).sum() * k_hat
        out: torch.Tensor = alpha * erased + beta * v
        return out


class SReadout(nn.Module):
    """Deployed S readout ρ(S) plus schema classifier. Not a flattened probe."""

    def __init__(self, state_dim: int, n_contexts: int = 2) -> None:
        super().__init__()
        if n_contexts < 2:
            raise InvalidConfigError("S readout requires n_contexts >= 2")
        self.state_dim = int(state_dim)
        self.n_contexts = int(n_contexts)
        self.rho = nn.Linear(state_dim, state_dim)
        self.cls = nn.Linear(state_dim, n_contexts)

    def rho_vec(self, state: torch.Tensor) -> torch.Tensor:
        s = state.float().reshape(-1).to(device=self.rho.weight.device)
        rho: torch.Tensor = torch.tanh(self.rho(s))
        return rho

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        scores: torch.Tensor = self.cls(self.rho_vec(state))
        return scores

    def predict(self, state: torch.Tensor) -> int:
        return int(self.logits(state).argmax().item())


class GDN2ContextState(ContextStateModule):
    """Live GDN2 S operator + deployed readout. Query-bias scale starts at 0."""

    variant = VARIANT_GDN2

    def __init__(
        self,
        *,
        input_dim: int,
        state_dim: int,
        n_contexts: int = 2,
        erase_init_bias: float = 2.0,
        write_init_bias: float = 0.0,
    ) -> None:
        self.delta = GatedDeltaNet2(
            input_dim,
            state_dim,
            erase_init_bias=erase_init_bias,
            write_init_bias=write_init_bias,
        )
        self.readout = SReadout(state_dim, n_contexts=n_contexts)
        self.W_q = nn.Linear(state_dim, input_dim)
        self.context_gate_scale = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.W_q.weight)
        nn.init.zeros_(self.W_q.bias)
        self.state_dim = int(state_dim)
        self.input_dim = int(input_dim)

    def is_noop(self) -> bool:
        return False

    def to(self, device: torch.device | str) -> GDN2ContextState:
        self.delta = self.delta.to(device)
        self.readout = self.readout.to(device)
        self.W_q = self.W_q.to(device)
        self.context_gate_scale = nn.Parameter(self.context_gate_scale.data.to(device))
        return self

    def parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        params.extend(list(self.delta.parameters()))
        params.extend(list(self.readout.parameters()))
        params.extend(list(self.W_q.parameters()))
        params.append(self.context_gate_scale)
        return params

    def operator_parameters(self) -> list[nn.Parameter]:
        """S interface/operator only: GDN2 + deployed readout. Not the E query bias."""
        params: list[nn.Parameter] = []
        params.extend(list(self.delta.parameters()))
        params.extend(list(self.readout.parameters()))
        return params

    def freeze_query_bias(self) -> None:
        for param in self.W_q.parameters():
            param.requires_grad_(False)
        self.context_gate_scale.requires_grad_(False)

    def state_dict(self) -> dict[str, torch.Tensor]:
        payload: dict[str, torch.Tensor] = {}
        for key, value in self.delta.state_dict().items():
            payload[f"delta.{key}"] = value.detach().cpu().contiguous()
        for key, value in self.readout.state_dict().items():
            payload[f"readout.{key}"] = value.detach().cpu().contiguous()
        for key, value in self.W_q.state_dict().items():
            payload[f"W_q.{key}"] = value.detach().cpu().contiguous()
        payload["context_gate_scale"] = self.context_gate_scale.detach().cpu().contiguous()
        return payload

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        delta = {k[len("delta.") :]: v for k, v in state_dict.items() if k.startswith("delta.")}
        readout = {
            k[len("readout.") :]: v for k, v in state_dict.items() if k.startswith("readout.")
        }
        w_q = {k[len("W_q.") :]: v for k, v in state_dict.items() if k.startswith("W_q.")}
        self.delta.load_state_dict(delta)
        self.readout.load_state_dict(readout)
        self.W_q.load_state_dict(w_q)
        with torch.no_grad():
            self.context_gate_scale.copy_(
                state_dict["context_gate_scale"].reshape(()).to(self.context_gate_scale.device)
            )

    def empty_state(self) -> ContextState:
        return ContextState(hidden=torch.zeros(self.state_dim, dtype=torch.float32))

    def recurrence(self, hidden: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.delta.recurrence(hidden, state)

    def step(self, hidden: torch.Tensor, state: ContextState | None) -> ContextState | None:
        if state is None:
            current = torch.zeros(
                self.state_dim, dtype=torch.float32, device=self.delta.W_k.weight.device
            )
        else:
            current = state.hidden
        updated = self.recurrence(hidden, current)
        return ContextState(hidden=updated.detach().cpu().contiguous())

    def query_bias(self, state: ContextState) -> torch.Tensor:
        """Additive read/write query bias. Zero at init (context_gate_scale=0)."""
        rho = self.readout.rho_vec(state.hidden)
        bias: torch.Tensor = self.context_gate_scale.to(device=rho.device) * self.W_q(rho)
        return bias
