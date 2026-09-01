"""Static shared hidden<->E projections for 8B feasibility.

These parameters may depend on backbone hidden size, are shared across
trajectories, and are NOT canonical state. Trajectory-written E/S remain
at the existing RESA dimensions (K/V 1024, S 32).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError

CANONICAL_E_DIM = 1024
CANONICAL_S_DIM = 32
CANONICAL_N_SLOTS = 32


class StaticSharedProjection(nn.Module):
    """Tied down/up maps: E_dim <- hidden and hidden <- E_dim.

    ``W_up = W_down.T``. Determined from the frozen unembedding (PCA), not
    from F02 evaluation labels. Shared across trajectories.
    """

    def __init__(self, *, hidden_dim: int, e_dim: int = CANONICAL_E_DIM) -> None:
        super().__init__()
        if hidden_dim < 1 or e_dim < 1:
            raise InvalidConfigError("projection dims must be >= 1")
        if e_dim > hidden_dim:
            raise InvalidConfigError("canonical E dim must not exceed backbone hidden size")
        self.hidden_dim = int(hidden_dim)
        self.e_dim = int(e_dim)
        self.w_down = nn.Parameter(torch.empty(e_dim, hidden_dim), requires_grad=False)
        nn.init.zeros_(self.w_down)

    def extra_repr(self) -> str:
        return f"hidden_dim={self.hidden_dim}, e_dim={self.e_dim}, tied=True"

    @property
    def w_up(self) -> torch.Tensor:
        return self.w_down.transpose(0, 1)

    def project_down(self, hidden: torch.Tensor) -> torch.Tensor:
        vec = hidden.reshape(-1, self.hidden_dim).to(
            device=self.w_down.device, dtype=self.w_down.dtype
        )
        out = vec @ self.w_down.transpose(0, 1)
        if hidden.ndim == 1:
            return out.reshape(self.e_dim)
        if hidden.ndim == 2 and hidden.shape[-1] == self.hidden_dim:
            return out.reshape(hidden.shape[0], self.e_dim)
        return out

    def project_up(self, encoded: torch.Tensor) -> torch.Tensor:
        vec = encoded.reshape(-1, self.e_dim).to(device=self.w_down.device, dtype=self.w_down.dtype)
        out = vec @ self.w_up.transpose(0, 1)
        if encoded.ndim == 1:
            return out.reshape(self.hidden_dim)
        if encoded.ndim == 2 and encoded.shape[-1] == self.e_dim:
            return out.reshape(encoded.shape[0], self.hidden_dim)
        return out

    def parameter_count(self) -> int:
        return int(self.w_down.numel())

    def as_census(self) -> dict[str, Any]:
        return {
            "kind": "static_shared_tied_pca_unembed",
            "hidden_dim": self.hidden_dim,
            "e_dim": self.e_dim,
            "n_parameters": self.parameter_count(),
            "requires_grad": bool(self.w_down.requires_grad),
            "canonical_state": False,
            "shared_across_trajectories": True,
            "logical_bytes": int(self.w_down.numel() * self.w_down.element_size()),
        }


def pca_tied_projection(
    unembed: torch.Tensor,
    *,
    e_dim: int = CANONICAL_E_DIM,
    seed: int = 0,
    sample_rows: int = 8192,
) -> StaticSharedProjection:
    """Fit a tied PCA projection from frozen unembedding rows only.

    Not trained on F02 fixtures, cues, answers, or evaluation labels.
    """
    if unembed.ndim != 2:
        raise InvalidConfigError("unembedding must be [vocab, hidden]")
    hidden_dim = int(unembed.shape[1])
    weight = unembed.detach().float()
    n_vocab = int(weight.shape[0])
    n = min(int(sample_rows), n_vocab)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randperm(n_vocab, generator=generator)[:n].to(device=weight.device)
    sample = weight[idx]
    _u, _s, v = torch.pca_lowrank(sample, q=int(e_dim), center=True, niter=4)
    # v: [hidden, e_dim] orthonormal columns.
    proj = StaticSharedProjection(hidden_dim=hidden_dim, e_dim=e_dim)
    with torch.no_grad():
        proj.w_down.copy_(v.transpose(0, 1).detach().contiguous().cpu())
    proj.w_down.requires_grad_(False)
    return proj


def svd_unembed_ncenter_tied(
    unembed: torch.Tensor,
    *,
    e_dim: int = CANONICAL_E_DIM,
    niter: int = 4,
) -> StaticSharedProjection:
    """Rank-``e_dim`` SVD of ALL frozen unembedding rows. No centering.

    Output-aware reconstruction of the lm_head geometry. Does not subsample
    rows, does not use F02 cue/answer labels, and is not a reader.
    """
    if unembed.ndim != 2:
        raise InvalidConfigError("unembedding must be [vocab, hidden]")
    hidden_dim = int(unembed.shape[1])
    weight = unembed.detach().float()
    _u, _s, v = torch.pca_lowrank(weight, q=int(e_dim), center=False, niter=int(niter))
    proj = StaticSharedProjection(hidden_dim=hidden_dim, e_dim=e_dim)
    with torch.no_grad():
        proj.w_down.copy_(v.transpose(0, 1).detach().contiguous().cpu())
    proj.w_down.requires_grad_(False)
    return proj


def svd_last_mlp_tied(
    down_proj_weight: torch.Tensor,
    *,
    hidden_dim: int,
    e_dim: int = CANONICAL_E_DIM,
    niter: int = 4,
) -> StaticSharedProjection:
    """Orthogonal hidden-space basis from frozen last-layer MLP ``down_proj``.

    ``down_proj.weight`` is ``[hidden, intermediate]``. Columns live in hidden
    space. Not trained on F02 labels. Not a reader.
    """
    if down_proj_weight.ndim != 2:
        raise InvalidConfigError("last MLP down_proj weight must be rank-2")
    weight = down_proj_weight.detach().float()
    if int(weight.shape[0]) != int(hidden_dim):
        raise InvalidConfigError(
            f"last MLP down_proj out_features {int(weight.shape[0])} != hidden_dim {hidden_dim}"
        )
    samples = weight.transpose(0, 1).contiguous()
    _u, _s, v = torch.pca_lowrank(samples, q=int(e_dim), center=False, niter=int(niter))
    proj = StaticSharedProjection(hidden_dim=hidden_dim, e_dim=e_dim)
    with torch.no_grad():
        proj.w_down.copy_(v.transpose(0, 1).detach().contiguous().cpu())
    proj.w_down.requires_grad_(False)
    return proj
