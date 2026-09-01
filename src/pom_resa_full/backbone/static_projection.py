"""Static shared hidden<->E projections for 8B feasibility.

These parameters may depend on backbone hidden size, are shared across
trajectories, and are NOT canonical state. Trajectory-written E/S remain
at the existing RESA dimensions (K/V 1024, S 32).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from pom_resa_full.errors import InvalidConfigError

CANONICAL_E_DIM = 1024
CANONICAL_S_DIM = 32
CANONICAL_N_SLOTS = 32

KIND_PCA_UNEMBED = "static_shared_tied_pca_unembed"
KIND_SVD_LAST_MLP = "static_shared_tied_svd_last_mlp_down_proj"
SVD_ALGORITHM = "torch.linalg.svd_full_matrices_false_cpu"
SIGN_CONVENTION = (
    "each W_down row is flipped so the leftmost maximum-absolute-value "
    "component is strictly positive; zero-sign rows are left unchanged"
)
SORTING_CONVENTION = "descending_singular_values_as_returned_by_torch_linalg_svd"


class StaticSharedProjection(nn.Module):
    """Tied down/up maps: E_dim <- hidden and hidden <- E_dim.

    ``W_up = W_down.T``. Determined from the frozen unembedding (PCA) or a
    frozen last-MLP SVD, not from F02 evaluation labels. Shared across
    trajectories.
    """

    def __init__(self, *, hidden_dim: int, e_dim: int = CANONICAL_E_DIM) -> None:
        super().__init__()
        if hidden_dim < 1 or e_dim < 1:
            raise InvalidConfigError("projection dims must be >= 1")
        if e_dim > hidden_dim:
            raise InvalidConfigError("canonical E dim must not exceed backbone hidden size")
        self.hidden_dim = int(hidden_dim)
        self.e_dim = int(e_dim)
        self.kind = KIND_PCA_UNEMBED
        self.w_down = nn.Parameter(torch.empty(e_dim, hidden_dim), requires_grad=False)
        nn.init.zeros_(self.w_down)

    def extra_repr(self) -> str:
        return f"hidden_dim={self.hidden_dim}, e_dim={self.e_dim}, tied=True, kind={self.kind}"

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
            "kind": self.kind,
            "hidden_dim": self.hidden_dim,
            "e_dim": self.e_dim,
            "n_parameters": self.parameter_count(),
            "requires_grad": bool(self.w_down.requires_grad),
            "canonical_state": False,
            "shared_across_trajectories": True,
            "logical_bytes": int(self.w_down.numel() * self.w_down.element_size()),
        }

    def w_down_sha256(self) -> str:
        tensor = self.w_down.detach().cpu().contiguous()
        payload = tensor.view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(payload).hexdigest()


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
    proj.kind = KIND_SVD_LAST_MLP
    return proj


def canonicalize_basis_rows(basis: torch.Tensor) -> torch.Tensor:
    """Flip each row so the leftmost max-abs component is non-negative."""
    if basis.ndim != 2:
        raise InvalidConfigError("basis must be rank-2 [e_dim, hidden]")
    out = basis.clone()
    if int(out.numel()) == 0:
        return out
    abs_vals = out.abs()
    max_abs = abs_vals.max(dim=-1, keepdim=True).values
    is_max = abs_vals == max_abs
    idx = is_max.to(torch.int64).argmax(dim=-1)
    rows = torch.arange(out.shape[0], device=out.device)
    signs = torch.sign(out[rows, idx])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return out * signs.unsqueeze(-1)


def svd_last_mlp_tied_canonical(
    down_proj_weight: torch.Tensor,
    *,
    hidden_dim: int,
    e_dim: int = CANONICAL_E_DIM,
) -> tuple[StaticSharedProjection, dict[str, Any]]:
    """Deterministic CPU SVD of last-layer MLP ``down_proj`` with sign freeze.

    ``down_proj.weight`` is ``[hidden, intermediate]``. Columns live in hidden
    space. Derivation uses float32 on CPU. Not trained on F02 labels.
    """
    if down_proj_weight.ndim != 2:
        raise InvalidConfigError("last MLP down_proj weight must be rank-2")
    if int(down_proj_weight.shape[0]) != int(hidden_dim):
        raise InvalidConfigError(
            "last MLP down_proj out_features "
            f"{int(down_proj_weight.shape[0])} != hidden_dim {hidden_dim}"
        )
    source_dtype = str(down_proj_weight.dtype).replace("torch.", "")
    weight = down_proj_weight.detach().float().cpu().contiguous()
    samples = weight.transpose(0, 1).contiguous()
    _u, singular, vh = torch.linalg.svd(samples, full_matrices=False)
    rank = int(e_dim)
    if int(vh.shape[0]) < rank:
        raise InvalidConfigError("SVD rank is smaller than requested e_dim")
    basis = canonicalize_basis_rows(vh[:rank].contiguous())
    proj = StaticSharedProjection(hidden_dim=hidden_dim, e_dim=rank)
    with torch.no_grad():
        proj.w_down.copy_(basis)
    proj.w_down.requires_grad_(False)
    proj.kind = KIND_SVD_LAST_MLP
    meta = {
        "algorithm": SVD_ALGORITHM,
        "dtype_used_to_derive": "float32",
        "source_tensor_dtype": source_dtype,
        "rank": rank,
        "sorting_convention": SORTING_CONVENTION,
        "sign_convention": SIGN_CONVENTION,
        "w_down_shape": list(proj.w_down.shape),
        "w_up_shape": [int(proj.hidden_dim), int(proj.e_dim)],
        "source_weight_shape": list(down_proj_weight.shape),
        "singular_values_head": [float(x) for x in singular[:8].tolist()],
        "singular_values_tail": [float(x) for x in singular[rank - 8 : rank].tolist()],
        "niter": None,
        "centered": False,
        "uses_f02_labels": False,
        "canonical_state": False,
    }
    return proj, meta


def save_static_projection_npy(projection: StaticSharedProjection, path: Path) -> str:
    """Serialize W_down as float32 ``.npy``. Static parameter, not trajectory state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    array = projection.w_down.detach().cpu().contiguous().float().numpy()
    np.save(path, array)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def load_static_projection_npy(
    path: Path, *, hidden_dim: int, e_dim: int, kind: str
) -> StaticSharedProjection:
    loaded = np.load(path)
    tensor = torch.from_numpy(np.array(loaded, copy=True)).to(dtype=torch.float32)
    if tuple(tensor.shape) != (int(e_dim), int(hidden_dim)):
        raise InvalidConfigError(
            f"static projection shape {tuple(tensor.shape)} != {(e_dim, hidden_dim)}"
        )
    proj = StaticSharedProjection(hidden_dim=hidden_dim, e_dim=e_dim)
    with torch.no_grad():
        proj.w_down.copy_(tensor.contiguous())
    proj.w_down.requires_grad_(False)
    proj.kind = kind
    return proj


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    return hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
