"""Fresh-process restore helper: only model parameters + input + canonical snapshot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder, build_decoder
from pom_resa_full.config import ChassisConfig, load_chassis_config
from pom_resa_full.errors import RestoreMismatchError
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import IntegratedMemoryState
from pom_resa_full.state.serializer import load_state, save_state

SNAPSHOT_INPUT = "input_ids.pt"
SNAPSHOT_LOGITS = "logits.pt"
SNAPSHOT_BACKBONE = "backbone.pt"
SNAPSHOT_META = "restore_meta.pt"


def snapshot_paths(directory: Path) -> dict[str, Path]:
    return {
        "dir": directory,
        "input": directory / SNAPSHOT_INPUT,
        "logits": directory / SNAPSHOT_LOGITS,
        "backbone": directory / SNAPSHOT_BACKBONE,
    }


def write_restore_snapshot(
    directory: Path,
    *,
    state: IntegratedMemoryState,
    input_ids: torch.Tensor,
    logits: torch.Tensor,
    backbone_state: dict[str, Any] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_state(state, directory)
    torch.save(input_ids.detach().cpu(), directory / SNAPSHOT_INPUT)
    torch.save(logits.detach().cpu(), directory / SNAPSHOT_LOGITS)
    if backbone_state is not None:
        torch.save(backbone_state, directory / SNAPSHOT_BACKBONE)
    return directory


def load_restore_snapshot(directory: Path) -> dict[str, Any]:
    backbone_path = directory / SNAPSHOT_BACKBONE
    backbone = None
    if backbone_path.is_file():
        backbone = torch.load(backbone_path, map_location="cpu", weights_only=True)
    return {
        "state": load_state(directory),
        "input_ids": torch.load(directory / SNAPSHOT_INPUT, map_location="cpu", weights_only=True),
        "logits": torch.load(directory / SNAPSHOT_LOGITS, map_location="cpu", weights_only=True),
        "backbone": backbone,
    }


def rebuild_chassis_from_snapshot(
    config: ChassisConfig, directory: Path
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    from pom_resa_full.chassis import build_chassis

    payload = load_restore_snapshot(directory)
    decoder = build_decoder(config.backbone)
    backbone = payload.get("backbone")
    if backbone is not None:
        decoder.load_state_dict(backbone)
    chassis = build_chassis(config, state=payload["state"], decoder=decoder)
    return chassis, payload["input_ids"], payload["logits"]


def compare_logits(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> dict[str, float]:
    diff = (left.float().cpu() - right.float().cpu()).abs()
    max_abs = float(diff.max().item())
    if max_abs > atol and max_abs > rtol * float(left.float().abs().max().item() + 1e-12):
        raise RestoreMismatchError(
            f"logits diverged: max_abs={max_abs:.6g} atol={atol} rtol={rtol}"
        )
    return {"max_abs": max_abs, "atol": atol, "rtol": rtol}


def chassis_from_config_path(path: Path, decoder: FrozenDecoder | None = None) -> Any:
    from pom_resa_full.chassis import build_noop_chassis

    config = load_chassis_config(path)
    return build_noop_chassis(config, decoder=decoder)


def child_hash_from_dir(directory: Path) -> str:
    return hash_state(load_state(directory))
