"""Crash-safe COMPLETE DirectEOpt-40 compact-E checkpoints for D07.

Experimental orchestration only. Checkpoints are NOT POM inherited state.
Partial states are discarded. COMPLETE units may be reused after infrastructure
loss only when protocol fingerprints match.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.qwen3_8b import (
    QWEN3_8B_MODEL_ID,
    QWEN3_8B_REVISION,
    QWEN3_8B_TOKENIZER_REVISION,
)
from pom_resa_full.backbone.static_projection import CANONICAL_E_DIM
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d07_holdout import (
    CANONICAL_E_STEPS,
    DIRECT_EOPT_INIT,
    DIRECT_EOPT_LR,
    EXPECTED_COMPILER_SHA256,
    EXPECTED_NORM_CEILING,
    N_DIRECTION_PAIRS,
    SEED_NAMESPACE,
    SELECTED_M,
    localization_directional_pairs,
)
from pom_resa_full.g01_d01f4_ri04_d06_r01_checkpoints import (
    STATUS_COMPLETE,
    STATUS_NOT_STARTED,
    _assert_no_confirmation_fields,
    _fsync_path,
    atomic_write_json_file,
    discard_incomplete_tmps,
)
from pom_resa_full.g01_d01f4_ri04_d07 import (
    D06_R01_EVIDENCE_COMMIT,
    EXPECTED_DIRECTEOPT_SOURCE_SHA256,
    WORK_PACKAGE,
    assert_canonical_directeopt_source,
    expected_fixture_payloads,
)
from pom_resa_full.telemetry.artifact_manifest import sha256_file

CHECKPOINT_PROTOCOL_ID = "d07-directeopt40-complete-v1"
CHECKPOINT_DIR_NAME = "recovery_checkpoints"
CHECKPOINT_MANIFEST_NAME = "construction_checkpoint_manifest.json"
SIDES: tuple[str, ...] = ("A", "B")
N_EXPECTED_STATES = N_DIRECTION_PAIRS * len(SIDES)
CHECKPOINT_INTEGRITY_FAILURE = "D07_CHECKPOINT_INTEGRITY_FAILURE"
HOLDOUT_BARRIER_FAILURE = "D07_HOLDOUT_BARRIER_128_INCOMPLETE"


def expected_state_keys() -> list[tuple[str, str]]:
    return [
        (str(pair["pair_id"]), side) for pair in localization_directional_pairs() for side in SIDES
    ]


def state_key(pair_id: str, side: str) -> str:
    return f"{pair_id}:{side}"


def checkpoint_filename(pair_id: str, side: str) -> str:
    return f"{pair_id}__{side}.pt"


def tensor_sha256(tensor: torch.Tensor) -> str:
    blob = tensor.detach().cpu().contiguous().float().numpy().tobytes()
    return hashlib.sha256(blob).hexdigest()


def protocol_fingerprint() -> dict[str, Any]:
    expected = expected_fixture_payloads()
    return {
        "checkpoint_protocol_id": CHECKPOINT_PROTOCOL_ID,
        "work_package": WORK_PACKAGE,
        "constructor": "D04_R01_DIRECT_EOPT_VALUE",
        "m": int(SELECTED_M),
        "steps": int(CANONICAL_E_STEPS),
        "norm_ceiling": float(EXPECTED_NORM_CEILING),
        "optimizer": "adam",
        "learning_rate": float(DIRECT_EOPT_LR),
        "initialization": str(DIRECT_EOPT_INIT),
        "seed_namespace": SEED_NAMESPACE,
        "n_expected_states": int(N_EXPECTED_STATES),
        "identities_sha256": expected["manifest"]["identities_sha256"],
        "canonical_e_registration": expected["canonical_e"],
        "d06_r01_evidence_commit": D06_R01_EVIDENCE_COMMIT,
        "qwen_model_id": QWEN3_8B_MODEL_ID,
        "qwen_revision": QWEN3_8B_REVISION,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "expected_compiler_sha256": EXPECTED_COMPILER_SHA256,
        "directeopt_source_sha256": assert_canonical_directeopt_source(),
        "expected_directeopt_source_sha256": EXPECTED_DIRECTEOPT_SOURCE_SHA256,
        "e_dim": int(CANONICAL_E_DIM),
        "experimental_orchestration_artifact_only": True,
        "not_pom_inherited_state": True,
        "not_resa_persistent_state_budget": True,
    }


def empty_manifest(fingerprint: dict[str, Any], keys: list[tuple[str, str]]) -> dict[str, Any]:
    states: dict[str, Any] = {}
    for pair_id, side in keys:
        states[state_key(pair_id, side)] = {
            "status": STATUS_NOT_STARTED,
            "pair_id": pair_id,
            "side": side,
            "path": None,
            "sha256": None,
            "steps": None,
        }
    return {
        "n_expected": len(keys),
        "protocol_fingerprint": fingerprint,
        "experimental_orchestration_artifact_only": True,
        "not_pom_inherited_state": True,
        "states": states,
    }


def _read_json_object(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
    return loaded


@dataclass(frozen=True)
class LoadedCheckpoint:
    pair_id: str
    side: str
    key: torch.Tensor
    value: torch.Tensor
    sha256: str
    diagnostics: dict[str, Any]
    reused: bool


class ConstructionCheckpointStore:
    def __init__(self, artifact_dir: Path, *, fingerprint: dict[str, Any] | None = None) -> None:
        self.artifact_dir = artifact_dir
        self.ckpt_dir = artifact_dir / CHECKPOINT_DIR_NAME
        self.manifest_path = artifact_dir / CHECKPOINT_MANIFEST_NAME
        self.fingerprint = fingerprint if fingerprint is not None else protocol_fingerprint()
        self.keys = expected_state_keys()

    def startup_cleanup(self) -> list[str]:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        return discard_incomplete_tmps(self.ckpt_dir)

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        atomic_write_json_file(self.manifest_path, manifest)

    def load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            manifest = empty_manifest(self.fingerprint, self.keys)
            self._write_manifest(manifest)
            return manifest
        return _read_json_object(self.manifest_path)

    def summary(self, *, manifest: dict[str, Any] | None = None) -> tuple[int, int]:
        payload = manifest if manifest is not None else self.reconcile()
        n_complete = sum(
            1 for row in payload["states"].values() if row.get("status") == STATUS_COMPLETE
        )
        return n_complete, int(payload["n_expected"]) - n_complete

    def checkpoint_path(self, pair_id: str, side: str) -> Path:
        return self.ckpt_dir / checkpoint_filename(pair_id, side)

    def validate_payload(
        self,
        payload: dict[str, Any],
        *,
        pair_id: str,
        side: str,
        expected_sha256: str | None = None,
        path: Path | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _assert_no_confirmation_fields(
            {k: v for k, v in payload.items() if k != "key" and k != "value"}
        )
        if str(payload.get("schema")) != CHECKPOINT_PROTOCOL_ID:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if str(payload.get("pair_id")) != pair_id or str(payload.get("side")) != side:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if int(payload.get("steps_completed") or 0) != int(CANONICAL_E_STEPS):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        proto = payload.get("protocol") or {}
        if not isinstance(proto, dict):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        for field in (
            "checkpoint_protocol_id",
            "identities_sha256",
            "qwen_revision",
            "expected_compiler_sha256",
            "directeopt_source_sha256",
            "steps",
        ):
            if proto.get(field) != self.fingerprint.get(field):
                raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        key = payload.get("key")
        value = payload.get("value")
        if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if tuple(int(x) for x in key.shape)[-1:] != (int(CANONICAL_E_DIM),):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if tuple(int(x) for x in value.shape)[-1:] != (int(CANONICAL_E_DIM),):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if not bool(payload.get("not_pom_inherited_state")):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if path is not None and expected_sha256 is not None:
            if sha256_file(path) != expected_sha256:
                raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        return key.detach().cpu().contiguous(), value.detach().cpu().contiguous()

    def try_load(self, pair_id: str, side: str) -> LoadedCheckpoint | None:
        path = self.checkpoint_path(pair_id, side)
        if not path.is_file():
            return None
        digest = sha256_file(path)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE) from exc
        if not isinstance(payload, dict):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        key, value = self.validate_payload(
            payload, pair_id=pair_id, side=side, expected_sha256=digest, path=path
        )
        diagnostics = payload.get("diagnostics") or {}
        if not isinstance(diagnostics, dict):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        return LoadedCheckpoint(
            pair_id=pair_id,
            side=side,
            key=key,
            value=value,
            sha256=digest,
            diagnostics=diagnostics,
            reused=True,
        )

    def save_complete(
        self,
        *,
        pair_id: str,
        side: str,
        key: torch.Tensor,
        value: torch.Tensor,
        diagnostics: dict[str, Any] | None = None,
    ) -> str:
        key_cpu = key.detach().cpu().contiguous()
        value_cpu = value.detach().cpu().contiguous()
        diag = dict(diagnostics or {})
        _assert_no_confirmation_fields(diag)
        payload: dict[str, Any] = {
            "schema": CHECKPOINT_PROTOCOL_ID,
            "experimental_orchestration_artifact_only": True,
            "not_pom_inherited_state": True,
            "not_resa_persistent_state_budget": True,
            "pair_id": pair_id,
            "side": side,
            "key": key_cpu,
            "value": value_cpu,
            "steps_completed": int(CANONICAL_E_STEPS),
            "m": int(SELECTED_M),
            "e_dim": int(CANONICAL_E_DIM),
            "tensor_sha256": tensor_sha256(value_cpu),
            "key_sha256": tensor_sha256(key_cpu),
            "protocol": dict(self.fingerprint),
            "diagnostics": diag,
        }
        path = self.checkpoint_path(pair_id, side)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp)
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        tmp.replace(path)
        _fsync_path(path)
        digest = sha256_file(path)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        self.validate_payload(loaded, pair_id=pair_id, side=side, expected_sha256=digest, path=path)
        manifest = self.load_manifest()
        manifest["protocol_fingerprint"] = dict(self.fingerprint)
        manifest["states"][state_key(pair_id, side)] = {
            "status": STATUS_COMPLETE,
            "pair_id": pair_id,
            "side": side,
            "path": str(path.relative_to(self.artifact_dir)),
            "sha256": digest,
            "steps": int(CANONICAL_E_STEPS),
            "frozen_protocol_id": CHECKPOINT_PROTOCOL_ID,
        }
        self._write_manifest(manifest)
        return digest

    def reconcile(self) -> dict[str, Any]:
        self.startup_cleanup()
        manifest = empty_manifest(self.fingerprint, self.keys)
        for pair_id, side in self.keys:
            loaded = None
            path = self.checkpoint_path(pair_id, side)
            if path.is_file():
                try:
                    loaded = self.try_load(pair_id, side)
                except InvalidConfigError:
                    path.unlink(missing_ok=True)
                    loaded = None
            if loaded is not None:
                manifest["states"][state_key(pair_id, side)] = {
                    "status": STATUS_COMPLETE,
                    "pair_id": pair_id,
                    "side": side,
                    "path": str(path.relative_to(self.artifact_dir)),
                    "sha256": loaded.sha256,
                    "steps": int(CANONICAL_E_STEPS),
                    "frozen_protocol_id": CHECKPOINT_PROTOCOL_ID,
                }
        self._write_manifest(manifest)
        return manifest

    def assert_holdout_barrier(self) -> dict[str, Any]:
        manifest = self.reconcile()
        n_complete, n_remaining = self.summary(manifest=manifest)
        if n_complete != N_EXPECTED_STATES or n_remaining != 0:
            raise InvalidConfigError(HOLDOUT_BARRIER_FAILURE)
        return manifest


def resume_or_construct(
    store: ConstructionCheckpointStore,
    *,
    pair_id: str,
    side: str,
    construct: Callable[[], tuple[torch.Tensor, torch.Tensor, dict[str, Any]]],
) -> LoadedCheckpoint:
    existing = store.try_load(pair_id, side)
    if existing is not None:
        return existing
    key, value, diag = construct()
    digest = store.save_complete(pair_id=pair_id, side=side, key=key, value=value, diagnostics=diag)
    return LoadedCheckpoint(
        pair_id=pair_id,
        side=side,
        key=key.detach().cpu().contiguous(),
        value=value.detach().cpu().contiguous(),
        sha256=digest,
        diagnostics=diag,
        reused=False,
    )
