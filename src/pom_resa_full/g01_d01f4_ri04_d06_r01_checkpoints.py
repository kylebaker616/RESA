"""Crash-safe COMPLETE C320 construction checkpoints for D06-R01.

Experimental orchestration infrastructure only. Checkpoints are NOT POM
inherited state, NOT part of the RESA persistent-state budget, and MUST NOT
be restored during a POM fresh-process memory test. The scientific object
remains one final M=1 tensor produced by the registered OBJ0-C320 procedure.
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
    QWEN3_8B_HIDDEN,
    QWEN3_8B_MODEL_ID,
    QWEN3_8B_REVISION,
    QWEN3_8B_TOKENIZER_REVISION,
)
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.fixtures.g01_d01f4_ri04_d06_r01_holdout import (
    EXPECTED_NORM_CEILING,
    FROZEN_OBJ0_STEPS,
    LAMBDA_AGNOSTIC,
    LAMBDA_KL,
    LAMBDA_PREF,
    N_DIRECTION_PAIRS,
    SEED_NAMESPACE,
    SELECTED_M,
    SELF_STUDY_INIT,
    SELF_STUDY_LR,
    confirmation_directional_pairs,
)
from pom_resa_full.g01_d01f4_ri04_d06_r01 import (
    D05_EVIDENCE_COMMIT,
    D06_EVIDENCE_COMMIT,
    D06_REPORT_COMMIT,
    INTERRUPTED_FILE_SHA256,
    INTERRUPTED_IDENTITIES_SHA256,
    WORK_PACKAGE,
    d06_obj0_source_sha256,
)
from pom_resa_full.telemetry.artifact_manifest import sha256_file

CHECKPOINT_PROTOCOL_ID = "d06r01-c320-complete-v1"
CHECKPOINT_DIR_NAME = "recovery_checkpoints"
CHECKPOINT_MANIFEST_NAME = "construction_checkpoint_manifest.json"
STATUS_NOT_STARTED = "NOT_STARTED"
STATUS_COMPLETE = "COMPLETE"
SIDES: tuple[str, ...] = ("A", "B")
N_EXPECTED_STATES = N_DIRECTION_PAIRS * len(SIDES)

FORBIDDEN_CHECKPOINT_KEYS: tuple[str, ...] = (
    "CONFIRM_HOLDOUT",
    "confirmation_results",
    "confirmation_gates",
    "movement_ok",
    "answer_correct",
    "teacher_agree",
    "specificity",
    "pass_fail",
    "selection_score",
)

CHECKPOINT_INTEGRITY_FAILURE = "C320_CHECKPOINT_INTEGRITY_FAILURE"
CONFIRMATION_BARRIER_FAILURE = "CONFIRM_HOLDOUT_BARRIER_128_INCOMPLETE"


def expected_state_keys() -> list[tuple[str, str]]:
    return [
        (str(pair["pair_id"]), side) for pair in confirmation_directional_pairs() for side in SIDES
    ]


def state_key(pair_id: str, side: str) -> str:
    return f"{pair_id}:{side}"


def checkpoint_filename(pair_id: str, side: str) -> str:
    return f"{pair_id}__{side}.pt"


def construction_seed(pair_id: str, side: str) -> int:
    """Deterministic seed material for a registered state. Does not change fixtures."""
    material = "|".join([WORK_PACKAGE, pair_id, side, "OBJ0-C320"]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31 - 1)


def tensor_sha256(tensor: torch.Tensor) -> str:
    blob = tensor.detach().cpu().contiguous().float().numpy().tobytes()
    return hashlib.sha256(blob).hexdigest()


def _canon_json(payload: dict[str, Any]) -> dict[str, Any]:
    loaded = json.loads(json.dumps(payload, sort_keys=True))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
    return loaded


def _read_json_object(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
    return loaded


def protocol_fingerprint() -> dict[str, Any]:
    return {
        "checkpoint_protocol_id": CHECKPOINT_PROTOCOL_ID,
        "work_package": WORK_PACKAGE,
        "objective": "OBJ0_EXACT_D05_SELF_STUDY",
        "frozen_from": "D06_OBJ0_C320",
        "m": int(SELECTED_M),
        "steps": int(FROZEN_OBJ0_STEPS),
        "exactly_320": True,
        "norm_ceiling": float(EXPECTED_NORM_CEILING),
        "lambda_kl": float(LAMBDA_KL),
        "lambda_pref": float(LAMBDA_PREF),
        "lambda_agnostic": float(LAMBDA_AGNOSTIC),
        "optimizer": "adam",
        "learning_rate": float(SELF_STUDY_LR),
        "initialization": str(SELF_STUDY_INIT),
        "seed_namespace": SEED_NAMESPACE,
        "n_expected_states": int(N_EXPECTED_STATES),
        "fixture_manifest_sha256": INTERRUPTED_FILE_SHA256["confirmation_fixture_manifest.json"],
        "partition_sha256": INTERRUPTED_FILE_SHA256["confirmation_partition_hashes.json"],
        "frozen_obj0_registration_sha256": INTERRUPTED_FILE_SHA256[
            "frozen_obj0_c320_registration.json"
        ],
        "identities_sha256": INTERRUPTED_IDENTITIES_SHA256,
        "d06_evidence_commit": D06_EVIDENCE_COMMIT,
        "d06_report_commit": D06_REPORT_COMMIT,
        "d05_evidence_commit": D05_EVIDENCE_COMMIT,
        "qwen_model_id": QWEN3_8B_MODEL_ID,
        "qwen_revision": QWEN3_8B_REVISION,
        "tokenizer_revision": QWEN3_8B_TOKENIZER_REVISION,
        "hidden_size": int(QWEN3_8B_HIDDEN),
        "d06_obj0_loss_sha256": d06_obj0_source_sha256(),
        "experimental_orchestration_artifact_only": True,
        "not_pom_inherited_state": True,
        "not_resa_persistent_state_budget": True,
        "not_for_pom_fresh_process_memory_test": True,
    }


def _assert_no_confirmation_fields(payload: dict[str, Any], *, prefix: str = "") -> None:
    for key, value in payload.items():
        name = f"{prefix}{key}"
        lowered = str(key)
        for forbidden in FORBIDDEN_CHECKPOINT_KEYS:
            if forbidden.lower() in lowered.lower() or forbidden.lower() in name.lower():
                raise InvalidConfigError(
                    f"{CHECKPOINT_INTEGRITY_FAILURE}: confirmation field {name}"
                )
        if isinstance(value, dict):
            _assert_no_confirmation_fields(value, prefix=f"{name}.")


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    _fsync_path(path)
    return sha256_file(path)


def atomic_write_json_file(path: Path, payload: dict[str, Any]) -> str:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return atomic_write_bytes(path, data)


def discard_incomplete_tmps(directory: Path) -> list[str]:
    removed: list[str] = []
    if not directory.is_dir():
        return removed
    for path in directory.rglob("*"):
        if path.is_file() and path.name.endswith(".tmp"):
            path.unlink()
            removed.append(str(path.relative_to(directory)))
    return removed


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


@dataclass(frozen=True)
class LoadedCheckpoint:
    pair_id: str
    side: str
    tensor: torch.Tensor
    sha256: str
    diagnostics: dict[str, Any]
    reused: bool


class ConstructionCheckpointStore:
    """Durable COMPLETE-only C320 checkpoints. Partial optimizer states are unused."""

    def __init__(
        self,
        artifact_dir: Path,
        *,
        fingerprint: dict[str, Any] | None = None,
        keys: list[tuple[str, str]] | None = None,
    ) -> None:
        self.artifact_dir = artifact_dir
        self.ckpt_dir = artifact_dir / CHECKPOINT_DIR_NAME
        self.manifest_path = artifact_dir / CHECKPOINT_MANIFEST_NAME
        self.fingerprint = fingerprint if fingerprint is not None else protocol_fingerprint()
        self.keys = keys if keys is not None else expected_state_keys()
        if keys is None and len(self.keys) != N_EXPECTED_STATES:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)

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
    ) -> torch.Tensor:
        _assert_no_confirmation_fields({k: v for k, v in payload.items() if k != "tensor"})
        if str(payload.get("schema")) != CHECKPOINT_PROTOCOL_ID:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if str(payload.get("pair_id")) != pair_id or str(payload.get("side")) != side:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if int(payload.get("steps_completed") or 0) != int(FROZEN_OBJ0_STEPS):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if int(payload.get("m") or 0) != int(SELECTED_M):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if abs(float(payload.get("norm_ceiling") or 0.0) - float(EXPECTED_NORM_CEILING)) > 1e-12:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        proto = payload.get("protocol") or {}
        if not isinstance(proto, dict):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        for field in (
            "fixture_manifest_sha256",
            "partition_sha256",
            "frozen_obj0_registration_sha256",
            "identities_sha256",
            "qwen_model_id",
            "qwen_revision",
            "tokenizer_revision",
            "lambda_kl",
            "lambda_pref",
            "lambda_agnostic",
            "optimizer",
            "learning_rate",
            "initialization",
            "checkpoint_protocol_id",
            "d06_obj0_loss_sha256",
            "seed_namespace",
        ):
            if proto.get(field) != self.fingerprint.get(field):
                raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if int(proto.get("m") or 0) != int(SELECTED_M):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if int(proto.get("steps") or 0) != int(FROZEN_OBJ0_STEPS):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        tensor = payload.get("tensor")
        if not isinstance(tensor, torch.Tensor):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if tuple(int(x) for x in tensor.shape) != (1, int(QWEN3_8B_HIDDEN)):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        listed_shape = payload.get("shape")
        if list(listed_shape or []) != [1, int(QWEN3_8B_HIDDEN)]:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if str(payload.get("dtype")) != str(tensor.dtype):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if not bool(torch.isfinite(tensor.float()).all().item()):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if not bool(payload.get("not_pom_inherited_state")):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if int(payload.get("construction_seed") or -1) != construction_seed(pair_id, side):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        listed_tensor_sha = str(payload.get("tensor_sha256") or "")
        if listed_tensor_sha != tensor_sha256(tensor):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if path is not None and expected_sha256 is not None:
            if sha256_file(path) != expected_sha256:
                raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        return tensor.detach().cpu().contiguous()

    def _read_manifest_optional(self) -> dict[str, Any] | None:
        if not self.manifest_path.is_file():
            return None
        return _read_json_object(self.manifest_path)

    def try_load(self, pair_id: str, side: str) -> LoadedCheckpoint | None:
        path = self.checkpoint_path(pair_id, side)
        if not path.is_file():
            return None
        digest = sha256_file(path)
        manifest = self._read_manifest_optional()
        if manifest is not None:
            entry = (manifest.get("states") or {}).get(state_key(pair_id, side)) or {}
            recorded = entry.get("sha256")
            if entry.get("status") == STATUS_COMPLETE and recorded and recorded != digest:
                raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE) from exc
        if not isinstance(payload, dict):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        tensor = self.validate_payload(
            payload, pair_id=pair_id, side=side, expected_sha256=digest, path=path
        )
        diagnostics = payload.get("diagnostics") or {}
        if not isinstance(diagnostics, dict):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        _assert_no_confirmation_fields(diagnostics)
        return LoadedCheckpoint(
            pair_id=pair_id,
            side=side,
            tensor=tensor,
            sha256=digest,
            diagnostics=diagnostics,
            reused=True,
        )

    def save_complete(
        self,
        *,
        pair_id: str,
        side: str,
        tensor: torch.Tensor,
        diagnostics: dict[str, Any] | None = None,
    ) -> str:
        if int(tensor.shape[0]) != int(SELECTED_M):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        if int(tensor.shape[-1]) != int(QWEN3_8B_HIDDEN):
            raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        cpu = tensor.detach().cpu().contiguous()
        diag = dict(diagnostics or {})
        _assert_no_confirmation_fields(diag)
        payload: dict[str, Any] = {
            "schema": CHECKPOINT_PROTOCOL_ID,
            "experimental_orchestration_artifact_only": True,
            "not_pom_inherited_state": True,
            "not_resa_persistent_state_budget": True,
            "not_for_pom_fresh_process_memory_test": True,
            "pair_id": pair_id,
            "side": side,
            "tensor": cpu,
            "dtype": str(cpu.dtype),
            "shape": [int(x) for x in cpu.shape],
            "steps_completed": int(FROZEN_OBJ0_STEPS),
            "objective": "OBJ0_EXACT_D05_SELF_STUDY",
            "m": int(SELECTED_M),
            "norm_ceiling": float(EXPECTED_NORM_CEILING),
            "construction_seed": construction_seed(pair_id, side),
            "seed_namespace": SEED_NAMESPACE,
            "tensor_sha256": tensor_sha256(cpu),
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
            "steps": int(FROZEN_OBJ0_STEPS),
            "frozen_protocol_id": CHECKPOINT_PROTOCOL_ID,
        }
        self._write_manifest(manifest)
        return digest

    def reconcile(self) -> dict[str, Any]:
        self.startup_cleanup()
        manifest = empty_manifest(self.fingerprint, self.keys)
        if self.manifest_path.is_file():
            existing = _read_json_object(self.manifest_path)
            recorded_fp = existing.get("protocol_fingerprint")
            if not isinstance(recorded_fp, dict) or _canon_json(recorded_fp) != _canon_json(
                self.fingerprint
            ):
                raise InvalidConfigError(CHECKPOINT_INTEGRITY_FAILURE)
        for pair_id, side in self.keys:
            loaded = self.try_load(pair_id, side)
            if loaded is None:
                continue
            manifest["states"][state_key(pair_id, side)] = {
                "status": STATUS_COMPLETE,
                "pair_id": pair_id,
                "side": side,
                "path": str(self.checkpoint_path(pair_id, side).relative_to(self.artifact_dir)),
                "sha256": loaded.sha256,
                "steps": int(FROZEN_OBJ0_STEPS),
                "frozen_protocol_id": CHECKPOINT_PROTOCOL_ID,
            }
        self._write_manifest(manifest)
        return manifest

    def assert_confirmation_barrier(self) -> dict[str, Any]:
        manifest = self.reconcile()
        n_complete, n_missing = self.summary(manifest=manifest)
        if n_complete != len(self.keys) or n_missing != 0:
            raise InvalidConfigError(CONFIRMATION_BARRIER_FAILURE)
        for pair_id, side in self.keys:
            loaded = self.try_load(pair_id, side)
            if loaded is None:
                raise InvalidConfigError(CONFIRMATION_BARRIER_FAILURE)
        for name, digest in INTERRUPTED_FILE_SHA256.items():
            path = self.artifact_dir / name
            if not path.is_file() or sha256_file(path) != digest:
                raise InvalidConfigError(CONFIRMATION_BARRIER_FAILURE)
        if not bool(self.fingerprint.get("experimental_orchestration_artifact_only")):
            raise InvalidConfigError(CONFIRMATION_BARRIER_FAILURE)
        return manifest


def resume_or_construct(
    store: ConstructionCheckpointStore,
    *,
    pair_id: str,
    side: str,
    construct: Callable[[], tuple[torch.Tensor, dict[str, Any]]],
) -> LoadedCheckpoint:
    """Reuse a valid COMPLETE C320 checkpoint, else construct from zero and checkpoint.

    Reuse is because the registered computation completed, not because the
    state performed well. Partial optimizer states are never returned.
    """
    loaded = store.try_load(pair_id, side)
    if loaded is not None:
        return loaded
    tensor, diagnostics = construct()
    digest = store.save_complete(pair_id=pair_id, side=side, tensor=tensor, diagnostics=diagnostics)
    return LoadedCheckpoint(
        pair_id=pair_id,
        side=side,
        tensor=tensor.detach().cpu().contiguous(),
        sha256=digest,
        diagnostics=dict(diagnostics),
        reused=False,
    )


def count_reusable_prior_checkpoints(artifact_dir: Path) -> int:
    """Search surviving files for COMPLETE C320 checkpoints. Do not score them."""
    return int(search_reusable_prior_checkpoints(artifact_dir)["reusable_prior_checkpoints"])


def search_reusable_prior_checkpoints(artifact_dir: Path) -> dict[str, Any]:
    """Count only valid COMPLETE C320 files. Do not reconstruct tensors from logs."""
    ignored: list[str] = []
    if artifact_dir.is_dir():
        for path in artifact_dir.rglob("*.pt"):
            if not path.is_file():
                continue
            if CHECKPOINT_DIR_NAME in path.parts:
                continue
            ignored.append(str(path.relative_to(artifact_dir)))
    n_complete = 0
    ckpt_dir = artifact_dir / CHECKPOINT_DIR_NAME
    if ckpt_dir.is_dir():
        store = ConstructionCheckpointStore(artifact_dir)
        for pair_id, side in store.keys:
            loaded = store.try_load(pair_id, side)
            if loaded is not None:
                n_complete += 1
    return {
        "reusable_prior_checkpoints": n_complete,
        "non_checkpoint_pt_ignored": ignored,
        "do_not_infer_tensors_from_logs": True,
        "partial_optimizer_states_not_reused": True,
    }


def assert_not_pom_inherited_state(payload: dict[str, Any]) -> None:
    if payload.get("not_pom_inherited_state") is not True:
        raise InvalidConfigError("C320 checkpoints are not POM inherited state")
    if payload.get("experimental_orchestration_artifact_only") is not True:
        raise InvalidConfigError("C320 checkpoints are experimental orchestration only")
