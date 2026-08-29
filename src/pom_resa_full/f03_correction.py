"""F03 external-review handoff correction: accounting, snapshot audit, E-only checkpoint."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from pom_resa_full.backbone.frozen_decoder import (
    QWEN3_PIN_MODEL_ID,
    QWEN3_PIN_REVISION,
    build_decoder,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import load_phase_e_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_runner import _peak_alloc_bytes, _probe_episode, _run_episode_writes
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.serializer import load_state
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_NOT_APPORTIONED,
    CHARGED_STATUS_PENDING,
    ENTRY_KIND_ACCOUNTING,
    STAGE_B_USD,
    ResourceLedger,
    accounting_spend_entry,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import iter_dev_episodes, iter_holdout_episodes

F03_IMPL_COMMIT = "8ad06267b95fcae199f306a363de14475e9e782f"
F03_REPORT_COMMIT = "67555b5c5e8493d29372248be582035c5a1d3c61"
F03_REVIEW_USD = 1.27
CHECKPOINT_NAME = "F03_E_only_v1"
ROUTER_WEIGHTS_NAME = "sparse_router.safetensors"


def correction_dir() -> Path:
    return artifacts_dir() / "F03_external_review_correction_001"


def checkpoint_dir() -> Path:
    return artifacts_dir() / "checkpoints" / CHECKPOINT_NAME


def audit_f03_snapshot(snapshot_dir: Path, worker_dir: Path) -> dict[str, Any]:
    """Inspect persisted F03 restore dumps. Do not assume router weights are present."""
    files: list[dict[str, Any]] = []
    for directory in (snapshot_dir, worker_dir):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file():
                files.append(file_record(path, git_tracked=False))

    tensor_keys: list[str] = []
    occupancy_occupied = 0
    tensors_path = snapshot_dir / "tensors.safetensors"
    if tensors_path.is_file():
        with safe_open(str(tensors_path), framework="pt", device="cpu") as handle:
            tensor_keys = list(handle.keys())
            if "E.occupancy" in tensor_keys:
                occ = handle.get_tensor("E.occupancy")
                occupancy_occupied = int((occ > 0).sum().item())

    state_json_keys: list[str] = []
    state_json = snapshot_dir / "state.json"
    if state_json.is_file():
        payload = json.loads(state_json.read_text(encoding="utf-8"))
        state_json_keys = sorted(payload.keys())

    has_router_weight_key = any("router" in k.lower() or "scorer" in k.lower() for k in tensor_keys)
    snap_names = [p.name.lower() for p in snapshot_dir.iterdir() if p.is_file()]
    recoverable = {
        "A_canonical_E_trajectory_state": tensors_path.is_file() and "E.keys" in tensor_keys,
        "B_sparse_router_trainable_weights": has_router_weight_key,
        "C_reader_configuration": False,
        "D_writer_configuration": False,
        "E_qwen_model_revision_identity": False,
        "F_optimizer_state": any("optim" in name for name in snap_names),
        "G_rng_state": any("rng" in name for name in snap_names),
    }
    notes = {
        "A": "tensors.safetensors holds E.keys/values/occupancy/strength only.",
        "B": "No router/scorer tensors in snapshot or worker dumps.",
        "C": "Reader class is not in the snapshot; see phase_e.yaml / F02-R01.",
        "D": "Writer is a matched K/V rule with no trainable weights.",
        "E": "Qwen pin is not inside tensors.safetensors.",
        "F": "No optimizer/Adam state file is present.",
        "G": "No RNG state file is present.",
    }
    return {
        "snapshot_dir": str(snapshot_dir),
        "worker_dir": str(worker_dir),
        "files": files,
        "safetensors_keys": tensor_keys,
        "state_json_keys": state_json_keys,
        "occupancy_occupied": occupancy_occupied,
        "recoverable": recoverable,
        "notes": notes,
        "exact_original_router_identity_can_be_established": False,
    }


def apply_f03_runpod_ledger_correction(correction_out: Path) -> dict[str, Any]:
    """Copy historical ledger, correct F03 provider metadata, add $1.27 reconciliation."""
    correction_out.mkdir(parents=True, exist_ok=True)
    ledger_path = artifacts_dir() / "resource_ledger.json"
    pre_path = correction_out / "resource_ledger_pre_correction.json"
    shutil.copy2(ledger_path, pre_path)
    pre_hash = sha256_file(pre_path)
    pre_bytes = pre_path.stat().st_size

    ledger = ResourceLedger(ledger_path)
    hours_before = ledger.state.cumulative_accelerator_hours
    rental_before = ledger.state.cumulative_rental_usd
    quote = load_provider_quote()

    patched = 0
    for entry in ledger.state.entries:
        if entry.get("work_package") != "F03":
            continue
        if entry.get("entry_kind") == ENTRY_KIND_ACCOUNTING:
            continue
        if "sparse episodic E training" not in str(entry.get("description", "")):
            continue
        if "checkpoint rematerialization" in str(entry.get("description", "")):
            continue
        entry["provider"] = quote.name
        entry["gpu_name"] = quote.gpu_name
        entry["quoted_usd_per_hour"] = quote.quoted_usd_per_hour
        entry["charged_usd"] = 0.0
        entry["entry_kind"] = "scientific"
        entry["charged_usd_status"] = CHARGED_STATUS_NOT_APPORTIONED
        desc = str(entry.get("description", ""))
        note = (
            " [provider metadata corrected to RunPod RTX 4090 @ $0.74/h; "
            "per-run charged_usd not invented; see accounting_reconciliation]"
        )
        if "provider metadata corrected" not in desc:
            entry["description"] = desc + note
        patched += 1
    ledger.save()

    already = any(e.get("entry_kind") == ENTRY_KIND_ACCOUNTING for e in ledger.state.entries)
    if not already:
        ledger.record(
            accounting_spend_entry(
                work_package="F03",
                description=(
                    "RunPod Pod allocation spend observed by user through F03 review = $1.27. "
                    "This charge covers Pod allocation through the review point and may include "
                    "environment setup, model download, tests, idle allocation, the initial F03 "
                    "run, and the PASS F03 run; it is not apportioned across "
                    "individual experiments "
                    "and is not exclusively F03 kernel/training cost. Accelerator-active hours of "
                    "the two F03 scientific runs are preserved separately and are not replaced by "
                    "this allocation charge."
                ),
                provider=quote.name,
                gpu_name=quote.gpu_name,
                quoted_usd_per_hour=quote.quoted_usd_per_hour,
                charged_usd=F03_REVIEW_USD,
            )
        )

    hours_after = ledger.state.cumulative_accelerator_hours
    rental_after = ledger.state.cumulative_rental_usd
    if abs(hours_after - hours_before) > 1e-12:
        raise InvalidConfigError("accounting correction must not change accelerator-active hours")
    expected_rental = rental_before + F03_REVIEW_USD
    if abs(rental_after - expected_rental) > 1e-9:
        raise InvalidConfigError(
            f"cumulative_rental_usd {rental_after} != prior {rental_before} + {F03_REVIEW_USD}"
        )
    if rental_after > STAGE_B_USD:
        raise InvalidConfigError("Stage B $60 ceiling exceeded after F03 accounting correction")
    return {
        "pre_correction_path": str(pre_path),
        "pre_correction_sha256": pre_hash,
        "pre_correction_bytes": pre_bytes,
        "f03_scientific_entries_patched": patched,
        "cumulative_rental_usd_before": rental_before,
        "cumulative_rental_usd_after": rental_after,
        "cumulative_accelerator_hours": hours_after,
        "remaining_stage_b_usd": STAGE_B_USD - rental_after,
        "provider": quote.name,
        "gpu_name": quote.gpu_name,
        "quoted_usd_per_hour": quote.quoted_usd_per_hour,
        "reconciliation_usd": F03_REVIEW_USD,
    }


def _save_router(router: IndependentScoreTopKRouter, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(router.state_dict(), str(path))


def _load_router(router: IndependentScoreTopKRouter, path: Path) -> None:
    payload = load_file(str(path), device="cpu")
    router.load_state_dict(payload)


def rematerialize_router(*, config_path: Path, persist_ledger: bool) -> dict[str, Any]:
    """One authorized seed-0 rematerialization. Does not overwrite F03 evidence."""
    cfg = load_phase_e_config(config_path)
    torch.manual_seed(cfg.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.training.seed)
    t0 = time.perf_counter()
    decoder = build_decoder(cfg.chassis.backbone)
    chassis = build_chassis(cfg.chassis, decoder=decoder, writer_spec=cfg.writer)
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F03 rematerialization requires IndependentScoreTopKRouter")
    vocab = cfg.chassis.backbone.vocab_size
    dev_eps = iter_dev_episodes(
        cfg.curriculum,
        vocab_size=vocab,
        seed=cfg.training.seed,
        episodes_per_load=cfg.training.episodes_per_load,
    )
    params = list(chassis.router.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.training.lr) if params else None
    for episode in dev_eps:
        _run_episode_writes(
            chassis,
            episode,
            train_router=True,
            optimizer=optimizer,
            entropy_weight=cfg.training.aux_entropy_weight,
        )
    hold_eps = [
        ep
        for ep in iter_holdout_episodes(cfg.curriculum, vocab_size=vocab, n_per_load=1)
        if ep.n_bindings in {1, 4, 8} and ep.variant == "plain"
    ]
    regression_rows: list[dict[str, Any]] = []
    for episode in hold_eps:
        _run_episode_writes(
            chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        probed = _probe_episode(chassis, episode)
        regression_rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "accuracy": probed["accuracy"],
                "n": probed["n"],
            }
        )
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(cfg.chassis.backbone.device)
    if persist_ledger:
        quote = load_provider_quote()
        ResourceLedger().record(
            scientific_spend_entry(
                quote,
                work_package="F03",
                description=(
                    "F03 checkpoint rematerialization (not a new F03 qualification). "
                    "charged_usd left pending final user-observed RunPod billing after the "
                    f"${F03_REVIEW_USD:.2f} F03-review reconciliation; not estimated from "
                    "accelerator-active seconds."
                ),
                accelerator_hours=wall / 3600.0,
                peak_vram_bytes=peak,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {
        "chassis": chassis,
        "wall_time_s": wall,
        "peak_alloc_bytes": peak,
        "regression_rows": regression_rows,
        "trainable_router_parameters": sum(p.numel() for p in params),
    }


def write_f03_e_only_checkpoint(
    *,
    chassis: IntegratedChassis,
    original_snapshot: Path,
    config_path: Path,
    audit: dict[str, Any],
    rematerialized: bool,
    regression_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    cfg = load_phase_e_config(config_path)
    ckpt = checkpoint_dir()
    canonical = ckpt / "canonical_state"
    modules = ckpt / "static_modules"
    canonical.mkdir(parents=True, exist_ok=True)
    modules.mkdir(parents=True, exist_ok=True)

    shutil.copy2(original_snapshot / "state.json", canonical / "state.json")
    shutil.copy2(original_snapshot / "tensors.safetensors", canonical / "tensors.safetensors")
    original_state = load_state(canonical)
    original_hash = hash_state(original_state)
    census = census_state(original_state, snapshot_dir=canonical)

    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("checkpoint requires IndependentScoreTopKRouter")
    router_path = modules / ROUTER_WEIGHTS_NAME
    _save_router(chassis.router, router_path)
    router_sha = sha256_file(router_path)

    phase_sha = sha256_file(config_path)
    repair_cfg = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    repair_sha = sha256_file(repair_cfg)
    historical_hold = (artifacts_dir() / "F03" / "heldout_binding.csv").read_text(encoding="utf-8")

    metadata = {
        "checkpoint_name": CHECKPOINT_NAME,
        "work_package": "F03",
        "model_id": QWEN3_PIN_MODEL_ID,
        "revision": QWEN3_PIN_REVISION,
        "frozen_reader": "gated_residual+cosine_top1_v1",
        "reader_parameter_count": 0,
        "phase_e_config_sha256": phase_sha,
        "f02_r01_reader_config_sha256": repair_sha,
        "sparse_router_architecture": {
            "class": "IndependentScoreTopKRouter",
            "variant": "independent_topk",
            "hidden_dim": cfg.chassis.backbone.n_embd,
            "n_slots": cfg.chassis.episodic.n_slots,
            "top_k": cfg.writer.top_k,
            "trainable_parameters": 32800,
            "layer": "Linear(1024, 32)",
        },
        "static_module_hashes": {ROUTER_WEIGHTS_NAME: router_sha},
        "canonical_state_hash": original_hash,
        "canonical_state_json_sha256": sha256_file(canonical / "state.json"),
        "canonical_state_tensors_sha256": sha256_file(canonical / "tensors.safetensors"),
        "canonical_E_logical_bytes": census.logical_bytes_by_class.get("E", 0),
        "canonical_E_serialized_bytes": census.serialized_bytes_by_class.get("E", 0)
        or census.total_serialized_bytes,
        "originating_f03_implementation_commit": F03_IMPL_COMMIT,
        "originating_f03_report_commit": F03_REPORT_COMMIT,
        "canonical_e_provenance": "exact_copy_of_original_PASS_snapshot",
        "static_router_provenance": (
            "later_deterministic_rematerialization"
            if rematerialized
            else "exact_from_original_PASS_run"
        ),
        "exact_original_router_identity_established": False,
        "original_snapshot_audit_recoverable": audit["recoverable"],
        "scientific_use_cache": False,
        "regression_rows": regression_rows,
        "historical_heldout_binding_csv_sha256": sha256_file(
            artifacts_dir() / "F03" / "heldout_binding.csv"
        ),
        "historical_heldout_excerpt": historical_hold.strip().splitlines()[:8],
    }
    write_json(ckpt / "metadata.json", metadata)
    records = [
        file_record(ckpt / "metadata.json", git_tracked=True),
        file_record(canonical / "state.json", git_tracked=True),
        file_record(canonical / "tensors.safetensors", git_tracked=False),
        file_record(router_path, git_tracked=False),
    ]
    manifest = write_manifest(
        ckpt / "manifest.json",
        records,
        work_package="F03",
        checkpoint=CHECKPOINT_NAME,
        model_id=QWEN3_PIN_MODEL_ID,
        revision=QWEN3_PIN_REVISION,
        originating_f03_implementation_commit=F03_IMPL_COMMIT,
        originating_f03_report_commit=F03_REPORT_COMMIT,
        canonical_e_provenance="exact_copy_of_original_PASS_snapshot",
        static_router_provenance=metadata["static_router_provenance"],
        regeneration=(
            "deterministic rematerialization of router only; canonical E copied from F03/snapshot"
        ),
    )
    shutil.copy2(ckpt / "manifest.json", correction_dir() / "checkpoint_manifest.json")
    shutil.copy2(ckpt / "metadata.json", correction_dir() / "checkpoint_metadata.json")
    return {
        "checkpoint_dir": str(ckpt),
        "canonical_state_hash": original_hash,
        "router_sha256": router_sha,
        "metadata": metadata,
        "manifest": manifest,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
        },
    }


def load_handoff_chassis(config_path: Path, ckpt: Path) -> IntegratedChassis:
    cfg = load_phase_e_config(config_path)
    decoder = build_decoder(cfg.chassis.backbone)
    state = load_state(ckpt / "canonical_state")
    chassis = build_chassis(cfg.chassis, decoder=decoder, writer_spec=cfg.writer, state=state)
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("handoff chassis missing IndependentScoreTopKRouter")
    _load_router(chassis.router, ckpt / "static_modules" / ROUTER_WEIGHTS_NAME)
    return chassis


def handoff_worker_main(ckpt: Path, out_dir: Path, config_path: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    chassis = load_handoff_chassis(config_path, ckpt)
    restored_hash = hash_state(chassis.state)
    hidden = chassis.hidden_carrier_scan()
    use_cache = bool(getattr(getattr(chassis.decoder.module, "config", None), "use_cache", True))
    reader = chassis.config.reader
    router_path = ckpt / "static_modules" / ROUTER_WEIGHTS_NAME
    meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
    result = {
        "pid": os.getpid(),
        "restored_state_hash": restored_hash,
        "expected_state_hash": meta["canonical_state_hash"],
        "hash_match": restored_hash == meta["canonical_state_hash"],
        "hidden_carriers": hidden,
        "reader_interface": reader.interface,
        "reader_address_mode": reader.address_mode,
        "reader_parameter_count": reader.trainable_parameter_count,
        "router_variant": chassis.router.variant,
        "router_file_sha256": sha256_file(router_path),
        "expected_router_sha256": meta["static_module_hashes"][ROUTER_WEIGHTS_NAME],
        "scientific_use_cache": use_cache,
        "model_id": chassis.config.backbone.model_id,
        "revision": chassis.config.backbone.revision,
        "module_variants": chassis.module_variants(),
    }
    write_json(out_dir / "worker_result.json", result)
    return result


def run_handoff_worker(ckpt: Path, out_dir: Path, config_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "f03-handoff-worker",
            "--checkpoint",
            str(ckpt),
            "--out",
            str(out_dir),
            "--config",
            str(config_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root()),
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"f03-handoff-worker failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
        )
    loaded: Any = json.loads((out_dir / "worker_result.json").read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise RuntimeError("f03-handoff-worker did not write a JSON object")
    return loaded


def run_f03_external_review_correction(*, persist_ledger: bool = True) -> dict[str, Any]:
    out = correction_dir()
    out.mkdir(parents=True, exist_ok=True)
    (artifacts_dir() / "checkpoints").mkdir(parents=True, exist_ok=True)

    ledger = apply_f03_runpod_ledger_correction(out)
    audit = audit_f03_snapshot(
        artifacts_dir() / "F03" / "snapshot",
        artifacts_dir() / "F03" / "worker",
    )
    write_json(out / "snapshot_audit.json", audit)

    config_path = repo_root() / "configs" / "resa_full" / "phase_e.yaml"
    remat = rematerialize_router(config_path=config_path, persist_ledger=persist_ledger)
    chassis: IntegratedChassis = remat["chassis"]
    ckpt_info = write_f03_e_only_checkpoint(
        chassis=chassis,
        original_snapshot=artifacts_dir() / "F03" / "snapshot",
        config_path=config_path,
        audit=audit,
        rematerialized=True,
        regression_rows=remat["regression_rows"],
    )
    worker_out = out / "handoff_worker"
    worker = run_handoff_worker(checkpoint_dir(), worker_out, config_path)
    regression = {
        "kind": "small_basic_binding_regression",
        "not_a_new_f03_qualification": True,
        "rows": remat["regression_rows"],
        "historical_sparse_e_all_loads": 1.0,
        "original_router_byte_identical": False,
        "original_router_identity_cannot_be_established": True,
    }
    write_json(out / "basic_binding_regression.json", regression)
    summary = {
        "status": "APPLIED",
        "work_package": "F03",
        "f03_pass_unchanged": True,
        "ledger": ledger,
        "audit_recoverable": audit["recoverable"],
        "checkpoint": {
            "dir": ckpt_info["checkpoint_dir"],
            "canonical_state_hash": ckpt_info["canonical_state_hash"],
            "router_sha256": ckpt_info["router_sha256"],
        },
        "restore_worker": worker,
        "rematerialization_wall_time_s": remat["wall_time_s"],
        "rematerialization_peak_alloc_bytes": remat["peak_alloc_bytes"],
        "regression": regression,
        "parent_pid": os.getpid(),
        "worker_pid": worker.get("pid"),
    }
    write_json(out / "summary.json", summary)
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "resource_ledger_pre_correction.json",
            "snapshot_audit.json",
            "checkpoint_manifest.json",
            "checkpoint_metadata.json",
            "basic_binding_regression.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package="F03-C01", status="APPLIED")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full correct-f03-handoff")
    parser.add_argument("--no-ledger", action="store_true")
    args = parser.parse_args(argv or [])
    summary = run_f03_external_review_correction(persist_ledger=not args.no_ledger)
    print(json.dumps({"ok": True, "status": summary["status"]}))
    return 0
