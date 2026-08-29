"""F04 external-review handoff correction: billing, source labels, E+Cpsi checkpoint."""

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
from safetensors.torch import load_file, save_file

from pom_resa_full.backbone.frozen_decoder import (
    QWEN3_PIN_MODEL_ID,
    QWEN3_PIN_REVISION,
    build_decoder,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import load_phase_c_config, load_phase_e_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_correction import checkpoint_dir as f03_checkpoint_dir
from pom_resa_full.f03_runner import _peak_alloc_bytes, _probe_episode, _run_episode_writes
from pom_resa_full.f04_runner import run_revision_episode
from pom_resa_full.governance.sources import inventory_sources
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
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
    CHARGED_STATUS_PENDING,
    ENTRY_KIND_ACCOUNTING,
    HARD_STOP_USD,
    REVIEW_USD,
    ResourceLedger,
    accounting_spend_entry,
    load_provider_quote,
    scientific_spend_entry,
)
from pom_resa_full.training.curriculum import iter_holdout_episodes, iter_revision_holdout_episodes

F04_IMPL_COMMIT = "71d39b4bb856ddaac35987d582adc7cd435f1b95"
F04_REPORT_COMMIT = "6643694f3c281b81e6445245afd38237b7a9153e"
F03_REVIEW_USD = 1.27
F04_REVIEW_DELTA_USD = 2.21
F04_REVIEW_CUMULATIVE_USD = 3.48
CHECKPOINT_NAME = "F04_E_Cpsi_v1"
CPSI_WEIGHTS_NAME = "cpsi.safetensors"
PROMOTED_CPSI = {
    "match_scale": 10000.05859375,
    "match_bias": -9994.94140625,
    "residual_scale": 0.0,
}

HISTORICAL_F04_SHA256 = {
    "artifacts/resa_full/F04/revision_results.csv": (
        "b33f93499e29fafb5509603b79b34be2028e7e28d364e0b5c8272a93d648e6cb"
    ),
    "artifacts/resa_full/F04/cpsi_lesion.csv": (
        "b9a051247a84f6c3d3949b8c905a1b3e9c9c3cd4dc9f50af8f0fe1fddecacf1f"
    ),
    "artifacts/resa_full/F04/raw_commit_baseline.csv": (
        "b9a051247a84f6c3d3949b8c905a1b3e9c9c3cd4dc9f50af8f0fe1fddecacf1f"
    ),
    "artifacts/resa_full/F04/training_curves.json": (
        "8cb6f2fbb8ca8f7c9116b7c4aca7a9ef288373fd2a02dac62ab8952548a08926"
    ),
    "artifacts/resa_full/F04/cpsi_weights.json": (
        "a80ef0ab0b597500d58ee84abf61140c2b34f53bd4b4f3163523e2b25f6559a4"
    ),
    "artifacts/resa_full/F04/provenance.json": (
        "04d0b2217cc8ce33f9663569534a7b96706e7d45e64067fd1ecef3c4ab0421bb"
    ),
    "artifacts/resa_full/F04/summary.json": (
        "630f275802d041c292b069d6e26ac315f89350bf8664176392e7a67d51c3af89"
    ),
    "artifacts/resa_full/F04/manifest.json": (
        "ed6708a5b0026b94503029133917e11e518fd1ee7797889d7bcc817b96ad5669"
    ),
    "configs/resa_full/phase_c.yaml": (
        "f97fb92710e6d424611d396269ac7b2e7fd0b22bcc2d65f95ed708f45892903c"
    ),
}


def correction_dir() -> Path:
    return artifacts_dir() / "F04_external_review_correction_001"


def f04_checkpoint_dir() -> Path:
    return artifacts_dir() / "checkpoints" / CHECKPOINT_NAME


def verify_historical_f04_hashes(*, root: Path | None = None) -> dict[str, str]:
    """Fail closed if sealed F04 scientific artifacts were rewritten."""
    repo = root or repo_root()
    observed: dict[str, str] = {}
    for rel, expected in HISTORICAL_F04_SHA256.items():
        path = repo / rel
        if not path.is_file():
            raise InvalidConfigError(f"missing historical F04 artifact {rel}")
        digest = sha256_file(path)
        observed[rel] = digest
        if digest != expected:
            raise InvalidConfigError(
                f"historical F04 artifact mutated: {rel} {digest} != {expected}"
            )
    return observed


def apply_f04_billing_and_stage_c(ledger: ResourceLedger) -> dict[str, Any]:
    """Add +$2.21 reconciliation and Stage C $100 envelope flag. Hours unchanged."""
    hours_before = ledger.state.cumulative_accelerator_hours
    rental_before = ledger.state.cumulative_rental_usd
    quote = load_provider_quote()
    already = any(
        e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and abs(float(e.get("charged_usd", 0.0)) - F04_REVIEW_DELTA_USD) < 1e-9
        and e.get("work_package") == "F04"
        for e in ledger.state.entries
    )
    if not already:
        ledger.record(
            accounting_spend_entry(
                work_package="F04",
                description=(
                    "RunPod Pod allocation spend observed by user through F04 review = $3.48 "
                    f"cumulative (prior F03-review reconciliation $1.27; "
                    f"delta +${F04_REVIEW_DELTA_USD:.2f}). "
                    "This $2.21 may include F03 checkpoint rematerialization, F04 candidate 01, "
                    "F04 candidate 02, tests, model/environment use, idle allocation, and "
                    "review/setup time. It is not apportioned across individual experiments. "
                    "Accelerator-active hours are preserved separately. Stage C cumulative "
                    "rental review ceiling $100 is authorized for later F05-F07 after P-F05 "
                    "is separately authorized; $200 hard stop unchanged. "
                    "review_authorized remains false so spend past $100 still fail-closes."
                ),
                provider=quote.name,
                gpu_name=quote.gpu_name,
                quoted_usd_per_hour=quote.quoted_usd_per_hour,
                charged_usd=F04_REVIEW_DELTA_USD,
                stage_c_authorization=True,
                review_authorization=False,
            )
        )
    hours_after = ledger.state.cumulative_accelerator_hours
    rental_after = ledger.state.cumulative_rental_usd
    if abs(hours_after - hours_before) > 1e-12:
        raise InvalidConfigError(
            "F04 accounting correction must not change accelerator-active hours"
        )
    expected = rental_before + (0.0 if already else F04_REVIEW_DELTA_USD)
    if abs(rental_after - expected) > 1e-9:
        raise InvalidConfigError(f"cumulative_rental_usd {rental_after} != expected {expected}")
    if abs(rental_after - F04_REVIEW_CUMULATIVE_USD) > 1e-9 and not already:
        raise InvalidConfigError(
            f"cumulative_rental_usd {rental_after} != {F04_REVIEW_CUMULATIVE_USD} "
            f"(prior was {rental_before}; expected prior {F03_REVIEW_USD})"
        )
    payload = ledger.as_dict()
    return {
        "already_applied": already,
        "cumulative_rental_usd_before": rental_before,
        "cumulative_rental_usd_after": rental_after,
        "cumulative_accelerator_hours": hours_after,
        "stage_c_authorized": payload["stage_c_authorized"],
        "review_authorized": payload["review_authorized"],
        "review_ceiling_usd": payload["review_ceiling_usd"],
        "remaining_to_review_usd": payload["remaining_to_review_usd"],
        "remaining_to_hard_stop_usd": payload["remaining_to_hard_stop_usd"],
        "hard_stop_usd": HARD_STOP_USD,
        "stage_c_ceiling_usd": REVIEW_USD,
        "provider": quote.name,
        "gpu_name": quote.gpu_name,
        "quoted_usd_per_hour": quote.quoted_usd_per_hour,
        "reconciliation_delta_usd": F04_REVIEW_DELTA_USD,
    }


def _cpsi_payload_from_weights(weights: dict[str, float]) -> dict[str, torch.Tensor]:
    return {
        "match_scale": torch.tensor(float(weights["match_scale"])),
        "match_bias": torch.tensor(float(weights["match_bias"])),
        "residual_scale": torch.tensor(float(weights["residual_scale"])),
    }


def write_f04_e_cpsi_checkpoint() -> dict[str, Any]:
    """Copy F03 canonical E + router; add promoted Cpsi static module. No F04 trajectory invent."""
    f03 = f03_checkpoint_dir()
    src_canonical = f03 / "canonical_state"
    src_router = f03 / "static_modules" / ROUTER_WEIGHTS_NAME
    if not (src_canonical / "tensors.safetensors").is_file():
        raise InvalidConfigError(f"missing F03 canonical E at {src_canonical}")
    if not src_router.is_file():
        raise InvalidConfigError(f"missing F03 router at {src_router}")

    ckpt = f04_checkpoint_dir()
    canonical = ckpt / "canonical_state"
    modules = ckpt / "static_modules"
    canonical.mkdir(parents=True, exist_ok=True)
    modules.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_canonical / "state.json", canonical / "state.json")
    shutil.copy2(src_canonical / "tensors.safetensors", canonical / "tensors.safetensors")
    shutil.copy2(src_router, modules / ROUTER_WEIGHTS_NAME)

    weights_path = artifacts_dir() / "F04" / "cpsi_weights.json"
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    for key, expected in PROMOTED_CPSI.items():
        if abs(float(weights[key]) - expected) > 1e-9:
            raise InvalidConfigError(f"promoted Cpsi {key} {weights[key]} != {expected}")
    cpsi_path = modules / CPSI_WEIGHTS_NAME
    save_file(_cpsi_payload_from_weights(weights), str(cpsi_path))

    original_state = load_state(canonical)
    original_hash = hash_state(original_state)
    census = census_state(original_state, snapshot_dir=canonical)
    router_sha = sha256_file(modules / ROUTER_WEIGHTS_NAME)
    cpsi_sha = sha256_file(cpsi_path)
    f03_manifest_sha = sha256_file(f03 / "manifest.json")
    phase_c = repo_root() / "configs" / "resa_full" / "phase_c.yaml"
    phase_e = repo_root() / "configs" / "resa_full" / "phase_e.yaml"
    repair = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    f03_meta = json.loads((f03 / "metadata.json").read_text(encoding="utf-8"))
    if original_hash != f03_meta["canonical_state_hash"]:
        raise InvalidConfigError("F04 canonical E hash does not match F03_E_only_v1")
    if router_sha != f03_meta["static_module_hashes"][ROUTER_WEIGHTS_NAME]:
        raise InvalidConfigError(
            "F04 router SHA does not match F03_E_only_v1 rematerialized router"
        )

    metadata = {
        "checkpoint_name": CHECKPOINT_NAME,
        "work_package": "F04",
        "model_id": QWEN3_PIN_MODEL_ID,
        "revision": QWEN3_PIN_REVISION,
        "frozen_reader": "gated_residual+cosine_top1_v1",
        "reader_parameter_count": 0,
        "phase_c_config_sha256": sha256_file(phase_c),
        "phase_e_config_sha256": sha256_file(phase_e),
        "f02_r01_reader_config_sha256": sha256_file(repair),
        "f03_checkpoint_manifest_sha256": f03_manifest_sha,
        "canonical_state_hash": original_hash,
        "canonical_state_json_sha256": sha256_file(canonical / "state.json"),
        "canonical_state_tensors_sha256": sha256_file(canonical / "tensors.safetensors"),
        "canonical_E_logical_bytes": census.logical_bytes_by_class.get("E", 0),
        "canonical_E_serialized_bytes": census.total_serialized_bytes,
        "canonical_e_provenance": (
            "exact_copy_of_F03_E_only_v1_canonical_E; not a claim that an F04 "
            "evaluation episode ended in this state; F04 never serialized a restore snapshot"
        ),
        "static_router_provenance": (
            "inherited_F03_E_only_v1_rematerialized_router; exact original F03 "
            "router identity was not recoverable"
        ),
        "exact_original_router_identity_established": False,
        "cpsi_provenance": "promoted_F04_candidate_02",
        "cpsi_parameters": dict(PROMOTED_CPSI),
        "match_min_cosine": 0.9995,
        "static_module_hashes": {
            ROUTER_WEIGHTS_NAME: router_sha,
            CPSI_WEIGHTS_NAME: cpsi_sha,
        },
        "originating_f04_implementation_commit": F04_IMPL_COMMIT,
        "originating_f04_report_commit": F04_REPORT_COMMIT,
        "scientific_use_cache": False,
        "component_roles": {
            "canonical_E": "canonical trajectory state",
            "sparse_router": "static trained parameter",
            "cpsi": "static trained parameter",
            "qwen_backbone": "frozen model parameter",
            "reader_interface": "static configuration",
            "phase_c_yaml": "static configuration",
            "phase_e_yaml": "static configuration",
            "f02_r01_reader_yaml": "static configuration",
            "f04_provenance_json": "research metadata",
        },
    }
    write_json(ckpt / "metadata.json", metadata)
    records = [
        file_record(ckpt / "metadata.json", git_tracked=True),
        file_record(canonical / "state.json", git_tracked=True),
        file_record(canonical / "tensors.safetensors", git_tracked=False),
        file_record(modules / ROUTER_WEIGHTS_NAME, git_tracked=False),
        file_record(cpsi_path, git_tracked=False),
    ]
    manifest = write_manifest(
        ckpt / "manifest.json",
        records,
        work_package="F04",
        checkpoint=CHECKPOINT_NAME,
        model_id=QWEN3_PIN_MODEL_ID,
        revision=QWEN3_PIN_REVISION,
        originating_f04_implementation_commit=F04_IMPL_COMMIT,
        originating_f04_report_commit=F04_REPORT_COMMIT,
        canonical_e_provenance=metadata["canonical_e_provenance"],
        static_router_provenance=metadata["static_router_provenance"],
        cpsi_provenance=metadata["cpsi_provenance"],
        not_a_new_f04_qualification=True,
    )
    shutil.copy2(ckpt / "manifest.json", correction_dir() / "checkpoint_manifest.json")
    shutil.copy2(ckpt / "metadata.json", correction_dir() / "checkpoint_metadata.json")
    return {
        "checkpoint_dir": str(ckpt),
        "canonical_state_hash": original_hash,
        "router_sha256": router_sha,
        "cpsi_sha256": cpsi_sha,
        "metadata": metadata,
        "manifest": manifest,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
        },
    }


def load_f04_handoff_chassis(config_path: Path, ckpt: Path) -> IntegratedChassis:
    cfg = load_phase_c_config(config_path)
    decoder = build_decoder(cfg.chassis.backbone)
    state = load_state(ckpt / "canonical_state")
    chassis = build_chassis(
        cfg.chassis,
        decoder=decoder,
        writer_spec=cfg.writer,
        consolidator_spec=cfg.consolidator,
        state=state,
    )
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("F04 handoff chassis missing IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("F04 handoff chassis missing LearnedBoundaryConsolidator")
    chassis.router.load_state_dict(
        load_file(str(ckpt / "static_modules" / ROUTER_WEIGHTS_NAME), device="cpu")
    )
    chassis.consolidator.load_state_dict(
        load_file(str(ckpt / "static_modules" / CPSI_WEIGHTS_NAME), device="cpu")
    )
    chassis.freeze_router()
    return chassis


def handoff_worker_main(ckpt: Path, out_dir: Path, config_path: Path) -> dict[str, Any]:
    """Fresh-process restore + small F03 binding / Cpsi smoke. Not a new F04 eval."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_phase_c_config(config_path)
    chassis = load_f04_handoff_chassis(config_path, ckpt)
    restored_hash = hash_state(chassis.state)
    hidden = chassis.hidden_carrier_scan()
    use_cache = bool(getattr(getattr(chassis.decoder.module, "config", None), "use_cache", True))
    reader = chassis.config.reader
    meta = json.loads((ckpt / "metadata.json").read_text(encoding="utf-8"))
    router_path = ckpt / "static_modules" / ROUTER_WEIGHTS_NAME
    cpsi_path = ckpt / "static_modules" / CPSI_WEIGHTS_NAME
    cpsi = chassis.consolidator
    assert isinstance(cpsi, LearnedBoundaryConsolidator)
    cpsi_params = {
        "match_scale": float(cpsi.match_scale.detach().cpu().item()),
        "match_bias": float(cpsi.match_bias.detach().cpu().item()),
        "residual_scale": float(cpsi.residual_scale.detach().cpu().item()),
    }

    chassis.reset_episodic()
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    binding_rows: list[dict[str, Any]] = []
    for episode in iter_holdout_episodes(
        phase_e.curriculum, vocab_size=cfg.chassis.backbone.vocab_size, n_per_load=1
    ):
        if episode.n_bindings not in {1, 4, 8} or episode.variant != "plain":
            continue
        _run_episode_writes(
            chassis, episode, train_router=False, optimizer=None, entropy_weight=0.0
        )
        probed = _probe_episode(chassis, episode)
        binding_rows.append(
            {
                "n_bindings": episode.n_bindings,
                "variant": episode.variant,
                "accuracy": probed["accuracy"],
                "n": probed["n"],
            }
        )

    revision_eps = [
        ep
        for ep in iter_revision_holdout_episodes(
            cfg.curriculum, vocab_size=cfg.chassis.backbone.vocab_size, n_per_variant=1
        )
        if ep.variant == "revision" and ep.n_bindings == 1
    ]
    if not revision_eps:
        raise InvalidConfigError("missing n=1 revision holdout episode for Cpsi smoke")
    smoke = run_revision_episode(chassis, revision_eps[0])
    revision_smoke = {
        "variant": revision_eps[0].variant,
        "n_bindings": revision_eps[0].n_bindings,
        "accuracy": smoke["accuracy"],
        "n": smoke["n"],
        "n_revisions": smoke["n_revisions"],
        "not_a_new_f04_qualification": True,
    }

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
        "cpsi_file_sha256": sha256_file(cpsi_path),
        "expected_cpsi_sha256": meta["static_module_hashes"][CPSI_WEIGHTS_NAME],
        "cpsi_parameters": cpsi_params,
        "expected_cpsi_parameters": dict(PROMOTED_CPSI),
        "match_min_cosine": float(cpsi.match_min_cosine),
        "scientific_use_cache": use_cache,
        "model_id": chassis.config.backbone.model_id,
        "revision": chassis.config.backbone.revision,
        "module_variants": chassis.module_variants(),
        "f03_basic_binding": binding_rows,
        "revision_smoke": revision_smoke,
        "not_a_new_f04_qualification": True,
        "peak_alloc_bytes": _peak_alloc_bytes(cfg.chassis.backbone.device),
    }
    write_json(out_dir / "worker_result.json", result)
    return result


def run_handoff_worker(ckpt: Path, out_dir: Path, config_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "f04-handoff-worker",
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
            f"f04-handoff-worker failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
        )
    loaded: Any = json.loads((out_dir / "worker_result.json").read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise RuntimeError("f04-handoff-worker did not write a JSON object")
    return loaded


def run_f04_external_review_correction(*, persist_ledger: bool = True) -> dict[str, Any]:
    out = correction_dir()
    out.mkdir(parents=True, exist_ok=True)
    (artifacts_dir() / "checkpoints").mkdir(parents=True, exist_ok=True)
    historical = verify_historical_f04_hashes()
    write_json(out / "historical_f04_hashes.json", historical)

    ledger_path = artifacts_dir() / "resource_ledger.json"
    pre_path = out / "resource_ledger_pre_correction.json"
    if not pre_path.is_file():
        shutil.copy2(ledger_path, pre_path)
    sources = inventory_sources(repo_root())
    write_json(out / "source_inventory.json", sources)

    ledger = ResourceLedger(ledger_path)
    billing = apply_f04_billing_and_stage_c(ledger)
    write_json(out / "billing.json", billing)

    t0 = time.perf_counter()
    ckpt_info = write_f04_e_cpsi_checkpoint()
    worker_out = out / "handoff_worker"
    config_path = repo_root() / "configs" / "resa_full" / "phase_c.yaml"
    worker = run_handoff_worker(f04_checkpoint_dir(), worker_out, config_path)
    wall = time.perf_counter() - t0
    peak = int(worker.get("peak_alloc_bytes") or _peak_alloc_bytes("cuda"))
    if persist_ledger:
        quote = load_provider_quote()
        live = ResourceLedger()
        already_handoff = any(
            "F04 handoff/restore verification" in str(e.get("description", ""))
            for e in live.state.entries
        )
        if not already_handoff:
            live.record(
                scientific_spend_entry(
                    quote,
                    work_package="F04",
                    description=(
                        "F04 handoff/restore verification (not a new F04 qualification). "
                        "charged_usd left pending user-observed RunPod billing after the $3.48 "
                        "F04-review reconciliation; not estimated from accelerator-active seconds."
                    ),
                    accelerator_hours=wall / 3600.0,
                    peak_vram_bytes=peak,
                    charged_usd=0.0,
                    charged_usd_status=CHARGED_STATUS_PENDING,
                )
            )

    verify_historical_f04_hashes()
    summary = {
        "status": "APPLIED",
        "work_package": "F04-C01",
        "f04_pass_unchanged": True,
        "do_not_implement": "P-F05",
        "historical_f04_hashes": historical,
        "sources_all_authoritative_match": sources["all_authoritative_match"],
        "billing": billing,
        "checkpoint": {
            "dir": ckpt_info["checkpoint_dir"],
            "canonical_state_hash": ckpt_info["canonical_state_hash"],
            "router_sha256": ckpt_info["router_sha256"],
            "cpsi_sha256": ckpt_info["cpsi_sha256"],
        },
        "restore_worker": worker,
        "handoff_wall_time_s": wall,
        "handoff_peak_alloc_bytes": peak,
        "parent_pid": os.getpid(),
        "worker_pid": worker.get("pid"),
        "originating_f04_implementation_commit": F04_IMPL_COMMIT,
        "originating_f04_report_commit": F04_REPORT_COMMIT,
    }
    write_json(out / "summary.json", summary)
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "resource_ledger_pre_correction.json",
            "historical_f04_hashes.json",
            "source_inventory.json",
            "billing.json",
            "checkpoint_manifest.json",
            "checkpoint_metadata.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package="F04-C01", status="APPLIED")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full correct-f04-handoff")
    parser.add_argument("--no-ledger", action="store_true")
    args = parser.parse_args(argv or [])
    summary = run_f04_external_review_correction(persist_ledger=not args.no_ledger)
    print(json.dumps({"ok": True, "status": summary["status"]}))
    return 0
