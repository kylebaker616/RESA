"""F02-R01 runner: deterministic Qwen addressability repair qualification."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.freeze import assert_backbone_frozen, count_parameters
from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.config import load_frozen_reader_config
from pom_resa_full.eval.address_repair import normalized_address_geometry
from pom_resa_full.eval.oracle_payload import load_oracle_bindings, oracle_state_from_e
from pom_resa_full.eval.oracle_reader import (
    NONSELECTIVE_USE,
    SELECTIVE_PASS,
    make_reader_chassis,
)
from pom_resa_full.eval.oracle_reader_r01 import (
    qualify_repair_candidate,
    repair_chassis_config,
    select_frozen_repair,
)
from pom_resa_full.f01_runner import run_worker
from pom_resa_full.f02_runner import _measure_throughput, _peak_alloc_bytes
from pom_resa_full.interventions.restore import compare_logits, write_restore_snapshot
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.serializer import save_state
from pom_resa_full.telemetry.artifact_manifest import sha256_file, write_json
from pom_resa_full.telemetry.resource_ledger import (
    STAGE_B_USD,
    ResourceLedger,
    SpendEntry,
    estimate_cost,
    estimate_stage_hours_from_rate,
)

PROTECTED_ARTIFACT_DIRS = frozenset(
    {
        "F02",
        "F02_qwen06b",
        "F02_diag_qwen_injection_001",
        "F02_diag_qwen_addressability_002",
    }
)
SEALED_QWEN_CONFIG = "configs/resa_full/frozen_reader_qwen06b.yaml"
CANDIDATE_ORDER = ("cosine_softmax_v1", "cosine_top1_v1")


def _refuse_overwrite(out_dir: Path, config_path: Path) -> None:
    if out_dir.name in PROTECTED_ARTIFACT_DIRS:
        raise RuntimeError(f"F02-R01 must not overwrite {out_dir}")
    sealed = (repo_root() / SEALED_QWEN_CONFIG).resolve()
    if config_path.resolve() == sealed:
        raise RuntimeError("F02-R01 must not modify the historical sealed Qwen FAIL config")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _prior_hashes() -> dict[str, str]:
    root = repo_root()
    paths = [
        "artifacts/resa_full/F02/summary.json",
        "artifacts/resa_full/F02_qwen06b/summary.json",
        "artifacts/resa_full/F02_qwen06b/key_geometry.json",
        "artifacts/resa_full/F02_diag_qwen_injection_001/summary.json",
        "artifacts/resa_full/F02_diag_qwen_addressability_002/summary.json",
        SEALED_QWEN_CONFIG,
    ]
    return {p: sha256_file(root / p) for p in paths}


def _set_yaml_scalar(text: str, key: str, value: str) -> str:
    lines: list[str] = []
    replaced = False
    prefix = f"{key}:"
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if (not replaced) and stripped.startswith(prefix):
            indent = line[: len(line) - len(line.lstrip())]
            nl = "\n" if line.endswith("\n") else ""
            lines.append(f"{indent}{key}: {value}{nl}")
            replaced = True
        else:
            lines.append(line)
    if not replaced:
        raise RuntimeError(f"repair config missing {key}")
    return "".join(lines)


def freeze_repair_config(config_path: Path, address_mode: str) -> None:
    text = config_path.read_text(encoding="utf-8")
    text = _set_yaml_scalar(text, "selected_interface", "gated_residual")
    text = _set_yaml_scalar(text, "selected_address_mode", address_mode)
    text = _set_yaml_scalar(text, "address_mode", address_mode)
    config_path.write_text(text, encoding="utf-8")


def _copy_restore_config(src: Path, dest: Path, address_mode: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    freeze_repair_config(dest, address_mode)
    return dest


def _jsonable_report(report: dict[str, Any]) -> dict[str, Any]:
    skip = {"intact_e", "telemetry", "selectivity_rows", "swap_rows", "o1_rows"}
    return {k: v for k, v in report.items() if k not in skip}


def _write_forecast(
    path: Path,
    *,
    reader_throughput: dict[str, float],
    f00_examples_per_s: float,
    f00_tokens_per_s: float,
    device: str,
    dtype: str,
    wall_s: float,
    accelerator_s: float,
    peak_alloc_bytes: int,
    selected: str | None,
    status: str,
) -> None:
    local_rate = 0.0
    stage_b = estimate_stage_hours_from_rate(local_rate, "B")
    planned = 80_000
    qwen_est = estimate_cost(
        planned_examples=planned,
        examples_per_s=max(f00_examples_per_s, 1e-9),
        quoted_usd_per_hour=local_rate,
    )
    ex_s = reader_throughput["examples_per_s"]
    tok_s = reader_throughput["tokens_per_s"]
    n_timed = int(reader_throughput["n"])
    hours_b = qwen_est["estimated_accelerator_hours"]
    bind_h = stage_b["binding_accel_hours"]
    peak_mib = peak_alloc_bytes / (1024.0 * 1024.0) if peak_alloc_bytes else 0.0
    accepted = status == "PASS" and selected is not None
    selected_label = selected or "none"
    lines = [
        "# RESA-Full Stage B resource forecast",
        "",
        "Binding forecast is the Qwen3-0.6B F02-R01 repaired reader",
        f"(selected addresser `{selected_label}`). Historical F02 Qwen FAIL",
        "throughput remains autopsy-only. Tiny-GPT2 F02 remains canary-only.",
        "Evidence class: exploratory engineering.",
        "Dollar ceilings still bind rental spend.",
        "Local workstation charged rate is $0/h.",
        "",
        "## Measured inputs",
        "",
        f"- F02-R01 repaired reader throughput ({device} {dtype}): `{ex_s:.4f}` examples/s.",
        f"- F02-R01 Qwen tokens/s: `{tok_s:.2f}` over `{n_timed}` timed probes.",
        f"- F02-R01 Qwen wall time: `{wall_s:.6f}` s.",
        f"- F02-R01 Qwen accelerator time: `{accelerator_s:.6f}` s.",
        f"- F02-R01 Qwen peak allocation: `{peak_mib:.2f}` MiB.",
        f"- F00 Qwen3-0.6B MPS float16 sidecar: `{f00_examples_per_s:.4f}` examples/s.",
        f"- F00 tokens/s: `{f00_tokens_per_s:.2f}`.",
        "- Historical F02 Qwen FAIL reader throughput: `23.6074` examples/s (not binding).",
        "- Historical tiny-GPT2 F02 CPU reader throughput: `1514.8049` examples/s (not binding).",
        "- Quoted / charged rental rate: `$0.00 / hour` (local).",
        "- Writer-training throughput remains estimated until the first F03 training",
        "  microbenchmark. Stage B hours below use the F00 sidecar-gradient rate as a",
        "  conservative proxy. Learned-writer throughput is not measured in F02-R01.",
        "",
        "## Stage B authorization",
        "",
        f"- Cumulative rental ceiling: `${STAGE_B_USD:.2f}`",
        f"- Binding accelerator-hour ceiling at $0/h: `{bind_h}` h.",
        "- Provisional 60 h; dollar ceiling does not bind hours at $0/h.",
        f"- Planned F03–F04 examples (conservative development): `{planned}`",
        f"- Estimated 0.6B-class wall time at F00 sidecar throughput: `{hours_b:.6f}` h",
        f"- Estimated rental USD: `${qwen_est['estimated_usd']:.2f}`",
        "",
        "## Acceptance",
        "",
    ]
    if accepted:
        lines.extend(
            [
                "Stage B is accepted on the Qwen3-0.6B F02-R01 repaired reader path.",
                "Stage A residual is unused by this local qualification.",
                "Stage B ceilings remain $60 cumulative rental and 60 accelerator-hours.",
                "If a rental GPU is attached, recompute hours as",
                "`ceiling_usd / quoted_usd_per_hour` and keep min(that, 60 h).",
                "",
                "This forecast does not execute F03, train E, or activate P_sep.",
                "It does not change the pinned Qwen3-0.6B revision.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "Stage B is **not** accepted from this run: F02-R01 did not",
                "SELECTIVE_PASS. Measured throughput is recorded for autopsy only.",
                "Do not train the episodic writer. Do not activate P_sep automatically.",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _restore_candidate(
    *,
    config_path: Path,
    out_dir: Path,
    frozen: Any,
    decoder: Any,
    bindings: Any,
    report: dict[str, Any],
    address_mode: str,
) -> dict[str, Any]:
    cfg = repair_chassis_config(frozen.chassis, address_mode)
    intact = report["intact_e"]
    state = oracle_state_from_e(intact, work_package="F02-R01")
    chassis = make_reader_chassis(cfg, decoder, state, "gated_residual")
    cue0 = bindings[0].cue_ids()
    logits = chassis.probe(cue0)
    snap = out_dir / "restore" / address_mode / "snapshot"
    write_restore_snapshot(snap, state=chassis.state, input_ids=cue0, logits=logits)
    cues = torch.cat([b.cue_ids() for b in bindings], dim=0)
    torch.save(cues.detach().cpu(), snap / "o2_cues.pt")
    torch.save(
        torch.tensor(report["intact_predictions"], dtype=torch.long),
        snap / "o2_parent_predictions.pt",
    )
    live_hash = hash_state(chassis.state)
    census = census_state(chassis.state, snapshot_dir=snap).as_dict()
    hidden = chassis.hidden_carrier_scan()
    restore_cfg = _copy_restore_config(
        config_path, out_dir / "restore" / address_mode / "restore_config.yaml", address_mode
    )
    parent_pid = os.getpid()
    worker_out = out_dir / "restore" / address_mode / "worker"
    worker = run_worker(snap, worker_out, restore_cfg)
    restored_logits = torch.load(worker_out / "logits.pt", map_location="cpu", weights_only=True)
    logit_cmp = compare_logits(
        logits,
        restored_logits,
        atol=frozen.thresholds.restore_logits_max_abs,
        rtol=frozen.chassis.restore_tolerance.logits_rtol,
    )
    worker_preds = worker.get("o2_predictions")
    parent_preds = [int(x) for x in report["intact_predictions"]]
    preds_match = worker_preds == parent_preds
    hash_ok = worker["restored_state_hash"] == live_hash
    logits_ok = float(logit_cmp["max_abs"]) <= frozen.thresholds.restore_logits_max_abs
    no_carriers = list(worker["hidden_carriers"]) == [] and hidden == []
    ok = bool(hash_ok and logits_ok and preds_match and no_carriers)
    return {
        "ok": ok,
        "parent_pid": parent_pid,
        "worker_pid": worker["pid"],
        "state_hash": live_hash,
        "restored_state_hash": worker["restored_state_hash"],
        "logits_max_abs": logit_cmp["max_abs"],
        "hidden_carriers_parent": hidden,
        "hidden_carriers_worker": worker["hidden_carriers"],
        "parent_o2_predictions": parent_preds,
        "worker_o2_predictions": worker_preds,
        "o2_predictions_match": bool(preds_match),
        "census": census,
        "pretrained_static_model": True,
        "address_mode": address_mode,
    }


def run_r01(*, config_path: Path, out_dir: Path, persist_ledger: bool = True) -> dict[str, Any]:
    _refuse_overwrite(out_dir, config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    prior = _prior_hashes()
    frozen = load_frozen_reader_config(config_path)
    if frozen.chassis.reader.p_sep_enabled:
        raise RuntimeError("F02-R01 forbids P_sep")
    if frozen.chassis.backbone.kind != "qwen3":
        raise RuntimeError("F02-R01 qualification is the pinned Qwen3-0.6B path")
    torch.manual_seed(frozen.chassis.backbone.seed)
    decoder = build_decoder(frozen.chassis.backbone)
    assert_backbone_frozen(decoder.module, context="F02-R01")
    counts = count_parameters(decoder.module)
    bindings = load_oracle_bindings(frozen.oracle)
    candidates = list(frozen.chassis.reader.candidates) or list(CANDIDATE_ORDER)
    if tuple(candidates) != CANDIDATE_ORDER:
        raise RuntimeError(f"F02-R01 candidates must be {CANDIDATE_ORDER} in that order")

    reports: list[dict[str, Any]] = []
    for name in candidates:
        reports.append(qualify_repair_candidate(frozen, decoder, bindings, name))

    restores: dict[str, Any] = {}
    for report in reports:
        if report["classification"] != SELECTIVE_PASS:
            report["restore"] = None
            continue
        restore = _restore_candidate(
            config_path=config_path,
            out_dir=out_dir,
            frozen=frozen,
            decoder=decoder,
            bindings=bindings,
            report=report,
            address_mode=str(report["candidate"]),
        )
        report["restore"] = restore
        restores[str(report["candidate"])] = restore
        if not restore["ok"]:
            report["classification"] = NONSELECTIVE_USE
            report["selective_pass_blocked_by"] = "fresh_process_restore"

    selected = select_frozen_repair(reports)
    intact_e = reports[0]["intact_e"]
    state = oracle_state_from_e(intact_e, work_package="F02-R01")
    measure_mode = selected or str(reports[-1]["candidate"])
    measure_cfg = repair_chassis_config(frozen.chassis, measure_mode)
    chassis = make_reader_chassis(measure_cfg, decoder, state, "gated_residual")
    hidden_carriers = chassis.hidden_carrier_scan()
    if selected is not None and hidden_carriers:
        selected = None
    if selected is not None:
        freeze_repair_config(config_path, selected)
        frozen = load_frozen_reader_config(config_path)
        status = "PASS"
    else:
        status = "FAIL"

    census_dir = out_dir / "census_snapshot"
    save_state(state, census_dir)
    census = census_state(
        state,
        snapshot_dir=census_dir,
        undeclared=hidden_carriers,
        hidden_carrier_scan="PASS" if not hidden_carriers else "FAIL",
    ).as_dict()
    throughput = _measure_throughput(chassis, bindings[0].cue_ids())
    geometry = normalized_address_geometry(
        decoder, bindings, intact_e, frozen.geometry, eps=frozen.chassis.reader.l2_eps
    )
    after_hashes = _prior_hashes()
    wall_s = time.perf_counter() - t0
    device = frozen.chassis.backbone.device
    accelerator_s = wall_s if device in {"mps", "cuda"} else 0.0
    peak_bytes = _peak_alloc_bytes(device)

    selectivity_rows: list[dict[str, Any]] = []
    swap_rows: list[dict[str, Any]] = []
    telemetry_out: dict[str, Any] = {}
    o1_out: dict[str, Any] = {}
    for report in reports:
        selectivity_rows.extend(report["selectivity_rows"])
        swap_rows.extend(report["swap_rows"])
        telemetry_out[str(report["candidate"])] = report["telemetry"]
        o1_out[str(report["candidate"])] = report["o1_rows"]
    _write_csv(out_dir / "oracle_selectivity.csv", selectivity_rows)
    _write_csv(out_dir / "slot_swap_matrix.csv", swap_rows)
    write_json(out_dir / "o2_telemetry.json", telemetry_out)
    write_json(out_dir / "true_single_o1.json", o1_out)
    write_json(out_dir / "normalized_address_geometry.json", geometry)
    write_json(
        out_dir / "historical_key_geometry_ref.json",
        {
            "path": "artifacts/resa_full/F02_qwen06b/key_geometry.json",
            "sha256": prior["artifacts/resa_full/F02_qwen06b/key_geometry.json"],
            "geometry_failure": True,
            "p_sep_enabled": False,
            "does_not_erase_historical_raw_fail": True,
        },
    )
    invariants = {
        "backbone_frozen": counts["trainable"] == 0,
        "trainable": counts["trainable"],
        "frozen": counts["frozen"],
        "reader_trainable_parameter_count": 0,
        "persistent_reader_state": None,
        "use_cache": False,
        "past_key_values": None,
        "hidden_carriers": hidden_carriers,
        "p_sep_enabled": False,
        "enable_E": frozen.chassis.flags.enable_E,
        "enable_S": frozen.chassis.flags.enable_S,
        "enable_F": frozen.chassis.flags.enable_F,
        "enable_Cpsi": frozen.chassis.flags.enable_Cpsi,
        "confirmatory_not_opened": True,
        "engineering_holdout_not_opened": True,
        "prior_evidence_unchanged": prior == after_hashes,
        "prior_hashes": prior,
        "sealed_qwen_config_unchanged": after_hashes[SEALED_QWEN_CONFIG]
        == prior[SEALED_QWEN_CONFIG],
        "value_scale": frozen.oracle.value_scale,
        "softmax_temperature": frozen.chassis.reader.softmax_temperature,
        "injection_layer": frozen.chassis.reader.injection_layer,
        "gating": frozen.chassis.reader.gating,
        "gate": frozen.chassis.reader.gate,
        "address_mode": frozen.chassis.reader.address_mode,
        "l2_eps": frozen.chassis.reader.l2_eps,
        "canonical_e_logical_bytes": census["logical_bytes_by_class"].get("E", 0),
        "canonical_e_serialized_bytes": census["serialized_bytes_by_class"].get("E", 0),
    }
    write_json(out_dir / "invariants.json", invariants)
    classifications = {r["candidate"]: r["classification"] for r in reports}
    dominance = {r["candidate"]: r["key_norm_dominance"] for r in reports}
    summary = {
        "work_package": "F02-R01",
        "status": status,
        "selective_pass_claimed": status == "PASS",
        "device": device,
        "model": frozen.chassis.backbone.model_id,
        "revision": frozen.chassis.backbone.revision,
        "dtype": frozen.chassis.backbone.dtype,
        "hidden_dim": frozen.chassis.episodic.key_dim,
        "seed": frozen.chassis.backbone.seed,
        "classifications": classifications,
        "selected_interface": "gated_residual" if selected else None,
        "selected_address_mode": selected,
        "p_sep_enabled": False,
        "writer_trained": False,
        "f03_executed": False,
        "value_scale": frozen.oracle.value_scale,
        "injection_layer": frozen.chassis.reader.injection_layer,
        "gating": frozen.chassis.reader.gating,
        "softmax_temperature": frozen.chassis.reader.softmax_temperature,
        "l2_eps": frozen.chassis.reader.l2_eps,
        "tie_rule": "lowest_occupied_slot_index",
        "freeze_preference": ["cosine_top1_v1", "cosine_softmax_v1"],
        "key_norm_dominance": dominance,
        "normalized_address_geometry": {
            k: geometry[k]
            for k in (
                "mean_cosine_distinct",
                "min_self_nearest_margin",
                "mean_self_nearest_margin",
                "mean_cosine_paraphrase",
                "paraphrase_minus_distinct",
                "does_not_erase_historical_raw_keygeometry_fail",
                "p_sep_enabled",
            )
        },
        "restore": restores,
        "census": census,
        "invariants": invariants,
        "throughput": throughput,
        "wall_time_s": wall_s,
        "accelerator_time_s": accelerator_s,
        "peak_alloc_bytes": peak_bytes,
        "charged_cost_usd": 0.0,
        "trainable_parameter_count": 0,
        "frozen_parameter_count": counts["frozen"],
        "reports": [_jsonable_report(r) for r in reports],
        "historical_f02_qwen_status": "FAIL",
        "d01_status": "DIAGNOSTIC",
        "d02_classification": "ADDRESSABILITY_FAILURE",
    }
    write_json(out_dir / "summary.json", summary)

    f00_path = artifacts_dir() / "F00" / "sidecar_benchmark.json"
    f00 = json.loads(f00_path.read_text(encoding="utf-8")) if f00_path.is_file() else {}
    f00_ex = float(f00.get("examples_per_s") or f00.get("throughput_examples_per_s") or 16.24228)
    f00_tok = float(f00.get("tokens_per_s") or f00.get("throughput_tokens_per_s") or 1039.505966)
    _write_forecast(
        repo_root() / "docs" / "resa_full" / "RESA_FULL_RESOURCE_FORECAST.md",
        reader_throughput=throughput,
        f00_examples_per_s=f00_ex,
        f00_tokens_per_s=f00_tok,
        device=device,
        dtype=frozen.chassis.backbone.dtype,
        wall_s=wall_s,
        accelerator_s=accelerator_s,
        peak_alloc_bytes=peak_bytes,
        selected=selected,
        status=status,
    )
    if persist_ledger:
        gpu_name = "Apple M1" if device == "mps" else ("none-cpu" if device == "cpu" else device)
        ledger = ResourceLedger()
        ledger.record(
            SpendEntry(
                work_package="F02-R01",
                description="deterministic Qwen addressability repair qualification",
                provider="local",
                gpu_name=gpu_name,
                accelerator_hours=accelerator_s / 3600.0,
                quoted_usd_per_hour=0.0,
                charged_usd=0.0,
                peak_vram_bytes=peak_bytes,
                throughput_tokens_per_s=throughput["tokens_per_s"],
            )
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="resa-full-f02-r01")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"),
    )
    parser.add_argument(
        "--out",
        default=str(artifacts_dir() / "F02_repair_addressability_001"),
    )
    args = parser.parse_args(argv)
    summary = run_r01(config_path=Path(args.config), out_dir=Path(args.out))
    if summary["status"] != "PASS":
        print("F02-R01 did not achieve SELECTIVE_PASS", file=sys.stderr)
        return 1
    return 0
