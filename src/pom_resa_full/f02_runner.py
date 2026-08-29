"""F02 evidence runner: oracle qualification, telemetry, restore, KeyGeometry, forecast."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.frozen_decoder import build_decoder
from pom_resa_full.config import load_frozen_reader_config
from pom_resa_full.eval.key_geometry import run_key_geometry
from pom_resa_full.eval.oracle_payload import (
    build_oracle_episodic,
    oracle_state_from_e,
)
from pom_resa_full.eval.oracle_reader import OracleReader, make_reader_chassis
from pom_resa_full.f01_runner import run_worker
from pom_resa_full.interventions.restore import compare_logits, write_restore_snapshot
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.telemetry.artifact_manifest import write_json
from pom_resa_full.telemetry.resource_ledger import (
    STAGE_B_USD,
    ResourceLedger,
    SpendEntry,
    estimate_cost,
    estimate_stage_hours_from_rate,
)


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


def _freeze_selected_interface(config_path: Path, selected: str) -> None:
    text = config_path.read_text(encoding="utf-8")
    if "selected_interface: null" in text:
        updated = text.replace("selected_interface: null", f"selected_interface: {selected}", 1)
    elif "selected_interface: " in text:
        lines = []
        replaced = False
        for line in text.splitlines(keepends=True):
            if (not replaced) and line.strip().startswith("selected_interface:"):
                indent = line[: len(line) - len(line.lstrip())]
                nl = "\n" if line.endswith("\n") else ""
                lines.append(f"{indent}selected_interface: {selected}{nl}")
                replaced = True
            else:
                lines.append(line)
        updated = "".join(lines)
    else:
        raise RuntimeError("reader config missing selected_interface")
    config_path.write_text(updated, encoding="utf-8")


def _copy_config_with_interface(src: Path, dest: Path, interface: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding="utf-8")
    dest.write_text(text, encoding="utf-8")
    _freeze_selected_interface(dest, interface)
    return dest


def _measure_throughput(chassis: Any, input_ids: torch.Tensor, *, n: int = 8) -> dict[str, float]:
    for _ in range(2):
        chassis.probe(input_ids)
    t0 = time.perf_counter()
    tokens = 0
    for _ in range(n):
        chassis.probe(input_ids)
        tokens += int(input_ids.numel())
    elapsed = time.perf_counter() - t0
    return {
        "wall_s": elapsed,
        "tokens_per_s": tokens / elapsed if elapsed > 0 else 0.0,
        "examples_per_s": n / elapsed if elapsed > 0 else 0.0,
        "n": float(n),
    }


def _write_forecast(
    path: Path,
    *,
    reader_throughput: dict[str, float],
    f00_examples_per_s: float,
    f00_tokens_per_s: float,
    backbone_kind: str,
    device: str,
    dtype: str,
    wall_s: float,
    accelerator_s: float,
    peak_alloc_bytes: int,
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
    accepted = status == "PASS" and backbone_kind == "qwen3"
    lines = [
        "# RESA-Full Stage B resource forecast",
        "",
        "Binding forecast is the Qwen3-0.6B F02 reader qualification",
        "(external-review correction). The tiny-GPT2 F02 forecast remains",
        "historical engineering-canary evidence only.",
        "Evidence class: exploratory engineering.",
        "Dollar ceilings still bind rental spend.",
        "Local workstation charged rate is $0/h.",
        "",
        "## Measured inputs",
        "",
        f"- F02 Qwen3-0.6B reader-path throughput ({device} {dtype}): `{ex_s:.4f}` examples/s.",
        f"- F02 Qwen tokens/s: `{tok_s:.2f}` over `{n_timed}` timed probes.",
        f"- F02 Qwen wall time: `{wall_s:.6f}` s.",
        f"- F02 Qwen accelerator time: `{accelerator_s:.6f}` s.",
        f"- F02 Qwen peak allocation: `{peak_mib:.2f}` MiB.",
        f"- F00 Qwen3-0.6B MPS float16 sidecar: `{f00_examples_per_s:.4f}` examples/s.",
        f"- F00 tokens/s: `{f00_tokens_per_s:.2f}`.",
        "- Historical tiny-GPT2 F02 CPU reader throughput: `1514.8049` examples/s (not binding).",
        "- Quoted / charged rental rate: `$0.00 / hour` (local).",
        "- Writer-training throughput is an estimate until F03's first training microbenchmark.",
        "  Stage B hours below use the F00 sidecar-gradient rate as a conservative proxy.",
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
                "Stage B is accepted on the Qwen3-0.6B reader path.",
                "Stage A residual is unused by this local Qwen F02 correction.",
                "Stage B ceilings remain $60 cumulative rental and 60 accelerator-hours.",
                "If a rental GPU is attached, recompute hours as",
                "`ceiling_usd / quoted_usd_per_hour` and keep min(that, 60 h).",
                "",
                "This forecast does not authorize F05–F13 spend, rental GPUs,",
                "or a change of the pinned Qwen3-0.6B revision.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "Stage B is **not** accepted from this run: Qwen reader qualification",
                "did not SELECTIVE_PASS. Measured throughput is recorded for autopsy only.",
                "Do not train the episodic writer until a Qwen SELECTIVE_PASS exists.",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _peak_alloc_bytes(device: str) -> int:
    if device == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    if device == "mps" and hasattr(torch, "mps"):
        allocated = int(torch.mps.current_allocated_memory())
        driver = int(torch.mps.driver_allocated_memory())
        return max(allocated, driver)
    return 0


def run_f02(*, config_path: Path, out_dir: Path, persist_ledger: bool = True) -> dict[str, Any]:
    frozen = load_frozen_reader_config(config_path)
    kind = frozen.chassis.backbone.kind
    tiny_out = (artifacts_dir() / "F02").resolve()
    if kind == "qwen3" and out_dir.resolve() == tiny_out:
        raise RuntimeError("Qwen qualification must not overwrite tiny-GPT2 F02 artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    torch.manual_seed(frozen.chassis.backbone.seed)
    decoder = build_decoder(frozen.chassis.backbone)
    qualifier = OracleReader()
    qualified = qualifier.qualify(frozen, decoder)
    reports: list[dict[str, Any]] = qualified["reports"]
    selected = qualified["selected_interface"]
    bindings = qualified["bindings"]
    if selected is None:
        status = "FAIL"
    else:
        status = "PASS"
        _freeze_selected_interface(config_path, selected)
        frozen = load_frozen_reader_config(config_path)

    selectivity_rows: list[dict[str, Any]] = []
    swap_rows: list[dict[str, Any]] = []
    for report in reports:
        selectivity_rows.extend(report["selectivity_rows"])
        swap_rows.extend(report["swap_rows"])
    _write_csv(out_dir / "oracle_selectivity.csv", selectivity_rows)
    _write_csv(out_dir / "slot_swap_matrix.csv", swap_rows)

    geometry = run_key_geometry(decoder, bindings, frozen.geometry)
    write_json(out_dir / "key_geometry.json", geometry)

    restore: dict[str, Any] | None = None
    throughput: dict[str, float] = {
        "wall_s": 0.0,
        "tokens_per_s": 0.0,
        "examples_per_s": 0.0,
        "n": 0.0,
    }
    restore_interface = selected or frozen.chassis.reader.candidates[0]
    intact = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=frozen.oracle.value_scale,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    state = oracle_state_from_e(intact)
    chassis = make_reader_chassis(frozen.chassis, decoder, state, restore_interface)
    cue0 = bindings[0].cue_ids()
    logits = chassis.probe(cue0)
    snapshot = out_dir / "restore" / "snapshot"
    pretrained = kind != "tiny_gpt2"
    write_restore_snapshot(
        snapshot,
        state=chassis.state,
        input_ids=cue0,
        logits=logits,
        backbone_state=None if pretrained else decoder.state_dict(),
    )
    live_hash = hash_state(chassis.state)
    census = census_state(chassis.state, snapshot_dir=snapshot).as_dict()
    throughput = _measure_throughput(chassis, cue0)
    parent_pid = os.getpid()
    param_counts = decoder.parameter_counts()
    backbone_checksum = decoder.checksum
    restore_cfg = _copy_config_with_interface(
        config_path, out_dir / "restore" / "restore_config.yaml", restore_interface
    )
    if pretrained:
        import gc

        del chassis
        del decoder
        gc.collect()
        if frozen.chassis.backbone.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    worker_out = out_dir / "restore" / "worker"
    worker = run_worker(snapshot, worker_out, restore_cfg)
    restored_logits = torch.load(worker_out / "logits.pt", map_location="cpu", weights_only=True)
    logit_cmp = compare_logits(
        logits,
        restored_logits,
        atol=frozen.thresholds.restore_logits_max_abs,
        rtol=frozen.chassis.restore_tolerance.logits_rtol,
    )
    if worker["restored_state_hash"] != live_hash:
        raise RuntimeError("oracle E restore hash mismatch")
    restore = {
        "parent_pid": parent_pid,
        "worker_pid": worker["pid"],
        "state_hash": live_hash,
        "restored_state_hash": worker["restored_state_hash"],
        "logits_max_abs": logit_cmp["max_abs"],
        "hidden_carriers": worker["hidden_carriers"],
        "census": census,
        "restore_interface": restore_interface,
        "pretrained_static_model": pretrained,
    }

    wall_s = time.perf_counter() - t0
    device = frozen.chassis.backbone.device
    accelerator_s = wall_s if device in {"mps", "cuda"} else 0.0
    peak_bytes = _peak_alloc_bytes(device)
    classifications = {r["interface"]: r["classification"] for r in reports}
    summary = {
        "work_package": "F02",
        "correction": "qwen3-0.6b" if kind == "qwen3" else None,
        "status": status,
        "device": device,
        "model": frozen.chassis.backbone.model_id,
        "revision": frozen.chassis.backbone.revision,
        "dtype": frozen.chassis.backbone.dtype,
        "hidden_dim": frozen.chassis.episodic.key_dim,
        "seed": frozen.chassis.backbone.seed,
        "classifications": classifications,
        "selected_interface": selected,
        "p_sep_enabled": frozen.chassis.reader.p_sep_enabled,
        "geometry_failure": geometry["geometry_failure"],
        "restore": restore,
        "throughput": throughput,
        "wall_time_s": wall_s,
        "accelerator_time_s": accelerator_s,
        "peak_alloc_bytes": peak_bytes,
        "charged_cost_usd": 0.0,
        "trainable_parameter_count": 0,
        "frozen_parameter_count": param_counts["frozen"],
        "backbone_checksum": backbone_checksum,
        "injection_layer": frozen.chassis.reader.injection_layer,
        "gating": frozen.chassis.reader.gating,
        "softmax_temperature": frozen.chassis.reader.softmax_temperature,
        "reports": [
            {k: v for k, v in r.items() if k not in {"selectivity_rows", "swap_rows"}}
            for r in reports
        ],
    }
    write_json(out_dir / "summary.json", summary)

    f00_path = artifacts_dir() / "F00" / "sidecar_benchmark.json"
    f00 = json.loads(f00_path.read_text(encoding="utf-8")) if f00_path.is_file() else {}
    f00_ex = float(f00.get("examples_per_s") or f00.get("throughput_examples_per_s") or 16.24228)
    f00_tok = float(f00.get("tokens_per_s") or f00.get("throughput_tokens_per_s") or 1039.505966)
    if kind == "qwen3":
        forecast_path = repo_root() / "docs" / "resa_full" / "RESA_FULL_RESOURCE_FORECAST.md"
        _write_forecast(
            forecast_path,
            reader_throughput=throughput
            if throughput["n"]
            else {
                "examples_per_s": 0.0,
                "tokens_per_s": 0.0,
                "n": 0,
            },
            f00_examples_per_s=f00_ex,
            f00_tokens_per_s=f00_tok,
            backbone_kind=kind,
            device=device,
            dtype=frozen.chassis.backbone.dtype,
            wall_s=wall_s,
            accelerator_s=accelerator_s,
            peak_alloc_bytes=peak_bytes,
            status=status,
        )

    if persist_ledger:
        gpu_name = "Apple M1" if device == "mps" else ("none-cpu" if device == "cpu" else device)
        description = (
            "oracle reader qualification on Qwen3-0.6B (external-review correction)"
            if kind == "qwen3"
            else "oracle reader qualification + telemetry (tiny GPT-2, CPU)"
        )
        ledger = ResourceLedger()
        ledger.record(
            SpendEntry(
                work_package="F02",
                description=description,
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

    parser = argparse.ArgumentParser(prog="resa-full-f02")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader.yaml"),
    )
    parser.add_argument("--out", default=str(artifacts_dir() / "F02"))
    args = parser.parse_args(argv)
    summary = run_f02(config_path=Path(args.config), out_dir=Path(args.out))
    if summary["status"] != "PASS":
        print("F02 did not achieve SELECTIVE_PASS", file=sys.stderr)
        return 1
    return 0
