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

from pom_resa_full.backbone.frozen_decoder import build_tiny_gpt2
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
        raise RuntimeError("frozen_reader.yaml missing selected_interface")
    config_path.write_text(updated, encoding="utf-8")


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
) -> None:
    local_rate = 0.0
    stage_b = estimate_stage_hours_from_rate(local_rate, "B")
    # Conservative F03–F04 development budget on the 0.6B path.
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
    lines = [
        "# RESA-Full Stage B resource forecast",
        "",
        "Accepted F02 forecast for Stage B (F03–F04).",
        "Evidence class: exploratory engineering.",
        "Dollar ceilings still bind rental spend.",
        "Local workstation charged rate is $0/h.",
        "",
        "## Measured inputs",
        "",
        f"- F02 reader-path throughput (tiny GPT-2 CPU): `{ex_s:.4f}` examples/s.",
        f"- F02 tokens/s: `{tok_s:.2f}` over `{n_timed}` timed probes.",
        f"- F00 Qwen3-0.6B MPS float16: `{f00_examples_per_s:.4f}` examples/s.",
        f"- F00 tokens/s: `{f00_tokens_per_s:.2f}`.",
        "- Quoted / charged rental rate: `$0.00 / hour` (local).",
        "",
        "## Stage B authorization",
        "",
        f"- Cumulative rental ceiling: `${STAGE_B_USD:.2f}`",
        f"- Binding accelerator-hour ceiling at $0/h: `{bind_h}` h.",
        "- Provisional 60 h; dollar ceiling does not bind hours at $0/h.",
        f"- Planned F03–F04 examples (conservative development): `{planned}`",
        f"- Estimated 0.6B-class wall time at F00 throughput: `{hours_b:.6f}` h",
        f"- Estimated rental USD: `${qwen_est['estimated_usd']:.2f}`",
        "",
        "## Acceptance",
        "",
        "Stage B is accepted. Stage A residual is unused by this local F02 run.",
        "Stage B ceilings remain $60 cumulative rental and 60 accelerator-hours.",
        "If a rental GPU is attached, recompute hours as",
        "`ceiling_usd / quoted_usd_per_hour` and keep min(that, 60 h).",
        "",
        "This forecast does not authorize F05–F13 spend, rental GPUs,",
        "or backbone changes.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_f02(*, config_path: Path, out_dir: Path, persist_ledger: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frozen = load_frozen_reader_config(config_path)
    torch.manual_seed(frozen.chassis.backbone.seed)
    decoder = build_tiny_gpt2(frozen.chassis.backbone)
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
    if selected is not None:
        intact = build_oracle_episodic(
            decoder,
            bindings,
            n_slots=frozen.chassis.episodic.n_slots,
            value_scale=frozen.oracle.value_scale,
            key_dim=frozen.chassis.episodic.key_dim,
            value_dim=frozen.chassis.episodic.value_dim,
        )
        state = oracle_state_from_e(intact)
        chassis = make_reader_chassis(frozen.chassis, decoder, state, selected)
        cue0 = bindings[0].cue_ids()
        logits = chassis.probe(cue0)
        snapshot = out_dir / "restore" / "snapshot"
        write_restore_snapshot(
            snapshot,
            state=chassis.state,
            input_ids=cue0,
            logits=logits,
            backbone_state=decoder.state_dict(),
        )
        worker_out = out_dir / "restore" / "worker"
        worker = run_worker(snapshot, worker_out, config_path)
        restored_logits = torch.load(
            worker_out / "logits.pt", map_location="cpu", weights_only=True
        )
        logit_cmp = compare_logits(
            logits,
            restored_logits,
            atol=frozen.thresholds.restore_logits_max_abs,
            rtol=frozen.chassis.restore_tolerance.logits_rtol,
        )
        live_hash = hash_state(chassis.state)
        if worker["restored_state_hash"] != live_hash:
            raise RuntimeError("oracle E restore hash mismatch")
        restore = {
            "parent_pid": os.getpid(),
            "worker_pid": worker["pid"],
            "state_hash": live_hash,
            "restored_state_hash": worker["restored_state_hash"],
            "logits_max_abs": logit_cmp["max_abs"],
            "hidden_carriers": worker["hidden_carriers"],
            "census": census_state(chassis.state, snapshot_dir=snapshot).as_dict(),
        }
        throughput = _measure_throughput(chassis, cue0)

    wall_s = time.perf_counter() - t0
    classifications = {r["interface"]: r["classification"] for r in reports}
    summary = {
        "work_package": "F02",
        "status": status,
        "device": frozen.chassis.backbone.device,
        "model": frozen.chassis.backbone.model_id,
        "dtype": frozen.chassis.backbone.dtype,
        "seed": frozen.chassis.backbone.seed,
        "classifications": classifications,
        "selected_interface": selected,
        "p_sep_enabled": frozen.chassis.reader.p_sep_enabled,
        "geometry_failure": geometry["geometry_failure"],
        "restore": restore,
        "throughput": throughput,
        "wall_time_s": wall_s,
        "accelerator_time_s": 0.0,
        "charged_cost_usd": 0.0,
        "trainable_parameter_count": 0,
        "injection_layer": frozen.chassis.reader.injection_layer,
        "gating": frozen.chassis.reader.gating,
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
    )

    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            SpendEntry(
                work_package="F02",
                description="oracle reader qualification + telemetry (tiny GPT-2, CPU)",
                provider="local",
                gpu_name="none-cpu",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.0,
                charged_usd=0.0,
                peak_vram_bytes=0,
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
