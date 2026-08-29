"""F01 evidence runner: no-op chassis, census, fresh-process restore, interventions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.chassis import build_noop_chassis
from pom_resa_full.config import ChassisConfig, load_chassis_config
from pom_resa_full.interventions.component_swap import swap_component
from pom_resa_full.interventions.restore import (
    compare_logits,
    rebuild_chassis_from_snapshot,
    write_restore_snapshot,
)
from pom_resa_full.interventions.slot_swap import assert_untouched_slots, swap_slots
from pom_resa_full.interventions.whole_state import (
    apply_wrong_donor,
    neutralize_state,
    sham_restore,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.fixtures import make_state
from pom_resa_full.state.hashing import hash_state
from pom_resa_full.state.schema import states_equal
from pom_resa_full.state.serializer import load_state, save_state
from pom_resa_full.telemetry.artifact_manifest import write_json
from pom_resa_full.telemetry.resource_ledger import ResourceLedger, SpendEntry


def _combo_label(e: bool, s: bool, f: bool, r: bool) -> str:
    parts = []
    if e:
        parts.append("E")
    if s:
        parts.append("S")
    if f:
        parts.append("F")
    if r:
        parts.append("R")
    return "+".join(parts) if parts else "empty"


def census_optional_combinations(out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for e, s, f, r in product([False, True], repeat=4):
        state = make_state(with_e=e, with_s=s, with_f=f, with_r=r, seed=11)
        combo_dir = out_dir / "combos" / _combo_label(e, s, f, r)
        save_state(state, combo_dir)
        restored = load_state(combo_dir)
        if not states_equal(state, restored):
            raise RuntimeError(f"round-trip mismatch for combo {_combo_label(e, s, f, r)}")
        if hash_state(state) != hash_state(restored):
            raise RuntimeError(f"hash mismatch for combo {_combo_label(e, s, f, r)}")
        census = census_state(
            state, snapshot_dir=combo_dir, hidden_carrier_scan="PASS_declared_only"
        )
        records.append(
            {
                "combo": _combo_label(e, s, f, r),
                "present": state.present(),
                "state_hash": census.state_hash,
                "total_logical_bytes": census.total_logical_bytes,
                "total_serialized_bytes": census.total_serialized_bytes,
                "logical_bytes_by_class": census.logical_bytes_by_class,
            }
        )
    return records


def run_worker(snapshot_dir: Path, out_dir: Path, config_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pom_resa_full",
            "restore-worker",
            "--snapshot",
            str(snapshot_dir),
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
            f"restore-worker failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
        )
    loaded: Any = json.loads((out_dir / "worker_result.json").read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise RuntimeError("restore-worker did not write a JSON object")
    return loaded


def restore_worker_main(snapshot_dir: Path, out_dir: Path, config: ChassisConfig) -> dict[str, Any]:
    """Fresh-process entry: model parameters + current input + canonical snapshot only."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chassis, input_ids, _saved_logits = rebuild_chassis_from_snapshot(config, snapshot_dir)
    restored_hash = hash_state(chassis.state)
    logits = chassis.probe(input_ids)
    hidden = chassis.hidden_carrier_scan()
    torch.save(logits.detach().cpu(), out_dir / "logits.pt")
    o2_cues_path = snapshot_dir / "o2_cues.pt"
    o2_predictions: list[int] | None = None
    if o2_cues_path.is_file():
        from pom_resa_full.eval.oracle_reader import last_token_logprobs

        cues = torch.load(o2_cues_path, map_location="cpu", weights_only=True)
        o2_predictions = []
        for i in range(int(cues.shape[0])):
            logp = last_token_logprobs(chassis.probe(cues[i : i + 1]))
            o2_predictions.append(int(logp.argmax().item()))
        write_json(out_dir / "o2_restore.json", {"predictions": o2_predictions, "pid": os.getpid()})
    result = {
        "pid": os.getpid(),
        "restored_state_hash": restored_hash,
        "hidden_carriers": hidden,
        "logits_shape": list(logits.shape),
        "logits_dtype": str(logits.dtype).replace("torch.", ""),
        "device": str(logits.device),
        "module_variants": chassis.module_variants(),
        "backbone_checksum": chassis.decoder.checksum,
        "parameter_counts": chassis.decoder.parameter_counts(),
        "o2_predictions": o2_predictions,
    }
    write_json(out_dir / "worker_result.json", result)
    return result


def run_f01(*, config_path: Path, out_dir: Path, persist_ledger: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_chassis_config(config_path)
    torch.manual_seed(config.backbone.seed)
    t0 = time.perf_counter()
    chassis = build_noop_chassis(config)
    input_ids = torch.randint(0, config.backbone.vocab_size, (1, 8))
    before_checksum = chassis.decoder.checksum
    output = chassis.step(input_ids)
    after_checksum = chassis.decoder.checksum
    if before_checksum != after_checksum:
        raise RuntimeError("backbone checksum changed during no-op step")
    snapshot_dir = out_dir / "snapshot"
    write_restore_snapshot(
        snapshot_dir,
        state=output.state,
        input_ids=input_ids,
        logits=output.logits,
        backbone_state=chassis.decoder.state_dict(),
    )
    live_census = census_state(
        output.state,
        snapshot_dir=snapshot_dir,
        undeclared=chassis.hidden_carrier_scan(),
        hidden_carrier_scan="PASS" if not chassis.hidden_carrier_scan() else "FAIL",
    )
    worker_out = out_dir / "worker"
    t_worker0 = time.perf_counter()
    worker = run_worker(snapshot_dir, worker_out, config_path)
    t_worker1 = time.perf_counter()
    restored_logits = torch.load(worker_out / "logits.pt", map_location="cpu", weights_only=True)
    logit_cmp = compare_logits(
        output.logits,
        restored_logits,
        atol=config.restore_tolerance.logits_max_abs,
        rtol=config.restore_tolerance.logits_rtol,
    )
    if worker["restored_state_hash"] != output.child_hash:
        raise RuntimeError("fresh-process restored state hash mismatch")
    if worker["hidden_carriers"]:
        raise RuntimeError(f"worker hidden carriers: {worker['hidden_carriers']}")

    combos = census_optional_combinations(out_dir)
    donor_a = make_state(with_e=True, with_s=True, seed=21, metadata={"notes": "donor-a"})
    donor_b = make_state(with_e=True, with_s=True, seed=22, metadata={"notes": "donor-b"})
    neutralized = neutralize_state(donor_a)
    wrong = apply_wrong_donor(donor_a, donor_b)
    sham = sham_restore(donor_a, sham_pair_id="F01-sham-1")
    swapped = swap_component(donor_a, donor_b, "E")
    slotted = swap_slots(donor_a, 0, 1)
    if donor_a.E is None or slotted.E is None:
        raise RuntimeError("slot swap lost E")
    assert_untouched_slots(donor_a.E, slotted.E, touched={0, 1})

    wall_s = time.perf_counter() - t0
    report = {
        "work_package": "F01",
        "status": "PASS",
        "device": config.backbone.device,
        "model": config.backbone.model_id,
        "dtype": config.backbone.dtype,
        "seed": config.backbone.seed,
        "parent_hash": output.parent_hash,
        "child_hash": output.child_hash,
        "restored_state_hash": worker["restored_state_hash"],
        "logits_max_abs": logit_cmp["max_abs"],
        "logits_atol": logit_cmp["atol"],
        "sanitation": output.sanitation.as_dict(),
        "module_variants": chassis.module_variants(),
        "feature_flags": config.flags.as_dict(),
        "backbone_checksum": after_checksum,
        "parameter_counts": chassis.decoder.parameter_counts(),
        "live_census": live_census.as_dict(),
        "optional_combinations": combos,
        "interventions": {
            "neutralize_hash": hash_state(neutralized),
            "wrong_donor_hash": hash_state(wrong),
            "sham_hash": hash_state(sham),
            "component_swap_hash": hash_state(swapped),
            "slot_swap_hash": hash_state(slotted),
            "donor_a_hash": hash_state(donor_a),
            "donor_b_hash": hash_state(donor_b),
        },
        "wall_time_s": wall_s,
        "accelerator_time_s": 0.0,
        "worker_wall_time_s": t_worker1 - t_worker0,
        "charged_cost_usd": 0.0,
        "worker_pid": worker["pid"],
        "parent_pid": os.getpid(),
        "trace": output.trace.as_dict(),
    }
    write_json(out_dir / "fresh_restore.json", report)
    write_json(out_dir / "state_census.json", live_census.as_dict() | {"combinations": combos})
    _write_restore_markdown(out_dir / "fresh_restore_report.md", report)
    if persist_ledger:
        ledger = ResourceLedger()
        ledger.record(
            SpendEntry(
                work_package="F01",
                description="no-op chassis fresh-process restore (tiny GPT-2, CPU)",
                provider="local",
                gpu_name="none-cpu",
                accelerator_hours=0.0,
                quoted_usd_per_hour=0.0,
                charged_usd=0.0,
                peak_vram_bytes=0,
                throughput_tokens_per_s=0.0,
            )
        )
    return report


def _write_restore_markdown(path: Path, report: dict[str, Any]) -> None:
    live = report["live_census"]
    lines = [
        "# F01 fresh-process restore report",
        "",
        "No-op integrated chassis. Fresh process continues from model parameters",
        "+ current input + canonical snapshot only.",
        "",
        f"- Status: `{report['status']}`",
        f"- Device / dtype: `{report['device']}` / `{report['dtype']}`",
        f"- Model: `{report['model']}` seed `{report['seed']}`",
        f"- Parent pid / worker pid: `{report['parent_pid']}` / `{report['worker_pid']}`",
        f"- Parent state hash: `{report['parent_hash']}`",
        f"- Child state hash: `{report['child_hash']}`",
        f"- Restored state hash: `{report['restored_state_hash']}`",
        f"- Logits max abs diff: `{report['logits_max_abs']}` (atol `{report['logits_atol']}`)",
        (
            f"- Sanitation: `{report['sanitation']['ok']}` "
            f"destroyed `{report['sanitation']['destroyed']}`"
        ),
        f"- Hidden-carrier scan: `{live['hidden_carrier_scan']}` undeclared `{live['undeclared']}`",
        f"- Logical state bytes: `{live['total_logical_bytes']}`",
        f"- Serialized state bytes: `{live['total_serialized_bytes']}`",
        f"- Wall time (s): `{report['wall_time_s']:.6f}`",
        f"- Accelerator time (s): `{report['accelerator_time_s']}`",
        f"- Charged cost (USD): `{report['charged_cost_usd']}`",
        f"- Backbone checksum: `{report['backbone_checksum']}`",
        f"- Parameter counts: `{report['parameter_counts']}`",
        f"- Module variants: `{report['module_variants']}`",
        "",
        "Declared numeric tolerance: logits max abs `1e-5`, rtol `0`.",
        "All 16 optional E/S/F/R_state combinations round-tripped; see `state_census.json`.",
        "",
        "Whole-state neutralize / wrong-donor / sham plumbing hashes:",
        "",
        f"- donor A: `{report['interventions']['donor_a_hash']}`",
        f"- donor B: `{report['interventions']['donor_b_hash']}`",
        f"- neutralize: `{report['interventions']['neutralize_hash']}`",
        f"- wrong-donor: `{report['interventions']['wrong_donor_hash']}`",
        f"- sham: `{report['interventions']['sham_hash']}`",
        f"- E component swap: `{report['interventions']['component_swap_hash']}`",
        f"- slot swap 0/1: `{report['interventions']['slot_swap_hash']}`",
        "",
        "Snapshot tensors (`*.pt`, `*.safetensors`) are local evidence and are gitignored.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full-f01")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "chassis.yaml"),
    )
    parser.add_argument(
        "--out",
        default=str(artifacts_dir() / "F01"),
    )
    args = parser.parse_args(argv)
    run_f01(config_path=Path(args.config), out_dir=Path(args.out))
    return 0
