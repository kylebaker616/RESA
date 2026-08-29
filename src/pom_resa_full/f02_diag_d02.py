"""F02-D02 runner: true single-memory O1 and addressability autopsy."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from pom_resa_full.backbone.freeze import assert_backbone_frozen, count_parameters
from pom_resa_full.backbone.frozen_decoder import FrozenDecoder, build_decoder
from pom_resa_full.backbone.read_interfaces import content_addressed_mix, occupied_indices
from pom_resa_full.chassis import build_chassis
from pom_resa_full.config import ChassisConfig, load_frozen_reader_config
from pom_resa_full.eval.addressability_diagnosis import (
    BYPASS_VARIANT,
    MIX_EQ_V_MAX_ABS,
    MIX_EQ_V_REL_L2,
    PROTECTED_ARTIFACT_DIRS,
    SIMILARITY_FORMULA,
    CorrectSlotBypassInterface,
    gated_residual_read_dump,
    mix_identity_record,
)
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    build_oracle_episodic,
    isolate_occupied_slot,
    load_oracle_bindings,
    oracle_state_from_e,
)
from pom_resa_full.eval.oracle_reader import (
    evaluate_o1,
    last_token_logprobs,
    make_reader_chassis,
    probe_binding,
    qualify_interface,
)
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.schema import EpisodicState
from pom_resa_full.telemetry.artifact_manifest import sha256_file, write_json


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.name in PROTECTED_ARTIFACT_DIRS:
        raise RuntimeError(f"D02 must not overwrite {out_dir}")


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


def _o1_fields(o1: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": o1["passed"],
        "with_memory_correct": o1["with_memory_correct"],
        "with_memory_predicted": o1["with_memory_predicted"],
        "without_memory_predicted": o1["without_memory_predicted"],
        "logprob_lift": o1["logprob_lift"],
        "with_memory_logprob": o1["with_memory_logprob"],
        "without_memory_logprob": o1["without_memory_logprob"],
        "force_no_memory_id": o1["force_no_memory_id"],
    }


def _prior_hashes() -> dict[str, str]:
    root = repo_root()
    paths = [
        "artifacts/resa_full/F02/summary.json",
        "artifacts/resa_full/F02_qwen06b/summary.json",
        "artifacts/resa_full/F02_qwen06b/key_geometry.json",
        "artifacts/resa_full/F02_diag_qwen_injection_001/summary.json",
        "configs/resa_full/frozen_reader_qwen06b.yaml",
    ]
    return {p: sha256_file(root / p) for p in paths}


def _make_bypass_chassis(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    intact: EpisodicState,
    bindings: list[OracleBinding],
) -> Any:
    slot_by_cue = {b.cue_token: b.slot for b in bindings}
    iface = CorrectSlotBypassInterface(config.reader, slot_by_cue)
    cfg = replace(
        config,
        reader=replace(config.reader, interface="gated_residual"),
        work_package="F02",
    )
    return build_chassis(
        cfg,
        state=oracle_state_from_e(intact),
        decoder=decoder,
        memory_interface=iface,
    )


def _true_single_row(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    intact: EpisodicState,
    binding: OracleBinding,
    thresholds: Any,
    interface: str,
) -> dict[str, Any]:
    isolated = isolate_occupied_slot(intact, binding.slot)
    occupied = occupied_indices(isolated)
    if occupied != [binding.slot]:
        raise RuntimeError(f"isolate_occupied_slot left occupied={occupied}")
    o1 = evaluate_o1(config, decoder, isolated, binding, thresholds, interface)
    decoded = decoder.forward(binding.cue_ids())
    query = decoded.hidden[:, -1, :]
    dump: dict[str, Any] | None = None
    mix_id: dict[str, Any] | None = None
    if interface == "gated_residual":
        dump = gated_residual_read_dump(
            query,
            isolated,
            temperature=config.reader.softmax_temperature,
            correct_slot=binding.slot,
        )
        mix_id = dump["mix_identity"]
        chassis = make_reader_chassis(config, decoder, oracle_state_from_e(isolated), interface)
        logits = chassis.probe(binding.cue_ids())
        retrieved, _, _ = content_addressed_mix(
            query, isolated, temperature=config.reader.softmax_temperature
        )
        mix_logits = decoder.decode_logits((query + retrieved).unsqueeze(1))
        chassis_pred = int(last_token_logprobs(logits).argmax().item())
        mix_pred = int(last_token_logprobs(mix_logits).argmax().item())
        dump["chassis_matches_mix_argmax"] = chassis_pred == mix_pred
        dump["chassis_predicted"] = chassis_pred
        dump["mix_injected_predicted"] = mix_pred
    elif interface == "cross_attention":
        stored = isolated.values[binding.slot].to(device=query.device, dtype=query.dtype)
        chassis = make_reader_chassis(config, decoder, oracle_state_from_e(isolated), interface)
        out = chassis.step(binding.cue_ids())
        delta = out.read.hidden[:, -1, :].reshape(-1) - query.reshape(-1)
        mix_id = mix_identity_record(delta, stored * config.reader.gate)
    row = {
        "interface": interface,
        "binding_id": binding.id,
        "slot": binding.slot,
        "cue_token": binding.cue_token,
        "answer_token": binding.answer_token,
        "n_occupied": len(occupied),
        "occupied_slots": occupied,
        **_o1_fields(o1),
        "mix_identity": mix_id,
        "read_dump": dump,
    }
    if mix_id is not None:
        row["mixed_v_l2"] = mix_id["mixed_l2"]
        row["stored_v_l2"] = mix_id["stored_l2"]
        row["mix_l2_diff"] = mix_id["l2_diff"]
        row["mix_max_abs_diff"] = mix_id["max_abs_diff"]
        row["mix_identity_ok"] = mix_id["ok"]
        if dump is not None:
            row["read_alpha"] = dump["alpha"]
            row["read_scores"] = dump["used_scores"]
            row["correct_slot_alpha"] = dump["correct_slot_alpha"]
    else:
        row["mix_identity_ok"] = None
    return row


def _classify_d02(
    *,
    gated_mix_ok: bool,
    n_true_o1_gated: int,
    n_bypass: int,
    o2_intact_gated: float,
    n_bindings: int,
) -> str:
    if not gated_mix_ok:
        return "READER_IMPLEMENTATION_BUG"
    if n_true_o1_gated == 0:
        return "TRUE_SINGLE_O1_FAILURE"
    if n_true_o1_gated < n_bindings:
        return "VALUE_GENERALITY_FAILURE"
    if n_bypass == n_bindings and o2_intact_gated < 1.0:
        return "ADDRESSABILITY_FAILURE"
    if n_bypass < n_bindings:
        return "VALUE_GENERALITY_FAILURE"
    return "UNRESOLVED"


def run_d02(*, config_path: Path, out_dir: Path) -> dict[str, Any]:
    _refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    prior = _prior_hashes()
    frozen = load_frozen_reader_config(config_path)
    if frozen.chassis.reader.p_sep_enabled:
        raise RuntimeError("D02 forbids P_sep")
    decoder = build_decoder(frozen.chassis.backbone)
    assert_backbone_frozen(decoder.module, context="F02-D02")
    counts = count_parameters(decoder.module)
    bindings = load_oracle_bindings(frozen.oracle)
    intact = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=frozen.oracle.value_scale,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    census = census_state(oracle_state_from_e(intact), hidden_carrier_scan="pending")

    interfaces = list(frozen.chassis.reader.candidates)
    true_o1_rows: list[dict[str, Any]] = []
    for interface in interfaces:
        for binding in bindings:
            true_o1_rows.append(
                _true_single_row(
                    frozen.chassis,
                    decoder,
                    intact,
                    binding,
                    frozen.thresholds,
                    interface,
                )
            )

    gated_rows = [r for r in true_o1_rows if r["interface"] == "gated_residual"]
    gated_mix_ok = all(bool(r.get("mix_identity_ok")) for r in gated_rows)
    n_true_o1_gated = sum(1 for r in gated_rows if r["passed"])

    bypass_rows: list[dict[str, Any]] = []
    bypass_chassis = _make_bypass_chassis(frozen.chassis, decoder, intact, bindings)
    if bypass_chassis.memory_interface.variant != BYPASS_VARIANT:
        raise RuntimeError("bypass chassis must not use a candidate reader")
    no_mem = _make_bypass_chassis(frozen.chassis, decoder, intact, bindings)
    no_mem.apply_intervention("force-no-memory", scope="d02-bypass")
    for binding in bindings:
        with_mem = probe_binding(bypass_chassis, binding)
        without = probe_binding(no_mem, binding)
        lift = with_mem.logprob_target - without.logprob_target
        passed = with_mem.correct and lift >= frozen.thresholds.o1_min_logprob_lift
        bypass_rows.append(
            {
                "binding_id": binding.id,
                "slot": binding.slot,
                "cue_token": binding.cue_token,
                "answer_token": binding.answer_token,
                "with_memory_predicted": with_mem.predicted_id,
                "without_memory_predicted": without.predicted_id,
                "with_memory_logprob": with_mem.logprob_target,
                "without_memory_logprob": without.logprob_target,
                "logprob_lift": lift,
                "correct": with_mem.correct,
                "passed_o1_threshold": passed,
                "candidate_reader": False,
                "interface": BYPASS_VARIANT,
            }
        )
    n_bypass = sum(1 for r in bypass_rows if r["correct"])
    n_bypass_threshold = sum(1 for r in bypass_rows if r["passed_o1_threshold"])

    read_dist: list[dict[str, Any]] = []
    intact_chassis = make_reader_chassis(
        frozen.chassis, decoder, oracle_state_from_e(intact), "gated_residual"
    )
    for binding in bindings:
        decoded = decoder.forward(binding.cue_ids())
        query = decoded.hidden[:, -1, :]
        dump = gated_residual_read_dump(
            query,
            intact,
            temperature=frozen.chassis.reader.softmax_temperature,
            correct_slot=binding.slot,
        )
        pred = probe_binding(intact_chassis, binding)
        dump["binding_id"] = binding.id
        dump["cue_token"] = binding.cue_token
        dump["answer_token"] = binding.answer_token
        dump["predicted_answer"] = pred.predicted_id
        dump["predicted_correct"] = pred.correct
        dump["target_logprob"] = pred.logprob_target
        read_dist.append(dump)

    o2_reports = [qualify_interface(frozen, decoder, bindings, name) for name in interfaces]
    o2_summary = [
        {
            "interface": r["interface"],
            "classification": r["classification"],
            "o1_historical_8slot": r["o1"],
            "intact_accuracy": r["intact_accuracy"],
            "permuted_accuracy": r["permuted_accuracy"],
            "erased_accuracy": r["erased_accuracy"],
            "random_accuracy": r["random_accuracy"],
            "wrong_donor_accuracy": r["wrong_donor_accuracy"],
            "swap_ok": r["swap_ok"],
        }
        for r in o2_reports
    ]
    o2_intact_gated = float(
        next(r["intact_accuracy"] for r in o2_summary if r["interface"] == "gated_residual")
    )
    d02_class = _classify_d02(
        gated_mix_ok=gated_mix_ok,
        n_true_o1_gated=n_true_o1_gated,
        n_bypass=n_bypass,
        o2_intact_gated=o2_intact_gated,
        n_bindings=len(bindings),
    )
    interpret_addressability = gated_mix_ok

    chassis_inv = make_reader_chassis(
        frozen.chassis, decoder, oracle_state_from_e(intact), "gated_residual"
    )
    hidden_carriers = chassis_inv.hidden_carrier_scan()
    sanitation = chassis_inv.step(bindings[0].cue_ids()).sanitation.ok
    after_hashes = _prior_hashes()
    invariants = {
        "backbone_frozen": counts["trainable"] == 0,
        "trainable": counts["trainable"],
        "frozen": counts["frozen"],
        "use_cache": False,
        "past_key_values": None,
        "hidden_carriers": hidden_carriers,
        "sanitation_ok": sanitation,
        "p_sep_enabled": False,
        "enable_E": frozen.chassis.flags.enable_E,
        "enable_S": frozen.chassis.flags.enable_S,
        "enable_F": frozen.chassis.flags.enable_F,
        "enable_Cpsi": frozen.chassis.flags.enable_Cpsi,
        "confirmatory_not_opened": True,
        "engineering_holdout_not_opened": True,
        "prior_evidence_unchanged": prior == after_hashes,
        "prior_hashes": prior,
        "canonical_e_logical_bytes": census.logical_bytes_by_class.get("E", 0),
        "bypass_is_not_candidate": BYPASS_VARIANT not in interfaces,
        "value_scale": frozen.oracle.value_scale,
        "softmax_temperature": frozen.chassis.reader.softmax_temperature,
        "injection_layer": frozen.chassis.reader.injection_layer,
    }

    slot6_dominant = all(row["top1_slot"] == 6 for row in read_dist)
    summary = {
        "work_package": "F02",
        "diagnostic": "D02",
        "does_not_change_f02_status": True,
        "f02_qwen_status": "FAIL",
        "selective_pass_claimed": False,
        "p_sep_enabled": False,
        "writer_trained": False,
        "d02_classification": d02_class,
        "interpret_addressability": interpret_addressability,
        "mix_eq_v_max_abs": MIX_EQ_V_MAX_ABS,
        "mix_eq_v_rel_l2": MIX_EQ_V_REL_L2,
        "similarity_formula": SIMILARITY_FORMULA,
        "gated_residual_mix_identity_all_ok": gated_mix_ok,
        "true_single_o1_gated_residual_n_pass": n_true_o1_gated,
        "true_single_o1_n_bindings": len(bindings),
        "bypass_n_correct": n_bypass,
        "bypass_n_o1_threshold": n_bypass_threshold,
        "bypass_accuracy": n_bypass / float(len(bindings)),
        "o2_intact_gated_residual": o2_intact_gated,
        "token30_slot6_systematic_top1": slot6_dominant,
        "model": frozen.chassis.backbone.model_id,
        "revision": frozen.chassis.backbone.revision,
        "device": frozen.chassis.backbone.device,
        "dtype": frozen.chassis.backbone.dtype,
        "invariants": invariants,
        "census": {
            "logical_bytes_by_class": census.logical_bytes_by_class,
            "total_logical_bytes": census.total_logical_bytes,
        },
        "true_single_o1": true_o1_rows,
        "correct_slot_bypass": bypass_rows,
        "read_distribution": read_dist,
        "o2_reference": o2_summary,
        "wall_time_s": time.perf_counter() - t0,
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "true_single_o1.json", true_o1_rows)
    write_json(out_dir / "correct_slot_bypass.json", bypass_rows)
    write_json(out_dir / "read_distribution.json", read_dist)
    write_json(out_dir / "o2_reference.json", o2_summary)
    write_json(out_dir / "invariants.json", invariants)
    sel_rows: list[dict[str, Any]] = []
    swap_rows: list[dict[str, Any]] = []
    for report in o2_reports:
        sel_rows.extend(report["selectivity_rows"])
        swap_rows.extend(report["swap_rows"])
    _write_csv(out_dir / "oracle_selectivity.csv", sel_rows)
    _write_csv(out_dir / "slot_swap_matrix.csv", swap_rows)
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="resa-full-f02-d02")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"),
    )
    parser.add_argument(
        "--out",
        default=str(artifacts_dir() / "F02_diag_qwen_addressability_002"),
    )
    args = parser.parse_args(argv)
    summary = run_d02(config_path=Path(args.config), out_dir=Path(args.out))
    json.dump(
        {
            "ok": True,
            "diagnostic": "D02",
            "f02_status_unchanged": "FAIL",
            "selective_pass_claimed": False,
            "d02_classification": summary["d02_classification"],
            "wall_time_s": summary["wall_time_s"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0
