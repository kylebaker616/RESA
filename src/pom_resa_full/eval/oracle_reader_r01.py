"""Versioned F02-R01 oracle qualifier: governing single-memory O1 + 8-binding O2.

Historical ``qualify_interface`` (8-slot O1 first gate) is unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.read_interfaces import occupied_indices, retrieve_memory
from pom_resa_full.config import REPAIR_ADDRESS_CANDIDATES, ChassisConfig, FrozenReaderConfig
from pom_resa_full.eval.address_repair import address_read_dump, key_norm_dominance_summary
from pom_resa_full.eval.addressability_diagnosis import mix_identity_record
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    build_oracle_episodic,
    donor_answer_shifted,
    erase_bank,
    isolate_occupied_slot,
    oracle_state_from_e,
    permute_values,
    random_same_shape,
)
from pom_resa_full.eval.oracle_reader import (
    SELECTIVE_PASS,
    _accuracy,
    classify_interface,
    evaluate_condition,
    evaluate_o1,
    evaluate_slot_swaps,
    make_reader_chassis,
    probe_binding,
)

# Predeclared in DR-2026-08-29-RESA-FULL-004: sparser/simpler wins if both pass.
FREEZE_PREFERENCE: tuple[str, ...] = ("cosine_top1_v1", "cosine_softmax_v1")


def repair_chassis_config(base: ChassisConfig, address_mode: str) -> ChassisConfig:
    reader = replace(
        base.reader,
        interface="gated_residual",
        address_mode=address_mode,
    )
    return replace(base, reader=reader, work_package="F02-R01")


def qualify_true_single_o1(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    intact: Any,
    bindings: list[OracleBinding],
    frozen: FrozenReaderConfig,
    address_mode: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Governing O1: exactly one occupied slot per case. All eight required."""
    cfg = repair_chassis_config(config, address_mode)
    rows: list[dict[str, Any]] = []
    for binding in bindings:
        isolated = isolate_occupied_slot(intact, binding.slot)
        occupied = occupied_indices(isolated)
        if occupied != [binding.slot]:
            raise RuntimeError(f"isolate_occupied_slot left occupied={occupied}")
        o1 = evaluate_o1(cfg, decoder, isolated, binding, frozen.thresholds, "gated_residual")
        decoded = decoder.forward(binding.cue_ids())
        query = decoded.hidden[:, -1, :]
        retrieved, alpha, _occ = retrieve_memory(
            query,
            isolated,
            temperature=cfg.reader.softmax_temperature,
            address_mode=address_mode,
            eps=cfg.reader.l2_eps,
        )
        stored = isolated.values[binding.slot].to(device=query.device, dtype=query.dtype)
        ident = mix_identity_record(retrieved.reshape(-1), stored)
        dump = address_read_dump(
            query,
            isolated,
            address_mode=address_mode,
            temperature=cfg.reader.softmax_temperature,
            correct_slot=binding.slot,
            eps=cfg.reader.l2_eps,
            predicted_id=int(o1["with_memory_predicted"]),
            target_id=binding.answer_token,
            logprob_target=float(o1["with_memory_logprob"]),
            logprob_pred=float(o1["with_memory_logprob"]),
        )
        rows.append(
            {
                "candidate": address_mode,
                "interface": "gated_residual",
                "binding_id": binding.id,
                "slot": binding.slot,
                "cue_token": binding.cue_token,
                "answer_token": binding.answer_token,
                "n_occupied": len(occupied),
                "occupied_slots": occupied,
                "passed": o1["passed"],
                "with_memory_correct": o1["with_memory_correct"],
                "with_memory_predicted": o1["with_memory_predicted"],
                "without_memory_predicted": o1["without_memory_predicted"],
                "logprob_lift": o1["logprob_lift"],
                "with_memory_logprob": o1["with_memory_logprob"],
                "without_memory_logprob": o1["without_memory_logprob"],
                "force_no_memory_id": o1["force_no_memory_id"],
                "mix_identity": ident,
                "mix_identity_ok": ident["ok"],
                "alpha": [float(x) for x in alpha.reshape(-1).tolist()],
                "read_dump": dump,
            }
        )
    n_pass = sum(1 for r in rows if r["passed"])
    mix_ok = all(bool(r["mix_identity_ok"]) for r in rows)
    passed = n_pass == len(bindings) and mix_ok
    summary = {
        "passed": passed,
        "n_pass": n_pass,
        "n_bindings": len(bindings),
        "mix_identity_all_ok": mix_ok,
        "with_memory_correct": passed,
        "with_memory_predicted": rows[0]["with_memory_predicted"] if rows else None,
        "without_memory_predicted": rows[0]["without_memory_predicted"] if rows else None,
        "logprob_lift": min((float(r["logprob_lift"]) for r in rows), default=0.0),
        "with_memory_logprob": rows[0]["with_memory_logprob"] if rows else 0.0,
        "without_memory_logprob": rows[0]["without_memory_logprob"] if rows else 0.0,
        "force_no_memory_id": rows[0]["force_no_memory_id"] if rows else "",
    }
    return summary, rows


def _o2_telemetry(
    decoder: FrozenDecoder,
    chassis: Any,
    episodic: Any,
    bindings: list[OracleBinding],
    *,
    address_mode: str,
    temperature: float,
    eps: float,
    condition: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for binding in bindings:
        decoded = decoder.forward(binding.cue_ids())
        query = decoded.hidden[:, -1, :]
        probe = probe_binding(chassis, binding)
        dump = address_read_dump(
            query,
            episodic,
            address_mode=address_mode,
            temperature=temperature,
            correct_slot=binding.slot,
            eps=eps,
            predicted_id=probe.predicted_id,
            target_id=binding.answer_token,
            logprob_target=probe.logprob_target,
            logprob_pred=probe.logprob_pred,
        )
        dump["condition"] = condition
        dump["binding_id"] = binding.id
        dump["cue_token"] = binding.cue_token
        dump["answer_token"] = binding.answer_token
        dump["correct"] = int(probe.correct)
        dump["margin"] = probe.margin
        rows.append(dump)
    return rows


def qualify_repair_candidate(
    frozen: FrozenReaderConfig,
    decoder: FrozenDecoder,
    bindings: list[OracleBinding],
    address_mode: str,
) -> dict[str, Any]:
    if address_mode not in REPAIR_ADDRESS_CANDIDATES:
        raise RuntimeError(f"unauthorized repair candidate {address_mode!r}")
    chassis_cfg = repair_chassis_config(frozen.chassis, address_mode)
    spec = frozen.oracle
    intact = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=chassis_cfg.episodic.n_slots,
        value_scale=spec.value_scale,
        key_dim=chassis_cfg.episodic.key_dim,
        value_dim=chassis_cfg.episodic.value_dim,
    )
    donor = donor_answer_shifted(
        decoder,
        bindings,
        n_slots=chassis_cfg.episodic.n_slots,
        value_scale=spec.value_scale,
        key_dim=chassis_cfg.episodic.key_dim,
        value_dim=chassis_cfg.episodic.value_dim,
    )
    permuted = permute_values(intact)
    erased = erase_bank(intact)
    rnd = random_same_shape(intact, seed=spec.seed + 17)

    o1, o1_rows = qualify_true_single_o1(
        frozen.chassis, decoder, intact, bindings, frozen, address_mode
    )
    intact_ch = make_reader_chassis(
        chassis_cfg, decoder, oracle_state_from_e(intact, work_package="F02-R01"), "gated_residual"
    )
    intact_results = evaluate_condition(intact_ch, bindings)
    perm_ch = make_reader_chassis(
        chassis_cfg,
        decoder,
        oracle_state_from_e(permuted, work_package="F02-R01"),
        "gated_residual",
    )
    perm_results = evaluate_condition(perm_ch, bindings)
    erase_ch = make_reader_chassis(
        chassis_cfg, decoder, oracle_state_from_e(erased, work_package="F02-R01"), "gated_residual"
    )
    erase_results = evaluate_condition(erase_ch, bindings)
    rand_ch = make_reader_chassis(
        chassis_cfg, decoder, oracle_state_from_e(rnd, work_package="F02-R01"), "gated_residual"
    )
    rand_results = evaluate_condition(rand_ch, bindings)
    wrong_ch = make_reader_chassis(
        chassis_cfg, decoder, oracle_state_from_e(donor, work_package="F02-R01"), "gated_residual"
    )
    wrong_results = evaluate_condition(wrong_ch, bindings)
    swap_ok, swap_rows = evaluate_slot_swaps(
        chassis_cfg, decoder, intact, donor, bindings, "gated_residual", frozen.thresholds
    )
    for row in swap_rows:
        row["candidate"] = address_mode
        row["interface"] = address_mode
    classification = classify_interface(
        o1=o1,
        intact_results=intact_results,
        permuted_results=perm_results,
        erased_results=erase_results,
        random_results=rand_results,
        wrong_donor_results=wrong_results,
        swap_ok=swap_ok,
        thresholds=frozen.thresholds,
    )
    temp = chassis_cfg.reader.softmax_temperature
    eps = chassis_cfg.reader.l2_eps
    telemetry = {
        "o2_intact": _o2_telemetry(
            decoder,
            intact_ch,
            intact,
            bindings,
            address_mode=address_mode,
            temperature=temp,
            eps=eps,
            condition="o2_intact",
        ),
        "o2_permuted": _o2_telemetry(
            decoder,
            perm_ch,
            permuted,
            bindings,
            address_mode=address_mode,
            temperature=temp,
            eps=eps,
            condition="o2_permuted",
        ),
        "o2_erased": _o2_telemetry(
            decoder,
            erase_ch,
            erased,
            bindings,
            address_mode=address_mode,
            temperature=temp,
            eps=eps,
            condition="o2_erased",
        ),
        "o2_random": _o2_telemetry(
            decoder,
            rand_ch,
            rnd,
            bindings,
            address_mode=address_mode,
            temperature=temp,
            eps=eps,
            condition="o2_random",
        ),
        "o2_wrong_donor": _o2_telemetry(
            decoder,
            wrong_ch,
            donor,
            bindings,
            address_mode=address_mode,
            temperature=temp,
            eps=eps,
            condition="o2_wrong_donor",
        ),
    }
    dominance = key_norm_dominance_summary(telemetry["o2_intact"])
    selectivity_rows: list[dict[str, Any]] = []
    condition_map = {
        "o2_intact": intact_results,
        "o2_permuted": perm_results,
        "o2_erased": erase_results,
        "o2_random": rand_results,
        "o2_wrong_donor": wrong_results,
    }
    for condition, results in condition_map.items():
        for binding, result in zip(bindings, results, strict=True):
            selectivity_rows.append(
                {
                    "interface": address_mode,
                    "candidate": address_mode,
                    "condition": condition,
                    "cue_id": binding.id,
                    "cue_slot": binding.slot,
                    "answer_id": binding.answer_token,
                    "predicted_id": result.predicted_id,
                    "correct": int(result.correct),
                    "logprob_target": result.logprob_target,
                    "logprob_pred": result.logprob_pred,
                    "margin": result.margin,
                }
            )
    for row in o1_rows:
        selectivity_rows.append(
            {
                "interface": address_mode,
                "candidate": address_mode,
                "condition": "o1_true_single_memory",
                "cue_id": row["binding_id"],
                "cue_slot": row["slot"],
                "answer_id": row["answer_token"],
                "predicted_id": row["with_memory_predicted"],
                "correct": int(row["with_memory_correct"]),
                "logprob_target": row["with_memory_logprob"],
                "logprob_pred": row["with_memory_logprob"],
                "margin": row["logprob_lift"],
            }
        )
    return {
        "candidate": address_mode,
        "interface": "gated_residual",
        "classification": classification,
        "o1": o1,
        "o1_rows": o1_rows,
        "intact_accuracy": _accuracy(intact_results),
        "permuted_accuracy": _accuracy(perm_results),
        "erased_accuracy": _accuracy(erase_results),
        "random_accuracy": _accuracy(rand_results),
        "wrong_donor_accuracy": _accuracy(wrong_results),
        "swap_ok": swap_ok,
        "selectivity_rows": selectivity_rows,
        "swap_rows": swap_rows,
        "telemetry": telemetry,
        "key_norm_dominance": dominance,
        "trainable_parameter_count": 0,
        "injection_layer": chassis_cfg.reader.injection_layer,
        "gating": chassis_cfg.reader.gating,
        "address_mode": address_mode,
        "value_scale": spec.value_scale,
        "softmax_temperature": temp,
        "l2_eps": eps,
        "intact_e": intact,
        "intact_predictions": [r.predicted_id for r in intact_results],
        "intact_target_ids": [b.answer_token for b in bindings],
    }


def select_frozen_repair(results: list[dict[str, Any]]) -> str | None:
    passing = {r["candidate"] for r in results if r["classification"] == SELECTIVE_PASS}
    if not passing:
        return None
    for name in FREEZE_PREFERENCE:
        if name in passing:
            return name
    leftover = next(iter(passing))
    return str(leftover)
