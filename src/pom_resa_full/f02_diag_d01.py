"""F02-D01 runner: Qwen injection autopsy. Does not change F02 classification."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.freeze import assert_backbone_frozen, count_parameters
from pom_resa_full.backbone.frozen_decoder import FrozenDecoder, build_decoder
from pom_resa_full.config import load_frozen_reader_config
from pom_resa_full.eval.injection_diagnosis import (
    PRINTABLE_NONCE_STRINGS,
    PROTECTED_ARTIFACT_DIRS,
    SEALED_F02_VALUE_SCALE,
    SEALED_VALUE_SCALE_GRID,
    algebra_canary,
    audit_token_ids,
    injection_path_map,
    printable_nonce_lengths,
)
from pom_resa_full.eval.oracle_payload import (
    build_oracle_episodic,
    encode_key,
    encode_value,
    load_oracle_bindings,
    oracle_state_from_e,
)
from pom_resa_full.eval.oracle_reader import evaluate_o1
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.schema import EpisodicState
from pom_resa_full.telemetry.artifact_manifest import write_json


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.name in PROTECTED_ARTIFACT_DIRS:
        raise RuntimeError(f"D01 must not overwrite {out_dir}")


def _mps_float32_supported() -> tuple[bool, str]:
    if not torch.backends.mps.is_available():
        return False, "mps_unavailable"
    try:
        sample = torch.ones(4, device="mps", dtype=torch.float32)
        out = sample * 2.0
        torch.mps.synchronize()
        if out.dtype != torch.float32:
            return False, "mps_float32_dtype_changed"
        if float(out.sum().item()) != 8.0:
            return False, "mps_float32_numeric_mismatch"
        return True, "ok"
    except Exception as exc:  # noqa: BLE001 — fail closed, no CPU fallback
        return False, f"mps_float32_unsupported:{type(exc).__name__}"


def _o1_record(o1: dict[str, Any]) -> dict[str, Any]:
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


def _bank_at_scale(
    decoder: FrozenDecoder,
    *,
    n_slots: int,
    key_dim: int,
    value_dim: int,
    keys: list[torch.Tensor],
    unit_values: list[torch.Tensor],
    scale: float,
) -> EpisodicState:
    keys_t = torch.zeros(n_slots, key_dim)
    values = torch.zeros(n_slots, value_dim)
    occupancy = torch.ones(n_slots)
    strength = torch.ones(n_slots)
    for slot, (key, unit) in enumerate(zip(keys, unit_values, strict=True)):
        keys_t[slot] = key
        values[slot] = scale * unit
    return EpisodicState(keys=keys_t, values=values, occupancy=occupancy, strength=strength)


def run_d01(*, config_path: Path, out_dir: Path) -> dict[str, Any]:
    _refuse_overwrite(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frozen = load_frozen_reader_config(config_path)
    if frozen.chassis.backbone.kind != "qwen3":
        raise RuntimeError("D01 requires the Qwen3-0.6B frozen-reader config")
    bindings = load_oracle_bindings(frozen.oracle)
    binding0 = bindings[0]
    decoder = build_decoder(frozen.chassis.backbone)
    assert_backbone_frozen(decoder.module)
    counts = count_parameters(decoder.module)
    decoded0 = decoder.forward(binding0.cue_ids())
    path_map = injection_path_map(
        hidden_shape=list(decoded0.hidden.shape),
        hidden_dtype=str(decoded0.hidden.dtype).replace("torch.", ""),
    )
    path_map["use_cache"] = False
    path_map["past_key_values"] = None
    path_map["frozen_trainable"] = counts

    algebra = algebra_canary(
        decoder,
        binding0.cue_ids(),
        binding0.answer_token,
        value_scale=SEALED_F02_VALUE_SCALE,
    )

    keys = [encode_key(decoder, b.cue_ids()) for b in bindings]
    unit_values = [encode_value(decoder, b.answer_token, value_scale=1.0) for b in bindings]
    scale_rows: list[dict[str, Any]] = []
    for scale in SEALED_VALUE_SCALE_GRID:
        bank = _bank_at_scale(
            decoder,
            n_slots=frozen.chassis.episodic.n_slots,
            key_dim=frozen.chassis.episodic.key_dim,
            value_dim=frozen.chassis.episodic.value_dim,
            keys=keys,
            unit_values=unit_values,
            scale=scale,
        )
        o1 = evaluate_o1(
            frozen.chassis,
            decoder,
            bank,
            binding0,
            frozen.thresholds,
            "gated_residual",
        )
        algebra_scale = algebra_canary(
            decoder,
            binding0.cue_ids(),
            binding0.answer_token,
            value_scale=scale,
        )
        plus = algebra_scale["variants"]["h_plus_V"]
        scale_rows.append(
            {
                "value_scale": scale,
                "is_sealed_f02_scale": scale == SEALED_F02_VALUE_SCALE,
                "o1": _o1_record(o1),
                "algebra_target_logit_delta": algebra_scale["target_logit_delta_h_plus_V"],
                "algebra_target_logprob_h": algebra_scale["variants"]["h"]["target_logprob"],
                "algebra_target_logprob_h_plus_V": plus["target_logprob"],
                "algebra_argmax_h_plus_V": plus["argmax"],
                "hidden_l2_h_plus_V": plus["hidden_norms"]["l2"],
                "hidden_rms_h_plus_V": plus["hidden_norms"]["rms"],
                "max_abs_logit_h_plus_V": plus["max_abs_logit"],
                "finite": plus["finite"],
                "has_nan": plus["has_nan"],
                "has_inf": plus["has_inf"],
                "saturated": plus["saturated"],
            }
        )

    intact = build_oracle_episodic(
        decoder,
        bindings,
        n_slots=frozen.chassis.episodic.n_slots,
        value_scale=SEALED_F02_VALUE_SCALE,
        key_dim=frozen.chassis.episodic.key_dim,
        value_dim=frozen.chassis.episodic.value_dim,
    )
    precision: list[dict[str, Any]] = []
    specs = [
        ("mps", "float16", True),
        ("cpu", "float32", True),
        ("mps", "float32", False),
    ]
    mps32_ok, mps32_reason = _mps_float32_supported()
    for device, dtype, required in specs:
        if device == "mps" and dtype == "float32":
            if not mps32_ok:
                precision.append(
                    {
                        "device": device,
                        "dtype": dtype,
                        "status": "SKIP_FAIL_CLOSED",
                        "reason": mps32_reason,
                        "cpu_fallback": False,
                    }
                )
                continue
        spec = replace(frozen.chassis.backbone, device=device, dtype=dtype)
        if device == "cpu":
            arm_decoder = build_decoder(spec)
        elif device == decoder.device and dtype == frozen.chassis.backbone.dtype:
            arm_decoder = decoder
        else:
            arm_decoder = build_decoder(spec)
        arm_bank = build_oracle_episodic(
            arm_decoder,
            bindings,
            n_slots=frozen.chassis.episodic.n_slots,
            value_scale=SEALED_F02_VALUE_SCALE,
            key_dim=frozen.chassis.episodic.key_dim,
            value_dim=frozen.chassis.episodic.value_dim,
        )
        arm_cfg = replace(frozen.chassis, backbone=spec)
        o1 = evaluate_o1(
            arm_cfg, arm_decoder, arm_bank, binding0, frozen.thresholds, "gated_residual"
        )
        precision.append(
            {
                "device": device,
                "dtype": dtype,
                "status": "RAN",
                "required": required,
                "cpu_fallback": False,
                "o1": _o1_record(o1),
                "parameter_counts": count_parameters(arm_decoder.module),
            }
        )
        if arm_decoder is not decoder:
            del arm_decoder
            if device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        frozen.chassis.backbone.model_id,
        revision=frozen.chassis.backbone.revision,
    )
    special = {
        "all_special_ids": [int(i) for i in tokenizer.all_special_ids],
        "all_special_tokens": [str(t) for t in tokenizer.all_special_tokens],
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token_id": tokenizer.unk_token_id,
    }
    tokenizer_audit = {
        "cues": audit_token_ids(tokenizer, list(range(8, 16))),
        "answers": audit_token_ids(tokenizer, list(range(24, 32))),
        "special": special,
        "printable_nonces": printable_nonce_lengths(tokenizer),
        "printable_nonce_strings_sealed": list(PRINTABLE_NONCE_STRINGS),
    }

    from pom_resa_full.eval.oracle_reader import make_reader_chassis

    chassis = make_reader_chassis(
        frozen.chassis, decoder, oracle_state_from_e(intact), "gated_residual"
    )
    hidden_carriers = chassis.hidden_carrier_scan()
    sanitation = chassis.step(binding0.cue_ids()).sanitation.ok
    invariants = {
        "backbone_frozen": counts["trainable"] == 0,
        "trainable": counts["trainable"],
        "frozen": counts["frozen"],
        "use_cache": False,
        "past_key_values": None,
        "hidden_carriers": hidden_carriers,
        "sanitation_ok": sanitation,
        "p_sep_enabled": frozen.chassis.reader.p_sep_enabled,
        "enable_E": frozen.chassis.flags.enable_E,
        "enable_S": frozen.chassis.flags.enable_S,
        "enable_F": frozen.chassis.flags.enable_F,
        "enable_Cpsi": frozen.chassis.flags.enable_Cpsi,
        "confirmatory_not_opened": True,
        "engineering_holdout_not_opened": True,
        "f02_qwen_fail_not_overwritten": True,
    }

    summary = {
        "work_package": "F02",
        "diagnostic": "D01",
        "does_not_change_f02_status": True,
        "f02_qwen_status": "FAIL",
        "selective_pass_claimed": False,
        "p_sep_enabled": False,
        "writer_trained": False,
        "device": frozen.chassis.backbone.device,
        "dtype": frozen.chassis.backbone.dtype,
        "model": frozen.chassis.backbone.model_id,
        "revision": frozen.chassis.backbone.revision,
        "sealed_value_scale_grid": list(SEALED_VALUE_SCALE_GRID),
        "path_map": path_map,
        "algebra": algebra,
        "scale_response": scale_rows,
        "precision": precision,
        "tokenizer_audit": tokenizer_audit,
        "invariants": invariants,
        "wall_time_s": time.perf_counter() - t0,
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "injection_path.json", path_map)
    write_json(out_dir / "algebra_canary.json", algebra)
    write_json(
        out_dir / "scale_response.json",
        {"grid": list(SEALED_VALUE_SCALE_GRID), "rows": scale_rows},
    )
    write_json(out_dir / "precision.json", precision)
    write_json(out_dir / "tokenizer_audit.json", tokenizer_audit)
    write_json(out_dir / "invariants.json", invariants)
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="resa-full-f02-d01")
    parser.add_argument(
        "--config",
        default=str(repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b.yaml"),
    )
    parser.add_argument(
        "--out",
        default=str(artifacts_dir() / "F02_diag_qwen_injection_001"),
    )
    args = parser.parse_args(argv)
    summary = run_d01(config_path=Path(args.config), out_dir=Path(args.out))
    json.dump(
        {
            "ok": True,
            "diagnostic": "D01",
            "f02_status_unchanged": "FAIL",
            "selective_pass_claimed": False,
            "wall_time_s": summary["wall_time_s"],
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    return 0
