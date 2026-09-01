"""G01-D01F2-D01: Qwen3-8B reader / projection injection autopsy.

Development-only causal decomposition of the sealed D01F2 failure
``8B_READER_INTERFACE_NOT_QUALIFIED``. Does not attempt F02 SELECTIVE_PASS,
train E/FEVG, migrate RESA, install schema 0.3, open 61000, evaluate 63000,
freeze C01, implement F12, activate F / learned F07 / P_sep, or repair the
reader.
"""

from __future__ import annotations

import csv
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from pom_resa_full.backbone.frozen_decoder import FrozenDecoder
from pom_resa_full.backbone.projected_reader import (
    ProjectedGatedResidualInterface,
    build_projected_oracle_episodic,
)
from pom_resa_full.backbone.qwen3_8b import (
    build_qwen3_8b,
    pin_payload,
    tokenizer_and_generation_semantics,
)
from pom_resa_full.backbone.read_interfaces import GatedResidualInterface
from pom_resa_full.backbone.static_projection import (
    CANONICAL_E_DIM,
    CANONICAL_N_SLOTS,
    CANONICAL_S_DIM,
    pca_tied_projection,
    svd_last_mlp_tied,
    svd_unembed_ncenter_tied,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import ChassisConfig, ThresholdSpec, load_frozen_reader_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.eval.oracle_payload import (
    OracleBinding,
    load_oracle_bindings,
    oracle_state_from_e,
)
from pom_resa_full.eval.oracle_reader import probe_binding
from pom_resa_full.eval.qwen3_8b_reader_autopsy import (
    ALLOWED_CLASSES,
    ALT_A_ID,
    ALT_B_ID,
    CLASS_C,
    PREREGISTERED_PROJECTION_ALTERNATIVES,
    PREREGISTERED_SCALE_GRID,
    SCALE_CONVENTION,
    SEALED_ENCODE_VALUE_SCALE,
    CorrectSlotBypassProjectedInterface,
    algebra_at_lm_head,
    classify_localization,
    cosine_top1_address_diagnostic,
    flatten_algebra_row,
    key_geometry_report,
    last_mlp_down_proj_weight,
    map_injection_path,
    native_single_slot_bank,
    native_value,
    projected_single_slot_bank,
    reconstruction_metrics,
)
from pom_resa_full.f11_correction import f12_complete_release_freeze_allowed
from pom_resa_full.fixtures.g01 import G01_PROMOTED_OFFSET
from pom_resa_full.fixtures.g01_memorytrap_v3 import MT3_PROMOTED_NAMESPACE_START
from pom_resa_full.g01_d00 import G01_BRANCH, G01_BRANCH_POINT_COMMIT
from pom_resa_full.g01_d01d0 import assert_promoted_61000_untouched
from pom_resa_full.g01_d01f2 import (
    CLASS_C as D01F2_CLASS_C,
)
from pom_resa_full.g01_d01f2 import (
    D01F1_002_EVIDENCE_COMMIT,
    D01F1_002_REPORT_COMMIT,
    FEASIBILITY_BRANCH,
    USER_OBSERVED_CUMULATIVE_USD,
    g01_d01f2_dir,
)
from pom_resa_full.g01_d01f2 import (
    DIR_NAME as D01F2_DIR_NAME,
)
from pom_resa_full.g01_d01f2 import (
    REQUIRED_ARTIFACTS as D01F2_REQUIRED_ARTIFACTS,
)
from pom_resa_full.memory.fevg_v1_3_design import HARD_CEILING_BYTES
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.telemetry.artifact_manifest import (
    file_record,
    sha256_file,
    write_json,
    write_manifest,
)
from pom_resa_full.telemetry.resource_ledger import (
    CHARGED_STATUS_PENDING,
    HARD_STOP_USD,
    ResourceLedger,
    load_provider_quote,
    scientific_spend_entry,
)

WORK_PACKAGE = "G01-D01F2-D01"
DIR_NAME = "G01_D01F2_D01_8B_Reader_Autopsy"
D01F2_EVIDENCE_COMMIT = "edd1cb6719e91a9ac437afc1ebbe9822c3e66090"
D01F2_REPORT_COMMIT = "d54774ef51f9dc18c3aaf9ff33942d72351b71d7"
PROTECTED_D01F2_DIR = D01F2_DIR_NAME

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "registration.json",
    "injection_path.json",
    "native_output_algebra.csv",
    "native_single_memory_o1.csv",
    "projection_reconstruction.csv",
    "scale_response.csv",
    "correct_slot_bypass.csv",
    "key_geometry.json",
    "projection_alternative_diagnostics.json",
    "serving_semantics.json",
    "scientific_localization.json",
    "next_stage_readiness.json",
    "resource_snapshot.json",
    "summary.json",
    "manifest.json",
)


def out_dir(*, root: Path | None = None) -> Path:
    return artifacts_dir(root) / DIR_NAME


def config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "g01" / "qwen3_8b_feasibility.yaml"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), check=True, capture_output=True, text=True
    ).stdout.strip()


def discover_d01f2_report_commit() -> str:
    log = _git(
        "log",
        "--format=%H%x09%s",
        "--reverse",
        f"{D01F2_EVIDENCE_COMMIT}..HEAD",
    )
    for line in log.splitlines():
        sha, sep, subject = line.partition("\t")
        if sep and subject == "docs(G01-D01F2): record Qwen3-8B feasibility":
            if sha != D01F2_REPORT_COMMIT:
                raise InvalidConfigError(
                    f"D01F2 report commit must be {D01F2_REPORT_COMMIT}, discovered {sha}"
                )
            return sha
    raise InvalidConfigError("D01F2 report commit not found above the evidence parent")


def assert_autopsy_provenance() -> dict[str, str]:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != FEASIBILITY_BRANCH:
        raise InvalidConfigError(f"expected {FEASIBILITY_BRANCH}, found {branch}")
    g01_head = _git("rev-parse", G01_BRANCH)
    if g01_head != D01F1_002_REPORT_COMMIT:
        raise InvalidConfigError(
            f"canonical {G01_BRANCH} must remain at {D01F1_002_REPORT_COMMIT}, found {g01_head}"
        )
    evidence = _git("rev-parse", D01F2_EVIDENCE_COMMIT)
    if evidence != D01F2_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F2 evidence commit missing")
    report = discover_d01f2_report_commit()
    parent = _git("rev-parse", f"{report}^")
    if parent != D01F2_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F2 report commit must have evidence parent edd1cb6")
    f1_parent = _git("rev-parse", f"{D01F1_002_REPORT_COMMIT}^")
    if f1_parent != D01F1_002_EVIDENCE_COMMIT:
        raise InvalidConfigError("D01F1-002 evidence parent drifted")
    merge_base = _git("merge-base", G01_BRANCH, "resa-full/integrated-v0.1")
    if merge_base != G01_BRANCH_POINT_COMMIT:
        raise InvalidConfigError("G01 merge-base drifted")
    return {
        "branch": branch,
        "head": _git("rev-parse", "HEAD"),
        "g01_reference_head": g01_head,
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "d01f2_report_commit": report,
        "merge_base": merge_base,
    }


def assert_firewalls() -> None:
    assert_promoted_61000_untouched()
    if G01_PROMOTED_OFFSET != 61000:
        raise InvalidConfigError("promoted offset drifted")
    if MT3_PROMOTED_NAMESPACE_START != 63000:
        raise InvalidConfigError("MT3 promoted namespace drifted")
    if f12_complete_release_freeze_allowed():
        raise InvalidConfigError("F12 complete-release freeze must remain blocked")


def snapshot_d01f2_artifacts() -> dict[str, Any]:
    d01f2 = g01_d01f2_dir()
    classification = json.loads(
        (d01f2 / "scientific_classification.json").read_text(encoding="utf-8")
    )
    primary = classification.get("primary_result")
    if primary != D01F2_CLASS_C:
        raise InvalidConfigError(f"D01F2 primary_result must be {D01F2_CLASS_C}, found {primary!r}")
    files: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for name in D01F2_REQUIRED_ARTIFACTS:
        path = d01f2 / name
        if not path.is_file():
            raise InvalidConfigError(f"missing sealed D01F2 artifact {name}")
        digest = sha256_file(path)
        hashes[name] = digest
        files.append({"name": name, "bytes": path.stat().st_size, "sha256": digest})
    return {
        "primary_result": primary,
        "dir": str(d01f2),
        "files": files,
        "sha256_by_name": hashes,
    }


def verify_d01f2_unchanged(snapshot: dict[str, Any]) -> None:
    current = snapshot_d01f2_artifacts()
    if current["sha256_by_name"] != snapshot["sha256_by_name"]:
        raise InvalidConfigError("D01F2 artifacts mutated during D01F2-D01")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _skipped_csv_reason(reason: str) -> list[dict[str, Any]]:
    return [{"ran": False, "reason": reason}]


def _reader_spec(config: ChassisConfig, *, address_mode: str) -> Any:
    return replace(
        config.reader,
        interface="gated_residual",
        address_mode=address_mode,
        injection_layer=-1,
    )


def _diag_chassis(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    state: Any,
    *,
    key_dim: int,
    value_dim: int,
    n_slots: int,
    memory_interface: Any,
) -> IntegratedChassis:
    flags = replace(
        config.flags,
        enable_E=False,
        enable_Cpsi=False,
        enable_S=False,
        enable_F=False,
        freeze_E_writes=True,
        enable_trust_gate=False,
        enable_context_gate=False,
    )
    episodic = replace(config.episodic, n_slots=n_slots, key_dim=key_dim, value_dim=value_dim)
    reader = _reader_spec(config, address_mode="cosine_top1_v1")
    cfg = replace(
        config,
        reader=reader,
        flags=flags,
        episodic=episodic,
        work_package=WORK_PACKAGE,
    )
    return build_chassis(cfg, decoder=decoder, state=state, memory_interface=memory_interface)


def _o1_pair(
    chassis_mem: IntegratedChassis,
    chassis_none: IntegratedChassis,
    binding: OracleBinding,
    thresholds: ThresholdSpec,
) -> dict[str, Any]:
    chassis_none.apply_intervention("force-no-memory", scope="d01f2-d01")
    with_mem = probe_binding(chassis_mem, binding)
    without = probe_binding(chassis_none, binding)
    lift = with_mem.logprob_target - without.logprob_target
    passed = True
    if thresholds.o1_require_argmax and not with_mem.correct:
        passed = False
    if lift < thresholds.o1_min_logprob_lift:
        passed = False
    return {
        "binding_id": binding.id,
        "slot": binding.slot,
        "cue_token": binding.cue_token,
        "answer_token": binding.answer_token,
        "passed": int(passed),
        "with_memory_correct": int(with_mem.correct),
        "with_memory_predicted": with_mem.predicted_id,
        "without_memory_predicted": without.predicted_id,
        "logprob_lift": lift,
        "with_memory_logprob": with_mem.logprob_target,
        "without_memory_logprob": without.logprob_target,
        "o1_min_logprob_lift": thresholds.o1_min_logprob_lift,
        "o1_require_argmax": int(thresholds.o1_require_argmax),
    }


def _native_o1_row(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    binding: OracleBinding,
    thresholds: ThresholdSpec,
    *,
    value_scale: float,
    n_slots: int,
) -> dict[str, Any]:
    bank = native_single_slot_bank(decoder, binding, n_slots=n_slots, value_scale=value_scale)
    spec = _reader_spec(config, address_mode="cosine_top1_v1")
    interface = GatedResidualInterface(spec)
    mem = _diag_chassis(
        config,
        decoder,
        oracle_state_from_e(bank, work_package=WORK_PACKAGE),
        key_dim=decoder.hidden_dim(),
        value_dim=decoder.hidden_dim(),
        n_slots=n_slots,
        memory_interface=interface,
    )
    none = _diag_chassis(
        config,
        decoder,
        oracle_state_from_e(bank, work_package=WORK_PACKAGE),
        key_dim=decoder.hidden_dim(),
        value_dim=decoder.hidden_dim(),
        n_slots=n_slots,
        memory_interface=GatedResidualInterface(spec),
    )
    row = _o1_pair(mem, none, binding, thresholds)
    row["pathway"] = "native_4096_gated_residual_single_slot"
    row["encode_value_scale"] = value_scale
    row["canonical_state"] = False
    return row


def _projected_o1_row(
    config: ChassisConfig,
    decoder: FrozenDecoder,
    binding: OracleBinding,
    thresholds: ThresholdSpec,
    projection: Any,
    *,
    value_scale: float,
    n_slots: int,
) -> dict[str, Any]:
    bank = projected_single_slot_bank(
        decoder, binding, projection, n_slots=n_slots, value_scale=value_scale
    )
    spec = _reader_spec(config, address_mode="cosine_top1_v1")
    interface = ProjectedGatedResidualInterface(spec, projection)
    mem = _diag_chassis(
        config,
        decoder,
        oracle_state_from_e(bank, work_package=WORK_PACKAGE),
        key_dim=projection.e_dim,
        value_dim=projection.e_dim,
        n_slots=n_slots,
        memory_interface=interface,
    )
    none = _diag_chassis(
        config,
        decoder,
        oracle_state_from_e(bank, work_package=WORK_PACKAGE),
        key_dim=projection.e_dim,
        value_dim=projection.e_dim,
        n_slots=n_slots,
        memory_interface=ProjectedGatedResidualInterface(spec, projection),
    )
    row = _o1_pair(mem, none, binding, thresholds)
    row["pathway"] = "projected_1024_gated_residual_single_slot"
    row["encode_value_scale"] = value_scale
    row["canonical_state"] = False
    return row


def _run_projection_suite(
    *,
    label: str,
    kind: str,
    projection: Any,
    decoder: FrozenDecoder,
    config: ChassisConfig,
    bindings: list[OracleBinding],
    thresholds: ThresholdSpec,
    sealed_scale: float,
    n_slots: int,
) -> dict[str, Any]:
    recon_rows: list[dict[str, Any]] = []
    n_recon_argmax = 0
    for binding in bindings:
        v_native = native_value(decoder, binding.answer_token, scale=sealed_scale)
        metrics = reconstruction_metrics(
            decoder, binding.cue_ids(), binding.answer_token, v_native, projection
        )
        recon_argmax = bool(metrics["recon_argmax_is_target"])
        n_recon_argmax += int(recon_argmax)
        recon_rows.append(
            {
                "binding_id": binding.id,
                "slot": binding.slot,
                "answer_token": binding.answer_token,
                "cosine_native_recon": metrics["cosine_native_recon"],
                "relative_l2": metrics["relative_l2"],
                "dot_W_target_V_native": metrics["dot_W_target_V_native"],
                "dot_W_target_V_recon": metrics["dot_W_target_V_recon"],
                "argmax_h_plus_native": metrics["argmax_h_plus_native"],
                "argmax_h_plus_recon": metrics["argmax_h_plus_recon"],
                "logprob_lift_native": metrics["logprob_lift_native"],
                "logprob_lift_recon": metrics["logprob_lift_recon"],
                "recon_argmax_is_target": int(recon_argmax),
                "competing_top_h_plus_native": metrics["native"]["variants"]["h_plus_V"]["top"],
                "competing_top_h_plus_recon": metrics["recon"]["variants"]["h_plus_V"]["top"],
            }
        )
    o1_rows = [
        _projected_o1_row(
            config,
            decoder,
            binding,
            thresholds,
            projection,
            value_scale=sealed_scale,
            n_slots=n_slots,
        )
        for binding in bindings
    ]
    o1_pass = all(int(r["passed"]) == 1 for r in o1_rows)
    preserved = n_recon_argmax == len(bindings)
    cue_to_slot = {b.cue_token: b.slot for b in bindings}
    intact = build_projected_oracle_episodic(
        decoder,
        bindings,
        projection,
        n_slots=n_slots,
        value_scale=sealed_scale,
        key_dim=projection.e_dim,
        value_dim=projection.e_dim,
    )
    spec = _reader_spec(config, address_mode="cosine_top1_v1")
    bypass_iface = CorrectSlotBypassProjectedInterface(spec, projection, cue_to_slot)
    bypass_rows: list[dict[str, Any]] = []
    for binding in bindings:
        mem = _diag_chassis(
            config,
            decoder,
            oracle_state_from_e(intact, work_package=WORK_PACKAGE),
            key_dim=projection.e_dim,
            value_dim=projection.e_dim,
            n_slots=n_slots,
            memory_interface=bypass_iface,
        )
        none = _diag_chassis(
            config,
            decoder,
            oracle_state_from_e(intact, work_package=WORK_PACKAGE),
            key_dim=projection.e_dim,
            value_dim=projection.e_dim,
            n_slots=n_slots,
            memory_interface=CorrectSlotBypassProjectedInterface(spec, projection, cue_to_slot),
        )
        row = _o1_pair(mem, none, binding, thresholds)
        row["pathway"] = "correct_slot_bypass_projected"
        row["encode_value_scale"] = sealed_scale
        bypass_rows.append(row)
    bypass_pass = all(int(r["passed"]) == 1 for r in bypass_rows)
    return {
        "id": label,
        "kind": kind,
        "uses_f02_labels": False,
        "canonical_e_dim": projection.e_dim,
        "n_parameters": projection.parameter_count(),
        "projection_functionally_preserved": preserved,
        "projection_functionally_destructive": not preserved,
        "true_single_memory_o1_8_of_8": o1_pass,
        "correct_slot_bypass_8_of_8": bypass_pass,
        "n_recon_argmax_target": n_recon_argmax,
        "reconstruction_rows": recon_rows,
        "single_memory_o1": o1_rows,
        "correct_slot_bypass": bypass_rows,
        "not_a_frozen_reader": True,
    }


def next_stage_for(primary: str, earliest: str | None) -> dict[str, Any]:
    if primary == "NATIVE_OUTPUT_DIRECTION_FAILURE":
        action = "stop and return for architecture review"
        later = None
    elif primary == "INJECTION_LOCATION_OR_IMPLEMENTATION_FAILURE":
        action = "later prospective injection-interface repair may be proposed"
        later = "injection-interface repair (not in this run)"
    elif primary == "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE":
        action = "later prospective compact projection repair may be proposed"
        later = "compact projection repair (not in this run)"
    elif primary == "ADDRESSABILITY_FAILURE":
        action = (
            "later prospective addressability repair may be proposed, "
            "analogous in logic to historical 0.6B F02-R01"
        )
        later = "addressability repair (not in this run)"
    elif primary == "MULTIPLE":
        action = "identify the earliest causal dependency and repair serially"
        later = f"serial repair starting at {earliest}"
    else:
        action = "diagnostic inconclusive; do not repair from this package"
        later = None
    return {
        "primary": primary,
        "earliest_causal_dependency": earliest,
        "authorized_action": action,
        "later_prospective_repair": later,
        "implement_repair_in_this_run": False,
        "authorizes_e_training": False,
        "authorizes_f02_selective_pass": False,
        "authorizes_migration": False,
        "authorizes_fevg": False,
        "install_schema_0_3": False,
        "ready_for_next_work_package": False,
    }


def run_g01_d01f2_d01(*, persist_ledger: bool = True) -> dict[str, Any]:
    identity = assert_autopsy_provenance()
    assert_firewalls()
    d01f2_snap = snapshot_d01f2_artifacts()
    out = out_dir()
    if out.name == PROTECTED_D01F2_DIR:
        raise InvalidConfigError("refusing to write into sealed D01F2 directory")
    out.mkdir(parents=True, exist_ok=True)

    frozen = load_frozen_reader_config(config_path())
    bindings = load_oracle_bindings(frozen.oracle)
    if len(bindings) != 8:
        raise InvalidConfigError("oracle fixture must contain 8 bindings")
    thresholds = frozen.thresholds
    n_slots = 8

    registration = {
        "work_package": WORK_PACKAGE,
        "purpose": "causal decomposition of sealed 8B_READER_INTERFACE_NOT_QUALIFIED",
        "does_not_attempt_f02_selective_pass": True,
        "does_not_train_e": True,
        "does_not_train_fevg": True,
        "does_not_migrate": True,
        "does_not_activate_p_sep": True,
        "does_not_install_schema_0_3": True,
        "does_not_open_61000": True,
        "does_not_evaluate_63000": True,
        "does_not_freeze_c01": True,
        "does_not_implement_f12": True,
        "does_not_activate_f": True,
        "does_not_repair_reader": True,
        "branch": identity,
        "d01f2_primary_result": d01f2_snap["primary_result"],
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "d01f2_report_commit": identity["d01f2_report_commit"],
        "preserved_d01f2_artifacts": d01f2_snap,
        "canonical_topology": {
            "E_slots": CANONICAL_N_SLOTS,
            "E_kv_dim": CANONICAL_E_DIM,
            "S_dim": CANONICAL_S_DIM,
            "F": 0,
            "R_state": 0,
            "hard_ceiling_bytes": HARD_CEILING_BYTES,
            "native_4096_diagnostic_is_not_inherited_e": True,
        },
        "sealed_encode_value_scale": SEALED_ENCODE_VALUE_SCALE,
        "scale_grid": list(PREREGISTERED_SCALE_GRID),
        "scale_convention": SCALE_CONVENTION,
        "projection_alternatives_preregistered": list(PREREGISTERED_PROJECTION_ALTERNATIVES),
        "allowed_classes": list(ALLOWED_CLASSES),
        "classification_order": [
            "NATIVE_OUTPUT_DIRECTION_FAILURE",
            "INJECTION_LOCATION_OR_IMPLEMENTATION_FAILURE",
            "PCA_PROJECTION_FUNCTIONALLY_DESTRUCTIVE",
            "ADDRESSABILITY_FAILURE",
            "MULTIPLE",
            "DIAGNOSTIC_INCONCLUSIVE",
        ],
        "o1_require_argmax": thresholds.o1_require_argmax,
        "o1_min_logprob_lift": thresholds.o1_min_logprob_lift,
        "existing_pca": {
            "kind": "pca_unembed_tied",
            "seed": 0,
            "sample_rows": 8192,
            "center": True,
        },
    }
    write_json(out / "registration.json", registration)

    t0 = time.perf_counter()
    decoder = build_qwen3_8b(frozen.chassis.backbone)
    decoder.module.eval()
    decoder.assert_still_frozen()
    counts = decoder.parameter_counts()
    if counts["trainable"] != 0:
        raise InvalidConfigError("8B backbone not frozen")
    pin = pin_payload()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    path_map = map_injection_path(decoder, bindings[0].cue_ids())
    write_json(out / "injection_path.json", path_map)

    algebra_rows: list[dict[str, Any]] = []
    native_valid_flags: list[bool] = []
    for binding in bindings:
        v_native = native_value(decoder, binding.answer_token, scale=SEALED_ENCODE_VALUE_SCALE)
        alg = algebra_at_lm_head(decoder, binding.cue_ids(), binding.answer_token, v_native)
        native_valid_flags.append(bool(alg["direction_valid_for_binding"]))
        algebra_rows.append(
            flatten_algebra_row(
                binding, alg, pathway="native_4096", scale=SEALED_ENCODE_VALUE_SCALE
            )
        )
    native_direction_valid = all(native_valid_flags)
    _write_csv(out / "native_output_algebra.csv", algebra_rows)

    native_o1_rows: list[dict[str, Any]] = []
    native_o1_pass: bool | None = None
    if native_direction_valid:
        for binding in bindings:
            native_o1_rows.append(
                _native_o1_row(
                    frozen.chassis,
                    decoder,
                    binding,
                    thresholds,
                    value_scale=SEALED_ENCODE_VALUE_SCALE,
                    n_slots=n_slots,
                )
            )
        native_o1_pass = all(int(r["passed"]) == 1 for r in native_o1_rows)
        _write_csv(out / "native_single_memory_o1.csv", native_o1_rows)
    else:
        native_o1_pass = None
        _write_csv(
            out / "native_single_memory_o1.csv",
            _skipped_csv_reason("NATIVE_OUTPUT_DIRECTION_FAILURE"),
        )

    unembed = decoder.unembedding_weight()
    pca = pca_tied_projection(unembed, e_dim=CANONICAL_E_DIM, seed=0, sample_rows=8192)

    projection_preserved: bool | None = None
    recon_o1_any_scale: bool | None = None
    recon_rows: list[dict[str, Any]] = []
    scale_rows: list[dict[str, Any]] = []
    bypass_rows: list[dict[str, Any]] = []
    bypass_pass: bool | None = None
    address_pass: bool | None = None
    address_payload: dict[str, Any] | None = None
    alt_payload: dict[str, Any] = {"ran": False, "reason": "pca_not_established_destructive"}
    working_bypass_scale: float | None = None

    if native_o1_pass is True:
        n_recon_ok = 0
        for binding in bindings:
            v_native = native_value(decoder, binding.answer_token, scale=SEALED_ENCODE_VALUE_SCALE)
            metrics = reconstruction_metrics(
                decoder, binding.cue_ids(), binding.answer_token, v_native, pca
            )
            ok = bool(metrics["recon_argmax_is_target"])
            n_recon_ok += int(ok)
            recon_rows.append(
                {
                    "binding_id": binding.id,
                    "slot": binding.slot,
                    "cue_token": binding.cue_token,
                    "answer_token": binding.answer_token,
                    "encode_value_scale": SEALED_ENCODE_VALUE_SCALE,
                    "cosine_native_recon": metrics["cosine_native_recon"],
                    "relative_l2": metrics["relative_l2"],
                    "dot_W_target_V_native": metrics["dot_W_target_V_native"],
                    "dot_W_target_V_recon": metrics["dot_W_target_V_recon"],
                    "argmax_h_plus_native": metrics["argmax_h_plus_native"],
                    "argmax_h_plus_recon": metrics["argmax_h_plus_recon"],
                    "target_logprob_lift_native": metrics["logprob_lift_native"],
                    "target_logprob_lift_recon": metrics["logprob_lift_recon"],
                    "recon_argmax_is_target": int(ok),
                    "native_argmax_is_target": int(metrics["native_argmax_is_target"]),
                    "competing_top_native": json.dumps(
                        metrics["native"]["variants"]["h_plus_V"]["top"]
                    ),
                    "competing_top_recon": json.dumps(
                        metrics["recon"]["variants"]["h_plus_V"]["top"]
                    ),
                }
            )
        projection_preserved = n_recon_ok == len(bindings)
        _write_csv(out / "projection_reconstruction.csv", recon_rows)

        recon_o1_hits: list[float] = []
        for scale in PREREGISTERED_SCALE_GRID:
            for binding in bindings:
                v_n = native_value(decoder, binding.answer_token, scale=scale)
                z = pca.project_down(v_n)
                v_r = pca.project_up(z)
                native_alg = algebra_at_lm_head(
                    decoder, binding.cue_ids(), binding.answer_token, v_n
                )
                recon_alg = algebra_at_lm_head(
                    decoder, binding.cue_ids(), binding.answer_token, v_r
                )
                scale_rows.append(
                    flatten_algebra_row(binding, native_alg, pathway="native_4096", scale=scale)
                )
                scale_rows.append(
                    flatten_algebra_row(
                        binding, recon_alg, pathway="pca_reconstructed_4096", scale=scale
                    )
                )
            recon_o1 = [
                _projected_o1_row(
                    frozen.chassis,
                    decoder,
                    binding,
                    thresholds,
                    pca,
                    value_scale=scale,
                    n_slots=n_slots,
                )
                for binding in bindings
            ]
            if all(int(r["passed"]) == 1 for r in recon_o1):
                recon_o1_hits.append(scale)
            for row in recon_o1:
                row["grid_task"] = "scale_response_projected_single_slot_o1"
                scale_rows.append(row)
        recon_o1_any_scale = bool(recon_o1_hits)
        working_bypass_scale = (
            SEALED_ENCODE_VALUE_SCALE
            if SEALED_ENCODE_VALUE_SCALE in recon_o1_hits
            else (recon_o1_hits[0] if recon_o1_hits else None)
        )
        _write_csv(out / "scale_response.csv", scale_rows)

        if working_bypass_scale is not None:
            cue_to_slot = {b.cue_token: b.slot for b in bindings}
            intact = build_projected_oracle_episodic(
                decoder,
                bindings,
                pca,
                n_slots=n_slots,
                value_scale=working_bypass_scale,
                key_dim=CANONICAL_E_DIM,
                value_dim=CANONICAL_E_DIM,
            )
            spec = _reader_spec(frozen.chassis, address_mode="cosine_top1_v1")
            bypass_iface = CorrectSlotBypassProjectedInterface(spec, pca, cue_to_slot)
            for binding in bindings:
                mem = _diag_chassis(
                    frozen.chassis,
                    decoder,
                    oracle_state_from_e(intact, work_package=WORK_PACKAGE),
                    key_dim=CANONICAL_E_DIM,
                    value_dim=CANONICAL_E_DIM,
                    n_slots=n_slots,
                    memory_interface=bypass_iface,
                )
                none = _diag_chassis(
                    frozen.chassis,
                    decoder,
                    oracle_state_from_e(intact, work_package=WORK_PACKAGE),
                    key_dim=CANONICAL_E_DIM,
                    value_dim=CANONICAL_E_DIM,
                    n_slots=n_slots,
                    memory_interface=CorrectSlotBypassProjectedInterface(spec, pca, cue_to_slot),
                )
                row = _o1_pair(mem, none, binding, thresholds)
                row["pathway"] = "correct_slot_bypass_pca"
                row["encode_value_scale"] = working_bypass_scale
                row["not_a_reader_candidate"] = True
                bypass_rows.append(row)
            bypass_pass = all(int(r["passed"]) == 1 for r in bypass_rows)
            _write_csv(out / "correct_slot_bypass.csv", bypass_rows)
            if bypass_pass:
                address_payload = cosine_top1_address_diagnostic(decoder, bindings, pca, intact)
                address_pass = bool(address_payload["all_correct"])
        else:
            bypass_pass = None
            _write_csv(
                out / "correct_slot_bypass.csv",
                _skipped_csv_reason("reconstructed_projected_value_did_not_pass_single_memory_o1"),
            )
    else:
        reason = (
            "NATIVE_OUTPUT_DIRECTION_FAILURE"
            if not native_direction_valid
            else "INJECTION_LOCATION_OR_IMPLEMENTATION_FAILURE"
        )
        _write_csv(out / "projection_reconstruction.csv", _skipped_csv_reason(reason))
        _write_csv(out / "scale_response.csv", _skipped_csv_reason(reason))
        _write_csv(out / "correct_slot_bypass.csv", _skipped_csv_reason(reason))

    geometry = key_geometry_report(decoder, bindings, pca)
    geometry["cosine_top1_v1_address_diagnostic"] = (
        address_payload
        if address_payload is not None
        else {
            "ran": False,
            "reason": "correct_slot_bypass_did_not_pass",
            "p_sep_enabled": False,
        }
    )
    write_json(out / "key_geometry.json", geometry)

    if projection_preserved is False:
        torch.manual_seed(1)
        alt_a = svd_unembed_ncenter_tied(unembed, e_dim=CANONICAL_E_DIM, niter=4)
        alt_b = svd_last_mlp_tied(
            last_mlp_down_proj_weight(decoder),
            hidden_dim=decoder.hidden_dim(),
            e_dim=CANONICAL_E_DIM,
            niter=4,
        )
        alt_payload = {
            "ran": True,
            "reason": CLASS_C,
            "uses_f02_labels": False,
            "not_a_frozen_reader": True,
            "full_o2_selective_pass_not_run": True,
            "alternatives": [
                _run_projection_suite(
                    label=ALT_A_ID,
                    kind="svd_unembed_ncenter_tied",
                    projection=alt_a,
                    decoder=decoder,
                    config=frozen.chassis,
                    bindings=bindings,
                    thresholds=thresholds,
                    sealed_scale=SEALED_ENCODE_VALUE_SCALE,
                    n_slots=n_slots,
                ),
                _run_projection_suite(
                    label=ALT_B_ID,
                    kind="svd_last_mlp_down_proj_tied",
                    projection=alt_b,
                    decoder=decoder,
                    config=frozen.chassis,
                    bindings=bindings,
                    thresholds=thresholds,
                    sealed_scale=SEALED_ENCODE_VALUE_SCALE,
                    n_slots=n_slots,
                ),
            ],
        }
    write_json(out / "projection_alternative_diagnostics.json", alt_payload)

    serving = tokenizer_and_generation_semantics()
    serving["task_9_separation"] = {
        "remote_qwen_qwen3_8b_memorytrap_capability_already_established": True,
        "local_raw_logit_f02_tests_separate_memory_interface_capability": True,
        "did_not_rerun_public_memorytrap": True,
        "serving_parity_may_remain_unresolved": True,
        "local_revision": pin["revision"],
        "chat_template_present": serving["chat_template_present"],
        "enable_thinking_default_in_chat_template": serving["enable_thinking_in_chat_template"],
        "generation_config": serving["generation_config_pin"],
        "scientific_path": serving["scientific_resa_path"],
        "status": "LOCAL_8B_SERVING_SEMANTICS_UNRESOLVED",
    }
    write_json(out / "serving_semantics.json", serving)

    localization = classify_localization(
        native_direction_valid=native_direction_valid,
        native_o1_pass=native_o1_pass,
        projection_preserved=projection_preserved,
        recon_o1_any_scale=recon_o1_any_scale,
        bypass_pass=bypass_pass,
        address_pass=address_pass,
    )
    if localization["selective_pass_claimed"]:
        raise InvalidConfigError("this package cannot claim SELECTIVE_PASS")
    hours = (time.perf_counter() - t0) / 3600.0
    peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0

    scientific = {
        "work_package": WORK_PACKAGE,
        "allowed_classes": list(ALLOWED_CLASSES),
        "primary": localization["primary"],
        "earliest_causal_dependency": localization["earliest_causal_dependency"],
        "hits": localization["hits"],
        "native_output_direction_valid": native_direction_valid,
        "native_single_memory_o1_8_of_8": native_o1_pass,
        "pca_projection_functionally_preserved": projection_preserved,
        "reconstructed_single_memory_o1_any_preregistered_scale": recon_o1_any_scale,
        "correct_slot_bypass_8_of_8": bypass_pass,
        "cosine_top1_address_8_of_8": address_pass,
        "working_bypass_scale": working_bypass_scale,
        "authorizes_e_training": False,
        "selective_pass_claimed": False,
        "does_not_migrate": True,
        "does_not_train_fevg": True,
        "does_not_repair_reader": True,
        "native_4096_not_inherited_e": True,
        "schema_0_3_installed": False,
        "p_sep_enabled": False,
        "opened_61000": False,
        "evaluated_63000": False,
        "d01f2_primary_result": D01F2_CLASS_C,
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "d01f2_report_commit": identity["d01f2_report_commit"],
    }
    write_json(out / "scientific_localization.json", scientific)
    write_json(
        out / "next_stage_readiness.json",
        next_stage_for(localization["primary"], localization["earliest_causal_dependency"]),
    )

    resource = {
        "accelerator_hours": hours,
        "charged_usd_status": CHARGED_STATUS_PENDING,
        "charged_usd_not_estimated": True,
        "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
        "prior_8_12_reconciliation_already_recorded": True,
        "new_accounting_reconciliation": False,
        "openrouter_required": False,
        "peak_vram_bytes": peak_vram,
        "gpu_name": gpu_name,
        "hard_stop_usd": HARD_STOP_USD,
        "remaining_authorization_usd": HARD_STOP_USD - USER_OBSERVED_CUMULATIVE_USD,
        "backbone_frozen_count": counts["frozen"],
        "backbone_trainable_count": counts["trainable"],
    }
    write_json(out / "resource_snapshot.json", resource)

    summary = {
        "work_package": WORK_PACKAGE,
        "primary": localization["primary"],
        "earliest_causal_dependency": localization["earliest_causal_dependency"],
        "native_output_direction_valid": native_direction_valid,
        "native_o1_pass": native_o1_pass,
        "pca_preserved": projection_preserved,
        "bypass_pass": bypass_pass,
        "address_pass": address_pass,
        "selective_pass_claimed": False,
        "trained_e": False,
        "trained_fevg": False,
        "migrated": False,
        "repaired_reader": False,
        "schema_0_3_installed": False,
        "opened_61000": False,
        "evaluated_63000": False,
        "f12_implemented": False,
        "p_sep": False,
        "enable_F": False,
        "accelerator_hours": hours,
        "user_observed_cumulative_usd": USER_OBSERVED_CUMULATIVE_USD,
        "d01f2_report_commit": identity["d01f2_report_commit"],
        "d01f2_evidence_commit": D01F2_EVIDENCE_COMMIT,
        "injection_relative_to_final_rmsnorm": path_map["projected_reader_injection"][
            "relative_to_final_rmsnorm"
        ],
    }
    write_json(out / "summary.json", summary)

    records = [file_record(out / name, git_tracked=True) for name in REQUIRED_ARTIFACTS[:-1]]
    write_manifest(
        out / "manifest.json",
        records,
        work_package=WORK_PACKAGE,
        status=localization["primary"],
        trained_fevg=False,
        selective_pass_claimed=False,
    )
    verify_d01f2_unchanged(d01f2_snap)
    decoder.assert_still_frozen()
    if persist_ledger:
        quote = load_provider_quote()
        ledger = ResourceLedger()
        ledger.record(
            scientific_spend_entry(
                quote,
                work_package=WORK_PACKAGE,
                description="G01-D01F2-D01 local Qwen3-8B reader autopsy; USD not estimated",
                accelerator_hours=hours,
                peak_vram_bytes=peak_vram,
                charged_usd=0.0,
                charged_usd_status=CHARGED_STATUS_PENDING,
            )
        )
    return {"summary": summary, "out_dir": str(out), "localization": scientific}


def main() -> int:
    payload = run_g01_d01f2_d01()
    print(json.dumps({"ok": True, "primary": payload["summary"]["primary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
