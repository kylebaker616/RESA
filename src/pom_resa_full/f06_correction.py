"""F06 external-review correction: fallback always-use-E handoff, blocker, billing.

Does not retrain R, rerun MemoryTrap-v1, or implement P-F07.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from pom_resa_full.backbone.frozen_decoder import (
    QWEN3_PIN_MODEL_ID,
    QWEN3_PIN_REVISION,
    build_decoder,
)
from pom_resa_full.chassis import IntegratedChassis, build_chassis
from pom_resa_full.config import load_f06_fallback_config, load_phase_c_config, load_phase_e_config
from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.f03_correction import ROUTER_WEIGHTS_NAME
from pom_resa_full.f03_runner import _oracle_canary, _peak_alloc_bytes
from pom_resa_full.f04_correction import CPSI_WEIGHTS_NAME
from pom_resa_full.f04_runner import _f03_basic_binding_regression
from pom_resa_full.f05_correction import (
    GDN2_WEIGHTS_NAME,
    QUERY_BIAS_WEIGHTS_NAME,
    READOUT_WEIGHTS_NAME,
    f05_handoff_checkpoint_dir,
    load_split_s_modules,
)
from pom_resa_full.memory.consolidator import LearnedBoundaryConsolidator
from pom_resa_full.memory.context_state import GDN2ContextState
from pom_resa_full.memory.governance import AlwaysUseEGovernance, StatelessTrustGovernance
from pom_resa_full.memory.sparse_router import IndependentScoreTopKRouter
from pom_resa_full.paths import artifacts_dir, repo_root
from pom_resa_full.state.census import census_state
from pom_resa_full.state.hashing import hash_state, hash_tensor, hash_tensor_map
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

F06_IMPL_COMMIT = "7262d75b1fd236f5a21bb92946c62563e62d2b77"
F06_REPORT_COMMIT = "6348ee88167650656bb2976bb9fa083c0a857aab"
F05_REVIEW_CUMULATIVE_USD = 5.79
F06_REVIEW_DELTA_USD = 1.06
F06_REVIEW_CUMULATIVE_USD = 6.85
CHECKPOINT_NAME = "F06_fallback_E_Cpsi_S_v1"
R_WEIGHTS_NAME = "r_stateless.safetensors"
F06_REPORT_SHA256 = "b33246d91167361af933e83285a8d5e2c90aa51e23e14931daf87b030a8816a1"
F05_HANDOFF_STATE_HASH = "3cd9df4fe558998871468283b486303bf5d26e2f2f5ae72b694e4b720ff80224"
F05_S_HASH = "a81ac3dceea874ac2413ddab9a1ae05d241949f11924af7aae51b1fa342e3adc"
F05_CHECKPOINT_MANIFEST_SHA256 = "126018b133ed32a86a2f46edb5acc760c197140e297796809a57612582b5d4ef"
F06_SCIENTIFIC_MANIFEST_SHA256 = "6764925be976019fdddecff33ec408f16ff5b2318e11850653a2b00b80b09111"
F06_FAILED_R_WEIGHTS_SHA256 = "a0f5bcfaf5e46509b9f0b695e6cbe2d163f053194be97a35bac582fa04ee9f39"

STATIC_MODULE_NAMES = (
    ROUTER_WEIGHTS_NAME,
    CPSI_WEIGHTS_NAME,
    GDN2_WEIGHTS_NAME,
    READOUT_WEIGHTS_NAME,
    QUERY_BIAS_WEIGHTS_NAME,
)

HISTORICAL_F06_SHA256 = {
    "configs/resa_full/phase_governance.yaml": (
        "a1e27ef0e40a0c8d62046218a05db9e2a88b6fa3adedc44da9695b1a41045a78"
    ),
    "artifacts/resa_full/F06/memory_trap.csv": (
        "f572e55bffdbd45577cff9b3609004e60d5adb135972c33387b267e6b7549fbb"
    ),
    "artifacts/resa_full/F06/gating_ablations.csv": (
        "34129768ad1687be2cd589d966c7a173eb9bf802f068b85bc916b673ccf8015c"
    ),
    "artifacts/resa_full/F06/null_calibration.json": (
        "bdc367166dbf73ae2e1f0d83954976c73debbfe19b452685a2115321a2bc690e"
    ),
    "artifacts/resa_full/F06/training_curves.json": (
        "7f33c36160ecda92ce4f66e9636c27d4b505646a2cf697ef23d740678d86dc77"
    ),
    "artifacts/resa_full/F06/summary.json": (
        "d7dea5406bcf91d503bdc439d9c34c1038f64cee203959bbc7965641413aa74b"
    ),
    "artifacts/resa_full/F06/manifest.json": F06_SCIENTIFIC_MANIFEST_SHA256,
    "artifacts/resa_full/F06/quality_gates.txt": (
        "272c345c2d3f595ec2e2770a4454b1de59d6e9e8b06c42e4f53933a8e2491bc1"
    ),
    "artifacts/resa_full/F06/command_log.json": (
        "6fc302bc0614a1e307d48b772b07942c0f0443e5a0e7021959c4afece44ff879"
    ),
    "artifacts/resa_full/checkpoints/F06_R_v1/metadata.json": (
        "984d43e9eee1bdb4a5f5c863679d08d6489da0b562036c5a1878a3b2e4d3d8c0"
    ),
}

F06_R_V1_SHA256 = {
    "artifacts/resa_full/checkpoints/F06_R_v1/metadata.json": (
        "984d43e9eee1bdb4a5f5c863679d08d6489da0b562036c5a1878a3b2e4d3d8c0"
    ),
}


def correction_dir() -> Path:
    return artifacts_dir() / "F06_external_review_correction_001"


def fallback_checkpoint_dir() -> Path:
    return artifacts_dir() / "checkpoints" / CHECKPOINT_NAME


def fallback_config_path() -> Path:
    return repo_root() / "configs" / "resa_full" / "f06_fallback_handoff.yaml"


def verify_paths(mapping: dict[str, str], *, root: Path | None = None) -> dict[str, str]:
    repo = root or repo_root()
    observed: dict[str, str] = {}
    for rel, expected in mapping.items():
        path = repo / rel
        if not path.is_file():
            raise InvalidConfigError(f"missing historical artifact {rel}")
        digest = sha256_file(path)
        observed[rel] = digest
        if digest != expected:
            raise InvalidConfigError(f"historical artifact mutated: {rel} {digest} != {expected}")
    return observed


def verify_historical_f06_hashes(*, root: Path | None = None) -> dict[str, str]:
    return verify_paths(HISTORICAL_F06_SHA256, root=root)


def verify_f06_report_unchanged(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    path = repo / "docs" / "progress" / "resa_full" / "p_f06_report.md"
    digest = sha256_file(path)
    if digest != F06_REPORT_SHA256:
        raise InvalidConfigError(f"historical F06 report mutated: {digest} != {F06_REPORT_SHA256}")
    return digest


def verify_failed_r_weights(*, root: Path | None = None) -> str:
    repo = root or repo_root()
    path = repo / "artifacts" / "resa_full" / "F06" / R_WEIGHTS_NAME
    if not path.is_file():
        raise InvalidConfigError("missing historical F06 R weights (negative-result evidence)")
    digest = sha256_file(path)
    if digest != F06_FAILED_R_WEIGHTS_SHA256:
        raise InvalidConfigError(f"historical F06 R weights mutated: {digest}")
    return digest


def unresolved_governance_requirement() -> dict[str, Any]:
    """Selective memory-use governance remains a release-candidate blocker."""
    return {
        "capability": "selective_memory_use_governance",
        "status": "unresolved",
        "current_failed_mechanism": "F06 stateless_trust_v1",
        "fallback": "always_use_e",
        "engineering_continuation": "allowed",
        "revisit_required_by": "P-F09",
        "release_candidate_blocker": True,
        "cannot_be_waived_by": [
            "success of E",
            "success of S",
            "success of Cpsi",
            "success of admission",
            "success of retention",
            "success of F",
        ],
        "deferred_not_waived": True,
        "if_f09_fails": "remains open into F10 diagnosis",
        "if_unresolved_at_release_candidate": (
            "report as a PARTIAL memory architecture rather than a complete one"
        ),
        "hard_release_condition": (
            "A full RESA-Full release candidate must not claim complete functional memory "
            "if selective memory-use governance remains unresolved."
        ),
        "required_registered_test": [
            "ordinary useful memories remain useful",
            "irrelevant/stale/trap/conflicting memory harm is materially reduced",
            "NULL/no-memory is selected when appropriate",
            "policy does not collapse always-on",
            "policy does not collapse always-off",
            "causal force-memory / force-no-memory controls remain valid",
        ],
        "f09_source_set_may_become": ["NONE", "E", "F", "BOTH"],
        "do_not_predetermine_f09_architecture": True,
        "capability_based_not_module_name": True,
        "originating_f06_implementation_commit": F06_IMPL_COMMIT,
        "originating_f06_report_commit": F06_REPORT_COMMIT,
    }


def write_unresolved_governance_requirement(path: Path | None = None) -> dict[str, Any]:
    payload = unresolved_governance_requirement()
    target = path or (correction_dir() / "unresolved_governance_requirement.json")
    write_json(target, payload)
    return payload


def apply_f06_billing(ledger: ResourceLedger) -> dict[str, Any]:
    """Add +$1.06 reconciliation. Accelerator-active hours unchanged."""
    hours_before = ledger.state.cumulative_accelerator_hours
    rental_before = ledger.state.cumulative_rental_usd
    quote = load_provider_quote()
    already = any(
        e.get("entry_kind") == ENTRY_KIND_ACCOUNTING
        and abs(float(e.get("charged_usd", 0.0)) - F06_REVIEW_DELTA_USD) < 1e-9
        and e.get("work_package") == "F06"
        for e in ledger.state.entries
    )
    if not already:
        ledger.record(
            accounting_spend_entry(
                work_package="F06",
                description=(
                    "RunPod Pod allocation spend observed by user through F06 review = $6.85 "
                    f"cumulative (prior F05-C01 reconciliation $5.79; "
                    f"delta +${F06_REVIEW_DELTA_USD:.2f}). "
                    "This $1.06 may include F06 run 1, F06 run 2, F06 run 3, tests, "
                    "model loading, idle allocation, review/setup time, and surrounding Pod "
                    "allocation. It is not apportioned across individual experiments. "
                    "Accelerator-active hours are preserved separately. Stage C cumulative "
                    "rental review ceiling $100 remains authorized; $200 hard stop unchanged. "
                    "review_authorized remains false so spend past $100 still fail-closes."
                ),
                provider=quote.name,
                gpu_name=quote.gpu_name,
                quoted_usd_per_hour=quote.quoted_usd_per_hour,
                charged_usd=F06_REVIEW_DELTA_USD,
                stage_c_authorization=True,
                review_authorization=False,
            )
        )
    hours_after = ledger.state.cumulative_accelerator_hours
    rental_after = ledger.state.cumulative_rental_usd
    if abs(hours_after - hours_before) > 1e-12:
        raise InvalidConfigError(
            "F06 accounting correction must not change accelerator-active hours"
        )
    expected = rental_before + (0.0 if already else F06_REVIEW_DELTA_USD)
    if abs(rental_after - expected) > 1e-9:
        raise InvalidConfigError(f"cumulative_rental_usd {rental_after} != expected {expected}")
    if abs(rental_after - F06_REVIEW_CUMULATIVE_USD) > 1e-9 and not already:
        raise InvalidConfigError(
            f"cumulative_rental_usd {rental_after} != {F06_REVIEW_CUMULATIVE_USD} "
            f"(prior was {rental_before}; expected prior {F05_REVIEW_CUMULATIVE_USD})"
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
        "reconciliation_delta_usd": F06_REVIEW_DELTA_USD,
        "accelerator_hours_delta": 0.0,
    }


def write_fallback_checkpoint() -> dict[str, Any]:
    src = f05_handoff_checkpoint_dir()
    dst = fallback_checkpoint_dir()
    src_canonical = src / "canonical_state"
    src_modules = src / "static_modules"
    if not (src_canonical / "tensors.safetensors").is_file():
        raise InvalidConfigError(f"missing F05 handoff canonical state at {src_canonical}")
    dst_canonical = dst / "canonical_state"
    dst_modules = dst / "static_modules"
    dst_canonical.mkdir(parents=True, exist_ok=True)
    dst_modules.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_canonical / "state.json", dst_canonical / "state.json")
    shutil.copy2(src_canonical / "tensors.safetensors", dst_canonical / "tensors.safetensors")
    for name in STATIC_MODULE_NAMES:
        shutil.copy2(src_modules / name, dst_modules / name)
    forbidden = dst_modules / R_WEIGHTS_NAME
    if forbidden.is_file():
        forbidden.unlink()
    if any(dst_modules.glob("*r_stateless*")):
        raise InvalidConfigError("fallback static_modules must not contain R weights")

    state = load_state(dst_canonical)
    if state.E is None or state.S is None:
        raise InvalidConfigError("fallback canonical state missing E or S")
    if state.R_state is not None:
        raise InvalidConfigError("fallback canonical state must not contain R_state")
    census = census_state(state, snapshot_dir=dst_canonical)
    if census.total_logical_bytes != 262528:
        raise InvalidConfigError(f"fallback logical bytes {census.total_logical_bytes} != 262528")
    if hash_state(state) != F05_HANDOFF_STATE_HASH:
        raise InvalidConfigError("fallback canonical state hash drifted from F05_E_Cpsi_S_v1")
    if hash_tensor("S.hidden", state.S.hidden) != F05_S_HASH:
        raise InvalidConfigError("fallback S.hidden hash drifted from F05_E_Cpsi_S_v1")

    f05_meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    phase_g = repo_root() / "configs" / "resa_full" / "phase_governance.yaml"
    fallback_yaml = fallback_config_path()
    repair = repo_root() / "configs" / "resa_full" / "frozen_reader_qwen06b_repair01.yaml"
    metadata = {
        "checkpoint_name": CHECKPOINT_NAME,
        "work_package": "F06-C01",
        "model_id": QWEN3_PIN_MODEL_ID,
        "revision": QWEN3_PIN_REVISION,
        "frozen_reader": "gated_residual+cosine_top1_v1",
        "reader_parameter_count": 0,
        "inherited_from": "F05_E_Cpsi_S_v1",
        "not_a_new_learned_trajectory": True,
        "selected_policy": "always_use_e",
        "r_earned": False,
        "r_active": False,
        "enable_trust_gate": False,
        "R_state": "absent",
        "enable_context_gate": False,
        "F": "OFF",
        "P_sep": "OFF",
        "E": "qualified F03/F04 lineage",
        "Cpsi": "promoted F04 mechanism",
        "S": "qualified F05 GDN2 context state",
        "R": "evaluated in F06; NOT EARNED; disabled in fallback",
        "canonical_state_hash": hash_state(state),
        "canonical_s_hash": hash_tensor("S.hidden", state.S.hidden),
        "canonical_e_tensor_hashes": hash_tensor_map(state.E.tensor_map()),
        "canonical_E_logical_bytes": census.logical_bytes_by_class.get("E", 0),
        "canonical_S_logical_bytes": census.logical_bytes_by_class.get("S", 0),
        "canonical_R_state_logical_bytes": census.logical_bytes_by_class.get("R_state", 0),
        "canonical_F_logical_bytes": census.logical_bytes_by_class.get("F", 0),
        "total_logical_bytes": census.total_logical_bytes,
        "total_serialized_bytes": census.total_serialized_bytes,
        "static_module_hashes": {
            name: sha256_file(dst_modules / name) for name in STATIC_MODULE_NAMES
        },
        "r_stateless_not_an_active_module": True,
        "failed_r_weights_sha256_negative_evidence": F06_FAILED_R_WEIGHTS_SHA256,
        "f05_checkpoint_manifest_sha256": sha256_file(src / "manifest.json"),
        "f06_scientific_manifest_sha256": sha256_file(artifacts_dir() / "F06" / "manifest.json"),
        "phase_governance_sha256": sha256_file(phase_g),
        "fallback_handoff_config_sha256": sha256_file(fallback_yaml),
        "f02_r01_reader_config_sha256": sha256_file(repair),
        "originating_f06_implementation_commit": F06_IMPL_COMMIT,
        "originating_f06_report_commit": F06_REPORT_COMMIT,
        "originating_f05_implementation_commit": f05_meta.get(
            "originating_f05_implementation_commit"
        ),
        "unresolved_governance_requirement": (
            "artifacts/resa_full/F06_external_review_correction_001/"
            "unresolved_governance_requirement.json"
        ),
        "scientific_use_cache": False,
        "not_a_new_f06_qualification": True,
        "do_not_implement": "P-F07",
    }
    write_json(dst / "metadata.json", metadata)
    records = [
        file_record(dst / "metadata.json", git_tracked=True),
        file_record(dst_canonical / "state.json", git_tracked=True),
        file_record(dst_canonical / "tensors.safetensors", git_tracked=False),
        *[file_record(dst_modules / name, git_tracked=False) for name in STATIC_MODULE_NAMES],
    ]
    manifest = write_manifest(
        dst / "manifest.json",
        records,
        work_package="F06-C01",
        checkpoint=CHECKPOINT_NAME,
        selected_policy="always_use_e",
        r_earned=False,
        r_active=False,
        enable_trust_gate=False,
        originating_f06_implementation_commit=F06_IMPL_COMMIT,
        originating_f06_report_commit=F06_REPORT_COMMIT,
        not_a_new_f06_qualification=True,
    )
    shutil.copy2(dst / "manifest.json", correction_dir() / "checkpoint_manifest.json")
    shutil.copy2(dst / "metadata.json", correction_dir() / "checkpoint_metadata.json")
    if metadata["f05_checkpoint_manifest_sha256"] != F05_CHECKPOINT_MANIFEST_SHA256:
        raise InvalidConfigError("F05 checkpoint manifest hash drifted")
    if metadata["f06_scientific_manifest_sha256"] != F06_SCIENTIFIC_MANIFEST_SHA256:
        raise InvalidConfigError("F06 scientific manifest hash drifted")
    return {
        "checkpoint_dir": str(dst),
        "canonical_state_hash": metadata["canonical_state_hash"],
        "canonical_s_hash": metadata["canonical_s_hash"],
        "e_tensor_hashes": metadata["canonical_e_tensor_hashes"],
        "static_module_hashes": metadata["static_module_hashes"],
        "metadata": metadata,
        "manifest": manifest,
        "census": {
            "logical_bytes": census.total_logical_bytes,
            "serialized_bytes": census.total_serialized_bytes,
            "logical_bytes_by_class": census.logical_bytes_by_class,
        },
    }


def load_f06_fallback_chassis(config_path: Path, ckpt: Path) -> IntegratedChassis:
    cfg = load_f06_fallback_config(config_path)
    decoder = build_decoder(cfg.phase.chassis.backbone)
    state = load_state(ckpt / "canonical_state")
    chassis = build_chassis(
        cfg.phase.chassis,
        decoder=decoder,
        writer_spec=cfg.phase.writer,
        consolidator_spec=cfg.phase.consolidator,
        s_operator=cfg.phase.s_operator,
        state=state,
    )
    if not isinstance(chassis.governance, AlwaysUseEGovernance):
        raise InvalidConfigError("fallback chassis must instantiate AlwaysUseEGovernance")
    if isinstance(chassis.governance, StatelessTrustGovernance):
        raise InvalidConfigError("fallback chassis loaded learned R")
    if not isinstance(chassis.router, IndependentScoreTopKRouter):
        raise InvalidConfigError("fallback chassis missing IndependentScoreTopKRouter")
    if not isinstance(chassis.consolidator, LearnedBoundaryConsolidator):
        raise InvalidConfigError("fallback chassis missing LearnedBoundaryConsolidator")
    if not isinstance(chassis.context, GDN2ContextState):
        raise InvalidConfigError("fallback chassis missing GDN2ContextState")
    modules = ckpt / "static_modules"
    if (modules / R_WEIGHTS_NAME).is_file():
        raise InvalidConfigError("fallback runtime must not find r_stateless.safetensors")
    chassis.router.load_state_dict(load_file(str(modules / ROUTER_WEIGHTS_NAME), device="cpu"))
    chassis.consolidator.load_state_dict(load_file(str(modules / CPSI_WEIGHTS_NAME), device="cpu"))
    load_split_s_modules(chassis.context, modules)
    chassis.freeze_router()
    chassis.freeze_cpsi()
    chassis.context.freeze_query_bias()
    return chassis


def _s_readout_canary(chassis: IntegratedChassis) -> dict[str, Any]:
    if not isinstance(chassis.context, GDN2ContextState) or chassis.state.S is None:
        raise InvalidConfigError("S readout canary requires GDN2 and restored S")
    logits = chassis.context.readout.logits(chassis.state.S.hidden)
    pred = int(logits.argmax().item())
    return {
        "predicted": pred,
        "logit_0": float(logits[0].item()),
        "logit_1": float(logits[1].item()),
        "passed": pred == 0,
    }


def verify_fallback_runtime(chassis: IntegratedChassis, ckpt: Path) -> dict[str, Any]:
    cfg = load_f06_fallback_config(fallback_config_path())
    flags = chassis.config.flags
    if flags.enable_trust_gate:
        raise InvalidConfigError("fallback runtime enable_trust_gate must be false")
    if flags.enable_context_gate or flags.enable_F:
        raise InvalidConfigError("fallback runtime must keep context gate and F OFF")
    if not (flags.enable_E and flags.enable_Cpsi and flags.enable_S):
        raise InvalidConfigError("fallback runtime requires E, Cpsi, and S ON")
    if chassis.state.R_state is not None:
        raise InvalidConfigError("fallback runtime R_state must be absent")
    if (ckpt / "static_modules" / R_WEIGHTS_NAME).is_file():
        raise InvalidConfigError("R weights present in fallback static_modules")
    e_hashes = hash_tensor_map(chassis.state.E.tensor_map()) if chassis.state.E is not None else {}
    s_hash = hash_tensor("S.hidden", chassis.state.S.hidden) if chassis.state.S is not None else ""
    hidden = chassis.hidden_carrier_scan()
    use_cache = bool(getattr(getattr(chassis.decoder.module, "config", None), "use_cache", True))
    s_canary = _s_readout_canary(chassis)
    phase_c = load_phase_c_config(repo_root() / "configs" / "resa_full" / "phase_c.yaml")
    f03 = _f03_basic_binding_regression(chassis, phase_c)
    phase_e = load_phase_e_config(repo_root() / "configs" / "resa_full" / "phase_e.yaml")
    canary = _oracle_canary(chassis, phase_e)
    return {
        "enable_E": flags.enable_E,
        "enable_Cpsi": flags.enable_Cpsi,
        "enable_S": flags.enable_S,
        "enable_trust_gate": flags.enable_trust_gate,
        "enable_context_gate": flags.enable_context_gate,
        "enable_F": flags.enable_F,
        "r_earned": cfg.handoff.r_earned,
        "r_active": cfg.handoff.r_active,
        "selected_policy": cfg.handoff.selected_policy,
        "governance_class": type(chassis.governance).__name__,
        "r_weights_loaded": False,
        "r_state_present": chassis.state.R_state is not None,
        "canonical_state_hash": hash_state(load_state(ckpt / "canonical_state")),
        "canonical_e_tensor_hashes": e_hashes,
        "canonical_s_hash": s_hash,
        "hidden_carriers": hidden,
        "scientific_use_cache": use_cache,
        "s_readout_canary": s_canary,
        "f03_regression": f03,
        "oracle_canary": canary,
        "p_sep_enabled": chassis.config.reader.p_sep_enabled,
    }


def run_f06_external_review_correction(*, persist_ledger: bool = True) -> dict[str, Any]:
    out = correction_dir()
    out.mkdir(parents=True, exist_ok=True)
    (artifacts_dir() / "checkpoints").mkdir(parents=True, exist_ok=True)
    historical = verify_historical_f06_hashes()
    report_sha = verify_f06_report_unchanged()
    r_weights = verify_failed_r_weights()
    verify_paths(F06_R_V1_SHA256)
    write_json(out / "historical_f06_hashes.json", historical)

    ledger_path = artifacts_dir() / "resource_ledger.json"
    pre_path = out / "resource_ledger_pre_correction.json"
    if not pre_path.is_file():
        shutil.copy2(ledger_path, pre_path)

    blocker = write_unresolved_governance_requirement()
    ledger = ResourceLedger(ledger_path)
    billing = apply_f06_billing(ledger)
    write_json(out / "billing.json", billing)

    ckpt_info = write_fallback_checkpoint()
    t0 = time.perf_counter()
    chassis = load_f06_fallback_chassis(fallback_config_path(), fallback_checkpoint_dir())
    runtime = verify_fallback_runtime(chassis, fallback_checkpoint_dir())
    wall = time.perf_counter() - t0
    peak = _peak_alloc_bytes(chassis.config.backbone.device)
    del chassis
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if persist_ledger:
        quote = load_provider_quote()
        live = ResourceLedger()
        already_handoff = any(
            "F06 fallback handoff verification" in str(e.get("description", ""))
            for e in live.state.entries
        )
        if not already_handoff:
            live.record(
                scientific_spend_entry(
                    quote,
                    work_package="F06",
                    description=(
                        "F06 fallback handoff verification (not a new F06 qualification; "
                        "MemoryTrap-v1 not rerun). charged_usd left pending user-observed "
                        "RunPod billing after the $6.85 F06-review reconciliation; not "
                        "estimated from accelerator-active seconds."
                    ),
                    accelerator_hours=wall / 3600.0,
                    peak_vram_bytes=peak,
                    charged_usd=0.0,
                    charged_usd_status=CHARGED_STATUS_PENDING,
                )
            )

    verify_historical_f06_hashes()
    verify_f06_report_unchanged()
    verify_failed_r_weights()
    restore_ok = bool(
        runtime.get("enable_E")
        and runtime.get("enable_Cpsi")
        and runtime.get("enable_S")
        and runtime.get("enable_trust_gate") is False
        and runtime.get("r_earned") is False
        and runtime.get("r_active") is False
        and runtime.get("selected_policy") == "always_use_e"
        and runtime.get("governance_class") == "AlwaysUseEGovernance"
        and runtime.get("r_weights_loaded") is False
        and runtime.get("r_state_present") is False
        and runtime.get("canonical_state_hash") == F05_HANDOFF_STATE_HASH
        and runtime.get("canonical_s_hash") == F05_S_HASH
        and runtime.get("hidden_carriers") == []
        and runtime.get("scientific_use_cache") is False
        and runtime.get("s_readout_canary", {}).get("passed")
        and runtime.get("f03_regression", {}).get("passed")
        and runtime.get("oracle_canary", {}).get("passed")
        and runtime.get("p_sep_enabled") is False
    )
    summary = {
        "status": "APPLIED" if restore_ok else "FAIL",
        "work_package": "F06-C01",
        "f06_implementation_complete": True,
        "learned_r_qualification": "FAIL / NOT EARNED",
        "null_plumbing": "PASS",
        "downstream_policy": "ALWAYS_USE_E FALLBACK",
        "engineering_continuation_to_f07": "ALLOWED",
        "full_release_governance_requirement": "UNRESOLVED",
        "do_not_implement": "P-F07",
        "historical_f06_hashes": historical,
        "historical_f06_report_sha256": report_sha,
        "failed_r_weights_sha256": r_weights,
        "billing": billing,
        "unresolved_governance_requirement": blocker,
        "checkpoint": {
            "dir": ckpt_info["checkpoint_dir"],
            "canonical_state_hash": ckpt_info["canonical_state_hash"],
            "canonical_s_hash": ckpt_info["canonical_s_hash"],
            "static_module_hashes": ckpt_info["static_module_hashes"],
            "census": ckpt_info["census"],
        },
        "runtime": runtime,
        "restore_ok": restore_ok,
        "handoff_wall_time_s": wall,
        "handoff_peak_alloc_bytes": peak,
        "originating_f06_implementation_commit": F06_IMPL_COMMIT,
        "originating_f06_report_commit": F06_REPORT_COMMIT,
        "claim_scope": {
            "supported": [
                "explicit NULL/no-memory path exists",
                "memory-use intervention works",
                "ordinary E is useful",
                "harmful/stale/irrelevant/conflicting E can be damaging",
                "static score comparator showed some partial conditional signal",
                "specific learned stateless R failed qualification",
                "no persistent R_state is required for the attempted mechanism",
            ],
            "not_supported": [
                "learned trust policy",
                "successful conditional NONE/E arbitration",
                "successful mixed NULL use",
                "successful general memory governance",
                "context-conditioned E retrieval",
                "final production-ready memory safety",
            ],
        },
    }
    write_json(out / "summary.json", summary)
    records = [
        file_record(out / name, git_tracked=True)
        for name in (
            "resource_ledger_pre_correction.json",
            "historical_f06_hashes.json",
            "billing.json",
            "unresolved_governance_requirement.json",
            "checkpoint_manifest.json",
            "checkpoint_metadata.json",
            "summary.json",
        )
        if (out / name).is_file()
    ]
    write_manifest(out / "manifest.json", records, work_package="F06-C01", status=summary["status"])
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="resa-full correct-f06-handoff")
    parser.add_argument("--no-ledger", action="store_true")
    args = parser.parse_args(argv or [])
    summary = run_f06_external_review_correction(persist_ledger=not args.no_ledger)
    print(json.dumps({"ok": summary["status"] == "APPLIED", "status": summary["status"]}))
    return 0 if summary["status"] == "APPLIED" else 1
